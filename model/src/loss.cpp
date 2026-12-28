#include "rubik/loss.hpp"

#include <algorithm>
#include <cmath>

namespace rubik {

namespace {

constexpr double kIouEps = 1e-7;  // ultralytics bbox_iou eps
constexpr double kTalEps = 1e-9;  // ultralytics TaskAlignedAssigner eps
constexpr int64_t kTopk = 10;
constexpr double kAlpha = 0.5, kBeta = 6.0;
constexpr double kMinStride = 8.0;   // TaskAlignedAssigner.stride[0]
constexpr double kStrideVal = 16.0;  // TaskAlignedAssigner.stride_val = stride[1]

using torch::indexing::Ellipsis;
using torch::indexing::Slice;

// ultralytics utils/metrics.py bbox_iou(box1, box2, xywh=False, CIoU=True). Inputs broadcast
// over leading dims, last dim = x1,y1,x2,y2. Returns [..., 1].
torch::Tensor bbox_ciou(const torch::Tensor& box1, const torch::Tensor& box2) {
    auto b1 = box1.chunk(4, -1), b2 = box2.chunk(4, -1);
    auto &b1_x1 = b1[0], &b1_y1 = b1[1], &b1_x2 = b1[2], &b1_y2 = b1[3];
    auto &b2_x1 = b2[0], &b2_y1 = b2[1], &b2_x2 = b2[2], &b2_y2 = b2[3];
    auto w1 = b1_x2 - b1_x1, h1 = b1_y2 - b1_y1 + kIouEps;
    auto w2 = b2_x2 - b2_x1, h2 = b2_y2 - b2_y1 + kIouEps;

    auto inter = (torch::minimum(b1_x2, b2_x2) - torch::maximum(b1_x1, b2_x1)).clamp_min(0) *
                 (torch::minimum(b1_y2, b2_y2) - torch::maximum(b1_y1, b2_y1)).clamp_min(0);
    auto uni = w1 * h1 + w2 * h2 - inter + kIouEps;
    auto iou = inter / uni;

    auto cw = torch::maximum(b1_x2, b2_x2) - torch::minimum(b1_x1, b2_x1);
    auto ch = torch::maximum(b1_y2, b2_y2) - torch::minimum(b1_y1, b2_y1);
    auto c2 = cw.pow(2) + ch.pow(2) + kIouEps;
    auto rho2 = ((b2_x1 + b2_x2 - b1_x1 - b1_x2).pow(2) + (b2_y1 + b2_y2 - b1_y1 - b1_y2).pow(2)) / 4;
    auto v = (4.0 / (M_PI * M_PI)) * (torch::atan(w2 / h2) - torch::atan(w1 / h1)).pow(2);
    torch::Tensor alpha;
    {
        torch::NoGradGuard no_grad;
        alpha = v / (v - iou + (1 + kIouEps));
    }
    return iou - (rho2 / c2 + v * alpha);
}

torch::Tensor xyxy2xywh(const torch::Tensor& x) {
    auto y = torch::empty_like(x);
    y.index_put_({Ellipsis, 0}, (x.index({Ellipsis, 0}) + x.index({Ellipsis, 2})) / 2);
    y.index_put_({Ellipsis, 1}, (x.index({Ellipsis, 1}) + x.index({Ellipsis, 3})) / 2);
    y.index_put_({Ellipsis, 2}, x.index({Ellipsis, 2}) - x.index({Ellipsis, 0}));
    y.index_put_({Ellipsis, 3}, x.index({Ellipsis, 3}) - x.index({Ellipsis, 1}));
    return y;
}

torch::Tensor xywh2xyxy(const torch::Tensor& x) {
    auto xy = x.index({Ellipsis, Slice(0, 2)});
    auto half_wh = x.index({Ellipsis, Slice(2, 4)}) / 2;
    return torch::cat({xy - half_wh, xy + half_wh}, -1);
}

struct Assignment {
    torch::Tensor target_bboxes;  // [B, A, 4] pixels, xyxy
    torch::Tensor target_scores;  // [B, A, 1]
    torch::Tensor fg_mask;        // [B, A] bool
    torch::Tensor target_gt_idx;  // [B, A] int64
};

// ultralytics TaskAlignedAssigner._forward for nc=1, topk=topk2=10, alpha=0.5, beta=6.
// pd_scores [B,A,1] (sigmoid), pd_bboxes [B,A,4] px, anc_points [A,2] px,
// gt_bboxes [B,M,4] px xyxy, mask_gt [B,M,1] float (1 = real object, 0 = padding).
Assignment task_aligned_assign(const torch::Tensor& pd_scores, const torch::Tensor& pd_bboxes,
                               const torch::Tensor& anc_points, const torch::Tensor& gt_bboxes,
                               const torch::Tensor& mask_gt) {
    torch::NoGradGuard no_grad;
    const int64_t B = pd_scores.size(0), A = pd_scores.size(1), M = gt_bboxes.size(1);
    Assignment out;
    if (M == 0) {
        out.target_bboxes = torch::zeros_like(pd_bboxes);
        out.target_scores = torch::zeros_like(pd_scores);
        out.fg_mask = torch::zeros({B, A}, pd_scores.options().dtype(torch::kBool));
        out.target_gt_idx = torch::zeros({B, A}, pd_scores.options().dtype(torch::kLong));
        return out;
    }

    // select_candidates_in_gts: anchor centres strictly inside the gt box; sides smaller than
    // the smallest stride (8 px) are widened to stride_val (16 px) so tiny boxes get candidates.
    auto gt_xywh = xyxy2xywh(gt_bboxes);
    auto wh = gt_xywh.index({Ellipsis, Slice(2, 4)});
    auto wh_mask = (wh < kMinStride).logical_and(mask_gt.to(torch::kBool));
    gt_xywh.index_put_({Ellipsis, Slice(2, 4)}, torch::where(wh_mask, torch::full_like(wh, kStrideVal), wh));
    auto gt_widened = xywh2xyxy(gt_xywh);
    auto lt = gt_widened.index({Ellipsis, Slice(0, 2)}).unsqueeze(2);  // [B,M,1,2]
    auto rb = gt_widened.index({Ellipsis, Slice(2, 4)}).unsqueeze(2);
    auto ax = anc_points.index({Slice(), 0}), ay = anc_points.index({Slice(), 1});
    auto mask_in_gts = ((ax - lt.index({Ellipsis, 0})) > kTalEps)
                           .logical_and((ay - lt.index({Ellipsis, 1})) > kTalEps)
                           .logical_and((rb.index({Ellipsis, 0}) - ax) > kTalEps)
                           .logical_and((rb.index({Ellipsis, 1}) - ay) > kTalEps);  // [B,M,A]

    // get_box_metrics: only anchors inside a real gt get a non-zero metric.
    auto metric_mask = mask_in_gts.logical_and(mask_gt.to(torch::kBool));  // [B,M,A]
    auto ciou = bbox_ciou(gt_bboxes.unsqueeze(2), pd_bboxes.unsqueeze(1)).squeeze(-1).clamp_min(0);  // [B,M,A]
    auto overlaps = torch::where(metric_mask, ciou, torch::zeros_like(ciou));
    auto bbox_scores = pd_scores.index({Ellipsis, 0}).unsqueeze(1).expand({B, M, A});
    auto align_metric = torch::where(metric_mask, bbox_scores.pow(kAlpha) * ciou.pow(kBeta), torch::zeros_like(ciou));

    // select_topk_candidates
    auto topk = torch::topk(align_metric, kTopk, -1, /*largest=*/true);
    auto topk_idxs = std::get<1>(topk);
    auto topk_mask = mask_gt.expand({B, M, kTopk}).to(torch::kBool);
    topk_idxs.masked_fill_(topk_mask.logical_not(), 0);
    auto count = torch::zeros({B, M, A}, topk_idxs.options().dtype(torch::kInt8));
    count.scatter_add_(-1, topk_idxs, torch::ones_like(topk_idxs, topk_idxs.options().dtype(torch::kInt8)));
    count.masked_fill_(count > 1, 0);

    auto mask_pos = count.to(pd_scores.scalar_type()) * mask_in_gts.to(pd_scores.scalar_type()) * mask_gt;  // [B,M,A]

    // select_highest_overlaps: an anchor claimed by several gts goes to the one it overlaps most.
    auto fg = mask_pos.sum(-2);  // [B,A]
    if (fg.max().item<double>() > 1) {
        auto mask_multi = (fg.unsqueeze(1) > 1).expand({B, M, A});
        auto max_idx = overlaps.argmax(1);  // [B,A]
        auto is_max = torch::zeros_like(mask_pos);
        is_max.scatter_(1, max_idx.unsqueeze(1), 1);
        mask_pos = torch::where(mask_multi, is_max, mask_pos);
        fg = mask_pos.sum(-2);
    }
    auto target_gt_idx = mask_pos.argmax(-2);  // [B,A]

    // get_targets
    auto batch_ind = torch::arange(B, target_gt_idx.options()).unsqueeze(-1);
    auto flat_idx = target_gt_idx + batch_ind * M;
    out.target_bboxes = gt_bboxes.reshape({-1, 4}).index({flat_idx});  // [B,A,4]
    auto target_scores = (fg > 0).to(pd_scores.scalar_type()).unsqueeze(-1);  // one-hot of class 0

    // normalise by the best alignment of each gt, scaled to that gt's best overlap
    align_metric = align_metric * mask_pos;
    auto pos_align_metrics = align_metric.amax(-1, true);  // [B,M,1]
    auto pos_overlaps = (overlaps * mask_pos).amax(-1, true);
    align_metric = align_metric * pos_overlaps / (pos_align_metrics + kTalEps);
    auto norm_align_metric = align_metric.amax(-2).unsqueeze(-1);  // [B,A,1]

    out.target_scores = target_scores * norm_align_metric;
    out.fg_mask = fg > 0;
    out.target_gt_idx = target_gt_idx;
    return out;
}

// ultralytics DFLoss: per anchor, mean over the 4 sides of the interpolated CE.
// pred: [P*4, reg_max] logits, target: [P, 4] ltrb (grid units). Returns [P, 1].
torch::Tensor dfl_loss(const torch::Tensor& pred, torch::Tensor target, int reg_max) {
    target = target.clamp(0, reg_max - 1 - 0.01);
    auto tl = target.to(torch::kLong);
    auto tr = tl + 1;
    auto wl = tr.to(target.scalar_type()) - target;
    auto wr = 1 - wl;
    auto logp = torch::log_softmax(pred, 1);
    auto l = logp.gather(1, tl.view({-1, 1})).view(tl.sizes()) * wl;
    auto r = logp.gather(1, tr.view({-1, 1})).view(tl.sizes()) * wr;
    return -(l + r).mean(-1, true);
}

}  // namespace

LossOutput compute_loss(const PoseRawOutput& raw, const PoseTargets& targets, const LossWeights& w) {
    auto device = raw.box[0].device();
    const int64_t B = raw.box[0].size(0);

    auto pred_distri = flatten_levels(raw.box);  // [B, A, 4*reg_max]
    auto pred_scores = flatten_levels(raw.cls);  // [B, A, 1]
    auto pred_kpts_raw = flatten_levels(raw.kpt);  // [B, A, 24]
    auto dtype = pred_scores.scalar_type();
    const int64_t A = pred_scores.size(1);

    Anchors anchors = make_anchors(raw.box, raw.strides);
    auto anchor_points = anchors.points.to(device);   // [A,2] grid units
    auto stride_tensor = anchors.strides.to(device);  // [A,1]
    const double img_h = static_cast<double>(raw.box[0].size(2) * raw.strides[0]);
    const double img_w = static_cast<double>(raw.box[0].size(3) * raw.strides[0]);

    // Targets -> padded [B, M, ...] (ultralytics v8DetectionLoss.preprocess).
    auto batch_idx = targets.batch_idx.to(torch::kCPU, torch::kLong);
    const int64_t N = batch_idx.numel();
    std::vector<int64_t> counts(B, 0), within(N, 0);
    auto bi = batch_idx.accessor<int64_t, 1>();
    for (int64_t i = 0; i < N; ++i) within[i] = counts[bi[i]]++;
    const int64_t M = N == 0 ? 0 : *std::max_element(counts.begin(), counts.end());

    auto fopts = pred_scores.options();
    auto gt_bboxes = torch::zeros({B, M, 4}, fopts);
    auto mask_gt = torch::zeros({B, M, 1}, fopts);
    auto gt_kpts = torch::zeros({B, M, kNumKeypoints, 3}, fopts);
    if (N > 0) {
        auto within_t = torch::from_blob(within.data(), {N}, torch::kLong).clone().to(device);
        auto bidx = batch_idx.to(device);
        auto scale = torch::tensor({img_w, img_h, img_w, img_h}, fopts);
        auto boxes_px = xywh2xyxy(targets.bboxes.to(device, dtype) * scale);
        gt_bboxes.index_put_({bidx, within_t}, boxes_px);
        // ultralytics: mask_gt = gt_bboxes.sum(2) > 0
        mask_gt = (gt_bboxes.sum(2, true) > 0).to(dtype);
        auto kpts = targets.keypoints.to(device, dtype).clone();
        kpts.index({Ellipsis, 0}).mul_(img_w);
        kpts.index({Ellipsis, 1}).mul_(img_h);
        gt_kpts.index_put_({bidx, within_t}, kpts);
    }

    // bbox_decode: softmax over the reg_max bins of each side -> expected ltrb (grid units).
    auto proj = torch::arange(kRegMax, fopts);
    auto ltrb = pred_distri.view({B, A, 4, kRegMax}).softmax(3).matmul(proj);
    auto pred_bboxes = dist2bbox(ltrb, anchor_points);  // [B, A, 4] xyxy grid units

    Assignment asg = task_aligned_assign(pred_scores.detach().sigmoid(), (pred_bboxes.detach() * stride_tensor),
                                         anchor_points * stride_tensor, gt_bboxes, mask_gt);

    auto target_scores_sum = torch::clamp_min(asg.target_scores.sum(), 1.0);

    namespace F = torch::nn::functional;
    auto cls_loss = F::binary_cross_entropy_with_logits(
                        pred_scores, asg.target_scores,
                        F::BinaryCrossEntropyWithLogitsFuncOptions().reduction(torch::kNone))
                        .sum() /
                    target_scores_sum;

    auto zero = torch::zeros({}, fopts);
    torch::Tensor box_loss = zero, dfl = zero, pose_loss = zero, kobj_loss = zero;

    auto fg = asg.fg_mask;
    if (fg.any().item<bool>()) {
        auto target_bboxes_grid = asg.target_bboxes / stride_tensor;  // [B,A,4]
        auto weight = asg.target_scores.index({fg}).sum(-1, true);    // [P,1]

        // BboxLoss: CIoU + DFL
        auto iou = bbox_ciou(pred_bboxes.index({fg}), target_bboxes_grid.index({fg}));
        box_loss = ((1.0 - iou) * weight).sum() / target_scores_sum;

        auto ap = anchor_points.unsqueeze(0);
        auto target_ltrb = torch::cat({ap - target_bboxes_grid.index({Ellipsis, Slice(0, 2)}),
                                       target_bboxes_grid.index({Ellipsis, Slice(2, 4)}) - ap},
                                      -1)
                               .clamp(0, kRegMax - 1 - 0.01);  // bbox2dist(reg_max - 1)
        auto dfl_per = dfl_loss(pred_distri.index({fg}).view({-1, kRegMax}), target_ltrb.index({fg}), kRegMax);
        dfl = (dfl_per * weight).sum() / target_scores_sum;

        // Keypoints (v8PoseLoss.calculate_keypoints_loss), everything in grid units.
        auto idx = asg.target_gt_idx.unsqueeze(-1).unsqueeze(-1).expand({B, A, kNumKeypoints, 3});
        auto selected = gt_kpts.gather(1, idx);  // [B,A,8,3]
        auto gt_kpt = selected.index({fg}).clone();  // [P,8,3]
        auto fg_strides = stride_tensor.view({1, A}).expand({B, A}).index({fg});  // [P]
        gt_kpt.index({Ellipsis, Slice(0, 2)}).div_(fg_strides.view({-1, 1, 1}));
        auto fg_boxes = target_bboxes_grid.index({fg});
        auto area = ((fg_boxes.index({Slice(), 2}) - fg_boxes.index({Slice(), 0})) *
                     (fg_boxes.index({Slice(), 3}) - fg_boxes.index({Slice(), 1})))
                        .unsqueeze(1);  // [P,1]

        auto kpt_view = pred_kpts_raw.view({B, A, kNumKeypoints, 3});
        auto ap_xy = anchor_points.view({1, A, 1, 2}) - 0.5;
        auto pred_xy = kpt_view.index({Ellipsis, Slice(0, 2)}) * 2.0 + ap_xy;  // kpts_decode
        auto pred_xy_fg = pred_xy.index({fg});                                 // [P,8,2]
        auto pred_vis_fg = kpt_view.index({Ellipsis, 2}).index({fg});          // [P,8]

        auto kpt_mask = gt_kpt.index({Ellipsis, 2}) != 0;  // [P,8]
        auto kpt_mask_f = kpt_mask.to(dtype);
        auto d = (pred_xy_fg.index({Ellipsis, 0}) - gt_kpt.index({Ellipsis, 0})).pow(2) +
                 (pred_xy_fg.index({Ellipsis, 1}) - gt_kpt.index({Ellipsis, 1})).pow(2);
        auto factor = static_cast<double>(kNumKeypoints) / (kpt_mask_f.sum(1) + 1e-9);
        const double sigma = 1.0 / kNumKeypoints;  // ultralytics: ones(nkpt) / nkpt for non-COCO-person shapes
        auto e = d / ((2 * sigma) * (2 * sigma) * (area + 1e-9) * 2);
        pose_loss = (factor.view({-1, 1}) * ((1 - torch::exp(-e)) * kpt_mask_f)).mean();
        kobj_loss = F::binary_cross_entropy_with_logits(pred_vis_fg, kpt_mask_f);
    }

    LossOutput out;
    out.box = box_loss * w.box;
    out.pose = pose_loss * w.pose;
    out.kobj = kobj_loss * w.kobj;
    out.cls = cls_loss * w.cls;
    out.dfl = dfl * w.dfl;
    out.total = (out.box + out.pose + out.kobj + out.cls + out.dfl) * static_cast<double>(B);
    return out;
}

}  // namespace rubik
