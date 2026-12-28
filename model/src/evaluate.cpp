#include "rubik/evaluate.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <numeric>
#include <random>

#include <opencv2/imgproc.hpp>

namespace rubik {

namespace {

using torch::indexing::Ellipsis;
using torch::indexing::Slice;

double iou_xyxy(const std::array<double, 4>& a, const std::array<double, 4>& b) {
    double x1 = std::max(a[0], b[0]), y1 = std::max(a[1], b[1]);
    double x2 = std::min(a[2], b[2]), y2 = std::min(a[3], b[3]);
    double inter = std::max(0.0, x2 - x1) * std::max(0.0, y2 - y1);
    double area_a = std::max(0.0, a[2] - a[0]) * std::max(0.0, a[3] - a[1]);
    double area_b = std::max(0.0, b[2] - b[0]) * std::max(0.0, b[3] - b[1]);
    return inter / (area_a + area_b - inter + 1e-9);
}

cv::Mat tensor_to_bgr(const torch::Tensor& chw_rgb01) {
    auto t = chw_rgb01.detach().to(torch::kCPU).contiguous();
    auto hwc = t.permute({1, 2, 0}).contiguous();
    int H = static_cast<int>(hwc.size(0)), W = static_cast<int>(hwc.size(1));
    cv::Mat rgb(H, W, CV_32FC3);
    std::memcpy(rgb.data, hwc.data_ptr<float>(), sizeof(float) * H * W * 3);
    cv::Mat rgb8, bgr;
    rgb.convertTo(rgb8, CV_8UC3, 255.0);
    cv::cvtColor(rgb8, bgr, cv::COLOR_RGB2BGR);
    return bgr;
}

const std::vector<std::pair<int, int>> kSkeleton = {{0, 1}, {1, 2}, {2, 3}, {3, 0}, {4, 5}, {5, 6},
                                                    {6, 7}, {7, 4}, {0, 4}, {1, 5}, {2, 6}, {3, 7}};

// numpy.interp for increasing xp, with explicit left/right fill values.
double np_interp(double x, const std::vector<double>& xp, const std::vector<double>& fp, double left, double right) {
    if (xp.empty()) return left;
    if (x < xp.front()) return left;
    if (x > xp.back()) return right;
    if (x == xp.back()) return fp.back();
    // j such that xp[j] <= x < xp[j+1]
    size_t j = static_cast<size_t>(std::upper_bound(xp.begin(), xp.end(), x) - xp.begin()) - 1;
    double slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]);
    return slope * (x - xp[j]) + fp[j];
}

// ultralytics compute_ap: COCO 101-point interpolated area under the PR envelope.
double compute_ap(const std::vector<double>& recall, const std::vector<double>& precision) {
    // 8.4.x sentinels: precision drops to 0 right after the last reached recall.
    std::vector<double> mrec = {0.0}, mpre = {1.0};
    mrec.insert(mrec.end(), recall.begin(), recall.end());
    mrec.push_back(recall.empty() ? 1.0 : recall.back());
    mrec.push_back(1.0);
    mpre.insert(mpre.end(), precision.begin(), precision.end());
    mpre.push_back(0.0);
    mpre.push_back(0.0);
    for (size_t i = mpre.size() - 1; i > 0; --i) mpre[i - 1] = std::max(mpre[i - 1], mpre[i]);
    double ap = 0.0, prev = 0.0;
    for (int k = 0; k <= 100; ++k) {
        double x = k / 100.0;
        double y = np_interp(x, mrec, mpre, mpre.front(), mpre.back());
        if (k > 0) ap += (y + prev) / 2.0 * 0.01;  // np.trapezoid
        prev = y;
    }
    return ap;
}

// ultralytics smooth(y, f): box filter with edge padding.
std::vector<double> smooth(const std::vector<double>& y, double f) {
    int nf = static_cast<int>(std::nearbyint(y.size() * f * 2)) / 2 + 1;
    int half = nf / 2;
    std::vector<double> yp;
    yp.insert(yp.end(), half, y.front());
    yp.insert(yp.end(), y.begin(), y.end());
    yp.insert(yp.end(), half, y.back());
    std::vector<double> out(yp.size() - nf + 1);
    for (size_t i = 0; i < out.size(); ++i) {
        double s = 0;
        for (int k = 0; k < nf; ++k) s += yp[i + k];
        out[i] = s / nf;
    }
    return out;
}

}  // namespace

// ultralytics BaseValidator.match_predictions (use_scipy=False). iou: [n_gt][n_pred].
std::vector<std::array<bool, 10>> match_predictions(const std::vector<std::vector<double>>& iou, size_t n_pred) {
    std::vector<std::array<bool, 10>> correct(n_pred);
    for (auto& c : correct) c.fill(false);
    for (int t = 0; t < 10; ++t) {
        double thr = 0.5 + 0.05 * t;
        struct M { size_t l, p; double v; };
        std::vector<M> matches;
        for (size_t l = 0; l < iou.size(); ++l)
            for (size_t p = 0; p < n_pred; ++p)
                if (iou[l][p] >= thr) matches.push_back({l, p, iou[l][p]});
        if (matches.empty()) continue;
        if (matches.size() > 1) {
            std::stable_sort(matches.begin(), matches.end(), [](const M& a, const M& b) { return a.v > b.v; });
            // np.unique(matches[:, 1], return_index=True): first occurrence per prediction, sorted by prediction
            std::map<size_t, M> by_pred;
            for (const auto& m : matches) by_pred.emplace(m.p, m);
            std::map<size_t, M> by_label;
            for (const auto& [p, m] : by_pred) by_label.emplace(m.l, m);
            matches.clear();
            for (const auto& [l, m] : by_label) matches.push_back(m);
        }
        for (const auto& m : matches) correct[m.p][t] = true;
    }
    return correct;
}

// Greedy NMS (torchvision.ops.nms semantics: suppress IoU > thr), on CPU tensors.
std::vector<int64_t> nms(const torch::Tensor& boxes, const torch::Tensor& scores, double iou_thr, int64_t max_det) {
    auto order = std::get<1>(scores.sort(/*stable=*/true, /*dim=*/0, /*descending=*/true));
    auto b = boxes.accessor<float, 2>();
    auto ord = order.accessor<int64_t, 1>();
    const int64_t n = order.size(0);
    std::vector<bool> removed(n, false);
    std::vector<int64_t> keep;
    for (int64_t i = 0; i < n && static_cast<int64_t>(keep.size()) < max_det; ++i) {
        if (removed[i]) continue;
        int64_t a = ord[i];
        keep.push_back(a);
        double area_a = (b[a][2] - b[a][0]) * (b[a][3] - b[a][1]);
        for (int64_t j = i + 1; j < n; ++j) {
            if (removed[j]) continue;
            int64_t c = ord[j];
            double w = std::max(0.0f, std::min(b[a][2], b[c][2]) - std::max(b[a][0], b[c][0]));
            double h = std::max(0.0f, std::min(b[a][3], b[c][3]) - std::max(b[a][1], b[c][1]));
            double inter = w * h;
            double area_c = (b[c][2] - b[c][0]) * (b[c][3] - b[c][1]);
            if (inter / (area_a + area_c - inter) > iou_thr) removed[j] = true;
        }
    }
    return keep;
}

DecodedPredictions decode_predictions(const PoseRawOutput& raw) {
    auto box_raw = flatten_levels(raw.box);  // [B,A,64]
    auto cls_raw = flatten_levels(raw.cls).squeeze(-1);
    auto kpt_raw = flatten_levels(raw.kpt);
    const int64_t B = box_raw.size(0), A = box_raw.size(1);

    Anchors anchors = make_anchors(raw.box, raw.strides);
    auto anchor_points = anchors.points.to(box_raw.device());
    auto stride_tensor = anchors.strides.to(box_raw.device());

    auto proj = torch::arange(kRegMax, box_raw.options());
    auto ltrb = box_raw.view({B, A, 4, kRegMax}).softmax(3).matmul(proj);
    DecodedPredictions out;
    out.boxes = dist2bbox(ltrb, anchor_points) * stride_tensor;
    out.conf = torch::sigmoid(cls_raw);
    auto kv = kpt_raw.view({B, A, kNumKeypoints, 3});
    auto xy = (kv.index({Ellipsis, Slice(0, 2)}) * 2.0 + (anchor_points.view({1, A, 1, 2}) - 0.5)) *
              stride_tensor.view({1, A, 1, 1});
    out.kpts = torch::cat({xy, torch::sigmoid(kv.index({Ellipsis, Slice(2, 3)}))}, -1);
    return out;
}

DetectionMetrics ap_from_matches(const std::vector<std::array<bool, 10>>& tp, const std::vector<double>& conf,
                                 int64_t n_labels) {
    DetectionMetrics m;
    const size_t n = conf.size();
    if (n == 0 || n_labels == 0) return m;
    constexpr double eps = 1e-16;
    std::vector<size_t> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return conf[a] > conf[b]; });

    std::vector<double> neg_conf(n);
    std::array<std::vector<double>, 10> recall, precision;
    std::array<double, 10> tpc{}, fpc{};
    for (size_t r = 0; r < n; ++r) {
        size_t i = order[r];
        neg_conf[r] = -conf[i];
        for (int t = 0; t < 10; ++t) {
            tpc[t] += tp[i][t] ? 1 : 0;
            fpc[t] += tp[i][t] ? 0 : 1;
            recall[t].push_back(tpc[t] / (n_labels + eps));
            precision[t].push_back(tpc[t] / (tpc[t] + fpc[t]));
        }
    }
    double ap_sum = 0;
    for (int t = 0; t < 10; ++t) {
        double ap = compute_ap(recall[t], precision[t]);
        if (t == 0) m.map50 = ap;
        ap_sum += ap;
    }
    m.map50_95 = ap_sum / 10.0;

    // P and R at the max of the smoothed F1 curve (IoU 0.5), as ultralytics reports them.
    std::vector<double> p_curve(1000), r_curve(1000), f1(1000);
    for (int k = 0; k < 1000; ++k) {
        double x = -(k / 999.0);
        r_curve[k] = np_interp(x, neg_conf, recall[0], 0.0, recall[0].back());
        p_curve[k] = np_interp(x, neg_conf, precision[0], 1.0, precision[0].back());
        f1[k] = 2 * p_curve[k] * r_curve[k] / (p_curve[k] + r_curve[k] + eps);
    }
    auto sm = smooth(f1, 0.1);
    size_t best = static_cast<size_t>(std::max_element(sm.begin(), sm.end()) - sm.begin());
    m.precision = p_curve[best];
    m.recall = r_curve[best];
    return m;
}

ImageMatches match_image(const torch::Tensor& boxes, const torch::Tensor& conf, const torch::Tensor& kpts,
                         const std::vector<std::array<double, 4>>& gt_boxes,
                         const std::vector<std::array<std::array<double, 3>, 8>>& gt_kpts) {
    ImageMatches out;
    // NMS(conf > 0.001, iou 0.7, max_det 300)
    auto cand = torch::nonzero(conf > 0.001).squeeze(-1);
    if (cand.numel() == 0) return out;
    if (cand.numel() > 30000) cand = cand.index_select(0, std::get<1>(conf.index_select(0, cand).topk(30000)));
    auto cb = boxes.index_select(0, cand).to(torch::kFloat32).contiguous();
    auto cc = conf.index_select(0, cand).to(torch::kFloat32).contiguous();
    auto ck = kpts.index_select(0, cand).to(torch::kFloat32).contiguous();
    std::vector<int64_t> keep = nms(cb, cc, 0.7, 300);

    auto cca = cc.accessor<float, 1>();
    std::vector<std::vector<double>> box_iou(gt_boxes.size()), oks(gt_boxes.size());
    if (!gt_boxes.empty() && !keep.empty()) {
        // Same float32 tensor maths as ultralytics box_iou / kpt_iou, so near-ties between
        // overlapping predictions resolve the same way.
        auto keep_t = torch::tensor(keep, torch::kLong);
        auto pb = cb.index_select(0, keep_t);                        // [P,4]
        auto pk = ck.index_select(0, keep_t);                        // [P,8,3]
        std::vector<float> gb_flat, gk_flat;
        for (size_t g = 0; g < gt_boxes.size(); ++g) {
            for (double v : gt_boxes[g]) gb_flat.push_back(static_cast<float>(v));
            for (const auto& k : gt_kpts[g])
                for (double v : k) gk_flat.push_back(static_cast<float>(v));
        }
        const int64_t G = static_cast<int64_t>(gt_boxes.size());
        auto gb = torch::from_blob(gb_flat.data(), {G, 4}, torch::kFloat32).clone();
        auto gk = torch::from_blob(gk_flat.data(), {G, 8, 3}, torch::kFloat32).clone();

        auto a1 = gb.unsqueeze(1).slice(2, 0, 2), a2 = gb.unsqueeze(1).slice(2, 2, 4);
        auto b1 = pb.unsqueeze(0).slice(2, 0, 2), b2 = pb.unsqueeze(0).slice(2, 2, 4);
        auto inter = (torch::min(a2, b2) - torch::max(a1, b1)).clamp_min(0).prod(2);
        auto iou_t = inter / ((a2 - a1).prod(2) + (b2 - b1).prod(2) - inter + 1e-7);  // [G,P]

        auto area = ((gb.select(1, 2) - gb.select(1, 0)) * (gb.select(1, 3) - gb.select(1, 1))) * 0.53;  // xyxy2xywh w*h
        auto d = (gk.unsqueeze(1).select(3, 0) - pk.unsqueeze(0).select(3, 0)).pow(2) +
                 (gk.unsqueeze(1).select(3, 1) - pk.unsqueeze(0).select(3, 1)).pow(2);  // [G,P,8]
        auto sigma = torch::full({8}, 1.0f / kNumKeypoints, torch::kFloat32);
        auto kmask = gk.select(2, 2) != 0;  // [G,8]
        auto e = d / ((2 * sigma).pow(2) * (area.view({-1, 1, 1}) + 1e-7) * 2);
        auto oks_t = ((-e).exp() * kmask.unsqueeze(1)).sum(-1) / (kmask.sum(-1).unsqueeze(1) + 1e-7);  // [G,P]

        auto ia = iou_t.accessor<float, 2>();
        auto oa = oks_t.accessor<float, 2>();
        for (int64_t g = 0; g < G; ++g) {
            box_iou[g].resize(keep.size());
            oks[g].resize(keep.size());
            for (size_t p = 0; p < keep.size(); ++p) {
                box_iou[g][p] = ia[g][p];
                oks[g][p] = oa[g][p];
            }
        }
    }
    out.tp_box = match_predictions(box_iou, keep.size());
    out.tp_pose = match_predictions(oks, keep.size());
    for (int64_t k : keep) out.conf.push_back(cca[k]);
    return out;
}

ValResult validate(YoloPose8pt& model, PoseDataset& dataset, int imgsz, int batch_size, torch::Device device) {
    model->eval();
    torch::NoGradGuard no_grad;
    AugmentConfig cfg;
    cfg.imgsz = imgsz;
    std::mt19937 rng(0);  // unused for is_train=false

    std::vector<std::array<bool, 10>> tp_box, tp_pose;
    std::vector<double> confs;
    int64_t n_labels = 0;
    ValResult res;
    int64_t n_batches = 0;
    for (size_t start = 0; start < dataset.size(); start += batch_size) {
        std::vector<size_t> idx;
        for (size_t i = start; i < std::min(dataset.size(), start + static_cast<size_t>(batch_size)); ++i) idx.push_back(i);
        PoseBatch batch = dataset.get_batch(idx, cfg, /*is_train=*/false, rng);
        auto raw = model->forward(batch.images.to(device));

        LossOutput l = compute_loss(raw, batch.targets);
        res.loss_box += l.box.item<double>();
        res.loss_pose += l.pose.item<double>();
        res.loss_kobj += l.kobj.item<double>();
        res.loss_cls += l.cls.item<double>();
        res.loss_dfl += l.dfl.item<double>();
        n_batches++;

        DecodedPredictions dec = decode_predictions(raw);
        auto boxes = dec.boxes.to(torch::kCPU), conf = dec.conf.to(torch::kCPU), kpts = dec.kpts.to(torch::kCPU);
        auto tb = batch.targets.batch_idx.accessor<int64_t, 1>();
        auto tbox = batch.targets.bboxes.accessor<float, 2>();
        auto tk = batch.targets.keypoints.accessor<float, 3>();

        for (int64_t b = 0; b < static_cast<int64_t>(idx.size()); ++b) {
            // ground truth of this image (pixels)
            std::vector<std::array<double, 4>> gt_boxes;
            std::vector<std::array<std::array<double, 3>, 8>> gt_kpts;
            for (int64_t r = 0; r < batch.targets.batch_idx.size(0); ++r) {
                if (tb[r] != b) continue;
                double cx = tbox[r][0] * imgsz, cy = tbox[r][1] * imgsz, w = tbox[r][2] * imgsz, h = tbox[r][3] * imgsz;
                gt_boxes.push_back({cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2});
                std::array<std::array<double, 3>, 8> k{};
                for (int j = 0; j < 8; ++j) k[j] = {tk[r][j][0] * imgsz, tk[r][j][1] * imgsz, tk[r][j][2]};
                gt_kpts.push_back(k);
            }
            n_labels += static_cast<int64_t>(gt_boxes.size());

            ImageMatches m = match_image(boxes[b], conf[b], kpts[b], gt_boxes, gt_kpts);
            tp_box.insert(tp_box.end(), m.tp_box.begin(), m.tp_box.end());
            tp_pose.insert(tp_pose.end(), m.tp_pose.begin(), m.tp_pose.end());
            confs.insert(confs.end(), m.conf.begin(), m.conf.end());
        }
    }
    if (n_batches > 0) {
        res.loss_box /= n_batches;
        res.loss_pose /= n_batches;
        res.loss_kobj /= n_batches;
        res.loss_cls /= n_batches;
        res.loss_dfl /= n_batches;
    }
    res.box = ap_from_matches(tp_box, confs, n_labels);
    res.pose = ap_from_matches(tp_pose, confs, n_labels);
    res.fitness = res.box.map50_95 + res.pose.map50_95;
    return res;
}

std::vector<SampleEval> evaluate_dataset(YoloPose8pt& model, PoseDataset& dataset, int imgsz, int batch_size,
                                         torch::Device device, int max_visualize_samples) {
    model->eval();
    torch::NoGradGuard no_grad;
    AugmentConfig cfg;
    cfg.imgsz = imgsz;
    std::mt19937 rng(0);

    std::vector<SampleEval> results;
    results.reserve(dataset.size());
    for (size_t start = 0; start < dataset.size(); start += batch_size) {
        std::vector<size_t> idx;
        for (size_t i = start; i < std::min(dataset.size(), start + static_cast<size_t>(batch_size)); ++i) idx.push_back(i);
        PoseBatch batch = dataset.get_batch(idx, cfg, /*is_train=*/false, rng);
        auto images = batch.images.to(device);
        DecodedPredictions dec = decode_predictions(model->forward(images));
        auto best_idx = torch::argmax(dec.conf, 1).to(torch::kCPU);
        auto boxes = dec.boxes.to(torch::kCPU), conf = dec.conf.to(torch::kCPU), kpts = dec.kpts.to(torch::kCPU);
        auto tb = batch.targets.batch_idx.accessor<int64_t, 1>();
        auto tbox = batch.targets.bboxes.accessor<float, 2>();
        auto tk = batch.targets.keypoints.accessor<float, 3>();

        for (int64_t b = 0; b < static_cast<int64_t>(idx.size()); ++b) {
            int64_t ai = best_idx[b].item<int64_t>();
            SampleEval s;
            s.confidence = conf[b][ai].item<double>();
            std::array<double, 4> pred_box;
            for (int k = 0; k < 4; ++k) pred_box[k] = boxes[b][ai][k].item<double>();

            int64_t row = -1;  // first ground-truth object of this image
            for (int64_t r = 0; r < batch.targets.batch_idx.size(0); ++r)
                if (tb[r] == b) { row = r; break; }
            std::array<double, 4> gt_box{};
            if (row >= 0) {
                s.has_gt = true;
                double cx = tbox[row][0] * imgsz, cy = tbox[row][1] * imgsz, w = tbox[row][2] * imgsz, h = tbox[row][3] * imgsz;
                gt_box = {cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2};
                s.iou = iou_xyxy(pred_box, gt_box);
                s.correct = s.iou >= 0.5;
            }
            for (int k = 0; k < 8; ++k) {
                double px = kpts[b][ai][k][0].item<double>(), py = kpts[b][ai][k][1].item<double>();
                if (row >= 0) {
                    double gx = tk[row][k][0] * imgsz, gy = tk[row][k][1] * imgsz;
                    s.kpt_gt_visible[k] = tk[row][k][2] > 0;
                    s.kpt_error_px[k] = s.kpt_gt_visible[k] ? std::hypot(px - gx, py - gy) : -1.0;
                }
            }
            if (static_cast<int>(results.size()) < max_visualize_samples) {
                s.image = tensor_to_bgr(batch.images[b]);
                s.pred_box_norm = {pred_box[0] / imgsz, pred_box[1] / imgsz, pred_box[2] / imgsz, pred_box[3] / imgsz};
                s.gt_box_norm = {gt_box[0] / imgsz, gt_box[1] / imgsz, gt_box[2] / imgsz, gt_box[3] / imgsz};
                for (int k = 0; k < 8; ++k) {
                    s.pred_kpts_norm[k] = {kpts[b][ai][k][0].item<double>() / imgsz, kpts[b][ai][k][1].item<double>() / imgsz,
                                           kpts[b][ai][k][2].item<double>()};
                    if (row >= 0) s.gt_kpts_norm[k] = {tk[row][k][0], tk[row][k][1], tk[row][k][2]};
                }
            }
            results.push_back(std::move(s));
        }
    }
    return results;
}

std::vector<PRPoint> compute_pr_curve(const std::vector<SampleEval>& samples, double step) {
    std::vector<PRPoint> out;
    if (samples.empty()) return out;
    size_t total = samples.size();

    for (double t = 0.0; t <= 1.0 + 1e-9; t += step) {
        size_t predicted_positive = 0, tp = 0;
        for (const auto& s : samples) {
            if (s.confidence >= t) {
                predicted_positive++;
                if (s.correct) tp++;
            }
        }
        double precision = predicted_positive > 0 ? static_cast<double>(tp) / predicted_positive : 1.0;
        double recall = static_cast<double>(tp) / total;
        double f1 = (precision + recall) > 0 ? 2 * precision * recall / (precision + recall) : 0.0;
        out.push_back({t, precision, recall, f1});
    }
    return out;
}

cv::Mat render_prediction_contact_sheet(const std::vector<SampleEval>& samples, int max_images, int thumb_size) {
    std::vector<cv::Mat> thumbs;
    int n = std::min(static_cast<int>(samples.size()), max_images);

    for (int i = 0; i < n; ++i) {
        const SampleEval& s = samples[i];
        if (s.image.empty()) continue;
        cv::Mat img = s.image.clone();
        int size = img.cols;

        auto denorm = [&](double n) { return static_cast<int>(n * size); };

        cv::rectangle(img, {denorm(s.gt_box_norm[0]), denorm(s.gt_box_norm[1])},
                      {denorm(s.gt_box_norm[2]), denorm(s.gt_box_norm[3])}, cv::Scalar(0, 200, 0), 2);
        cv::rectangle(img, {denorm(s.pred_box_norm[0]), denorm(s.pred_box_norm[1])},
                      {denorm(s.pred_box_norm[2]), denorm(s.pred_box_norm[3])}, cv::Scalar(0, 220, 255), 2);

        for (const auto& [a, b] : kSkeleton) {
            if (s.gt_kpts_norm[a][2] > 0 && s.gt_kpts_norm[b][2] > 0) {
                cv::line(img, {denorm(s.gt_kpts_norm[a][0]), denorm(s.gt_kpts_norm[a][1])},
                         {denorm(s.gt_kpts_norm[b][0]), denorm(s.gt_kpts_norm[b][1])}, cv::Scalar(0, 200, 0), 1);
            }
            cv::line(img, {denorm(s.pred_kpts_norm[a][0]), denorm(s.pred_kpts_norm[a][1])},
                     {denorm(s.pred_kpts_norm[b][0]), denorm(s.pred_kpts_norm[b][1])}, cv::Scalar(0, 220, 255), 1);
        }
        for (int k = 0; k < 8; ++k) {
            if (s.gt_kpts_norm[k][2] > 0) {
                cv::circle(img, {denorm(s.gt_kpts_norm[k][0]), denorm(s.gt_kpts_norm[k][1])}, 4, cv::Scalar(0, 200, 0), -1);
            }
            cv::circle(img, {denorm(s.pred_kpts_norm[k][0]), denorm(s.pred_kpts_norm[k][1])}, 3, cv::Scalar(0, 220, 255), -1);
        }

        char conf_text[32];
        std::snprintf(conf_text, sizeof(conf_text), "conf %.2f iou %.2f", s.confidence, s.iou);
        cv::putText(img, conf_text, {6, 20}, cv::FONT_HERSHEY_SIMPLEX, 0.55,
                    s.correct ? cv::Scalar(0, 200, 0) : cv::Scalar(0, 0, 255), 2, cv::LINE_AA);

        cv::Mat thumb;
        cv::resize(img, thumb, cv::Size(thumb_size, thumb_size));
        thumbs.push_back(thumb);
    }

    if (thumbs.empty()) return cv::Mat();

    int cols = std::min(4, static_cast<int>(thumbs.size()));
    int rows = static_cast<int>(std::ceil(static_cast<double>(thumbs.size()) / cols));
    cv::Mat sheet(rows * thumb_size, cols * thumb_size, CV_8UC3, cv::Scalar(20, 20, 20));
    for (size_t i = 0; i < thumbs.size(); ++i) {
        int r = static_cast<int>(i) / cols, c = static_cast<int>(i) % cols;
        thumbs[i].copyTo(sheet(cv::Rect(c * thumb_size, r * thumb_size, thumb_size, thumb_size)));
    }
    return sheet;
}

}  // namespace rubik
