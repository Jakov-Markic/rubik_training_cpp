#pragma once

#include <torch/torch.h>

#include "rubik/yolo_pose_8pt.hpp"

// Port of ultralytics 8.4.x v8PoseLoss (utils/loss.py) for nc=1, 8 keypoints, including its
// TaskAlignedAssigner (utils/tal.py, topk=10, alpha=0.5, beta=6.0). This is the loss
// train_cube_pose_8pt.py trains with, reproduced term by term:
//
//   box  = sum((1 - CIoU(pred, gt)) * w) / sum(target_scores)        * 7.5
//   pose = KeypointLoss (OKS with sigma = 1/8 per keypoint, area = box w*h)  * 12
//   kobj = BCE(keypoint visibility logits, v > 0)                      * 1
//   cls  = sum(BCE(cls logits, soft TAL target scores)) / sum(target_scores) * 0.5
//   dfl  = sum(DFL(box distribution, ltrb target) * w) / sum(target_scores)  * 1.5
//   total = (box + pose + kobj + cls + dfl) * batch_size
//
// where w = the assigner's normalised alignment score of each positive anchor. Images may
// hold any number of cubes (mosaic produces up to 4) or none (background), exactly as in
// ultralytics. tools/parity/ checks the result numerically against ultralytics itself.

namespace rubik {

struct LossWeights {
    double box = 7.5;
    double cls = 0.5;
    double dfl = 1.5;
    double pose = 12.0;
    double kobj = 1.0;
};

// Ground truth for one batch, in ultralytics' flat layout: one row per object.
struct PoseTargets {
    torch::Tensor batch_idx;  // [N] int64, which image of the batch the object belongs to
    torch::Tensor bboxes;     // [N, 4] float, cx, cy, w, h normalised to the input size
    torch::Tensor keypoints;  // [N, 8, 3] float, x, y normalised to the input size, then v (0 = not labelled)
};

struct LossOutput {
    torch::Tensor total;                       // what backward() is called on (already * batch size)
    torch::Tensor box, pose, kobj, cls, dfl;  // gain-weighted components, as ultralytics logs them
};

// raw: the model's training-mode output. The input resolution is taken from the feature
// maps (stride-8 level size * 8), so non-square inputs work like in ultralytics.
LossOutput compute_loss(const PoseRawOutput& raw, const PoseTargets& targets, const LossWeights& weights = {});

}  // namespace rubik
