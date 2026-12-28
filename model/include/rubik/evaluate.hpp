#pragma once

#include <array>
#include <vector>

#include <opencv2/core.hpp>
#include <torch/torch.h>

#include "rubik/dataset.hpp"
#include "rubik/loss.hpp"
#include "rubik/yolo_pose_8pt.hpp"

namespace rubik {

// ---------------------------------------------------------------------------------------
// Validation metrics, ported from ultralytics 8.4.x PoseValidator: per image, predictions
// above conf 0.001 go through NMS (IoU 0.7, max 300), are matched to the ground truth at
// IoU (boxes) / OKS (keypoints, sigma 1/8, area = box w*h*0.53) thresholds 0.50:0.05:0.95,
// and ap_per_class turns that into P, R, mAP50 and mAP50-95. Checkpoint selection uses
// ultralytics' fitness = box mAP50-95 + pose mAP50-95.
//
// One known difference: ultralytics validates with rectangular batches (each batch padded
// to its own aspect ratio); this validates on the square letterboxed imgsz input the app
// uses. Scores are therefore close to, but not exactly, what ultralytics prints.
// ---------------------------------------------------------------------------------------

struct DetectionMetrics {
    double precision = 0, recall = 0, map50 = 0, map50_95 = 0;
};

struct ValResult {
    DetectionMetrics box, pose;
    double fitness = 0;                               // box.map50_95 + pose.map50_95
    double loss_box = 0, loss_pose = 0, loss_kobj = 0, loss_cls = 0, loss_dfl = 0;  // means over batches
};

ValResult validate(YoloPose8pt& model, PoseDataset& dataset, int imgsz, int batch_size, torch::Device device);

// Building blocks, exposed for parity tests against ultralytics:
// BaseValidator.match_predictions (iou: [n_gt][n_pred]) -> per prediction, correct at IoU 0.50..0.95.
std::vector<std::array<bool, 10>> match_predictions(const std::vector<std::vector<double>>& iou, size_t n_pred);
// Greedy NMS like torchvision.ops.nms (suppress IoU > thr), boxes [n,4] xyxy float CPU, scores [n].
std::vector<int64_t> nms(const torch::Tensor& boxes, const torch::Tensor& scores, double iou_thr, int64_t max_det);
// One image: NMS(conf > 0.001, IoU 0.7, max 300), then box-IoU and OKS matching against its
// ground truth. boxes [A,4] xyxy px, conf [A], kpts [A,8,3] (CPU).
struct ImageMatches {
    std::vector<std::array<bool, 10>> tp_box, tp_pose;
    std::vector<double> conf;
};
ImageMatches match_image(const torch::Tensor& boxes, const torch::Tensor& conf, const torch::Tensor& kpts,
                         const std::vector<std::array<double, 4>>& gt_boxes,
                         const std::vector<std::array<std::array<double, 3>, 8>>& gt_kpts);
// ultralytics ap_per_class for one class.
// tp: [n_pred][10] correct flags, conf: [n_pred], n_labels: number of ground-truth objects.
DetectionMetrics ap_from_matches(const std::vector<std::array<bool, 10>>& tp, const std::vector<double>& conf,
                                 int64_t n_labels);

// ---------------------------------------------------------------------------------------
// Post-training graphs: the single highest-confidence anchor per image -- the same "one
// detection per image" convention pseudo_label_real_cube_images and the Flutter app use.
// ---------------------------------------------------------------------------------------

struct SampleEval {
    double confidence = 0.0;  // sigmoid(cls) of the chosen anchor
    double iou = 0.0;         // predicted vs GT box IoU, pixel space (0 if the image has no GT)
    bool correct = false;     // iou >= 0.5
    bool has_gt = false;
    std::array<double, 8> kpt_error_px{};   // pixel distance from GT, per keypoint
    std::array<bool, 8> kpt_gt_visible{};   // whether that GT keypoint had v > 0 (error only meaningful if true)

    // Only populated for the first few samples (for the prediction contact sheet).
    cv::Mat image;                                  // BGR, imgsz x imgsz
    std::array<double, 4> pred_box_norm{};           // x1,y1,x2,y2 normalized to imgsz
    std::array<double, 4> gt_box_norm{};
    std::array<std::array<double, 3>, 8> pred_kpts_norm{};  // x,y normalized, v = confidence
    std::array<std::array<double, 3>, 8> gt_kpts_norm{};
};

std::vector<SampleEval> evaluate_dataset(YoloPose8pt& model, PoseDataset& dataset, int imgsz, int batch_size,
                                         torch::Device device, int max_visualize_samples = 12);

struct PRPoint {
    double threshold, precision, recall, f1;
};
// Precision/recall/F1 of the top detection per image as a function of confidence threshold.
std::vector<PRPoint> compute_pr_curve(const std::vector<SampleEval>& samples, double step = 0.05);

// Contact sheet: GT (green) vs predicted (yellow) box + keypoints, one panel per sample.
cv::Mat render_prediction_contact_sheet(const std::vector<SampleEval>& samples, int max_images = 12,
                                        int thumb_size = 220);

// Decoded eval-mode predictions for a batch: boxes [B,A,4] xyxy px, conf [B,A],
// kpts [B,A,8,3] (x, y px, visibility sigmoid). Same decode as ultralytics' Pose head.
struct DecodedPredictions {
    torch::Tensor boxes, conf, kpts;
};
DecodedPredictions decode_predictions(const PoseRawOutput& raw);

}  // namespace rubik
