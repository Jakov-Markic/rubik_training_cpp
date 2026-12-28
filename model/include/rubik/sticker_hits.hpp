#pragma once

#include <filesystem>
#include <string>

#include <nlohmann/json.hpp>

#include "rubik/yolo_pose_8pt.hpp"

// Port of rubik_training/evaluate_sticker_hits.py: an app-realistic accuracy report.
//
// Runs the model with the same preprocessing the Flutter app uses (RubikDetector in
// solve_my_cube/lib/services/detector_service.dart): long side scaled to imgsz (never
// upscaled), centred letterbox filled with grey 114, RGB / 255, the highest-confidence
// anchor, then the letterbox undone. For each image the 3x3 sticker centres of the
// predicted and the labelled front face are compared; a sticker is a "hit" when the
// predicted centre is within hit_radius sticker widths of the labelled one.
//
// Failures are classified by matching the predicted front quad against all 6 labelled
// faces, 4 rotations and 2 directions:
//   rotated    = right face, kp0 on a different corner (the app's grid turns 90/180/270)
//   other_face = the model called a different face "front" (typical near 45 deg views)
//   loose      = right face and order, corners just not precise enough
//
// The report has the same JSON layout as the Python script's.

namespace rubik {

nlohmann::ordered_json evaluate_sticker_hits(YoloPose8pt& model, const std::filesystem::path& model_path,
                                             const std::filesystem::path& data, const std::string& split,
                                             int imgsz, double hit_radius, torch::Device device);

void print_sticker_report(const nlohmann::ordered_json& report);

// Loads a checkpoint written by train_cube_pose_8pt (torch::save) or, failing that, a
// {name: tensor} pickle from tools/ultralytics_to_cpp.py (e.g. a Python-trained best.pt).
void load_any_checkpoint(YoloPose8pt& model, const std::filesystem::path& path);

}  // namespace rubik
