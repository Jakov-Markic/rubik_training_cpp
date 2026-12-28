// App-realistic accuracy report for a cube-pose checkpoint: would the app sample the right
// stickers? Port of rubik_training/evaluate_sticker_hits.py -- see rubik/sticker_hits.hpp.
//
// Usage:
//   evaluate_sticker_hits --model runs_cpp/pose/<name>/weights/best.pt --data <pose dataset> [--split test]
// --model also takes a Python-trained best.pt converted by tools/ultralytics_to_cpp.py, so
// both trainers' models can be scored by the same code. (.tflite files: use the Python script.)

#include <fstream>
#include <iostream>

#include <CLI11.hpp>

#include "rubik/sticker_hits.hpp"

namespace fs = std::filesystem;

int main(int argc, char** argv) {
    CLI::App app{"App-realistic sticker-hit report for a cube-pose checkpoint."};
    fs::path model_path, data, json_path;
    std::string split = "val", device_str = "cpu";
    int imgsz = 320;
    double hit_radius = 0.5;
    app.add_option("--model", model_path, "best.pt from train_cube_pose_8pt, or a tools/ultralytics_to_cpp.py pickle")
        ->required();
    app.add_option("--data", data, "YOLO pose dataset root (has images/<split>, labels/<split>)")->required();
    app.add_option("--split", split);
    app.add_option("--imgsz", imgsz, "Model input size, as RubikDetector.inputSize");
    app.add_option("--hit-radius", hit_radius, "Hit radius in sticker widths");
    app.add_option("--json", json_path, "Write the full report here");
    app.add_option("--device", device_str, "'cpu' or a CUDA device index");
    CLI11_PARSE(app, argc, argv);

    try {
        torch::Device device = device_str == "cpu" ? torch::Device(torch::kCPU)
                                                   : torch::Device(torch::kCUDA, std::stoi(device_str));
        rubik::YoloPose8pt model;
        rubik::load_any_checkpoint(model, model_path);
        auto report = rubik::evaluate_sticker_hits(model, model_path, data, split, imgsz, hit_radius, device);
        rubik::print_sticker_report(report);
        if (!json_path.empty()) {
            std::ofstream(json_path) << report.dump(1);
            std::cout << "Wrote " << json_path.string() << std::endl;
        }
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}
