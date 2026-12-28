#include "rubik/sticker_hits.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <sstream>
#include <vector>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "rubik/cube_geometry.hpp"
#include "rubik/evaluate.hpp"

namespace fs = std::filesystem;

namespace rubik {

namespace {

constexpr int kLetterboxGrey = 114;
using Kpts = std::array<std::array<double, 3>, kCubeKeypoints>;

struct ImageScore {
    int hits = 0;
    double front_err = 0, back_err = 0, min_front_vis = 0;
    std::string failure;  // empty when all 9 stickers hit
};

bool is_image(const fs::path& p) {
    std::string ext = p.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return std::tolower(c); });
    return ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp" || ext == ".webp";
}

// First cube in a YOLO pose label file, as pixel keypoints.
std::optional<Kpts> read_first_label(const fs::path& path, int w, int h) {
    std::ifstream in(path);
    std::string line;
    while (std::getline(in, line)) {
        if (line.find_first_not_of(" \t\r\n") == std::string::npos) continue;
        std::istringstream iss(line);
        std::vector<double> vals;
        for (double v; iss >> v;) vals.push_back(v);
        if (vals.size() < 5 + 3 * kCubeKeypoints) return std::nullopt;
        Kpts kp;
        for (int i = 0; i < kCubeKeypoints; ++i) {
            // float32, as the Python script's np.array(..., dtype=np.float32).
            kp[i] = {static_cast<float>(vals[5 + 3 * i]) * static_cast<float>(w),
                     static_cast<float>(vals[6 + 3 * i]) * static_cast<float>(h), vals[7 + 3 * i]};
        }
        return kp;
    }
    return std::nullopt;
}

std::array<Point2, 4> quad(const Kpts& kp, const std::array<int, 4>& idx) {
    return {Point2{kp[idx[0]][0], kp[idx[0]][1]}, Point2{kp[idx[1]][0], kp[idx[1]][1]},
            Point2{kp[idx[2]][0], kp[idx[2]][1]}, Point2{kp[idx[3]][0], kp[idx[3]][1]}};
}

double dist(const Point2& a, const Point2& b) { return std::hypot(a.first - b.first, a.second - b.second); }

std::string classify(const Kpts& pred, const Kpts& gt) {
    auto pred_front = quad(pred, {0, 1, 2, 3});
    double best_err = std::numeric_limits<double>::infinity();
    std::string best;
    for (size_t face_i = 0; face_i < kCubeFaces.size(); ++face_i) {
        for (int direction : {1, -1}) {
            std::array<int, 4> ordered = kCubeFaces[face_i];
            if (direction < 0) std::reverse(ordered.begin(), ordered.end());
            for (int shift = 0; shift < 4; ++shift) {
                std::array<int, 4> idx;
                for (int k = 0; k < 4; ++k) idx[k] = ordered[(k + shift) % 4];
                auto cand = quad(gt, idx);
                double err = 0;
                for (int k = 0; k < 4; ++k) err += dist(cand[k], pred_front[k]);
                err /= 4;
                std::string kind = face_i == 0 && direction == 1 && shift == 0 ? "loose"
                                   : face_i == 0                                ? "rotated"
                                                                                : "other_face";
                if (err < best_err) {
                    best_err = err;
                    best = kind;
                }
            }
        }
    }
    return best;
}

ImageScore score_image(const Kpts& pred, const Kpts& gt, double hit_radius) {
    auto gt_front = quad(gt, {0, 1, 2, 3});
    auto pred_front = quad(pred, {0, 1, 2, 3});
    const double edge = std::max(1e-6, mean_edge_length(gt_front));
    const double sticker_w = edge / 3.0;
    auto gt_s = sticker_centres(gt_front);
    auto pr_s = sticker_centres(pred_front);
    ImageScore s;
    for (size_t i = 0; i < gt_s.size(); ++i) s.hits += dist(gt_s[i], pr_s[i]) <= hit_radius * sticker_w;
    for (int i = 0; i < 4; ++i) {
        s.front_err += dist({gt[i][0], gt[i][1]}, {pred[i][0], pred[i][1]});
        s.back_err += dist({gt[i + 4][0], gt[i + 4][1]}, {pred[i + 4][0], pred[i + 4][1]});
    }
    s.front_err /= 4 * edge;
    s.back_err /= 4 * edge;
    if (s.hits != 9) s.failure = classify(pred, gt);
    s.min_front_vis = std::min({pred[0][2], pred[1][2], pred[2][2], pred[3][2]});
    return s;
}

double round4(double v) { return std::nearbyint(v * 1e4) / 1e4; }

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return n % 2 ? v[n / 2] : (v[n / 2 - 1] + v[n / 2]) / 2.0;
}

nlohmann::ordered_json block(const std::vector<const ImageScore*>& items) {
    nlohmann::ordered_json b;
    b["images"] = items.size();
    if (items.empty()) return b;
    int hits = 0, nine = 0;
    double front = 0, back = 0;
    std::vector<double> fronts;
    nlohmann::ordered_json failures = nlohmann::ordered_json::object();
    for (const auto* r : items) {
        hits += r->hits;
        nine += r->hits == 9;
        front += r->front_err;
        back += r->back_err;
        fronts.push_back(r->front_err);
        if (!r->failure.empty()) {
            if (!failures.contains(r->failure)) failures[r->failure] = 0;
            failures[r->failure] = failures[r->failure].get<int>() + 1;
        }
    }
    const double n = static_cast<double>(items.size());
    b["sticker_hit_rate"] = round4(hits / (9 * n));
    b["all_nine_rate"] = round4(nine / n);
    b["front_err_mean"] = round4(front / n);
    b["front_err_median"] = round4(median(fronts));
    b["back_err_mean"] = round4(back / n);
    b["failures"] = failures;
    return b;
}

}  // namespace

void load_any_checkpoint(YoloPose8pt& model, const fs::path& path) {
    try {
        torch::load(model, path.string());
        return;
    } catch (const c10::Error&) {
    }
    StateLoadReport r;
    try {
        r = load_state_pickle(model, path);
    } catch (const c10::Error&) {
        throw std::runtime_error(path.string() +
                                 " is neither a train_cube_pose_8pt checkpoint nor a {name: tensor} pickle. For an "
                                 "Ultralytics best.pt, convert it first: python tools/ultralytics_to_cpp.py "
                                 "--weights best.pt --output best_cpp.pt");
    }
    if (!r.shape_mismatch.empty() || !r.missing.empty()) {
        throw std::runtime_error(path.string() + " is not a complete 8-keypoint checkpoint (" +
                                 std::to_string(r.shape_mismatch.size()) + " shape mismatches, " +
                                 std::to_string(r.missing.size()) + " missing tensors)");
    }
}

nlohmann::ordered_json evaluate_sticker_hits(YoloPose8pt& model, const fs::path& model_path, const fs::path& data,
                                             const std::string& split, int imgsz, double hit_radius,
                                             torch::Device device) {
    torch::NoGradGuard no_grad;
    model->eval();
    model->to(device);
    const fs::path image_dir = data / "images" / split;
    const fs::path label_dir = data / "labels" / split;

    std::vector<fs::path> paths;
    if (fs::exists(image_dir)) {
        for (const auto& e : fs::directory_iterator(image_dir)) {
            if (e.is_regular_file() && is_image(e.path())) paths.push_back(e.path());
        }
    }
    std::sort(paths.begin(), paths.end());

    std::map<std::string, ImageScore> per_image;  // sorted by name, like the Python dict
    for (const auto& img_path : paths) {
        fs::path label = label_dir / (img_path.stem().string() + ".txt");
        if (!fs::exists(label)) continue;
        cv::Mat image = cv::imread(img_path.string(), cv::IMREAD_COLOR);
        if (image.empty()) continue;
        const int h = image.rows, w = image.cols;
        auto gt = read_first_label(label, w, h);
        if (!gt) continue;

        // Letterbox exactly as the app: never upscale, Python round() (half to even).
        const double scale = std::max(h, w) <= imgsz ? 1.0 : static_cast<double>(imgsz) / std::max(h, w);
        const int cw = std::min(imgsz, std::max(1, static_cast<int>(std::nearbyint(w * scale))));
        const int ch = std::min(imgsz, std::max(1, static_cast<int>(std::nearbyint(h * scale))));
        cv::Mat resized = image;
        if (cw != w || ch != h) cv::resize(image, resized, {cw, ch}, 0, 0, cv::INTER_LINEAR);
        const int pad_x = (imgsz - cw) / 2, pad_y = (imgsz - ch) / 2;
        cv::Mat canvas(imgsz, imgsz, CV_8UC3, cv::Scalar::all(kLetterboxGrey));
        resized.copyTo(canvas(cv::Rect(pad_x, pad_y, cw, ch)));
        cv::Mat rgb;
        cv::cvtColor(canvas, rgb, cv::COLOR_BGR2RGB);
        auto x = torch::from_blob(rgb.data, {1, imgsz, imgsz, 3}, torch::kUInt8)
                     .permute({0, 3, 1, 2})
                     .to(torch::kFloat32)
                     .div(255.0)
                     .contiguous()
                     .to(device);

        auto dec = decode_predictions(model->forward(x));
        const int64_t best = dec.conf[0].argmax().item<int64_t>();
        auto k = dec.kpts[0][best].to(torch::kCPU);
        Kpts pred;
        for (int i = 0; i < kCubeKeypoints; ++i) {
            pred[i] = {(k[i][0].item<float>() - pad_x) / scale, (k[i][1].item<float>() - pad_y) / scale,
                       k[i][2].item<float>()};
        }
        per_image[img_path.filename().string()] = score_image(pred, *gt, hit_radius);
    }

    std::vector<const ImageScore*> all;
    std::map<std::string, std::vector<const ImageScore*>> subsets;
    for (const auto& [name, r] : per_image) {
        all.push_back(&r);
        auto pos = name.find("__");
        subsets[pos == std::string::npos ? "all" : name.substr(0, pos)].push_back(&r);
    }

    nlohmann::ordered_json report;
    report["model"] = model_path.string();
    report["data"] = data.string();
    report["split"] = split;
    report["imgsz"] = imgsz;
    report["overall"] = block(all);
    nlohmann::ordered_json by_source = nlohmann::ordered_json::object();
    for (const auto& [name, items] : subsets) by_source[name] = block(items);
    report["by_source"] = by_source;
    nlohmann::ordered_json pi = nlohmann::ordered_json::object();
    for (const auto& [name, r] : per_image) {
        pi[name] = {{"hits", r.hits},
                    {"front_err", r.front_err},
                    {"back_err", r.back_err},
                    {"failure", r.failure.empty() ? nlohmann::ordered_json(nullptr) : nlohmann::ordered_json(r.failure)},
                    {"min_front_vis", r.min_front_vis}};
    }
    report["per_image"] = pi;
    return report;
}

void print_sticker_report(const nlohmann::ordered_json& report) {
    const auto& o = report["overall"];
    std::cout << "\nSticker-hit report: " << report["model"].get<std::string>() << " on "
              << report["split"].get<std::string>() << " at " << report["imgsz"].get<int>() << " px\n";
    if (o["images"].get<size_t>() == 0) {
        std::cout << "  no labelled images found\n";
        return;
    }
    auto pct = [](double v) {
        std::ostringstream s;
        s << std::fixed << std::setprecision(1) << v * 100 << "%";
        return s.str();
    };
    std::cout << std::fixed << std::setprecision(3);
    std::cout << "  images " << o["images"].get<size_t>() << "  sticker hits " << pct(o["sticker_hit_rate"])
              << "  all 9 correct " << pct(o["all_nine_rate"]) << "  front err " << o["front_err_mean"].get<double>()
              << " (median " << o["front_err_median"].get<double>() << ") edges  back err "
              << o["back_err_mean"].get<double>() << "\n";
    std::cout << "  failures: " << o["failures"].dump() << "\n";
    for (const auto& [name, b] : report["by_source"].items()) {
        if (b["images"].get<size_t>() == 0) continue;
        std::cout << "  " << std::left << std::setw(12) << name << " n=" << std::setw(4) << b["images"].get<size_t>()
                  << std::right << " hits " << pct(b["sticker_hit_rate"]) << "  all-9 " << pct(b["all_nine_rate"])
                  << "  front err " << b["front_err_mean"].get<double>() << "\n";
    }
    std::cout << std::defaultfloat;
}

}  // namespace rubik
