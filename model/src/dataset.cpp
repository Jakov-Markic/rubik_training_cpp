#include "rubik/dataset.hpp"

#include <algorithm>
#include <fstream>
#include <iostream>
#include <regex>
#include <set>
#include <sstream>
#include <stdexcept>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace rubik {

namespace fs = std::filesystem;

namespace {

// Parses a YOLO-pose label file the way ultralytics verify_image_label does. Returns false
// (with a reason) for a label ultralytics would reject; `rows` is empty for background.
bool parse_label_file(const fs::path& path, int num_keypoints, std::vector<std::vector<double>>& rows,
                      std::string& reason) {
    rows.clear();
    std::ifstream in(path);
    if (!in) return true;  // missing label file -> background image
    std::string line;
    const size_t cols = 5 + 3 * static_cast<size_t>(num_keypoints);
    while (std::getline(in, line)) {
        std::istringstream ss(line);
        std::vector<double> row;
        double v;
        while (ss >> v) row.push_back(v);
        if (row.empty()) continue;
        if (row.size() != cols) {
            reason = "labels require " + std::to_string(cols) + " columns each";
            return false;
        }
        rows.push_back(std::move(row));
    }
    for (const auto& row : rows) {
        for (int k = 0; k < num_keypoints; ++k) {
            if (row[5 + 3 * k] > 1.01 || row[5 + 3 * k + 1] > 1.01) {
                reason = "non-normalized or out of bounds keypoint coordinates";
                return false;
            }
        }
        for (double x : row) {
            if (x < -0.01) {
                reason = "negative class labels or coordinate";
                return false;
            }
        }
        if (row[0] >= 1) {
            reason = "label class exceeds dataset class count 1";
            return false;
        }
    }
    std::sort(rows.begin(), rows.end());
    rows.erase(std::unique(rows.begin(), rows.end()), rows.end());  // duplicate rows removed
    return true;
}

torch::Tensor image_to_tensor(const cv::Mat& bgr) {
    cv::Mat rgb;
    cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
    rgb.convertTo(rgb, CV_32FC3, 1.0 / 255.0);
    torch::Tensor t = torch::from_blob(rgb.data, {rgb.rows, rgb.cols, 3}, torch::kFloat32).clone();
    return t.permute({2, 0, 1}).contiguous();  // [3, H, W]
}

}  // namespace

std::vector<int> read_flip_idx(const fs::path& dataset_root) {
    std::ifstream in(dataset_root / "data.yaml");
    std::string line;
    static const std::regex re(R"(^\s*flip_idx\s*:\s*\[([^\]]*)\])");
    while (std::getline(in, line)) {
        std::smatch m;
        if (std::regex_search(line, m, re)) {
            std::vector<int> idx;
            std::string body = m[1];
            std::replace(body.begin(), body.end(), ',', ' ');
            std::istringstream ss(body);
            int v;
            while (ss >> v) idx.push_back(v);
            return idx;
        }
    }
    return {};
}

PoseDataset::PoseDataset(const fs::path& dataset_root, const std::string& split, int num_keypoints)
    : num_keypoints_(num_keypoints) {
    if (num_keypoints != 8) throw std::runtime_error("PoseDataset supports 8 keypoints");
    fs::path images_dir = dataset_root / "images" / split;
    fs::path labels_dir = dataset_root / "labels" / split;
    if (!fs::exists(images_dir)) throw std::runtime_error("Images dir not found: " + images_dir.string());

    static const std::set<std::string> kImageExts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"};
    std::vector<fs::path> image_paths;
    for (const auto& entry : fs::directory_iterator(images_dir)) {
        if (!entry.is_regular_file()) continue;
        std::string ext = entry.path().extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
        if (kImageExts.count(ext)) image_paths.push_back(entry.path());
    }
    std::sort(image_paths.begin(), image_paths.end());

    int skipped = 0, background = 0;
    for (const auto& img_path : image_paths) {
        fs::path label_path = labels_dir / (img_path.stem().string() + ".txt");
        std::vector<std::vector<double>> rows;
        std::string reason;
        if (!parse_label_file(label_path, num_keypoints, rows, reason)) {
            std::cerr << "WARNING: " << img_path.string() << ": ignoring corrupt image/label: " << reason << std::endl;
            skipped++;
            continue;
        }
        Entry e;
        e.image_path = img_path;
        for (const auto& r : rows) {
            Instance inst;
            inst.box = {r[1] - r[3] / 2, r[2] - r[4] / 2, r[1] + r[3] / 2, r[2] + r[4] / 2};
            for (int k = 0; k < 8; ++k) inst.kpts[k] = {r[5 + 3 * k], r[5 + 3 * k + 1], r[5 + 3 * k + 2]};
            e.instances.push_back(inst);
        }
        if (e.instances.empty()) background++;
        entries_.push_back(std::move(e));
    }
    if (entries_.empty()) {
        throw std::runtime_error("No images found under " + images_dir.string());
    }
    if (skipped || background) {
        std::cout << split << ": " << entries_.size() << " images, " << background << " backgrounds, " << skipped
                  << " corrupt (skipped)" << std::endl;
    }
}

void PoseDataset::set_mosaic_buffer(size_t batch_size) {
    max_buffer_ = std::min({entries_.size(), batch_size * 8, static_cast<size_t>(1000)});
}

PoseSample PoseDataset::load_resized_sample(size_t idx, int imgsz) const {
    const Entry& e = entries_[idx];
    cv::Mat img = cv::imread(e.image_path.string(), cv::IMREAD_COLOR);
    if (img.empty()) throw std::runtime_error("Could not read image: " + e.image_path.string());
    return load_resized(img, e.instances, imgsz);
}

const PoseSample& PoseDataset::load_buffered(size_t idx, int imgsz) {
    if (imgsz != cache_imgsz_) {
        cache_.clear();
        buffer_.clear();
        cache_imgsz_ = imgsz;
    }
    auto it = cache_.find(idx);
    if (it != cache_.end()) return it->second;
    auto& stored = cache_[idx] = load_resized_sample(idx, imgsz);
    buffer_.push_back(idx);
    if (buffer_.size() > 1 && buffer_.size() >= std::max<size_t>(max_buffer_, 1)) {
        size_t j = buffer_.front();
        buffer_.pop_front();
        if (j != idx) cache_.erase(j);
    }
    return stored;
}

PoseSample PoseDataset::load_letterboxed(size_t idx, int imgsz) const {
    return letterbox_square(load_resized_sample(idx, imgsz), imgsz);
}

PoseBatch PoseDataset::get_batch(const std::vector<size_t>& indices, const AugmentConfig& cfg, bool is_train,
                                 std::mt19937& rng) {
    std::vector<torch::Tensor> images;
    std::vector<int64_t> batch_idx;
    std::vector<float> boxes, kpts;
    images.reserve(indices.size());
    std::uniform_real_distribution<double> prob(0.0, 1.0);

    for (size_t bi = 0; bi < indices.size(); ++bi) {
        size_t idx = indices[bi];
        PoseSample sample;
        if (is_train) {
            PoseSample main = load_buffered(idx, cfg.imgsz);  // copies share pixel data
            if (cfg.mosaic_prob > 0 && prob(rng) <= cfg.mosaic_prob) {
                std::array<PoseSample, 4> parts;
                parts[0] = main;
                std::uniform_int_distribution<size_t> pick(0, buffer_.empty() ? entries_.size() - 1 : buffer_.size() - 1);
                std::array<size_t, 3> others;
                for (auto& o : others) o = buffer_.empty() ? pick(rng) : buffer_[pick(rng)];
                for (int k = 0; k < 3; ++k) parts[k + 1] = load_buffered(others[k], cfg.imgsz);
                sample = apply_mosaic({&parts[0], &parts[1], &parts[2], &parts[3]}, cfg.imgsz, rng);
            } else {
                sample = main;
            }
            sample = apply_random_perspective(sample, cfg, rng);
            apply_blur_and_jpeg(sample.image, cfg, rng);
            apply_hsv_jitter(sample.image, cfg, rng);
            apply_random_flips(sample, cfg, rng);
        } else {
            sample = letterbox_square(load_resized_sample(idx, cfg.imgsz), cfg.imgsz);
        }

        const double W = sample.image.cols, H = sample.image.rows;
        for (const auto& inst : sample.instances) {
            batch_idx.push_back(static_cast<int64_t>(bi));
            const auto& b = inst.box;
            boxes.insert(boxes.end(), {static_cast<float>((b[0] + b[2]) / 2 / W), static_cast<float>((b[1] + b[3]) / 2 / H),
                                       static_cast<float>((b[2] - b[0]) / W), static_cast<float>((b[3] - b[1]) / H)});
            for (const auto& k : inst.kpts) {
                kpts.insert(kpts.end(), {static_cast<float>(k[0] / W), static_cast<float>(k[1] / H), static_cast<float>(k[2])});
            }
        }
        images.push_back(image_to_tensor(sample.image));
    }

    PoseBatch batch;
    batch.images = torch::stack(images, 0);
    const int64_t N = static_cast<int64_t>(batch_idx.size());
    if (N == 0) {
        batch.targets.batch_idx = torch::zeros({0}, torch::kLong);
        batch.targets.bboxes = torch::zeros({0, 4});
        batch.targets.keypoints = torch::zeros({0, 8, 3});
    } else {
        batch.targets.batch_idx = torch::from_blob(batch_idx.data(), {N}, torch::kLong).clone();
        batch.targets.bboxes = torch::from_blob(boxes.data(), {N, 4}, torch::kFloat32).clone();
        batch.targets.keypoints = torch::from_blob(kpts.data(), {N, 8, 3}, torch::kFloat32).clone();
    }
    return batch;
}

}  // namespace rubik
