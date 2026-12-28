#pragma once

#include <deque>
#include <filesystem>
#include <random>
#include <unordered_map>
#include <vector>

#include <torch/torch.h>

#include "rubik/augment.hpp"
#include "rubik/loss.hpp"

namespace rubik {

struct PoseBatch {
    torch::Tensor images;  // [N, 3, imgsz, imgsz] float32 RGB, 0..1
    PoseTargets targets;   // one row per object (0..n per image), ultralytics layout
};

// Reads `flip_idx: [..]` from <dataset_root>/data.yaml if present (empty otherwise).
std::vector<int> read_flip_idx(const std::filesystem::path& dataset_root);

// Loads a YOLO-pose dataset directory (images/<split>, labels/<split>) as ultralytics'
// YOLODataset does: every label row is an object (an image may hold several, or none --
// a missing/empty label file is a background image), rows are checked like
// verify_image_label (29 columns, keypoint x/y <= 1.01, nothing < -0.01, class 0,
// duplicate rows removed) and images with a bad label are skipped with a warning.
class PoseDataset {
public:
    PoseDataset(const std::filesystem::path& dataset_root, const std::string& split, int num_keypoints = 8);

    size_t size() const { return entries_.size(); }

    // Size of the recently-loaded-image buffer mosaic draws its 3 extra images from
    // (ultralytics: min(n, batch * 8, 1000)). 0 = draw from the whole dataset.
    void set_mosaic_buffer(size_t batch_size);

    // is_train=true runs the augmentation pipeline (augment.hpp); false only resizes and
    // letterboxes to a square imgsz canvas (validation / evaluation).
    PoseBatch get_batch(const std::vector<size_t>& indices, const AugmentConfig& cfg, bool is_train, std::mt19937& rng);

    // Resized + letterboxed sample (no augmentation), e.g. for visualisation.
    PoseSample load_letterboxed(size_t idx, int imgsz) const;

private:
    struct Entry {
        std::filesystem::path image_path;
        std::vector<Instance> instances;  // normalised to the original image
    };
    std::vector<Entry> entries_;
    int num_keypoints_;

    // ultralytics keeps recently loaded (resized) images in RAM and picks mosaic partners from them.
    size_t max_buffer_ = 0;
    std::deque<size_t> buffer_;
    std::unordered_map<size_t, PoseSample> cache_;
    int cache_imgsz_ = -1;

    PoseSample load_resized_sample(size_t idx, int imgsz) const;
    const PoseSample& load_buffered(size_t idx, int imgsz);
};

}  // namespace rubik
