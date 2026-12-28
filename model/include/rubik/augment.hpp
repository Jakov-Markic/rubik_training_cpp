#pragma once

#include <array>
#include <random>
#include <vector>

#include <opencv2/core.hpp>

// Training augmentation, ported from ultralytics 8.4.x data/augment.py v8_transforms() --
// the pipeline train_cube_pose_8pt.py trains with:
//
//   load_resized (long side -> imgsz)
//   -> Mosaic (p = mosaic, 4 images on a 2*imgsz canvas, all their cubes kept)
//   -> RandomPerspective (rotate/scale/shear/perspective/translate to imgsz x imgsz,
//      drops boxes that became too small, out-of-frame keypoints get v = 0)
//   -> blur / JPEG (train_cube_pose_8pt.py --blur-p: the Albumentations MotionBlur,
//      GaussianBlur and ImageCompression it passes to ultralytics, which runs them here)
//   -> RandomHSV (lookup tables, hue wraps around)
//   -> RandomFlip vertical, RandomFlip horizontal (only with a flip_idx)
//
// MixUp/CutMix/CopyPaste are 0 in the Python configuration, so they are not ported. The
// blur / JPEG step follows albumentations 2.0.8's maths but draws its random numbers from
// this trainer's own generator, so it is the same distribution, not the same pixels.
// `erasing` is only used by ultralytics for classification, so it is accepted and ignored.
//
// All coordinates on PoseSample are pixels of its own image.

namespace rubik {

struct Instance {
    std::array<double, 4> box{};                       // x1, y1, x2, y2 (pixels)
    std::array<std::array<double, 3>, 8> kpts{};       // x, y (pixels), v (0 = not labelled / out of frame)
};

struct PoseSample {
    cv::Mat image;  // BGR uint8
    std::vector<Instance> instances;
};

struct AugmentConfig {
    // Defaults = train_cube_pose_8pt.py v8 defaults.
    int imgsz = 320;
    double degrees = 25.0, translate = 0.08, scale = 0.4, shear = 2.0;
    double perspective = 0.0005;
    double mosaic_prob = 0.15;
    double mixup_prob = 0.0;  // accepted for CLI parity; not implemented (0 in the Python config)
    double hsv_h = 0.015, hsv_s = 0.5, hsv_v = 0.45;
    double fliplr = 0.5, flipud = 0.0;
    // Probability of motion blur and of JPEG compression; Gaussian blur uses blur_p / 2.
    double blur_p = 0.15;
    std::vector<int> flip_idx;  // keypoint permutation applied on a flip (data.yaml flip_idx)
    double erasing_prob = 0.1;  // accepted for CLI parity; ultralytics ignores it for pose
};

// ultralytics BaseDataset.load_image(rect_mode=True): scale so the long side equals imgsz
// (up or down), new size = min(ceil(side * r), imgsz), INTER_LINEAR. Labels come in
// normalised to the original image and are returned in pixels of the resized one.
PoseSample load_resized(const cv::Mat& image_bgr, const std::vector<Instance>& instances_norm, int imgsz);

// ultralytics LetterBox(new_shape=(imgsz, imgsz)) on an already-resized sample: centred,
// grey 114 padding. Used for validation and evaluation (what the app does too).
PoseSample letterbox_square(const PoseSample& in, int imgsz);

// ultralytics Mosaic(n=4): random centre in [imgsz/2, 3*imgsz/2), the four samples (first one
// is the "main" image) placed around it on a grey 2*imgsz canvas. Instances are shifted,
// clipped to the canvas (keypoints outside get v = 0) and zero-area boxes dropped.
PoseSample apply_mosaic(const std::array<const PoseSample*, 4>& samples, int imgsz, std::mt19937& rng);

// ultralytics RandomPerspective with size=(imgsz, imgsz): M = T * S * R * P * C (C centres
// the input image, T moves it to (0.5 +- translate) * imgsz). warpPerspective when
// perspective != 0, otherwise warpAffine, grey 114 border. Boxes are re-fitted to their
// transformed corners and clipped; boxes failing ultralytics' box_candidates (w or h <= 2 px,
// area < 10% of the scaled original, aspect >= 100) are removed with their keypoints.
PoseSample apply_random_perspective(const PoseSample& in, const AugmentConfig& cfg, std::mt19937& rng);

// train_cube_pose_8pt.py's Albumentations list, applied in order with their own odds:
//   MotionBlur(blur_limit=(3, 9), p=blur_p)       line kernel, any angle, biased / shifted
//   GaussianBlur(blur_limit=(3, 7), p=blur_p / 2)  sigma U(0.5, 3), separable kernel
//   ImageCompression(quality_range=(40, 95), p=blur_p)  JPEG encode + decode
// Pixels only: boxes and keypoints are unchanged.
void apply_blur_and_jpeg(cv::Mat& image, const AugmentConfig& cfg, std::mt19937& rng);

// ultralytics RandomHSV: per-image gains r = U(-1,1) * (h, s, v); hue LUT (x + r_h*180) mod 180,
// saturation/value LUTs clip(x * (1 + r)), saturation 0 stays 0.
void apply_hsv_jitter(cv::Mat& image, const AugmentConfig& cfg, std::mt19937& rng);

// ultralytics RandomFlip (vertical with flipud, then horizontal with fliplr). Keypoints are
// re-ordered with cfg.flip_idx; without a flip_idx flips are disabled, as in ultralytics.
void apply_random_flips(PoseSample& sample, const AugmentConfig& cfg, std::mt19937& rng);

}  // namespace rubik
