#include "rubik/augment.hpp"

#include <algorithm>
#include <cmath>

#include <opencv2/geometry/2d.hpp>  // OpenCV 5: getRotationMatrix2D moved out of imgproc.hpp
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace rubik {

namespace {

constexpr double kPadValue = 114.0;

double uniform(std::mt19937& rng, double lo, double hi) { return std::uniform_real_distribution<double>(lo, hi)(rng); }

void shift_instances(std::vector<Instance>& instances, double dx, double dy) {
    for (auto& inst : instances) {
        inst.box[0] += dx;
        inst.box[2] += dx;
        inst.box[1] += dy;
        inst.box[3] += dy;
        for (auto& k : inst.kpts) {
            k[0] += dx;
            k[1] += dy;
        }
    }
}

// ultralytics Instances.clip(w, h): boxes clipped to the image, keypoints outside it get
// v = 0 and are then clipped too.
void clip_instances(std::vector<Instance>& instances, double w, double h) {
    for (auto& inst : instances) {
        inst.box[0] = std::clamp(inst.box[0], 0.0, w);
        inst.box[2] = std::clamp(inst.box[2], 0.0, w);
        inst.box[1] = std::clamp(inst.box[1], 0.0, h);
        inst.box[3] = std::clamp(inst.box[3], 0.0, h);
        for (auto& k : inst.kpts) {
            if (k[0] < 0 || k[0] > w || k[1] < 0 || k[1] > h) k[2] = 0.0;
            k[0] = std::clamp(k[0], 0.0, w);
            k[1] = std::clamp(k[1], 0.0, h);
        }
    }
}

void remove_zero_area(std::vector<Instance>& instances) {
    instances.erase(std::remove_if(instances.begin(), instances.end(),
                                   [](const Instance& i) {
                                       return (i.box[2] - i.box[0]) * (i.box[3] - i.box[1]) <= 0.0;
                                   }),
                    instances.end());
}

cv::Point2d transform(const cv::Matx33d& M, double x, double y, bool divide) {
    double tx = M(0, 0) * x + M(0, 1) * y + M(0, 2);
    double ty = M(1, 0) * x + M(1, 1) * y + M(1, 2);
    if (!divide) return {tx, ty};
    double tz = M(2, 0) * x + M(2, 1) * y + M(2, 2);
    return {tx / tz, ty / tz};
}

}  // namespace

PoseSample load_resized(const cv::Mat& image_bgr, const std::vector<Instance>& instances_norm, int imgsz) {
    int w0 = image_bgr.cols, h0 = image_bgr.rows;
    double r = static_cast<double>(imgsz) / std::max(w0, h0);
    PoseSample out;
    if (r != 1.0) {
        int w = std::min(static_cast<int>(std::ceil(w0 * r)), imgsz);
        int h = std::min(static_cast<int>(std::ceil(h0 * r)), imgsz);
        cv::resize(image_bgr, out.image, cv::Size(w, h), 0, 0, cv::INTER_LINEAR);
    } else {
        out.image = image_bgr.clone();
    }
    double w = out.image.cols, h = out.image.rows;
    out.instances = instances_norm;
    for (auto& inst : out.instances) {
        inst.box[0] *= w;
        inst.box[2] *= w;
        inst.box[1] *= h;
        inst.box[3] *= h;
        for (auto& k : inst.kpts) {
            k[0] *= w;
            k[1] *= h;
        }
    }
    return out;
}

PoseSample letterbox_square(const PoseSample& in, int imgsz) {
    // The sample is already resized (long side == imgsz), so LetterBox only pads.
    double dw = (imgsz - in.image.cols) / 2.0, dh = (imgsz - in.image.rows) / 2.0;
    // ultralytics: top = round(dh - 0.1), left = round(dw - 0.1) -> floor for .0/.5 values
    int left = static_cast<int>(std::floor(dw)), top = static_cast<int>(std::floor(dh));
    PoseSample out;
    out.image = cv::Mat(imgsz, imgsz, CV_8UC3, cv::Scalar::all(kPadValue));
    in.image.copyTo(out.image(cv::Rect(left, top, in.image.cols, in.image.rows)));
    out.instances = in.instances;
    shift_instances(out.instances, left, top);
    return out;
}

PoseSample apply_mosaic(const std::array<const PoseSample*, 4>& samples, int imgsz, std::mt19937& rng) {
    const int s = imgsz;
    // yc, xc = int(random.uniform(-border, 2 * s + border)), border = -s // 2
    int yc = static_cast<int>(uniform(rng, s / 2, 2 * s - s / 2));
    int xc = static_cast<int>(uniform(rng, s / 2, 2 * s - s / 2));

    PoseSample out;
    out.image = cv::Mat(2 * s, 2 * s, CV_8UC3, cv::Scalar::all(kPadValue));
    for (int i = 0; i < 4; ++i) {
        const PoseSample& p = *samples[i];
        int h = p.image.rows, w = p.image.cols;
        int x1a, y1a, x2a, y2a, x1b, y1b, x2b, y2b;
        if (i == 0) {  // top left
            x1a = std::max(xc - w, 0), y1a = std::max(yc - h, 0), x2a = xc, y2a = yc;
            x1b = w - (x2a - x1a), y1b = h - (y2a - y1a), x2b = w, y2b = h;
        } else if (i == 1) {  // top right
            x1a = xc, y1a = std::max(yc - h, 0), x2a = std::min(xc + w, s * 2), y2a = yc;
            x1b = 0, y1b = h - (y2a - y1a), x2b = std::min(w, x2a - x1a), y2b = h;
        } else if (i == 2) {  // bottom left
            x1a = std::max(xc - w, 0), y1a = yc, x2a = xc, y2a = std::min(s * 2, yc + h);
            x1b = w - (x2a - x1a), y1b = 0, x2b = w, y2b = std::min(y2a - y1a, h);
        } else {  // bottom right
            x1a = xc, y1a = yc, x2a = std::min(xc + w, s * 2), y2a = std::min(s * 2, yc + h);
            x1b = 0, y1b = 0, x2b = std::min(w, x2a - x1a), y2b = std::min(y2a - y1a, h);
        }
        if (x2a > x1a && y2a > y1a) {
            p.image(cv::Rect(x1b, y1b, x2b - x1b, y2b - y1b)).copyTo(out.image(cv::Rect(x1a, y1a, x2a - x1a, y2a - y1a)));
        }
        std::vector<Instance> shifted = p.instances;
        shift_instances(shifted, x1a - x1b, y1a - y1b);
        out.instances.insert(out.instances.end(), shifted.begin(), shifted.end());
    }
    clip_instances(out.instances, 2.0 * s, 2.0 * s);
    remove_zero_area(out.instances);
    return out;
}

PoseSample apply_random_perspective(const PoseSample& in, const AugmentConfig& cfg, std::mt19937& rng) {
    const int S = cfg.imgsz;
    cv::Matx33d C = cv::Matx33d::eye();
    C(0, 2) = -in.image.cols / 2.0;
    C(1, 2) = -in.image.rows / 2.0;

    cv::Matx33d P = cv::Matx33d::eye();
    P(2, 0) = uniform(rng, -cfg.perspective, cfg.perspective);
    P(2, 1) = uniform(rng, -cfg.perspective, cfg.perspective);

    double a = uniform(rng, -cfg.degrees, cfg.degrees);
    double s = uniform(rng, 1 - cfg.scale, 1 + cfg.scale);
    cv::Mat R2 = cv::getRotationMatrix2D(cv::Point2f(0, 0), a, s);
    cv::Matx33d R = cv::Matx33d::eye();
    for (int r = 0; r < 2; ++r)
        for (int c = 0; c < 3; ++c) R(r, c) = R2.at<double>(r, c);

    cv::Matx33d Sh = cv::Matx33d::eye();
    Sh(0, 1) = std::tan(uniform(rng, -cfg.shear, cfg.shear) * CV_PI / 180.0);
    Sh(1, 0) = std::tan(uniform(rng, -cfg.shear, cfg.shear) * CV_PI / 180.0);

    cv::Matx33d T = cv::Matx33d::eye();
    T(0, 2) = uniform(rng, 0.5 - cfg.translate, 0.5 + cfg.translate) * S;
    T(1, 2) = uniform(rng, 0.5 - cfg.translate, 0.5 + cfg.translate) * S;

    cv::Matx33d M = T * Sh * R * P * C;  // order matters (right to left)
    const bool persp = cfg.perspective != 0.0;

    PoseSample out;
    const cv::Scalar border = cv::Scalar::all(kPadValue);
    if (persp) {
        cv::warpPerspective(in.image, out.image, cv::Mat(M), cv::Size(S, S), cv::INTER_LINEAR, cv::BORDER_CONSTANT, border);
    } else {
        cv::Matx23d M2(M(0, 0), M(0, 1), M(0, 2), M(1, 0), M(1, 1), M(1, 2));
        cv::warpAffine(in.image, out.image, cv::Mat(M2), cv::Size(S, S), cv::INTER_LINEAR, cv::BORDER_CONSTANT, border);
    }

    std::vector<Instance> moved;
    moved.reserve(in.instances.size());
    std::vector<std::array<double, 4>> scaled_orig;
    for (const auto& inst : in.instances) {
        Instance n;
        const auto& b = inst.box;
        std::array<cv::Point2d, 4> pts = {transform(M, b[0], b[1], persp), transform(M, b[2], b[3], persp),
                                          transform(M, b[0], b[3], persp), transform(M, b[2], b[1], persp)};
        double x1 = pts[0].x, x2 = pts[0].x, y1 = pts[0].y, y2 = pts[0].y;
        for (const auto& p : pts) {
            x1 = std::min(x1, p.x), x2 = std::max(x2, p.x);
            y1 = std::min(y1, p.y), y2 = std::max(y2, p.y);
        }
        n.box = {x1, y1, x2, y2};
        for (int k = 0; k < 8; ++k) {
            cv::Point2d p = transform(M, inst.kpts[k][0], inst.kpts[k][1], /*divide=*/true);
            double v = inst.kpts[k][2];
            if (p.x < 0 || p.y < 0 || p.x > S || p.y > S) v = 0.0;
            n.kpts[k] = {p.x, p.y, v};
        }
        moved.push_back(n);
        scaled_orig.push_back({b[0] * s, b[1] * s, b[2] * s, b[3] * s});
    }
    clip_instances(moved, S, S);

    // box_candidates(wh_thr=2, ar_thr=100, area_thr=0.10)
    constexpr double eps = 1e-16;
    for (size_t i = 0; i < moved.size(); ++i) {
        double w1 = scaled_orig[i][2] - scaled_orig[i][0], h1 = scaled_orig[i][3] - scaled_orig[i][1];
        double w2 = moved[i].box[2] - moved[i].box[0], h2 = moved[i].box[3] - moved[i].box[1];
        double ar = std::max(w2 / (h2 + eps), h2 / (w2 + eps));
        if (w2 > 2 && h2 > 2 && w2 * h2 / (w1 * h1 + eps) > 0.10 && ar < 100) out.instances.push_back(moved[i]);
    }
    return out;
}

namespace {

// albumentations.augmentations.blur.functional.sample_odd_from_range.
int sample_odd(std::mt19937& rng, int low, int high) {
    low = std::max(3, low + (low % 2 == 0));
    high = std::max(std::max(3, high + (high % 2 == 0)), low);
    if (low == high) return low;
    return low + 2 * std::uniform_int_distribution<int>(0, (high - low) / 2)(rng);
}

// albumentations create_motion_kernel(allow_shifted=True), normalised to sum 1.
cv::Mat motion_kernel(std::mt19937& rng, int ksize) {
    const double angle = uniform(rng, 0.0, 360.0) * CV_PI / 180.0;
    const double direction = uniform(rng, -1.0, 1.0);
    const int center = ksize / 2;
    const double line = ksize / 2;
    double t0 = -line, t1 = line;
    if (direction < 0) t1 = line * (1 + direction);
    if (direction > 0) t0 = -line * (1 - direction);
    const double shift_x = uniform(rng, -1.0, 1.0) * line / 2;
    const double shift_y = uniform(rng, -1.0, 1.0) * line / 2;
    cv::Mat kernel = cv::Mat::zeros(ksize, ksize, CV_32F);
    for (int i = 0; i < ksize; ++i) {
        double t = ksize == 1 ? t0 : t0 + (t1 - t0) * i / (ksize - 1);
        // np.round rounds half to even, like std::nearbyint in the default rounding mode.
        int x = static_cast<int>(std::clamp(std::nearbyint(center + std::cos(angle) * t + shift_x), 0.0, ksize - 1.0));
        int y = static_cast<int>(std::clamp(std::nearbyint(center + std::sin(angle) * t + shift_y), 0.0, ksize - 1.0));
        kernel.at<float>(y, x) = 1.0f;
    }
    if (cv::countNonZero(kernel) == 0) kernel.at<float>(center, center) = 1.0f;
    return kernel / cv::sum(kernel)[0];
}

}  // namespace

void apply_blur_and_jpeg(cv::Mat& image, const AugmentConfig& cfg, std::mt19937& rng) {
    if (cfg.blur_p <= 0 || image.empty()) return;
    std::uniform_real_distribution<double> prob(0.0, 1.0);
    if (prob(rng) < cfg.blur_p) {
        cv::Mat kernel = motion_kernel(rng, sample_odd(rng, 3, 9));
        cv::filter2D(image, image, -1, kernel);
    }
    if (prob(rng) < cfg.blur_p / 2) {
        const double sigma = uniform(rng, 0.5, 3.0);
        int size = std::uniform_int_distribution<int>(3, 7)(rng);
        if (size % 2 == 0) size += 1;
        cv::Mat k1(size, 1, CV_32F);
        double total = 0;
        for (int i = 0; i < size; ++i) {
            double x = i - size / 2;
            total += k1.at<float>(i) = static_cast<float>(std::exp(-0.5 * (x / sigma) * (x / sigma)));
        }
        k1 /= total;
        cv::sepFilter2D(image, image, -1, k1, k1);
    }
    if (prob(rng) < cfg.blur_p) {
        const int quality = std::uniform_int_distribution<int>(40, 95)(rng);
        std::vector<uchar> buf;
        cv::imencode(".jpg", image, buf, {cv::IMWRITE_JPEG_QUALITY, quality});
        image = cv::imdecode(buf, cv::IMREAD_COLOR);
    }
}

void apply_hsv_jitter(cv::Mat& image, const AugmentConfig& cfg, std::mt19937& rng) {
    if (cfg.hsv_h == 0 && cfg.hsv_s == 0 && cfg.hsv_v == 0) return;
    double rh = uniform(rng, -1, 1) * cfg.hsv_h;
    double rs = uniform(rng, -1, 1) * cfg.hsv_s;
    double rv = uniform(rng, -1, 1) * cfg.hsv_v;

    cv::Mat lut_hue(1, 256, CV_8U), lut_sat(1, 256, CV_8U), lut_val(1, 256, CV_8U);
    for (int x = 0; x < 256; ++x) {
        double hue = std::fmod(x + rh * 180.0, 180.0);
        if (hue < 0) hue += 180.0;  // numpy % follows the divisor's sign
        lut_hue.at<uchar>(x) = static_cast<uchar>(hue);
        lut_sat.at<uchar>(x) = static_cast<uchar>(std::clamp(x * (rs + 1), 0.0, 255.0));
        lut_val.at<uchar>(x) = static_cast<uchar>(std::clamp(x * (rv + 1), 0.0, 255.0));
    }
    lut_sat.at<uchar>(0) = 0;

    cv::Mat hsv;
    cv::cvtColor(image, hsv, cv::COLOR_BGR2HSV);
    std::vector<cv::Mat> ch;
    cv::split(hsv, ch);
    cv::LUT(ch[0], lut_hue, ch[0]);
    cv::LUT(ch[1], lut_sat, ch[1]);
    cv::LUT(ch[2], lut_val, ch[2]);
    cv::merge(ch, hsv);
    cv::cvtColor(hsv, image, cv::COLOR_HSV2BGR);
}

void apply_random_flips(PoseSample& sample, const AugmentConfig& cfg, std::mt19937& rng) {
    if (cfg.flip_idx.size() != 8) return;  // ultralytics disables flips without a flip_idx
    const double w = sample.image.cols, h = sample.image.rows;
    auto reorder = [&](Instance& inst) {
        auto old = inst.kpts;
        for (int k = 0; k < 8; ++k) inst.kpts[k] = old[cfg.flip_idx[k]];
    };
    if (cfg.flipud > 0 && uniform(rng, 0, 1) < cfg.flipud) {
        cv::flip(sample.image, sample.image, 0);
        for (auto& inst : sample.instances) {
            double y1 = h - inst.box[3], y2 = h - inst.box[1];
            inst.box[1] = y1, inst.box[3] = y2;
            for (auto& k : inst.kpts) k[1] = h - k[1];
            reorder(inst);
        }
    }
    if (cfg.fliplr > 0 && uniform(rng, 0, 1) < cfg.fliplr) {
        cv::flip(sample.image, sample.image, 1);
        for (auto& inst : sample.instances) {
            double x1 = w - inst.box[2], x2 = w - inst.box[0];
            inst.box[0] = x1, inst.box[2] = x2;
            for (auto& k : inst.kpts) k[0] = w - k[0];
            reorder(inst);
        }
    }
}

}  // namespace rubik
