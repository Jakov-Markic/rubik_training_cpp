// Convert a COCO keypoints dataset to YOLO pose format.
// C++ port of rubik_training/coco_keypoints_to_yolo_pose.py (v8).
//
// Same output as the Python script for the same arguments: canonical corner order
// (cube_geometry), one label file per image holding every cube, labels cleaned the way
// Ultralytics needs them, and a train/val split by clip / photo session instead of by
// frame. The shuffle uses a bit-exact port of CPython's random.Random (python_random.hpp),
// so the same --seed gives the same split.json as Python. To be safe across languages
// anyway, generate the dataset once and pass the other side's split.json via --split-from.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <optional>
#include <regex>
#include <set>
#include <string>
#include <vector>

#include <CLI11.hpp>
#include <nlohmann/json.hpp>

#include "rubik/coco.hpp"
#include "rubik/cube_geometry.hpp"
#include "rubik/python_random.hpp"

namespace fs = std::filesystem;
using ordered_json = nlohmann::ordered_json;

namespace {

// Ultralytics rejects a whole label file (and silently drops the image) when any
// normalised coordinate is outside [-0.01, 1.01] (ultralytics/data/utils.py).
constexpr double kCoordTolerance = 0.01;
const std::vector<std::string> kSplits = {"train", "val", "test"};

using Stats = std::map<std::string, int>;  // sorted keys, like sorted(Counter)

// ------------------------------------------------------------------------ groups

std::map<std::string, int> parse_windows(const std::vector<std::string>& values) {
    std::map<std::string, int> windows;
    for (const auto& item : values) {
        auto eq = item.find('=');
        std::string tag = item.substr(0, eq);
        std::string n = eq == std::string::npos ? "" : item.substr(eq + 1);
        bool digits = !n.empty() && std::all_of(n.begin(), n.end(), [](char c) { return c >= '0' && c <= '9'; });
        if (tag.empty() || !digits || std::stoll(n) <= 0) {
            throw std::invalid_argument("--group-window expects TAG=N with N > 0, got '" + item + "'");
        }
        windows[tag] = static_cast<int>(std::stoll(n));
    }
    return windows;
}

// merge_coco_keypoints_datasets names files '<tag>__<original name>'.
std::pair<std::string, std::string> split_tag(const std::string& file_name) {
    std::string stem = fs::path(file_name).stem().string();
    auto pos = stem.find("__");
    if (pos != std::string::npos) return {stem.substr(0, pos), stem.substr(pos + 2)};
    return {"", stem};
}

bool all_digits(const std::string& s, size_t from, size_t to) {
    if (from >= to) return false;
    for (size_t i = from; i < to; ++i) {
        if (s[i] < '0' || s[i] > '9') return false;
    }
    return true;
}

// "YYYYMMDD_HHMMSS" at the start of the stem -> seconds since the epoch (UTC, only
// differences are used). nullopt when the digits are not a valid date, like strptime.
std::optional<long long> parse_timestamp(const std::string& stem) {
    if (stem.size() < 15 || !all_digits(stem, 0, 8) || stem[8] != '_' || !all_digits(stem, 9, 15)) return std::nullopt;
    auto num = [&](size_t at, size_t len) { return std::stoi(stem.substr(at, len)); };
    int y = num(0, 4), mo = num(4, 2), d = num(6, 2), h = num(9, 2), mi = num(11, 2), s = num(13, 2);
    static const int kDays[12] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    bool leap = (y % 4 == 0 && y % 100 != 0) || y % 400 == 0;
    if (y < 1 || mo < 1 || mo > 12 || d < 1 || d > kDays[mo - 1] + (mo == 2 && leap ? 1 : 0)) return std::nullopt;
    if (h > 23 || mi > 59 || s > 59) return std::nullopt;
    // days_from_civil (Howard Hinnant).
    int yy = y - (mo <= 2);
    long long era = (yy >= 0 ? yy : yy - 399) / 400;
    long long yoe = yy - era * 400;
    long long doy = (153 * (mo + (mo > 2 ? -3 : 9)) + 2) / 5 + d - 1;
    long long doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    long long days = era * 146097 + doe - 719468;
    return days * 86400 + h * 3600 + mi * 60 + s;
}

// Map every file name to a group id. Images in one group are near-duplicate risks.
std::map<std::string, std::string> assign_groups(const std::vector<std::string>& file_names,
                                                 const std::map<std::string, int>& windows,
                                                 double session_gap_s) {
    std::map<std::string, std::string> groups;
    std::map<std::string, std::vector<std::pair<long long, std::string>>> stamps_by_tag;

    for (const auto& name : file_names) {
        auto [tag, stem] = split_tag(name);
        if (auto when = parse_timestamp(stem)) {
            stamps_by_tag[tag].push_back({*when, name});
            continue;
        }
        // "<prefix>_<digits>" (extract_video_frames names frames "<clip>_<index>").
        auto us = stem.rfind('_');
        if (us != std::string::npos && us > 0 && all_digits(stem, us + 1, stem.size())) {
            std::string gid = tag + "/" + stem.substr(0, us);
            auto w = windows.find(tag);
            if (w != windows.end()) {
                // Python int() has no overflow; frame numbers are far below this anyway.
                std::string digits = stem.substr(us + 1);
                digits.erase(0, std::min(digits.find_first_not_of('0'), digits.size() - 1));
                gid += "#" + std::to_string(std::stoull(digits) / static_cast<unsigned long long>(w->second));
            }
            groups[name] = gid;
        } else {
            groups[name] = tag + "/" + stem;
        }
    }

    for (auto& [tag, items] : stamps_by_tag) {
        std::sort(items.begin(), items.end());
        std::optional<long long> session_start, previous;
        for (const auto& [when, name] : items) {
            if (!previous || static_cast<double>(when - *previous) > session_gap_s) session_start = when;
            previous = when;
            std::time_t t = static_cast<std::time_t>(*session_start);
            std::tm tm{};
#ifdef _WIN32
            gmtime_s(&tm, &t);
#else
            gmtime_r(&t, &tm);
#endif
            char buf[32];
            std::strftime(buf, sizeof(buf), "%Y%m%d_%H%M%S", &tm);
            groups[name] = tag + "/" + buf;
        }
    }
    return groups;
}

// Assign whole groups to train/val (stratified per dataset tag) and test (by regex).
std::map<std::string, std::string> split_by_group(const std::vector<std::string>& names,
                                                  const std::map<std::string, std::string>& groups,
                                                  double train_ratio, uint64_t seed,
                                                  const std::vector<std::string>& test_patterns) {
    std::vector<std::regex> test_res;
    for (const auto& p : test_patterns) test_res.emplace_back(p);
    std::map<std::string, std::string> split;

    std::map<std::string, std::vector<std::string>> members;  // sorted by group id
    for (const auto& name : names) members[groups.at(name)].push_back(name);

    std::map<std::string, std::vector<std::string>> by_tag;
    for (const auto& [gid, group_names] : members) {
        bool is_test = std::any_of(test_res.begin(), test_res.end(),
                                   [&](const std::regex& r) { return std::regex_search(gid, r); });
        if (is_test) {
            for (const auto& name : group_names) split[name] = "test";
            continue;
        }
        by_tag[gid.substr(0, gid.find('/'))].push_back(gid);
    }

    rubik::PythonRandom rng(seed);
    for (auto& [tag, gids] : by_tag) {
        rng.shuffle(gids);
        long long total = 0;
        for (const auto& g : gids) total += static_cast<long long>(members[g].size());
        double target = static_cast<double>(total) * (1.0 - train_ratio);
        long long val_count = 0;
        for (const auto& gid : gids) {
            long long size = static_cast<long long>(members[gid].size());
            // Take a group if it brings val closer to its target without leaving a tag
            // with no training data.
            bool takes = val_count < target &&
                         std::abs(static_cast<double>(val_count + size) - target) <=
                             std::abs(static_cast<double>(val_count) - target);
            takes = takes && (total - val_count - size) > 0;
            for (const auto& name : members[gid]) split[name] = takes ? "val" : "train";
            if (takes) val_count += size;
        }
    }
    return split;
}

std::map<std::string, std::string> split_by_frame(const std::vector<std::string>& names, double train_ratio,
                                                  uint64_t seed) {
    std::vector<std::string> shuffled = names;
    rubik::PythonRandom rng(seed);
    rng.shuffle(shuffled);
    size_t cut = std::max<size_t>(1, static_cast<size_t>(static_cast<double>(shuffled.size()) * train_ratio));
    std::map<std::string, std::string> split;
    for (size_t i = 0; i < shuffled.size(); ++i) split[shuffled[i]] = i < cut ? "train" : "val";
    return split;
}

// ------------------------------------------------------------------------ labels

std::string fmt6(double v) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.6f", v);
    return buf;
}

std::array<double, 4> bbox_from_keypoints(const std::vector<double>& kps, int width, int height) {
    bool any = false;
    double min_x = 0, max_x = 0, min_y = 0, max_y = 0;
    for (size_t i = 0; i + 2 < kps.size(); i += 3) {
        if (static_cast<int>(kps[i + 2]) <= 0) continue;
        if (!any) {
            min_x = max_x = kps[i];
            min_y = max_y = kps[i + 1];
            any = true;
        }
        min_x = std::min(min_x, kps[i]);
        max_x = std::max(max_x, kps[i]);
        min_y = std::min(min_y, kps[i + 1]);
        max_y = std::max(max_y, kps[i + 1]);
    }
    if (!any) return {0.5, 0.5, 0.2, 0.2};
    min_x = std::max(0.0, min_x);
    max_x = std::min(static_cast<double>(width), max_x);
    min_y = std::max(0.0, min_y);
    max_y = std::min(static_cast<double>(height), max_y);
    return {((min_x + max_x) / 2.0) / width, ((min_y + max_y) / 2.0) / height,
            std::max(1.0, max_x - min_x) / width, std::max(1.0, max_y - min_y) / height};
}

std::optional<std::string> build_label_line(const rubik::CocoAnnotation& ann, int w, int h, int num_keypoints,
                                            Stats& stats) {
    const auto& keypoints = ann.keypoints;
    if (static_cast<int>(keypoints.size()) < num_keypoints * 3) {
        stats["skipped_short_keypoints"]++;
        return std::nullopt;
    }

    double cx, cy, bw_n, bh_n;
    if (ann.bbox[2] > 0 && ann.bbox[3] > 0) {
        // Clip the box to the image, as Ultralytics would otherwise drop the image.
        double x = ann.bbox[0], y = ann.bbox[1];
        double x0 = std::max(0.0, x), y0 = std::max(0.0, y);
        double x1 = std::min(static_cast<double>(w), x + ann.bbox[2]);
        double y1 = std::min(static_cast<double>(h), y + ann.bbox[3]);
        cx = (x0 + x1) / 2.0 / w;
        cy = (y0 + y1) / 2.0 / h;
        bw_n = std::max(1e-6, (x1 - x0) / w);
        bh_n = std::max(1e-6, (y1 - y0) / h);
    } else {
        auto b = bbox_from_keypoints(keypoints, w, h);
        cx = b[0];
        cy = b[1];
        bw_n = b[2];
        bh_n = b[3];
    }

    std::string line = "0 " + fmt6(cx) + " " + fmt6(cy) + " " + fmt6(bw_n) + " " + fmt6(bh_n);
    for (int i = 0; i < num_keypoints; ++i) {
        double x = keypoints[3 * i] / w;
        double y = keypoints[3 * i + 1] / h;
        int v = static_cast<int>(keypoints[3 * i + 2]);
        bool inside = -kCoordTolerance <= x && x <= 1 + kCoordTolerance && -kCoordTolerance <= y &&
                      y <= 1 + kCoordTolerance;
        if (v > 0 && !inside) {
            // Corner guessed outside the frame: mark it unlabelled, which is what
            // Ultralytics does itself when augmentation pushes a corner out of frame.
            stats["keypoints_outside_image"]++;
            x = y = 0.0;
            v = 0;
        } else if (v > 0) {
            x = std::clamp(x, 0.0, 1.0);
            y = std::clamp(y, 0.0, 1.0);
        } else {
            x = y = 0.0;
        }
        line += " " + fmt6(x) + " " + fmt6(y) + " " + std::to_string(v);
    }
    return line;
}

std::string posix_absolute(const fs::path& p) {
    return fs::weakly_canonical(fs::absolute(p)).generic_string();
}

}  // namespace

int main(int argc, char** argv) {
    CLI::App app{
        "Convert a COCO keypoints dataset to YOLO pose format. Canonicalises the corner order "
        "(cube_geometry) and splits train/val by clip or photo session instead of by single frame, so "
        "near-identical neighbouring frames can't land on both sides."};

    fs::path coco_json, images_root, output_root;
    std::string keypoint_label = "cube_corners";
    int num_keypoints = 8;
    double train_ratio = 0.9;
    uint64_t seed = 42;
    bool no_canonicalize = false;
    std::string split_mode = "group";
    std::vector<std::string> group_window, test_group;
    double session_gap_s = 10.0;
    std::optional<fs::path> split_from;

    app.add_option("--coco-json", coco_json)->required();
    app.add_option("--images-root", images_root)->required();
    app.add_option("--output-root", output_root)->required();
    app.add_option("--keypoint-label", keypoint_label);
    app.add_option("--num-keypoints", num_keypoints);
    app.add_option("--train-ratio", train_ratio);
    app.add_option("--seed", seed);
    app.add_flag("--no-canonicalize", no_canonicalize,
                 "Keep the corner order exactly as labelled (disables fliplr in data.yaml).");
    app.add_option("--split-mode", split_mode,
                   "'group' (default): whole clips/sessions go to one split. 'frame': the old per-image "
                   "random split, kept only to reproduce v7-era numbers.")
        ->check(CLI::IsMember({"group", "frame"}));
    app.add_option("--group-window", group_window,
                   "TAG=N: for '<prefix>_<number>' names under dataset tag TAG, cut each prefix into blocks "
                   "of N consecutive numbers (e.g. real_cube=10). Repeatable.")
        ->allow_extra_args(false);
    app.add_option("--session-gap-s", session_gap_s,
                   "Timestamp-named photos further apart than this start a new session group.");
    app.add_option("--test-group", test_group,
                   "Groups whose id matches this regex go to a held-out 'test' split. Repeatable. Group ids "
                   "look like 'extra1/vid3' or 'real_life/20260809_144516'.")
        ->allow_extra_args(false);
    app.add_option("--split-from", split_from,
                   "Reuse the image->split assignment from an earlier split.json (e.g. the Python one).");

    CLI11_PARSE(app, argc, argv);

    try {
        const bool canonicalize = !no_canonicalize && num_keypoints == 8;

        rubik::CocoDataset coco = rubik::load_coco(coco_json);
        std::map<int, const rubik::CocoImage*> images;
        for (const auto& im : coco.images) images[im.id] = &im;

        std::optional<int> keypoint_cat_id = coco.category_id_by_name(keypoint_label);
        if (!keypoint_cat_id) {
            std::cerr << "Category '" << keypoint_label << "' not found in COCO categories" << std::endl;
            return 1;
        }

        // Group annotations per image: one label file per image must hold every cube in it.
        std::map<int, std::vector<rubik::CocoAnnotation>> anns_by_image;
        for (const auto& ann : coco.annotations) {
            if (ann.category_id != *keypoint_cat_id || ann.keypoints.empty()) continue;
            if (images.count(ann.image_id)) anns_by_image[ann.image_id].push_back(ann);
        }

        Stats stats;
        if (canonicalize) {
            for (auto& [id, anns] : anns_by_image) {
                for (auto& ann : anns) {
                    auto [new_kps, changed] = rubik::canonicalize_keypoints(ann.keypoints);
                    ann.keypoints = std::move(new_kps);
                    stats[changed ? "canonical_reordered" : "canonical_unchanged"]++;
                }
            }
        }

        std::vector<std::string> names;
        for (const auto& [id, anns] : anns_by_image) names.push_back(images[id]->file_name);
        std::sort(names.begin(), names.end());
        auto groups = assign_groups(names, parse_windows(group_window), session_gap_s);

        std::map<std::string, std::string> split;
        if (split_from) {
            std::ifstream in(*split_from);
            nlohmann::json previous = nlohmann::json::parse(in).at("images");
            std::vector<std::string> missing;
            for (const auto& n : names) {
                if (!previous.contains(n)) missing.push_back(n);
            }
            if (!missing.empty()) {
                std::cerr << missing.size() << " images are not in " << split_from->string() << ", e.g. "
                          << missing.front() << std::endl;
                return 1;
            }
            for (const auto& n : names) split[n] = previous[n].at("split").get<std::string>();
        } else if (split_mode == "frame") {
            split = split_by_frame(names, train_ratio, seed);
        } else {
            split = split_by_group(names, groups, train_ratio, seed, test_group);
        }

        // Clear first: earlier runs' images/labels never get removed otherwise, so a dataset
        // regenerated multiple times silently accumulates every prior run's files, and
        // training (which scans these directories, not a manifest) picks up all of it.
        for (const auto& name : kSplits) {
            fs::remove_all(output_root / "images" / name);
            fs::remove_all(output_root / "labels" / name);
        }

        std::map<std::string, int> written;
        for (const auto& [image_id, anns] : anns_by_image) {
            const rubik::CocoImage& image = *images[image_id];
            const std::string& img_name = image.file_name;
            fs::path src_img = images_root / img_name;
            if (!fs::exists(src_img)) {
                stats["skipped_missing_image"]++;
                continue;
            }
            // Python: int(image.get("width", 1)); load_coco leaves missing sizes at 0.
            int w = image.width > 0 ? image.width : 1;
            int h = image.height > 0 ? image.height : 1;
            std::vector<std::string> lines;
            for (const auto& ann : anns) {
                if (auto line = build_label_line(ann, w, h, num_keypoints, stats)) lines.push_back(*line);
            }
            if (lines.empty()) continue;

            const std::string& split_name = split.at(img_name);
            fs::path dst_img = output_root / "images" / split_name / img_name;
            fs::path label_path =
                output_root / "labels" / split_name / (fs::path(img_name).stem().string() + ".txt");
            fs::create_directories(dst_img.parent_path());
            fs::create_directories(label_path.parent_path());
            fs::copy_file(src_img, dst_img, fs::copy_options::overwrite_existing);
            std::ofstream out(label_path, std::ios::binary);
            for (const auto& line : lines) out << line << '\n';
            written[split_name]++;
            if (lines.size() > 1) stats["images_with_multiple_cubes"]++;
        }

        for (const std::string name : {"train", "val"}) {
            // Ultralytics needs both folders to exist even if one is empty.
            fs::create_directories(output_root / "images" / name);
            fs::create_directories(output_root / "labels" / name);
        }

        {
            std::ofstream yaml(output_root / "data.yaml", std::ios::binary);
            yaml << "path: " << posix_absolute(output_root) << "\n";
            yaml << "train: images/train\n";
            yaml << "val: images/val\n";
            if (written["test"]) yaml << "test: images/test\n";
            yaml << "nc: 1\nnames:\n  0: cube\n";
            yaml << "kpt_shape: [" << num_keypoints << ", 3]\n";
            if (canonicalize) {
                // Only valid for canonical labels: see cube_geometry.hpp.
                yaml << "flip_idx: [";
                for (size_t i = 0; i < rubik::kFlipIdx.size(); ++i) yaml << (i ? ", " : "") << rubik::kFlipIdx[i];
                yaml << "]\n";
            }
        }

        {
            ordered_json manifest;
            manifest["source"] = coco_json.string();
            manifest["split_mode"] = split_from ? "from:" + split_from->string() : split_mode;
            manifest["seed"] = seed;
            manifest["train_ratio"] = train_ratio;
            manifest["canonical_keypoints"] = canonicalize;
            ordered_json imgs = ordered_json::object();
            for (const auto& n : names) imgs[n] = {{"split", split[n]}, {"group", groups[n]}};
            manifest["images"] = imgs;
            std::ofstream out(output_root / "split.json", std::ios::binary);
            // indent=1 and ASCII escaping match Python's json.dumps(manifest, indent=1).
            out << manifest.dump(1, ' ', true);
        }

        std::map<std::string, std::set<std::string>> group_split;
        for (const auto& n : names) group_split[groups[n]].insert(split[n]);
        std::vector<std::string> leaking;
        for (const auto& [g, s] : group_split) {
            if (s.size() > 1) leaking.push_back(g);
        }

        std::cout << "Wrote YOLO pose dataset to " << output_root.string() << "\n";
        for (const auto& name : kSplits) {
            if (written[name] || name != "test") {
                int n_groups = 0;
                for (const auto& [g, s] : group_split) n_groups += (s.size() == 1 && *s.begin() == name);
                std::cout << name << " images: " << written[name] << " (" << n_groups << " groups)\n";
            }
        }
        for (const auto& [key, value] : stats) std::cout << key << ": " << value << "\n";
        if (!leaking.empty()) {
            std::cout << "WARNING: " << leaking.size() << " groups are split across train/val/test: [";
            for (size_t i = 0; i < leaking.size() && i < 5; ++i) std::cout << (i ? ", '" : "'") << leaking[i] << "'";
            std::cout << "]\n";
        }
        if (written["val"] == 0) {
            std::cout << "WARNING: validation split is empty; lower --train-ratio or add more groups.\n";
        }
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}
