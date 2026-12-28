#include "rubik/cube_geometry.hpp"

#include <algorithm>
#include <cmath>

namespace rubik {

namespace {

constexpr std::array<std::pair<int, int>, 12> kCubeEdges = {{{0, 1}, {1, 2}, {2, 3}, {3, 0},
                                                             {4, 5}, {5, 6}, {6, 7}, {7, 4},
                                                             {0, 4}, {1, 5}, {2, 6}, {3, 7}}};

}  // namespace

double signed_area(const std::vector<Point2>& pts) {
    double area = 0.0;
    const size_t n = pts.size();
    for (size_t i = 0; i < n; ++i) {
        const auto& [x1, y1] = pts[i];
        const auto& [x2, y2] = pts[(i + 1) % n];
        area += x1 * y2 - x2 * y1;
    }
    return area / 2.0;
}

std::optional<std::array<int, 8>> canonical_order(const std::array<Point2, 8>& pts) {
    // A counter-clockwise kp0-3 means the whole label is mirrored: relabel it with the
    // mirrored topology so the face windings above hold.
    std::array<int, 8> base = {0, 1, 2, 3, 4, 5, 6, 7};
    if (signed_area({pts[0], pts[1], pts[2], pts[3]}) < 0) base = {0, 3, 2, 1, 4, 7, 6, 5};

    std::optional<std::array<int, 4>> best_face;
    double best_area = 0.0;
    for (const auto& f : kCubeFaces) {
        std::array<int, 4> face = {base[f[0]], base[f[1]], base[f[2]], base[f[3]]};
        double area = signed_area({pts[face[0]], pts[face[1]], pts[face[2]], pts[face[3]]});
        if (area > best_area) {  // strictly larger: the first face wins ties
            best_area = area;
            best_face = face;
        }
    }
    if (!best_face) return std::nullopt;
    const auto& face = *best_face;

    // Start at the left end of the top edge (smallest edge-midpoint y, ties -> smallest k).
    int start = 0;
    double best_y = 0;
    for (int k = 0; k < 4; ++k) {
        double y = (pts[face[k]].second + pts[face[(k + 1) % 4]].second) / 2.0;
        if (k == 0 || y < best_y) {
            best_y = y;
            start = k;
        }
    }
    std::array<int, 8> order{};
    for (int k = 0; k < 4; ++k) order[k] = face[(start + k) % 4];
    for (int k = 0; k < 4; ++k) {
        int c = order[k];
        for (const auto& [a, b] : kCubeEdges) {
            int other = a == c ? b : (b == c ? a : -1);
            if (other < 0) continue;
            if (std::find(order.begin(), order.begin() + 4, other) == order.begin() + 4) {
                order[k + 4] = other;
                break;
            }
        }
    }
    return order;
}

std::pair<std::vector<double>, bool> canonicalize_keypoints(const std::vector<double>& kps) {
    std::vector<double> head(kps.begin(), kps.begin() + std::min<size_t>(kps.size(), 24));
    if (kps.size() < 24) return {head, false};
    std::array<Point2, 8> pts;
    for (int i = 0; i < 8; ++i) {
        if (static_cast<int>(kps[3 * i + 2]) == 0) return {head, false};
        pts[i] = {kps[3 * i], kps[3 * i + 1]};
    }
    auto order = canonical_order(pts);
    if (!order) return {head, false};
    std::vector<double> out;
    bool changed = false;
    for (int k = 0; k < 8; ++k) {
        int i = (*order)[k];
        changed |= i != k;
        out.insert(out.end(), {kps[3 * i], kps[3 * i + 1], kps[3 * i + 2]});
    }
    return {out, changed};
}

Point2 bilinear(const std::array<Point2, 4>& quad, double u, double v) {
    const auto& [x0, y0] = quad[0];
    const auto& [x1, y1] = quad[1];
    const auto& [x2, y2] = quad[2];
    const auto& [x3, y3] = quad[3];
    Point2 top = {x0 + (x1 - x0) * u, y0 + (y1 - y0) * u};
    Point2 bottom = {x3 + (x2 - x3) * u, y3 + (y2 - y3) * u};
    return {top.first + (bottom.first - top.first) * v, top.second + (bottom.second - top.second) * v};
}

std::vector<Point2> sticker_centres(const std::array<Point2, 4>& quad, int n) {
    std::vector<Point2> out;
    for (int r = 0; r < n; ++r)
        for (int c = 0; c < n; ++c) out.push_back(bilinear(quad, (c + 0.5) / n, (r + 0.5) / n));
    return out;
}

double mean_edge_length(const std::array<Point2, 4>& quad) {
    double total = 0.0;
    for (int i = 0; i < 4; ++i) {
        const auto& [ax, ay] = quad[i];
        const auto& [bx, by] = quad[(i + 1) % 4];
        total += std::hypot(ax - bx, ay - by);
    }
    return total / 4.0;
}

}  // namespace rubik
