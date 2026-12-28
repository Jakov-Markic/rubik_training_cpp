#pragma once

#include <array>
#include <optional>
#include <utility>
#include <vector>

// Port of rubik_training/cube_geometry.py: the single definition of the 8-corner keypoint
// convention shared by the dataset converter, the trainer (flip_idx) and the evaluator.
//
// * kp0-kp3 are the front face, clockwise in image space (x right, y down).
// * The front face is the face with the largest projected area that faces the camera.
// * kp0 is the left end of the front face's top edge (edge midpoint with the smallest y).
// * kp(i+4) is the back corner joined to kp(i).
// The top-edge rule is mirror-equivariant, so a horizontal flip is the label permuted by
// kFlipIdx -- which is what makes fliplr safe to train with.

namespace rubik {

constexpr int kCubeKeypoints = 8;
constexpr std::array<int, 8> kFlipIdx = {1, 0, 3, 2, 5, 4, 7, 6};

// All 6 faces, each listed so that its corners run clockwise in the image when the face
// points at the camera (given kp0-3 clockwise and kp(i+4) behind kp(i)).
constexpr std::array<std::array<int, 4>, 6> kCubeFaces = {{{0, 1, 2, 3},   // front
                                                           {4, 7, 6, 5},   // back
                                                           {0, 4, 5, 1},   // side through kp0-kp1
                                                           {1, 5, 6, 2},   // side through kp1-kp2
                                                           {2, 6, 7, 3},   // side through kp2-kp3
                                                           {3, 7, 4, 0}}}; // side through kp3-kp0

using Point2 = std::pair<double, double>;

// Shoelace area; positive when the points run clockwise in image space (y down).
double signed_area(const std::vector<Point2>& pts);

// Permutation `order` such that pts[order[k]] is canonical kp k, or nullopt when no face has
// a positive projected area (degenerate label: keep it unchanged).
std::optional<std::array<int, 8>> canonical_order(const std::array<Point2, 8>& pts);

// Reorders a flat [x0,y0,v0, ..., x7,y7,v7] list. Labels with any v == 0 corner are returned
// unchanged. Returns {new keypoints (24 values), changed}.
std::pair<std::vector<double>, bool> canonicalize_keypoints(const std::vector<double>& kps);

// Point at (u, v) of a quad given as (TL, TR, BR, BL).
Point2 bilinear(const std::array<Point2, 4>& quad, double u, double v);

// Centres of the n x n stickers of a face quad (TL, TR, BR, BL), row-major -- how the app
// samples sticker colours from the predicted front face.
std::vector<Point2> sticker_centres(const std::array<Point2, 4>& quad, int n = 3);

double mean_edge_length(const std::array<Point2, 4>& quad);

}  // namespace rubik
