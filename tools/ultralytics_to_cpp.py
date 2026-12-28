"""Converts an ultralytics YOLOv8-pose checkpoint into the {name: tensor} pickle that
train_cube_pose_8pt --model and the LibTorch model (rubik::load_state_pickle) read.

This is the reverse of bridge_to_ultralytics.py and uses the same name table. Its main use
is giving the C++ trainer the same starting point as rubik_training/train_cube_pose_8pt.py,
which fine-tunes from the COCO-pretrained yolov8n-pose.pt:

    python tools/ultralytics_to_cpp.py --weights yolov8n-pose.pt --output yolov8n-pose_cpp.pt

(ultralytics downloads yolov8n-pose.pt on first use.) Every tensor is written, parameters
and BatchNorm buffers. The C++ loader then copies what matches by name and shape, like
ultralytics' own pretrained transfer: for yolov8n-pose.pt that is the whole backbone, neck,
box and class heads, while the keypoint head (17 COCO keypoints, other channel counts)
starts fresh.

It also works for a trained 8-keypoint checkpoint (e.g. rubik_training's best.pt), which then
transfers completely -- handy for comparing the two trainers or continuing in C++.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bridge_to_ultralytics import MODULE_MAP  # noqa: E402


def to_cpp_state(ultra_state: dict) -> dict:
    out = {}
    for cpp_prefix, ultra_prefix in MODULE_MAP:
        dot = ultra_prefix + "."
        for key, value in ultra_state.items():
            if key.startswith(dot):
                out[cpp_prefix + "." + key[len(dot):]] = value.detach().float().clone() if value.is_floating_point() else value.clone()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", type=str, default="yolov8n-pose.pt", help="ultralytics pose checkpoint")
    parser.add_argument("--output", type=Path, default=Path("yolov8n-pose_cpp.pt"))
    args = parser.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.weights).model
    state = model.state_dict()
    cpp_state = to_cpp_state(state)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cpp_state, args.output)
    print(f"Wrote {len(cpp_state)} tensors ({len(state)} in the checkpoint) to {args.output}")
    kpt_shape = getattr(model.model[-1], "kpt_shape", None)
    if kpt_shape is not None and list(kpt_shape) != [8, 3]:
        print(f"Note: kpt_shape={list(kpt_shape)}, so the keypoint head will not transfer (it starts fresh in C++).")


if __name__ == "__main__":
    main()
