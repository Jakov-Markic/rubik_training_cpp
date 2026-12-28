# rubik_training_cpp

C++/LibTorch port of the `rubik_training/` Python pipeline. See
`../rubik_training/README_TRAINING.md` for the pipeline itself (what each
stage does and why) — this file only covers building and running the C++
tools, plus the handful of places where the port deliberately differs from
the Python originals.

Dataset folders (raw CVAT sources + merged/YOLO outputs) live in
`../shared_datasets/`, a sibling of `rubik_training/` and this directory —
both pipelines read/write the same data there. See `GUIDE_LIBTORCH_TRAINING.md`
for the full walkthrough (LibTorch setup, dataset prep, training, and why a
LibTorch-trained model can't yet be deployed to the Flutter app).

## Status

- **Phase 1 (done)**: 7 non-ML tools — `extract_video_frames`,
  `dedupe_similar_frames`, `yolo_pose_to_coco_keypoints`,
  `coco_keypoints_to_yolo_pose`, `merge_coco_keypoints_datasets`,
  `check_keypoint_label_consistency`, `visualize_keypoint_labels`. Verified
  against the Python originals on real repo data — byte-identical or
  numerically-identical output (see "Known deviations" for the one
  documented exception).
- **Phase 2 (done)**: `pseudo_label_real_cube_images` — LibTorch inference
  against a TorchScript export (`train_cube_pose_8pt.py --export-only`'s
  output). Verified two ways: (1) loading the exact same `.torchscript` file
  directly in Python with matching preprocessing produces bit-identical raw
  output to the C++ tool, confirming the letterbox/tensor-packing/decode
  pipeline is correct; (2) end-to-end predictions are in the same ballpark
  as `pseudo_label_real_cube_images.py`'s output (not identical — the
  Python script runs the *raw* checkpoint through ultralytics' own
  pipeline at a flexible `--imgsz`, e.g. 640, with proper NMS, while this
  tool runs the *wrapped, 320-fixed* export — different model
  configuration, not a bug; see the plan doc).
- **Phase 3 (done)**: `train_cube_pose_8pt` / `export_cube_pose_8pt` /
  `evaluate_sticker_hits` — a LibTorch port of the Python trainer (YOLOv8n-pose
  fine-tuned from COCO-pretrained weights, the full ultralytics 8.4.115 loss,
  augmentation, validation and schedule), plus post-training graphs, the
  sticker-hit report and GPU support. Checked number-for-number against
  ultralytics — see "Parity with the Python trainer" below.

## Parity with the Python trainer

`rubik_training/train_cube_pose_8pt.py` (ultralytics 8.4.115, pinned in its
`requirements.txt`) is the reference. The C++ trainer is meant to be the same
training, not a look-alike, so each part below was ported from the ultralytics
source and checked against it.

| Part | C++ | Checked how |
|---|---|---|
| Model | `modules.cpp`, `yolo_pose_8pt.cpp`: YOLOv8n-pose with 8 keypoints, BN eps 1e-3 / momentum 0.03, SPPF `cv1` without activation (ultralytics 8.4), Detect bias init | Same weights give the same raw outputs as ultralytics (relative difference 0) |
| Pretrained start | `--model yolov8n-pose_cpp.pt`, made by `tools/ultralytics_to_cpp.py` from `yolov8n-pose.pt`; 361 of 397 tensors transfer (all but the 17-keypoint head), as in Python | Same count as ultralytics' own transfer |
| Loss | `loss.cpp`: v8PoseLoss with the TaskAlignedAssigner (top-k 10, alpha 0.5, beta 6, CIoU, DFL, OKS keypoint loss with sigma 1/8, kobj BCE), gains box 7.5 / pose 12 / kobj 1 / cls 0.5 / dfl 1.5 | Loss items identical and gradients within 3e-6 on batches with several cubes, tiny boxes, background images and unlabelled corners, at 320 and 640 |
| Augmentation | `augment.cpp`, `dataset.cpp`: long-side resize, Mosaic with the recent-image buffer, RandomPerspective, blur / JPEG (`--blur-p`), HSV LUTs, flips with `flip_idx`, ultralytics' label checks | Same transforms and order as `v8_transforms`; random draws come from the C++ generator, so same distributions, not the same pixels |
| Optimiser and schedule | AdamW with 3 parameter groups, nominal batch 64 accumulation, 3 warm-up epochs, cosine LR to `lrf`, grad clip 10, EMA, `close_mosaic` | Port of `BaseTrainer` |
| Validation and best.pt | NMS (conf 0.001, IoU 0.7), box and keypoint (OKS) mAP with ultralytics' AP, fitness = box mAP50-95 + pose mAP50-95, early stopping | P, R, mAP50 and mAP50-95 identical to ultralytics on the same predictions |
| Dataset converter | `coco_keypoints_to_yolo_pose`: canonical corner order, clip/session split with a bit-exact port of Python's `random`, label clean-up | Labels, `split.json` and `data.yaml` byte-identical to the Python converter for the same arguments |
| Sticker-hit report | `evaluate_sticker_hits` (also run after training) | Same per-image hits and errors as `evaluate_sticker_hits.py` on the same model |

On a 96-image synthetic set, 20 epochs at 320 px on CPU, both trainers
followed the same loss curves (for example pose loss 6.6 vs 6.8 and box
mAP50-95 0.75 vs 0.71 at epoch 20). Runs are not bit-identical: the random
streams differ, and CPU/GPU kernels differ in the last bits.

What is still different:

- **Validation images** are letterboxed to a square. ultralytics validates
  with rectangular batches (`rect=True`), so val mAP can differ slightly
  (typically in the third decimal). Training is unaffected.
- **No AMP**: the C++ trainer runs in float32. ultralytics uses mixed
  precision on CUDA. Same maths, slightly different rounding.
- **No MixUp / CutMix / CopyPaste**: all 0 in the Python configuration.
  `--mixup` other than 0 is refused.
- **One data-loading thread**: augmentation is not overlapped with the GPU.

Old C++ checkpoints (trained before this port, with BN eps 1e-5, SPPF with
an activation, and the simplified loss) are a different network. Retrain
rather than reuse them.

`model/include/rubik/`:

- `modules.hpp`, `yolo_pose_8pt.hpp` — the network, `load_state_pickle` for
  pretrained weights.
- `loss.hpp` — `compute_loss(raw, PoseTargets)`, every cube of an image is a
  target.
- `augment.hpp`, `dataset.hpp` — the training pipeline described above.
- `evaluate.hpp` — `validate()` (the mAP that picks best.pt), plus the
  single-best-detection decode used for the graphs.
- `sticker_hits.hpp` — the app-realistic sticker-hit report.
- `plotting.hpp` — OpenCV-drawn graphs (no matplotlib in C++).

### Deployment bridge

`export_cube_pose_8pt --output` writes a **LibTorch-native archive**
(`torch::save`), loadable only via `torch::load()` back into a
`rubik::YoloPose8pt` instance in this codebase — not a TorchScript file, so
it can't be consumed by Python/`ultralytics`/`colab_export_tflite.py` on
its own.

**A real bridge now exists**: `export_cube_pose_8pt --pickle-out` writes the
full state (parameters + BatchNorm running buffers) as a Python-loadable
pickle (`torch::pickle_save`, own module names), and
`tools/bridge_to_ultralytics.py` copies every tensor into a real
`ultralytics.YOLO` instance using a verified module-name correspondence
table — see `DEPLOY_TO_APP.md` for the full walkthrough and exact commands.

That correspondence table was derived by actually diffing this
architecture against a real trained ultralytics checkpoint layer-by-layer
(not from memory/assumption): the backbone+neck's 135 parameters matched
**positionally with zero shape mismatches**; the head (box/cls/kpt
branches, 3 FPN levels each) matched by explicit group once the right
`kpt_shape=[8,3]` reference checkpoint was used (an earlier attempt against
the *default* `yolov8n-pose.yaml`, which defaults to COCO's 17-keypoint
person config, produced a red herring 51-vs-24-channel "mismatch" that
wasn't real — see the git history / conversation for that dead end if it
recurs).

**Verification status**: the bridge is exact. With the model fixes above
(BN eps 1e-3 and the SPPF activation, the two reasons a bridged model used to
report 20-90% lower confidence), a C++-trained `best.pt` bridged into
ultralytics gives the same predictions as the C++ model itself: the
sticker-hit report on the bridged model and on the C++ checkpoint agreed on
every image (largest difference 0.0004 corner errors, from float rounding).
`bridge_to_ultralytics.py` now refuses a reference checkpoint built by an
older ultralytics (SPPF with an activation, or another BN eps), because the
copied weights would run in a different network.

## Build

Requires: Visual Studio 2022 (C++ workload, for `cl.exe`) and CMake+Ninja
(sourced from `../rubik_training/venv`, no separate install). C++ standard
is 20 (LibTorch 2.13's headers require it).

```powershell
cd rubik_training_cpp
.\configure.bat                              # Phase-1 tools only
.\configure.bat -DRUBIK_BUILD_TORCH_TOOLS=ON  # + LibTorch-dependent tools (Phase 2/3)
```

**LibTorch source**: `../rubik_training/venv` has `torch==2.5.1+cu121` (used
by the Python scripts), but its bundled `Caffe2Config.cmake` unconditionally
requires a full CUDA Toolkit to be findable by CMake, even for a CPU-only
C++ build — and no CUDA Toolkit is installed here. Rather than pull in a
multi-GB toolkit, `RUBIK_BUILD_TORCH_TOOLS=ON` vendors a separate CPU-only
torch wheel into `third_party/torch_cpu/` purely for its LibTorch
headers/libs/cmake package:

```powershell
..\rubik_training\venv\Scripts\python.exe -m pip install --no-deps `
  --target third_party\torch_cpu --index-url https://download.pytorch.org/whl/cpu torch
```

This never touches the venv's GPU torch install — TorchScript files
exported by the Python (cu121) side load fine here regardless, since
TorchScript is forward/backward compatible across torch versions.

### GPU build

With the CUDA 12.1 Toolkit installed (nvcc + libraries, **not** the bundled
display driver — see `GUIDE_LIBTORCH_TRAINING.md`), `configure_gpu.bat`
builds against the venv's actual `cu121` torch instead of the CPU-only
vendored copy, so `--device 0` uses the GPU. Getting there needs three
workarounds baked into that script (each is a genuine compatibility gap on
this machine, not a hack of convenience):

1. **8.3 short paths** (`C:/Progra~1/NVIDIA~2/CUDA/v12.1`) for the CUDA
   Toolkit directory — a CMake `FindCUDA.cmake` bug (policy `CMP0219`)
   mis-escapes backslashes in paths containing spaces (`Program Files`),
   breaking `find_program` calls inside it.
2. **`-allow-unsupported-compiler`** — CUDA 12.1's `nvcc` (Feb 2023) hard-
   rejects MSVC versions newer than what it shipped validated against, and
   this machine's VS2022 (17.14) postdates it by ~2 years. Safe here because
   the project has zero `.cu` files of its own — LibTorch's CUDA kernels are
   already precompiled, so this flag only unblocks CMake's *compiler
   detection* step, never actual nvcc codegen.
3. **`-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH`** — Microsoft's own
   official escape hatch for the matching STL-side static_assert (MSVC's
   `<yvals_core.h>` independently requires CUDA ≥ 12.4 for this MSVC
   version).

There's also a `CUDA::nvToolsExt` (NVTX profiling markers) target that
newer CMake's `FindCUDAToolkit` doesn't create for this CUDA/CMake
combination; `CMakeLists.txt` stands in a no-op `INTERFACE IMPORTED` target
for it — we don't use NVTX profiling markers, so this is inert, not a
missing-feature workaround.

**Performance note**: the loss is fully vectorised (two host syncs per batch).
The remaining bottleneck is data loading: decoding and augmentation run on
the CPU between GPU steps, with no prefetch thread. On CPU at 320 px the C++
trainer ran about 25% faster than ultralytics on the same synthetic set.
cuDNN is optional and not installed here.

Then build. Plain `cmake` isn't on `PATH` on this machine (no system
install, only the venv's vendored copy), so use its full path:

```powershell
..\rubik_training\venv\Scripts\cmake.exe --build build
```

Executables and their runtime DLLs (OpenCV, and Torch when enabled) land in
`build/`.

## Tools

Each tool mirrors its Python counterpart's CLI flags (see
`README_TRAINING.md` for the pipeline walkthrough); run with `--help` for
the full flag list. One-line purpose per tool:

| Tool | Purpose |
|---|---|
| `extract_video_frames` | Sample sharp, non-duplicate frames from a video clip. |
| `dedupe_similar_frames` | Thin near-duplicate frames from an extracted set. |
| `pseudo_label_real_cube_images` | Pre-label frames with a trained model, for faster CVAT review. |
| `yolo_pose_to_coco_keypoints` | Convert YOLO-pose pseudo-labels to a CVAT-importable COCO JSON. |
| `merge_coco_keypoints_datasets` | Merge multiple CVAT COCO-keypoints exports into one dataset. |
| `coco_keypoints_to_yolo_pose` | Convert a merged COCO-keypoints dataset to YOLO-pose train/val. |
| `check_keypoint_label_consistency` | Flag self-intersecting (mislabeled) corner quads. |
| `visualize_keypoint_labels` | Render a contact-sheet of labeled corners for visual QA. |
| `train_cube_pose_8pt` | Train the 8-keypoint cube-pose model (LibTorch, Phase 3). |
| `export_cube_pose_8pt` | Export a trained checkpoint for deployment (LibTorch, Phase 3). |
| `evaluate_sticker_hits` | App-realistic report: would the app sample the right stickers? |
| `tools/ultralytics_to_cpp.py` | Convert `yolov8n-pose.pt` (or any ultralytics pose `.pt`) into the pretrained weights `--model` takes. |
| `tools/bridge_to_ultralytics.py` | The other direction: a C++ checkpoint into ultralytics, for TFLite export. |

## Known deviations from the Python scripts

- **`coco_keypoints_to_yolo_pose`** now gives the same split as the Python
  tool for the same `--seed` (a bit-exact port of CPython's `random`), and its
  `--split-from` reads the Python tool's `split.json`. The one difference: an
  annotation with fewer than 24 keypoint values is skipped instead of being
  canonicalised (the Python tool has the same guard since v8). `--test-group`
  uses `std::regex` (ECMAScript) instead of Python `re`; simple patterns like
  `extra1/vid[12]` behave the same.
- All other Phase-1 tools produced byte-identical (image outputs) or
  structurally-identical (JSON outputs, compared as parsed Python objects)
  results against the originals when run on the same real repo data during
  development.
- **`pseudo_label_real_cube_images`** consumes a TorchScript export (fixed
  input size, single-best-detection already picked) rather than the raw
  ultralytics checkpoint the Python script uses (flexible `--imgsz`,
  ultralytics' own NMS). `--imgsz` here must match whatever `--mobile-imgsz`
  the export was traced at (320 by default) — passing a mismatched value
  will silently produce garbage coordinates, not an error.
