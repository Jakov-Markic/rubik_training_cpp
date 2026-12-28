# Getting a trained checkpoint into the Flutter app

## TL;DR

You trained with `train_cube_pose_8pt.exe` (C++). To get that model into the
app:

1. **Bridge** it into a real ultralytics checkpoint (commands below). The
   bridged model gives the same predictions as the C++ model (see
   [Verification status](#verification-status)).
2. **Export** that bridged checkpoint to TFLite, on Colab or WSL2 (Ultralytics'
   exporter needs Linux/macOS, not Windows).
3. **Copy** the resulting `.tflite` into `solve_my_cube/assets/models/`.

Full commands for all three steps are below. If you'd rather skip the
bridge entirely, [Option A](#option-a--use-the-python-pipeline-instead)
covers using the already-working Python-trained checkpoint instead.

## Why a bridge step is needed at all

`train_cube_pose_8pt.exe`'s checkpoints are **LibTorch-native archives**
(`torch::save` format) — not ultralytics checkpoints, not TorchScript
files. `ultralytics.YOLO()`, `torch.jit.load()`, and every TFLite
conversion tool have no idea what to do with one directly. Colab and WSL2
both exist to solve a *different* problem (running Ultralytics' TFLite
exporter somewhere other than native Windows) — neither helps until the
checkpoint is already a real ultralytics model in memory.

## Step 1 — Bridge the checkpoint

Two commands: one in C++ (exports your weights as a plain, Python-readable
file), one in Python (copies them into a real ultralytics model). Run both
locally — no Colab needed for this step, `rubik_training/venv` already has
everything required.

```powershell
# From rubik_training_cpp\, with your C++ checkpoint already trained:
.\build\export_cube_pose_8pt.exe `
  --weights runs_cpp\pose\cube_corners_8pt_v1\weights\best.pt `
  --pickle-out bridge_out\cpp_state.pt
```

```powershell
# From rubik_training\:
.\venv\Scripts\python.exe ..\rubik_training_cpp\tools\bridge_to_ultralytics.py `
  --cpp-state ..\rubik_training_cpp\bridge_out\cpp_state.pt `
  --reference runs\pose\cube_corners_8pt_cvat_v8\weights\best.pt `
  --output ..\rubik_training_cpp\bridge_out\bridged.pt
```

`--reference` just supplies the correct *architecture*: any ultralytics 8.4
checkpoint with `nc=1, kpt_shape=[8,3]`, such as a v8 run's `best.pt`. Its
weights are entirely overwritten by `--cpp-state`'s. The script refuses a
reference built by an older ultralytics (SPPF with an activation, or a
different BatchNorm eps), because the copied weights would then run in a
different network. You'll get a `bridged.pt` that
`ultralytics.YOLO()` can load like any other checkpoint.

**Add `--verify-images <path1> <path2> ...` and `--verify-imgsz <N>`** to
print the bridged model's raw predictions on specific images, in the same
format `train_cube_pose_8pt.exe --eval-only <checkpoint>` prints for the
original C++ model — useful for sanity-checking a specific bridge before
trusting it (see [Verification status](#verification-status)).

## Step 2 — Export the bridged checkpoint to TFLite

*(This is the same step `rubik_training/export_tflite.py` and
`colab_export_tflite.py` document for a Python-trained checkpoint —
`bridged.pt` behaves identically to any other ultralytics checkpoint from
here on. `export_tflite.py --weights bridged.pt` also writes the
`model_contract.json` the app ships next to the model.)*

Ultralytics' TFLite exporter needs Linux or macOS. Two ways to get one:

### Colab (cloud, zero local setup)

1. Go to <https://colab.research.google.com>, new notebook.
2. ```python
   !pip install -q ultralytics
   from google.colab import files
   uploaded = files.upload()  # choose bridged.pt
   ```
3. ```python
   from ultralytics import YOLO
   model = YOLO("bridged.pt")
   exported = model.export(format="tflite", imgsz=320, nms=False, half=False)
   ```
4. ```python
   import shutil
   shutil.copy(exported, "cube_pose_8pt.tflite")
   files.download("cube_pose_8pt.tflite")
   ```

Pros: free, nothing to install. Cons: uploads your checkpoint to Google's
servers, needs internet, manual upload/download every time you export a
new checkpoint.

### WSL2 (local, one-time setup, nothing leaves your machine)

WSL2 is a real Ubuntu Linux environment running locally on the same
Windows machine — no cloud, no upload, and it reads your Windows files
directly.

**One-time setup:**

```powershell
# In an elevated (Administrator) PowerShell:
wsl --install
# Reboot if prompted, then open the new "Ubuntu" app from the Start menu
# and create a Linux username/password when asked.
```

```bash
# Inside the Ubuntu terminal:
sudo apt update && sudo apt install -y python3-pip python3-venv
python3 -m venv ~/tflite-export
source ~/tflite-export/bin/activate
pip install ultralytics
```

**Running an export** (repeat this part each time — your Windows `C:`
drive is mounted at `/mnt/c/` inside WSL, so no file copying needed):

```bash
source ~/tflite-export/bin/activate
yolo export \
  model=/mnt/c/Users/User/Desktop/SolveMeCube/rubik_training_cpp/bridge_out/bridged.pt \
  format=tflite imgsz=320 nms=False half=False
```

The resulting `.tflite` lands right there via `/mnt/c/` — nothing to
download or transfer.

### Colab vs. WSL2

| | Colab | WSL2 |
|---|---|---|
| Setup | None | ~1-2GB install, one-time |
| Your checkpoint leaves your machine? | Yes (uploaded to Google) | No |
| Needs internet to run an export | Yes | No (after setup) |
| Repeat exports | Manual upload/download each time | Just rerun one command |

If you'll be iterating (retraining, re-bridging, re-exporting) more than
once, WSL2 pays for its setup cost quickly. Colab is the lower-commitment
way to try the whole flow once.

## Step 3 — Get the `.tflite` into the app

1. Copy it to `solve_my_cube/assets/models/cube_pose_8pt.tflite`,
   replacing the existing one.
2. Confirm the export's `imgsz` (320 above) matches
   `RubikDetector.inputSize` in
   `solve_my_cube/lib/services/detector_service.dart` (also 320 by
   default) — they're commented pointing at each other specifically so a
   mismatch is easy to catch.
3. ```powershell
   cd solve_my_cube
   flutter pub get
   flutter run
   ```

## Verification status

The bridge's name-correspondence table (`tools/bridge_to_ultralytics.py`'s
`MODULE_MAP`) was derived by diffing real ultralytics parameter shapes
against this C++ architecture: all 397 tensors map, and
`load_state_dict(strict=True)` succeeds.

Earlier, bridged models reported 20-90% lower confidence than the C++ model
itself. That had two causes in the C++ model, both now fixed: its BatchNorm
used LibTorch's eps 1e-5 instead of ultralytics' 1e-3, and its SPPF had an
activation that ultralytics 8.4 does not have. With both fixed:

- The same weights give the same raw outputs in LibTorch and ultralytics
  (checked tensor-for-tensor with `yolov8n-pose.pt`).
- A C++-trained `best.pt`, bridged and run through ultralytics by
  `rubik_training/evaluate_sticker_hits.py`, scored exactly like the C++
  checkpoint run through `evaluate_sticker_hits`: the same hits on every
  image, corner errors within 0.0004 edge lengths.

Checkpoints trained before this fix are a different network and should be
retrained, not bridged. Before shipping any model, compare its sticker-hit
report with the current app model's.

## Option A — use the Python pipeline instead

If you'd rather sidestep the bridge entirely: the Python training pipeline
(`rubik_training/train_cube_pose_8pt.py`) produces a real ultralytics
checkpoint directly, with a longer production track record.

- **Retrain**: `cd rubik_training`, then
  `.\venv\Scripts\python.exe train_cube_pose_8pt.py --prepare --device 0`.
- **Reuse the existing one**:
  `rubik_training/runs/pose/cube_corners_8pt_cvat_v4/weights/best.pt` is
  already trained and sitting there (this is what the app currently ships
  from — see `README_TRAINING.md` for a caveat about a dataset
  contamination issue found and fixed since it was trained).

  **Watch out**: that same `weights/` folder also contains
  `best.torchscript`, `cube_pose_8pt.torchscript`, and
  `cube_pose_8pt.ptl` — already-exported TorchScript/mobile files sitting
  right next to the real checkpoint with easy-to-confuse names. Only
  `best.pt` (6.5MB) is the raw checkpoint Step 2 above expects; feeding it
  one of the others produces `"best.pt is a TorchScript archive, not an
  Ultralytics PyTorch checkpoint"` or similar.

Either way, once you have a real ultralytics `.pt` (from here, or from the
bridge above), it's the same Step 2 / Step 3 above.
