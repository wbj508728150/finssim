# Affordance Pipeline (Release)

This directory contains the paper-aligned, depth-first affordance pipeline:
1. iPhone demo preprocessing and CoTracker integration.
2. Manual CoTracker quality control.
3. Depth generation and normalization metadata.
4. Affordance training with U-Net (`num_primitives=1`).

## Environment
```bash
conda create -n umi_underwater python=3.9 -y
conda activate umi_underwater
pip install -U pip
```

Install your runtime dependencies (PyTorch, OpenCV, zarr, hydra, accelerate, streamlit, etc.) in this environment.

## CLI Surface
```bash
python -m affordance.cli --help
python -m affordance.cli preprocess --help
python -m affordance.cli track-zarr --help
python -m affordance.cli inspect-filter --help
python -m affordance.cli prune-empty-frames --help
python -m affordance.cli depth-add --help
python -m affordance.cli build-dataset --help
python -m affordance.cli train --help
python -m affordance.cli inspect-zarr --help
python -m affordance.cli calibrate-intrinsics --help
```

## iPhone Recording Setup
1. Install **Blackmagic Cam** from the App Store.
2. Open the app and set camera stabilization to **OFF**.
3. Switch camera to **ultra wide (0.5x)**.
4. Record demonstrations and export videos into your `./demos` directory.

## Intrinsics Calibration (Checkerboard Video)
Record a checkerboard video with the same camera mode used for demos, then run:

```bash
python -m affordance.cli calibrate-intrinsics \
  --video /absolute/path/to/checkerboard_video.mov \
  --rows 6 \
  --cols 9 \
  --square-size 0.025 \
  --frame-stride 5 \
  --output /absolute/path/to/calibration_intrinsics.json
```

The output JSON is UMI-compatible and contains:
- `camera_matrix`
- `dist_coeffs`
- `image_size`
- calibration metadata and reprojection errors

Optional raw OpenCV sidecar:

```bash
python -m affordance.cli calibrate-intrinsics \
  --video /absolute/path/to/checkerboard_video.mov \
  --rows 6 \
  --cols 9 \
  --square-size 0.025 \
  --output /absolute/path/to/calibration_intrinsics.json \
  --opencv-raw-output /absolute/path/to/calibration_intrinsics.opencv_raw.json
```

## End-to-End Pipeline
1. Copy `affordance/configs/preprocess.template.yaml` to a local file and edit paths.
2. Preprocess demos into zarr.
3. Run CoTracker append.
4. Inspect and remove bad episodes.
5. (Optional) prune empty CoTracker frames.
6. Add depth with manual anchor config.
7. Build training zarr.
8. Train the affordance model.

### Commands
```bash
# 1) preprocess
python -m affordance.cli preprocess -- \
  --config /absolute/path/to/preprocess.local.yaml

# 2) add cotracker arrays
python -m affordance.cli track-zarr -- \
  /absolute/path/to/demos_processed_112.zarr \
  --camera-key camera_1

# 3) manual QC (delete failed episodes)
python -m affordance.cli inspect-filter \
  /absolute/path/to/demos_processed_112.zarr \
  --metric auto

# 4) optional frame prune after episode filtering
python -m affordance.cli prune-empty-frames \
  /absolute/path/to/demos_processed_112.zarr

# 5) pick manual depth anchor (small ROI near bottom-middle)
python -m affordance.cli depth-add -- \
  pick-anchor \
  --dataset /absolute/path/to/demos_processed_112.zarr \
  --rgb-key camera \
  --out /absolute/path/to/depth_anchors.json

# 6) add depth using Depth Anything V2 smallest model
python -m affordance.cli depth-add -- \
  add-depth \
  --datasets /absolute/path/to/demos_processed_112.zarr \
  --rgb-key camera \
  --model-type vits \
  --checkpoint /absolute/path/to/depth_anything_v2_vits.pth \
  --anchor-config /absolute/path/to/depth_anchors.json

# 7) build affordance zarr (training input format)
python -m affordance.cli build-dataset -- \
  --input /absolute/path/to/demos_processed_112.zarr \
  --output /absolute/path/to/affordance_train_112.zarr \
  --mask-key cotracker \
  --num-primitives 1

# 8) train depth U-Net affordance model
python -m affordance.cli train \
  --config affordance/configs/train_affordance_depth_unet.yaml \
  --local-overrides affordance/configs/local_paths.template.yaml
```

## Training Configs
- Canonical paper/default config: `affordance/configs/train_affordance_depth_unet.yaml`
- Optional RGB profile (non-default): `affordance/configs/train_affordance_rgb_optional.yaml`
- Local W&B override template: `affordance/configs/full_train_wandb.local.template.yaml`

Dry run:

```bash
python -m affordance.cli train \
  --config affordance/configs/train_affordance_depth_unet.yaml \
  --local-overrides affordance/configs/local_paths.template.yaml \
  --dry-run
```

## Augmentation Policy
- Default paper path is **depth-only input** with GPU augmentation enabled.
- Default config disables photometric RGB perturbations (`augmentation.photometric.mode: none`).
- `affordance_augmentation_gpu.py` is the active augmentation engine.
- `train_affordance_rgb_optional.yaml` is an opt-in profile for RGB experiments.

## CoTracker Inspection UI (SSH-Friendly)
```bash
streamlit run affordance/tools/cotracker_web_app.py -- \
  --zarr-path /absolute/path/to/demos_processed_112.zarr \
  --camera-key camera
```

Port-forward and inspect locally:

```bash
ssh -L 8501:localhost:8501 <user>@<server>
```

Open `http://localhost:8501`.

## Released Processed Dataset
- Dataset URL: `TBD_REPLACE_WITH_PUBLIC_LINK`
- Recommended archive checksum command:

```bash
sha256sum /absolute/path/to/your_release_dataset.tar.gz
```

Release checklist:
1. Verify dataset zarr schema with `python -m affordance.cli inspect-zarr`.
2. Record checksum in release notes.
3. Confirm README commands run unchanged with the published data layout.

## Common Failure Modes
- `goal_end_random` behavior: uses last-`goal_end_window_frames` tail sampling with in-tail future-only fallback.
- Mismatched resolution: keep preprocess `camera_1_resize: [112, 112]` aligned with training `resize_to: [112, 112]`.
- Missing depth normalization: ensure `depth-add` finished and metadata exists before training.
- Wrong camera intrinsics: calibration must use the same camera mode as recording (Blackmagic, stabilization OFF, 0.5x).

## Deployment Client Compatibility
For deployment/eval nodes, this repo now provides:

- `affordance.deployment.affordance_client.AffordanceClient`

It supports depth-first calls used by `eval_node.py` (`set_goal_depth`, `get_affordance_depth`) and has a legacy RGB fallback path for older affordance servers.

Minimal import smoke check:

```bash
cd <repo_root>
python -c "from affordance.deployment.affordance_client import AffordanceClient; print(AffordanceClient.__name__)"
```

