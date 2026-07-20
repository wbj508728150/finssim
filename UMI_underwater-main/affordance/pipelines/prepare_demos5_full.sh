#!/usr/bin/env bash
set -euo pipefail

# Full-dataset preparation up to post-CoTracker inspection.
# Usage:
#   bash affordance/pipelines/prepare_demos5_full.sh
#
# Optional overrides:
#   PYTHON_BIN=/path/to/python
#   REPO_ROOT=/home/li2053/Desktop/UMI_underwater
#   ZARR_OUT=/home/li2053/Desktop/outputs/demos_5_processed_full_112.zarr

REPO_ROOT="${REPO_ROOT:-/home/li2053/Desktop/UMI_underwater}"
PYTHON_BIN="${PYTHON_BIN:-/home/li2053/miniforge3/envs/umi_underwater/bin/python}"
PREPROCESS_CFG="${PREPROCESS_CFG:-$REPO_ROOT/affordance/configs/preprocess.demos5.full.yaml}"
ZARR_OUT="${ZARR_OUT:-/home/li2053/Desktop/outputs/demos_5_processed_full_112.zarr}"
GRIPPER_CALIB="${GRIPPER_CALIB:-/home/li2053/Desktop/iphone2zarr/calibration_intrinsics_15.json}"

cd "$REPO_ROOT"

echo "[1/2] Preprocess demos_5 -> ${ZARR_OUT}"
"$PYTHON_BIN" -m affordance.cli preprocess -- \
  --config "$PREPROCESS_CFG" \
  --detector opencv \
  --gripper-calibration "$GRIPPER_CALIB"

echo "[2/2] Add CoTracker outputs -> ${ZARR_OUT}"
"$PYTHON_BIN" -m affordance.cli track-zarr -- \
  "$ZARR_OUT" \
  --camera-key camera_1 \
  --overwrite

echo "Done. Next: inspect CoTracker quality with web UI or inspect-filter."
