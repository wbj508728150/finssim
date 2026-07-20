#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-/home/li2053/miniforge3/envs/umi_underwater/bin/python}"
ZARR_PATH="${ZARR_PATH:-/home/li2053/Desktop/outputs/demos_5_processed_full_112.zarr}"
TARGET_FRAMES="${TARGET_FRAMES:-119667}"
CAMERA_KEY="${CAMERA_KEY:-camera_1}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
POLL_SECONDS="${POLL_SECONDS:-30}"
REPO_ROOT="${REPO_ROOT:-/home/li2053/Desktop/UMI_underwater}"
export ZARR_PATH

echo "[wait] monitoring ${ZARR_PATH} until frames >= ${TARGET_FRAMES}"
while true; do
  if [[ -d "${ZARR_PATH}" ]]; then
    frames="$("${PYTHON_BIN}" - <<'PY'
import os
import zarr

path = os.environ["ZARR_PATH"]
try:
    root = zarr.open(path, mode="r")
    print(int(root["data"]["camera"].shape[0]))
except Exception:
    print(0)
PY
)"
    if [[ "${frames}" =~ ^[0-9]+$ ]] && (( frames >= TARGET_FRAMES )); then
      echo "[wait] preprocess appears complete (frames=${frames})"
      break
    fi
    echo "[wait] current frames=${frames}, sleeping ${POLL_SECONDS}s"
  else
    echo "[wait] zarr path not present yet, sleeping ${POLL_SECONDS}s"
  fi
  sleep "${POLL_SECONDS}"
done

echo "[track] launching GPU CoTracker on ${ZARR_PATH}"
cd "${REPO_ROOT}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" "${PYTHON_BIN}" -m affordance.cli track-zarr -- \
  "${ZARR_PATH}" \
  --camera-key "${CAMERA_KEY}" \
  --overwrite

echo "[done] tracking stage completed"
