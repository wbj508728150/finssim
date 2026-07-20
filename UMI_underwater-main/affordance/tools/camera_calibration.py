from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np


def build_umi_intrinsics_payload(
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    image_size: Tuple[int, int],
    checkerboard_rows: int,
    checkerboard_cols: int,
    square_size: float,
    frames_scanned: int,
    frames_sampled: int,
    detections_used: int,
    rms_reprojection_error: float,
    mean_per_view_reprojection_error: float,
) -> Dict[str, object]:
    width, height = int(image_size[0]), int(image_size[1])
    return {
        "camera_matrix": np.asarray(camera_matrix, dtype=np.float64).tolist(),
        "dist_coeffs": np.asarray(dist_coeffs, dtype=np.float64).reshape(-1).tolist(),
        "image_size": [width, height],
        "calibration": {
            "method": "opencv_calibrateCamera_checkerboard_video",
            "checkerboard": {
                "rows": int(checkerboard_rows),
                "cols": int(checkerboard_cols),
                "square_size_m": float(square_size),
            },
            "frames": {
                "scanned": int(frames_scanned),
                "sampled": int(frames_sampled),
                "detections_used": int(detections_used),
            },
            "reprojection_error": {
                "rms": float(rms_reprojection_error),
                "mean_per_view": float(mean_per_view_reprojection_error),
            },
        },
    }


def _build_object_points(
    checkerboard_rows: int,
    checkerboard_cols: int,
    square_size: float,
) -> np.ndarray:
    objp = np.zeros((checkerboard_rows * checkerboard_cols, 3), dtype=np.float32)
    grid = np.mgrid[0:checkerboard_cols, 0:checkerboard_rows].T.reshape(-1, 2)
    objp[:, :2] = grid.astype(np.float32)
    objp[:, :2] *= float(square_size)
    return objp


def _compute_mean_per_view_error(
    cv2,
    object_points: Sequence[np.ndarray],
    image_points: Sequence[np.ndarray],
    rvecs: Sequence[np.ndarray],
    tvecs: Sequence[np.ndarray],
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
) -> float:
    errs: List[float] = []
    for obj, img, rvec, tvec in zip(object_points, image_points, rvecs, tvecs):
        projected, _ = cv2.projectPoints(obj, rvec, tvec, camera_matrix, dist_coeffs)
        projected = projected.reshape(-1, 2)
        target = img.reshape(-1, 2)
        if projected.shape != target.shape or projected.size == 0:
            continue
        per_point = np.linalg.norm(projected - target, axis=1)
        errs.append(float(np.mean(per_point)))
    if not errs:
        return math.inf
    return float(np.mean(errs))


def run_calibrate_intrinsics(
    *,
    video_path: Path,
    checkerboard_rows: int,
    checkerboard_cols: int,
    square_size: float,
    frame_stride: int,
    max_frames: int,
    max_detections: int,
    min_detections: int,
    output_path: Path,
    opencv_raw_output_path: Path | None,
) -> int:
    if checkerboard_rows <= 0 or checkerboard_cols <= 0:
        print("ERROR: --rows and --cols must be positive.", file=sys.stderr)
        return 2
    if square_size <= 0:
        print("ERROR: --square-size must be > 0.", file=sys.stderr)
        return 2
    if not video_path.exists():
        print(f"ERROR: Video not found: {video_path}", file=sys.stderr)
        return 2

    try:
        import cv2
    except Exception as exc:  # pragma: no cover - dependency/runtime guard
        print(f"ERROR: OpenCV import failed: {exc}", file=sys.stderr)
        return 2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"ERROR: Failed to open video: {video_path}", file=sys.stderr)
        return 2

    pattern_size = (int(checkerboard_cols), int(checkerboard_rows))
    criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        30,
        1e-3,
    )
    objp = _build_object_points(
        checkerboard_rows=checkerboard_rows,
        checkerboard_cols=checkerboard_cols,
        square_size=square_size,
    )

    object_points: List[np.ndarray] = []
    image_points: List[np.ndarray] = []
    scanned = 0
    sampled = 0
    detections = 0
    image_size: Tuple[int, int] | None = None

    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        scanned += 1

        if frame_stride > 1 and frame_idx % frame_stride != 0:
            frame_idx += 1
            continue

        sampled += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if image_size is None:
            image_size = (int(gray.shape[1]), int(gray.shape[0]))

        found, corners = cv2.findChessboardCornersSB(gray, pattern_size, None)
        if not found:
            flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
            found, corners = cv2.findChessboardCorners(gray, pattern_size, flags)
            if found:
                corners = cv2.cornerSubPix(
                    gray,
                    corners,
                    (11, 11),
                    (-1, -1),
                    criteria,
                )

        if found:
            object_points.append(objp.copy())
            image_points.append(corners)
            detections += 1
            if detections >= max_detections:
                break

        if sampled >= max_frames:
            break
        frame_idx += 1

    cap.release()

    if detections < min_detections:
        print(
            "ERROR: Not enough checkerboard detections. "
            f"Need >= {min_detections}, got {detections}.",
            file=sys.stderr,
        )
        return 2
    if image_size is None:
        print("ERROR: No frames decoded from the video.", file=sys.stderr)
        return 2

    rms, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
        object_points,
        image_points,
        image_size,
        None,
        None,
    )
    mean_per_view_error = _compute_mean_per_view_error(
        cv2=cv2,
        object_points=object_points,
        image_points=image_points,
        rvecs=rvecs,
        tvecs=tvecs,
        camera_matrix=camera_matrix,
        dist_coeffs=dist_coeffs,
    )

    payload = build_umi_intrinsics_payload(
        camera_matrix=camera_matrix,
        dist_coeffs=dist_coeffs,
        image_size=image_size,
        checkerboard_rows=checkerboard_rows,
        checkerboard_cols=checkerboard_cols,
        square_size=square_size,
        frames_scanned=scanned,
        frames_sampled=sampled,
        detections_used=detections,
        rms_reprojection_error=float(rms),
        mean_per_view_reprojection_error=float(mean_per_view_error),
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if opencv_raw_output_path is not None:
        raw_payload = {
            "camera_matrix": np.asarray(camera_matrix, dtype=np.float64).tolist(),
            "dist_coeffs": np.asarray(dist_coeffs, dtype=np.float64).reshape(-1).tolist(),
            "rvecs": [np.asarray(v, dtype=np.float64).reshape(-1).tolist() for v in rvecs],
            "tvecs": [np.asarray(v, dtype=np.float64).reshape(-1).tolist() for v in tvecs],
            "rms_reprojection_error": float(rms),
        }
        opencv_raw_output_path.parent.mkdir(parents=True, exist_ok=True)
        opencv_raw_output_path.write_text(json.dumps(raw_payload, indent=2), encoding="utf-8")

    print("Calibration completed.")
    print(f"Video: {video_path}")
    print(f"Output: {output_path}")
    print(f"Image size: {image_size[0]}x{image_size[1]}")
    print(f"Frames scanned: {scanned}")
    print(f"Frames sampled: {sampled}")
    print(f"Detections used: {detections}")
    print(f"RMS reprojection error: {float(rms):.6f}")
    print(f"Mean per-view reprojection error: {float(mean_per_view_error):.6f}")
    if opencv_raw_output_path is not None:
        print(f"OpenCV raw output: {opencv_raw_output_path}")
    return 0

