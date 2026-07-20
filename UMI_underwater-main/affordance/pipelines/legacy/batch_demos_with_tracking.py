#!/usr/bin/env python3
"""
Combined batch processing script that generates zarr with camera_1 and tracked_gripper_pct.
Processes cam_gripper frames in-memory for AprilTag tracking without saving to disk.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    import yaml
except ImportError as exc:
    raise SystemExit("Missing dependency: pyyaml. Install with `pip install pyyaml`.") from exc

try:
    import zarr
except ImportError as exc:
    raise SystemExit("Missing dependency: zarr. Install with `pip install zarr`.") from exc

from scipy.interpolate import interp1d

# Optional: pupil-apriltags for better detection
try:
    from pupil_apriltags import Detector as AprilTag3Detector
    APRILTAG3_AVAILABLE = True
except ImportError:
    APRILTAG3_AVAILABLE = False

from warp_cam1_to_cam2 import (
    build_remap,
    ensure_matrix,
    load_from_npz,
    load_from_yaml,
    normalize_dist,
    resolve_extrinsics,
    scale_intrinsics,
)


# ============================================================================
# Utility functions from batch_demos_to_zarr.py
# ============================================================================

def parse_size(value, name: str) -> Optional[Tuple[int, int]]:
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        if len(value) != 2:
            raise ValueError(f"{name} must have 2 elements")
        return int(value[0]), int(value[1])
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return None
        if "x" in s.lower():
            parts = s.lower().split("x")
            if len(parts) != 2:
                raise ValueError(f"{name} must be WxH")
            return int(parts[0]), int(parts[1])
        if "," in s:
            parts = s.split(",")
            if len(parts) != 2:
                raise ValueError(f"{name} must be W,H")
            return int(parts[0]), int(parts[1])
    raise ValueError(f"Unsupported {name} format: {value}")


def parse_point(value, name: str) -> Tuple[int, int]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{name} must be a 2-element list")
    return int(value[0]), int(value[1])


def resolve_path(base_dir: Path, path_value: Optional[str]) -> Optional[Path]:
    if path_value is None:
        return None
    path = Path(path_value)
    if not path.is_absolute():
        path = (base_dir / path).resolve()
    return path


def collect_videos(demos_dir: Path, globs: List[str]) -> List[Path]:
    paths = []
    for pattern in globs:
        paths.extend(demos_dir.glob(pattern))
    unique = sorted({p.resolve() for p in paths})
    return unique


def load_intrinsics_json(path: Path) -> Tuple[np.ndarray, np.ndarray, Optional[Tuple[int, int]]]:
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)

    if "camera_matrix" not in data or "dist_coeffs" not in data:
        raise ValueError(f"{path} must contain camera_matrix and dist_coeffs")

    camera_matrix = np.asarray(data["camera_matrix"], dtype=np.float64)
    dist_coeffs = np.asarray(data["dist_coeffs"], dtype=np.float64).reshape(-1)

    image_size = None
    if "image_size" in data:
        image_size = parse_size(data["image_size"], f"{path} image_size")

    return camera_matrix, dist_coeffs, image_size


def load_calibration(
    cfg: dict,
) -> Tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    Optional[np.ndarray],
    Optional[np.ndarray],
    Optional[Tuple[int, int]],
    Optional[Tuple[int, int]],
]:
    load_npz = cfg.get("load_npz")
    load_yaml = cfg.get("load_yaml")
    cam1_json = cfg.get("cam1_intrinsics_json")
    cam2_json = cfg.get("cam2_intrinsics_json")

    sources = [bool(load_npz), bool(load_yaml), bool(cam1_json or cam2_json)]
    if sum(sources) != 1:
        raise ValueError(
            "Provide exactly one of warp.load_npz, warp.load_yaml, or both "
            "warp.cam1_intrinsics_json and warp.cam2_intrinsics_json"
        )

    if load_npz:
        K1, dist1, K2, dist2, R, t = load_from_npz(str(load_npz))
        return K1, dist1, K2, dist2, R, t, None, None
    if load_yaml:
        K1, dist1, K2, dist2, R, t = load_from_yaml(str(load_yaml))
        return K1, dist1, K2, dist2, R, t, None, None

    if not (cam1_json and cam2_json):
        raise ValueError("warp.cam1_intrinsics_json and warp.cam2_intrinsics_json must both be set")

    K1, dist1, size1 = load_intrinsics_json(Path(cam1_json))
    K2, dist2, size2 = load_intrinsics_json(Path(cam2_json))
    return K1, dist1, K2, dist2, None, None, size1, size2


def prepare_mask(mask_path: Path, target_size: Tuple[int, int], alpha: float):
    mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise ValueError(f"Cannot read mask: {mask_path}")

    if mask.ndim == 2:
        mask = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)

    if mask.shape[1] != target_size[0] or mask.shape[0] != target_size[1]:
        mask = cv2.resize(mask, target_size, interpolation=cv2.INTER_AREA)

    if mask.shape[2] == 4:
        mask_bgr = mask[:, :, :3]
        mask_alpha = (mask[:, :, 3].astype(np.float32) / 255.0) * float(alpha)
        return mask_bgr, mask_alpha[:, :, None], None

    return mask[:, :, :3], None, float(alpha)


def apply_mask(frame: np.ndarray, mask_bgr: np.ndarray, mask_alpha: Optional[np.ndarray], alpha: Optional[float]) -> np.ndarray:
    if mask_alpha is not None:
        frame_f = frame.astype(np.float32)
        mask_f = mask_bgr.astype(np.float32)
        blended = frame_f * (1.0 - mask_alpha) + mask_f * mask_alpha
        return blended.astype(np.uint8)
    return cv2.addWeighted(frame, 1.0 - alpha, mask_bgr, alpha, 0.0)


def append_batch(arr: zarr.Array, batch: np.ndarray) -> None:
    if batch.size == 0:
        return
    start = arr.shape[0]
    new_len = start + batch.shape[0]
    arr.resize((new_len,) + arr.shape[1:])
    arr[start:new_len] = batch


# ============================================================================
# AprilTag tracking functions from width_append.py
# ============================================================================

def load_gripper_calibration(path: Path) -> Tuple[np.ndarray, np.ndarray, Optional[Tuple[int, int]]]:
    """Load camera calibration from JSON file."""
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if "camera_matrix" not in data or "dist_coeffs" not in data:
        raise ValueError(f"Calibration file missing camera_matrix or dist_coeffs: {path}")
    K = np.asarray(data["camera_matrix"], dtype=np.float64)
    dist = np.asarray(data["dist_coeffs"], dtype=np.float64).reshape(-1, 1)
    image_size = data.get("image_size")
    if image_size is not None:
        if len(image_size) != 2:
            raise ValueError("image_size must be [width, height]")
        image_size = (int(image_size[0]), int(image_size[1]))
    return K, dist, image_size


def preprocess_image(gray: np.ndarray, method: str = "none") -> np.ndarray:
    """Preprocess grayscale image for better AprilTag detection."""
    if method == "none":
        return gray
    
    processed = gray.copy()
    
    if method in ("clahe", "clahe_sharpen", "all"):
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        processed = clahe.apply(processed)
    
    if method in ("denoise", "all"):
        processed = cv2.fastNlMeansDenoising(processed, None, h=10, templateWindowSize=7, searchWindowSize=21)
    
    if method in ("sharpen", "clahe_sharpen", "all"):
        kernel = np.array([[-1, -1, -1],
                          [-1,  9, -1],
                          [-1, -1, -1]])
        processed = cv2.filter2D(processed, -1, kernel)
        processed = np.clip(processed, 0, 255).astype(np.uint8)
    
    return processed


def detect_markers(
    gray: np.ndarray,
    dictionary: Optional["cv2.aruco_Dictionary"] = None,
    detector: Optional["cv2.aruco_ArucoDetector"] = None,
    params: Optional[object] = None,
    apriltag3_detector: Optional[object] = None,
) -> Tuple[List[np.ndarray], Optional[np.ndarray]]:
    """Detect AprilTag markers in grayscale image."""
    if apriltag3_detector is not None:
        detections = apriltag3_detector.detect(gray)
        if len(detections) == 0:
            return [], None
        
        corners = []
        ids = []
        for det in detections:
            corner_array = det.corners.reshape(1, 4, 2).astype(np.float32)
            corners.append(corner_array)
            ids.append(det.tag_id)
        
        ids = np.array(ids, dtype=np.int32).reshape(-1, 1)
        return corners, ids
    
    elif detector is not None:
        corners, ids, _ = detector.detectMarkers(gray)
        return corners, ids
    
    else:
        corners, ids, _ = cv2.aruco.detectMarkers(gray, dictionary, parameters=params)
        return corners, ids


def detect_markers_multipass(
    gray: np.ndarray,
    dictionary: Optional["cv2.aruco_Dictionary"] = None,
    detector: Optional["cv2.aruco_ArucoDetector"] = None,
    params: Optional[object] = None,
    apriltag3_detector: Optional[object] = None,
    preprocessing: List[str] = None,
) -> Tuple[List[np.ndarray], Optional[np.ndarray]]:
    """Multi-pass detection with different preprocessing strategies."""
    if preprocessing is None:
        preprocessing = ["none", "clahe", "sharpen", "clahe_sharpen"]
    
    best_corners = []
    best_ids = None
    max_detections = 0
    
    for method in preprocessing:
        processed = preprocess_image(gray, method)
        corners, ids = detect_markers(
            processed,
            dictionary=dictionary,
            detector=detector,
            params=params,
            apriltag3_detector=apriltag3_detector,
        )
        
        n_detections = len(corners) if corners else 0
        
        if n_detections > max_detections:
            max_detections = n_detections
            best_corners = corners
            best_ids = ids
        
        if ids is not None and len(ids) >= 2:
            break
    
    return best_corners, best_ids


def solve_tag_pose(
    corners: np.ndarray,
    K: np.ndarray,
    dist: np.ndarray,
    tag_size_mm: float,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Solve for tag pose from corner detections."""
    half = tag_size_mm * 0.5
    obj_pts = np.array(
        [
            [-half, half, 0.0],
            [half, half, 0.0],
            [half, -half, 0.0],
            [-half, -half, 0.0],
        ],
        dtype=np.float64,
    )
    img_pts = corners.reshape(-1, 2).astype(np.float64)
    use_ippe = hasattr(cv2, "SOLVEPNP_IPPE_SQUARE")
    flags = cv2.SOLVEPNP_IPPE_SQUARE if use_ippe else cv2.SOLVEPNP_ITERATIVE

    ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, dist, flags=flags)
    if not ok:
        return None
    return rvec, tvec


def tag0_in_tag1_frame(t0: np.ndarray, r1: np.ndarray, t1: np.ndarray) -> np.ndarray:
    """Compute relative position of tag0 in tag1's coordinate frame."""
    R1, _ = cv2.Rodrigues(r1)
    return R1.T @ (t0 - t1)


def smooth_positions_moving_average(positions: np.ndarray, window: int) -> np.ndarray:
    """Apply moving average smoothing to position data."""
    if window < 1:
        window = 1
    if window > len(positions):
        window = len(positions)
    
    smoothed = np.zeros_like(positions)
    for i in range(len(positions)):
        start = max(0, i - window // 2)
        end = min(len(positions), i + window // 2 + 1)
        smoothed[i] = np.mean(positions[start:end], axis=0)
    return smoothed


def apply_exponential_moving_average(values: np.ndarray, alpha: float = 0.3) -> np.ndarray:
    """Apply exponential moving average filter."""
    if len(values) == 0:
        return values
    
    filtered = np.zeros_like(values)
    filtered[0] = values[0]
    
    for i in range(1, len(values)):
        if not np.isnan(values[i]):
            filtered[i] = alpha * values[i] + (1 - alpha) * filtered[i - 1]
        else:
            filtered[i] = filtered[i - 1]
    
    return filtered


def interpolate_missing_frames(
    frame_indices: np.ndarray,
    values: np.ndarray,
    ep_start: int,
    ep_end: int,
    max_gap: int = 30,
) -> Tuple[np.ndarray, np.ndarray]:
    """Interpolate missing frames from detected values."""
    if len(frame_indices) == 0:
        return np.array([]), np.array([])
    
    gaps = np.diff(frame_indices)
    has_gaps = np.any(gaps > 1)
    
    if not has_gaps:
        if frame_indices[0] - ep_start <= max_gap and ep_end - frame_indices[-1] - 1 <= max_gap:
            all_frames = np.arange(ep_start, ep_end)
            interp_func = interp1d(
                frame_indices,
                values,
                kind='linear',
                fill_value='extrapolate',
                assume_sorted=True,
            )
            all_values = interp_func(all_frames)
            return all_frames, all_values
        else:
            return frame_indices, values
    
    interpolated_frames = []
    interpolated_values = []
    
    for idx, val in zip(frame_indices, values):
        interpolated_frames.append(idx)
        interpolated_values.append(val)
    
    for i in range(len(frame_indices) - 1):
        gap_size = frame_indices[i + 1] - frame_indices[i] - 1
        
        if 0 < gap_size <= max_gap:
            gap_frames = np.arange(frame_indices[i] + 1, frame_indices[i + 1])
            gap_values = np.linspace(
                values[i],
                values[i + 1],
                len(gap_frames) + 2,
            )[1:-1]
            
            for gf, gv in zip(gap_frames, gap_values):
                interpolated_frames.append(gf)
                interpolated_values.append(gv)
    
    sorted_indices = np.argsort(interpolated_frames)
    interpolated_frames = np.array(interpolated_frames)[sorted_indices]
    interpolated_values = np.array(interpolated_values)[sorted_indices]
    
    return interpolated_frames, interpolated_values


def apply_deadzones(pct: float) -> float:
    """Apply deadzones to gripper percentage."""
    if pct <= 5.0:
        return 0.0
    elif pct >= 95.0:
        return 100.0
    else:
        return min(100.0, max(0.0, pct))


# ============================================================================
# Main processing function
# ============================================================================

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Batch process demo videos into zarr with camera_1 and tracked_gripper_pct (no cam_gripper saved)."
    )
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    
    # AprilTag tracking options
    parser.add_argument("--gripper-calibration", type=Path, 
                       default=Path("./calibration_intrinsics_15.json"),
                       help="Calibration JSON for gripper camera (default: ./calibration_intrinsics_15.json)")
    parser.add_argument("--tag0", type=int, default=0, help="First AprilTag ID (default: 0)")
    parser.add_argument("--tag1", type=int, default=1, help="Second AprilTag ID (default: 1)")
    parser.add_argument("--tag-size-mm", type=float, default=30.0, help="AprilTag size in mm (default: 30.0)")
    parser.add_argument("--smooth", type=str, default="moving_average",
                       choices=["moving_average", "ema", "none"],
                       help="Smoothing method (default: moving_average)")
    parser.add_argument("--smooth-window", type=int, default=7, help="Smoothing window size (default: 7)")
    parser.add_argument("--ema-alpha", type=float, default=0.3, help="EMA alpha (default: 0.3)")
    parser.add_argument("--min-distance-mm", type=float, default=-3.5,
                       help="Min distance for open gripper (default: -3.5)")
    parser.add_argument("--max-distance-mm", type=float, default=15.5,
                       help="Max distance for closed gripper (default: 15.5)")
    parser.add_argument("--max-gap", type=int, default=60,
                       help="Max gap to interpolate (default: 60)")
    parser.add_argument("--detector", type=str, default="apriltag3",
                       choices=["opencv", "apriltag3"],
                       help="Detector type (default: apriltag3)")
    
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    with config_path.open("r", encoding="utf-8") as fh:
        config = yaml.safe_load(fh)

    base_dir = config_path.parent
    demos_dir = resolve_path(base_dir, config.get("demos_dir", "./demos"))
    output_zarr = resolve_path(base_dir, config.get("output_zarr", "./demos.zarr"))

    if demos_dir is None or not demos_dir.exists():
        raise ValueError(f"demos_dir not found: {demos_dir}")

    video_globs = config.get("video_globs", ["*.mov", "*.MOV", "*.mp4", "*.MP4"])
    videos = collect_videos(demos_dir, video_globs)
    if not videos:
        raise ValueError(f"No videos found in {demos_dir} with globs {video_globs}")

    # Load warp configuration
    warp_cfg = config.get("warp", {})
    warp_cfg["load_npz"] = resolve_path(base_dir, warp_cfg.get("load_npz"))
    warp_cfg["load_yaml"] = resolve_path(base_dir, warp_cfg.get("load_yaml"))
    warp_cfg["cam1_intrinsics_json"] = resolve_path(base_dir, warp_cfg.get("cam1_intrinsics_json"))
    warp_cfg["cam2_intrinsics_json"] = resolve_path(base_dir, warp_cfg.get("cam2_intrinsics_json"))
    target_size = parse_size(warp_cfg.get("target_size"), "warp.target_size")
    if target_size is None:
        raise ValueError("warp.target_size is required")

    calib_size1 = parse_size(warp_cfg.get("calib_size1"), "warp.calib_size1")
    calib_size2 = parse_size(warp_cfg.get("calib_size2"), "warp.calib_size2")
    mode = warp_cfg.get("mode", "infinite")
    plane_z = warp_cfg.get("plane_z")
    extrinsic_direction = warp_cfg.get("extrinsic_direction", "cam2_to_cam1")

    if mode == "plane_z" and plane_z is None:
        raise ValueError("warp.plane_z is required when mode=plane_z")

    K1, dist1, K2, dist2, R, t, calib1_from_json, calib2_from_json = load_calibration(warp_cfg)
    K1 = ensure_matrix(K1, (3, 3), "K1")
    K2 = ensure_matrix(K2, (3, 3), "K2")
    dist1 = normalize_dist(dist1)
    dist2 = normalize_dist(dist2)

    if warp_cfg.get("R") is not None:
        R = np.asarray(warp_cfg["R"], dtype=np.float64)
    if warp_cfg.get("t") is not None:
        t = np.asarray(warp_cfg["t"], dtype=np.float64)

    if calib_size1 is None and calib1_from_json is not None:
        calib_size1 = calib1_from_json
    if calib_size2 is None and calib2_from_json is not None:
        calib_size2 = calib2_from_json

    # Load overlay configuration
    overlay_cfg = config.get("overlay", {})
    mask_path = resolve_path(base_dir, overlay_cfg.get("mask_path"))
    if mask_path is None:
        raise ValueError("overlay.mask_path is required")
    alpha = float(overlay_cfg.get("alpha", 1.0))

    # Load cam_gripper crop configuration
    cam_gripper_cfg = config.get("cam_gripper_crop", {})
    top_left = parse_point(cam_gripper_cfg.get("top_left"), "cam_gripper_crop.top_left")
    bottom_right = parse_point(cam_gripper_cfg.get("bottom_right"), "cam_gripper_crop.bottom_right")
    crop_w = bottom_right[0] - top_left[0]
    crop_h = bottom_right[1] - top_left[1]
    if crop_w <= 0 or crop_h <= 0:
        raise ValueError("cam_gripper_crop bottom_right must be greater than top_left")

    camera_1_size = parse_size(config.get("camera_1_resize", [224, 224]), "camera_1_resize")
    if camera_1_size is None:
        raise ValueError("camera_1_resize is required")

    # Zarr configuration
    zarr_cfg = config.get("zarr", {})
    chunk_len = int(zarr_cfg.get("chunk_len", 100))
    overwrite = bool(zarr_cfg.get("overwrite", False))

    if chunk_len <= 0:
        raise ValueError("zarr.chunk_len must be > 0")

    if output_zarr.exists():
        if overwrite:
            if output_zarr.is_dir():
                shutil.rmtree(output_zarr)
            else:
                output_zarr.unlink()
        else:
            raise ValueError(f"Output exists: {output_zarr}. Set zarr.overwrite=true to replace.")

    output_zarr.parent.mkdir(parents=True, exist_ok=True)

    # Load gripper calibration for AprilTag tracking
    gripper_calib_path = resolve_path(base_dir, args.gripper_calibration)
    if not gripper_calib_path.exists():
        raise ValueError(f"Gripper calibration not found: {gripper_calib_path}")
    
    K_gripper, dist_gripper, calib_size_gripper = load_gripper_calibration(gripper_calib_path)
    
    # Scale gripper intrinsics to crop size
    gripper_frame_size = (crop_w, crop_h)
    if calib_size_gripper is not None and calib_size_gripper != gripper_frame_size:
        K_gripper = scale_intrinsics(K_gripper, calib_size_gripper, gripper_frame_size)
        print(f"Scaled gripper intrinsics from {calib_size_gripper} to {gripper_frame_size}")
    
    # Setup AprilTag detector
    apriltag3_detector = None
    detector = None
    aruco_dict = None
    aruco_params = None
    
    if args.detector == "apriltag3":
        if not APRILTAG3_AVAILABLE:
            raise ImportError(
                "AprilTag3 detector requested but pupil-apriltags not installed.\n"
                "Install with: pip install pupil-apriltags"
            )
        
        at3_params = {
            'families': 'tag36h11',
            'nthreads': 4,
            'quad_decimate': 1.0,
            'quad_sigma': 0.0,
            'refine_edges': 1,
            'decode_sharpening': 0.25,
        }
        
        apriltag3_detector = AprilTag3Detector(**at3_params)
        print(f"Using AprilTag3 detector")
    else:
        aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
        aruco_params = cv2.aruco.DetectorParameters()
        if hasattr(cv2.aruco, "ArucoDetector"):
            detector = cv2.aruco.ArucoDetector(aruco_dict, aruco_params)
        else:
            detector = None
        print(f"Using OpenCV ArUco detector")

    # Create zarr dataset.
    # camera_1 (CHW) is kept for legacy tracking compatibility.
    # camera (HWC) is added for depth/build scripts that expect HWC.
    root = zarr.open(str(output_zarr), mode="w")
    data_group = root.create_group("data")
    
    camera_1_arr = data_group.create_dataset(
        "camera_1",
        shape=(0, 3, camera_1_size[1], camera_1_size[0]),
        chunks=(chunk_len, 3, camera_1_size[1], camera_1_size[0]),
        dtype=np.uint8,
    )
    camera_arr = data_group.create_dataset(
        "camera",
        shape=(0, camera_1_size[1], camera_1_size[0], 3),
        chunks=(chunk_len, camera_1_size[1], camera_1_size[0], 3),
        dtype=np.uint8,
    )
    
    tracked_gripper_pct_arr = data_group.create_dataset(
        "tracked_gripper_pct",
        shape=(0, 1),
        chunks=(5000, 1),
        dtype=np.float32,
        fill_value=0.0,
    )

    mask_bgr, mask_alpha, mask_uniform_alpha = prepare_mask(mask_path, target_size, alpha)

    print(f"\n{'='*60}")
    print("Processing Videos with Combined Tracking")
    print(f"{'='*60}")
    print(f"Videos found: {len(videos)}")
    print(f"Output: {output_zarr}")
    print(f"Saving: camera_1 + camera ({camera_1_size}) + tracked_gripper_pct")
    print(f"NOT saving: cam_gripper (processed in-memory only)")
    print(f"AprilTag tracking: tag{args.tag0} → tag{args.tag1}, {args.tag_size_mm}mm")
    print(f"Distance range: {args.max_distance_mm}mm (closed/0%) → {args.min_distance_mm}mm (open/100%)")
    print(f"{'='*60}\n")

    episode_ends = []
    total_frames = 0
    
    for video_idx, video_path in enumerate(videos):
        print(f"\n[Video {video_idx + 1}/{len(videos)}] {video_path.name}")
        
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {video_path}")

        src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if src_w < bottom_right[0] or src_h < bottom_right[1]:
            raise ValueError(
                f"cam_gripper_crop exceeds frame size for {video_path}: "
                f"frame {src_w}x{src_h}, crop BR {bottom_right}"
            )

        # Scale intrinsics for this video
        K1_use = K1.copy()
        K2_use = K2.copy()
        if calib_size1 is not None and calib_size1 != (src_w, src_h):
            K1_use = scale_intrinsics(K1_use, calib_size1, (src_w, src_h))
        if calib_size2 is not None and calib_size2 != target_size:
            K2_use = scale_intrinsics(K2_use, calib_size2, target_size)

        R_use, t_use = resolve_extrinsics(R, t, extrinsic_direction)
        map_x, map_y = build_remap(
            K1=K1_use,
            dist1=dist1,
            K2=K2_use,
            dist2=dist2,
            target_size=target_size,
            R=R_use,
            t=t_use,
            mode=mode,
            plane_z=plane_z,
        )

        # Process video frames
        buffer_camera_1 = []
        buffer_camera = []
        episode_distances = []
        episode_frame_indices = []
        frames_in_video = 0
        ep_start_frame = total_frames
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Extract gripper crop for AprilTag tracking
            crop = frame[top_left[1] : bottom_right[1], top_left[0] : bottom_right[0]]
            
            # Convert crop to grayscale for detection
            gray_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            
            # Detect AprilTags
            corners, ids = detect_markers_multipass(
                gray_crop,
                dictionary=aruco_dict,
                detector=detector,
                params=aruco_params,
                apriltag3_detector=apriltag3_detector,
                preprocessing=["none", "clahe", "sharpen", "clahe_sharpen"],
            )
            
            # Calculate distance if both tags detected
            distance_mm = None
            if ids is not None and len(ids) > 0:
                poses: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
                
                for i, tag_id in enumerate(ids.flatten().tolist()):
                    if tag_id not in (args.tag0, args.tag1):
                        continue
                    
                    result = solve_tag_pose(corners[i], K_gripper, dist_gripper, args.tag_size_mm)
                    if result is not None:
                        poses[tag_id] = result
                
                if args.tag0 in poses and args.tag1 in poses:
                    r0, t0 = poses[args.tag0]
                    r1, t1 = poses[args.tag1]
                    rel = tag0_in_tag1_frame(t0, r1, t1)
                    distance_mm = float(rel[1])
            
            if distance_mm is not None:
                episode_distances.append(distance_mm)
                episode_frame_indices.append(total_frames)
            
            # Process camera_1 (warp + mask + resize)
            warped = cv2.remap(
                frame,
                map_x,
                map_y,
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            masked = apply_mask(warped, mask_bgr, mask_alpha, mask_uniform_alpha)
            resized = cv2.resize(masked, camera_1_size, interpolation=cv2.INTER_AREA)
            resized_chw = np.transpose(resized, (2, 0, 1))
            
            buffer_camera_1.append(resized_chw)
            buffer_camera.append(resized)
            frames_in_video += 1
            total_frames += 1

            # Flush buffer if full
            if len(buffer_camera_1) >= chunk_len:
                batch_cam1 = np.stack(buffer_camera_1, axis=0)
                batch_cam = np.stack(buffer_camera, axis=0)
                append_batch(camera_1_arr, batch_cam1)
                append_batch(camera_arr, batch_cam)
                buffer_camera_1.clear()
                buffer_camera.clear()

        cap.release()

        # Flush remaining frames
        if buffer_camera_1:
            batch_cam1 = np.stack(buffer_camera_1, axis=0)
            batch_cam = np.stack(buffer_camera, axis=0)
            append_batch(camera_1_arr, batch_cam1)
            append_batch(camera_arr, batch_cam)

        if frames_in_video == 0:
            print(f"  Warning: no frames read")
            continue

        episode_ends.append(total_frames)
        
        # Process AprilTag tracking for this episode
        print(f"  Frames: {frames_in_video}, Detections: {len(episode_distances)} ({100*len(episode_distances)/frames_in_video:.1f}%)")
        
        if len(episode_distances) > 0:
            # Convert to numpy arrays
            distances_mm = np.array(episode_distances)
            frame_indices = np.array(episode_frame_indices)
            
            # Interpolate missing frames
            original_detections = len(frame_indices)
            frame_indices, distances_mm = interpolate_missing_frames(
                frame_indices,
                distances_mm,
                ep_start_frame,
                total_frames,
                max_gap=args.max_gap,
            )
            
            if len(frame_indices) > original_detections:
                interpolated_count = len(frame_indices) - original_detections
                print(f"  Interpolated {interpolated_count} missing frames")
            
            # Apply smoothing
            if args.smooth == 'moving_average' and args.smooth_window > 1:
                distances_mm = smooth_positions_moving_average(
                    distances_mm.reshape(-1, 1), args.smooth_window
                ).flatten()
            elif args.smooth == 'ema':
                distances_mm = apply_exponential_moving_average(distances_mm, args.ema_alpha)
            
            # Convert to normalized gripper percentage
            distance_range = args.max_distance_mm - args.min_distance_mm
            gripper_pct_normalized = (args.max_distance_mm - distances_mm) / distance_range
            gripper_pct_normalized = np.clip(gripper_pct_normalized, 0.0, 1.0)
            
            # Apply deadzones
            gripper_pct_display = gripper_pct_normalized * 100.0
            gripper_pct_display = np.array([apply_deadzones(pct) for pct in gripper_pct_display])
            gripper_pct_normalized = gripper_pct_display / 100.0
            
            # Extend tracked_gripper_pct array and write tracked frames
            current_len = tracked_gripper_pct_arr.shape[0]
            new_len = total_frames
            tracked_gripper_pct_arr.resize((new_len, 1))
            
            # Initialize new frames to 0
            if current_len < new_len:
                tracked_gripper_pct_arr[current_len:new_len, 0] = 0.0
            
            # Write detected/interpolated values
            for i, frame_idx in enumerate(frame_indices):
                tracked_gripper_pct_arr[frame_idx, 0] = gripper_pct_normalized[i]
            
            print(f"  Distance: [{distances_mm.min():.2f}, {distances_mm.max():.2f}]mm")
            print(f"  Gripper %: [{gripper_pct_display.min():.1f}, {gripper_pct_display.max():.1f}]%")
        else:
            # No detections - extend array with zeros
            current_len = tracked_gripper_pct_arr.shape[0]
            new_len = total_frames
            tracked_gripper_pct_arr.resize((new_len, 1))
            if current_len < new_len:
                tracked_gripper_pct_arr[current_len:new_len, 0] = 0.0
            print(f"  Warning: No valid AprilTag detections")

    # Verify array sizes match
    if camera_1_arr.shape[0] != tracked_gripper_pct_arr.shape[0]:
        raise RuntimeError(
            f"Frame count mismatch: camera_1 {camera_1_arr.shape[0]} vs "
            f"tracked_gripper_pct {tracked_gripper_pct_arr.shape[0]}"
        )
    if camera_arr.shape[0] != tracked_gripper_pct_arr.shape[0]:
        raise RuntimeError(
            f"Frame count mismatch: camera {camera_arr.shape[0]} vs "
            f"tracked_gripper_pct {tracked_gripper_pct_arr.shape[0]}"
        )

    # Save episode metadata
    meta_group = root.create_group("meta")
    meta_group.create_dataset(
        "episode_ends",
        data=np.asarray(episode_ends, dtype=np.int64),
        shape=(len(episode_ends),),
        dtype=np.int64,
    )
    
    print(f"\n{'='*60}")
    print("Processing Complete!")
    print(f"{'='*60}")
    print(f"Total frames: {total_frames}")
    print(f"Episodes: {len(episode_ends)}")
    print(f"Output: {output_zarr}")
    print(f"  - camera_1: {camera_1_arr.shape}")
    print(f"  - camera: {camera_arr.shape}")
    print(f"  - tracked_gripper_pct: {tracked_gripper_pct_arr.shape}")
    print(f"{'='*60}\n")
    
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        raise SystemExit(1)
