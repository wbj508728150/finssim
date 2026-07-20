#!/usr/bin/env python3
"""
Process AprilTag tracking from demos.zarr cam_gripper episodes.
Computes gripper width percentage and saves to tracked_gripper_pct array.
Uses AprilTag detection logic from apriltag_relative_pose.py and
filtering/deadzones from width_detection.py.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import zarr
from scipy import signal
from scipy.interpolate import interp1d

# Optional: pupil-apriltags for better detection
try:
    from pupil_apriltags import Detector as AprilTag3Detector
    APRILTAG3_AVAILABLE = True
except ImportError:
    APRILTAG3_AVAILABLE = False


def load_calibration(path: Path) -> Tuple[np.ndarray, np.ndarray, Optional[Tuple[int, int]]]:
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


def scale_intrinsics(K: np.ndarray, from_size: Tuple[int, int], to_size: Tuple[int, int]) -> np.ndarray:
    """Scale intrinsics from one resolution to another."""
    if from_size == to_size:
        return K.copy()
    sx = to_size[0] / float(from_size[0])
    sy = to_size[1] / float(from_size[1])
    K_scaled = K.copy()
    K_scaled[0, 0] *= sx
    K_scaled[0, 1] *= sx
    K_scaled[0, 2] *= sx
    K_scaled[1, 1] *= sy
    K_scaled[1, 2] *= sy
    return K_scaled


def adjust_intrinsics_for_crop(K: np.ndarray, crop: Tuple[int, int, int, int]) -> np.ndarray:
    """Adjust intrinsics for a crop region."""
    x, y, _, _ = crop
    K_adj = K.copy()
    K_adj[0, 2] -= float(x)
    K_adj[1, 2] -= float(y)
    return K_adj


def preprocess_image(gray: np.ndarray, method: str = "none") -> np.ndarray:
    """Preprocess grayscale image for better AprilTag detection.
    
    Args:
        gray: Input grayscale image
        method: Preprocessing method:
            - 'none': No preprocessing
            - 'clahe': Contrast Limited Adaptive Histogram Equalization
            - 'sharpen': Sharpening filter
            - 'denoise': Denoising filter
            - 'clahe_sharpen': CLAHE + sharpening
            - 'all': CLAHE + denoise + sharpen
    
    Returns:
        Preprocessed grayscale image
    """
    if method == "none":
        return gray
    
    processed = gray.copy()
    
    if method in ("clahe", "clahe_sharpen", "all"):
        # Apply CLAHE for better contrast
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        processed = clahe.apply(processed)
    
    if method in ("denoise", "all"):
        # Denoise while preserving edges
        processed = cv2.fastNlMeansDenoising(processed, None, h=10, templateWindowSize=7, searchWindowSize=21)
    
    if method in ("sharpen", "clahe_sharpen", "all"):
        # Sharpen to enhance edges
        kernel = np.array([[-1, -1, -1],
                          [-1,  9, -1],
                          [-1, -1, -1]])
        processed = cv2.filter2D(processed, -1, kernel)
        # Clip to valid range
        processed = np.clip(processed, 0, 255).astype(np.uint8)
    
    return processed


def detect_markers(
    gray: np.ndarray,
    dictionary: Optional["cv2.aruco_Dictionary"] = None,
    detector: Optional["cv2.aruco_ArucoDetector"] = None,
    params: Optional[object] = None,
    apriltag3_detector: Optional[object] = None,
) -> Tuple[List[np.ndarray], Optional[np.ndarray]]:
    """Detect AprilTag markers in grayscale image.
    
    Supports both OpenCV ArUco detector and AprilTag3 detector.
    If apriltag3_detector is provided, it takes precedence.
    """
    if apriltag3_detector is not None:
        # Use AprilTag3 detector (pupil-apriltags)
        detections = apriltag3_detector.detect(gray)
        if len(detections) == 0:
            return [], None
        
        # Convert to OpenCV format: list of corner arrays and ids array
        corners = []
        ids = []
        for det in detections:
            # det.corners is (4, 2) array, convert to (1, 4, 2) with float32 dtype for OpenCV
            corner_array = det.corners.reshape(1, 4, 2).astype(np.float32)
            corners.append(corner_array)
            ids.append(det.tag_id)
        
        ids = np.array(ids, dtype=np.int32).reshape(-1, 1)
        return corners, ids
    
    elif detector is not None:
        # Use OpenCV ArUco detector (new API)
        corners, ids, _ = detector.detectMarkers(gray)
        return corners, ids
    
    else:
        # Use OpenCV ArUco detector (legacy API)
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
    """Multi-pass detection with different preprocessing strategies.
    
    Tries multiple preprocessing methods and returns the detection with most tags.
    
    Args:
        gray: Input grayscale image
        dictionary: ArUco dictionary (for OpenCV)
        detector: ArUco detector (for OpenCV)
        params: Detector parameters (for OpenCV)
        apriltag3_detector: AprilTag3 detector
        preprocessing: List of preprocessing methods to try
    
    Returns:
        Best detection result (corners, ids)
    """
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
        
        # Count detected tags
        n_detections = len(corners) if corners else 0
        
        if n_detections > max_detections:
            max_detections = n_detections
            best_corners = corners
            best_ids = ids
        
        # If we found both tags, we can stop early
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
    """Interpolate missing frames from detected values.
    
    Args:
        frame_indices: Array of frame indices where values were detected
        values: Array of detected values (distances, percentages, etc.)
        ep_start: Start frame of episode
        ep_end: End frame of episode (exclusive)
        max_gap: Maximum gap size to interpolate (frames). Larger gaps are left as 0.
    
    Returns:
        Tuple of (all_frame_indices, all_values) with interpolated values
    """
    if len(frame_indices) == 0:
        return np.array([]), np.array([])
    
    # Create full frame range
    all_frames = np.arange(ep_start, ep_end)
    
    # If we have all frames, no interpolation needed
    if len(frame_indices) == len(all_frames):
        return frame_indices, values
    
    # Find gaps
    gaps = np.diff(frame_indices)
    has_gaps = np.any(gaps > 1)
    
    if not has_gaps:
        # No gaps, but might not cover full episode range
        # Only interpolate edges if within max_gap
        if frame_indices[0] - ep_start <= max_gap and ep_end - frame_indices[-1] - 1 <= max_gap:
            # Interpolate using extrapolation for edges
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
            # Gaps too large at edges, return original
            return frame_indices, values
    
    # Identify which frames to interpolate (within max_gap)
    interpolated_frames = []
    interpolated_values = []
    
    # Add original detected frames
    for idx, val in zip(frame_indices, values):
        interpolated_frames.append(idx)
        interpolated_values.append(val)
    
    # Find gaps and interpolate small ones
    for i in range(len(frame_indices) - 1):
        gap_size = frame_indices[i + 1] - frame_indices[i] - 1
        
        if 0 < gap_size <= max_gap:
            # Interpolate this gap
            gap_frames = np.arange(frame_indices[i] + 1, frame_indices[i + 1])
            # Linear interpolation
            gap_values = np.linspace(
                values[i],
                values[i + 1],
                len(gap_frames) + 2,
            )[1:-1]  # Exclude endpoints (already have them)
            
            for gf, gv in zip(gap_frames, gap_values):
                interpolated_frames.append(gf)
                interpolated_values.append(gv)
    
    # Sort by frame index
    sorted_indices = np.argsort(interpolated_frames)
    interpolated_frames = np.array(interpolated_frames)[sorted_indices]
    interpolated_values = np.array(interpolated_values)[sorted_indices]
    
    return interpolated_frames, interpolated_values


def apply_deadzones(pct: float) -> float:
    """Apply deadzones to gripper percentage (same as width_detection.py)."""
    if pct <= 5.0:
        return 0.0
    elif pct >= 95.0:
        return 100.0
    else:
        return min(100.0, max(0.0, pct))


def process_zarr_episodes(
    zarr_path: Path,
    calib_path: Path,
    tag0_id: int = 0,
    tag1_id: int = 1,
    tag_size_mm: float = 30.0,
    crop: Optional[Tuple[int, int, int, int]] = None,
    smooth_method: str = "moving_average",
    smooth_window: int = 7,
    ema_alpha: float = 0.3,
    min_distance_mm: float = -3.5,
    max_distance_mm: float = 15.5,
    overwrite: bool = False,
    show: bool = False,
    axes_length_mm: float = 15.0,
    detector_type: str = "opencv",
    apriltag3_params: Optional[Dict[str, float]] = None,
    max_interpolation_gap: int = 30,
    episodes_to_process: Optional[List[int]] = None,
) -> None:
    """
    Process all episodes in zarr dataset and compute tracked_gripper_pct.
    
    Args:
        zarr_path: Path to zarr dataset
        calib_path: Path to camera calibration JSON
        tag0_id: ID of first AprilTag
        tag1_id: ID of second AprilTag (reference)
        tag_size_mm: Size of AprilTag in mm
        crop: Optional crop region (x, y, w, h)
        smooth_method: Smoothing method ('moving_average', 'median', 'savgol', or 'ema')
        smooth_window: Window size for smoothing
        ema_alpha: Alpha for exponential moving average
        min_distance_mm: Minimum distance for open gripper (1.0) in mm (default: -3.5)
        max_distance_mm: Maximum distance for closed gripper (0.0) in mm (default: 15.5)
        overwrite: Whether to overwrite existing tracked_gripper_pct data
        show: Display visualization of detected tags and coordinate frames
        axes_length_mm: Length of coordinate frame axes for visualization
        detector_type: Detector to use ('opencv' or 'apriltag3')
        apriltag3_params: Parameters for AprilTag3 detector (quad_decimate, quad_sigma, etc.)
        max_interpolation_gap: Maximum gap size (frames) to interpolate missing detections (default: 30)
        episodes_to_process: List of episode indices to process (0-indexed). If None, process all episodes.
    """
    print(f"\n{'='*60}")
    print("Processing AprilTag Tracking from demos.zarr")
    print(f"{'='*60}")
    print(f"Dataset: {zarr_path}")
    print(f"Calibration: {calib_path}")
    print(f"Tags: {tag0_id} → {tag1_id}")
    print(f"Tag size: {tag_size_mm} mm")
    print(f"Distance range: {max_distance_mm} mm (closed/0%) → {min_distance_mm} mm (open/100%)")
    if crop:
        print(f"Crop: {crop}")
    print(f"Smoothing: {smooth_method} (window={smooth_window})")
    if smooth_method == 'ema':
        print(f"EMA alpha: {ema_alpha}")
    print(f"Interpolation: Max gap = {max_interpolation_gap} frames")
    if episodes_to_process is not None:
        ep_list_str = ', '.join(map(str, episodes_to_process))
        print(f"Processing: {len(episodes_to_process)} selected episodes: [{ep_list_str}]")
        print(f"Mode: Selective update (existing data preserved for other episodes)")
    else:
        print(f"Processing: All episodes")
    print(f"{'='*60}\n")
    
    # Load calibration
    K, dist, calib_size = load_calibration(calib_path)
    
    # Open zarr dataset
    zarr_root = zarr.open(str(zarr_path), mode='r+')
    
    # Check if 'data' group exists, if not create it
    if 'data' not in zarr_root:
        print("Creating 'data' group in zarr...")
        zarr_root.create_group('data')
    
    cam_gripper = zarr_root['data']['cam_gripper']
    episode_ends = zarr_root['meta']['episode_ends'][:]
    
    # Get shape info from cam_gripper: (N, 3, H, W) in CHW format
    total_frames, channels, height, width = cam_gripper.shape
    print(f"Total frames: {total_frames}")
    print(f"Frame shape: {height}x{width} (CHW format)")
    print(f"Episodes: {len(episode_ends)}")
    
    # Determine episode format
    is_one_indexed = (episode_ends[-1] == total_frames)
    if is_one_indexed:
        episode_starts = np.concatenate([[0], episode_ends[:-1]])
    else:
        episode_starts = np.concatenate([[0], episode_ends[:-1] + 1])
    
    print(f"Episode format: {'1-indexed' if is_one_indexed else '0-indexed'}\n")
    
    # Adjust intrinsics for frame size
    # Note: zarr data is already cropped, so we scale to zarr frame size directly
    frame_size = (width, height)
    if calib_size is not None and calib_size != frame_size:
        K = scale_intrinsics(K, calib_size, frame_size)
        print(f"Scaled intrinsics from {calib_size} to {frame_size}")
    
    # Do NOT adjust for crop - the zarr data is already cropped!
    if crop is not None:
        print(f"Warning: crop parameter {crop} ignored - zarr data is already cropped")
    
    # Setup detector based on type
    apriltag3_detector = None
    detector = None
    aruco_dict = None
    aruco_params = None
    
    if detector_type == "apriltag3":
        if not APRILTAG3_AVAILABLE:
            raise ImportError(
                "AprilTag3 detector requested but pupil-apriltags not installed.\n"
                "Install with: pip install pupil-apriltags"
            )
        
        # Default AprilTag3 parameters for better detection
        at3_params = {
            'families': 'tag36h11',
            'nthreads': 4,
            'quad_decimate': 1.0,  # Lower = better quality (changed from 2.0)
            'quad_sigma': 0.0,  # Gaussian blur before detection
            'refine_edges': 1,  # Refine tag edges
            'decode_sharpening': 0.25,  # Sharpen for decoding
        }
        
        # Override with user params
        if apriltag3_params:
            at3_params.update(apriltag3_params)
        
        apriltag3_detector = AprilTag3Detector(**at3_params)
        print(f"Using AprilTag3 detector with params: {at3_params}")
    
    else:
        # Setup OpenCV ArUco detector
        aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
        aruco_params = cv2.aruco.DetectorParameters()
        if hasattr(cv2.aruco, "ArucoDetector"):
            detector = cv2.aruco.ArucoDetector(aruco_dict, aruco_params)
        else:
            detector = None
        print(f"Using OpenCV ArUco detector")
    
    # Setup visualization window if requested
    if show:
        cv2.namedWindow("AprilTag Tracking", cv2.WINDOW_NORMAL)
        print("\nVisualization controls:")
        print("  SPACE: Pause/Resume")
        print("  Q/ESC: Quit")
        print("  N: Next episode")
        print("")
    
    # Check if output array exists
    if 'tracked_gripper_pct' in zarr_root['data']:
        if not overwrite:
            print("Warning: tracked_gripper_pct already exists. Use --overwrite to replace.")
            print("Loading existing data and updating only processed episodes...\n")
            gripper_pct_array = zarr_root['data']['tracked_gripper_pct']
        else:
            print("Overwriting existing tracked_gripper_pct...\n")
            del zarr_root['data']['tracked_gripper_pct']
            gripper_pct_array = zarr_root['data'].create_dataset(
                'tracked_gripper_pct',
                shape=(total_frames, 1),
                chunks=(5000, 1),
                dtype=np.float32,
                fill_value=0.0,
            )
    else:
        print("Creating new tracked_gripper_pct array...\n")
        gripper_pct_array = zarr_root['data'].create_dataset(
            'tracked_gripper_pct',
            shape=(total_frames, 1),
            chunks=(5000, 1),
            dtype=np.float32,
            fill_value=0.0,
        )
    
    # Process each episode
    processed_count = 0
    skipped_count = 0
    for ep_idx in range(len(episode_ends)):
        # Skip if not in episodes_to_process list
        if episodes_to_process is not None and ep_idx not in episodes_to_process:
            skipped_count += 1
            continue
        
        processed_count += 1
        
        ep_start = int(episode_starts[ep_idx])
        ep_end = int(episode_ends[ep_idx])
        if not is_one_indexed:
            ep_end += 1  # Make exclusive
        
        ep_length = ep_end - ep_start
        print(f"\n[Episode {ep_idx + 1}/{len(episode_ends)}] Frames {ep_start}-{ep_end-1} ({ep_length} frames)")
        
        # Storage for episode data
        distances_mm = []
        frame_indices = []
        
        # Process each frame in episode
        for frame_idx in range(ep_start, ep_end):
            # Load frame: (3, H, W) CHW format, uint8
            frame_chw = cam_gripper[frame_idx]
            
            # Convert to HWC format and RGB
            frame = np.transpose(frame_chw, (1, 2, 0))  # (H, W, 3)
            
            # Data is already cropped - no need to crop again
            
            # Convert to grayscale for detection
            gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
            
            # Detect markers with multi-pass preprocessing
            corners, ids = detect_markers_multipass(
                gray,
                dictionary=aruco_dict,
                detector=detector,
                params=aruco_params,
                apriltag3_detector=apriltag3_detector,
                preprocessing=["none", "clahe", "sharpen", "clahe_sharpen"],
            )
            
            distance_mm = None
            rel = None
            if ids is not None and len(ids) > 0:
                poses: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
                
                # Solve poses for detected tags
                for i, tag_id in enumerate(ids.flatten().tolist()):
                    if tag_id not in (tag0_id, tag1_id):
                        continue
                    
                    result = solve_tag_pose(corners[i], K, dist, tag_size_mm)
                    if result is not None:
                        poses[tag_id] = result
                
                # Calculate relative distance if both tags detected
                if tag0_id in poses and tag1_id in poses:
                    r0, t0 = poses[tag0_id]
                    r1, t1 = poses[tag1_id]
                    rel = tag0_in_tag1_frame(t0, r1, t1)
                    # Use y-component (rel[1]) as the gripper distance, matching apriltag_relative_pose.py
                    distance_mm = float(rel[1])
            
            if distance_mm is not None:
                distances_mm.append(distance_mm)
                frame_indices.append(frame_idx)
            
            # Visualization
            if show:
                vis = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)  # Convert RGB to BGR for display
                
                # Draw detected markers
                if ids is not None and len(ids) > 0:
                    cv2.aruco.drawDetectedMarkers(vis, corners, ids)
                    
                    # Draw coordinate frames for target tags
                    for tag_id, (rvec, tvec) in poses.items():
                        if tag_id in (tag0_id, tag1_id):
                            cv2.drawFrameAxes(vis, K, dist, rvec, tvec, axes_length_mm)
                
                # Draw text overlay with information
                y_offset = 30
                cv2.putText(vis, f"Episode {ep_idx + 1}/{len(episode_ends)}", 
                           (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                y_offset += 30
                cv2.putText(vis, f"Frame {frame_idx - ep_start + 1}/{ep_length}", 
                           (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                y_offset += 30
                
                if rel is not None:
                    cv2.putText(vis, f"tag0_in_tag1_mm: x={float(rel[0]):.2f}, y={float(rel[1]):.2f}, z={float(rel[2]):.2f}", 
                               (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    y_offset += 25
                    cv2.putText(vis, f"Distance (y): {float(distance_mm):.2f} mm", 
                               (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                else:
                    cv2.putText(vis, "No tags detected", 
                               (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                
                cv2.imshow("AprilTag Tracking", vis)
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q') or key == ord('Q') or key == 27:  # Q or ESC
                    print("\nVisualization stopped by user.")
                    cv2.destroyAllWindows()
                    return
                elif key == ord('n') or key == ord('N'):  # Next episode
                    print(f"  Skipping to next episode...")
                    break
                elif key == ord(' '):  # Pause
                    print("  Paused. Press SPACE to continue...")
                    while True:
                        key2 = cv2.waitKey(100) & 0xFF
                        if key2 == ord(' '):
                            break
                        elif key2 == ord('q') or key2 == ord('Q') or key2 == 27:
                            cv2.destroyAllWindows()
                            return
        
        if len(distances_mm) == 0:
            print(f"  No valid detections in this episode, skipping...")
            continue
        
        print(f"  Detected tags in {len(distances_mm)}/{ep_length} frames ({100*len(distances_mm)/ep_length:.1f}%)")
        
        # Convert to numpy arrays
        distances_mm = np.array(distances_mm)
        frame_indices = np.array(frame_indices)
        
        # Interpolate missing frames
        original_detections = len(frame_indices)
        frame_indices, distances_mm = interpolate_missing_frames(
            frame_indices,
            distances_mm,
            ep_start,
            ep_end,
            max_gap=max_interpolation_gap,
        )
        
        if len(frame_indices) > original_detections:
            interpolated_count = len(frame_indices) - original_detections
            print(f"  Interpolated {interpolated_count} missing frames (gaps ≤ {max_interpolation_gap})")
        
        # Apply smoothing
        if smooth_method == 'moving_average' and smooth_window > 1:
            distances_mm = smooth_positions_moving_average(distances_mm.reshape(-1, 1), smooth_window).flatten()
            print(f"  Applied moving average smoothing (window={smooth_window})")
        elif smooth_method == 'ema':
            distances_mm = apply_exponential_moving_average(distances_mm, ema_alpha)
            print(f"  Applied exponential moving average (alpha={ema_alpha})")
        
        # Convert distances to normalized 0.0-1.0 range
        # Map max_distance_mm (15.5) → 0.0 (closed), min_distance_mm (-3.5) → 1.0 (open)
        # Inverted: as distance decreases, gripper opens
        distance_range = max_distance_mm - min_distance_mm
        gripper_pct_normalized = (max_distance_mm - distances_mm) / distance_range
        
        # Clamp to [0.0, 1.0] range
        gripper_pct_normalized = np.clip(gripper_pct_normalized, 0.0, 1.0)
        
        # Apply deadzones (convert to percentage for deadzone logic)
        gripper_pct_display = gripper_pct_normalized * 100.0
        gripper_pct_display = np.array([apply_deadzones(pct) for pct in gripper_pct_display])
        gripper_pct_normalized = gripper_pct_display / 100.0
        
        # Write to zarr (update only the frames we processed)
        for i, frame_idx in enumerate(frame_indices):
            gripper_pct_array[frame_idx, 0] = gripper_pct_normalized[i]
        
        # Stats
        print(f"  Distance range: [{distances_mm.min():.2f}, {distances_mm.max():.2f}] mm")
        print(f"  Gripper % range: [{gripper_pct_display.min():.1f}, {gripper_pct_display.max():.1f}]%")
        print(f"  Normalized range: [{gripper_pct_normalized.min():.3f}, {gripper_pct_normalized.max():.3f}]")
        print(f"  Written to tracked_gripper_pct")
    
    print(f"\n{'='*60}")
    print("Processing complete!")
    print(f"{'='*60}")
    print(f"\nEpisode Summary:")
    print(f"  Processed: {processed_count} episodes")
    if skipped_count > 0:
        print(f"  Skipped: {skipped_count} episodes (not in selection)")
    
    # Print final statistics
    all_data = gripper_pct_array[:].flatten()
    non_zero = all_data[all_data > 0]
    print(f"\nFinal statistics:")
    print(f"  Total frames: {total_frames}")
    print(f"  Tracked frames: {len(non_zero)} ({100*len(non_zero)/total_frames:.1f}%)")
    print(f"  Range: [{all_data.min():.4f}, {all_data.max():.4f}]")
    print(f"\nSaved to: {zarr_path}/data/tracked_gripper_pct")


def main():
    parser = argparse.ArgumentParser(
        description="Process AprilTag tracking from demos.zarr cam_gripper episodes"
    )
    parser.add_argument(
        "--zarr-path",
        type=Path,
        default=Path("./demos.zarr"),
        help="Path to zarr dataset (default: ./demos.zarr)",
    )
    parser.add_argument(
        "--calibration",
        type=Path,
        default=Path("./calibration_intrinsics_15.json"),
        help="Path to camera calibration JSON (default: ./calibration_intrinsics_15.json)",
    )
    parser.add_argument(
        "--tag0",
        type=int,
        default=0,
        help="First AprilTag ID (default: 0)",
    )
    parser.add_argument(
        "--tag1",
        type=int,
        default=1,
        help="Second AprilTag ID (default: 1)",
    )
    parser.add_argument(
        "--tag-size-mm",
        type=float,
        default=30.0,
        help="AprilTag size in mm (default: 30.0)",
    )
    parser.add_argument(
        "--crop",
        type=str,
        help="Crop region as 'x,y,w,h'",
    )
    parser.add_argument(
        "--smooth",
        type=str,
        default="moving_average",
        choices=["moving_average", "median", "savgol", "ema", "none"],
        help="Smoothing method (default: moving_average)",
    )
    parser.add_argument(
        "--smooth-window",
        type=int,
        default=7,
        help="Smoothing window size (default: 7)",
    )
    parser.add_argument(
        "--ema-alpha",
        type=float,
        default=0.3,
        help="EMA alpha for exponential smoothing (default: 0.3)",
    )
    parser.add_argument(
        "--min-distance-mm",
        type=float,
        default=-3.5,
        help="Minimum distance in mm for open gripper (default: -3.5)",
    )
    parser.add_argument(
        "--max-distance-mm",
        type=float,
        default=15.5,
        help="Maximum distance in mm for closed gripper (default: 15.5)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing tracked_gripper_pct data",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display visualization of detected tags and coordinate frames",
    )
    parser.add_argument(
        "--axes-length",
        type=float,
        default=15.0,
        help="Length of coordinate frame axes for visualization (default: 15.0 mm)",
    )
    parser.add_argument(
        "--detector",
        type=str,
        default="apriltag3",
        choices=["opencv", "apriltag3"],
        help="Detector type: 'opencv' (default) or 'apriltag3' (better detection, requires pupil-apriltags)",
    )
    parser.add_argument(
        "--quad-decimate",
        type=float,
        default=1.0,
        help="AprilTag3: Quad decimate factor (lower=better quality, default: 1.0)",
    )
    parser.add_argument(
        "--quad-sigma",
        type=float,
        default=0.0,
        help="AprilTag3: Gaussian blur sigma before detection (default: 0.0)",
    )
    parser.add_argument(
        "--refine-edges",
        type=int,
        default=1,
        help="AprilTag3: Refine tag edges (0 or 1, default: 1)",
    )
    parser.add_argument(
        "--decode-sharpening",
        type=float,
        default=0.25,
        help="AprilTag3: Sharpening for decoding (default: 0.25)",
    )
    parser.add_argument(
        "--max-gap",
        type=int,
        default=15,
        help="Maximum gap size (frames) to interpolate missing detections (default: 15)",
    )
    parser.add_argument(
        "--episodes",
        type=str,
        help="Process specific episodes only (0-indexed). Examples: '9' (single), '9,12,19' (multiple), '0-5' (range), '0-5,10,15-20' (mixed). Useful for updating failed episodes without reprocessing everything.",
    )
    
    args = parser.parse_args()
    
    # Parse crop
    crop = None
    if args.crop:
        parts = args.crop.replace(" ", "").split(",")
        if len(parts) != 4:
            print("Error: --crop must be 'x,y,w,h'", file=sys.stderr)
            return 1
        crop = tuple(int(p) for p in parts)
    
    # Check files exist
    if not args.zarr_path.exists():
        print(f"Error: Zarr dataset not found: {args.zarr_path}", file=sys.stderr)
        return 1
    
    if not args.calibration.exists():
        print(f"Error: Calibration file not found: {args.calibration}", file=sys.stderr)
        return 1
    
    # Parse episodes to process
    episodes_to_process = None
    if args.episodes:
        episodes_to_process = []
        for part in args.episodes.split(','):
            part = part.strip()
            if '-' in part:
                # Range like "0-5" or "15-20"
                start, end = part.split('-')
                episodes_to_process.extend(range(int(start), int(end) + 1))
            else:
                # Single episode like "9" or "12"
                episodes_to_process.append(int(part))
        episodes_to_process = sorted(list(set(episodes_to_process)))  # Remove duplicates and sort
    
    # Build AprilTag3 parameters if using that detector
    apriltag3_params = None
    if args.detector == "apriltag3":
        apriltag3_params = {
            'quad_decimate': args.quad_decimate,
            'quad_sigma': args.quad_sigma,
            'refine_edges': args.refine_edges,
            'decode_sharpening': args.decode_sharpening,
        }
    
    # Process
    try:
        process_zarr_episodes(
            zarr_path=args.zarr_path,
            calib_path=args.calibration,
            tag0_id=args.tag0,
            tag1_id=args.tag1,
            tag_size_mm=args.tag_size_mm,
            crop=crop,
            smooth_method=args.smooth if args.smooth != "none" else None,
            smooth_window=args.smooth_window,
            ema_alpha=args.ema_alpha,
            min_distance_mm=args.min_distance_mm,
            max_distance_mm=args.max_distance_mm,
            overwrite=args.overwrite,
            show=args.show,
            axes_length_mm=args.axes_length,
            detector_type=args.detector,
            apriltag3_params=apriltag3_params,
            max_interpolation_gap=args.max_gap,
            episodes_to_process=episodes_to_process,
        )
        return 0
    except Exception as e:
        print(f"\nError: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
