import cv2
import numpy as np
import time
import threading
import socket
import torch
from pathlib import Path
import sys
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.animation import FuncAnimation
import math

# Set matplotlib backend BEFORE importing pyplot to avoid Qt conflicts with OpenCV
import matplotlib
matplotlib.use('TkAgg')  # Use TkAgg backend instead of Qt

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = REPO_ROOT.parent

# Ensure imports resolve from this repo first, while keeping workspace fallback.
for _src in (REPO_ROOT, WORKSPACE_ROOT):
    _src_str = str(_src)
    if _src_str not in sys.path:
        sys.path.append(_src_str)

# Trajectory following + controller link
from whisker_flow.tracking.trajectory_follower import (
    SE2Follower,
    TimestampedTrajectory,
    connect_controller,
    send_action,
    wrap_deg,
)
try:
    from whisker_flow.fbg.config import DEFAULT_CONFIG as DEFAULT_FBG_CONFIG
    from whisker_flow.fbg.config import load_config as load_fbg_config
    from whisker_flow.fbg.streaming import FBGStreamReader
    FBG_AVAILABLE = True
except Exception as exc:
    print(f"Warning: FBG streaming unavailable: {exc}")
    FBG_AVAILABLE = False
    DEFAULT_FBG_CONFIG = None
    FBGStreamReader = None

try:
    from learning.live_policy import LivePolicy
    LIVE_POLICY_AVAILABLE = True
except Exception as exc:
    print(f"Warning: live policy unavailable: {exc}")
    LIVE_POLICY_AVAILABLE = False
try:
    from learning.live_turn_classifier import LiveTurnClassifier
    TURN_CLASSIFIER_AVAILABLE = True
except Exception as exc:
    print(f"Warning: live turn classifier unavailable: {exc}")
    TURN_CLASSIFIER_AVAILABLE = False

# Make sure the QYSEA SDK (for ROV status) is importable so we can show compass readings.
# ball_track.py lives in teleop_data/, so repo root is one level up.
UMI_AQUATIC_DIR = Path(__file__).resolve().parent.parent
QYSEA_PKG_DIR = UMI_AQUATIC_DIR / "qysea"
for p in (UMI_AQUATIC_DIR, QYSEA_PKG_DIR):
    p_str = str(p)
    if p_str not in sys.path:
        sys.path.append(p_str)

try:
    from qysea.sdk.manage import QY_Rov_Manage
    QYSEA_STATUS_AVAILABLE = True
except Exception as e:
    print(f"Warning: QYSEA SDK not available for status polling: {e}")
    QYSEA_STATUS_AVAILABLE = False

EXTERNAL_CAMERAS = {
    'ext_back_left': '/dev/ext_back_left',
    'ext_back_right': '/dev/ext_back_right',
    'ext_front_left': '/dev/ext_front_left',
    'ext_front_right': '/dev/ext_front_right',
}

# Initialize device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Compute capability: sm_{torch.cuda.get_device_capability(0)[0]}{torch.cuda.get_device_capability(0)[1]}")

# CoTracker state for each camera - each camera gets its own model instance
cotracker_instances = {}
video_buffers = {}
tracking_initialized = {}
tracking_points = {}  # Store clicked points for each camera
frame_counters = {}
current_tracks = {}  # Store current track predictions

# Tracking history for temporal consistency (per camera)
tracking_histories = {}
MAX_HISTORY = 10
MAX_JUMP_DISTANCE = 5  # Maximum pixel distance to consider same object

# Smoothing filter parameters
SMOOTHING_WINDOW_POSITION = 3  # Frames for position (less lag)
SMOOTHING_WINDOW_RADIUS = 5    # Frames for radius (smoother size changes)

# CoTracker settings
# Smaller = more frequent updates, higher compute load. Keep <= default to avoid enlarging the window.
COTRACKER_STEP_SIZE = 1

# Latest frames for each camera (for display grid)
latest_frames = {}
for cam_name in EXTERNAL_CAMERAS.keys():
    tracking_histories[cam_name] = []
    latest_frames[cam_name] = None
    tracking_initialized[cam_name] = False
    video_buffers[cam_name] = []
    frame_counters[cam_name] = 0
    current_tracks[cam_name] = None
    cotracker_instances[cam_name] = None  # Will be lazily loaded per camera

# Global stop flag
stopped = False

# Integration server for external clients (e.g., object_drag_experiments)
integration_stop_event = threading.Event()

# 3D position tracking
camera_calibration_params = {}
enable_3d_tracking = False
current_3d_position = None
position_3d_history = []
MAX_3D_HISTORY = 10

# ROV status tracking (compass)
status_manage = None
status_connected = False
current_compass = 0.0
STATUS_POLL_INTERVAL = 0.1  # seconds

# Vision to Gantry transformation
vision_to_gantry_R = None
vision_to_gantry_t = None
enable_gantry_transform = False

# 3D visualization
fig_3d = None
ax_3d = None
ball_scatter = None
trajectory_line = None
follower_expected_line = None
follower_actual_line = None
camera_artists = {}
rov_orientation_arrow = None  # Quiver arrow showing robot orientation

# Trajectory follower / controller integration
controller_conn = None
follower_thread = None
follower_stop_event = threading.Event()
warned_no_pose = False
follower_mode = "idle"  # idle, hold_start, tracking
follower_variant = "middle"
follower = None
follower_expected_path = []
follower_actual_path = []
follower_record = False
rov_z_level = 0.0  # Captured z-level when trajectory tracking starts
target_point_scatter = None  # Scatter point for visualizing target location in 's' mode
follower_is_custom = False  # True when current follower trajectory was spliced/custom

# Learned-policy control (imitation model)
ENABLE_POLICY_CONTROL = False  # Set True to route start_follow into the learned policy loop

def _pick_existing_path(*candidates):
    first = None
    for candidate in candidates:
        if not candidate:
            continue
        path_obj = Path(candidate)
        if first is None:
            first = path_obj
        if path_obj.exists():
            return path_obj
    return first

def _latest_repo_policy_checkpoint():
    outputs_dir = REPO_ROOT / "training" / "outputs"
    if outputs_dir.exists():
        latest_ckpts = sorted(
            outputs_dir.glob("*/checkpoints/latest.ckpt"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for ckpt in latest_ckpts:
            cfg = ckpt.with_suffix(".yaml")
            if cfg.exists():
                return ckpt, cfg
        if latest_ckpts:
            return latest_ckpts[0], latest_ckpts[0].with_suffix(".yaml")
    fallback_ckpt = REPO_ROOT / "training" / "outputs" / "latest" / "checkpoints" / "latest.ckpt"
    return fallback_ckpt, fallback_ckpt.with_suffix(".yaml")

_default_policy_ckpt, _default_policy_cfg = _latest_repo_policy_checkpoint()
POLICY_CHECKPOINT_PATH = _pick_existing_path(
    os.environ.get("POLICY_CHECKPOINT_PATH"),
    _default_policy_ckpt,
)
POLICY_CONFIG_PATH = _pick_existing_path(
    os.environ.get("POLICY_CONFIG_PATH"),
    _default_policy_cfg,
)
policy_runner = None
# Turn classifier control (branch selection)
ENABLE_TURN_CLASSIFIER = False  # Toggle with 't' key - enables classifier execution
ENABLE_TURN_DECISION = False  # Toggle with 'y' key - allows classifier to trigger trajectory shifts
TURN_CLASSIFIER_CHECKPOINT = _pick_existing_path(
    os.environ.get("TURN_CLASSIFIER_CHECKPOINT"),
    REPO_ROOT / "models" / "turn_classifier" / "checkpoint.pt",
    POLICY_CHECKPOINT_PATH,
)
TURN_CLASSIFIER_CONFIG = _pick_existing_path(
    os.environ.get("TURN_CLASSIFIER_CONFIG"),
    REPO_ROOT / "models" / "turn_classifier" / "config_used.yaml",
    POLICY_CONFIG_PATH,
)
TURN_CLF_RATE_OVERRIDE = 0  # Use 0 for auto-detection (~1800 Hz); nonzero overrides the sample rate.
turn_classifier_runner = None
fbg_reader = None

# Remote FBG reader configuration (when sharing from run_robot_track_experiment)
REMOTE_FBG_HOST = "127.0.0.1"  # Set to None to use local reader
REMOTE_FBG_PORT = 50001
# Cache for remote FBG data to avoid repeated socket connections
_remote_fbg_cache = {'ts': None, 'series': None, 'fetch_time': 0}
_remote_fbg_cache_duration = 0.0  # Disabled - fetch fresh data every time for accurate sample rates

# Remote Turn Classifier (when classifier runs in run_robot_track_experiment)
USE_REMOTE_TURN_CLASSIFIER = True  # Use remote classifier to reduce lock contention
REMOTE_TURN_CLASSIFIER_HOST = "127.0.0.1"
REMOTE_TURN_CLASSIFIER_PORT = 50002

def mouse_callback(event, x, y, _flags, _param):
    """
    Mouse callback to capture click positions for initializing tracking.
    Determines which camera tile was clicked and stores the point.
    If click is within a detected circle, locks onto the circle center.
    """
    if event == cv2.EVENT_LBUTTONDOWN:
        # Grid is 2x2 with 640x480 tiles
        tile_width, tile_height = 640, 480
        
        # Determine which camera was clicked
        col = x // tile_width
        row = y // tile_height
        
        # Map grid position to camera name
        camera_map = {
            (0, 0): 'ext_back_left',
            (1, 0): 'ext_back_right',
            (0, 1): 'ext_front_left',
            (1, 1): 'ext_front_right'
        }
        
        if (col, row) in camera_map:
            cam_name = camera_map[(col, row)]
            # Convert to local tile coordinates
            local_x = x % tile_width
            local_y = y % tile_height
            
            # Check if there's a detected circle and if click is within it
            click_point = (local_x, local_y)
            if tracking_histories[cam_name]:
                # Get the last detected circle
                last_detection = tracking_histories[cam_name][-1]
                circle_x, circle_y, circle_radius = last_detection
                
                # Check if click is within the circle (with some tolerance)
                distance = np.sqrt((local_x - circle_x)**2 + (local_y - circle_y)**2)
                if distance <= circle_radius + 10:  # 10 pixel tolerance
                    # Lock onto circle center
                    click_point = (circle_x, circle_y)
                    print(f"[{cam_name}] Click within detected circle, locking onto center: ({circle_x}, {circle_y})")
            
            # Store the click (either clicked point or circle center)
            tracking_points[cam_name] = click_point
            tracking_initialized[cam_name] = False  # Will be initialized in worker
            video_buffers[cam_name] = []  # Reset buffer
            frame_counters[cam_name] = 0
            current_tracks[cam_name] = None
            # Note: We keep cotracker_instances[cam_name] to reuse the loaded model
            
            print(f"[{cam_name}] Click registered at {click_point}. Initializing tracking...")


def apply_smoothing(new_detection, history):
    """
    Apply exponential moving average smoothing to detection results.
    Returns smoothed (x, y, radius) with different smoothing for position vs size.
    """
    if len(history) < 2:
        return new_detection
    
    # Smooth position with fewer frames (faster response)
    recent_pos = history[-SMOOTHING_WINDOW_POSITION:]
    weights_pos = np.exp(np.linspace(-2, 0, len(recent_pos)))
    weights_pos /= weights_pos.sum()
    
    x_smooth = sum(det[0] * w for det, w in zip(recent_pos, weights_pos))
    y_smooth = sum(det[1] * w for det, w in zip(recent_pos, weights_pos))
    
    # Smooth radius with more frames (smoother size changes)
    recent_rad = history[-SMOOTHING_WINDOW_RADIUS:]
    weights_rad = np.exp(np.linspace(-1, 0, len(recent_rad)))
    weights_rad /= weights_rad.sum()
    
    r_smooth = sum(det[2] * w for det, w in zip(recent_rad, weights_rad))
    
    return (int(x_smooth), int(y_smooth), int(r_smooth))

def preprocess_frame(frame):
    """
    Preprocess frame for better detection in dim/underwater conditions.
    Applies CLAHE to boost contrast in dark areas.
    """
    # Convert to LAB color space
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    
    # Apply CLAHE to L channel
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l)
    
    # Merge back and convert to BGR
    lab_enhanced = cv2.merge([l_enhanced, a, b])
    frame_enhanced = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)
    
    return frame_enhanced


def compute_redness_metrics(frame):
    """
    Compute redness metrics that work even with low saturation.
    Returns normalized red ratio and excess red masks.
    """
    # Ensure we're working with float to avoid overflow
    b, g, r = cv2.split(frame.astype(np.float32))
    
    # Normalized red ratio: R / (R + G + B + epsilon)
    epsilon = 1e-6
    total = r + g + b + epsilon
    r_norm = r / total
    
    # Excess red: 2R - G - B
    excess_red = 2 * r - g - b
    
    # Use permissive thresholds to keep detections for far or partially occluded balls.
    r_norm_mask = (r_norm > 0.32).astype(np.uint8) * 255
    excess_red_mask = (excess_red > 5).astype(np.uint8) * 255
    
    # Combine both metrics (AND operation)
    redness_mask = cv2.bitwise_and(r_norm_mask, excess_red_mask)
    
    return redness_mask, r_norm, excess_red


def load_vision_to_gantry_transform(transform_path):
    """
    Load the vision-to-gantry coordinate transformation.
    
    Args:
        transform_path: Path to the transform npz file
        
    Returns:
        (R, t) rotation/scale matrix and translation vector, or (None, None) if not found
    """
    try:
        data = np.load(transform_path)
        R = data['R']
        t = data['t']
        s = data['s'] if 's' in data else 1.0
        return R, t, s
    except Exception as e:
        print(f"Could not load vision-to-gantry transform: {e}")
        return None, None, 1.0


def transform_vision_to_gantry(vision_pos):
    """
    Transform a position from vision coordinates to gantry coordinates.
    Supports similarity transform (rotation + translation + uniform scaling).
    """
    global vision_to_gantry_R, vision_to_gantry_t, vision_to_gantry_s, enable_gantry_transform
    if not enable_gantry_transform or vision_to_gantry_R is None or vision_to_gantry_t is None:
        return None
    if vision_pos is None:
        return None
    s = vision_to_gantry_s if 'vision_to_gantry_s' in globals() else 1.0
    gantry_pos = s * (vision_to_gantry_R @ np.array(vision_pos)) + vision_to_gantry_t
    return gantry_pos


def load_camera_calibration(global_calib_path, intrinsics_dir):
    """
    Load camera calibration parameters for 3D triangulation.
    
    Args:
        global_calib_path: Path to global calibration npz file
        intrinsics_dir: Directory containing camera intrinsics files
        
    Returns:
        Dict mapping camera names to calibration parameters
    """
    cameras = ['ext_back_left', 'ext_back_right', 'ext_front_left', 'ext_front_right']
    
    # Load global calibration (extrinsics)
    global_data = np.load(global_calib_path)
    
    camera_params = {}
    
    for cam_name in cameras:
        try:
            # Load extrinsics
            R = global_data[f'{cam_name}_R']
            t = global_data[f'{cam_name}_t'].flatten()
            center = global_data[f'{cam_name}_center'].flatten()
            
            # Load intrinsics
            intrinsics_path = Path(intrinsics_dir) / f'{cam_name}_intrinsics_latest.npz'
            if not intrinsics_path.exists():
                print(f"Warning: Intrinsics not found for {cam_name}")
                continue
            
            intrinsics = np.load(intrinsics_path)
            K = intrinsics['camera_matrix']
            dist_coeffs = intrinsics['dist_coeffs']
            
            # Create projection matrix: P = K [R | t]
            Rt = np.hstack([R, t.reshape(3, 1)])
            P = K @ Rt
            
            camera_params[cam_name] = {
                'K': K,
                'dist_coeffs': dist_coeffs,
                'R': R,
                't': t,
                'center': center,
                'P': P
            }
        except Exception as e:
            print(f"Error loading calibration for {cam_name}: {e}")
    
    return camera_params


def undistort_point(point, cam_name):
    """
    Undistort a detected pixel coordinate.
    
    Args:
        point: (x, y) pixel coordinates
        cam_name: Camera name
        
    Returns:
        Undistorted (x, y) coordinates
    """
    if not camera_calibration_params or cam_name not in camera_calibration_params:
        return point
    
    K = camera_calibration_params[cam_name]['K']
    dist = camera_calibration_params[cam_name]['dist_coeffs']
    
    # Convert to correct shape for OpenCV
    point_array = np.array([[point]], dtype=np.float32)
    
    # Undistort
    undistorted = cv2.undistortPoints(point_array, K, dist, P=K)
    
    return tuple(undistorted[0, 0])


def project_point(P, X):
    """
    Project 3D point to 2D using projection matrix.
    
    Args:
        P: 3x4 projection matrix
        X: 3D point (x, y, z)
        
    Returns:
        (u, v) pixel coordinates
    """
    Xh = np.array([X[0], X[1], X[2], 1.0], dtype=np.float64)
    x = P @ Xh  # (3,)
    return (x[0] / x[2], x[1] / x[2])


def reproj_error_px(P, X, uv):
    """
    Compute reprojection error in pixels.
    
    Args:
        P: 3x4 projection matrix
        X: 3D point (x, y, z)
        uv: Measured 2D point (u, v)
        
    Returns:
        Reprojection error in pixels
    """
    uhat, vhat = project_point(P, X)
    return float(np.hypot(uv[0] - uhat, uv[1] - vhat))


def triangulate_3d_point(detections, weights=None, reproj_threshold=8.0, return_debug_info=False):
    """
    Triangulate 3D point from multiple camera observations using weighted DLT with reprojection error gating.
    
    Args:
        detections: Dict mapping camera names to (x, y) pixel coordinates
        weights: Dict mapping camera names to confidence weights (0-1), optional
        reproj_threshold: Maximum reprojection error in pixels to accept a camera (default: 8.0)
        return_debug_info: If True, return (3D point, debug_info dict)
        
    Returns:
        3D point in world coordinates as (x, y, z) or None, or (point, debug_info) if return_debug_info=True
    """
    if len(detections) < 2:
        return (None, {}) if return_debug_info else None
    
    # First pass: triangulate with all cameras
    A = []
    cam_data = []  # Store (cam_name, P, undistorted_point, weight, pixel_pos)
    debug_info = {'cameras': {}}
    
    for cam_name, pixel_pos in detections.items():
        if cam_name not in camera_calibration_params:
            continue
            
        # Undistort the point
        undistorted_point = undistort_point(pixel_pos, cam_name)
        P = camera_calibration_params[cam_name]['P']
        x, y = undistorted_point
        
        # Get weight for this camera (default to 1.0 if not provided)
        w = weights.get(cam_name, 1.0) if weights else 1.0
        w = max(w, 0.05)  # Minimum weight to avoid completely dropping cameras
        weight_scale = np.sqrt(w)
        
        # Store camera data for reprojection check
        cam_data.append((cam_name, P, undistorted_point, w, pixel_pos))
        
        # Store per-camera diagnostics.
        debug_info['cameras'][cam_name] = {
            'u': pixel_pos[0],
            'v': pixel_pos[1],
            'u_ud': undistorted_point[0],
            'v_ud': undistorted_point[1],
            'weight': w
        }
        
        # Construct weighted DLT equations
        A.append(weight_scale * (x * P[2, :] - P[0, :]))
        A.append(weight_scale * (y * P[2, :] - P[1, :]))
    
    if len(A) < 4:  # Need at least 2 cameras (4 equations)
        return None
    
    A = np.array(A)
    
    # Solve using SVD
    _, _, Vt = np.linalg.svd(A)
    X_homogeneous = Vt[-1]
    
    # Convert from homogeneous to 3D coordinates
    X_3d = X_homogeneous[:3] / X_homogeneous[3]
    
    # Second pass: compute reprojection errors and filter outliers
    inlier_detections = {}
    inlier_weights = {} if weights else None
    reproj_errors = {}
    
    for cam_name, P, undistorted_point, w, pixel_pos in cam_data:
        error = reproj_error_px(P, X_3d, undistorted_point)
        reproj_errors[cam_name] = error
        
        # Update per-camera diagnostics.
        debug_info['cameras'][cam_name]['reproj_err_px'] = error
        debug_info['cameras'][cam_name]['inlier'] = 1 if error <= reproj_threshold else 0
        
        if error <= reproj_threshold:
            inlier_detections[cam_name] = detections[cam_name]  # Use original pixel coords
            if weights:
                inlier_weights[cam_name] = weights[cam_name]
    
    # If we filtered out cameras and still have enough inliers, re-triangulate
    if len(inlier_detections) >= 2 and len(inlier_detections) < len(detections):
        # Re-triangulate with inliers only (recursive call without reproj check)
        A_inlier = []
        
        for cam_name, pixel_pos in inlier_detections.items():
            undistorted_point = undistort_point(pixel_pos, cam_name)
            P = camera_calibration_params[cam_name]['P']
            x, y = undistorted_point
            
            w = inlier_weights.get(cam_name, 1.0) if inlier_weights else 1.0
            w = max(w, 0.05)
            weight_scale = np.sqrt(w)
            
            A_inlier.append(weight_scale * (x * P[2, :] - P[0, :]))
            A_inlier.append(weight_scale * (y * P[2, :] - P[1, :]))
        
        if len(A_inlier) >= 4:
            A_inlier = np.array(A_inlier)
            _, _, Vt_inlier = np.linalg.svd(A_inlier)
            X_homogeneous_inlier = Vt_inlier[-1]
            X_3d_refined = X_homogeneous_inlier[:3] / X_homogeneous_inlier[3]
            
            # Update diagnostics with refined position.
            debug_info['vision_X'] = X_3d_refined[0]
            debug_info['vision_Y'] = X_3d_refined[1]
            debug_info['vision_Z'] = X_3d_refined[2]
            debug_info['refined'] = True
            debug_info['num_inliers'] = len(inlier_detections)
            
            # Return refined estimate
            return (X_3d_refined, debug_info) if return_debug_info else X_3d_refined
    
    # Store final position in diagnostics payload.
    debug_info['vision_X'] = X_3d[0]
    debug_info['vision_Y'] = X_3d[1]
    debug_info['vision_Z'] = X_3d[2]
    debug_info['refined'] = False
    debug_info['num_inliers'] = len(inlier_detections)
    
    return (X_3d, debug_info) if return_debug_info else X_3d


def estimate_3d_position_from_detections():
    """
    Estimate 3D position of the ball from current detections in all cameras.
    Uses confidence-weighted triangulation with reprojection error gating.
    
    Returns:
        3D position (x, y, z) or None
    """
    global current_3d_position, position_3d_history
    
    if not enable_3d_tracking or not camera_calibration_params:
        return None
    
    # Collect valid detections from all cameras with confidence weights
    # Only use CoTracker tracked points (not circle detection fallback)
    detections = {}
    weights = {}
    visibility_info = {}  # Store visibility for diagnostics.
    
    for cam_name in EXTERNAL_CAMERAS.keys():
        # Only use CoTracker if tracking is active
        if tracking_initialized[cam_name] and current_tracks[cam_name] is not None:
            track_pos, visibility = current_tracks[cam_name]
            if visibility > 0.5:  # Only use if visible
                detection = (float(track_pos[0]), float(track_pos[1]))
                # Use visibility as confidence weight (clamp to avoid zero)
                weight = float(np.clip(visibility, 0.05, 1.0))
                
                detections[cam_name] = detection
                weights[cam_name] = weight
                visibility_info[cam_name] = float(visibility)
    
    # Need at least 2 cameras to triangulate
    if len(detections) < 2:
        return None
    
    # Triangulate with confidence weighting and reprojection error gating.
    result = triangulate_3d_point(detections, weights=weights, reproj_threshold=8.0, return_debug_info=True)
    if result[0] is None:
        return None
    
    position_3d, debug_info = result
    
    # Add visibility information to diagnostics output.
    for cam_name in debug_info['cameras']:
        if cam_name in visibility_info:
            debug_info['cameras'][cam_name]['visibility'] = visibility_info[cam_name]

    
    # Apply temporal smoothing
    position_3d_history.append(position_3d)
    if len(position_3d_history) > MAX_3D_HISTORY:
        position_3d_history.pop(0)
    
    # Use median filter for robustness
    if len(position_3d_history) >= 3:
        positions_array = np.array(position_3d_history)
        current_3d_position = np.median(positions_array, axis=0)
    else:
        current_3d_position = position_3d
    
    return current_3d_position


def plot_camera_frustum(ax, R, _t, center, scale=0.5, alpha=0.3, color='cyan'):
    """Plot camera viewing frustum.
    
    Args:
        R: Rotation matrix (world to camera)
        t: Translation vector
        center: Camera center in world coordinates
    """
    aspect = 4/3
    fov = 60  # degrees
    w = np.tan(np.radians(fov/2))
    h = w / aspect
    
    # Frustum corners at near plane (in camera frame)
    corners_cam = np.array([
        [0, 0, 0],  # camera center
        [-w*scale, -h*scale, scale],
        [w*scale, -h*scale, scale],
        [w*scale, h*scale, scale],
        [-w*scale, h*scale, scale],
    ]).T
    
    # Transform to world frame: R is world-to-cam, so R.T transforms cam-to-world
    corners_world = R.T @ corners_cam + center.reshape(3, 1)
    
    lines = []
    # Draw frustum edges
    origin = corners_world[:, 0]
    for i in range(1, 5):
        corner = corners_world[:, i]
        line, = ax.plot([origin[0], corner[0]], 
                       [origin[1], corner[1]], 
                       [origin[2], corner[2]], 
                       color=color, alpha=alpha, linewidth=1)
        lines.append(line)
    
    # Draw frustum rectangle
    for i in range(1, 5):
        next_i = i + 1 if i < 4 else 1
        line, = ax.plot([corners_world[0, i], corners_world[0, next_i]],
                       [corners_world[1, i], corners_world[1, next_i]],
                       [corners_world[2, i], corners_world[2, next_i]],
                       color=color, alpha=alpha, linewidth=1)
        lines.append(line)
    
    return lines


def init_3d_visualization():
    """Initialize the 3D visualization window."""
    global fig_3d, ax_3d, ball_scatter, trajectory_line, camera_artists, tracked_text, follower_expected_line, follower_actual_line, target_point_scatter, rov_orientation_arrow
    
    if not enable_3d_tracking or not camera_calibration_params:
        return
    
    # Create figure
    plt.ion()  # Interactive mode
    fig_3d = plt.figure(figsize=(10, 8))
    ax_3d = fig_3d.add_subplot(111, projection='3d')
    
    # Determine if we should show gantry or vision coordinates
    coord_frame = "Gantry" if enable_gantry_transform else "Vision"
    
    # Colors for cameras
    colors = {
        'ext_back_left': 'blue',
        'ext_back_right': 'red',
        'ext_front_left': 'green',
        'ext_front_right': 'orange'
    }
    
    # Plot cameras (transform to gantry frame if enabled)
    camera_artists = {}
    transformed_centers = []  # Keep track of transformed centers for axis limits
    
    for cam_name in EXTERNAL_CAMERAS.keys():
        if cam_name not in camera_calibration_params:
            continue
        
        params = camera_calibration_params[cam_name]
        R = params['R']
        t = params['t']
        center_vision = params['center'].copy()
        
        # Transform camera center to gantry frame if enabled
        if enable_gantry_transform:
            center_gantry = transform_vision_to_gantry(center_vision)
            if center_gantry is None:
                continue
            center = center_gantry
            transformed_centers.append(center)
        else:
            center = center_vision
            transformed_centers.append(center)
        
        color = colors.get(cam_name, 'gray')
        
        # Plot camera center
        scatter = ax_3d.scatter(center[0], center[1], center[2], 
                               s=100, color=color, marker='o', alpha=0.8,
                               label=cam_name.replace('ext_', ''))
        
        # Plot frustum - pass the vision frame center for proper frustum calculation
        # but it will be transformed inside the function if needed
        if enable_gantry_transform:
            # Don't plot frustum in gantry frame as the rotation matrix doesn't transform properly
            # Instead just plot camera positions
            frustum_lines = []
        else:
            frustum_lines = plot_camera_frustum(ax_3d, R, t, center, scale=0.8, alpha=0.3, color=color)
        
        # Add text label
        text = ax_3d.text(center[0], center[1], center[2] + 0.2, 
                         cam_name.replace('ext_', '').replace('_', ' ').title(),
                         fontsize=8)
        
        camera_artists[cam_name] = {
            'scatter': scatter,
            'frustum_lines': frustum_lines,
            'text': text
        }
    
    # Initialize ball scatter (will update with real data)
    ball_scatter = ax_3d.scatter([], [], [], s=200, color='yellow', marker='o', 
                                alpha=1.0, edgecolors='black', linewidths=2,
                                label='Ball')
    
    # Initialize target point scatter (for 's' mode visualization)
    target_point_scatter = ax_3d.scatter([], [], [], s=300, color='red', marker='X', 
                                        alpha=0.9, edgecolors='white', linewidths=2,
                                        label='Target')
    
    # Initialize trajectory line
    trajectory_line, = ax_3d.plot([], [], [], 'y-', alpha=0.5, linewidth=2, label='Trajectory')
    # Planned vs actual path for follower
    follower_expected_line, = ax_3d.plot([], [], [], 'c--', alpha=0.6, linewidth=2, label='Planned Path')
    follower_actual_line, = ax_3d.plot([], [], [], 'm-', alpha=0.8, linewidth=2, label='Actual Path')
    
    # Initialize robot orientation arrow (will be updated with real data)
    rov_orientation_arrow = ax_3d.quiver(0, 0, 0, 0, 0, 0, color='cyan', arrow_length_ratio=0.3, 
                                         linewidth=2.5, alpha=0.9, label='ROV Heading')
    
    # Set labels and title
    ax_3d.set_xlabel(f'{coord_frame} X (m)', fontsize=10)
    ax_3d.set_ylabel(f'{coord_frame} Y (m)', fontsize=10)
    ax_3d.set_zlabel(f'{coord_frame} Z (m)', fontsize=10)
    ax_3d.set_title(f'Live 3D Ball Tracking ({coord_frame} Frame)', fontsize=12, fontweight='bold')
    
    # Set axis limits based on transformed camera positions
    if transformed_centers:
        all_centers = np.array(transformed_centers)
        
        # For X and Y, use the full range of camera positions
        x_min, x_max = all_centers[:, 0].min(), all_centers[:, 0].max()
        y_min, y_max = all_centers[:, 1].min(), all_centers[:, 1].max()
        
        # Add padding to X and Y
        x_padding = (x_max - x_min) * 0.2
        y_padding = (y_max - y_min) * 0.2
        
        ax_3d.set_xlim(x_min - x_padding, x_max + x_padding)
        ax_3d.set_ylim(y_min - y_padding, y_max + y_padding)
        
        # For Z, use a reasonable range based on camera positions
        z_range = all_centers[:, 2].max() - all_centers[:, 2].min()
        z_mid = (all_centers[:, 2].max() + all_centers[:, 2].min()) * 0.5
        z_half_range = max(z_range / 2.0, 1.0)  # Minimum 1m range
        ax_3d.set_zlim(z_mid - z_half_range, z_mid + z_half_range)
    else:
        # Fallback if no cameras
        ax_3d.set_xlim(-2, 2)
        ax_3d.set_ylim(-2, 2)
        ax_3d.set_zlim(-1, 3)
    
    # Set initial view angle
    ax_3d.view_init(elev=20, azim=45)
    
    ax_3d.legend(loc='upper right', fontsize=8)
    tracked_text = ax_3d.text2D(0.02, 0.90, "Tracked: --", transform=ax_3d.transAxes, fontsize=9, color='white')
    ax_3d.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show(block=False)
    plt.pause(0.001)


def update_3d_visualization():
    """Update the 3D visualization with current ball position."""
    global ball_scatter, trajectory_line, follower_expected_line, follower_actual_line, ax_3d, fig_3d, tracked_text, target_point_scatter, rov_orientation_arrow
    
    if not enable_3d_tracking or fig_3d is None or ax_3d is None:
        return
    
    if current_3d_position is not None:
        # Transform to gantry frame if enabled
        display_position = current_3d_position
        if enable_gantry_transform:
            display_position = transform_vision_to_gantry(current_3d_position)
            if display_position is None:
                display_position = current_3d_position
        
        # Update ball position
        ball_scatter._offsets3d = ([display_position[0]], 
                                   [display_position[1]], 
                                   [display_position[2]])
        
        # Update trajectory
        if len(position_3d_history) > 1:
            traj = np.array(position_3d_history)
            # Transform trajectory to gantry frame if enabled
            if enable_gantry_transform:
                traj_gantry = []
                for pos in traj:
                    gantry_pos = transform_vision_to_gantry(pos)
                    if gantry_pos is not None:
                        traj_gantry.append(gantry_pos)
                if traj_gantry:
                    traj = np.array(traj_gantry)
            
            trajectory_line.set_data(traj[:, 0], traj[:, 1])
            trajectory_line.set_3d_properties(traj[:, 2])
    
    # Update follower expected/actual paths if available
    try:
        if follower_expected_line is not None and follower_expected_path:
            exp = np.array(follower_expected_path)
            follower_expected_line.set_data(exp[:, 0], exp[:, 1])
            follower_expected_line.set_3d_properties(exp[:, 2])
        if follower_actual_line is not None and follower_actual_path:
            act = np.array(follower_actual_path)
            follower_actual_line.set_data(act[:, 0], act[:, 1])
            follower_actual_line.set_3d_properties(act[:, 2])
    except Exception:
        pass
    
    # Update robot orientation arrow
    if rov_orientation_arrow is not None and current_3d_position is not None:
        # Import compass_to_yaw_deg from trajectory_follower
        from whisker_flow.tracking.trajectory_follower import compass_to_yaw_deg
        
        # Get current compass reading and convert to yaw
        compass = current_compass
        yaw_deg = compass_to_yaw_deg(compass, x_axis_compass_deg=192.0)
        
        # Convert yaw to radians and compute arrow direction
        yaw_rad = math.radians(yaw_deg)
        arrow_length = 0.3  # Length of arrow in meters
        
        # Arrow direction in world frame
        dx = arrow_length * math.cos(yaw_rad)
        dy = arrow_length * math.sin(yaw_rad)
        dz = 0.0  # Keep arrow horizontal
        
        # Remove old arrow and create new one at updated position
        rov_orientation_arrow.remove()
        rov_orientation_arrow = ax_3d.quiver(
            display_position[0], display_position[1], display_position[2],
            dx, dy, dz,
            color='cyan', arrow_length_ratio=0.3, linewidth=2.5, alpha=0.9
        )
        
        # Update title with current position
        coord_frame = "Gantry" if enable_gantry_transform else "Vision"
        ax_3d.set_title(f'Live 3D Ball Tracking ({coord_frame}) - Position: [{display_position[0]:.3f}, '
                       f'{display_position[1]:.3f}, {display_position[2]:.3f}]m',
                       fontsize=11, fontweight='bold')
        if tracked_text is not None:
            tracked_text.set_text(f"Tracked (x,y,z): {display_position[0]:.3f}, {display_position[1]:.3f}, {display_position[2]:.3f}")
    
    try:
        fig_3d.canvas.draw_idle()
        fig_3d.canvas.flush_events()
    except:
        pass  # Ignore errors if window is closed


def detect_circles(frame, previous_position=None):
    """
    Detect red ball using robust redness metrics and contour-based detection.
    Returns (x, y, radius, debug_mask) if found, otherwise (None, None, None, debug_mask).
    """
    # Step 1: Preprocess for dim conditions
    frame_enhanced = preprocess_frame(frame)
    
    # Step 2: Compute redness metrics
    redness_mask, r_norm, excess_red = compute_redness_metrics(frame_enhanced)
    
    # Step 3: Loose HSV mask (allows low saturation for far/dim ball)
    hsv = cv2.cvtColor(frame_enhanced, cv2.COLOR_BGR2HSV)
    # Very permissive HSV ranges - mainly to exclude very wrong colors
    lower_red1 = np.array([0, 10, 20])  # Lowered S from 20 to 10, V from 30 to 20
    upper_red1 = np.array([35, 255, 255])
    lower_red2 = np.array([145, 10, 20])  # Lowered S from 20 to 10, V from 30 to 20
    upper_red2 = np.array([180, 255, 255])
    
    hsv_mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    hsv_mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
    hsv_mask = cv2.bitwise_or(hsv_mask1, hsv_mask2)
    
    # Step 4: Combine redness and HSV masks
    combined_mask = cv2.bitwise_and(redness_mask, hsv_mask)
    
    # Step 5: Morphological cleanup
    kernel = np.ones((5, 5), np.uint8)
    combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel)
    combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel)
    
    # Step 6: Find contours instead of Hough circles
    contours, _ = cv2.findContours(combined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        return (None, None, None, combined_mask)
    
    # Step 7: Score each contour
    valid_candidates = []
    for contour in contours:
        area = cv2.contourArea(contour)
        
        # Filter by minimum area
        if area < 30:  # Lowered from 50 to detect smaller/farther ball
            continue
        
        # Compute perimeter and circularity
        perimeter = cv2.arcLength(contour, True)
        if perimeter == 0:
            continue
        circularity = 4 * np.pi * area / (perimeter * perimeter)
        
        # Fit ellipse to check aspect ratio (need at least 5 points)
        if len(contour) >= 5:
            try:
                ellipse = cv2.fitEllipse(contour)
                (cx, cy), (ma, MA), _angle = ellipse
                aspect_ratio = min(ma, MA) / (max(ma, MA) + 1e-6)
            except:
                aspect_ratio = 0
        else:
            aspect_ratio = 0
        
        # Compute mean redness inside contour
        mask_contour = np.zeros(combined_mask.shape, dtype=np.uint8)
        cv2.drawContours(mask_contour, [contour], -1, 255, -1)
        mean_r_norm = cv2.mean(r_norm, mask=mask_contour)[0]
        mean_excess_red = cv2.mean(excess_red, mask=mask_contour)[0]
        
        # Get bounding circle
        (cx, cy), radius = cv2.minEnclosingCircle(contour)
        cx, cy, radius = int(cx), int(cy), int(radius)
        
        # Composite score: favor circular, high redness, good aspect ratio
        score = (circularity * 0.4 +  # Weight circularity heavily
                aspect_ratio * 0.3 +  # Weight aspect ratio
                min(mean_r_norm, 1.0) * 0.2 +  # Weight redness
                min(mean_excess_red / 100, 1.0) * 0.1)  # Weight excess red
        
        # Boost score if close to previous position
        if previous_position is not None:
            prev_x, prev_y = previous_position
            distance = np.sqrt((cx - prev_x)**2 + (cy - prev_y)**2)
            if distance < MAX_JUMP_DISTANCE:
                score *= (1.0 + (MAX_JUMP_DISTANCE - distance) / MAX_JUMP_DISTANCE)
        
        valid_candidates.append({
            'center': (cx, cy),
            'radius': radius,
            'score': score,
            'circularity': circularity,
            'aspect_ratio': aspect_ratio,
            'redness': mean_r_norm
        })
    
    if not valid_candidates:
        return (None, None, None, combined_mask)
    
    # Step 8: Choose best candidate by score
    best = max(valid_candidates, key=lambda c: c['score'])
    
    # Additional quality check: require minimum circularity and aspect ratio
    # RELAXED thresholds for far/occluded ball detection
    if best['circularity'] > 0.35 and best['aspect_ratio'] > 0.5:
        return (best['center'][0], best['center'][1], best['radius'], combined_mask)
    
    return (None, None, None, combined_mask)


def open_external_capture(device_path):
    """Open and configure an external USB camera with MJPG @ 640x480@30, low buffer."""
    try:
        cap = cv2.VideoCapture(device_path, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(device_path)
        if not cap.isOpened():
            return None

        # Configure target format (best-effort)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        ok, _ = cap.read()
        if not ok:
            cap.release()
            return None
        return cap
    except Exception:
        try:
            cap.release()
        except Exception:
            pass
        return None


def external_camera_worker(cam_name, device_path):
    """Worker that continuously reads from an external camera and processes CoTracker3 tracking."""
    cap = None
    last_attempt = 0.0
    retry_interval = 2.0
    
    print(f"[{cam_name}] Starting CoTracker3 tracking worker...")
    
    while not stopped:
        try:
            # Ensure capture is open
            if cap is None or not cap.isOpened():
                now = time.time()
                if now - last_attempt < retry_interval:
                    time.sleep(0.05)
                    continue
                last_attempt = now
                print(f"[{cam_name}] Attempting to connect to {device_path}...")
                cap = open_external_capture(device_path)
                if cap is None:
                    time.sleep(0.2)
                    continue
                print(f"[{cam_name}] ✓ Camera connected successfully")

            ok, frame = cap.read()
            if not ok or frame is None:
                try:
                    cap.release()
                except Exception:
                    pass
                cap = None
                time.sleep(0.05)
                continue

            annotated_frame = frame.copy()
            
            # Run circle detection when not tracking (for initial detection and visualization)
            if not tracking_initialized[cam_name]:
                # Get previous position from history for temporal consistency
                previous_position = tracking_histories[cam_name][-1][:2] if tracking_histories[cam_name] else None
                
                # Detect circles
                x, y, radius, _red_mask = detect_circles(frame, previous_position)
                
                if x is not None:
                    # Update tracking history
                    tracking_histories[cam_name].append((x, y, radius))
                    if len(tracking_histories[cam_name]) > MAX_HISTORY:
                        tracking_histories[cam_name].pop(0)
                    
                    # Apply smoothing
                    smoothed = apply_smoothing((x, y, radius), tracking_histories[cam_name])
                    x, y, radius = smoothed
                    
                    # Draw detected circle in cyan (to distinguish from tracked point)
                    cv2.circle(annotated_frame, (x, y), radius, (255, 255, 0), 2)  # Cyan circle
                    cv2.circle(annotated_frame, (x, y), 2, (255, 255, 0), 3)  # Cyan center
                    cv2.putText(annotated_frame, f"Detected: ({x}, {y})", (x - 60, y - radius - 10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
            
            # Check if we have a click point to initialize tracking
            if cam_name in tracking_points and not tracking_initialized[cam_name]:
                # Load CoTracker instance for this camera if not already loaded
                if cotracker_instances[cam_name] is None:
                    print(f"[{cam_name}] Loading CoTracker3 model...")
                    cotracker_model = torch.hub.load(
                        "facebookresearch/co-tracker", 
                        "cotracker3_online"
                    ).to(device)
                    try:
                        default_step = cotracker_model.step
                        target_step = max(1, min(int(COTRACKER_STEP_SIZE), default_step))
                        target_window_len = target_step * 2
                        if hasattr(cotracker_model, "model") and hasattr(cotracker_model.model, "window_len"):
                            cotracker_model.model.window_len = target_window_len
                        cotracker_model.step = target_step
                    except Exception:
                        print(f"[{cam_name}] Warning: could not set step/window length; using default {cotracker_model.step}")
                    cotracker_instances[cam_name] = cotracker_model
                    print(f"[{cam_name}] ✓ CoTracker3 loaded")
                
                # Initialize tracking with the clicked point
                click_x, click_y = tracking_points[cam_name]
                
                # Convert frame to torch tensor: [B, T, C, H, W]
                # B=1 (batch), T=1 (single frame for init), C=3 (RGB), H, W
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame_tensor = torch.from_numpy(frame_rgb).permute(2, 0, 1).unsqueeze(0).unsqueeze(0).float().to(device)
                
                # Create query points: [B, N, 3] where N=1, and each point is [t, x, y]
                # t=0 for first frame
                query_points = torch.tensor([[[0, click_x, click_y]]], dtype=torch.float32).to(device)
                
                # Initialize CoTracker with first frame
                with torch.no_grad():
                    cotracker_instances[cam_name](
                        video_chunk=frame_tensor,
                        is_first_step=True,
                        queries=query_points
                    )
                
                tracking_initialized[cam_name] = True
                frame_counters[cam_name] = 0
                video_buffers[cam_name] = [frame_tensor]
                
                print(f"[{cam_name}] ✓ Tracking initialized at ({click_x}, {click_y})")
                
                # Draw initialization point
                cv2.circle(annotated_frame, (click_x, click_y), 8, (0, 255, 255), 2)
                cv2.circle(annotated_frame, (click_x, click_y), 2, (0, 255, 255), -1)
                cv2.putText(annotated_frame, "Initialized", (click_x + 15, click_y - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            
            # If tracking is initialized, run online tracking
            elif tracking_initialized[cam_name] and cotracker_instances[cam_name] is not None:
                # Convert frame to tensor
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame_tensor = torch.from_numpy(frame_rgb).permute(2, 0, 1).unsqueeze(0).unsqueeze(0).float().to(device)
                
                # Add to buffer
                video_buffers[cam_name].append(frame_tensor)
                
                # Keep buffer/window sizes aligned with the model's window length
                model_window_len = getattr(cotracker_instances[cam_name].model, "window_len", None)
                if model_window_len is None:
                    model_window_len = cotracker_instances[cam_name].step * 2
                step_size = model_window_len // 2
                
                # Process when we have accumulated a full window
                if len(video_buffers[cam_name]) >= model_window_len:
                    # For online mode, we need exactly window_len frames
                    # Take the last window_len frames
                    video_chunk = torch.cat(video_buffers[cam_name][-model_window_len:], dim=1)
                    
                    # Run tracking
                    with torch.no_grad():
                        pred_tracks, pred_visibility = cotracker_instances[cam_name](video_chunk=video_chunk)
                        # pred_tracks: [B, T, N, 2], pred_visibility: [B, T, N]
                    
                    # Get the last frame's tracking result
                    last_track = pred_tracks[0, -1, 0].cpu().numpy()  # [x, y]
                    last_visibility = pred_visibility[0, -1, 0].cpu().numpy()  # scalar
                    
                    current_tracks[cam_name] = (last_track, last_visibility)
                    
                    # Remove old frames, keep last step_size frames for overlap
                    video_buffers[cam_name] = video_buffers[cam_name][-step_size:]
                
                # Draw tracking result if available
                if current_tracks[cam_name] is not None:
                    track_pos, visibility = current_tracks[cam_name]
                    x, y = int(track_pos[0]), int(track_pos[1])
                    
                    # Only draw if visible
                    if visibility > 0.5:
                        # Draw the tracked point
                        cv2.circle(annotated_frame, (x, y), 8, (0, 255, 0), 2)
                        cv2.circle(annotated_frame, (x, y), 2, (0, 0, 255), -1)
                        # Display coordinates
                        cv2.putText(annotated_frame, f"X: {x}, Y: {y}", (x - 50, y - 30),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                        cv2.putText(annotated_frame, f"Vis: {visibility:.2f}", (x - 50, y - 10),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                    else:
                        # Point is occluded
                        cv2.putText(annotated_frame, "Tracking Lost", (x - 50, y - 10),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            else:
                # Waiting for click to initialize
                cv2.putText(annotated_frame, "Click to initialize tracking", (10, 60),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            # Add camera label
            cv2.putText(annotated_frame, cam_name.replace('ext_', '').replace('_', ' ').title(), 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            
            # Update latest frame for display grid
            latest_frames[cam_name] = annotated_frame

        except Exception as e:
            print(f"[{cam_name}] Error in tracking: {e}")
            import traceback
            traceback.print_exc()
            # On error, reset tracking state
            tracking_initialized[cam_name] = False
            video_buffers[cam_name] = []
            frame_counters[cam_name] = 0
            time.sleep(0.5)

    # Cleanup when stopping
    print(f"[{cam_name}] Stopping worker...")
    try:
        if cap is not None:
            cap.release()
    except Exception:
        pass


def make_grid_tile(frame, label, tile_size=(640, 480)):
    """Create a grid tile with label overlay."""
    w, h = tile_size
    if frame is None:
        tile = np.zeros((h, w, 3), dtype=np.uint8)
        cv2.putText(tile, f"{label}: Connecting...", (15, h // 2), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
        return tile
    
    tile = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
    return tile


def status_polling_worker(poll_interval=STATUS_POLL_INTERVAL):
    """Background worker to keep the latest compass reading from the ROV status API."""
    global status_manage, status_connected, current_compass
    
    if not QYSEA_STATUS_AVAILABLE:
        return
    
    last_log = 0.0
    while not stopped:
        try:
            if status_manage is None:
                status_manage = QY_Rov_Manage.QYRovRealTimeStatusManage()
                status_connected = False
            
            if not status_connected:
                connect_status = status_manage.connect_to_rov()
                status_text = connect_status.get('text', '') if isinstance(connect_status, dict) else str(connect_status)
                if "Success" in status_text:
                    status_connected = True
                    print("ROV status connected for compass display.")
                else:
                    now = time.time()
                    if now - last_log > 1.0:
                        print(f"Waiting for ROV status connection (last response: {status_text})")
                        last_log = now
                    time.sleep(0.5)
                    continue
            
            status = status_manage.get_rov_status()
            if status and status.get('status_code') == '200':
                current_compass = status.get('Compass', current_compass)
            else:
                now = time.time()
                if now - last_log > 1.0:
                    print(f"Status packet missing compass data: {status}")
                    last_log = now
        except Exception as e:
            now = time.time()
            if now - last_log > 1.0:
                print(f"Status polling error: {e}")
                last_log = now
            status_connected = False
            try:
                if status_manage is not None:
                    status_manage.disconnect_rov()
            except Exception:
                pass
            status_manage = None
            time.sleep(1.0)
        
        time.sleep(poll_interval)


def add_3d_position_overlay(grid, detections_count):
    """
    Add 3D position information overlay to the display grid.
    
    Args:
        grid: The image grid to annotate
        detections_count: Number of cameras with valid detections
        
    Returns:
        Annotated grid
    """
    if not enable_3d_tracking:
        return grid
    
    h, w = grid.shape[:2]
    
    # Estimate 3D position
    position_3d = estimate_3d_position_from_detections()
    
    # Draw overlay panel at bottom
    overlay_height = 80
    overlay_y = h - overlay_height
    
    # Semi-transparent background
    overlay = grid.copy()
    cv2.rectangle(overlay, (0, overlay_y), (w, h), (0, 0, 0), -1)
    grid = cv2.addWeighted(grid, 0.6, overlay, 0.4, 0)
    
    if position_3d is not None:
        # Transform to gantry frame for display if enabled
        display_pos = position_3d
        coord_frame = "Vision"
        if enable_gantry_transform:
            gantry_pos = transform_vision_to_gantry(position_3d)
            if gantry_pos is not None:
                display_pos = gantry_pos
                coord_frame = "Gantry"
        
        # Show 3D position in the appropriate coordinate frame
        pos_text = f"3D Position ({coord_frame}): X={display_pos[0]:.3f}m  Y={display_pos[1]:.3f}m  Z={display_pos[2]:.3f}m"
        cv2.putText(grid, pos_text, (20, overlay_y + 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Show detection status
        status_text = f"Cameras: {detections_count}/4 detecting"
        cv2.putText(grid, status_text, (20, overlay_y + 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    else:
        # Show why 3D position is not available
        if detections_count < 2:
            reason = f"Need 2+ cameras, only {detections_count} detecting"
        else:
            reason = "Triangulation failed"
        
        cv2.putText(grid, f"3D Position: NOT AVAILABLE ({reason})", (20, overlay_y + 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        status_text = f"Cameras: {detections_count}/4 detecting"
        cv2.putText(grid, status_text, (20, overlay_y + 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    
    return grid


def add_compass_overlay(grid):
    """Overlay the latest compass heading on the combined display grid."""
    if not QYSEA_STATUS_AVAILABLE:
        return grid
    
    overlay = grid.copy()
    cv2.rectangle(overlay, (10, 10), (270, 60), (0, 0, 0), -1)
    grid = cv2.addWeighted(grid, 0.7, overlay, 0.3, 0)
    
    compass_text = f"ROV Compass: {current_compass:.0f}°" if status_connected else "ROV Compass: -- (no status)"
    color = (255, 255, 0) if status_connected else (0, 0, 255)
    cv2.putText(grid, compass_text, (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)
    return grid


def get_world_xy():
    """
    Best-effort robot position estimate from camera tracking.
    Uses the current triangulated 3D position (vision or gantry frame).
    """
    global warned_no_pose
    if current_3d_position is None:
        if not warned_no_pose:
            print("Warning: No 3D position available yet for trajectory follower.")
            warned_no_pose = True
        return 0.0, 0.0

    pos = current_3d_position
    if enable_gantry_transform:
        transformed = transform_vision_to_gantry(pos)
        if transformed is not None:
            pos = transformed
    return float(pos[0]), float(pos[1])


def get_compass_deg():
    """Return the latest compass reading from the status thread."""
    return float(current_compass)


def current_pose_with_compass():
    """
    Return (x, y, z, compass_deg) in the display frame (gantry if transform is enabled).
    """
    if current_3d_position is None:
        return None
    pos = current_3d_position
    if enable_gantry_transform:
        transformed = transform_vision_to_gantry(pos)
        if transformed is not None:
            pos = transformed
    if pos is None:
        return None
    return (float(pos[0]), float(pos[1]), float(pos[2]), float(current_compass))


def start_fbg_stream(_history_seconds: float = 6.0, _config_path: Path | None = None) -> bool:
    """FBG streaming not needed in ball_track anymore.
    
    Ball_track now only requests predictions from run_robot_track_experiment.py,
    which handles all FBG data access internally.
    """
    print("[FBG] Remote FBG support removed from ball_track - not needed anymore")
    return False


def stop_fbg_stream():
    """Shut down the FBG reader if it was started."""
    global fbg_reader
    if fbg_reader is not None:
        try:
            fbg_reader.stop()
        except Exception:
            pass
        fbg_reader = None


def get_fbg_window(window_sec: float, channels: list[str]) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Return (times, values) for the requested window or (None, None) if unavailable.
    
    Note: Remote FBG support removed. Ball_track now only requests predictions from
    run_robot_track_experiment.py, which handles all FBG data access.
    """
    return None, None
    
    try:
        # Remote FBG reader: fetch via socket with caching
        if fbg_reader == "remote":
            import pickle
            import socket
            import time
            
            # Check if we can use cached data
            current_time = time.perf_counter()
            cache_age = current_time - _remote_fbg_cache['fetch_time']
            
            if cache_age > _remote_fbg_cache_duration or _remote_fbg_cache['ts'] is None:
                # Fetch new data via socket
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                sock.settimeout(2.0)
                try:
                    sock.connect((REMOTE_FBG_HOST, REMOTE_FBG_PORT))
                    # Request snapshot
                    sock.sendall(b'\x01')
                    # Receive size
                    size_bytes = sock.recv(4)
                    if len(size_bytes) < 4:
                        return None, None
                    size = int.from_bytes(size_bytes, 'big')
                    if size == 0:
                        return None, None
                    # Receive data
                    data_bytes = b''
                    while len(data_bytes) < size:
                        chunk = sock.recv(min(8192, size - len(data_bytes)))
                        if not chunk:
                            return None, None
                        data_bytes += chunk
                    data = pickle.loads(data_bytes)
                    # Update cache
                    _remote_fbg_cache['ts'] = data['timestamps']
                    _remote_fbg_cache['series'] = data['series']
                    _remote_fbg_cache['fetch_time'] = time.perf_counter()
                    
                    # Diagnostic on first fetch
                    if _first_fbg_fetch:
                        buffer_samples = len(data['timestamps']) if data['timestamps'] is not None else 0
                        buffer_span = (data['timestamps'][-1] - data['timestamps'][0]) if buffer_samples > 1 else 0
                        buffer_rate = buffer_samples / buffer_span if buffer_span > 0 else 0
                        print(f"[FBG] First remote fetch: {buffer_samples} samples, {buffer_span:.2f}s span, {buffer_rate:.1f} Hz")
                        
                        # Check timestamp gaps
                        if buffer_samples > 2:
                            ts_array = np.array(data['timestamps'])
                            diffs = np.diff(ts_array)
                            mean_dt = np.mean(diffs)
                            median_dt = np.median(diffs)
                            instantaneous_rate = 1.0 / median_dt if median_dt > 0 else 0
                            print(f"[FBG] Mean dt: {mean_dt*1000:.3f}ms, Median dt: {median_dt*1000:.3f}ms")
                            print(f"[FBG] Instantaneous rate (1/median_dt): {instantaneous_rate:.1f} Hz")
                            
                            # Check for large gaps
                            large_gaps = diffs > (mean_dt * 2)
                            if large_gaps.any():
                                print(f"[FBG] WARNING: {large_gaps.sum()} large timestamp gaps detected")
                        
                        _first_fbg_fetch = False
                finally:
                    sock.close()
            
            # Use cached data
            ts = _remote_fbg_cache['ts']
            series = _remote_fbg_cache['series']
        else:
            # Local FBG reader
            if not getattr(fbg_reader, "is_ready", False):
                return None, None
            ts, series = fbg_reader.snapshot()
        
        # Process snapshot data (common for both local and remote)
        if ts is None or len(ts) == 0:
            return None, None
        
        # Time-based windowing (requested by user)
        t_end = ts[-1]
        mask = ts >= (t_end - window_sec)
        if not mask.any():
            return None, None
        
        # Diagnostic: log windowing details periodically
        if not hasattr(get_fbg_window, '_last_window_diagnostic'):
            get_fbg_window._last_window_diagnostic = 0.0
        import time
        now = time.perf_counter()
        if now - get_fbg_window._last_window_diagnostic > 10.0:
            windowed_samples = mask.sum()
            total_samples = len(ts)
            time_span = ts[mask][-1] - ts[mask][0] if windowed_samples > 1 else 0
            windowed_rate = windowed_samples / time_span if time_span > 0 else 0
            print(f"[FBG Window] Requested: {window_sec:.1f}s, Got: {windowed_samples}/{total_samples} samples, "
                  f"Span: {time_span:.2f}s, Rate: {windowed_rate:.1f} Hz")
            get_fbg_window._last_window_diagnostic = now
        
        values = []
        for ch in channels:
            arr = series.get(ch)
            if arr is None or len(arr) != len(ts):
                return None, None
            values.append(arr[mask])
        if not values:
            return None, None
        stacked = np.stack(values, axis=1)
        return ts[mask], stacked
    except Exception as exc:
        print(f"FBG window fetch failed: {exc}")
        return None, None


def get_remote_turn_probability() -> float | None:
    """Fetch turn probability from remote classifier running in run_robot_track_experiment.
    
    Returns:
        Turn probability (0-1) or None if unavailable
    """
    if not USE_REMOTE_TURN_CLASSIFIER:
        return None
    
    try:
        import socket
        import json
        
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(1.0)
        try:
            sock.connect((REMOTE_TURN_CLASSIFIER_HOST, REMOTE_TURN_CLASSIFIER_PORT))
            # Request probability
            sock.sendall(b'\x01')
            # Receive response
            data = sock.recv(1024)
            if not data:
                return None
            
            # Parse JSON response
            result = json.loads(data.decode('utf-8'))
            return result.get('turn_prob')
        finally:
            sock.close()
    except Exception as e:
        # Don't spam errors - classifier might not be enabled yet
        if not hasattr(get_remote_turn_probability, '_warned'):
            print(f"[Remote Turn Classifier] Connection failed: {e}")
            get_remote_turn_probability._warned = True
        return None


class TurnClassifierRunner:
    """Runs the turn classifier in the background and triggers trajectory variant switches."""

    def __init__(self, checkpoint_path: Path, config_path: Path | None = None, straight_variant: str = "middle", turn_variant: str = "left", enable_logging: bool = True, log_dir: Path | None = None):
        self.checkpoint_path = Path(checkpoint_path)
        self.config_path = Path(config_path) if config_path else None
        self.clf: LiveTurnClassifier | None = None
        self.thread: threading.Thread | None = None
        self.stop_event = threading.Event()
        self.window_sec = 2
        self.window_x_range = (-2.35, -2.3)
        self.channels: list[str] = []
        self.threshold = 0.5
        self.decision_made = False
        self.straight_variant = straight_variant
        self.turn_variant = turn_variant
        self.pos_count = 0
        self.neg_count = 0
        self.confirm_samples = 3
        self.log_interval = 0.0
        self._last_log = 0.0
        
        # Data logging configuration
        self.enable_logging = enable_logging
        self.log_dir = log_dir
        self.run_log_dir: Path | None = None
        self.sample_counter = 0
        self.log_csv_path: Path | None = None
        self.log_csv_handle = None

    def _ensure_classifier(self) -> bool:
        if not TURN_CLASSIFIER_AVAILABLE:
            print("Turn classifier code unavailable; cannot start runner.")
            return False
        if self.clf is not None:
            return True
        if not self.checkpoint_path.exists():
            print(f"Turn classifier checkpoint missing: {self.checkpoint_path}")
            return False
        try:
            # Pass rate override to ensure consistent preprocessing between offline and online predictions
            overrides = [f"align.rate_override_hz={TURN_CLF_RATE_OVERRIDE}"] if TURN_CLF_RATE_OVERRIDE > 0 else []
            self.clf = LiveTurnClassifier.from_checkpoint(
                checkpoint_path=str(self.checkpoint_path),
                config_path=str(self.config_path) if self.config_path else None,
                overrides=overrides,
            )
            cfg = self.clf.cfg
            self.window_sec = float(cfg["align"].get("fbg_window_sec", self.window_sec))
            turn_cfg = cfg["align"].get("turn_label", {})
            w = turn_cfg.get("window_x_range", self.window_x_range)
            if isinstance(w, (list, tuple)) and len(w) >= 2:
                self.window_x_range = (float(min(w)), float(max(w)))
            self.confirm_samples = int(turn_cfg.get("confirm_samples", self.confirm_samples))
            self.channels = list(cfg["dataset"]["streams"]["fbg"])
            self.threshold = float(cfg["train"].get("classification_threshold", self.threshold))
            print(
                f"Loaded turn classifier from {self.checkpoint_path} "
                f"(window {self.window_sec:.2f}s, x-range {self.window_x_range}, threshold {self.threshold:.2f}, "
                f"confirm_samples={self.confirm_samples})"
            )
            return True
        except Exception as exc:
            print(f"Failed to load turn classifier: {exc}")
            return False

    def _init_logging(self) -> None:
        """Initialize logging directory for this run."""
        if not self.enable_logging:
            return
        
        from datetime import datetime
        import csv
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        if self.log_dir is None:
            # Default to data_object_drag/online_clf_logs/
            base_dir = Path("data_object_drag") / "online_clf_logs"
        else:
            base_dir = self.log_dir
        
        self.run_log_dir = base_dir / timestamp
        debug_dir = self.run_log_dir / "turn_clf_debug"
        debug_dir.mkdir(parents=True, exist_ok=True)
        self.sample_counter = 0
        
        # Initialize CSV log
        self.log_csv_path = self.run_log_dir / "predictions.csv"
        self.log_csv_handle = open(self.log_csv_path, 'w', newline='')
        csv_writer = csv.writer(self.log_csv_handle)
        csv_writer.writerow(['sample_id', 'timestamp', 'pose_x', 'pose_y', 'pose_z', 'yaw_deg', 
                            'prob', 'threshold', 'pred_label', 'pos_count', 'neg_count', 
                            'decision_made', 'fbg_samples'])
        self.log_csv_handle.flush()
        
        print(f"[turn-clf] Logging predictions to: {self.run_log_dir}")
    
    def _log_prediction(self, fbg_time: np.ndarray, fbg_values: np.ndarray, 
                       pose: tuple | None, prob: float) -> None:
        """Save prediction data to NPZ file matching rerun_turn_clf_on_npz.py format."""
        if not self.enable_logging or self.run_log_dir is None:
            return
        
        try:
            import csv
            import time
            
            debug_dir = self.run_log_dir / "turn_clf_debug"
            sample_file = debug_dir / f"sample_{self.sample_counter:04d}.npz"
            
            # Prepare data in format expected by rerun script
            save_data = {
                'fbg_time': fbg_time,
                'fbg_values': fbg_values,
                'pose': np.array(pose) if pose is not None else None,
                'velocity': None,  # We don't track velocity in ball_track currently
                'prob': prob,
                'threshold': self.threshold,
                'decision_state': {
                    'pos_count': self.pos_count,
                    'neg_count': self.neg_count,
                    'decision_made': self.decision_made,
                },
            }
            
            np.savez_compressed(sample_file, **save_data)
            
            # Log to CSV for easy browsing
            if self.log_csv_handle is not None:
                csv_writer = csv.writer(self.log_csv_handle)
                pred_label = 1 if prob >= self.threshold else 0
                csv_writer.writerow([
                    self.sample_counter,
                    time.time(),
                    pose[0] if pose else None,
                    pose[1] if pose else None,
                    pose[2] if pose else None,
                    pose[3] if pose and len(pose) >= 4 else None,
                    f"{prob:.4f}",
                    self.threshold,
                    pred_label,
                    self.pos_count,
                    self.neg_count,
                    int(self.decision_made),
                    len(fbg_time),
                ])
                self.log_csv_handle.flush()
            
            self.sample_counter += 1
            
        except Exception as exc:
            print(f"[turn-clf] Failed to log prediction: {exc}")
    
    def reset_decision(self):
        self.decision_made = False
        self.pos_count = 0
        self.neg_count = 0
        if self.clf:
            self.clf.reset_baseline()

    def start(self) -> bool:
        if self.thread and self.thread.is_alive():
            return True
        
        # When using remote classifier, skip local classifier initialization
        if USE_REMOTE_TURN_CLASSIFIER:
            print("Starting turn classifier runner (using remote classifier from run_robot_track_experiment.py)...")
        else:
            # Local classifier mode - need to initialize classifier and FBG stream
            if not self._ensure_classifier():
                return False
            if not start_fbg_stream(history_seconds=max(6.0, self.window_sec * 2.0)):
                print("Turn classifier needs FBG stream; start_fbg_stream failed.")
                return False
            print("Starting turn classifier runner (using local classifier)...")
        
        self.reset_decision()
        self._init_logging()  # Initialize logging directory
        self.stop_event.clear()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        print("Turn classifier runner started.")
        return True

    def stop(self) -> None:
        if self.thread and self.thread.is_alive():
            self.stop_event.set()
            self.thread.join(timeout=1.0)
        self.thread = None
        
        # Close CSV log
        if self.log_csv_handle is not None:
            try:
                self.log_csv_handle.close()
            except Exception:
                pass
            self.log_csv_handle = None
        
        if self.run_log_dir:
            print(f"[turn-clf] Saved {self.sample_counter} predictions to {self.run_log_dir}")
        
        print("Turn classifier runner stopped.")

    def is_running(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def _regenerate_trajectory_with_velocity(
        self,
        path_positions: list[tuple[float, float]],
        start_pose: tuple[float, float, float],  # (x, y, yaw_deg)
        start_time: float,
        current_velocity: float = 0.17,  # Current robot velocity
        max_speed: float = 0.17,
        accel_distance: float = 0.2,
        dt: float = 0.1,
    ) -> list[dict]:
        """
        Regenerate trajectory samples with proper velocity profile from current position.
        This ensures smooth motion by starting at current velocity instead of using
        pre-baked timing from the original path start.
        """
        if len(path_positions) < 2:
            return []
        
        start_x, start_y, start_yaw = start_pose
        path_points = [np.array([start_x, start_y])] + [np.array(pos) for pos in path_positions[1:]]
        
        # Calculate arc lengths
        arc_lengths = [0.0]
        for i in range(1, len(path_points)):
            dist = np.linalg.norm(path_points[i] - path_points[i-1])
            arc_lengths.append(arc_lengths[-1] + dist)
        
        total_length = arc_lengths[-1]
        if total_length < 1e-6:
            return [{"t": start_time, "x": start_x, "y": start_y, "yaw_deg": start_yaw}]
        
        # Clamp current velocity to reasonable range
        current_velocity = np.clip(current_velocity, 0.05, max_speed)
        
        # Velocity profile: maintain current speed, then decelerate at end
        def velocity_profile(s):
            """Start at current velocity, maintain max speed, decelerate at end."""
            min_velocity = 0.05
            
            # Deceleration zone at end
            if s > total_length - accel_distance:
                remaining = total_length - s
                v = max_speed * np.sin(np.pi * remaining / (2 * accel_distance))
                return max(v, min_velocity)
            else:
                # Maintain max speed (or current velocity if already at max)
                return max_speed
        
        # Generate time-parameterized samples
        samples = []
        t = start_time
        s = 0.0  # Current arc length
        
        max_iterations = 3000
        iteration = 0
        
        while s < total_length and iteration < max_iterations:
            iteration += 1
            
            # Find position at current arc length
            idx = np.searchsorted(arc_lengths, s)
            if idx >= len(path_points):
                idx = len(path_points) - 1
            if idx == 0:
                idx = 1
            
            # Interpolate position
            s0, s1 = arc_lengths[idx-1], arc_lengths[idx]
            if s1 - s0 > 1e-9:
                alpha = (s - s0) / (s1 - s0)
            else:
                alpha = 0.0
            pos = path_points[idx-1] + alpha * (path_points[idx] - path_points[idx-1])
            
            # Calculate velocity direction for yaw
            if idx < len(path_points) - 1:
                vel_dir = path_points[idx] - path_points[idx-1]
                vel_mag = np.linalg.norm(vel_dir)
                if vel_mag > 1e-9:
                    vel_dir = vel_dir / vel_mag
                else:
                    vel_dir = np.array([1.0, 0.0])
            else:
                vel_dir = path_points[-1] - path_points[-2]
                vel_mag = np.linalg.norm(vel_dir)
                if vel_mag > 1e-9:
                    vel_dir = vel_dir / vel_mag
                else:
                    vel_dir = np.array([1.0, 0.0])
            
            yaw_deg = float(wrap_deg(math.degrees(math.atan2(vel_dir[1], vel_dir[0]))))
            
            sample = {
                "t": float(t),
                "x": float(pos[0]),
                "y": float(pos[1]),
                "yaw_deg": yaw_deg
            }
            samples.append(sample)
            
            # Advance arc length based on velocity
            v = velocity_profile(s)
            ds = v * dt
            s += ds
            t += dt
        
        # Ensure final point is included
        if len(samples) == 0 or abs(samples[-1]["x"] - path_points[-1][0]) > 1e-3:
            pos = path_points[-1]
            vel_dir = path_points[-1] - path_points[-2]
            vel_mag = np.linalg.norm(vel_dir)
            if vel_mag > 1e-9:
                vel_dir = vel_dir / vel_mag
            yaw_deg = float(wrap_deg(math.degrees(math.atan2(vel_dir[1], vel_dir[0]))))
            samples.append({
                "t": float(t),
                "x": float(path_points[-1][0]),
                "y": float(path_points[-1][1]),
                "yaw_deg": yaw_deg
            })
        
        return samples

    def _splice_trajectory_from_pose(self, variant: str, pose_xy: tuple[float, float]) -> list[dict] | None:
        """
        Build a continuous branch that keeps the current timeline and replaces only the future path.
        - Extract remaining path GEOMETRY from the chosen variant
        - Regenerate timing/velocity profile starting from current state
        - This prevents slowdown issues from pre-baked velocity profiles
        """
        pose_x, pose_y = pose_xy
        try:
            branch_full = generate_three_path_samples(variant, start_time=0.0)
        except Exception as exc:
            print(f"[turn-clf] Could not generate {variant} path for splice: {exc}")
            return None
        if len(branch_full) < 2:
            return None

        # Get current follower state for continuity
        now = time.time()
        elapsed = 0.0
        cur_yaw = None
        current_velocity = 0.17  # Default to max speed
        
        try:
            if follower is not None and getattr(follower, "_t0", None) is not None:
                elapsed = max(0.0, now - follower._t0)
                xd, yd, yawd_deg, _, _ = follower.traj.sample(elapsed)
                cur_yaw = float(yawd_deg)
                
                # Estimate current velocity from recent trajectory samples
                if elapsed > 0.1:
                    xd_past, yd_past, _, _, _ = follower.traj.sample(max(0, elapsed - 0.1))
                    dx = xd - xd_past
                    dy = yd - yd_past
                    current_velocity = np.linalg.norm([dx, dy]) / 0.1
                    current_velocity = np.clip(current_velocity, 0.05, 0.20)
        except Exception:
            pass
        
        if cur_yaw is None:
            # Estimate yaw from path direction
            start_idx = next((i for i, s in enumerate(branch_full) if s["x"] >= pose_x), 0)
            if start_idx < len(branch_full) - 1:
                dx = branch_full[start_idx + 1]["x"] - pose_x
                dy = branch_full[start_idx + 1]["y"] - pose_y
                cur_yaw = float(wrap_deg(math.degrees(math.atan2(dy, dx))))
            else:
                cur_yaw = 0.0

        # Extract GEOMETRY from remaining path (positions only, discard pre-baked timing)
        x_slack = 0.08  # Slightly larger slack for smoother entry
        start_idx = next((i for i, s in enumerate(branch_full) if s["x"] >= pose_x - x_slack), len(branch_full) - 2)
        
        # Get remaining waypoint positions
        remaining_positions = [(s["x"], s["y"]) for s in branch_full[start_idx:]]
        if len(remaining_positions) < 2:
            return None
        
        # REGENERATE trajectory with proper velocity profile from current state
        # This ensures we start at current velocity and decelerate only near the end
        regenerated = self._regenerate_trajectory_with_velocity(
            path_positions=remaining_positions,
            start_pose=(pose_x, pose_y, cur_yaw),
            start_time=elapsed,
            current_velocity=current_velocity,
            max_speed=0.25,
            accel_distance=0.2,
            dt=0.1,
        )
        
        if len(regenerated) < 2:
            return None
        
        # Add a smooth blend waypoint toward the next authored point
        if len(regenerated) >= 2:
            first, second = regenerated[0], regenerated[1]
            dt01 = second["t"] - first["t"]
            blend_dt = min(0.5, max(0.15, dt01 * 0.5))  # Shorter blend for smoother transition
            
            if dt01 > blend_dt + 1e-3:
                alpha = blend_dt / dt01
                blend_sample = {
                    "t": first["t"] + blend_dt,
                    "x": float(first["x"] + alpha * (second["x"] - first["x"])),
                    "y": float(first["y"] + alpha * (second["y"] - first["y"])),
                }
                y0 = first.get("yaw_deg", cur_yaw)
                y1 = second.get("yaw_deg", y0)
                blend_sample["yaw_deg"] = float(wrap_deg(y0 + alpha * wrap_deg(y1 - y0)))
                regenerated.insert(1, blend_sample)

        return regenerated

    def _apply_decision(self, turn: bool):
        variant = self.turn_variant if turn else self.straight_variant
        custom_samples = None
        start_offset = 0.0
        pose = current_pose_with_compass()
        if pose is not None:
            custom_samples = self._splice_trajectory_from_pose(variant, pose_xy=pose[:2])
            if custom_samples:
                start_offset = max(0.0, float(custom_samples[0].get("t", 0.0)))
                print(
                    f"[turn-clf] Decision made: {'TURN' if turn else 'STRAIGHT'} -> splicing trajectory '{variant}' "
                    f"from pose ({pose[0]:.3f}, {pose[1]:.3f}) with {len(custom_samples)} samples"
                )
            else:
                print(
                    f"[turn-clf] Decision made: {'TURN' if turn else 'STRAIGHT'} -> could not splice path; "
                    f"restarting '{variant}' from authored start"
                )
        else:
            print(
                f"[turn-clf] Decision made: {'TURN' if turn else 'STRAIGHT'} -> no pose available, "
                f"restarting '{variant}' trajectory"
            )
        try:
            stop_trajectory_follower()
        except Exception:
            pass
        try:
            start_trajectory_follower(
                mode="tracking",
                trajectory_variant=variant,
                custom_samples=custom_samples,
                reset_turn_classifier_decision=False,
                start_time_offset=start_offset,
            )
        except Exception as exc:
            print(f"[turn-clf] Failed to switch trajectory: {exc}")

    def _loop(self):
        dt = 0.1
        low, high = self.window_x_range
        while not self.stop_event.is_set() and not stopped:
            # Only run in tracking mode to avoid re-triggering during resets/hold
            if follower_mode != "tracking":
                self.pos_count = 0
                self.neg_count = 0
                time.sleep(dt)
                continue

            pose = current_pose_with_compass()
            if pose is None:
                time.sleep(dt)
                continue
            x = pose[0]
            if self.decision_made or x < low or x > high:
                time.sleep(dt)
                continue

            # Get prediction from remote classifier
            if not USE_REMOTE_TURN_CLASSIFIER:
                print("[turn-clf] ERROR: Remote classifier is disabled but local fallback removed")
                time.sleep(dt)
                continue
            
            prob = get_remote_turn_probability()
            if prob is None:
                time.sleep(dt)
                continue

            if prob >= self.threshold:
                self.pos_count += 1
                self.neg_count = 0
            else:
                self.neg_count += 1
                self.pos_count = 0

            now_log = time.time()
            if now_log - self._last_log > self.log_interval:
                self._last_log = now_log
                decision_status = "ENABLED" if ENABLE_TURN_DECISION else "DISABLED"
                print(f"[turn-clf] prob={prob:.2f} (pos_seq={self.pos_count}, neg_seq={self.neg_count}) [decision: {decision_status}]")

            # Check if we have enough consecutive samples to make a decision
            if self.pos_count >= self.confirm_samples:
                if ENABLE_TURN_DECISION:
                    self.decision_made = True
                    self._apply_decision(turn=True)
                else:
                    # Log what the decision would be, but don't apply it
                    if self.pos_count == self.confirm_samples:
                        print(f"[turn-clf] Would decide TURN (decision-making disabled, press 'y' to enable)")
            elif self.neg_count >= self.confirm_samples:
                if ENABLE_TURN_DECISION:
                    self.decision_made = True
                    self._apply_decision(turn=False)
                else:
                    # Log what the decision would be, but don't apply it
                    if self.neg_count == self.confirm_samples:
                        print(f"[turn-clf] Would decide STRAIGHT (decision-making disabled, press 'y' to enable)")
            time.sleep(dt)


class PolicyRunner:
    """Runs the learned policy in a background loop and streams actions to the controller."""

    def __init__(self, checkpoint_path: Path, config_path: Path | None = None):
        self.checkpoint_path = Path(checkpoint_path)
        self.config_path = Path(config_path) if config_path else None
        self.policy = None
        self.thread: threading.Thread | None = None
        self.stop_event = threading.Event()
        self.loop_hz = 10.0
        self.window_sec = 2.0
        self.fbg_channels: list[str] = []
        self.last_pose = None
        self.last_pose_time = None
        self._policy_instance_id = time.time()

    def _ensure_policy(self) -> bool:
        if not LIVE_POLICY_AVAILABLE:
            print("Live policy code unavailable; cannot start policy runner.")
            return False
        if self.policy is not None:
            return True
        if not self.checkpoint_path.exists():
            print(f"Policy checkpoint missing: {self.checkpoint_path}")
            return False
        try:
            self.policy = LivePolicy.from_checkpoint(
                checkpoint_path=str(self.checkpoint_path),
                config_path=str(self.config_path) if self.config_path else None,
            )
            self.window_sec = float(self.policy.fbg_window_sec)
            self.loop_hz = float(self.policy.cfg["align"].get("inference_hz", self.loop_hz))
            self.fbg_channels = list(self.policy.cfg["dataset"]["streams"]["fbg"])
            print(
                f"Loaded policy from {self.checkpoint_path} "
                f"(loop {self.loop_hz:.1f} Hz, window {self.window_sec:.2f}s, channels {self.fbg_channels})"
            )
            return True
        except Exception as exc:
            print(f"Failed to load policy: {exc}")
            return False

    def start(self) -> bool:
        global controller_conn
        if self.thread and self.thread.is_alive():
            return True
        if not self._ensure_policy():
            return False
        if self.policy:
            self.policy.reset_baseline()
        if not start_fbg_stream(history_seconds=max(6.0, self.window_sec * 2.0)):
            print("Policy runner needs FBG stream; start_fbg_stream failed.")
            return False
        # Ensure controller connection in self_supervise mode
        try:
            if controller_conn is None:
                controller_conn = connect_controller(("localhost", 8080), mode="self_supervise")
            else:
                controller_conn.send("set_mode_self_supervise")
        except Exception as exc:
            print(f"Failed to connect controller for policy: {exc}")
            return False

        self.stop_event.clear()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        return True

    def stop(self, send_zero: bool = True) -> None:
        if self.thread and self.thread.is_alive():
            self.stop_event.set()
            self.thread.join(timeout=1.0)
        self.thread = None
        if send_zero and controller_conn is not None:
            try:
                zero = np.zeros(14, dtype=np.float32)
                send_action(controller_conn, zero)
            except Exception:
                pass

    def is_running(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def _loop(self) -> None:
        dt = 1.0 / max(1.0, self.loop_hz)
        while not self.stop_event.is_set() and not stopped:
            pose = current_pose_with_compass()
            if pose is None:
                time.sleep(dt)
                continue
            now = time.time()
            vel = None
            if self.last_pose is not None and self.last_pose_time is not None:
                dt_pose = max(1e-3, now - self.last_pose_time)
                dx = (pose[0] - self.last_pose[0]) / dt_pose
                dy = (pose[1] - self.last_pose[1]) / dt_pose
                dz = (pose[2] - self.last_pose[2]) / dt_pose
                dyaw = wrap_deg(pose[3] - self.last_pose[3]) / dt_pose
                vel = np.array([dx, dy, dz, dyaw], dtype=np.float32)
            self.last_pose = pose
            self.last_pose_time = now

            fbg_time, fbg_values = get_fbg_window(self.window_sec, self.fbg_channels)
            if fbg_time is None or fbg_values is None:
                time.sleep(dt)
                continue

            try:
                action = self.policy.predict_action(
                    fbg_time, fbg_values, pose_xyz=pose[:3], yaw_deg=pose[3], velocity=vel
                )
            except Exception as exc:
                print(f"Policy inference failed: {exc}")
                time.sleep(dt)
                continue

            if action is None:
                time.sleep(dt)
                continue
            try:
                # Map predicted action_0/action_2/action_3 into the 14-length controller vector.
                full_action = np.zeros(14, dtype=np.float32)
                clipped = np.clip(action, -1.0, 1.0)
                full_action[0] = clipped[0] if clipped.size > 0 else 0.0
                if clipped.size > 1:
                    full_action[2] = clipped[1]
                if clipped.size > 2:
                    full_action[3] = clipped[2]
                send_action(controller_conn, full_action)
            except Exception as exc:
                print(f"Failed to send policy action: {exc}")
            time.sleep(dt)


def start_policy_control() -> bool:
    """Start the learned-policy loop; falls back silently if disabled."""
    global policy_runner
    if not ENABLE_POLICY_CONTROL:
        print("Policy control disabled; ignoring start request.")
        return False
    # Ensure the PID follower is stopped to avoid contention.
    try:
        stop_trajectory_follower()
    except Exception:
        pass
    if policy_runner is None:
        policy_runner = PolicyRunner(POLICY_CHECKPOINT_PATH, POLICY_CONFIG_PATH)
    ok = policy_runner.start()
    if ok:
        print("Policy control started.")
    else:
        print("Policy control failed to start; check FBG/pose streams and checkpoint path.")
    return ok


def stop_policy_control() -> None:
    if policy_runner:
        policy_runner.stop()


def start_turn_classifier() -> bool:
    """Start the turn classifier loop to auto-switch trajectory variant."""
    global turn_classifier_runner
    
    # When using remote classifier, we don't need local checkpoint to be available
    if not USE_REMOTE_TURN_CLASSIFIER:
        if not TURN_CLASSIFIER_AVAILABLE:
            print("Turn classifier unavailable; ignoring start request.")
            return False
    
    if turn_classifier_runner is None:
        turn_classifier_runner = TurnClassifierRunner(TURN_CLASSIFIER_CHECKPOINT, TURN_CLASSIFIER_CONFIG)
    ok = turn_classifier_runner.start()
    return ok


def stop_turn_classifier() -> None:
    global turn_classifier_runner
    if turn_classifier_runner:
        turn_classifier_runner.stop()


def set_follower_mode(new_mode: str):
    """
    Properly transition follower mode and manage path recording.
    Ensures clean state when switching between hold_start and tracking.
    """
    global follower_mode, follower_record, follower_expected_path, follower_actual_path, follower, follower_is_custom
    global rov_z_level, target_point_scatter, fig_3d

    print(f"Setting follower mode to: {new_mode}")
    follower_mode = new_mode

    if new_mode == "tracking":
        # Capture ROV z-level for trajectory plotting at current height
        if current_3d_position is not None:
            # Use gantry frame if transform is enabled
            pos = current_3d_position
            if enable_gantry_transform:
                transformed = transform_vision_to_gantry(pos)
                if transformed is not None:
                    pos = transformed
            rov_z_level = float(pos[2])
            print(f"Captured ROV z-level: {rov_z_level:.3f}m")
        
        # Enable recording and clear old paths for clean trajectory plot
        follower_expected_path.clear()
        follower_actual_path.clear()
        follower_record = True
        if follower is not None:
            follower.reset()  # Restart trajectory timebase from t=0
        
        # Hide target point when tracking starts
        if target_point_scatter is not None:
            target_point_scatter._offsets3d = ([], [], [])
            # Force redraw
            if fig_3d is not None:
                try:
                    fig_3d.canvas.draw_idle()
                    fig_3d.canvas.flush_events()
                except Exception:
                    pass
        
        print("Trajectory following started, recording paths for visualization.")
    elif new_mode == "hold_start":
        # If the active trajectory is a spliced/custom one (e.g., turn classifier),
        # rebuild a fresh canonical trajectory so reset goes to the true start point.
        if follower_is_custom:
            try:
                base_samples = generate_three_path_samples(follower_variant, start_time=0.0)
                follower = SE2Follower(TimestampedTrajectory(base_samples, hold_final=True))
                follower.reset()
                follower_is_custom = False
                print("Resetting follower to canonical start for hold_start (discarding spliced path).")
            except Exception as exc:
                print(f"Warning: could not rebuild base trajectory for hold_start: {exc}")
        # Clear classifier decision counts when holding start to avoid re-triggers while returning
        try:
            if turn_classifier_runner and turn_classifier_runner.is_running():
                turn_classifier_runner.reset_decision()
        except Exception:
            pass

        # Disable recording when holding at start
        follower_record = False
        
        # Capture ROV z-level when entering hold_start mode
        if current_3d_position is not None:
            pos = current_3d_position
            if enable_gantry_transform:
                transformed = transform_vision_to_gantry(pos)
                if transformed is not None:
                    pos = transformed
            rov_z_level = float(pos[2])
        
        # Show target point at t=0 position when holding start
        if follower is not None and target_point_scatter is not None:
            xd, yd, yawd_deg, _, _ = follower.traj.sample(0.0)
            # Use captured ROV z-level
            z_target = rov_z_level
            target_point_scatter._offsets3d = ([xd], [yd], [z_target])
            
            # Show current position for comparison
            if current_3d_position is not None:
                pos = current_3d_position
                if enable_gantry_transform:
                    transformed = transform_vision_to_gantry(pos)
                    if transformed is not None:
                        pos = transformed
                print(f"Current ROV position: ({pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f})")
            
            print(f"Target (hold_start): position=({xd:.3f}, {yd:.3f}, {z_target:.3f}), yaw={yawd_deg:.1f}°")
            print(f"Distance to target: {np.hypot(xd - pos[0], yd - pos[1]):.3f}m" if current_3d_position is not None else "Distance: N/A")
            
            # Force redraw of the 3D visualization
            if fig_3d is not None:
                try:
                    fig_3d.canvas.draw_idle()
                    fig_3d.canvas.flush_events()
                except Exception as e:
                    print(f"Warning: Could not redraw 3D canvas: {e}")
        else:
            if follower is None:
                print("Warning: Cannot show target point - follower not initialized")
            if target_point_scatter is None:
                print("Warning: Cannot show target point - target_point_scatter not initialized")
        
        print("Holding at start position (t=0).")
    else:
        # idle or other modes
        follower_record = False
        # Hide target point in idle mode
        if target_point_scatter is not None:
            target_point_scatter._offsets3d = ([], [], [])

def make_three_path_trajectory(
    variant="middle",  # "middle", "right", or "left"
    max_speed=0.17,
    accel_distance=0.2,  # Distance over which to accelerate/decelerate
    dt=0.1,
    include_yaw=True,
    start_time=0.0
):
    """
    Generate one of three trajectory variants with acceleration profile.
    
    All trajectories:
    - Start at (-2.8, -0.7)
    - Go straight to (-2.37, -0.7)
    - Then diverge:
      - middle: straight line to (-0.57, -0.7)
      - right: smooth curve to (-0.57, -1.1)
      - left: smooth curve to (-0.57, -0.3)
    
    Uses arc-length parameterization for constant speed along curves.
    Accelerates over first 0.2m and decelerates over last 0.2m.
    
    Args:
        variant: "middle", "right", or "left"
        max_speed: Maximum speed along the path (m/s)
        accel_distance: Distance for acceleration/deceleration (m)
        dt: Time step between samples (seconds)
        include_yaw: Whether to calculate yaw from velocity direction
        start_time: Starting time offset
    """
    # Generate geometric path first (without timing)
    path_points = []
    
    # Segment 1: straight line from (-2.8, -0.7) to (-2.37, -0.7)
    seg1_start = np.array([-2.8, -1.05])
    seg1_end = np.array([-2.30, -1.05])
    
    # Segment 2: diverging paths
    if variant == "middle":
        seg2_end = np.array([-0.77, -1.05])
        # Straight path - just use endpoints
        num_seg1 = 10
        num_seg2 = 50
        for i in range(num_seg1 + 1):
            s = i / num_seg1
            pos = seg1_start + s * (seg1_end - seg1_start)
            path_points.append(pos)
        for i in range(1, num_seg2 + 1):
            s = i / num_seg2
            pos = seg1_end + s * (seg2_end - seg1_end)
            path_points.append(pos)
    else:
        # Curved path - use Bezier
        seg2_end_x = -0.77
        seg2_end_y = -1.1 if variant == "right" else -0.4
        seg2_end = np.array([seg2_end_x, seg2_end_y])
        
        dx = seg2_end_x - seg1_end[0]
        control_distance = abs(dx) * 0.6  # flatten curve so final heading stays closer to start
        control = seg1_end + np.array([control_distance, 0])
        
        # Generate straight segment
        num_seg1 = 10
        for i in range(num_seg1 + 1):
            s = i / num_seg1
            pos = seg1_start + s * (seg1_end - seg1_start)
            path_points.append(pos)
        
        # Generate curved segment with moderate resolution
        num_seg2 = 50  # Reduced from 100 for faster generation
        for i in range(1, num_seg2 + 1):
            s = i / num_seg2
            pos = ((1-s)**2 * seg1_end + 
                   2*(1-s)*s * control + 
                   s**2 * seg2_end)
            path_points.append(pos)
    
    # Compute arc lengths
    arc_lengths = [0.0]
    for i in range(1, len(path_points)):
        dist = np.linalg.norm(path_points[i] - path_points[i-1])
        arc_lengths.append(arc_lengths[-1] + dist)
    
    total_length = arc_lengths[-1]
    
    # Create velocity profile with smooth acceleration/deceleration (S-curve)
    def velocity_profile(s):
        """Return velocity at arc length s with smooth S-curve acceleration."""
        min_velocity = 0.05  # Minimum velocity to prevent infinite loops
        if s < accel_distance:
            # Smooth acceleration using half sine wave: starts at 0, smoothly reaches v_max
            # v = v_max * sin(pi * s / (2 * accel_distance))
            # This has continuous derivatives (smooth acceleration)
            v = max_speed * np.sin(np.pi * s / (2 * accel_distance))
            return max(v, min_velocity)
        elif s > total_length - accel_distance:
            # Smooth deceleration (mirror of acceleration)
            remaining = total_length - s
            v = max_speed * np.sin(np.pi * remaining / (2 * accel_distance))
            return max(v, min_velocity)
        else:
            # Constant speed
            return max_speed
    
    # Generate time-parameterized samples
    samples = []
    t = start_time
    s = 0.0  # Current arc length
    
    max_iterations = 5000  # Reduced safety limit
    iteration = 0
    
    while s < total_length and iteration < max_iterations:
        iteration += 1
        
        # Find position at current arc length
        idx = np.searchsorted(arc_lengths, s)
        if idx >= len(path_points):
            idx = len(path_points) - 1
        if idx == 0:
            idx = 1
        
        # Interpolate position
        s0, s1 = arc_lengths[idx-1], arc_lengths[idx]
        if s1 - s0 > 1e-9:
            alpha = (s - s0) / (s1 - s0)
        else:
            alpha = 0.0
        pos = path_points[idx-1] + alpha * (path_points[idx] - path_points[idx-1])
        
        # Calculate velocity direction
        if idx < len(path_points) - 1:
            vel_dir = path_points[idx] - path_points[idx-1]
            vel_mag = np.linalg.norm(vel_dir)
            if vel_mag > 1e-9:
                vel_dir = vel_dir / vel_mag
            else:
                vel_dir = np.array([1.0, 0.0])
        else:
            vel_dir = np.array([1.0, 0.0])
        
        sample = {"t": float(t), "x": float(pos[0]), "y": float(pos[1])}
        if include_yaw:
            sample["yaw_deg"] = float(wrap_deg(math.degrees(math.atan2(vel_dir[1], vel_dir[0]))))
        samples.append(sample)
        
        # Advance arc length based on velocity
        v = velocity_profile(s)
        ds = v * dt
        s += ds
        t += dt
    
    if iteration >= max_iterations:
        print(f"Warning: Trajectory generation hit iteration limit at s={s:.3f}/{total_length:.3f}")
    
    # Ensure we have the final point
    if len(samples) == 0 or samples[-1]["x"] != path_points[-1][0]:
        pos = path_points[-1]
        vel_dir = path_points[-1] - path_points[-2]
        vel_mag = np.linalg.norm(vel_dir)
        if vel_mag > 1e-9:
            vel_dir = vel_dir / vel_mag
        sample = {"t": float(t), "x": float(pos[0]), "y": float(pos[1])}
        if include_yaw:
            sample["yaw_deg"] = float(wrap_deg(math.degrees(math.atan2(vel_dir[1], vel_dir[0]))))
        samples.append(sample)
    
    return samples


def generate_three_path_samples(trajectory_variant: str, start_time: float = 0.0) -> list[dict]:
    """Helper to generate the standard three-path trajectory with shared parameters."""
    return make_three_path_trajectory(
        variant=trajectory_variant,
        max_speed=0.25,
        accel_distance= 0.5, #0.5,  # Slower acceleration over 0.5m
        dt=0.1,
        include_yaw=True,
        start_time=start_time,
    )

def start_trajectory_follower(
    mode="tracking",
    trajectory_variant="middle",
    custom_samples: list[dict] | None = None,
    reset_turn_classifier_decision: bool = True,
    start_time_offset: float = 0.0,
):
    """
    Start a background trajectory follower that connects to controller_subprocess
    and sends actions derived from camera pose + compass.
    
    Args:
        mode: "tracking" or "hold_start"
        trajectory_variant: "middle", "right", or "left" for the three-path trajectory
        custom_samples: optional precomputed trajectory samples to follow instead of regenerating from start
        reset_turn_classifier_decision: whether to clear classifier state when starting a new run
        start_time_offset: optional initial time offset (seconds) for custom trajectories to preserve timeline continuity
    """
    global controller_conn, follower_thread, follower_stop_event, follower, follower_mode, follower_record, follower_variant
    global follower_is_custom
    # Ensure learned-policy loop is not running concurrently.
    try:
        stop_policy_control()
    except Exception:
        pass
    if follower_thread and follower_thread.is_alive():
        # Just switch mode if already running - use set_follower_mode for proper state management
        set_follower_mode(mode)
        return

    # Generate or accept provided trajectory (middle, right, or left variant)
    if custom_samples is None:
        print(f"Generating {trajectory_variant} trajectory...")
        import time as time_module
        gen_start = time_module.time()
        samples = generate_three_path_samples(trajectory_variant, start_time=0.0)
        gen_duration = time_module.time() - gen_start
        print(f"Trajectory generated in {gen_duration:.3f}s with {len(samples)} samples")
    else:
        samples = custom_samples
        start_time_offset = max(0.0, float(samples[0].get("t", 0.0)))
        print(f"Using provided trajectory samples for variant '{trajectory_variant}' ({len(samples)} points)")
        if len(samples) < 2:
            print("Custom trajectory has fewer than 2 samples; aborting trajectory follower start.")
            return
    if not samples or len(samples) < 2:
        print(f"Trajectory generation for '{trajectory_variant}' did not produce enough samples; aborting.")
        return
    
    traj = TimestampedTrajectory(samples, hold_final=True)
    follower = SE2Follower(traj)
    follower_variant = trajectory_variant
    follower_is_custom = custom_samples is not None
    
    # Initialize mode and recording using set_follower_mode
    set_follower_mode(mode)

    # Create stop event for the follower thread
    follower_stop_event = threading.Event()

    # Connect to controller_subprocess (self_supervise mode) - reuse existing connection if available
    if controller_conn is None:
        try:
            controller_conn = connect_controller(("localhost", 8080), mode="self_supervise")
            print("Connected to controller_subprocess for trajectory following.")
        except Exception as e:
            print(f"Failed to connect to controller_subprocess: {e}")
            controller_conn = None
            return
    else:
        print("Reusing existing controller connection.")
        try:
            controller_conn.send("set_mode_self_supervise")
            if controller_conn.poll(1.0):
                ack = controller_conn.recv()
                if ack not in ("ack_self_supervise", "ack_automatic"):
                    print(f"Warning: unexpected ack '{ack}' from controller")
        except Exception as e:
            print(f"Controller connection not in self_supervise, reconnecting: {e}")
            try:
                controller_conn = connect_controller(("localhost", 8080), mode="self_supervise")
                print("Reconnected to controller_subprocess for trajectory following.")
            except Exception as e2:
                print(f"Failed to reconnect to controller_subprocess: {e2}")
                controller_conn = None
                return

    def _run_follower():
        dt = 1.0 / 20.0
        follower.reset()
        if start_time_offset > 0.0:
            now_local = time.time()
            follower._t0 = now_local - start_time_offset
            follower._prev_time = now_local
        while not follower_stop_event.is_set():
            now = time.time()
            x, y = get_world_xy()
            compass_deg = get_compass_deg()
            if follower_mode == "hold_start":
                follower._t0 = now
                follower._prev_time = now
                action = follower.step(now_s=now, x=x, y=y, compass_deg=compass_deg, mode="hold_start")
                send_action(controller_conn, action)
            elif follower_mode == "tracking":
                action = follower.step(now_s=now, x=x, y=y, compass_deg=compass_deg, mode="tracking")
                send_action(controller_conn, action)
                if follower_record:
                    try:
                        xd, yd, _, _, _ = follower.traj.sample(now - follower._t0)
                        # Trajectory samples are authored in gantry frame (when transform enabled)
                        # and get_world_xy() already returns gantry coords when transform is enabled
                        # So both expected and actual are already in the same display frame
                        # Use captured z-level for trajectory plotting
                        exp_pos = np.array([xd, yd, rov_z_level], dtype=float)
                        act_pos = np.array([x, y, rov_z_level], dtype=float)
                        follower_expected_path.append(exp_pos)
                        follower_actual_path.append(act_pos)
                        if len(follower_expected_path) > 1000:
                            follower_expected_path.pop(0)
                        if len(follower_actual_path) > 1000:
                            follower_actual_path.pop(0)
                    except Exception:
                        pass
            else:
                # idle
                pass
            time.sleep(dt)
        print("Trajectory follower thread stopped.")

    follower_thread = threading.Thread(target=_run_follower, daemon=True)
    follower_thread.start()
    follower_mode = mode
    print("Trajectory follower started.")
    # Reset turn-classifier decision when requested (e.g., manual restart).
    if reset_turn_classifier_decision:
        try:
            if turn_classifier_runner and turn_classifier_runner.is_running():
                turn_classifier_runner.reset_decision()
        except Exception:
            pass


def stop_trajectory_follower():
    global follower_stop_event, follower_thread, follower_mode, follower_record
    follower_mode = "idle"
    follower_record = False
    if follower_thread and follower_thread.is_alive():
        follower_stop_event.set()
        follower_thread.join(timeout=1.0)


def integration_server_thread(address=('localhost', 8081)):
    """
    Serve ball position requests to integration clients like object_drag_experiments.
    Listens for 'get_position' queries and responds with current 3D position in gantry frame.
    """
    from multiprocessing.connection import Listener
    
    global current_3d_position, enable_gantry_transform, integration_stop_event, follower_mode, follower_variant, follower, follower_thread
    
    print(f"[Integration] Starting server on {address}")
    
    def _current_pose():
        """Return (x, y, z, compass_deg) in gantry frame if available."""
        if current_3d_position is None:
            return None
        pos = current_3d_position
        if enable_gantry_transform:
            pos = transform_vision_to_gantry(pos)
            if pos is None:
                return None
        return (float(pos[0]), float(pos[1]), float(pos[2]), float(current_compass))
    
    def _status():
        pose = _current_pose()
        distance_to_goal = None
        distance_to_start = None
        policy_running = policy_runner is not None and policy_runner.is_running()
        mode = "policy" if policy_running else follower_mode
        if pose is not None and follower is not None and getattr(follower, "traj", None) and not policy_running:
            goal = follower.traj.samples[-1]
            distance_to_goal = math.hypot(goal["x"] - pose[0], goal["y"] - pose[1])
            start_sample = follower.traj.samples[0]
            distance_to_start = math.hypot(start_sample["x"] - pose[0], start_sample["y"] - pose[1])
        return {
            "mode": mode,
            "variant": follower_variant,
            "pose": pose,
            "distance_to_goal": distance_to_goal,
            "distance_to_start": distance_to_start,
            "compass_deg": float(current_compass),
            "has_pose": pose is not None,
            "policy_running": policy_running,
        }
    
    try:
        with Listener(address, authkey=None) as listener:
            print(f"[Integration] Listening for connections on {address}")
            while not integration_stop_event.is_set() and not stopped:
                try:
                    # Accept connections with timeout
                    if listener._listener._socket:
                        listener._listener._socket.settimeout(1.0)
                    
                    conn = listener.accept()
                    print("[Integration] Client connected")
                    
                    # Handle requests from this client
                    while not integration_stop_event.is_set() and not stopped:
                        try:
                            if conn.poll(0.1):
                                msg = conn.recv()
                                if msg == 'get_position':
                                    # Send current ball position in gantry frame (or vision frame)
                                    pos = None
                                    if current_3d_position is not None:
                                        if enable_gantry_transform:
                                            pos = transform_vision_to_gantry(current_3d_position)
                                        else:
                                            pos = tuple(current_3d_position)
                                    conn.send(pos)
                                elif msg == 'pose':
                                    conn.send(_current_pose())
                                elif msg == 'status':
                                    conn.send(_status())
                                elif msg == 'stop_follow':
                                    stop_policy_control()
                                    stop_trajectory_follower()
                                    conn.send({"ok": True, "mode": "idle"})
                                elif msg == 'hold_start':
                                    # Hold at start: use PID follower hold mode (policy stays stopped)
                                    stop_policy_control()
                                    try:
                                        stop_trajectory_follower()
                                    except Exception:
                                        pass
                                    start_trajectory_follower(mode="hold_start", trajectory_variant="middle")
                                    ok = follower_thread is not None and follower_thread.is_alive()
                                    conn.send({"ok": ok, "mode": "hold_start"})
                                elif isinstance(msg, (tuple, list)) and msg and msg[0] == 'start_follow':
                                    # msg: ('start_follow', variant, mode)
                                    try:
                                        variant = msg[1] if len(msg) > 1 else "middle"
                                        mode = msg[2] if len(msg) > 2 else "tracking"
                                        if ENABLE_POLICY_CONTROL:
                                            if mode == "hold_start":
                                                stop_policy_control()
                                                try:
                                                    stop_trajectory_follower()
                                                except Exception:
                                                    pass
                                                start_trajectory_follower(mode="hold_start", trajectory_variant=variant)
                                                ok = follower_thread is not None and follower_thread.is_alive()
                                                conn.send({"ok": ok, "mode": "hold_start", "variant": variant})
                                            else:
                                                ok = start_policy_control()
                                                conn.send({"ok": ok, "mode": "policy", "variant": variant})
                                        else:
                                            # Always restart to ensure variant is applied
                                            stop_trajectory_follower()
                                            start_trajectory_follower(mode=mode, trajectory_variant=variant)
                                            ok = follower_thread is not None and follower_thread.is_alive()
                                            conn.send({"ok": ok, "mode": follower_mode, "variant": follower_variant})
                                    except Exception as e:
                                        conn.send({"ok": False, "error": str(e)})
                                elif msg == 'close':
                                    break
                        except EOFError:
                            print("[Integration] Client disconnected")
                            break
                        except Exception as e:
                            print(f"[Integration] Request handling error: {e}")
                            break
                    
                    try:
                        conn.close()
                    except Exception:
                        pass
                        
                except socket.timeout:
                    continue
                except Exception as e:
                    if not integration_stop_event.is_set() and not stopped:
                        print(f"[Integration] Connection accept error: {e}")
                    time.sleep(0.5)
    except Exception as e:
        print(f"[Integration] Server error: {e}")
    finally:
        print("[Integration] Server stopped")


def main():
    """Main function to run CoTracker3 tracking on all external cameras."""
    global stopped, enable_3d_tracking, camera_calibration_params
    global vision_to_gantry_R, vision_to_gantry_t, vision_to_gantry_s, enable_gantry_transform
    global controller_conn, follower_thread, follower_mode, follower_stop_event, follower
    global ENABLE_POLICY_CONTROL
    
    print("=" * 60)
    print("COTRACKER3 ONLINE TRACKING - EXTERNAL CAMERAS")
    print("=" * 60)
    print("Cameras:")
    for cam_name, device_path in EXTERNAL_CAMERAS.items():
        print(f"  {cam_name}: {device_path}")
    
    # Try to load calibration for 3D tracking from this repository.
    script_dir = Path(__file__).parent
    calibration_root = script_dir / 'camera_calibration'
    extrinsics_dir = calibration_root / 'extrinsics'
    global_calib_path = _pick_existing_path(
        os.environ.get("BALL_TRACK_GLOBAL_CALIB"),
        extrinsics_dir / 'global_calibration_latest.npz',
    )
    intrinsics_dir = _pick_existing_path(
        os.environ.get("BALL_TRACK_INTRINSICS_DIR"),
        calibration_root,
    )
    
    print(f"\nLooking for calibration at: {global_calib_path}")
    
    if global_calib_path.exists() and intrinsics_dir.exists():
        try:
            print("\nLoading camera calibration for 3D position tracking...")
            camera_calibration_params = load_camera_calibration(str(global_calib_path), str(intrinsics_dir))
            if len(camera_calibration_params) >= 2:
                enable_3d_tracking = True
                print(f"✓ 3D tracking enabled ({len(camera_calibration_params)} cameras calibrated)")
            else:
                print("⚠ Not enough calibrated cameras for 3D tracking")
        except Exception as e:
            print(f"⚠ Could not load calibration: {e}")
            print("  Continuing without 3D position tracking")
    else:
        print("\n⚠ Calibration files not found, 3D tracking disabled")
    
    # Try to load vision-to-gantry transformation
    transform_path = script_dir / 'vision_to_gantry_transform.npz'
    print(f"\nLooking for vision-to-gantry transform at: {transform_path}")
    
    if transform_path.exists():
        try:
            print("Loading vision-to-gantry coordinate transformation...")
            vision_to_gantry_R, vision_to_gantry_t, vision_to_gantry_s = load_vision_to_gantry_transform(str(transform_path))
            if vision_to_gantry_R is not None and vision_to_gantry_t is not None:
                enable_gantry_transform = True
                print("✓ Gantry coordinate transform enabled")
                print(f"  All positions will be displayed in gantry coordinate frame (scale={vision_to_gantry_s:.6f})")
            else:
                print("⚠ Could not load transform")
        except Exception as e:
            print(f"⚠ Error loading transform: {e}")
    else:
        print("⚠ Transform file not found, using vision coordinates")
    
    print("\nStarting CoTracker3 tracking workers...")
    print("\nINSTRUCTIONS:")
    print("  - Click on each camera view to select a point to track")
    print("  - The tracker will initialize and follow that point in real-time")
    print("  - Click again to reinitialize tracking on a different point")
    if enable_3d_tracking:
        print("  - 3D position will be displayed when 2+ cameras detect the object")
        print("  - A separate 3D visualization window will show live tracking")
        print("  - You can drag/rotate the 3D view to see from different angles")
    print("\nTRAJECTORY CONTROLS:")
    print("  - Press 's' to align/hold at start position")
    print("  - Press '1' to start LEFT trajectory")
    print("  - Press '2' to start MIDDLE trajectory (straight)")
    print("  - Press '3' to start RIGHT trajectory")
    print("  - Press 'a' to start MIDDLE trajectory (alias for '2')")
    print("  - Press 'u' to restart current trajectory")
    print("  - Press 'm' to switch to MANUAL mode")
    print("  - Press 'p' to enable POLICY mode (learned control)")
    print("  - Press 'o' to switch back to PID trajectory mode")
    print("\nOTHER CONTROLS:")
    print("  - Press 'r' to reset all tracking")
    print("  - Press 'q' to quit")
    print("=" * 60)
    
    status_thread = None
    if QYSEA_STATUS_AVAILABLE:
        print("\nStarting ROV status polling thread for compass display...")
        status_thread = threading.Thread(target=status_polling_worker, daemon=True)
        status_thread.start()
    else:
        print("\nQYSEA SDK not available - compass display disabled.")
    
    # Start integration server for external clients
    integration_thread = threading.Thread(target=integration_server_thread, args=(('localhost', 8081),), daemon=True)
    integration_thread.start()
    print("\n✓ Integration server started on localhost:8081")
    
    # Initialize 3D visualization window
    if enable_3d_tracking:
        print("\nInitializing 3D visualization...")
        init_3d_visualization()
        print("✓ 3D visualization ready")
    
    # Start worker threads for each camera
    threads = []
    for cam_name, device_path in EXTERNAL_CAMERAS.items():
        t = threading.Thread(target=external_camera_worker, args=(cam_name, device_path), daemon=True)
        t.start()
        threads.append(t)
    
    # Give workers time to start
    time.sleep(1)
    
    # Create window and set mouse callback
    window_name = 'External Cameras - CoTracker3 Tracking'
    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, mouse_callback)
    
    # Display loop - show 2x2 grid
    try:
        while not stopped:
            try:
                # Create 2x2 grid
                grid_tile_size = (640, 480)
                
                top_left = make_grid_tile(latest_frames.get('ext_back_left'), 'Back Left', grid_tile_size)
                top_right = make_grid_tile(latest_frames.get('ext_back_right'), 'Back Right', grid_tile_size)
                bottom_left = make_grid_tile(latest_frames.get('ext_front_left'), 'Front Left', grid_tile_size)
                bottom_right = make_grid_tile(latest_frames.get('ext_front_right'), 'Front Right', grid_tile_size)
                
                top = np.hstack((top_left, top_right))
                bottom = np.hstack((bottom_left, bottom_right))
                external_grid = np.vstack((top, bottom))
                
                # Count active detections for 3D overlay
                detections_count = 0
                for cam_name in EXTERNAL_CAMERAS.keys():
                    if tracking_initialized[cam_name] and current_tracks[cam_name] is not None:
                        _, visibility = current_tracks[cam_name]
                        if visibility > 0.5:
                            detections_count += 1
                    elif tracking_histories[cam_name]:
                        detections_count += 1
                
                # Add 3D position overlay
                external_grid = add_3d_position_overlay(external_grid, detections_count)
                # Add ROV compass overlay
                external_grid = add_compass_overlay(external_grid)
                
                # Update 3D visualization
                if enable_3d_tracking:
                    update_3d_visualization()
                
                cv2.imshow(window_name, external_grid)
                
            except Exception as grid_e:
                print(f"Error creating display grid: {grid_e}")
            
            # Press 'r' to reset, 'q' to quit
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('r'):
                print("\nResetting all tracking...")
                # Reset tracking for all cameras
                for cam_name in EXTERNAL_CAMERAS.keys():
                    tracking_initialized[cam_name] = False
                    video_buffers[cam_name] = []
                    frame_counters[cam_name] = 0
                    current_tracks[cam_name] = None
                    if cam_name in tracking_points:
                        del tracking_points[cam_name]
                print("All tracking reset. Click to initialize new tracking points.")
            elif key == ord('a'):
                print("Starting trajectory follower - MIDDLE path (tracking mode)...")
                if follower_thread and follower_thread.is_alive():
                    stop_trajectory_follower()
                start_trajectory_follower(mode="tracking", trajectory_variant="middle")
            elif key == ord('s'):
                print("Aligning to start (hold start pose)...")
                if follower_thread and follower_thread.is_alive():
                    # If already running, just switch mode
                    set_follower_mode("hold_start")
                else:
                    # Start new follower thread with default middle path
                    start_trajectory_follower(mode="hold_start", trajectory_variant="middle")
            elif key == ord('u'):
                print("Restarting trajectory follower (same path)...")
                if follower_thread and follower_thread.is_alive():
                    # If already running, just switch mode
                    set_follower_mode("tracking")
                else:
                    # Start new follower thread with default middle path
                    start_trajectory_follower(mode="tracking", trajectory_variant="middle")
            elif key == ord('1'):
                print("Starting trajectory follower - LEFT path (tracking mode)...")
                if follower_thread and follower_thread.is_alive():
                    stop_trajectory_follower()
                start_trajectory_follower(mode="tracking", trajectory_variant="left")
            elif key == ord('2'):
                print("Starting trajectory follower - MIDDLE path (tracking mode)...")
                if follower_thread and follower_thread.is_alive():
                    stop_trajectory_follower()
                start_trajectory_follower(mode="tracking", trajectory_variant="middle")
            elif key == ord('3'):
                print("Starting trajectory follower - RIGHT path (tracking mode)...")
                if follower_thread and follower_thread.is_alive():
                    stop_trajectory_follower()
                start_trajectory_follower(mode="tracking", trajectory_variant="right")
            elif key == ord('m'):
                print("Switching controller to MANUAL mode...")
                try:
                    if controller_conn is None:
                        controller_conn = connect_controller(("localhost", 8080), mode="manual")
                    else:
                        controller_conn.send("set_mode_manual")
                except Exception as e:
                    print(f"Failed to switch controller to manual: {e}")
                stop_trajectory_follower()
            elif key == ord('p'):
                print("Switching controller to POLICY mode (learned).")
                ENABLE_POLICY_CONTROL = True
                ok = start_policy_control()
                if not ok:
                    print("Policy mode failed to start; check policy checkpoint and FBG stream.")
            elif key == ord('o'):
                print("Switching controller to PID trajectory mode...")
                stop_policy_control()
                start_trajectory_follower(mode="tracking", trajectory_variant=follower_variant)
            elif key == ord('t'):
                # Toggle turn classifier
                if turn_classifier_runner and turn_classifier_runner.is_running():
                    print("Stopping turn classifier...")
                    stop_turn_classifier()
                else:
                    print("Starting turn classifier (auto branch select)...")
                    ok = start_turn_classifier()
                    if not ok:
                        print("Turn classifier failed to start; check checkpoint/config/FBG stream.")
            elif key == ord('y'):
                # Toggle turn decision-making (only affects classifier when it's running)
                global ENABLE_TURN_DECISION
                ENABLE_TURN_DECISION = not ENABLE_TURN_DECISION
                status = "ENABLED" if ENABLE_TURN_DECISION else "DISABLED"
                print(f"Turn classifier DECISION-MAKING: {status}")
                if ENABLE_TURN_DECISION and not (turn_classifier_runner and turn_classifier_runner.is_running()):
                    print("  Note: Turn classifier is not running. Press 't' to start it.")
                elif not ENABLE_TURN_DECISION and turn_classifier_runner and turn_classifier_runner.is_running():
                    print("  Classifier will continue running but won't trigger trajectory shifts.")
            # Gain tuning controls
            elif key == ord('z'):
                if follower:
                    follower.kp_u += 0.1
                    print(f"[gain] kp_u increased to {follower.kp_u:.2f}")
            elif key == ord('x'):
                if follower:
                    follower.kp_u -= 0.1
                    print(f"[gain] kp_u decreased to {follower.kp_u:.2f}")
            elif key == ord('c'):
                if follower:
                    follower.kd_u += 0.01
                    print(f"[gain] kd_u increased to {follower.kd_u:.3f}")
            elif key == ord('v'):
                if follower:
                    follower.kd_u -= 0.01
                    print(f"[gain] kd_u decreased to {follower.kd_u:.3f}")
            elif key == ord('b'):
                if follower:
                    follower.ki_u += 0.1
                    print(f"[gain] kp_v increased to {follower.ki_u:.3f}")
            elif key == ord('n'):
                if follower:
                    follower.ki_u -= 0.1
                    print(f"[gain] kp_v decreased to {follower.ki_u:.3f}")
            elif key == ord(','):
                if follower:
                    follower.ki_v += 0.1
                    print(f"[gain] kd_v increased to {follower.ki_v:.4f}")
            elif key == ord('.'):
                if follower:
                    follower.ki_v -= 0.1
                    print(f"[gain] kd_v decreased to {follower.ki_v:.4f}")
                
    except KeyboardInterrupt:
        print("\nKeyboard interrupt received")
    finally:
        stopped = True
        integration_stop_event.set()  # Stop integration server
        
        # Ensure trajectory follower thread stops on exit
        try:
            stop_policy_control()
        except Exception:
            pass
        try:
            stop_trajectory_follower()
        except Exception:
            pass
        print("\nStopping all workers...")
        time.sleep(0.5)  # Give threads time to stop
        if status_thread is not None:
            status_thread.join(timeout=1.0)
        if status_manage is not None:
            try:
                status_manage.disconnect_rov()
            except Exception as e:
                print(f"Warning while disconnecting ROV status: {e}")
        cv2.destroyAllWindows()
        if fig_3d is not None:
            plt.close(fig_3d)
        stop_fbg_stream()
        print("CoTracker3 tracking stopped.")


if __name__ == "__main__":
    main()
