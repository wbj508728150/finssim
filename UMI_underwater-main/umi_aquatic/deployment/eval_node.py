"""
Usage:
(umi): python scripts_real/eval_real_umi.py -i data/outputs/2023.10.26/02.25.30_train_diffusion_unet_timm_umi/checkpoints/latest.ckpt -o data_local/cup_test_data

================ Human in control ==============
Robot movement:
Move your SpaceMouse to move the robot EEF (locked in xy plane).
Press SpaceMouse right button to unlock z axis.
Press SpaceMouse left button to enable rotation axes.

Recording control:
Click the opencv window (make sure it's in focus).
Press "C" to start evaluation (hand control over to policy).
Press "Q" to exit program.

================ Policy in control ==============
Make sure you can hit the robot hardware emergency-stop button quickly! 

Recording control:
Press "S" to stop evaluation and gain control back.
"""

import sys
import os
import time
import json
import threading
import cv2
import numpy as np
import torch
import torch._dynamo
import torchvision.transforms as T
import click
import zmq
import zarr
import numcodecs
from queue import Queue, Full
from collections import deque, defaultdict
from multiprocessing.connection import Client
from PIL import Image

# Suppress torch._dynamo errors to prevent issues with complex models like Grounding DINO
torch._dynamo.config.suppress_errors = True

# Set CUDA memory management environment variable to avoid fragmentation
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

# Suppress GStreamer warnings for external cameras 
os.environ['GST_DEBUG'] = '0'
os.environ['OPENCV_VIDEOIO_PRIORITY_GSTREAMER'] = '0'  # Prefer V4L2 over GStreamer

# Register imagecodecs for JPEGXL compression support (must be done early)
try:
    import imagecodecs.numcodecs
    imagecodecs.numcodecs.register_codecs()
    print("✅ Imagecodecs registered for JPEGXL support")
except ImportError:
    print("⚠️  Imagecodecs not available, will use Blosc compression fallback")

# Add paths for imports
ROOT_DIR = os.path.dirname(os.path.dirname(__file__))
WORKSPACE_DIR = os.path.dirname(ROOT_DIR)

def _append_if_exists(path):
    if path and os.path.isdir(path) and path not in sys.path:
        sys.path.append(path)
        return True
    return False

_append_if_exists(ROOT_DIR)

# Optional policy server package path (repo-local/sibling or env override)
for _candidate in (
    os.environ.get("DETACHED_UMI_POLICY_DIR"),
    os.path.join(ROOT_DIR, "detached-umi-policy"),
    os.path.join(WORKSPACE_DIR, "detached-umi-policy"),
    os.path.join(os.path.expanduser("~"), "detached-umi-policy"),
):
    if _append_if_exists(_candidate):
        break

# Add paths for depth estimation (Depth-Anything package)
for _candidate in (
    os.path.join(ROOT_DIR, "Depth-Anything"),
    os.path.join(WORKSPACE_DIR, "Depth-Anything"),
    os.path.join(os.path.expanduser("~"), "umi_aquatic", "Depth-Anything"),
):
    _append_if_exists(_candidate)

os.chdir(ROOT_DIR)

# Add paths for Grounded-SAM-2 and teleop_data for mask support
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'Grounded-SAM-2')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'Grounded-SAM-2', 'utils')))
sys.path.append(os.path.join(ROOT_DIR, 'teleop_data'))

# Optional affordance integration package path (repo-local/sibling or env override)
for _candidate in (
    os.environ.get("UMI_DAY_DIR"),
    os.path.join(ROOT_DIR, "umi_day"),
    os.path.join(WORKSPACE_DIR, "umi_day"),
    os.path.join(os.path.expanduser("~"), "umi_day"),
):
    if _append_if_exists(_candidate):
        break

# %%
import os
import pathlib
import time
from multiprocessing.managers import SharedMemoryManager

import click
import zmq
from omegaconf import OmegaConf

# Import Grounded SAM2 tracker AND DepthEstimator from self_supervise.py (reuse tracker and depth estimator classes)
try:
    # Prefer fully qualified package path for static analyzers
    from teleop_data.self_supervise import GroundedSAM2Tracker, DepthEstimator  # teleop_data/self_supervise.py
    _SAM2_AVAILABLE = True
    _EXT_DEPTH_AVAILABLE = True
    print("GroundedSAM2Tracker & DepthEstimator import successful (qualified path)")
except Exception:
    try:
        from self_supervise import GroundedSAM2Tracker, DepthEstimator
        _SAM2_AVAILABLE = True
        _EXT_DEPTH_AVAILABLE = True
        print("GroundedSAM2Tracker & DepthEstimator import successful (fallback path)")
    except Exception as e:
        GroundedSAM2Tracker = None
        DepthEstimator = None
        _SAM2_AVAILABLE = False
        _EXT_DEPTH_AVAILABLE = False
        print(f"Warning: Could not import GroundedSAM2Tracker/DepthEstimator: {e}")

# Add ROV and depth estimation imports (from self_supervise.py)
try:
    from qysea.sdk.manage import QY_Rov_Manage
    print("ROV management module loaded successfully")
except ImportError as e:
    print(f"Warning: Could not import ROV management: {e}")
    QY_Rov_Manage = None

try:
    from depth_anything.dpt import DPT_DINOv2
    from depth_anything.util.transform import Resize, NormalizeImage, PrepareForNet
    from torchvision.transforms import Compose
    print("Depth-Anything module loaded successfully")
except ImportError as e:
    print(f"Warning: Could not import Depth-Anything: {e}")
    DPT_DINOv2 = None

# Import affordance client
try:
    from umi_day.deployment.affordance_client import AffordanceClient
    _AFFORDANCE_AVAILABLE = True
    print("AffordanceClient loaded successfully")
except ImportError as e:
    print(f"Warning: Could not import AffordanceClient: {e}")
    AffordanceClient = None
    _AFFORDANCE_AVAILABLE = False

# Add precise timing utility
def precise_wait(t_end: float, slack_time: float = 0.001, time_func=time.monotonic):
    t_start = time_func()
    t_wait = t_end - t_start
    if t_wait > 0:
        t_sleep = t_wait - slack_time
        if t_sleep > 0:
            time.sleep(t_sleep)
        while time_func() < t_end:
            pass
    return

OmegaConf.register_new_resolver("eval", eval, replace=True)


@click.command()
@click.option("--input", "-i", required=True, help="Path to checkpoint")
@click.option("--policy_ip", default="localhost")
@click.option("--policy_port", default=8766)
@click.option("--controller_host", default="localhost", help="Controller host")
@click.option("--controller_port", default=8080, help="Controller port")
@click.option("--camera", type=int, default=0, help="Camera ID for policy input")
@click.option("--qysea_camera", type=int, default=1, help="QYSEA Camera ID")
@click.option("--depth_camera", type=int, default=2, help="Depth Camera ID")
@click.option("--camera_name", type=str, default='MAIN_CAMERA', help="QYSEA camera name")
@click.option("--frequency", "-f", default=10, type=float, help="Control frequency in Hz.")
@click.option("--steps_per_inference", "-si", default=None, type=int, help="Action horizon for inference (will use n_action_steps from config if not specified).")
@click.option("--use_camera", is_flag=True, help="Use camera modality")
@click.option("--use_qysea_camera", is_flag=True, help="Use QYSEA camera modality")
@click.option("--use_depth", is_flag=True, help="Use depth modality")
@click.option("--use_rov_status", is_flag=True, help="Use ROV status data")
@click.option("--depth_model", type=click.Choice(['vits', 'vitb', 'vitl']), default='vits', help="Depth model size (default changed to vitb to match self_supervise.py)")
@click.option("--use_mask", is_flag=True, help="Use binary mask modality from Grounded SAM2")
@click.option("--object_text", type=str, default='object.', help="Object type for SAM2 (must end with a period)")
@click.option("--ext_front_left", type=int, default=None, help="External front-left camera ID")
@click.option("--ext_front_right", type=int, default=None, help="External front-right camera ID")
@click.option("--ext_back_left", type=int, default=None, help="External back-left camera ID")
@click.option("--ext_back_right", type=int, default=None, help="External back-right camera ID")
@click.option("--gpu_verbose", is_flag=True, help="Enable verbose GPU memory usage logging (every ~50 frames)")
@click.option("--use_affordance", is_flag=True, help="Use affordance modality from affordance server")
@click.option("--affordance_ip", default="localhost", help="Affordance server IP")
@click.option("--affordance_port", default=8765, type=int, help="Affordance server port")
@click.option("--affordance_goal_image", type=str, default=None, help="Path to goal image for affordance")

def main(
    input,
    policy_ip,
    policy_port,
    controller_host,
    controller_port,
    camera,
    qysea_camera,
    depth_camera,
    camera_name,
    frequency,
    steps_per_inference,
    use_camera,
    use_qysea_camera,
    use_depth,
    use_rov_status,
    depth_model,
    use_mask,
    object_text,
    ext_front_left,
    ext_front_right,
    ext_back_left,
    ext_back_right,
    gpu_verbose,
    use_affordance,
    affordance_ip,
    affordance_port,
    affordance_goal_image,
):
    """
    Aquabot policy evaluation node that works with detached_policy_inference.py
    """
    print("=" * 60)
    print("AQUABOT POLICY EVALUATION NODE")
    print("=" * 60)
    print(f"Model directory: {input}")
    _ = (qysea_camera, depth_camera)
    
    # Set process affinity for performance 
    try:
        _pid = os.getpid()
        # Note: Original code pinned to a single core which caused contention for GIL-bound threads
        # os.sched_setaffinity(pid, [7])  # Disabled: single-core pinning hurts SAM2 + inference throughput
        # Optionally pin to a set of performance cores if desired:
        # os.sched_setaffinity(pid, list(range(os.cpu_count())))
        print("Process affinity unchanged (multi-core enabled for better parallelism)")
    except (OSError, AttributeError):
        print("Could not set CPU affinity (not supported on this system)")
    
    # Load checkpoint configuration 
    ckpt_path = input
    if not ckpt_path.endswith(".ckpt"):
        ckpt_path = os.path.join(ckpt_path, "checkpoints", "latest.ckpt")
    cfg_path = ckpt_path.replace(".ckpt", ".yaml")
    
    print(f"Using checkpoint: {ckpt_path}")
    print(f"Loading config from: {cfg_path}")
    with open(cfg_path, "r") as f:
        cfg = OmegaConf.load(f)

    # Extract n_action_steps from config if steps_per_inference not specified
    if steps_per_inference is None:
        if hasattr(cfg, 'n_action_steps'):
            steps_per_inference = cfg.n_action_steps
            print(f"Using n_action_steps from config: {steps_per_inference}")
        else:
            steps_per_inference = 8  # Default fallback
            print(f"Config missing n_action_steps, using fallback: {steps_per_inference}")
    else:
        print(f"Using command-line specified steps_per_inference: {steps_per_inference}")
    
    # Log policy configuration details
    if hasattr(cfg, 'task') and hasattr(cfg.task, 'shape_meta') and hasattr(cfg.task.shape_meta, 'action'):
        action_horizon = cfg.task.shape_meta.action.horizon
        print(f"Policy action horizon: {action_horizon}")
        print(f"Actions to execute per inference (n_action_steps): {steps_per_inference}")
        if steps_per_inference > action_horizon:
            print(f"Warning: steps_per_inference ({steps_per_inference}) > action_horizon ({action_horizon})")
    
    # Setup ZMQ connection to policy server 
    context = zmq.Context()
    socket = context.socket(zmq.REQ)
    socket.connect(f"tcp://{policy_ip}:{policy_port}")
    print(f"Connected to policy server at {policy_ip}:{policy_port}")
    print(f"Note: Make sure detached_policy_inference.py is running with checkpoint: {ckpt_path}")
    
    # Setup affordance client if requested
    affordance_client = None
    if use_affordance:
        if not _AFFORDANCE_AVAILABLE:
            raise RuntimeError("Affordance requested but AffordanceClient not available. Check imports.")
        try:
            affordance_client = AffordanceClient(host=affordance_ip, port=affordance_port, timeout=5000)
            print(f"✓ Connected to affordance server at {affordance_ip}:{affordance_port}")
            
            # Load and set goal image if provided
            if affordance_goal_image:
                # Check file extension to determine how to load
                if affordance_goal_image.endswith('.npy'):
                    # Load depth goal from numpy file
                    goal_depth = np.load(affordance_goal_image)
                    if goal_depth.shape != (112, 112):
                        goal_depth = cv2.resize(goal_depth, (112, 112), interpolation=cv2.INTER_LINEAR)
                    
                    # Apply center crop if configured (matching affordance_model_ui.py)
                    val_center_crop = cfg.get('val_center_crop', False) if hasattr(cfg, 'get') else False
                    if val_center_crop:
                        geom_cfg = cfg.get('augmentation', {}).get('geometric', {}) if hasattr(cfg, 'get') else {}
                        crop_scale = geom_cfg.get('crop_scale', None)
                        crop_ratio = geom_cfg.get('crop_ratio', None)
                        
                        # Handle range format [min, max] or single value (take mean)
                        if crop_scale is not None:
                            if isinstance(crop_scale, (list, tuple)) and len(crop_scale) == 2:
                                crop_scale = (crop_scale[0] + crop_scale[1]) / 2.0
                            else:
                                crop_scale = float(crop_scale)
                        
                        if crop_ratio is not None:
                            if isinstance(crop_ratio, (list, tuple)) and len(crop_ratio) == 2:
                                crop_ratio = (crop_ratio[0] + crop_ratio[1]) / 2.0
                            else:
                                crop_ratio = float(crop_ratio)
                        
                        if crop_scale and crop_ratio and crop_scale > 0 and crop_scale < 1:
                            # Apply center crop
                            h, w = goal_depth.shape[:2]
                            crop_h = max(1, min(h, int(round(h * crop_scale))))
                            crop_w = max(1, min(w, int(round(w * crop_scale * crop_ratio))))
                            top = max(0, (h - crop_h) // 2)
                            left = max(0, (w - crop_w) // 2)
                            goal_depth_crop = goal_depth[top:top + crop_h, left:left + crop_w]
                            # Resize back to target size
                            goal_depth = cv2.resize(goal_depth_crop, (112, 112), interpolation=cv2.INTER_LINEAR)
                            print(f"  Applied center crop: scale={crop_scale:.3f}, ratio={crop_ratio:.3f}")
                    
                    affordance_client.set_goal_depth(goal_depth)
                    print(f"✓ Goal depth loaded and set: {affordance_goal_image} (shape: {goal_depth.shape})")
                elif affordance_goal_image.endswith('_depth.png') or affordance_goal_image.endswith('_depth.jpg'):
                    # Load depth goal from PNG/JPG (already normalized depth image)
                    img = Image.open(affordance_goal_image)
                    goal_depth = np.array(img, dtype=np.float32) / 255.0  # Normalize to [0, 1]
                    if goal_depth.shape[:2] != (112, 112):
                        goal_depth = cv2.resize(goal_depth, (112, 112), interpolation=cv2.INTER_LINEAR)
                    
                    # Apply center crop if configured in the checkpoint config
                    if hasattr(cfg, 'augmentation'):
                        geom_cfg = cfg.augmentation.get('geometric', cfg.augmentation)
                        crop_scale = geom_cfg.get('crop_scale', None)
                        crop_ratio = geom_cfg.get('crop_ratio', None)
                        
                        if crop_scale is not None and crop_ratio is not None:
                            # Handle range format [min, max] or single value
                            if isinstance(crop_scale, (list, tuple)):
                                crop_scale = (crop_scale[0] + crop_scale[1]) / 2
                            if isinstance(crop_ratio, (list, tuple)):
                                crop_ratio = (crop_ratio[0] + crop_ratio[1]) / 2
                            
                            if crop_scale > 0 and crop_scale < 1:
                                # Apply center crop
                                h, w = goal_depth.shape[:2]
                                crop_h = max(1, min(h, int(round(h * crop_scale))))
                                crop_w = max(1, min(w, int(round(w * crop_scale * crop_ratio))))
                                top = max(0, (h - crop_h) // 2)
                                left = max(0, (w - crop_w) // 2)
                                goal_depth_crop = goal_depth[top:top + crop_h, left:left + crop_w]
                                # Resize back to target size
                                goal_depth = cv2.resize(goal_depth_crop, (112, 112), interpolation=cv2.INTER_LINEAR)
                                print(f"  Applied center crop: scale={crop_scale:.3f}, ratio={crop_ratio:.3f}")
                    
                    affordance_client.set_goal_depth(goal_depth)
                    print(f"✓ Goal depth loaded from PNG/JPG: {affordance_goal_image} (shape: {goal_depth.shape})")
                else:
                    # Load RGB goal image
                    goal_img = cv2.imread(affordance_goal_image)
                    if goal_img is None:
                        raise ValueError(f"Failed to load goal image: {affordance_goal_image}")
                    goal_img = cv2.cvtColor(goal_img, cv2.COLOR_BGR2RGB)
                    goal_img = cv2.resize(goal_img, (112, 112))  # Resize to affordance model input size (112x112)
                    affordance_client.set_goal_image(goal_img)
                    print(f"✓ Goal RGB image loaded and set: {affordance_goal_image}")
            else:
                print("⚠️  No goal image provided. Will use first camera frame as goal.")
        except Exception as e:
            print(f"❌ Failed to connect to affordance server: {e}")
            print("   Make sure affordance server is running:")
            print(f"   ./umi_day/deployment/start_affordance_server.sh")
            raise
    
    # Setup timing
    dt = 1 / frequency
    print(f"Control frequency: {frequency} Hz (dt = {dt:.4f}s)")
    print(f"Steps per inference: {steps_per_inference}")
    
    # Frame latency for precise timing
    frame_latency = 1/60  # reduces overall latency by getting closest frame
    print(f"Frame latency compensation: {frame_latency:.4f}s")

    # Set up device for preprocessing 
    torch_device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device for preprocessing: {torch_device}")
    
    # Performance optimizations
    if torch_device == 'cuda':
        # PyTorch CUDA optimizations 
        torch.backends.cudnn.benchmark = True  # Optimize CUDA kernels
        torch.backends.cudnn.deterministic = False  # Allow non-deterministic for speed
        # Enable TF32 for faster matrix operations on Ampere+ GPUs 
        if torch.cuda.get_device_properties(0).major >= 8:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            print("Enabled TF32 optimizations for Ampere+ GPU")
        print("Enabled CUDA optimizations")
    
    # PyTorch CPU optimizations
    torch.set_num_threads(4)  # Limit CPU threads to avoid contention
    
    # OpenCV optimizations
    cv2.setNumThreads(2)  # Reduce OpenCV threading to avoid conflicts
    
    # Pre-allocate GPU memory if using CUDA
    if torch_device == 'cuda':
        try:
            # Pre-allocate tensors for image processing
            _dummy_image = torch.zeros(3, 224, 224, dtype=torch.float32, device=torch_device)
            _dummy_batch = torch.zeros(1, 3, 256, 256, dtype=torch.float32, device=torch_device)
            
            # Force GPU memory allocation
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            
            print("Pre-allocated GPU memory for image processing")
            
            # Clean up dummy tensors 
            del _dummy_image, _dummy_batch
            torch.cuda.empty_cache()
            
        except Exception as e:
            print(f"Could not pre-allocate GPU memory: {e}")
            torch_device = 'cpu'

    # Get observation shapes from config FIRST to auto-configure cameras
    if hasattr(cfg.task, 'shape_meta') and hasattr(cfg.task.shape_meta, 'obs'):
        obs_shape_meta = cfg.task.shape_meta.obs
        # Filter observations to only those NOT ignored by policy
        expected_obs = [obs_name for obs_name, obs_config in obs_shape_meta.items() 
                       if not obs_config.get('ignore_by_policy', False)]
        all_obs = list(obs_shape_meta.keys())
        ignored_obs = [obs_name for obs_name, obs_config in obs_shape_meta.items() 
                      if obs_config.get('ignore_by_policy', False)]
        
        print(f"All observations in config: {all_obs}")
        print(f"Expected by policy: {expected_obs}")
        print(f"Ignored by policy: {ignored_obs}")
        
        # Auto-configure parameters based on observations expected by policy
        if not use_camera and 'camera' in expected_obs:
            use_camera = True
            print("Auto-enabling camera based on policy requirements")
        if not use_qysea_camera and 'qysea_camera' in expected_obs:
            use_qysea_camera = True
            print("Auto-enabling QYSEA camera based on policy requirements")
        if not use_depth and 'depth' in expected_obs:
            use_depth = True
            print("Auto-enabling depth based on policy requirements")
        if not use_rov_status and 'status' in expected_obs:
            use_rov_status = True
            print("Auto-enabling ROV status based on policy requirements")
        if not use_mask and 'mask' in expected_obs:
            use_mask = True
            print("Auto-enabling mask based on policy requirements")
        # Auto-enable depth_cam0 if expected by policy
        use_depth_cam0 = 'depth_cam0' in expected_obs
        if use_depth_cam0:
            print("Auto-enabling depth_cam0 based on policy requirements")
        
        # Auto-enable affordance if expected by policy
        if not use_affordance and 'affordance' in expected_obs:
            use_affordance = True
            print("Auto-enabling affordance based on policy requirements")
        
        # Validate that goal image is provided when affordance is expected
        if use_affordance and affordance_goal_image is None:
            raise ValueError(
                "Affordance modality is required by the policy but no goal image was provided.\n"
                "Please provide a goal image using: --affordance_goal_image /path/to/goal_image.png"
            )
        
        # CRITICAL: Enable source cameras for derived modalities
        # depth requires qysea_camera as source
        if use_depth and not use_qysea_camera:
            use_qysea_camera = True
            print("Auto-enabling QYSEA camera as source for depth")
        # depth_cam0 requires camera as source
        if use_depth_cam0 and not use_camera:
            use_camera = True
            print("Auto-enabling camera as source for depth_cam0")
        # mask requires either camera or qysea_camera as source (prefers camera)
        if use_mask and not use_camera and not use_qysea_camera:
            use_camera = True
            print("Auto-enabling camera as source for mask")
        # External cameras auto-enable if expected
        if ext_front_left is None and 'ext_front_left' in expected_obs:
            print("Auto-enabling ext_front_left on /dev/cam_front_left")
        if ext_front_right is None and 'ext_front_right' in expected_obs:
            print("Auto-enabling ext_front_right on /dev/cam_front_right")
        if ext_back_left is None and 'ext_back_left' in expected_obs:
            print("Auto-enabling ext_back_left on /dev/cam_back_left")
        if ext_back_right is None and 'ext_back_right' in expected_obs:
            print("Auto-enabling ext_back_right on /dev/cam_back_right")
            
    else:
        print("Warning: No observation shape metadata found in checkpoint config")
        print("Using fallback observation shapes for aquabot")
        expected_obs = ['camera', 'qysea_camera', 'depth', 'status', 'mask',
                        'ext_front_left', 'ext_front_right', 'ext_back_left', 'ext_back_right']
        # Auto-enable all cameras for fallback mode
        use_camera = True
        use_qysea_camera = True
        use_depth = True
        use_rov_status = True
        use_mask = True
        # Provide heuristic default IDs for external cameras if not provided
    print("Auto-enabling all cameras in fallback mode; external cams will use /dev/cam_* paths by default")

        # Initialize ROV management for status data (from self_supervise.py)
    # Always initialize ROV status for display, regardless of policy usage
    status_manage = None
    if QY_Rov_Manage is not None:
        try:
            # Initialize like in self_supervise.py and deploy.py
            status_manage = QY_Rov_Manage.QYRovRealTimeStatusManage()
            connect_status = status_manage.connect_to_rov()
            while "Success" not in connect_status['text']:
                print("Waiting for ROV connection...")
                time.sleep(1)
                connect_status = status_manage.connect_to_rov()
            print("ROV status management initialized for display")
        except Exception as e:
            print(f"Error initializing ROV management: {e}")
            status_manage = None

    # Initialize depth estimator (after auto-configuration determines use_depth)
    depth_estimator = None
    latest_raw_depth_map = None  # Cache raw depth for normalization reuse.
    if use_depth and _EXT_DEPTH_AVAILABLE:
        try:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
            depth_estimator = DepthEstimator(encoder=depth_model, device=device)
            print(f"[DepthEstimator] Initialized with encoder={depth_model} on {device}")
        except Exception as e:
            print(f"Error initializing imported DepthEstimator: {e}")
            depth_estimator = None
    else:
        if use_depth and not _EXT_DEPTH_AVAILABLE:
            print("Warning: Depth requested but DepthEstimator not available")
    
    # Initialize depth_cam0 estimator (uses camera0 instead of qysea camera)
    depth_cam0_estimator = None
    latest_raw_depth_cam0_map = None  # Cache raw depth_cam0 for normalization reuse.
    if use_depth_cam0 and _EXT_DEPTH_AVAILABLE:
        try:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
            depth_cam0_estimator = DepthEstimator(encoder=depth_model, device=device)
            print(f"[DepthEstimator depth_cam0] Initialized with encoder={depth_model} on {device}")
        except Exception as e:
            print(f"Error initializing depth_cam0 DepthEstimator: {e}")
            depth_cam0_estimator = None
    else:
        if use_depth_cam0 and not _EXT_DEPTH_AVAILABLE:
            print("Warning: depth_cam0 requested but DepthEstimator not available")

    # Initialize camera connections (following deploy.py pattern)
    camera_devices = {}
    qy_cam_media_stream_manage = None
    
    print(f"Camera initialization flags (after auto-config): use_camera={use_camera}, use_qysea_camera={use_qysea_camera}, use_depth={use_depth}, use_mask={use_mask}")
    print(f"External cams: FLeft={ext_front_left}, FRight={ext_front_right}, BLeft={ext_back_left}, BRight={ext_back_right}")
    
    if use_camera:
        try:
            print(f"Attempting to initialize camera {camera}")
            camera_devices['camera'] = cv2.VideoCapture(camera)
            if not camera_devices['camera'].isOpened():
                print(f"Warning: Could not open camera {camera}")
                camera_devices.pop('camera', None)
            else:
                # Set camera properties for better performance
                camera_devices['camera'].set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                camera_devices['camera'].set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                camera_devices['camera'].set(cv2.CAP_PROP_FPS, 30)
                camera_devices['camera'].set(cv2.CAP_PROP_BUFFERSIZE, 1)
                print(f"Regular camera {camera} initialized successfully")
        except Exception as e:
            print(f"Error initializing camera {camera}: {e}")
    
    if use_qysea_camera:
        try:
            print(f"Attempting to initialize QYSEA camera {camera_name}")
            # Initialize QYSEA camera following deploy.py pattern
            sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
            from qysea.sdk.manage import QY_Camera_Manage
            
            # QYSEA camera parameters (like deploy.py)
            qy_cam_param_manage = QY_Camera_Manage.QYCameraParameterManage()
            qy_cam_param_manage.set_video_sub_stream_resolution(camera_name, "480P")
            qy_cam_param_manage.set_video_sub_stream_bitrate(camera_name, "1M")

            # QYSEA media stream manager (like deploy.py)
            qy_cam_media_stream_manage = QY_Camera_Manage.QYCameraMediaStreamManage()
            qy_cam_media_stream_manage.capture_video(camera_name, "SUB_STREAM")
            
            camera_devices['qysea_camera'] = qy_cam_media_stream_manage
            print(f"QYSEA camera {camera_name} initialized successfully")
        except Exception as e:
            print(f"Error initializing QYSEA camera: {e}")
            use_qysea_camera = False

    if use_depth:
        if depth_estimator is not None:
            # Use depth estimation from QYSEA camera (like self_supervise.py)
            camera_devices['depth'] = 'depth_estimation'  # Placeholder to indicate depth is available
            print(f"Depth estimation enabled using {depth_model} model")
        else:
            print("Warning: Depth estimation not available and no depth camera fallback configured")
    
    if use_depth_cam0:
        if depth_cam0_estimator is not None:
            # Use depth estimation from camera0 (regular camera)
            camera_devices['depth_cam0'] = 'depth_cam0_estimation'  # Placeholder to indicate depth_cam0 is available
            print(f"Depth_cam0 estimation enabled using {depth_model} model")
        else:
            print("Warning: depth_cam0 estimation not available")

    # Initialize external cameras with reconnect workers
    latest_ext_frames = {}
    # Match self_supervise.py: use udev paths by default; allow CLI int override when explicitly provided
    ext_cam_sources = {
        'ext_back_left': ('/dev/cam_back_left' if ext_back_left is None else ext_back_left),
        'ext_back_right': ('/dev/cam_back_right' if ext_back_right is None else ext_back_right),
        'ext_front_left': ('/dev/cam_front_left' if ext_front_left is None else ext_front_left),
        'ext_front_right': ('/dev/cam_front_right' if ext_front_right is None else ext_front_right),
    }
    # Thread control
    ext_cam_threads = {}
    ext_cam_stop_flags = {}

    def _open_external_capture(source):
        """Open and configure an external USB camera with MJPG @ 640x480@30, low buffer (matches self_supervise.py)."""
        cap = None
        try:
            # Check if device exists first
            if isinstance(source, str) and source.startswith('/dev/'):
                if not os.path.exists(source):
                    return None
            
            # Force V4L2 backend for /dev/ paths 
            cap = cv2.VideoCapture(source, cv2.CAP_V4L2)
            if not cap.isOpened():
                if cap is not None:
                    try:
                        cap.release()
                    except Exception:
                        pass
                # Don't fallback to default backend for /dev/ paths - it causes GStreamer issues
                if isinstance(source, str) and source.startswith('/dev/'):
                    return None
                # Try default backend only for non-device paths
                cap = cv2.VideoCapture(source)
            
            if not cap.isOpened():
                return None

            # Configure target format (best-effort)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FPS, 30)
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            # Test read
            ok, _ = cap.read()
            if not ok:
                try:
                    cap.release()
                except Exception:
                    pass
                return None
            return cap
        except Exception:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
            return None

    def _external_camera_worker(name, source, stop_event):
        """Worker that continuously reads from an external camera with reconnection (matches self_supervise.py)"""
        cap = None
        last_attempt = 0.0
        retry_interval = 2.0
        while not stop_event.is_set():
            try:
                # Ensure capture is open (matches self_supervise.py reconnection logic)
                if cap is None or not cap.isOpened():
                    now = time.time()
                    if now - last_attempt < retry_interval:
                        time.sleep(0.05)
                        continue
                    last_attempt = now

                    # Attempt to open capture (path or index)
                    cap = _open_external_capture(source)
                    if cap is not None and cap.isOpened():
                        print(f"[ext:{name}] Opened {source}")
                    else:
                        cap = None
                        time.sleep(0.2)
                        continue

                # Read a frame
                ok, frame = cap.read()
                if not ok or frame is None:
                    try:
                        cap.release()
                    except Exception:
                        pass
                    cap = None
                    time.sleep(0.05)
                    continue

                # Update latest frame for display
                latest_ext_frames[name] = frame.copy()

            except Exception as e:
                # On error, reset capture and retry
                try:
                    if cap is not None:
                        cap.release()
                except Exception:
                    pass
                cap = None
                time.sleep(0.1)

        # Cleanup on stop
        try:
            if cap is not None:
                cap.release()
        except Exception:
            pass

    # Start workers for configured external cameras (only if expected by policy)
    for _name, _src in ext_cam_sources.items():
        if _src is not None and _name in expected_obs:
            # Check if device exists before starting worker
            device_exists = True
            if isinstance(_src, str) and _src.startswith('/dev/'):
                device_exists = os.path.exists(_src)
                if not device_exists:
                    print(f"[ext:{_name}] Device {_src} does not exist, worker will retry periodically")
            
            stop_evt = threading.Event()
            ext_cam_stop_flags[_name] = stop_evt
            t = threading.Thread(target=_external_camera_worker, args=(_name, _src, stop_evt), daemon=True)
            ext_cam_threads[_name] = t
            t.start()
            if device_exists:
                print(f"[ext:{_name}] Started worker for {_src}")
            else:
                print(f"[ext:{_name}] Started worker (will connect when {_src} becomes available)")
        elif _src is not None and _name not in expected_obs:
            print(f"[ext:{_name}] Skipping worker (not expected by policy)")

    sam_tracker = None
    mask_active = False
    sam_trigger_random = False
    sam_frame_count = 0  # Track frames for memory management
    sam_last_memory_check = 0  # Track when we last checked memory
    if use_mask:
        if not _SAM2_AVAILABLE:
            print("Warning: use_mask enabled but GroundedSAM2Tracker not available")
        else:
            try:
                sam_device = 'cuda' if torch.cuda.is_available() else 'cpu'
                # Ensure object_text ends with a period as expected by implementation
                if object_text and not object_text.endswith('.'):
                    object_text = object_text + '.'
                sam_tracker = GroundedSAM2Tracker(device=sam_device, object_text=object_text)
                # Adjust frame cache limit: previous 40 caused periodic hard resets & short freezes.
                # Increase to 80 (≈960MB worst-case for 1024^2 frames) and introduce timed reset guard
                # to avoid back-to-back inference state rebuilds. If memory pressure occurs the
                # existing OOM / memory checks will still trigger recovery.
                sam_tracker.frame_cache_limit = 80
                print(f"SAM2 tracker initialized on {sam_device} with prompt '{object_text}' (frame_cache_limit={sam_tracker.frame_cache_limit})")
            except Exception as e:
                print(f"Error initializing SAM2 tracker: {e}")
                sam_tracker = None

    # Setup image preprocessing pipeline - simplified for eval node
    # The policy inference server handles normalization and other transforms
    def preprocess_image(frame, device=torch_device):
        """Preprocess camera frame for model input - only resize to 224x224"""
        if frame is None:
            print("Warning: Received None frame")
            return torch.zeros(3, 224, 224, device=device)
        
        try:
            # Only resize to 224x224 (policy server handles normalization)
            frame_resized = cv2.resize(frame, (224, 224))
            
            # Convert BGR to RGB
            frame_rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
            
            # Convert to tensor format (HWC to CHW) and normalize to [0,1]
            tensor = torch.from_numpy(frame_rgb).float().permute(2, 0, 1) / 255.0
            tensor = tensor.to(device)
            
            
            # Validate tensor
            if torch.isnan(tensor).any() or torch.isinf(tensor).any():
                print("Warning: NaN or Inf in preprocessed image")
                return torch.zeros(3, 224, 224, device=device)
                
            return tensor
        except Exception as e:
            print(f"Error preprocessing image: {e}")
            return torch.zeros(3, 224, 224, device=device)

    def tensor_to_display_image(tensor):
        """Convert processed tensor back to displayable image - no denormalization needed"""
        try:
            # Handle both torch tensors and numpy arrays
            if hasattr(tensor, 'detach'):
                # PyTorch tensor
                img_np = tensor.detach().cpu().numpy()
            else:
                # Already a numpy array
                img_np = tensor
            
            img_np = np.transpose(img_np, (1, 2, 0))  # CHW to HWC
            
            # Convert from [0,1] to [0,255] and to BGR for cv2 display
            img_vis = np.clip(img_np, 0, 1)
            img_bgr = (img_vis * 255).astype(np.uint8)
            img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_RGB2BGR)
            
            return img_bgr
        except Exception as e:
            print(f"Error converting tensor to display image: {e}")
            return np.zeros((224, 224, 3), dtype=np.uint8)

    # Keep latest raw frames for tracking and display.
    latest_qysea_rgb = None
    latest_camera_bgr = None
    latest_camera_rgb = None
    rgb_preview_window_name = "AquaBot RGB Preview"
    rgb_preview_window_visible = False
    # Ensure keys exist for ext frames without overwriting worker updates
    for _k in ext_cam_sources.keys():
        latest_ext_frames.setdefault(_k, None)
    
    # Keep last valid mask to prevent flickering
    last_valid_mask = None
    # Robustness state for SAM2 tracking (loss recovery and freeze handling)
    lost_frames_count = 0
    last_detection_time = 0.0
    redetect_cooldown_sec = 1.5  # minimum time between explicit re-detections
    max_empty_frames_before_redetect = 5  # trigger re-detect after N empty frames
    # (Frozen-frame detection removed intentionally to simplify SAM2 tracking)
    
    # Depth computation throttling
    last_depth_compute_ts = 0.0
    last_depth_cam0_compute_ts = 0.0
    depth_min_interval = max(0.15, 1.0 / max(1.0, frequency))  # compute at most ~6-10 Hz

    # Mask update throttling (avoid calling SAM2 every loop iteration)
    mask_update_interval = 0.10  # seconds (~10 Hz) - slightly slower to reduce tracker load
    last_mask_update_ts = 0.0

    # Make gpu_verbose accessible in nested functions
    _gpu_verbose = gpu_verbose

    # Cache reset timing guard to prevent rapid successive resets when cache fills quickly
    sam_last_cache_reset_time = 0.0
    sam_min_cache_reset_interval = 2.5  # seconds between allowed full resets

    def get_binary_mask_224():
        """Compute/update the binary mask (224x224) from the SAM2 tracker based on the latest frame.
        Returns np.ndarray (224,224) float32 in {0.0,1.0} or None if unavailable.
        """
        nonlocal latest_qysea_rgb, latest_camera_bgr, latest_camera_rgb, sam_tracker, mask_active, sam_trigger_random
        nonlocal sam_frame_count, sam_last_memory_check, last_valid_mask
        nonlocal lost_frames_count, last_detection_time, redetect_cooldown_sec, max_empty_frames_before_redetect
        nonlocal last_mask_update_ts, mask_update_interval, sam_last_cache_reset_time, sam_min_cache_reset_interval
        
        if sam_tracker is None:
            return last_valid_mask  # Return last valid mask instead of None

        # Choose source frame: prefer camera 0 (regular camera) over QYSEA
        if latest_camera_rgb is not None:
            src_rgb = latest_camera_rgb
        elif latest_camera_bgr is not None:
            src_rgb = cv2.cvtColor(latest_camera_bgr, cv2.COLOR_BGR2RGB)
        elif latest_qysea_rgb is not None:
            src_rgb = latest_qysea_rgb
        else:
            return None

        try:
            # Throttle full tracking updates
            now_time = time.time()
            if (now_time - last_mask_update_ts) < mask_update_interval:
                # Return cached mask without advancing tracker to prevent overload
                return last_valid_mask
            last_mask_update_ts = now_time
            # (Frozen-frame detection logic removed)

            # Memory management: Check BEFORE tracking 
            sam_frame_count += 1
            if torch.cuda.is_available():
                memory_allocated = torch.cuda.memory_allocated() / 1024**3  # GB
                
                # Periodic memory check and cleanup 
                if sam_frame_count - sam_last_memory_check >= 100:  # less frequent memory checks
                    torch.cuda.empty_cache()
                    if _gpu_verbose or sam_frame_count % 50 == 0:  # Log every 50 frames
                        memory_reserved = torch.cuda.memory_reserved() / 1024**3  # GB
                        memory_free = (torch.cuda.get_device_properties(0).total_memory / 1024**3) - memory_allocated
                        print(f"[SAM2 Memory] Frame {sam_frame_count}: Allocated: {memory_allocated:.2f}GB, Reserved: {memory_reserved:.2f}GB, Free: {memory_free:.2f}GB")
                    sam_last_memory_check = sam_frame_count
                
                # Critical: Check if we need to reset inference state to free GPU memory
                # The inference_state["images"] tensor grows with each frame and that's what causes OOM
                # Check if inference state has too many cached frames
                if hasattr(sam_tracker, 'inference_state') and sam_tracker.inference_state is not None:
                    if sam_tracker.inference_state.get("images") is not None:
                        num_cached_frames = sam_tracker.inference_state["images"].shape[0]
                        # Force reset if we have too many cached frames (should never exceed frame_cache_limit)
                        if num_cached_frames >= sam_tracker.frame_cache_limit:
                            now_reset_check = time.time()
                            # Only perform a full reset if sufficient time has passed since last reset
                            if (now_reset_check - sam_last_cache_reset_time) >= sam_min_cache_reset_interval:
                                print(f"[SAM2] Frame cache limit reached ({num_cached_frames} frames), timed reset")
                                try:
                                    sam_tracker._reset_inference_state_with_restoration(src_rgb, reason=f"Timed cache reset at {num_cached_frames} frames")
                                    sam_last_cache_reset_time = now_reset_check
                                    return last_valid_mask  # Return cached mask this cycle
                                except Exception as reset_err:
                                    print(f"[SAM2] Failed timed cache reset: {reset_err}")
                            else:
                                # Skip adding new frame; reuse last mask to avoid churn
                                if last_valid_mask is not None:
                                    return last_valid_mask
            
            # Trigger random selection if requested
            if sam_trigger_random:
                sam_trigger_random = False
                sam_tracker.select_random_object(src_rgb)
                mask_active = True
                # Enable single object mode to prevent re-detection and allow restoration (like self_supervise.py)
                if hasattr(sam_tracker, 'single_object_mode'):
                    sam_tracker.single_object_mode = True
                # After selection, fall through to produce mask this frame too
            else:
                # Continue tracking
                sam_tracker.track_frame(src_rgb)

            # Build mask from current last_mask_dict (selected single object)
            if hasattr(sam_tracker, 'last_mask_dict') and len(sam_tracker.last_mask_dict.labels) > 0:
                # Use first (and typically only) object
                first_obj = next(iter(sam_tracker.last_mask_dict.labels.values()))
                obj_mask = first_obj.mask
                # Convert to numpy
                if hasattr(obj_mask, 'detach'):
                    mask_np = obj_mask.detach().cpu().numpy()
                else:
                    mask_np = np.array(obj_mask)
                # Ensure 2D boolean
                mask_np = (mask_np > 0)
                # Resize to 224x224 using nearest neighbor to preserve binary nature
                mask_resized = cv2.resize(mask_np.astype(np.uint8), (224, 224), interpolation=cv2.INTER_NEAREST).astype(np.float32)
                last_valid_mask = mask_resized  # Cache for flicker prevention
                mask_active = True
                # Reset loss counters on success
                lost_frames_count = 0
                return mask_resized
            else:
                # No object currently tracked — increment loss counter
                lost_frames_count += 1
                now = time.time()
                cooldown_ok = (now - last_detection_time) >= redetect_cooldown_sec

                # 1) Quick restoration: if we recently had an object, try resetting inference with restoration
                if lost_frames_count == 3 and cooldown_ok:
                    try:
                        if hasattr(sam_tracker, 'last_mask_dict') and len(sam_tracker.last_mask_dict.labels) > 0:
                            sam_tracker._reset_inference_state_with_restoration(src_rgb, reason="Lost object; attempting restoration")
                            last_detection_time = now
                            return last_valid_mask
                    except Exception as _:
                        pass

                # 2) Explicit re-detection after sustained loss
                if lost_frames_count >= max_empty_frames_before_redetect and cooldown_ok:
                    try:
                        h, w = src_rgb.shape[:2]
                        target_x = int(w * 0.5)
                        target_y = int(h * 0.45)
                        sam_tracker.select_closest_object_to_target_x(src_rgb, target_x=target_x, target_y=target_y)
                        # If still nothing, fallback to random selection
                        if not hasattr(sam_tracker, 'last_mask_dict') or len(sam_tracker.last_mask_dict.labels) == 0:
                            sam_tracker.select_random_object(src_rgb)
                        # Lock into single-object mode to enable restoration on future resets
                        if hasattr(sam_tracker, 'single_object_mode'):
                            sam_tracker.single_object_mode = True
                        last_detection_time = now
                        lost_frames_count = 0
                    except Exception as _:
                        # Ignore and rely on cached mask
                        pass

                # Return cached mask to prevent flicker while we recover
                if last_valid_mask is not None:
                    mask_active = True
                else:
                    mask_active = False
                return last_valid_mask
        except torch.cuda.OutOfMemoryError as e:
            print(f"[SAM2] CUDA OOM error, attempting recovery: {e}")
            # Force exit from single object mode 
            if hasattr(sam_tracker, 'single_object_mode'):
                sam_tracker.single_object_mode = False
            
            # Emergency memory cleanup 
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            # Try to recover by resetting the tracker inference state (like self_supervise.py)
            if hasattr(sam_tracker, '_reset_inference_state_with_restoration'):
                try:
                    # Reset without restoration 
                    sam_tracker._reset_inference_state_with_restoration(
                        src_rgb, reason="CUDA OOM during tracking"
                    )
                    print("[SAM2] Memory cleanup completed, inference state reset")
                    # Return last valid mask after reset to prevent flickering
                    return last_valid_mask
                except Exception as reset_error:
                    print(f"[SAM2] Error during cleanup: {reset_error}")
            return last_valid_mask  # Return last valid to prevent flickering
        except Exception as e:
            print(f"Error computing SAM2 mask: {e}")
            return last_valid_mask  # Return last valid to prevent flickering

    def get_rov_status():
        """Get current ROV status including pitch/roll/compass and depth (depth is displayed, not part of status vector)"""
        if status_manage is not None:
            try:
                # Use the correct method from self_supervise.py/deploy.py
                status = status_manage.get_rov_status()
                if status and status.get('status_code') == '200':
                    # Extract raw attitude values (degrees) and depth
                    pitch = status.get('Rov_Attitude_Angle', {}).get('Pitch', 0.0)
                    roll = status.get('Rov_Attitude_Angle', {}).get('Roll', 0.0)
                    depth = status.get('Depth', 0.0)
                    compass = status.get('Compass', 0.0)
                    

                    return {
                        'pitch': float(pitch),
                        'roll': float(roll),
                        'depth': float(depth), 
                        'compass': float(compass)
                    }
                else:
                    print(f"Warning: ROV status failed - status_code: {status.get('status_code') if status else 'None'}")
            except Exception as e:
                print(f"Error getting ROV status: {e}")
        else:
            # Only print this occasionally to avoid spam
            if hasattr(get_rov_status, 'no_manager_counter'):
                get_rov_status.no_manager_counter += 1
            else:
                get_rov_status.no_manager_counter = 1
            
            if get_rov_status.no_manager_counter % 100 == 0:  # Print every 100 calls
                print("Warning: No ROV status manager available")
        
        return {'pitch': 0.0, 'depth': 0.0, 'compass': 0.0}

    def add_text_overlay(img, mode=None, inference_time=None, step_count=None, rov_status=None, current_action=None, recording_status=False, episode_num=0):
        """Add text overlay to image with evaluation info"""
        try:
            if img is None or img.size == 0:
                return img
                
            # Make copy to avoid modifying original
            img_with_text = img.copy()
            
            # Make image taller to fit text (increased for better action display)
            h, _w = img_with_text.shape[:2]
            text_height = 270  # Increased to fit recording info
            img_with_text = cv2.copyMakeBorder(img_with_text, 0, text_height, 0, 0, 
                                             cv2.BORDER_CONSTANT, value=(0, 0, 0))
            
            # Text properties
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.35
            thickness = 1
            color = (0, 255, 0)  # Green
            
            y_start = h + 15
            line_height = 18
            line_idx = 0
            
            # Add mode info
            if mode:
                cv2.putText(img_with_text, f"Mode: {mode}", (10, y_start + line_idx * line_height), 
                           font, font_scale, color, thickness)
                line_idx += 1
            
            # Add recording status
            if recording_status:
                rec_color = (0, 0, 255)  # Red when recording
                cv2.putText(img_with_text, f"RECORDING Episode {episode_num}", 
                           (10, y_start + line_idx * line_height), font, font_scale, rec_color, thickness)
            else:
                rec_color = (128, 128, 128)  # Gray when not recording
                cv2.putText(img_with_text, "Not Recording", 
                           (10, y_start + line_idx * line_height), font, font_scale, rec_color, thickness)
            line_idx += 1
            line_idx += 1  # Extra space
            
            # Add inference time
            if inference_time is not None:
                cv2.putText(img_with_text, f"Inference: {inference_time:.4f}s", 
                           (10, y_start + line_idx * line_height), font, font_scale, color, thickness)
                line_idx += 1
            
            # Add step count
            if step_count is not None:
                cv2.putText(img_with_text, f"Step: {step_count}", 
                           (10, y_start + line_idx * line_height), font, font_scale, color, thickness)
                line_idx += 1
            
            # Add ROV status (pitch and depth) - displayed regardless of policy usage
            if rov_status is not None:
                # Check if we're getting real data or just defaults
                if rov_status['pitch'] != 0.0 or rov_status['depth'] != 0.0 or rov_status['compass'] != 0.0:
                    status_color = (255, 255, 0)  # Yellow for real data
                else:
                    status_color = (128, 128, 128)  # Gray for default/no data
                
                cv2.putText(img_with_text, f"Pitch: {rov_status['pitch']/360:.3f}", 
                           (10, y_start + line_idx * line_height), font, font_scale, status_color, thickness)
                line_idx += 1
                cv2.putText(img_with_text, f"Depth: {rov_status['depth']:.3f}m", 
                           (10, y_start + line_idx * line_height), font, font_scale, status_color, thickness)
                line_idx += 1
                cv2.putText(img_with_text, f"Compass: {rov_status['compass']:.1f}", 
                           (10, y_start + line_idx * line_height), font, font_scale, status_color, thickness)
                line_idx += 1
                line_idx += 1  # Extra space before actions
            
            # Add current action being sent to controller - display all values properly
            if current_action is not None:
                # Display actions in two rows to fit all values
                action_color = (0, 255, 255)  # Cyan
                
                # First 4 actions on first line
                action_text_1 = f"Action[0-3]: [{', '.join([f'{x:.2f}' for x in current_action[:4]])}]"
                cv2.putText(img_with_text, action_text_1, 
                           (10, y_start + line_idx * line_height), font, font_scale, action_color, thickness)
                line_idx += 1
                
                # Next 3 actions on second line (if any)
                if len(current_action) > 4:
                    action_text_2 = f"Action[4-6]: [{', '.join([f'{x:.2f}' for x in current_action[4:7]])}]"
                    cv2.putText(img_with_text, action_text_2, 
                               (10, y_start + line_idx * line_height), font, font_scale, action_color, thickness)
                    line_idx += 1
                
                # Display action magnitude for quick reference
                action_magnitude = np.linalg.norm(current_action)
                cv2.putText(img_with_text, f"Action Mag: {action_magnitude:.3f}", 
                           (10, y_start + line_idx * line_height), font, font_scale, action_color, thickness)
                line_idx += 1

            # Mask status
            if use_mask:
                mask_color = (0, 128, 255) if mask_active else (128, 128, 128)
                cv2.putText(img_with_text, f"Mask: {'ACTIVE' if mask_active else 'inactive'}", 
                           (10, y_start + line_idx * line_height), font, font_scale, mask_color, thickness)
                line_idx += 1
                if sam_trigger_random:
                    cv2.putText(img_with_text, "Mask Selection: pending (t pressed)", 
                               (10, y_start + line_idx * line_height), font, font_scale, mask_color, thickness)
                    line_idx += 1
            
            return img_with_text
        except Exception as e:
            print(f"Error adding text overlay: {e}")
            return img

    def display_camera_feeds(observations, mode, step_count=None, inference_time=None, current_action=None):
        """Display camera feeds like in deploy.py"""
        try:
            # Get current ROV status for display (regardless of policy usage)
            rov_status = get_rov_status()
            
            display_imgs = []
            
            # Process each camera feed that's available
            if 'camera' in observations:
                camera_tensor = observations['camera']
                if camera_tensor is not None and camera_tensor.shape[0] > 0:
                    # Use the latest frame from the sequence
                    latest_frame = camera_tensor[-1] if len(camera_tensor.shape) == 4 else camera_tensor
                    camera_img = tensor_to_display_image(latest_frame)
                    camera_img = add_text_overlay(camera_img, f"Regular Camera ({mode})", inference_time, step_count, rov_status, current_action, recording, current_episode)
                    display_imgs.append(camera_img)
            
            if 'qysea_camera' in observations:
                qysea_tensor = observations['qysea_camera']
                if qysea_tensor is not None and qysea_tensor.shape[0] > 0:
                    # Use the latest frame from the sequence
                    latest_frame = qysea_tensor[-1] if len(qysea_tensor.shape) == 4 else qysea_tensor
                    qysea_img = tensor_to_display_image(latest_frame)
                    qysea_img = add_text_overlay(qysea_img, f"QYSEA Camera ({mode})", inference_time, step_count, rov_status, current_action, recording, current_episode)
                    display_imgs.append(qysea_img)
            
            if 'depth' in observations:
                depth_tensor = observations['depth']
                if depth_tensor is not None and depth_tensor.shape[0] > 0:
                    # Depth tensor expected shapes:
                    #   (T,1,H,W) or (1,H,W). Extract latest single (H,W) for visualization.
                    if depth_tensor.ndim == 4 and depth_tensor.shape[1] == 1:
                        latest_frame = depth_tensor[-1, 0]  # (H,W)
                    elif depth_tensor.ndim == 3 and depth_tensor.shape[0] == 1:
                        latest_frame = depth_tensor[0]
                    elif depth_tensor.ndim == 3:
                        # Assume already (T,H,W); take last
                        latest_frame = depth_tensor[-1]
                    else:
                        latest_frame = depth_tensor
                    # Convert depth to displayable image (normalize to 0-255)
                    # Handle both torch tensors and numpy arrays
                    if hasattr(latest_frame, 'detach'):
                        depth_np = latest_frame.detach().cpu().numpy()
                    else:
                        depth_np = latest_frame
                    depth_normalized = ((depth_np - depth_np.min()) / (depth_np.max() - depth_np.min() + 1e-8) * 255).astype(np.uint8)
                    depth_img = cv2.applyColorMap(depth_normalized, cv2.COLORMAP_JET)
                    depth_img = add_text_overlay(depth_img, f"Depth ({mode})", inference_time, step_count, rov_status, current_action, recording, current_episode)
                    display_imgs.append(depth_img)
            
            if 'depth_cam0' in observations:
                depth_cam0_tensor = observations['depth_cam0']
                if depth_cam0_tensor is not None and depth_cam0_tensor.shape[0] > 0:
                    # Depth_cam0 tensor expected shapes:
                    #   (T,1,H,W) or (1,H,W). Extract latest single (H,W) for visualization.
                    if depth_cam0_tensor.ndim == 4 and depth_cam0_tensor.shape[1] == 1:
                        latest_frame = depth_cam0_tensor[-1, 0]  # (H,W)
                    elif depth_cam0_tensor.ndim == 3 and depth_cam0_tensor.shape[0] == 1:
                        latest_frame = depth_cam0_tensor[0]
                    elif depth_cam0_tensor.ndim == 3:
                        # Assume already (T,H,W); take last
                        latest_frame = depth_cam0_tensor[-1]
                    else:
                        latest_frame = depth_cam0_tensor
                    # Convert depth_cam0 to displayable image (normalize to 0-255)
                    # Handle both torch tensors and numpy arrays
                    if hasattr(latest_frame, 'detach'):
                        depth_cam0_np = latest_frame.detach().cpu().numpy()
                    else:
                        depth_cam0_np = latest_frame
                    depth_cam0_normalized = ((depth_cam0_np - depth_cam0_np.min()) / (depth_cam0_np.max() - depth_cam0_np.min() + 1e-8) * 255).astype(np.uint8)
                    depth_cam0_img = cv2.applyColorMap(depth_cam0_normalized, cv2.COLORMAP_JET)
                    depth_cam0_img = add_text_overlay(depth_cam0_img, f"Depth_cam0 ({mode})", inference_time, step_count, rov_status, current_action, recording, current_episode)
                    display_imgs.append(depth_cam0_img)
            
            if 'mask' in observations:
                mask_tensor = observations['mask']
                if mask_tensor is not None and mask_tensor.shape[0] > 0:
                    # Mask tensor expected shapes:
                    #   (T,1,H,W) or (1,H,W). Extract latest single (H,W) for visualization.
                    if mask_tensor.ndim == 4 and mask_tensor.shape[1] == 1:
                        latest_frame = mask_tensor[-1, 0]  # (H,W)
                    elif mask_tensor.ndim == 3 and mask_tensor.shape[0] == 1:
                        latest_frame = mask_tensor[0]
                    elif mask_tensor.ndim == 3:
                        # Assume already (T,H,W); take last
                        latest_frame = mask_tensor[-1]
                    else:
                        latest_frame = mask_tensor
                    
                    # Handle both torch tensors and numpy arrays
                    if hasattr(latest_frame, 'detach'):
                        mask_np = latest_frame.detach().cpu().numpy()
                    else:
                        mask_np = latest_frame
                    
                    # Convert boolean mask to visualization (like ViewData.py)
                    mask_data = (mask_np * 255).astype(np.uint8)  # Convert 0/1 to 0/255
                    
                    # Apply colormap for better visualization (HOT colormap like ViewData.py)
                    mask_img = cv2.applyColorMap(mask_data, cv2.COLORMAP_HOT)
                    
                    # Calculate mask statistics for display
                    total_pixels = mask_np.size
                    true_pixels = np.sum(mask_np > 0)
                    mask_percentage = (true_pixels / total_pixels * 100) if total_pixels > 0 else 0
                    
                    # Add mask percentage to overlay text
                    mask_info_text = f"Mask ({mode}) - Coverage: {mask_percentage:.1f}%"
                    mask_img = add_text_overlay(mask_img, mask_info_text, inference_time, step_count, rov_status, current_action, recording, current_episode)
                    display_imgs.append(mask_img)

            # Affordance visualization (both overlay in main window and separate window)
            if 'affordance' in observations:
                try:
                    aff_tensor = observations['affordance']
                    if aff_tensor is not None and aff_tensor.shape[0] > 0:
                        # Latest affordance frame: expected shape [num_primitives, H, W] (after indexing temporal dim)
                        latest_aff = aff_tensor[-1]
                        # Convert torch tensor -> numpy if needed
                        if hasattr(latest_aff, 'detach'):
                            latest_aff = latest_aff.detach().cpu().numpy()

                        # Normalize dimensions: support (num_primitives,H,W) or (H,W,num_primitives)
                        if latest_aff.ndim == 3 and latest_aff.shape[0] <= 50:
                            # (P, H, W)
                            prim_map = latest_aff[0]
                        elif latest_aff.ndim == 3 and latest_aff.shape[2] <= 50:
                            # (H, W, P)
                            prim_map = latest_aff[:, :, 0]
                        else:
                            # Fallback: take first channel
                            prim_map = latest_aff.squeeze()

                        # Normalize prim_map to 0-255 uint8 using absolute scaling (0.0 to 1.0)
                        # Use fixed range for absolute scaling instead of relative (min-max) normalization
                        prim_norm = np.clip(prim_map, 0.0, 1.0)  # Assume affordance values are in [0, 1]
                        prim_uint8 = (prim_norm * 255).astype(np.uint8)

                        # Create heatmap (BGR)
                        heatmap = cv2.applyColorMap(prim_uint8, cv2.COLORMAP_JET)

                        # Choose base image to overlay (prefer regular camera, else qysea)
                        base_img = None
                        if 'camera' in observations and observations['camera'] is not None and observations['camera'].shape[0] > 0:
                            base_frame = observations['camera'][-1]
                            base_img = tensor_to_display_image(base_frame)
                        elif 'qysea_camera' in observations and observations['qysea_camera'] is not None and observations['qysea_camera'].shape[0] > 0:
                            base_frame = observations['qysea_camera'][-1]
                            base_img = tensor_to_display_image(base_frame)

                        if base_img is not None and base_img.shape[:2] != heatmap.shape[:2]:
                            heatmap = cv2.resize(heatmap, (base_img.shape[1], base_img.shape[0]), interpolation=cv2.INTER_LINEAR)

                        if base_img is not None:
                            # Blend heatmap (70%) with base image (30%) — both are BGR uint8
                            alpha = 0.7
                            affordance_overlay = cv2.addWeighted(heatmap, alpha, base_img, (1 - alpha), 0)
                        else:
                            affordance_overlay = heatmap

                        # Add to main display grid
                        affordance_img = add_text_overlay(affordance_overlay, f"Affordance (prim 1)", inference_time, step_count, rov_status, current_action, recording, current_episode)
                        display_imgs.append(affordance_img)
                        
                        # Also show in separate window - display side by side: raw heatmap, overlay, and base image
                        # Resize all to same height for side-by-side display
                        display_height = 480
                        aspect_ratio = heatmap.shape[1] / heatmap.shape[0]
                        display_width = int(display_height * aspect_ratio)
                        
                        heatmap_resized = cv2.resize(heatmap, (display_width, display_height))
                        overlay_resized = cv2.resize(affordance_overlay, (display_width, display_height))
                        
                        # Create side-by-side comparison
                        if base_img is not None:
                            base_resized = cv2.resize(base_img, (display_width, display_height))
                            comparison = np.hstack([base_resized, heatmap_resized, overlay_resized])
                            # Add labels
                            cv2.putText(comparison, 'Camera', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                            cv2.putText(comparison, 'Affordance', (display_width + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                            cv2.putText(comparison, 'Overlay', (display_width * 2 + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                        else:
                            comparison = np.hstack([heatmap_resized, overlay_resized])
                            cv2.putText(comparison, 'Affordance', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                            cv2.putText(comparison, 'Overlay', (display_width + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                        
                        # Show stats on comparison window
                        stats_text = f"Min: {prim_map.min():.3f} Max: {prim_map.max():.3f} Mean: {prim_map.mean():.3f}"
                        cv2.putText(comparison, stats_text, (10, display_height - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                        
                        cv2.imshow('Affordance Visualization', comparison)
                        
                except Exception as e:
                    print(f"Error displaying affordance: {e}")
            
            # If no camera feeds available, create a status display frame
            if len(display_imgs) == 0:
                # Create a black frame to show status info
                status_frame = np.zeros((300, 400, 3), dtype=np.uint8)
                status_frame = add_text_overlay(status_frame, f"Status Display ({mode})", inference_time, step_count, rov_status, current_action, recording, current_episode)
                display_imgs.append(status_frame)
            
            if len(display_imgs) > 0:
                # Ensure all images have the same height before concatenating
                if len(display_imgs) > 1:
                    # Find the maximum height among all images
                    max_height = max(img.shape[0] for img in display_imgs)
                    # Resize all images to have the same height while maintaining aspect ratio
                    resized_imgs = []
                    for img in display_imgs:
                        if img.shape[0] != max_height:
                            # Calculate new width to maintain aspect ratio
                            aspect_ratio = img.shape[1] / img.shape[0]
                            new_width = int(max_height * aspect_ratio)
                            img_resized = cv2.resize(img, (new_width, max_height), interpolation=cv2.INTER_LINEAR)
                            resized_imgs.append(img_resized)
                        else:
                            resized_imgs.append(img)
                    display_imgs = resized_imgs
                
                # Concatenate all camera feeds horizontally
                combined_img = np.hstack(display_imgs)
                
                # Resize for better visibility - increased size for better readability
                display_height = 800
                aspect_ratio = combined_img.shape[1] / combined_img.shape[0]
                display_width = int(display_height * aspect_ratio)
                combined_img_resized = cv2.resize(combined_img, (display_width, display_height))
                
                # Show combined feeds
                cv2.imshow('AquaBot Evaluation - Camera Feeds', combined_img_resized)
                cv2.waitKey(1)  # Essential for window updates
            
            # External Cameras 2x2 Grid Display (only if any external camera is expected by policy)
            ext_cam_names = ['ext_front_left', 'ext_front_right', 'ext_back_left', 'ext_back_right']
            any_ext_cam_expected = any(name in expected_obs for name in ext_cam_names)
            
            if any_ext_cam_expected:
                try:
                    grid_tile_size = (640, 480)
                    def make_tile(frame, label):
                        w, h = grid_tile_size
                        if frame is None:
                            tile = np.zeros((h, w, 3), dtype=np.uint8)
                            cv2.putText(tile, f"{label}: Connecting...", (15, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
                            return tile
                        tile = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
                        overlay = tile.copy()
                        bar_h = 28
                        cv2.rectangle(overlay, (0, 0), (w, bar_h), (0, 0, 0), thickness=-1)
                        tile = cv2.addWeighted(overlay, 0.4, tile, 0.6, 0)
                        cv2.putText(tile, label, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
                        return tile

                    top_left = make_tile(latest_ext_frames.get('ext_back_left'), 'Back Left')
                    top_right = make_tile(latest_ext_frames.get('ext_back_right'), 'Back Right')
                    bottom_left = make_tile(latest_ext_frames.get('ext_front_left'), 'Front Left')
                    bottom_right = make_tile(latest_ext_frames.get('ext_front_right'), 'Front Right')
                    top = np.hstack((top_left, top_right))
                    bottom = np.hstack((bottom_left, bottom_right))
                    external_grid = np.vstack((top, bottom))
                    cv2.imshow('External Cameras', external_grid)
                    cv2.waitKey(1)  # Essential for window updates
                except Exception as grid_e:
                    pass
                
        except Exception as e:
            print(f"Error displaying camera feeds: {e}")


    # Connect to controller subprocess
    controller_conn = None
    try:
        controller_conn = Client((controller_host, controller_port))
        print(f"Connected to controller at {controller_host}:{controller_port}")
    except Exception as e:
        print(f"Error connecting to controller: {e}")
        print("Make sure controller_subprocess_deploy.py is running")
        return

    # Initialize keystroke listener for simple keyboard controls
    stopped = False
    mode = "manual"  # manual or automatic
    
    # Recording state (similar to self_supervise.py)
    recording = False
    current_episode = 0
    episode_data = defaultdict(list)
    episode_timestamps = []
    # Raw timestamped modality buffers for interpolation (following self_supervise.py approach)
    episode_action_data = []      # list of (action_vector, timestamp)
    episode_status_data = []      # list of (status_vector, timestamp)
    episode_depth_data = []       # list of (depth_frame, timestamp)
    episode_mask_data = []        # list of (mask_frame, timestamp)
    
    # Zarr storage configuration
    zarr_path = os.path.join(ROOT_DIR, "data", "depthdp.zarr")
    video_dir = os.path.join(ROOT_DIR, "data", "depthdp_raw")
    
    # Video recording setup
    enable_video_recording = True
    video_writers = {}
    recording_video = False
    video_fps = 30
    video_frame_queues = {}
    video_file_paths = {}
    
    # Data queues for each data type
    data_queues = {
        'camera': Queue(maxsize=0),
        'qysea_camera': Queue(maxsize=0),
        'action': Queue(maxsize=0),
        'status': Queue(maxsize=0),
        'depth': Queue(maxsize=0),
        'depth_cam0': Queue(maxsize=0),
        'mask': Queue(maxsize=0),
        'ext_back_left': Queue(maxsize=0),
        'ext_back_right': Queue(maxsize=0),
        'ext_front_left': Queue(maxsize=0),
        'ext_front_right': Queue(maxsize=0),
    }
    
    # Data collection thread (matches self_supervise.py pattern)
    data_collection_stop = threading.Event()
    
    def data_collection_thread():
        """Process data queues asynchronously (matches self_supervise.py)"""
        while not data_collection_stop.is_set() or any(not q.empty() for q in data_queues.values()):
            try:
                # Process camera data (defines base timeline if available)
                while not data_queues['camera'].empty():
                    frame, timestamp = data_queues['camera'].get()
                    episode_data['camera'].append(frame)
                    episode_timestamps.append(timestamp)
                
                # Process qysea camera data (with timestamp for interpolation)
                # If 'camera' is not expected, use qysea_camera as base timeline
                while not data_queues['qysea_camera'].empty():
                    qysea_frame, timestamp = data_queues['qysea_camera'].get()
                    episode_data['qysea_camera'].append((qysea_frame, timestamp))
                    # Use as base timeline if camera not in expected_obs
                    if 'camera' not in expected_obs and 'qysea_camera' in expected_obs:
                        episode_timestamps.append(timestamp)
                
                # Process external camera data (with timestamps)
                for key in ['ext_back_left', 'ext_back_right', 'ext_front_left', 'ext_front_right']:
                    q = data_queues.get(key)
                    if q is None:
                        continue
                    while not q.empty():
                        frame, timestamp = q.get()
                        episode_data[key].append((frame, timestamp))
                
                # Process depth data (with timestamp for interpolation)
                while not data_queues['depth'].empty():
                    depth, timestamp = data_queues['depth'].get()
                    episode_depth_data.append((depth, timestamp))
                    # Use as base timeline if no RGB cameras in expected_obs
                    if 'camera' not in expected_obs and 'qysea_camera' not in expected_obs and 'depth' in expected_obs:
                        episode_timestamps.append(timestamp)
                
                # Process depth_cam0 data (with timestamp for interpolation)
                while not data_queues['depth_cam0'].empty():
                    depth_cam0, timestamp = data_queues['depth_cam0'].get()
                    # Store depth_cam0 similar to depth
                    if 'depth_cam0' not in episode_data:
                        episode_data['depth_cam0'] = []
                    episode_data['depth_cam0'].append((depth_cam0, timestamp))
                    # Use as base timeline if no other sources available
                    if ('camera' not in expected_obs and 'qysea_camera' not in expected_obs 
                        and 'depth' not in expected_obs and 'depth_cam0' in expected_obs):
                        episode_timestamps.append(timestamp)
                
                # Process action data (with timestamp for interpolation)
                while not data_queues['action'].empty():
                    action, timestamp = data_queues['action'].get()
                    episode_action_data.append((action, timestamp))
                
                # Process status data (with timestamp for interpolation)
                while not data_queues['status'].empty():
                    status, timestamp = data_queues['status'].get()
                    episode_status_data.append((status, timestamp))
                
                # Process mask data (with timestamp for interpolation)
                while not data_queues['mask'].empty():
                    mask, timestamp = data_queues['mask'].get()
                    episode_mask_data.append((mask, timestamp))
                    # Use as base timeline if no other sources available
                    if ('camera' not in expected_obs and 'qysea_camera' not in expected_obs 
                        and 'depth' not in expected_obs and 'depth_cam0' not in expected_obs 
                        and 'mask' in expected_obs):
                        episode_timestamps.append(timestamp)
                
                time.sleep(0.01)  # Small sleep to avoid busy-waiting
            except Exception as e:
                print(f"Error in data collection thread: {e}")
                time.sleep(0.1)
    
    # Start data collection thread
    data_collection_thread_obj = threading.Thread(target=data_collection_thread, daemon=True)
    data_collection_thread_obj.start()
    print("Data collection thread started")
    
    # Initialize zarr storage
    def initialize_zarr():
        """Initialize or load existing zarr storage (align structure with self_supervise.py).
        Differences fixed:
          - Use data/<modality> layout with HWC uint8 for images instead of CHW float32.
          - Store timestamps as data/timestamps (plural) for compatibility.
          - Store episode_ends in meta group (meta/episode_ends) rather than data group.
          - Backward-compatibility: migrate older field names if present.
        """
        if os.path.exists(zarr_path):
            print(f"Loading existing zarr at {zarr_path}")
            try:
                root = zarr.open(zarr_path, mode='a')
            except Exception as e:
                print(f"Existing path not a zarr store, recreating: {e}")
                root = zarr.open(zarr_path, mode='w')
                root.create_group('data')
                root.create_group('meta')
            # Migrate older zarr layouts when required keys are missing.
            try:
                # Move data/episode_ends -> meta/episode_ends
                if 'data' in root and 'episode_ends' in root['data'] and 'meta' in root and 'episode_ends' not in root['meta']:
                    print("Migrating legacy data/episode_ends to meta/episode_ends")
                    legacy = root['data']['episode_ends'][:]
                    root['meta']['episode_ends'] = zarr.array(legacy, dtype=legacy.dtype)
                    del root['data']['episode_ends']
                # Rename data/timestamp -> data/timestamps
                if 'data' in root and 'timestamp' in root['data'] and 'timestamps' not in root['data']:
                    print("Renaming legacy data/timestamp to data/timestamps")
                    legacy_ts = root['data']['timestamp'][:]
                    root['data']['timestamps'] = zarr.array(legacy_ts, dtype=legacy_ts.dtype)
                    del root['data']['timestamp']
            except Exception as e:
                print(f"Warning during zarr migration: {e}")
            # Determine current episode count from meta/episode_ends
            # Ensure required groups exist in partially initialized stores.
            if 'data' not in root:
                print("Creating missing 'data' group in existing store")
                root.create_group('data')
            if 'meta' not in root:
                print("Creating missing 'meta' group in existing store")
                root.create_group('meta')
            if 'meta' in root and 'episode_ends' in root['meta']:
                current_episode = len(root['meta']['episode_ends'])
                print(f"Resuming from episode {current_episode}")
            else:
                current_episode = 0
            
            # Create missing metadata arrays if they don't exist (backward compatibility)
            from numcodecs import Blosc
            data_compressor = Blosc(cname='zstd', clevel=5, shuffle=Blosc.SHUFFLE)
            
            if 'meta/grasp_success' not in root:
                num_episodes = len(root['meta/episode_ends']) if 'meta/episode_ends' in root else 0
                root['meta/grasp_success'] = zarr.zeros((num_episodes,), dtype=np.bool_, 
                                                       chunks=(1,), compressor=data_compressor)
                print(f"Created grasp_success metadata array with {num_episodes} episodes")
            
            if 'meta/episode_type' not in root:
                num_episodes = len(root['meta/episode_ends']) if 'meta/episode_ends' in root else 0
                root['meta/episode_type'] = zarr.zeros((num_episodes,), dtype='|S32',
                                                       chunks=(1,), compressor=data_compressor)
                print(f"Created episode_type metadata array with {num_episodes} episodes")
            
            if 'meta/episode_attempt' not in root:
                num_episodes = len(root['meta/episode_ends']) if 'meta/episode_ends' in root else 0
                root['meta/episode_attempt'] = zarr.zeros((num_episodes,), dtype=np.int32,
                                                         chunks=(1,), compressor=data_compressor)
                print(f"Created episode_attempt metadata array with {num_episodes} episodes")
            
            return root, current_episode
        print(f"Creating new zarr at {zarr_path}")
        os.makedirs(os.path.dirname(zarr_path), exist_ok=True)
        root = zarr.open(zarr_path, mode='w')
        data_group = root.create_group('data')
        meta_group = root.create_group('meta')
        
        # Set up compressors to match self_supervise.py storage settings.
        from numcodecs import Blosc
        
        # Use Blosc with lz4 for both image and non-image arrays.
        image_compressor = Blosc(cname='lz4', clevel=5, shuffle=Blosc.SHUFFLE)
        data_compressor = Blosc(cname='lz4', clevel=5, shuffle=Blosc.SHUFFLE)
        print("✅ Using Blosc lz4 compression ")
        
        # Image resolution (fixed 224x224 in eval node)
        H, W = 224, 224
        
        # Create image datasets with Blosc compression .
        # Only create datasets that are in expected_obs
        if 'camera' in expected_obs:
            data_group.create_dataset('camera', shape=(0, H, W, 3), dtype=np.uint8, 
                                     chunks=(1, H, W, 3), compressor=image_compressor)
        if 'qysea_camera' in expected_obs:
            data_group.create_dataset('qysea_camera', shape=(0, H, W, 3), dtype=np.uint8,
                                     chunks=(1, H, W, 3), compressor=image_compressor)
        
        # External cameras datasets 
        for ext_key in ['ext_back_left', 'ext_back_right', 'ext_front_left', 'ext_front_right']:
            if ext_key in expected_obs:
                data_group.create_dataset(ext_key, shape=(0, H, W, 3), dtype=np.uint8,
                                        chunks=(1, H, W, 3), compressor=image_compressor)
        
        # Depth: single-channel float32 
        if 'depth' in expected_obs:
            data_group.create_dataset('depth', shape=(0, H, W), dtype=np.float32,
                                    chunks=(1, H, W), compressor=data_compressor)
        
        # Depth_cam0: single-channel float32 (same as depth but for camera0)
        if 'depth_cam0' in expected_obs:
            data_group.create_dataset('depth_cam0', shape=(0, H, W), dtype=np.float32,
                                    chunks=(1, H, W), compressor=data_compressor)
        
        # Mask: single-channel boolean 
        if 'mask' in expected_obs:
            data_group.create_dataset('mask', shape=(0, H, W), dtype=np.bool_,
                                    chunks=(1000, H, W), compressor=data_compressor)
        
        # Action, status, and timestamps use single-frame chunks.
        data_group.create_dataset('action', shape=(0, 14), dtype=np.float32, 
                                 chunks=(1, 14), compressor=data_compressor)
        if 'status' in expected_obs:
            data_group.create_dataset('status', shape=(0, 3), dtype=np.float32,
                                     chunks=(1, 3), compressor=data_compressor)
        data_group.create_dataset('timestamps', shape=(0,), dtype=np.float64,
                                 chunks=(1,), compressor=data_compressor)
        
        # Meta arrays 
        meta_group.create_dataset('episode_ends', shape=(0,), dtype=np.int64,
                                 chunks=(1,), compressor=data_compressor)
        meta_group.create_dataset('grasp_success', shape=(0,), dtype=np.bool_,
                                 chunks=(1,), compressor=data_compressor)
        meta_group.create_dataset('episode_type', shape=(0,), dtype='|S32',
                                 chunks=(1,), compressor=data_compressor)
        meta_group.create_dataset('episode_attempt', shape=(0,), dtype=np.int32,
                                 chunks=(1,), compressor=data_compressor)
        
        print("Zarr storage initialized successfully ")
        return root, 0
    
    # Initialize zarr
    zarr_root, current_episode = initialize_zarr()
    
    def start_recording():
        """Start recording episode data (similar to self_supervise.py)"""
        nonlocal recording, episode_data, episode_timestamps, recording_video
        
        if recording:
            print("Already recording!")
            return
        
        print(f"Starting recording for episode {current_episode}")
        
        # Clear data structures BEFORE starting recording
        episode_data.clear()
        episode_timestamps.clear()
        episode_action_data.clear()
        episode_status_data.clear()
        episode_depth_data.clear()
        episode_mask_data.clear()
        
        # Clear all queues (important to avoid stale data from before recording started)
        for queue in data_queues.values():
            while not queue.empty():
                try:
                    queue.get_nowait()
                except:
                    break
        
        # Now start recording (ensures clean start)
        recording = True
        
        # Start video recording
        if enable_video_recording:
            start_video_recording()
    
    def stop_recording():
        """Stop recording and save episode data (similar to self_supervise.py)"""
        nonlocal recording, current_episode, recording_video
        
        if not recording:
            print("Not recording!")
            return
        
        print(f"Stopping recording for episode {current_episode}")
        recording = False
        
        # Critical: Wait for data collection thread to process all queued data before saving
        # This ensures all data from queues is moved to episode_data lists
        print("Waiting for data queues to drain...")
        max_wait_time = 5.0  # Maximum 5 seconds to wait
        start_wait = time.time()
        while any(not q.empty() for q in data_queues.values()):
            time.sleep(0.05)  # Check every 50ms
            if time.time() - start_wait > max_wait_time:
                print("Warning: Queue drain timeout - some data may be lost")
                break
        
        # Give the data collection thread one more cycle to finish processing
        time.sleep(0.1)
        
        print(f"Queue drain complete. Data sizes: camera={len(episode_data['camera'])}, "
              f"action={len(episode_action_data)}, status={len(episode_status_data)}, "
              f"depth={len(episode_depth_data)}, mask={len(episode_mask_data)}")
        
        # Stop video recording
        if recording_video:
            stop_video_recording()
        
        # Save episode to zarr
        save_episode_to_zarr()
        
        # Increment episode counter
        current_episode += 1
    
    def start_video_recording():
        """Start raw video recording (similar to self_supervise.py)"""
        nonlocal recording_video, video_writers, video_frame_queues, video_file_paths
        
        if recording_video:
            print("Video recording already active")
            return
        
        print("Starting video recording (timestamp-buffered)...")
        os.makedirs(video_dir, exist_ok=True)

        # Define all potential camera streams we support. We now defer writer creation
        # until stop_video_recording so we can compute an accurate FPS from timestamps
        # and optionally perform uniform time-based sampling (mirrors self_supervise.py logic).
        camera_names = [
            'camera', 'qysea_camera', 'depth', 'depth_cam0', 'mask',
            'ext_front_left', 'ext_front_right', 'ext_back_left', 'ext_back_right'
        ]

        for cam_name in camera_names:
            if cam_name in expected_obs or cam_name in ['camera', 'qysea_camera']:
                # Use 1-indexed episode numbering to match zarr episodes
                video_path = os.path.join(video_dir, f"episode_{current_episode + 1:06d}_{cam_name}.mp4")
                video_file_paths[cam_name] = video_path
                # Store (timestamp, frame) tuples; writing happens at stop.
                video_frame_queues[cam_name] = []
        # Writers dict kept for API parity; will be populated on stop.
        video_writers.clear()
        recording_video = True
        print(f"Video recording started for episode {current_episode} (frames buffered; encoding on stop)")
    
    def stop_video_recording():
        """Stop video recording and save files (similar to self_supervise.py)"""
        nonlocal recording_video, video_writers, video_frame_queues
        
        if not recording_video:
            return
        
        print("Stopping video recording... (encoding buffered frames)")

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')

        for cam_name, frames in video_frame_queues.items():
            if not frames:
                print(f"  {cam_name}: No frames captured; skipping file")
                continue
            try:
                # Sort by timestamp to guarantee chronological order
                frames.sort(key=lambda x: x[0])
                start_ts = frames[0][0]
                end_ts = frames[-1][0]
                duration = max(0.0, end_ts - start_ts)
                n_frames = len(frames)
                # Compute actual capture fps; fallback to configured video_fps if higher
                actual_fps = video_fps if duration <= 0 else n_frames / duration
                # Avoid extreme fps values
                if actual_fps < 1.0:
                    print(f"  {cam_name}: Actual FPS ({actual_fps:.2f}) < 1.0; clamping to 1.0")
                    actual_fps = 1.0
                # If capture was faster than target, keep target for consistent playback
                if actual_fps > video_fps * 1.2:
                    # Excessively high (likely timestamp issue); cap it
                    print(f"  {cam_name}: Actual FPS ({actual_fps:.2f}) unusually high; capping to {video_fps}")
                    actual_fps = video_fps

                # Determine resolution from first frame
                first_frame = frames[0][1]
                h, w = first_frame.shape[:2]
                writer = cv2.VideoWriter(video_file_paths[cam_name], fourcc, actual_fps, (w, h))
                if not writer.isOpened():
                    print(f"  {cam_name}: Failed to open writer; skipping")
                    continue

                # Decide whether to resample to target video_fps for smoother playback
                # If actual_fps significantly lower than video_fps, we keep actual_fps so time duration is correct.
                # Encode frames in chronological order.
                for _ts, frame in frames:
                    # Ensure frame size matches (w,h)
                    if frame.shape[:2] != (h, w):
                        frame = cv2.resize(frame, (w, h))
                    writer.write(frame)
                writer.release()
                print(
                    f"  {cam_name}: Encoded {n_frames} frames over {duration:.2f}s at {actual_fps:.2f} FPS -> {os.path.basename(video_file_paths[cam_name])}"
                )
                # Note: If playback still appears too fast, you can resample to a fixed
                # target FPS (for example, 30) by generating uniform timestamps and
                # selecting nearest frames. The current implementation preserves true timing.
            except Exception as e:
                print(f"  {cam_name}: Error during encoding: {e}")

        # Clear state after encoding
        video_writers.clear()
        video_frame_queues.clear()
        video_file_paths.clear()
        recording_video = False
        print("Video recording stopped (real-time duration preserved)")
    
    def record_video_frame(cam_name, frame, timestamp):
        """Record a video frame (similar to self_supervise.py)"""
        if not recording_video or cam_name not in video_frame_queues:
            return
        
        try:
            # Convert frame to BGR if needed (depth/mask may be single channel)
            if frame.ndim == 2:
                frame_bgr = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
            elif frame.shape[-1] == 3:
                frame_bgr = frame
            else:
                frame_bgr = frame

            # Store without writing; encoding deferred to stop_video_recording
            video_frame_queues[cam_name].append((timestamp, frame_bgr))
        except Exception as e:
            print(f"Error recording video frame for {cam_name}: {e}")
    
    def save_episode_to_zarr():
        """Save episode data to zarr storage (matches self_supervise.py structure exactly).
        Uses the first available modality as base timeline in this priority:
        camera > qysea_camera > depth > depth_cam0 > mask
        All other modalities are interpolated to the base timeline timestamps.
        """
        if len(episode_timestamps) == 0:
            print("No timestamped frames collected – skipping episode save")
            return
        
        # Determine the base timeline modality
        timeline_source = None
        if 'camera' in expected_obs and len(episode_data.get('camera', [])) > 0:
            timeline_source = 'camera'
        elif 'qysea_camera' in expected_obs and len(episode_data.get('qysea_camera', [])) > 0:
            timeline_source = 'qysea_camera'
        elif 'depth' in expected_obs and len(episode_depth_data) > 0:
            timeline_source = 'depth'
        elif 'depth_cam0' in expected_obs and len(episode_data.get('depth_cam0', [])) > 0:
            timeline_source = 'depth_cam0'
        elif 'mask' in expected_obs and len(episode_mask_data) > 0:
            timeline_source = 'mask'
        
        if timeline_source is None:
            print("No timeline source available – skipping episode save")
            return
        
        print(f"Saving episode {current_episode} with {len(episode_timestamps)} frames (timeline: {timeline_source})...")
        
        try:
            # Get current zarr size from any existing dataset
            # Priority: action and timestamps are always present, so use them first
            current_size = 0
            for key in ['action', 'timestamps', 'depth', 'depth_cam0', 'mask', 'camera', 'qysea_camera']:
                try:
                    if f'data/{key}' in zarr_root:
                        current_size = int(zarr_root[f'data/{key}'].shape[0])
                        break
                except Exception:
                    continue
            
            # Get timestamps array
            episode_timestamps_arr = np.array(episode_timestamps, dtype=np.float64)
            
            # Interpolation helper (matches self_supervise.py exactly)
            def _interpolate_to_timestamps(data_with_ts, target_ts, dim):
                """Interpolate (value, timestamp) samples to target camera timestamps."""
                if len(data_with_ts) == 0:
                    return np.zeros((len(target_ts), dim), dtype=np.float32)
                # Extract timestamps and values
                timestamps = np.array([ts for _, ts in data_with_ts], dtype=np.float64)
                values = np.stack([val for val, _ in data_with_ts]).astype(np.float32)
                # Interpolate each dimension
                result = np.zeros((len(target_ts), dim), dtype=np.float32)
                for j in range(dim):
                    result[:, j] = np.interp(target_ts, timestamps, values[:, j])
                return result
            
            # Interpolation for image modalities (nearest frame)
            def _interpolate_images_to_timestamps(data_with_ts, target_ts):
                """Interpolate (frame, timestamp) samples to target timestamps using nearest frame."""
                if len(data_with_ts) == 0:
                    return []
                timestamps = np.array([ts for _, ts in data_with_ts], dtype=np.float64)
                frames = [frame for frame, _ in data_with_ts]
                result = []
                for target_t in target_ts:
                    # Find nearest frame by timestamp
                    idx = np.argmin(np.abs(timestamps - target_t))
                    result.append(frames[idx])
                return result
            
            # Interpolate action data to camera timestamps
            episode_actions = _interpolate_to_timestamps(episode_action_data, episode_timestamps_arr, 14)
            
            # Interpolate status data to camera timestamps
            episode_statuses = _interpolate_to_timestamps(episode_status_data, episode_timestamps_arr, 3)
            
            # Interpolate depth data to camera timestamps (nearest frame)
            episode_depths = _interpolate_images_to_timestamps(episode_depth_data, episode_timestamps_arr)
            
            # Interpolate depth_cam0 data to camera timestamps (nearest frame)
            episode_depth_cam0s = _interpolate_images_to_timestamps(
                episode_data.get('depth_cam0', []), episode_timestamps_arr
            )
            
            # Interpolate mask data to camera timestamps (nearest frame)
            episode_masks = _interpolate_images_to_timestamps(episode_mask_data, episode_timestamps_arr)
            
            # Interpolate other camera modalities to camera timestamps (nearest frame)
            episode_qysea_cameras = _interpolate_images_to_timestamps(
                episode_data.get('qysea_camera', []), episode_timestamps_arr
            )
            episode_external_cameras = {
                'ext_back_left': _interpolate_images_to_timestamps(
                    episode_data.get('ext_back_left', []), episode_timestamps_arr
                ),
                'ext_back_right': _interpolate_images_to_timestamps(
                    episode_data.get('ext_back_right', []), episode_timestamps_arr
                ),
                'ext_front_left': _interpolate_images_to_timestamps(
                    episode_data.get('ext_front_left', []), episode_timestamps_arr
                ),
                'ext_front_right': _interpolate_images_to_timestamps(
                    episode_data.get('ext_front_right', []), episode_timestamps_arr
                ),
            }
            
            # Calculate new size
            new_size = current_size + len(episode_timestamps_arr)
            
            # Resize and save all datasets (match self_supervise.py structure)
            # Important: All datasets must be kept in sync, even if no data for this episode
            # Save camera data if available, or pad with zeros if dataset exists but no data this episode
            if 'data/camera' in zarr_root:
                zarr_root['data/camera'].resize(new_size, 224, 224, 3)
                if len(episode_data.get('camera', [])) > 0:
                    episode_cameras = np.array(episode_data['camera'], dtype=np.uint8)
                    zarr_root['data/camera'][current_size:new_size] = episode_cameras
                else:
                    # Pad with zeros to keep in sync
                    zarr_root['data/camera'][current_size:new_size] = np.zeros((len(episode_timestamps_arr), 224, 224, 3), dtype=np.uint8)
            
            zarr_root['data/action'].resize(new_size, 14)
            zarr_root['data/action'][current_size:new_size] = episode_actions
            
            if 'data/status' in zarr_root:
                zarr_root['data/status'].resize(new_size, 3)
                zarr_root['data/status'][current_size:new_size] = episode_statuses
            
            zarr_root['data/timestamps'].resize(new_size)
            zarr_root['data/timestamps'][current_size:new_size] = episode_timestamps_arr
            
            # Save optional modalities - keep all datasets in sync
            if 'data/qysea_camera' in zarr_root:
                zarr_root['data/qysea_camera'].resize(new_size, 224, 224, 3)
                if len(episode_qysea_cameras) > 0:
                    zarr_root['data/qysea_camera'][current_size:new_size] = np.array(episode_qysea_cameras, dtype=np.uint8)
                else:
                    zarr_root['data/qysea_camera'][current_size:new_size] = np.zeros((len(episode_timestamps_arr), 224, 224, 3), dtype=np.uint8)
            
            if 'data/depth' in zarr_root:
                zarr_root['data/depth'].resize(new_size, 224, 224)
                if len(episode_depths) > 0:
                    zarr_root['data/depth'][current_size:new_size] = np.array(episode_depths, dtype=np.float32)
                else:
                    zarr_root['data/depth'][current_size:new_size] = np.zeros((len(episode_timestamps_arr), 224, 224), dtype=np.float32)
            
            if 'data/depth_cam0' in zarr_root:
                zarr_root['data/depth_cam0'].resize(new_size, 224, 224)
                if len(episode_depth_cam0s) > 0:
                    zarr_root['data/depth_cam0'][current_size:new_size] = np.array(episode_depth_cam0s, dtype=np.float32)
                else:
                    zarr_root['data/depth_cam0'][current_size:new_size] = np.zeros((len(episode_timestamps_arr), 224, 224), dtype=np.float32)
            
            if 'data/mask' in zarr_root:
                zarr_root['data/mask'].resize(new_size, 224, 224)
                if len(episode_masks) > 0:
                    zarr_root['data/mask'][current_size:new_size] = np.array(episode_masks, dtype=bool)
                else:
                    zarr_root['data/mask'][current_size:new_size] = np.zeros((len(episode_timestamps_arr), 224, 224), dtype=bool)
            
            # Save external cameras - keep in sync if they exist
            for ext_name in ['ext_back_left', 'ext_back_right', 'ext_front_left', 'ext_front_right']:
                z_key = f'data/{ext_name}'
                if z_key in zarr_root:
                    ext_data = episode_external_cameras.get(ext_name, [])
                    zarr_root[z_key].resize(new_size, 224, 224, 3)
                    if len(ext_data) > 0:
                        zarr_root[z_key][current_size:new_size] = np.array(ext_data, dtype=np.uint8)
                    else:
                        zarr_root[z_key][current_size:new_size] = np.zeros((len(episode_timestamps_arr), 224, 224, 3), dtype=np.uint8)
            
            # Update episode_ends
            episode_ends = zarr_root['meta/episode_ends']
            episode_ends.resize(episode_ends.shape[0] + 1)
            episode_ends[-1] = new_size
            
            # Update metadata arrays 
            # For eval_node, we don't have grasp detection, so default to False
            grasp_success = zarr_root['meta/grasp_success']
            grasp_success.resize(grasp_success.shape[0] + 1)
            grasp_success[-1] = False  # eval_node doesn't track grasp success
            
            # Episode type: 'demo' for policy deployment episodes
            episode_type = zarr_root['meta/episode_type']
            episode_type.resize(episode_type.shape[0] + 1)
            episode_type[-1] = b'demo'  # All eval_node episodes are 'demo' type
            
            # Episode attempt: always 0 for eval_node (no regrasping)
            episode_attempt = zarr_root['meta/episode_attempt']
            episode_attempt.resize(episode_attempt.shape[0] + 1)
            episode_attempt[-1] = 0
            
            print(f"Episode {current_episode} saved successfully. Total samples: {new_size}")
            
        except Exception as e:
            print(f"Error saving episode to zarr: {e}")
            import traceback
            traceback.print_exc()
    
    def on_key_press(key):
        nonlocal stopped, mode, controller_conn, sam_trigger_random, recording
        try:
            if hasattr(key, 'char') and key.char:
                if key.char == 'q':
                    print("Quit requested")
                    stopped = True
                    return False
                elif key.char == 'm':
                    # Stop recording when switching to manual mode
                    if recording:
                        stop_recording()
                    
                    mode = "manual"
                    print("Switched to MANUAL mode")
                    # Clear action buffers when switching to manual mode
                    with action_buffer_lock:
                        action_buffer.clear()
                        pending_action_buffer.clear()
                    # Reset inference state
                    inference_in_progress.clear()
                    new_inference_ready.clear()
                    print("Cleared action buffers for fresh start")
                    if controller_conn:
                        controller_conn.send('set_mode_manual')
                        try:
                            ack = controller_conn.recv()
                            print(f"Controller acknowledged: {ack}")
                        except:
                            pass
                elif key.char == 'a':
                    mode = "automatic"
                    print("Switched to AUTOMATIC mode (Policy control)")
                    # Reset action execution state for fresh start
                    nonlocal actions_executed, inference_trigger_time
                    actions_executed = 0
                    inference_trigger_time = None
                    print("Reset action execution state for fresh start")
                    
                    # Start recording when switching to automatic mode
                    if not recording:
                        start_recording()
                    
                    if controller_conn:
                        controller_conn.send('set_mode_automatic')
                        try:
                            ack = controller_conn.recv()
                            print(f"Controller acknowledged: {ack}")
                        except:
                            pass
                elif key.char == 'c':
                    # Manual start recording
                    if not recording:
                        start_recording()
                    else:
                        print("Already recording!")
                elif key.char == 's':
                    # Manual stop recording
                    if recording:
                        stop_recording()
                    else:
                        print("Not recording!")
                elif key.char == 't':
                    # Trigger SAM2 random selection on next mask update
                    if sam_tracker is not None:
                        sam_trigger_random = True
                        print("[SAM2] Will randomly select an object on next frame")
                    else:
                        print("[SAM2] Tracker not available; cannot select object")
        except AttributeError:
            pass

    # Start keyboard listener in a separate thread
    from pynput import keyboard
    keyboard_listener = keyboard.Listener(on_press=on_key_press)
    keyboard_listener.start()

    print("\nControls:")
    print("  'm' - Manual mode (Xbox controller)")
    print("  'a' - Automatic mode (Policy control + auto-start recording)")
    print("  'c' - Start recording manually")
    print("  's' - Stop recording manually")
    print("  't' - Trigger SAM2 object selection")
    print("  'q' - Quit")
    print("\nStarting in MANUAL mode...")
    print(f"Recording will be saved to: {zarr_path}")
    print(f"Raw videos will be saved to: {video_dir}")

    # Data buffers for multi-modal observations
    obs_buffers = {
        'camera': [],
        'qysea_camera': [],
        'depth': [],
        'depth_cam0': [],
        'status': [],
        'mask': [],
        'ext_front_left': [],
        'ext_front_right': [],
        'ext_back_left': [],
        'ext_back_right': [],
    }
    
    # Add thread-safe camera access and observation caching
    camera_lock = threading.Lock()
    cached_observations = {}
    last_observation_time = 0
    
    # Required horizon lengths from config with fallbacks
    img_horizon = getattr(cfg.task, 'img_obs_horizon', 2)  # Default to 2 if missing
    low_dim_horizon = getattr(cfg.task, 'low_dim_obs_horizon', 2)  # Default to 2 if missing
    print(f"Image horizon: {img_horizon}, Low-dim horizon: {low_dim_horizon}")
    
    # Create observation shape metadata if not already set
    if not hasattr(cfg.task, 'shape_meta') or not hasattr(cfg.task.shape_meta, 'obs'):
        print("Warning: No observation shape metadata found in checkpoint config")
        print("Using fallback observation shapes for aquabot")
        expected_obs = ['camera', 'qysea_camera', 'depth', 'status']
        # Create minimal observation shape metadata for aquabot
        obs_shape_meta = OmegaConf.create({
            'camera': {
                'shape': [3, 224, 224],
                'horizon': img_horizon,
                'type': 'rgb'
            },
            'qysea_camera': {
                'shape': [3, 224, 224], 
                'horizon': img_horizon,
                'type': 'rgb'
            },
            # Depth should be single-channel (CHW) and treated as image-like input
            # Keep affordance data in training schema shape: [1, 224, 224], type "rgb".
            'status': {
                'shape': [3],
                'horizon': low_dim_horizon,
                'type': 'low_dim'
            },
            'mask': {
                'shape': [1, 224, 224],
                'horizon': img_horizon,
                'type': 'rgb'
            },
            'depth': {
                'shape': [1, 224, 224],
                'horizon': img_horizon,
                'type': 'rgb'
            },
            'depth_cam0': {
                'shape': [1, 224, 224],
                'horizon': img_horizon,
                'type': 'rgb'
            },
            'ext_front_left': {
                'shape': [3, 224, 224],
                'horizon': img_horizon,
                'type': 'rgb'
            },
            'ext_front_right': {
                'shape': [3, 224, 224],
                'horizon': img_horizon,
                'type': 'rgb'
            },
            'ext_back_left': {
                'shape': [3, 224, 224],
                'horizon': img_horizon,
                'type': 'rgb'
            },
            'ext_back_right': {
                'shape': [3, 224, 224],
                'horizon': img_horizon,
                'type': 'rgb'
            }
        })
        print(f"Using fallback observations: {list(obs_shape_meta.keys())}")
    
    def capture_frame(device_name, device):
        """Capture frame from camera device - following deploy.py pattern with thread safety"""
        nonlocal latest_qysea_rgb, latest_camera_bgr, latest_camera_rgb, latest_raw_depth_map, latest_raw_depth_cam0_map, last_depth_compute_ts, last_depth_cam0_compute_ts, depth_min_interval
        with camera_lock:  # Ensure thread-safe camera access
            if device_name == 'qysea_camera' and qy_cam_media_stream_manage is not None:
                try:
                    result = qy_cam_media_stream_manage.get_frame()
                    
                    if isinstance(result, tuple) and len(result) == 2:
                        ret_qysea, frame_qysea = result
                        if ret_qysea and frame_qysea is not None:
                            # QYSEA returns RGB, convert to BGR for processing
                            latest_qysea_rgb = frame_qysea.copy()
                            frame_bgr = cv2.cvtColor(frame_qysea, cv2.COLOR_RGB2BGR)
                            # Preprocess with GPU acceleration
                            processed_tensor = preprocess_image(frame_bgr, device=torch_device)
                            return processed_tensor.cpu().numpy()  # Convert back to numpy for storage
                    elif result is not None:
                        # Handle case where get_frame() returns frame directly
                        frame_qysea = result
                        latest_qysea_rgb = frame_qysea.copy()
                        frame_bgr = cv2.cvtColor(frame_qysea, cv2.COLOR_RGB2BGR)
                        processed_tensor = preprocess_image(frame_bgr, device=torch_device)
                        return processed_tensor.cpu().numpy()  # Convert back to numpy for storage
                    else:
                        return None
                except Exception as e:
                    return None
            elif device_name == 'depth' and depth_estimator is not None:
                try:
                    now = time.time()

                    # Helper function for anchor-based normalization (matches data.py exactly)
                    def apply_anchor_normalization(depth_map):
                        """Apply anchor-based depth normalization matching data.py training pipeline."""
                        # Resize to 224x224 first
                        if depth_map.shape[:2] != (224, 224):
                            depth_map = cv2.resize(depth_map, (224, 224), interpolation=cv2.INTER_LINEAR)
                        
                        depth_data = depth_map.astype(np.float32)  # Shape: (H, W)
                        
                        # Anchor bounding box (x, y) coordinates for a region that stays fixed in view
                        # These coordinates match data.py for 'depth' modality
                        anchor_top_left = (78, 196)
                        anchor_bottom_right = (81, 206)
                        anchor_distance_m = 11  # ~11 cm from camera
                        
                        x1, y1 = anchor_top_left
                        x2, y2 = anchor_bottom_right
                        H, W = depth_data.shape[0], depth_data.shape[1]
                        x1 = max(0, min(x1, W - 1))
                        x2 = max(0, min(x2, W - 1))
                        y1 = max(0, min(y1, H - 1))
                        y2 = max(0, min(y2, H - 1))
                        
                        anchor_region = depth_data[y1:y2 + 1, x1:x2 + 1]
                        if anchor_region.size == 0:
                            anchor_mean = 1.0
                        else:
                            anchor_mean = np.nanmean(anchor_region)
                            # Avoid divide-by-zero and NaNs
                            if not np.isfinite(anchor_mean) or anchor_mean < 1e-6:
                                anchor_mean = 1.0
                        
                        # Scale entire frame so anchor region equals known distance
                        scale = anchor_distance_m / anchor_mean
                        depth_anchored = depth_data * scale
                        
                        # Second stage: map anchored values from [0, 14.5] -> [0, 1]
                        min_val = 0.0
                        max_val = 14.5
                        depth_clipped = np.clip(depth_anchored, min_val, max_val)
                        depth_01 = (depth_clipped - min_val) / (max_val - min_val)
                        
                        return depth_01.astype(np.float32)

                    # Throttle depth computation; reuse last result if interval not elapsed
                    if (now - last_depth_compute_ts) < depth_min_interval and latest_raw_depth_map is not None:
                        depth_norm = apply_anchor_normalization(latest_raw_depth_map)
                        # Return (normalized_for_policy, raw_for_storage)
                        return (depth_norm[None, ...], latest_raw_depth_map)

                    # Prefer reusing the latest QYSEA RGB frame if available to avoid double grabs
                    frame_rgb = None
                    if latest_qysea_rgb is not None:
                        frame_rgb = latest_qysea_rgb
                    elif qy_cam_media_stream_manage is not None:
                        result = qy_cam_media_stream_manage.get_frame()
                        if isinstance(result, tuple) and len(result) == 2:
                            ret_qysea, fr = result
                            if ret_qysea and fr is not None:
                                frame_rgb = fr
                        elif result is not None:
                            frame_rgb = result

                    if frame_rgb is None:
                        # No fresh frame — serve last valid depth if available
                        if latest_raw_depth_map is not None:
                            depth_norm = apply_anchor_normalization(latest_raw_depth_map)
                            # Return (normalized_for_policy, raw_for_storage)
                            return (depth_norm[None, ...], latest_raw_depth_map)
                        return None

                    # Compute new depth
                    depth_map = depth_estimator.estimate_depth(frame_rgb)
                    if depth_map is not None:
                        latest_raw_depth_map = depth_map
                        last_depth_compute_ts = now
                        depth_norm = apply_anchor_normalization(depth_map)
                        # Return (normalized_for_policy, raw_for_storage)
                        return (depth_norm[None, ...], depth_map)

                    # If estimation failed, fallback to last valid map
                    if latest_raw_depth_map is not None:
                        depth_norm = apply_anchor_normalization(latest_raw_depth_map)
                        # Return (normalized_for_policy, raw_for_storage)
                        return (depth_norm[None, ...], latest_raw_depth_map)
                    return None
                except Exception as e:
                    # On any error, serve last valid depth if available
                    try:
                        if latest_raw_depth_map is not None:
                            depth_norm = apply_anchor_normalization(latest_raw_depth_map)
                            # Return (normalized_for_policy, raw_for_storage)
                            return (depth_norm[None, ...], latest_raw_depth_map)
                    except Exception:
                        pass
                    return None
            elif device_name == 'depth_cam0' and depth_cam0_estimator is not None:
                try:
                    now = time.time()

                    # Helper function for anchor-based normalization (matches data.py exactly)
                    def apply_anchor_normalization_cam0(depth_map):
                        """Apply anchor-based depth normalization matching data.py training pipeline for depth_cam0."""
                        # Resize to 224x224 first
                        if depth_map.shape[:2] != (224, 224):
                            depth_map = cv2.resize(depth_map, (224, 224), interpolation=cv2.INTER_LINEAR)
                        
                        depth_data = depth_map.astype(np.float32)  # Shape: (H, W)
                        
                        # Anchor bounding box (x, y) coordinates for a region that stays fixed in view
                        # These coordinates match data.py for 'depth_cam0' modality
                        anchor_top_left = (107, 218)
                        anchor_bottom_right = (120, 223)
                        anchor_distance_m = 8  # ~8 cm from camera
                        
                        x1, y1 = anchor_top_left
                        x2, y2 = anchor_bottom_right
                        H, W = depth_data.shape[0], depth_data.shape[1]
                        x1 = max(0, min(x1, W - 1))
                        x2 = max(0, min(x2, W - 1))
                        y1 = max(0, min(y1, H - 1))
                        y2 = max(0, min(y2, H - 1))
                        
                        anchor_region = depth_data[y1:y2 + 1, x1:x2 + 1]
                        if anchor_region.size == 0:
                            anchor_mean = 1.0
                        else:
                            anchor_mean = np.nanmean(anchor_region)
                            # Avoid divide-by-zero and NaNs
                            if not np.isfinite(anchor_mean) or anchor_mean < 1e-6:
                                anchor_mean = 1.0
                        
                        # Scale entire frame so anchor region equals known distance
                        scale = anchor_distance_m / anchor_mean
                        depth_anchored = depth_data * scale
                        
                        # Second stage: map anchored values from [0, 10] -> [0, 1]
                        min_val = 0.0
                        max_val = 10.0
                        depth_clipped = np.clip(depth_anchored, min_val, max_val)
                        depth_01 = (depth_clipped - min_val) / (max_val - min_val)
                        
                        return depth_01.astype(np.float32)

                    # Throttle depth computation; reuse last result if interval not elapsed
                    if (now - last_depth_cam0_compute_ts) < depth_min_interval and latest_raw_depth_cam0_map is not None:
                        depth_norm = apply_anchor_normalization_cam0(latest_raw_depth_cam0_map)
                        # Return (normalized_for_policy, raw_for_storage)
                        return (depth_norm[None, ...], latest_raw_depth_cam0_map)

                    # Use camera0 (latest_camera_bgr) for depth_cam0
                    # Important: Only use cached frame, never read directly to avoid blocking
                    if latest_camera_bgr is None:
                        # No camera frame available — serve last valid depth if available
                        if latest_raw_depth_cam0_map is not None:
                            depth_norm = apply_anchor_normalization_cam0(latest_raw_depth_cam0_map)
                            # Return (normalized_for_policy, raw_for_storage)
                            return (depth_norm[None, ...], latest_raw_depth_cam0_map)
                        return None
                    
                    frame_bgr = latest_camera_bgr

                    # Compute new depth from camera0
                    depth_map = depth_cam0_estimator.estimate_depth(frame_bgr)
                    if depth_map is not None:
                        latest_raw_depth_cam0_map = depth_map
                        last_depth_cam0_compute_ts = now
                        depth_norm = apply_anchor_normalization_cam0(depth_map)
                        # Return (normalized_for_policy, raw_for_storage)
                        return (depth_norm[None, ...], depth_map)

                    # If estimation failed, fallback to last valid map
                    if latest_raw_depth_cam0_map is not None:
                        depth_norm = apply_anchor_normalization_cam0(latest_raw_depth_cam0_map)
                        # Return (normalized_for_policy, raw_for_storage)
                        return (depth_norm[None, ...], latest_raw_depth_cam0_map)
                    return None
                except Exception as e:
                    # On any error, serve last valid depth if available
                    try:
                        if latest_raw_depth_cam0_map is not None:
                            depth_norm = apply_anchor_normalization_cam0(latest_raw_depth_cam0_map)
                            # Return (normalized_for_policy, raw_for_storage)
                            return (depth_norm[None, ...], latest_raw_depth_cam0_map)
                    except Exception:
                        pass
                    return None
            elif device_name == 'camera' and device is not None:
                try:
                    ret, frame = device.read()
                    
                    if ret and frame is not None:
                        latest_camera_bgr = frame.copy()
                        latest_camera_rgb = cv2.cvtColor(latest_camera_bgr, cv2.COLOR_BGR2RGB)
                        processed_tensor = preprocess_image(frame, device=torch_device)
                        return processed_tensor.cpu().numpy()  # Convert back to numpy for storage
                    return None
                except Exception as e:
                    print(f"Error capturing camera frame: {e}")
                    return None
            elif device_name in ext_cam_sources and ext_cam_sources[device_name] is not None:
                # External camera frames provided by worker thread (already BGR raw frame)
                try:
                    frame = latest_ext_frames.get(device_name, None)
                    if frame is not None:
                        processed_tensor = preprocess_image(frame, device=torch_device)
                        return processed_tensor.cpu().numpy()
                    return None
                except Exception as e:
                    print(f"Error processing external frame {device_name}: {e}")
                    return None
            else:
                return None

    def display_rgb_preview_window():
        """Show the latest raw RGB feed in a separate OpenCV window."""
        nonlocal rgb_preview_window_visible

        preview_rgb = None
        preview_label = None
        with camera_lock:
            if latest_camera_rgb is not None:
                preview_rgb = latest_camera_rgb.copy()
                preview_label = "Regular Camera RGB"
            elif latest_qysea_rgb is not None:
                preview_rgb = latest_qysea_rgb.copy()
                preview_label = "QYSEA Camera RGB"

        if preview_rgb is None:
            if rgb_preview_window_visible:
                try:
                    cv2.destroyWindow(rgb_preview_window_name)
                except cv2.error:
                    pass
                rgb_preview_window_visible = False
            return

        # OpenCV expects BGR for display, so convert the cached RGB frame back for visualization only.
        preview_bgr = cv2.cvtColor(preview_rgb, cv2.COLOR_RGB2BGR)
        cv2.putText(preview_bgr, preview_label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 255, 0), 2, cv2.LINE_AA)

        if not rgb_preview_window_visible:
            cv2.namedWindow(rgb_preview_window_name, cv2.WINDOW_NORMAL)
            rgb_preview_window_visible = True

        cv2.imshow(rgb_preview_window_name, preview_bgr)

    # Store latest raw depth for zarr storage (separate from normalized depth for policy)
    latest_raw_depth_for_storage = None
    
    def get_observation_dict(force_update=False):
        """Collect observations for policy inference with caching to prevent race conditions"""
        nonlocal cached_observations, last_observation_time, latest_raw_depth_for_storage
        
        current_time = time.time()
        
        # Use cached observations if they're recent enough (less than 50ms old) and not forcing update
        if not force_update and cached_observations and (current_time - last_observation_time) < 0.05:
            return cached_observations.copy()
        
        obs_dict = {}
        
        # Collect camera observations
        for device_name, device in camera_devices.items():
            if device is not None:
                frame = capture_frame(device_name, device)
                
                if frame is not None:
                    # Depth and depth_cam0 return (normalized, raw) tuple
                    if device_name in ['depth', 'depth_cam0'] and isinstance(frame, tuple):
                        normalized_depth, raw_depth = frame
                        if device_name == 'depth':
                            latest_raw_depth_for_storage = raw_depth  # Store raw for zarr
                        # For depth_cam0, we can store separately if needed in the future
                        obs_buffers[device_name].append(normalized_depth)  # Use normalized for policy
                    else:
                        obs_buffers[device_name].append(frame)
                    
                    # Maintain buffer size based on horizon
                    # Image observations (camera, qysea_camera, depth, depth_cam0) use img_horizon
                    # Status observations use low_dim_horizon
                    if device_name in ['camera', 'qysea_camera', 'depth', 'depth_cam0']:
                        horizon = img_horizon
                    else:
                        horizon = low_dim_horizon
                    if len(obs_buffers[device_name]) > horizon:
                        obs_buffers[device_name] = obs_buffers[device_name][-horizon:]
                    
                    # Create observation tensor when we have enough frames
                    if len(obs_buffers[device_name]) >= horizon:
                        obs_dict[device_name] = np.stack(obs_buffers[device_name][-horizon:])
                    else:
                        # Pad with the last frame if not enough frames
                        frames = obs_buffers[device_name][:]
                        while len(frames) < horizon:
                            frames.insert(0, frames[0] if frames else np.zeros_like(frame))
                        obs_dict[device_name] = np.stack(frames)
                else:
                    print(f"Warning: Failed to capture frame from {device_name}")
        
        # Collect ROV status if needed
        if use_rov_status and status_manage is not None and 'status' in expected_obs:
            try:
                rov_status_data = get_rov_status()
                # Note: Depth is a separate modality and not included in the low-dim status vector.
                status_data = (np.array([
                    float(rov_status_data.get('compass', 0.0)),
                    float(rov_status_data.get('pitch', 0.0)),
                    float(rov_status_data.get('roll', 0.0)),
                ], dtype=np.float32) / 360.0)
                
                obs_buffers['status'].append(status_data)
                
                # Maintain buffer size
                if len(obs_buffers['status']) > low_dim_horizon:
                    obs_buffers['status'] = obs_buffers['status'][-low_dim_horizon:]
                
                # Create status tensor
                if len(obs_buffers['status']) >= low_dim_horizon:
                    obs_dict['status'] = np.stack(obs_buffers['status'][-low_dim_horizon:])
                else:
                    # Pad with the last frame if not enough frames
                    frames = obs_buffers['status'][:]
                    while len(frames) < low_dim_horizon:
                        frames.insert(0, frames[0] if frames else np.zeros(3, dtype=np.float32))
                    obs_dict['status'] = np.stack(frames)
                
            except Exception as e:
                print(f"Error getting ROV status: {e}")
                obs_dict['status'] = np.zeros((low_dim_horizon, 3), dtype=np.float32)
        
        # Add mask observation if enabled
        if use_mask:
            try:
                mask_frame = get_binary_mask_224()
                if mask_frame is not None:
                    # Expand to 1-channel CHW
                    mask_chw = mask_frame[None, ...]  # (1,224,224)
                    obs_buffers['mask'].append(mask_chw)
                    if len(obs_buffers['mask']) > img_horizon:
                        obs_buffers['mask'] = obs_buffers['mask'][-img_horizon:]
                    if len(obs_buffers['mask']) >= img_horizon:
                        obs_dict['mask'] = np.stack(obs_buffers['mask'][-img_horizon:])
                    else:
                        frames = obs_buffers['mask'][:]
                        while len(frames) < img_horizon:
                            frames.insert(0, frames[0] if frames else np.zeros((1,224,224), dtype=np.float32))
                        obs_dict['mask'] = np.stack(frames)
                else:
                    # Ensure placeholder if expected
                    if 'mask' in expected_obs:
                        obs_dict['mask'] = np.zeros((img_horizon, 1, 224, 224), dtype=np.float32)
            except Exception as e:
                print(f"Error updating mask observation: {e}")
                if 'mask' in expected_obs:
                    obs_dict['mask'] = np.zeros((img_horizon, 1, 224, 224), dtype=np.float32)

        # Add external camera observations (they follow rgb spec)
        for ext_name in ['ext_front_left','ext_front_right','ext_back_left','ext_back_right']:
            if ext_name in expected_obs and ext_cam_sources.get(ext_name) is not None:
                frame = capture_frame(ext_name, None)  # worker supplies latest frame
                if frame is not None:
                    obs_buffers[ext_name].append(frame)
                    if len(obs_buffers[ext_name]) > img_horizon:
                        obs_buffers[ext_name] = obs_buffers[ext_name][-img_horizon:]
                    if len(obs_buffers[ext_name]) >= img_horizon:
                        obs_dict[ext_name] = np.stack(obs_buffers[ext_name][-img_horizon:])
                    else:
                        frames = obs_buffers[ext_name][:]
                        while len(frames) < img_horizon:
                            frames.insert(0, frames[0] if frames else np.zeros((3,224,224), dtype=np.float32))
                        obs_dict[ext_name] = np.stack(frames)
                else:
                    if ext_name not in obs_dict:
                        obs_dict[ext_name] = np.zeros((img_horizon,3,224,224), dtype=np.float32)

        
        # Ensure all policy-expected observations are present (skip those ignored by policy)
        for obs_name in expected_obs:  # expected_obs already filtered by ignore_by_policy
            if obs_name not in obs_dict:
                obs_config = obs_shape_meta[obs_name]
                horizon = obs_config.horizon
                shape = obs_config.shape
                
                if obs_config.type == 'rgb':
                    # RGB observations: (horizon, channels, height, width)
                    dummy_shape = (horizon, *shape)
                    obs_dict[obs_name] = np.zeros(dummy_shape, dtype=np.float32)
                    print(f"Warning: Creating dummy {obs_name} observation with shape {dummy_shape}")
                elif obs_config.type == 'low_dim':
                    # Low-dim observations
                    if len(shape) == 1:
                        # Vector observation: (horizon, dim)
                        dummy_shape = (horizon, shape[0])
                    else:
                        # Image-like observation: (horizon, height, width)
                        dummy_shape = (horizon, *shape)
                    obs_dict[obs_name] = np.zeros(dummy_shape, dtype=np.float32)
                    print(f"Warning: Creating dummy {obs_name} observation with shape {dummy_shape}")
        
        # Add affordance observation if enabled
        if use_affordance and affordance_client is not None:
            try:
                # Get current depth frame for affordance prediction (with affordance-specific preprocessing)
                # This preprocessing matches the training normalization exactly
                # Using depth_cam0 (regular camera) instead of QYSEA camera for affordance
                current_depth_affordance = None
                if latest_raw_depth_cam0_map is not None:
                    # Apply affordance-specific anchor-based normalization
                    # CRITICAL: This must match the training data preprocessing!
                    depth_map = latest_raw_depth_cam0_map.copy()
                    
                    # Resize to 224x224 first (standard size for anchor normalization)
                    if depth_map.shape[:2] != (224, 224):
                        depth_map = cv2.resize(depth_map, (224, 224), interpolation=cv2.INTER_LINEAR)
                    
                    depth_data = depth_map.astype(np.float32)  # Shape: (H, W)
                    
                    # Anchor bounding box for affordance (matches training preprocessing)
                    anchor_top_left = (107, 218)
                    anchor_bottom_right = (120, 223)
                    anchor_distance_m = 0.08  # 8 cm from camera (affordance-specific)
                    
                    x1, y1 = anchor_top_left
                    x2, y2 = anchor_bottom_right
                    H, W = depth_data.shape[0], depth_data.shape[1]
                    x1 = max(0, min(x1, W - 1))
                    x2 = max(0, min(x2, W - 1))
                    y1 = max(0, min(y1, H - 1))
                    y2 = max(0, min(y2, H - 1))
                    
                    anchor_region = depth_data[y1:y2 + 1, x1:x2 + 1]
                    if anchor_region.size == 0:
                        anchor_mean = 1.0
                    else:
                        anchor_mean = np.nanmean(anchor_region)
                        if not np.isfinite(anchor_mean) or anchor_mean < 1e-6:
                            anchor_mean = 1.0
                    
                    # Scale entire frame so anchor region equals known distance
                    scale = anchor_distance_m / anchor_mean
                    depth_anchored = depth_data * scale
                    
                    # Second stage: normalize using affordance-specific global_max
                    # Output is in [0, 1] range - NO additional normalization needed!
                    min_val = 0.0
                    global_max = 0.32257768511772156  # Affordance-specific max (matches training config)
                    depth_clipped = np.clip(depth_anchored, min_val, global_max)
                    depth_normalized = (depth_clipped - min_val) / (global_max - min_val)
                    
                    # Resize to 112x112 for affordance model input
                    depth_normalized_resized = cv2.resize(
                        depth_normalized, 
                        (112, 112), 
                        interpolation=cv2.INTER_LINEAR
                    )
                    
                    # Apply center crop if configured (matching affordance_model_ui.py validation)
                    val_center_crop = cfg.get('val_center_crop', False) if hasattr(cfg, 'get') else False
                    if val_center_crop:
                        geom_cfg = cfg.get('augmentation', {}).get('geometric', {}) if hasattr(cfg, 'get') else {}
                        crop_scale = geom_cfg.get('crop_scale', None)
                        crop_ratio = geom_cfg.get('crop_ratio', None)
                        
                        # Handle range format [min, max] or single value (take mean)
                        if crop_scale is not None:
                            if isinstance(crop_scale, (list, tuple)) and len(crop_scale) == 2:
                                crop_scale = (crop_scale[0] + crop_scale[1]) / 2.0
                            else:
                                crop_scale = float(crop_scale)
                        
                        if crop_ratio is not None:
                            if isinstance(crop_ratio, (list, tuple)) and len(crop_ratio) == 2:
                                crop_ratio = (crop_ratio[0] + crop_ratio[1]) / 2.0
                            else:
                                crop_ratio = float(crop_ratio)
                        
                        if crop_scale and crop_ratio and crop_scale > 0 and crop_scale < 1:
                            # Apply center crop
                            h, w = depth_normalized_resized.shape[:2]
                            crop_h = max(1, min(h, int(round(h * crop_scale))))
                            crop_w = max(1, min(w, int(round(w * crop_scale * crop_ratio))))
                            top = max(0, (h - crop_h) // 2)
                            left = max(0, (w - crop_w) // 2)
                            depth_crop = depth_normalized_resized[top:top + crop_h, left:left + crop_w]
                            # Resize back to target size
                            depth_normalized_resized = cv2.resize(depth_crop, (112, 112), interpolation=cv2.INTER_LINEAR)
                    
                    current_depth_affordance = depth_normalized_resized.astype(np.float32)
                
                if current_depth_affordance is not None:
                    # Visualize preprocessed depth input to affordance model
                    depth_vis = (current_depth_affordance * 255).astype(np.uint8)
                    depth_vis_colored = cv2.applyColorMap(depth_vis, cv2.COLORMAP_JET)
                    cv2.imshow("Affordance Input Depth (Preprocessed)", depth_vis_colored)
                    
                    # Set goal depth if not already set (use first frame)
                    if not hasattr(affordance_client, '_goal_depth') or affordance_client._goal_depth is None:
                        if affordance_goal_image is None:
                            print("Setting first frame as goal depth for affordance")
                            affordance_client.set_goal_depth(current_depth_affordance)
                    
                    # Get affordance prediction (depth-only model)
                    affordance_maps = affordance_client.get_affordance_depth(
                        current_depth=current_depth_affordance
                    )
                    
                    # affordance_maps shape: [num_primitives, H, W] in range [0, 1]
                    # Clip to ensure values are in [0, 1] range (matches data_processing.py line 426)
                    affordance_maps = np.clip(affordance_maps, 0.0, 1.0)
                    
                    # Determine the affordance key name (could be 'affordance' or 'affordance_final')
                    affordance_key = None
                    for key in ['affordance_final', 'affordance']:
                        if key in expected_obs:
                            affordance_key = key
                            break
                    
                    # Add temporal dimension to match training data format: [T, num_primitives, H, W]
                    # This matches data_processing.py which processes to [T, num_primitives, H, W]
                    if affordance_key is not None:
                        obs_config = obs_shape_meta[affordance_key]
                        if obs_config.horizon > 1:
                            # Repeat for temporal dimension
                            affordance_temporal = np.stack([affordance_maps] * obs_config.horizon, axis=0)
                            obs_dict[affordance_key] = affordance_temporal  # [T, num_primitives, H, W]
                        else:
                            # Single frame, add temporal dim
                            obs_dict[affordance_key] = affordance_maps[np.newaxis, ...]  # [1, num_primitives, H, W]
                        
                        # Also store with generic 'affordance' key for visualization
                        obs_dict['affordance'] = obs_dict[affordance_key]
                    else:
                        # Just add directly if not in expected (will be filtered out if not needed)
                        obs_dict['affordance'] = affordance_maps[np.newaxis, ...]  # [1, num_primitives, H, W]
            except Exception as e:
                print(f"Warning: Affordance prediction failed: {e}")
                # Determine the affordance key name
                affordance_key = None
                for key in ['affordance_final', 'affordance']:
                    if key in expected_obs:
                        affordance_key = key
                        break
                
                if affordance_key is not None:
                    # Create dummy affordance
                    obs_config = obs_shape_meta[affordance_key]
                    dummy_shape = (obs_config.horizon, *obs_config.shape)
                    obs_dict[affordance_key] = np.zeros(dummy_shape, dtype=np.float32)
                    # Also store for visualization
                    obs_dict['affordance'] = obs_dict[affordance_key]
        
        # Critical: Filter obs_dict to only include observations expected by policy
        # Some cameras (camera, qysea_camera) may be enabled only as sources for derived modalities
        # (depth, depth_cam0, mask) and should NOT be sent to the policy
        filtered_obs_dict = {k: v for k, v in obs_dict.items() if k in expected_obs}
        
        # Add 'affordance' key for visualization if affordance_final exists (visualization code expects 'affordance')
        if 'affordance_final' in filtered_obs_dict and 'affordance' not in filtered_obs_dict:
            filtered_obs_dict['affordance'] = filtered_obs_dict['affordance_final']
        elif 'affordance' not in filtered_obs_dict and 'affordance' in obs_dict:
            # Also preserve if it was in obs_dict but not in expected (for visualization)
            filtered_obs_dict['affordance'] = obs_dict['affordance']
        
        # Cache the filtered observations to prevent race conditions
        cached_observations = filtered_obs_dict.copy()
        last_observation_time = current_time
        
        return filtered_obs_dict

    # Action buffer management for inference compensation
    # 
    # This implements sophisticated inference speed compensation:
    # 1. Policy predicts action_horizon actions (e.g., 16 actions for 2 seconds)
    # 2. We execute first steps_per_inference actions (e.g., 8 actions for 1 second)
    # 3. While executing, background thread runs new inference
    # 4. During inference, we continue with actions 9-16 from previous prediction
    # 5. When new inference completes, we calculate how many actions should have
    #    been executed during inference time and skip those from the new sequence
    # 6. This ensures temporal alignment - no "going back in time" with actions
    # 
    # Example: If inference takes 0.3s at 10Hz, we skip the first 3 actions
    # from the new inference and start executing from action 4 onwards
    action_buffer = deque()  # Current active action sequence
    pending_action_buffer = deque()  # New inference results waiting to be activated
    action_buffer_lock = threading.Lock()
    inference_in_progress = threading.Event()
    new_inference_ready = threading.Event()
    
    def inference_worker():
        """Background thread for running policy inference"""
        nonlocal pending_action_buffer, action_buffer, inference_trigger_time
        
        while not stopped:
            # Only run inference when explicitly triggered by main thread
            if (mode == "automatic" and 
                not inference_in_progress.is_set() and 
                inference_trigger_time is not None):
                try:
                    # Force update observations for inference (this is the critical path)
                    obs_dict = get_observation_dict(force_update=False)
                    
                    if len(obs_dict) == 0:
                        time.sleep(0.01)
                        continue
                    
                    # Mark inference as in progress
                    inference_in_progress.set()
                    new_inference_ready.clear()
                    
                    obs_collection_time = time.monotonic()
                    
                    # Filter observations for policy: exclude 'timestamp' and 'affordance' (visualization only)
                    # Keep 'affordance_final' which is what the policy expects
                    policy_obs = {k: v for k, v in obs_dict.items() if k not in ['timestamp', 'affordance']}
                    
                    socket.send_pyobj(policy_obs)
                    
                    raw_action = socket.recv_pyobj()
                    
                    inference_end = time.monotonic()
                    print("Background inference completed")
                    
                    if isinstance(raw_action, str):
                        print(f"Policy inference error: {raw_action}")
                        inference_in_progress.clear()
                        continue
                    
                    # Process actions
                    if len(raw_action.shape) > 1:
                        new_actions = raw_action
                    else:
                        new_actions = raw_action.reshape(1, -1)
                    
                    # Store new actions in appropriate buffer
                    with action_buffer_lock:
                        # If this is the initial inference (action_buffer is empty), populate it directly
                        if len(action_buffer) == 0:
                            action_buffer.clear()
                            for action in new_actions:
                                action_buffer.append(action)
                            print(f"Initial action buffer populated with {len(new_actions)} actions")
                            # Reset inference trigger time after initial inference
                            inference_trigger_time = None
                        else:
                            # This is a subsequent inference, store in pending buffer with skipping
                            pending_action_buffer.clear()
                            
                            # Calculate total elapsed time from when inference was triggered
                            if inference_trigger_time is not None:
                                total_elapsed = inference_end - inference_trigger_time
                                
                                # Validate timing makes sense (should be positive and reasonable)
                                if total_elapsed > 0 and total_elapsed < 10.0:  # Max 10 seconds seems reasonable
                                    actions_to_skip = int(total_elapsed / dt)
                                    actions_to_skip = max(0, min(actions_to_skip, len(new_actions) - 1))  # Bound check
                                    print(f"Total elapsed time from trigger: {total_elapsed:.3f}s, skipping {actions_to_skip} actions")

                                    # Skip actions that should have been executed during the elapsed time
                                    start_idx = actions_to_skip
                                    for i in range(start_idx, len(new_actions)):
                                        pending_action_buffer.append(new_actions[i])
                                    print(f"Pending buffer updated with {len(pending_action_buffer)} actions (skipped first {start_idx})")
                                else:
                                    print(f"Warning: Invalid elapsed time {total_elapsed:.3f}s, using all actions without skipping")
                                    for action in new_actions:
                                        pending_action_buffer.append(action)
                                
                                # Reset inference trigger time after processing
                                inference_trigger_time = None
                            else:
                                # No trigger time available, use all actions without skipping
                                for action in new_actions:
                                    pending_action_buffer.append(action)
                                print(f"Pending buffer updated with {len(new_actions)} actions (no trigger time available)")
                    
                    # Signal that new inference is ready
                    new_inference_ready.set()
                    inference_in_progress.clear()
                    
                except Exception as e:
                    print(f"Error in inference worker: {e}")
                    inference_in_progress.clear()
                    time.sleep(0.1)
            else:
                time.sleep(0.01)
    
    # Start inference worker thread
    inference_thread = threading.Thread(target=inference_worker, daemon=True)
    inference_thread.start()

    # Track current action for display
    current_action_for_display = None
    
    # Track actions executed across the main loop and inference worker
    actions_executed = 0
    
    # Track when inference was triggered (for time-based action skipping)
    inference_trigger_time = None

    # Pitch correction state (automatic mode only)
    pitch_correction_active = False
    pitch_threshold_normalized = -0.037  # Matches self_supervise.py logic (pitch/360 >= -0.037 triggers correction)

    def apply_pitch_correction_if_needed(action_vec):
        """Apply upward depth correction when pitch not within threshold (automatic mode only).
        When pitch correction is active, it overrides any existing command for action[1].
        
        Note: action[1] controls depth/up-down movement (positive is upward).
              This is confirmed by self_supervise.py line 3975 where action[1] is used for pitch correction.
        """
        nonlocal pitch_correction_active
        try:
            rov_status_local = get_rov_status()
            raw_pitch_deg = float(rov_status_local.get('pitch', 0.0))
            pitch_norm = raw_pitch_deg / 360.0
            needs = pitch_norm >= pitch_threshold_normalized
            if needs:
                # Override: When pitch correction is needed, fully replace action[1].
                # This ensures pitch correction takes priority over any policy-predicted depth movement
                desired_val = 0.25  # Gentle upward movement for pitch correction
                action_vec[1] = desired_val  # Direct override, not conditional
                if not pitch_correction_active:
                    print(f"Pitch correction OVERRIDE: pitch_norm={pitch_norm:.4f} raw_deg={raw_pitch_deg:.2f} setting action[1]={action_vec[1]:.2f}")
                    pitch_correction_active = True
            else:
                if pitch_correction_active:
                    print(f"Pitch correction complete: pitch_norm={pitch_norm:.4f} raw_deg={raw_pitch_deg:.2f}")
                pitch_correction_active = False
        except Exception as _e:
            # Fail silently to avoid disrupting main control loop
            pass
        return action_vec

    try:
        print("Starting evaluation loop...")
        print(f"steps_per_inference: {steps_per_inference}")
        print("Using inference speed compensation - actions will execute continuously")
        
        # Main evaluation loop 
        while not stopped:
            if mode == "automatic":
                try:
                    # Policy control loop with continuous action execution
                    print("Policy control started!")
                    
                    # Start timing
                    start_delay = 1.0
                    eval_t_start = time.time() + start_delay
                    
                    # Wait for the next control cycle.
                    precise_wait(eval_t_start - frame_latency, time_func=time.time)
                    print("Policy inference started!")
                    
                    iter_idx = 0
                    actions_executed = 0  # Track how many actions we've executed from current buffer
                    
                    # Trigger initial inference
                    obs_dict = get_observation_dict(force_update=True)
                    if len(obs_dict) > 0:
                        print("Triggering initial inference...")
                        # Set inference trigger time to signal the worker thread
                        inference_trigger_time = time.monotonic()
                        
                        # Wait for initial inference to complete
                        print("Waiting for initial inference to complete...")
                        while len(action_buffer) == 0 and not stopped and mode == "automatic":
                            time.sleep(0.01)
                        print(f"Initial inference completed, starting with {len(action_buffer)} actions")
                    
                    while mode == "automatic" and not stopped:
                        # Periodic memory cleanup 
                        if iter_idx > 0 and iter_idx % 200 == 0:  # reduced frequency
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                        
                        # Calculate timing for this action step
                        action_time = eval_t_start + iter_idx * dt
                        current_time = time.time()
                        
                        # Get observations for display (non-blocking, use cached)
                        obs_dict = get_observation_dict(force_update=False)
                        
                        # Record observations if recording (use queues like self_supervise.py for non-blocking)
                        if recording and len(obs_dict) > 0:
                            timestamp = time.time()
                            
                            # Helper to convert CHW tensors to HWC numpy (match self_supervise.py storage format)
                            def _to_hwc_numpy(tensor):
                                """Convert tensor from CHW to HWC format for storage."""
                                if hasattr(tensor, 'cpu'):
                                    arr = tensor.cpu().numpy()
                                else:
                                    arr = np.asarray(tensor)
                                # Convert CHW to HWC if needed
                                if arr.ndim == 3 and arr.shape[0] in [1, 3]:
                                    arr = np.transpose(arr, (1, 2, 0))  # CHW -> HWC
                                # Convert float [0,1] to uint8 [0,255] for RGB images
                                if arr.dtype != np.uint8 and arr.ndim == 3 and arr.shape[2] == 3:
                                    arr = (np.clip(arr, 0, 1) * 255).astype(np.uint8)
                                return arr
                            
                            # Record current observations using QUEUES (non-blocking, like self_supervise.py)
                            for obs_name in expected_obs:
                                if obs_name in obs_dict:
                                    obs_tensor = obs_dict[obs_name]
                                    # Use the most recent frame from the observation sequence
                                    if len(obs_tensor.shape) > len(obs_shape_meta[obs_name]['shape']):
                                        # Has temporal dimension, take last frame
                                        obs_frame = obs_tensor[-1]
                                    else:
                                        obs_frame = obs_tensor
                                    
                                    # Put data into queues for async processing 
                                    try:
                                        if obs_name == 'camera':
                                            frame_hwc = _to_hwc_numpy(obs_frame)
                                            data_queues['camera'].put_nowait((frame_hwc, timestamp))
                                        elif obs_name == 'status':
                                            status_arr = np.asarray(obs_frame, dtype=np.float32).copy()
                                            data_queues['status'].put_nowait((status_arr, timestamp))
                                        elif obs_name == 'depth':
                                            # Use raw depth values for storage.
                                            if latest_raw_depth_for_storage is not None:
                                                raw_depth = latest_raw_depth_for_storage
                                                # Ensure 224x224 size
                                                if raw_depth.shape[:2] != (224, 224):
                                                    raw_depth = cv2.resize(raw_depth, (224, 224), interpolation=cv2.INTER_LINEAR)
                                                data_queues['depth'].put_nowait((raw_depth.astype(np.float32), timestamp))
                                        elif obs_name == 'depth_cam0':
                                            # Use raw depth_cam0 values for storage.
                                            if latest_raw_depth_cam0_map is not None:
                                                raw_depth_cam0 = latest_raw_depth_cam0_map
                                                # Ensure 224x224 size
                                                if raw_depth_cam0.shape[:2] != (224, 224):
                                                    raw_depth_cam0 = cv2.resize(raw_depth_cam0, (224, 224), interpolation=cv2.INTER_LINEAR)
                                                data_queues['depth_cam0'].put_nowait((raw_depth_cam0.astype(np.float32), timestamp))
                                        elif obs_name == 'mask':
                                            mask_arr = np.asarray(obs_frame)
                                            if mask_arr.ndim == 3 and mask_arr.shape[0] == 1:
                                                mask_arr = mask_arr[0]  # (1,H,W) -> (H,W)
                                            data_queues['mask'].put_nowait((mask_arr.astype(bool), timestamp))
                                        elif obs_name in ['qysea_camera', 'ext_front_left', 'ext_front_right', 'ext_back_left', 'ext_back_right']:
                                            frame_hwc = _to_hwc_numpy(obs_frame)
                                            if obs_name in data_queues:
                                                data_queues[obs_name].put_nowait((frame_hwc, timestamp))
                                    except Full:
                                        # Queue full, skip this frame (shouldn't happen with maxsize=0)
                                        pass
                            
                            # Record video frames (async, non-blocking)
                            if recording_video:
                                # Record camera frames if available
                                if latest_camera_bgr is not None:
                                    record_video_frame('camera', latest_camera_bgr, timestamp)
                                if latest_qysea_rgb is not None:
                                    # Convert RGB to BGR for video
                                    qysea_bgr = cv2.cvtColor(latest_qysea_rgb, cv2.COLOR_RGB2BGR)
                                    record_video_frame('qysea_camera', qysea_bgr, timestamp)
                                
                                # Record external camera frames
                                for ext_name in ['ext_front_left', 'ext_front_right', 'ext_back_left', 'ext_back_right']:
                                    ext_frame = latest_ext_frames.get(ext_name)
                                    if ext_frame is not None:
                                        record_video_frame(ext_name, ext_frame, timestamp)
                                
                                # Record depth and mask if available
                                if use_depth and latest_raw_depth_map is not None:
                                    # Colorize depth for video
                                    depth_colored = depth_estimator.colorize_depth(latest_raw_depth_map)
                                    if depth_colored is not None:
                                        depth_bgr = cv2.cvtColor(depth_colored, cv2.COLOR_RGB2BGR)
                                        record_video_frame('depth', depth_bgr, timestamp)
                                
                                # Record depth_cam0 if available
                                if use_depth_cam0 and latest_raw_depth_cam0_map is not None:
                                    # Colorize depth_cam0 for video
                                    depth_cam0_colored = depth_cam0_estimator.colorize_depth(latest_raw_depth_cam0_map)
                                    if depth_cam0_colored is not None:
                                        depth_cam0_bgr = cv2.cvtColor(depth_cam0_colored, cv2.COLOR_RGB2BGR)
                                        record_video_frame('depth_cam0', depth_cam0_bgr, timestamp)
                                
                                # Record mask if available
                                if use_mask:
                                    mask_frame = get_binary_mask_224()
                                    if mask_frame is not None:
                                        # Convert binary mask to grayscale image (0 or 255) for video
                                        mask_vis = (mask_frame * 255).astype(np.uint8)
                                        # Convert to BGR for consistent video format
                                        mask_bgr = cv2.cvtColor(mask_vis, cv2.COLOR_GRAY2BGR)
                                        record_video_frame('mask', mask_bgr, timestamp)
                        
                        display_rgb_preview_window()
                        display_camera_feeds(obs_dict, mode, iter_idx, None, current_action_for_display)
                        
                        # Check if we need to execute an action
                        if current_time >= action_time - 0.001:  # Small tolerance for timing
                            action_to_execute = None
                            
                            # Try to get action - prioritize new inference if available
                            with action_buffer_lock:
                                # If new inference is ready, immediately switch to it
                                if len(pending_action_buffer) > 0 and new_inference_ready.is_set():
                                    print("Switching to new inference results immediately")
                                    # Move pending actions to active buffer
                                    action_buffer.clear()
                                    action_buffer.extend(pending_action_buffer)
                                    pending_action_buffer.clear()
                                    new_inference_ready.clear()
                                    
                                    # Execute first action from new sequence
                                    actions_executed = 0
                                    if len(action_buffer) > 0:
                                        action_to_execute = action_buffer[0].copy()
                                        actions_executed = 1
                                        if actions_executed == 1:
                                            print(f"Executing first action of new sequence ({len(action_buffer)} total)")
                                
                                # Otherwise, continue with current sequence if available
                                elif len(action_buffer) > actions_executed:
                                    action_to_execute = action_buffer[actions_executed].copy()
                                    actions_executed += 1
                                    if actions_executed <= 8 or actions_executed % 20 == 0:
                                        print(f"Executing action {actions_executed}/{len(action_buffer)} (throttled log)")
                                
                                # Fallback: use last available action and trigger emergency inference
                                else:
                                    if len(action_buffer) > 0:
                                        action_to_execute = action_buffer[-1].copy()
                                        if actions_executed % 40 == 0:
                                            print("Repeating last action (buffer exhaustion, throttled log)")
                                        
                                        # Emergency inference trigger when we run out of actions
                                        if (not inference_in_progress.is_set() and 
                                            inference_trigger_time is None):
                                            print("EMERGENCY: Triggering inference due to action buffer exhaustion")
                                            inference_trigger_time = time.monotonic()
                                            # Don't increment actions_executed since we're repeating the last action
                            
                            # Execute action if available
                            if action_to_execute is not None and controller_conn:
                                try:
                                    # Map policy output back to full 14-element action space
                                    # Policy was trained with action slices [0,1,2,3,5,6], so it outputs 6 values
                                    # that need to be mapped back to the correct indices in the 14-element space
                                    action = np.zeros(14)
                                    
                                    # Map the 6 policy outputs to indices [0,1,2,3,5,6]
                                    action_slice_indices = [0, 1, 2, 3, 5, 6]
                                    for i, slice_idx in enumerate(action_slice_indices):
                                        action[slice_idx] = action_to_execute[i]
                                    
                                    # Apply pitch correction ONLY in automatic mode
                                    if mode == "automatic":
                                        action = apply_pitch_correction_if_needed(action)

                                    # Update current action for display
                                    current_action_for_display = action.copy()
                                    
                                    # Send action as JSON array
                                    controller_conn.send(json.dumps(action.tolist()))
                                    
                                    # Record action with timestamp if recording is active (use queue for async)
                                    if recording:
                                        timestamp = time.time()
                                        try:
                                            # Put action into queue for async processing (like self_supervise.py)
                                            data_queues['action'].put_nowait((action.copy(), timestamp))
                                        except Full:
                                            pass  # Queue full, skip (shouldn't happen with maxsize=0)
                                    
                                except Exception as e:
                                    print(f"Error sending action: {e}")
                            
                            iter_idx += 1
                        
                        # Check if we need new inference (every steps_per_inference actions)
                        # Only trigger if we're not already running inference and we're partway through current sequence
                        if (actions_executed % steps_per_inference == 0 and 
                            actions_executed > 0 and 
                            len(action_buffer) > actions_executed and  # Still have actions left in current sequence
                            not inference_in_progress.is_set() and
                            inference_trigger_time is None):  # Don't trigger if already triggered
                            
                            print(f"Triggering new inference after {actions_executed} actions (continuing current sequence)")
                            # Record when inference was triggered for accurate timing
                            inference_trigger_time = time.monotonic()  # Use monotonic time for consistency
                            # Do not reset actions_executed - keep executing from current sequence
                        
                        # Remove the old inference ready check since we handle it in the action execution logic above
                        
                        # Sleep until next action time to prevent busy waiting and maintain smooth display
                        # This ensures the loop runs at action frequency (10Hz) for smooth recording
                        next_action_time = eval_t_start + (iter_idx + 1) * dt
                        time_until_next = next_action_time - time.time()
                        if time_until_next > 0:
                            time.sleep(time_until_next)
                        else:
                            # If we're behind schedule, yield briefly to avoid busy loop
                            time.sleep(0.001)
                        
                except Exception as e:
                    print(f"Error in policy control loop: {e}")
                    import traceback
                    traceback.print_exc()
                    mode = "manual"  # Fall back to manual mode
                    
            else:
                # Manual mode - simple observation collection and display
                obs_dict = get_observation_dict(force_update=True)
                
                # Display camera feeds in manual mode (no action in manual mode)
                display_rgb_preview_window()
                display_camera_feeds(obs_dict, "Manual", None, None, None)
                
                # Handle OpenCV window events
                cv2.waitKey(1)
                
                # Simple timing for manual mode
                time.sleep(dt)

    except KeyboardInterrupt:
        print("Interrupted by user")
    
    finally:
        print("Cleaning up...")
        
        # Stop recording if active
        if recording:
            print("Stopping active recording...")
            stop_recording()
        
        # Stop data collection thread
        data_collection_stop.set()
        if data_collection_thread_obj.is_alive():
            print("Waiting for data collection thread to finish...")
            data_collection_thread_obj.join(timeout=2.0)
        
        # Stop inference worker
        stopped = True
        if 'inference_thread' in locals():
            inference_thread.join(timeout=1.0)
        
        # Close camera connections
        for device in camera_devices.values():
            if hasattr(device, 'release'):
                device.release()
            elif hasattr(device, 'set_streaming'):
                try:
                    device.set_streaming(camera_name, "OFF")
                except:
                    pass

        # Stop external camera workers
        try:
            for _name, _evt in ext_cam_stop_flags.items():
                _evt.set()
            for _name, _t in ext_cam_threads.items():
                if _t.is_alive():
                    _t.join(timeout=1.0)
            print("Stopped external camera workers")
        except Exception as e:
            print(f"Error stopping external camera workers: {e}")
        
        # Stop QYSEA camera stream if active
        if qy_cam_media_stream_manage is not None:
            try:
                qy_cam_media_stream_manage.stop_capture()
            except:
                pass
        
        # Close network connections
        if controller_conn:
            try:
                controller_conn.send('close')
                controller_conn.close()
            except:
                pass
        
        # Close ZMQ connections
        socket.close()
        context.term()
        
        # Stop keyboard listener
        keyboard_listener.stop()
        
        cv2.destroyAllWindows()
        
        # Close zarr storage
        if 'zarr_root' in locals() and zarr_root is not None:
            try:
                zarr_root.store.close()
                print(f"Zarr storage closed: {zarr_path}")
            except:
                pass
        
        print("Cleanup completed")

# %%
if __name__ == "__main__":
    main()
