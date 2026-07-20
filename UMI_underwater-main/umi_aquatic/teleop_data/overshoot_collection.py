import cv2
import sys
import threading
import time
import os
import numpy as np
import torch
import random
import signal
import argparse
import traceback
import torch._dynamo
import queue
import json
import copy
from pynput import keyboard
from collections import defaultdict, deque
from multiprocessing.connection import Client
import zarr

# Suppress torch._dynamo errors to prevent issues with complex models like Grounding DINO
torch._dynamo.config.suppress_errors = True

# Set CUDA memory management environment variable to avoid fragmentation
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
WORKSPACE_DIR = os.path.dirname(REPO_ROOT)

def _pick_existing_dir(*candidates):
    first_non_empty = ""
    for candidate in candidates:
        if not candidate:
            continue
        if not first_non_empty:
            first_non_empty = candidate
        if os.path.isdir(candidate):
            return candidate
    return first_non_empty

DEPTH_ANYTHING_DIR = _pick_existing_dir(
    os.environ.get("DEPTH_ANYTHING_DIR"),
    os.path.join(REPO_ROOT, 'Depth-Anything'),
    os.path.join(WORKSPACE_DIR, 'Depth-Anything'),
    os.path.join(os.path.expanduser("~"), 'umi_aquatic', 'Depth-Anything'),
)
GROUNDED_SAM2_DIR = _pick_existing_dir(
    os.environ.get("GROUNDED_SAM2_DIR"),
    os.path.join(REPO_ROOT, 'Grounded-SAM-2'),
    os.path.join(WORKSPACE_DIR, 'Grounded-SAM-2'),
    os.path.join(os.path.expanduser("~"), 'umi_aquatic', 'Grounded-SAM-2'),
)

# Add the SDK path
for _path in (REPO_ROOT, DEPTH_ANYTHING_DIR, GROUNDED_SAM2_DIR):
    if _path and _path not in sys.path:
        sys.path.append(_path)

# QYSEA SDK import (for depth estimation)
from qysea.sdk.manage import QY_Camera_Manage
from qysea.sdk.manage import QY_Rov_Manage
from xbox import XboxController

# Import Depth-Anything directly for this script
from depth_anything.dpt import DPT_DINOv2
from depth_anything.util.transform import Resize, NormalizeImage, PrepareForNet
from torchvision.transforms import Compose
print("Depth-Anything module loaded successfully")

# Import Grounded SAM2 for object detection and segmentation
from sam2.build_sam import build_sam2_video_predictor, build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
from torchvision.ops import box_convert
import supervision as sv
from PIL import Image
# Import the mask utilities used by the tracker
if GROUNDED_SAM2_DIR:
    utils_dir = os.path.join(GROUNDED_SAM2_DIR, 'utils')
    if utils_dir not in sys.path:
        sys.path.append(utils_dir)
from mask_dictionary_model import MaskDictionaryModel, ObjectInfo
import copy

print("Grounded SAM2 modules loaded successfully")


class PDController:
    def __init__(self, kp=4.5, kd=7.0):
        self.kp = kp
        self.kd = kd

        self.prev_error = np.zeros(3) 
        self.error_history = deque(maxlen=10)
        self.last_time = time.perf_counter()
        
        # Additional state for align_center method
        self.center_prev_error = 0.0
        self.center_error_history = deque(maxlen=5)
        self.center_last_time = time.perf_counter()

    def compute_control(self, current_pos, target_pos):
        # Combine position and pitch into 4D vectors
        current_state = current_pos
        target_state = target_pos
        
        error = target_state - current_state
        current_time = time.perf_counter()
        dt = current_time - self.last_time
        self.last_time = current_time

        # Add error filtering
        self.error_history.append(error)
        filtered_error = np.mean(self.error_history, axis=0)

        if dt < 1e-6:
            derivative = np.zeros(3)  
        else:
            derivative = (filtered_error - self.prev_error) / dt

        control = self.kp * filtered_error + self.kd * derivative
        self.prev_error = filtered_error

        return control

    def align_center(self, current_center, target_center, kp=0.5, kd=0.1):
        """
        PD control for object centering
        
        Args:
            current_center: tuple (x, y) of current object center
            target_center: tuple (x, y) of target center position
            kp: proportional gain for centering
            kd: derivative gain for centering
            
        Returns:
            float: control output for horizontal alignment
        """
        # Calculate horizontal error (x-axis only for now)
        error_x = target_center - current_center[0]
        
        current_time = time.perf_counter()
        dt = current_time - self.center_last_time
        self.center_last_time = current_time

        # Add error filtering
        self.center_error_history.append(error_x)
        filtered_error = np.mean(self.center_error_history)

        # Calculate derivative
        if dt < 1e-6:
            derivative = 0.0
        else:
            derivative = (filtered_error - self.center_prev_error) / dt

        # PD control output
        control = kp * filtered_error + kd * derivative
        self.center_prev_error = filtered_error

        return control

    def enhanced_dual_axis_control(self, current_center, target_x, target_y, 
                                   x_threshold=10, y_threshold=10, 
                                   settle_duration=1.0, kp_x=0.5, kd_x=0.1, 
                                   kp_y=0.3, kd_y=0.08):
        """
        Enhanced PD control for both x and y axis alignment with settling logic.
        X-axis control is always active. Y-axis control activates after x settles.
        
        Args:
            current_center: tuple (x, y) of current object center
            target_x: target x-pixel position
            target_y: target y-pixel position  
            x_threshold: pixel threshold for x-alignment to be considered settled
            y_threshold: pixel threshold for y-alignment to be considered settled
            settle_duration: seconds x must stay settled before enabling y-control
            kp_x, kd_x: PD gains for x-axis control
            kp_y, kd_y: PD gains for y-axis control
            
        Returns:
            dict: {
                'x_control': float,  # control output for x-axis (horizontal)
                'y_control': float,  # control output for y-axis (forward/backward)  
                'x_settled': bool,   # whether x-alignment is settled
                'y_settled': bool,   # whether y-alignment is settled
                'x_error': float,    # current x error
                'y_error': float,    # current y error
                'enable_y': bool     # whether y-control should be applied
            }
        """
        if not hasattr(self, 'dual_axis_state') or self.dual_axis_state is None:
            self.dual_axis_state = {
                'x_prev_error': 0.0,
                'y_prev_error': 0.0,
                'x_error_history': deque(maxlen=5),
                'y_error_history': deque(maxlen=5),
                'last_time': time.perf_counter(),
                'x_settled_time': None,
                'x_was_settled': False
            }
        
        state = self.dual_axis_state
        current_time = time.perf_counter()
        dt = current_time - state['last_time']
        state['last_time'] = current_time
        
        # Calculate errors
        error_x = target_x - current_center[0]
        error_y = target_y - current_center[1]
        
        # Check if x is settled (within threshold)
        x_settled = abs(error_x) <= x_threshold
        y_settled = abs(error_y) <= y_threshold
        
        # X-axis settling logic - once settled, stay settled until reset
        enable_y = False  # Initialize enable_y
        if x_settled:
            if not state['x_was_settled']:
                # Just entered settled state for the first time
                state['x_settled_time'] = current_time
                state['x_was_settled'] = True
                enable_y = False  # Still in settling period initially
            elif current_time - state['x_settled_time'] >= settle_duration:
                # Has been settled long enough, enable y-control permanently
                enable_y = True
            else:
                # Still in settling period
                enable_y = False
        else:
            # X not currently settled, but check if it was previously settled
            if state['x_was_settled'] and state['x_settled_time'] is not None:
                # X was previously settled and settle duration has passed
                if current_time - state['x_settled_time'] >= settle_duration:
                    enable_y = True  # Keep Y-control active even if X moves out of threshold
                else:
                    enable_y = False  # Still in initial settling period
            else:
                # Never been settled, disable Y-control
                enable_y = False
        
        # X-axis control (always active)
        state['x_error_history'].append(error_x)
        filtered_error_x = np.mean(state['x_error_history'])
        
        if dt < 1e-6:
            derivative_x = 0.0
        else:
            derivative_x = (filtered_error_x - state['x_prev_error']) / dt
        
        x_control = kp_x * filtered_error_x + kd_x * derivative_x
        state['x_prev_error'] = filtered_error_x
        
        # Y-axis control (only when x is settled and y-control is enabled)
        y_control = 0.0
        if enable_y:
            state['y_error_history'].append(error_y)
            filtered_error_y = np.mean(state['y_error_history'])
            
            if dt < 1e-6:
                derivative_y = 0.0
            else:
                derivative_y = (filtered_error_y - state['y_prev_error']) / dt
            
            y_control = kp_y * filtered_error_y + kd_y * derivative_y - 0.4 # -0.4 to combat drift
            state['y_prev_error'] = filtered_error_y
        
        return {
            'x_control': x_control,
            'y_control': y_control,
            'x_settled': x_settled,
            'y_settled': y_settled, 
            'x_error': error_x,
            'y_error': error_y,
            'enable_y': enable_y
        }


class PitchController:
    def __init__(self, kp=0.6, kd=1.5, deadband=1.1, interval=0.5):
        self.kp = kp
        self.kd = kd
        self.deadband = deadband
        self.prev_error = 0.0
        self.last_time = time.perf_counter()
        self.last_control_time = 0.0
        self.interval = interval  # seconds
        self.last_action = 0.0

    def compute_action(self, current_pitch, target_pitch):
        now = time.perf_counter()

        if now - self.last_control_time < self.interval:
            return 0.0  # Suppress output until interval passes

        error = target_pitch - current_pitch
        dt = now - self.last_control_time
        self.last_time = now
        self.last_control_time = now

        derivative = 0 if dt < 1e-5 else (error - self.prev_error) / dt
        self.prev_error = error

        raw_action = self.kp * error + self.kd * derivative

        if raw_action < 0:
            action = -self.deadband + raw_action
        elif raw_action > 0:
            action = self.deadband + raw_action
        else:
            action = 0.0
        self.last_action = np.clip(action, -1.25, 1.25)
        if abs(error) < 0.006:
            self.last_action = 0
        return self.last_action


class DepthEstimator:
    """Wrapper for the original Depth-Anything implementation"""
    
    def __init__(self, encoder='vitb', device='cpu'):
        self.device = device
        self.encoder = encoder
        
        # Load the pre-trained model from local checkpoint
        try:
            checkpoint_path = os.path.join(
                DEPTH_ANYTHING_DIR, 'checkpoints', f'depth_anything_{encoder}14.pth'
            )
            if not os.path.exists(checkpoint_path):
                raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
            
            # Change to the Depth-Anything directory to ensure correct torchhub path
            original_cwd = os.getcwd()
            if not os.path.isdir(DEPTH_ANYTHING_DIR):
                raise FileNotFoundError(f"Depth-Anything directory not found: {DEPTH_ANYTHING_DIR}")
            os.chdir(DEPTH_ANYTHING_DIR)
            
            try:
                # Initialize model with the correct configuration
                if encoder == 'vits':
                    self.model = DPT_DINOv2(encoder='vits', features=64, out_channels=[48, 96, 192, 384], localhub=True)
                elif encoder == 'vitb':
                    self.model = DPT_DINOv2(encoder='vitb', features=128, out_channels=[96, 192, 384, 768], localhub=True)
                elif encoder == 'vitl':
                    self.model = DPT_DINOv2(encoder='vitl', features=256, out_channels=[256, 512, 1024, 1024], localhub=True)
                else:
                    raise ValueError(f"Unsupported encoder: {encoder}")
                
                # Load the checkpoint
                checkpoint = torch.load(checkpoint_path, map_location=device)
                self.model.load_state_dict(checkpoint)
                self.model.to(device).eval()
                
                # Convert model to float32 to avoid BFloat16 issues
                self.model = self.model.float()
                
                # Compile model for better performance (PyTorch 2.0+)
                try:
                    self.model = torch.compile(self.model, mode='reduce-overhead')
                except Exception:
                    pass
                
            finally:
                # Restore original working directory
                os.chdir(original_cwd)
                
        except Exception as e:
            raise RuntimeError(f"Failed to load model from local checkpoint (no internet fallback): {e}")
        
        # Set up image preprocessing
        self.transform = Compose([
            Resize(
                width=224,
                height=224,
                resize_target=False,
                keep_aspect_ratio=True,
                ensure_multiple_of=14,
                resize_method='lower_bound',
                image_interpolation_method=cv2.INTER_CUBIC,
            ),
            NormalizeImage(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            PrepareForNet(),
        ])
        
        print(f"Depth-Anything ({encoder}) initialized successfully on {device}")

    
    def estimate_depth(self, image):
        """
        Estimate depth from RGB image
        
        Args:
            image: Input image (H, W, 3) in RGB format
            
        Returns:
            Depth map as numpy array (H, W)
        """
        try:
            # Disable autocast context to prevent BFloat16 issues
            with torch.no_grad(), torch.autocast(device_type="cuda", enabled=False):
                # Convert to format expected by transform
                if image.dtype == np.uint8:
                    image = image.astype(np.float32) / 255.0
                
                # Apply preprocessing
                image_tensor = self.transform({'image': image})['image']
                image_tensor = torch.from_numpy(image_tensor).unsqueeze(0).to(self.device)
                
                # Ensure tensor is in float32 to avoid BFloat16 issues
                if image_tensor.dtype != torch.float32:
                    image_tensor = image_tensor.float()
                
                # Forward pass
                depth = self.model(image_tensor)
                
                # Convert back to numpy
                depth = depth.squeeze().cpu().numpy()
                
                return depth
        except Exception as e:
            print(f"Error in depth estimation: {e}")
            # Return a dummy depth map in case of error
            h, w = image.shape[:2]
            return np.zeros((h, w), dtype=np.float32)
    
    def colorize_depth(self, depth):
        """
        Convert depth map to colored visualization
        
        Args:
            depth: Depth map (H, W)
            
        Returns:
            Colored depth map (H, W, 3) in RGB format
        """
        try:
            # Normalize depth to [0, 1]
            depth_min, depth_max = depth.min(), depth.max()
            if depth_max > depth_min:
                depth_norm = (depth - depth_min) / (depth_max - depth_min)
            else:
                depth_norm = np.zeros_like(depth)
            
            # Apply colormap
            depth_colored = cv2.applyColorMap((depth_norm * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
            depth_colored = cv2.cvtColor(depth_colored, cv2.COLOR_BGR2RGB)
            
            return depth_colored
        except Exception as e:
            print(f"Error in depth colorization: {e}")
            # Return original shape with zeros in case of error
            h, w = depth.shape[:2]
            return np.zeros((h, w, 3), dtype=np.uint8)


class GroundedSAM2Tracker:
    """Grounded SAM2 tracker following the EXACT methodology from grounded_sam2_tracking_camera_with_continuous_id.py"""
    
    def __init__(self, device='cuda', object_text="object."):
        self.device = device
        # Important: Text queries need to be lowercased and end with a dot.
        if not object_text.endswith('.'):
            object_text += '.'
        self.prompt_text = object_text.lower()
        
        # Set up environment for this tracker
        if torch.cuda.is_available() and torch.cuda.get_device_properties(0).major >= 8:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        
        # Tracking state for the tracker camera loop
        self.total_frames = 0
        self.objects_count = 0
        self.frame_cache_limit = 100
        
        # Detection control flags
        self.initial_detection_done = False  # Track if we've done the initial detection
        self.manual_detection_requested = False  # Flag for manual 't' key detection
        self.closest_x_detection_requested = False  # Flag for Stage 7 closest-to-target-xy detection
        
        # Store tracking results 
        self.last_mask_dict = MaskDictionaryModel()
        self.track_dict = MaskDictionaryModel()
        
        # Single object tracking mode (for 'r' key functionality)
        self.single_object_mode = False
        
        # Store last detected objects for overlay display
        self.last_detected_objects = []
        
        # Store object centers from last processed frame (for self-supervise mode)
        self.object_centers = {}
        
        # Models - for this tracker
        self.video_predictor = None
        self.processor = None
        self.grounding_model = None
        self.sam2_segmentor = None
        self.inference_state = None
        
        # Initialize models for this tracker
        try:
            self._initialize_models()
        except Exception as e:
            raise RuntimeError(f"Failed to initialize Grounded SAM2 tracker: {e}")
    
    def _initialize_models(self):
        """Initialize models for this tracker"""
        # Change to the Grounded-SAM-2 directory to ensure correct paths
        original_cwd = os.getcwd()
        grounded_sam2_dir = GROUNDED_SAM2_DIR
        if not os.path.isdir(grounded_sam2_dir):
            raise FileNotFoundError(f"Grounded-SAM-2 directory not found: {grounded_sam2_dir}")
        os.chdir(grounded_sam2_dir)
        
        try:
            # Initialize SAM2 models - use tiny model by default for speed
            sam2_checkpoint = "./checkpoints/sam2.1_hiera_tiny.pt"
            model_cfg = "configs/sam2.1/sam2.1_hiera_t.yaml"
            
            # Build video predictor for tracking 
            self.video_predictor = build_sam2_video_predictor(model_cfg, sam2_checkpoint)
            
            # Build SAM2 segmentor 
            sam2_image_model = build_sam2(model_cfg, sam2_checkpoint, device=self.device)
            self.sam2_segmentor = SAM2ImagePredictor(sam2_image_model)
            
            # Initialize Grounding DINO for this tracker
            model_id = "IDEA-Research/grounding-dino-tiny"
            self.processor = AutoProcessor.from_pretrained(model_id)
            self.grounding_model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(self.device)
            
            # Initialize inference state for the tracker camera loop
            self.inference_state = self.video_predictor.init_state()
            self.inference_state["images"] = torch.empty((0, 3, 1024, 1024), device=self.device)
            
        finally:
            # Restore original working directory
            os.chdir(original_cwd)
    
    def _reinitialize_grounding_model(self):
        """
        Reinitialize the Grounding DINO model in case of torch.compile related errors
        This is a recovery mechanism for when the model gets into a bad state
        """
        try:
            print("[Recovery] Reinitializing Grounding DINO model...")
            # Clear CUDA cache
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            # Reinitialize the model without torch.compile
            model_id = "IDEA-Research/grounding-dino-tiny"
            self.processor = AutoProcessor.from_pretrained(model_id)
            self.grounding_model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(self.device)
            
            print("✓ Grounding DINO model reinitialized successfully (eager mode)")
            return True
        except Exception as e:
            print(f"✗ Failed to reinitialize Grounding DINO model: {e}")
            return False
    
    def _reset_inference_state_with_restoration(self, image_np, reason="Unknown"):
        """
        Reset the SAM2 inference state and attempt to restore single object tracking if applicable.
        
        Args:
            image_np: Current frame image
            reason: String describing why the reset is happening (for logging)
            
        Returns:
            tuple: (frame_idx, frame_masks) - frame index and tracking results after reset
        """
        print(f"[Inference State Reset] Resetting due to: {reason}")
        
        # Store current tracking state if in single object mode
        preserved_mask_dict = copy.deepcopy(self.last_mask_dict) if self.single_object_mode else None
        preserved_track_dict = copy.deepcopy(self.track_dict) if self.single_object_mode else None
        
        # Clear CUDA cache
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        # Reset inference state completely
        del self.inference_state
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        self.inference_state = self.video_predictor.init_state()
        self.inference_state["images"] = torch.empty((0, 3, 1024, 1024), device=self.device)
        self.inference_state["video_height"] = image_np.shape[0]
        self.inference_state["video_width"] = image_np.shape[1]
        
        # Add current frame to reset inference state
        frame_idx = self.video_predictor.add_new_frame(self.inference_state, image_np)
        
        # Reset tracking dictionaries
        self.last_mask_dict = MaskDictionaryModel()
        self.track_dict = MaskDictionaryModel()
        self.objects_count = 0
        frame_masks = MaskDictionaryModel()
        
        # Attempt to restore single object mode if applicable
        if self.single_object_mode and preserved_mask_dict is not None:
            print(f"[Single Object Mode] Attempting to restore tracking after {reason.lower()}")
            try:
                self.video_predictor.reset_state(self.inference_state)
                
                # Re-add the preserved object to the tracker
                for object_id, object_info in preserved_mask_dict.labels.items():
                    frame_idx, _, _ = self.video_predictor.add_new_mask(
                        self.inference_state,
                        frame_idx,
                        object_id,
                        object_info.mask,
                    )
                
                self.last_mask_dict = preserved_mask_dict
                self.track_dict = preserved_track_dict
                frame_masks = preserved_mask_dict
                print(f"[Single Object Mode] Successfully restored tracking after {reason.lower()}")
                
            except Exception as restore_error:
                print(f"[Single Object Mode] Failed to restore tracking: {restore_error}")
                # Exit single object mode if restoration fails
                self.single_object_mode = False
                print("[Single Object Mode] Exiting single object mode due to restoration failure")
        
        print(f"[Inference State Reset] Reset completed for: {reason}")
        return frame_idx, frame_masks
    
    def trigger_manual_detection(self):
        """Trigger manual detection on the next frame (called when 't' key is pressed)"""
        self.manual_detection_requested = True
        print("[Manual Detection] Detection will be triggered on next frame")

    def trigger_closest_x_detection(self):
        """Trigger closest-to-target-xy detection on the next frame (called for Stage 7 reset)"""
        self.closest_x_detection_requested = True
        print("[Closest XY Detection] Detection will be triggered on next frame")
    
    def track_frame(self, frame):
        """
        Process a single frame following the EXACT logic from grounded_sam2_tracking_camera_with_continuous_id.py
        """
        if frame is None:
            return frame
        
        # Fast path: return previous result if we're processing too slowly
        if hasattr(self, '_last_result') and hasattr(self, '_last_frame_time'):
            if time.time() - self._last_frame_time < 0.05:  # Less than 50ms since last frame
                self.total_frames += 1
                return self._last_result if self._last_result is not None else frame
            
        try:
            # Convert to PIL Image and resize to 224x224 for processing
            image_np = frame.copy()
            original_size = image_np.shape[:2]  # Store original (H, W) for coordinate scaling
            img_pil = cv2.resize(image_np, (224, 224), interpolation=cv2.INTER_LINEAR)

            # Step 1: Determine if we should perform detection
            # Only detect: initially (first frame), when 't' key is pressed, or for memory management
            should_detect = False
            
            # Initial detection on first frame
            if not self.initial_detection_done and self.total_frames == 0:
                should_detect = True
                print("[Initial Detection] Performing initial object detection")
            
            # Manual detection when 't' key is pressed
            elif self.manual_detection_requested:
                self.manual_detection_requested = False  # Reset the flag
                print("[Manual Detection] Performing manual object detection (single object)")
                self.select_random_object(frame)
                return frame
            
            # Closest-to-target-xy detection for Stage 7 reset
            elif self.closest_x_detection_requested:
                self.closest_x_detection_requested = False  # Reset the flag
                print("[Closest XY Detection] Performing closest-to-target-xy object detection for Stage 7")
                self.select_closest_object_to_target_x(frame, target_x=340, target_y=150)
                return frame
            
            # Skip detection if in single object mode and we still have objects being tracked
            elif self.single_object_mode and len(self.last_mask_dict.labels) > 0:
                should_detect = False
            
            # Also check memory usage and force reset if needed
            if self._check_memory_usage():
                print(f"[Memory Management] Forcing reset due to high memory usage at frame {self.total_frames}")
                should_detect = True  # Force detection/reset cycle
                # Clear cache immediately
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                
            if should_detect:
                print(f"Processing detection frame at index: {self.total_frames}")
                
                # Initialize video dimensions if needed 
                if (
                    self.inference_state["video_height"] is None
                    or self.inference_state["video_width"] is None
                ):
                    (
                        self.inference_state["video_height"],
                        self.inference_state["video_width"],
                    ) = image_np.shape[:2]

                # Memory management: reset if cache limit exceeded 
                if self.inference_state["images"].shape[0] > self.frame_cache_limit:
                    frame_idx, _ = self._reset_inference_state_with_restoration(
                        image_np, f"cache limit exceeded ({self.frame_cache_limit} frames)"
                    )
                    # Skip detection if we successfully restored single object tracking
                    if self.single_object_mode and len(self.last_mask_dict.labels) > 0:
                        should_detect = False

                if should_detect:
                    # 1.1 GroundingDINO object detection 
                    inputs = self.processor(images=img_pil, text=self.prompt_text, return_tensors="pt").to(self.device)

                    use_amp = isinstance(self.device, str) and self.device.startswith("cuda")

                    with torch.no_grad():
                        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                            try:
                                outputs = self.grounding_model(**inputs)
                            except AttributeError as attr_e:
                                if "'NoneType' object has no attribute 'ms_deform_attn_forward'" in str(attr_e):
                                    if self._reinitialize_grounding_model():
                                        # Try inference again with the reinitialized model
                                        outputs = self.grounding_model(**inputs)
                                    else:
                                        self.total_frames += 1
                                        return frame
                                else:
                                    raise  # Re-raise if it's a different AttributeError

                    results = self.processor.post_process_grounded_object_detection(
                        outputs,
                        inputs.input_ids,
                        box_threshold=0.25,
                        text_threshold=0.25,
                        target_sizes=[(224, 224)]  # This should match your resized image
                    )

                    boxes = results[0]["boxes"]
                    labels = results[0]["labels"]
                    
                    # Store detected objects for overlay display
                    self.last_detected_objects = labels if len(labels) > 0 else []

                    if boxes.shape[0] > 0:
                        scale_y = original_size[0] / 224
                        scale_x = original_size[1] / 224
                        
                        boxes[:, 0] *= scale_x  # x1
                        boxes[:, 1] *= scale_y  # y1  
                        boxes[:, 2] *= scale_x  # x2
                        boxes[:, 3] *= scale_y  # y2
                                    
                    if boxes.shape[0] == 0:
                        # No objects detected, still add frame and continue tracking
                        frame_idx = self.video_predictor.add_new_frame(self.inference_state, image_np)
                        
                        # Mark initial detection as completed even if no objects found
                        if not self.initial_detection_done:
                            self.initial_detection_done = True
                            print("[Initial Detection] Initial detection completed (no objects found)")
                        
                        self.total_frames += 1
                        return image_np

                    # 1.2 SAM2 segmentation from detection boxes 
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
                        self.sam2_segmentor.set_image(image_np)
                        masks, scores, logits = self.sam2_segmentor.predict(
                            point_coords=None,
                            point_labels=None,
                            box=boxes,
                            multimask_output=False,
                        )

                    # Convert the mask shape to (n, H, W) for this tracker
                    if masks.ndim == 2:
                        masks = masks[None]
                        scores = scores[None]
                        logits = logits[None]
                    elif masks.ndim == 4:
                        masks = masks.squeeze(1)

                    # 1.3 Build MaskDictionaryModel 
                    mask_dict = MaskDictionaryModel(
                        promote_type="mask", mask_name=f"mask_{self.total_frames:05d}.npy"
                    )
                    mask_dict.add_new_frame_annotation(
                        mask_list=torch.tensor(masks).to(self.device),
                        box_list=torch.tensor(boxes),
                        label_list=labels,
                    )

                    # Filter out objects with mask centers at specific coordinates ± 1 pixel
                    # This prevents the mask from being detected as an object during initial detection
                    filtered_masks_list, filtered_boxes_list, filtered_labels_list = self._filter_objects_by_coordinates(
                        masks, boxes, labels, context="Mask"
                    )
                    
                    # Rebuild mask_dict with filtered objects
                    filtered_mask_dict = MaskDictionaryModel(
                        promote_type="mask", mask_name=f"mask_{self.total_frames:05d}.npy"
                    )
                    
                    if len(filtered_masks_list) > 0:
                        filtered_masks_tensor = torch.stack([torch.tensor(m).to(self.device) if not torch.is_tensor(m) else m for m in filtered_masks_list])
                        filtered_boxes_tensor = torch.stack([torch.tensor(b) if not torch.is_tensor(b) else b for b in filtered_boxes_list])
                        
                        filtered_mask_dict.add_new_frame_annotation(
                            mask_list=filtered_masks_tensor,
                            box_list=filtered_boxes_tensor,
                            label_list=filtered_labels_list,
                        )
                        mask_dict = filtered_mask_dict
                    else:
                        # All objects were filtered out, use empty mask_dict
                        print("[Mask Filter] All objects filtered out")
                        mask_dict = filtered_mask_dict

                    # 1.4 Object ID tracking and IOU-based update 
                    self.objects_count = mask_dict.update_masks(
                        tracking_annotation_dict=self.last_mask_dict,
                        iou_threshold=0.3,
                        objects_count=self.objects_count,
                    )

                    # 1.5 Reset video tracker state 
                    frame_idx = self.video_predictor.add_new_frame(self.inference_state, image_np)
                    self.video_predictor.reset_state(self.inference_state)

                    # Add masks to tracker 
                    for object_id, object_info in mask_dict.labels.items():
                        frame_idx, _, _ = self.video_predictor.add_new_mask(
                            self.inference_state,
                            frame_idx,
                            object_id,
                            object_info.mask,
                        )

                    self.track_dict = copy.deepcopy(mask_dict)
                    self.last_mask_dict = mask_dict
                    
                    # Mark initial detection as completed
                    if not self.initial_detection_done:
                        self.initial_detection_done = True

            else:
                # Step 2: Use incremental tracking for intermediate frames 
                # Check memory before adding frame to prevent OOM
                if torch.cuda.is_available():
                    memory_allocated = torch.cuda.memory_allocated() / 1024**3  # GB
                    if memory_allocated > 18.0:  # If using more than 18GB
                        torch.cuda.empty_cache()
                
                frame_idx = self.video_predictor.add_new_frame(self.inference_state, image_np)

            # Step 3: Tracking propagation using the video predictor 
            # Only do inference if we have objects to track AND we're not on a detection frame that didn't find anything
            if len(self.last_mask_dict.labels) > 0 and len(self.track_dict.labels) > 0:
                # Add frame consistency check before inference to prevent AssertionError
                try:
                    # Verify frame consistency before calling infer_single_frame
                    num_frames = self.inference_state["images"].shape[0] if self.inference_state["images"] is not None else 0
                    if frame_idx >= num_frames:
                        frame_idx, frame_masks = self._reset_inference_state_with_restoration(
                            image_np, "frame index consistency check"
                        )
                except Exception:
                    # Continue with normal inference even if consistency check fails
                    pass
                
                # Now perform inference with additional error handling
                try:
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
                        frame_idx, obj_ids, video_res_masks = self.video_predictor.infer_single_frame(
                            inference_state=self.inference_state,
                            frame_idx=frame_idx,
                        )
                except (RuntimeError, AssertionError) as e:
                    if "No conditioning points provided" in str(e):
                        print(f"[Warning] No conditioning points in inference state, resetting tracking dictionaries")
                        # Reset tracking dictionaries to match the empty inference state
                        self.last_mask_dict = MaskDictionaryModel()
                        self.track_dict = MaskDictionaryModel()
                        self.objects_count = 0
                        frame_masks = MaskDictionaryModel()
                    elif isinstance(e, AssertionError) or "assert all_consolidated_frame_inds == input_frames_inds" in str(e):
                        print(f"[Warning] Inference assertion at frame {self.total_frames}; resetting tracker state.")
                        
                        frame_idx, frame_masks = self._reset_inference_state_with_restoration(
                            image_np, "AssertionError during inference"
                        )
                    else:
                        raise  # Re-raise other RuntimeErrors and AssertionErrors
                else:
                    # Step 4: Update the mask dictionary based on tracked masks 
                    frame_masks = MaskDictionaryModel()
                    for i, obj_id in enumerate(obj_ids):
                        out_mask = video_res_masks[i] > 0.0
                        
                        # Handle missing object IDs gracefully
                        try:
                            class_name = self.track_dict.get_target_class_name(obj_id)
                        except (KeyError, AttributeError):
                            class_name = "unknown"
                        
                        try:
                            logit = self.track_dict.get_target_logit(obj_id)
                        except (KeyError, AttributeError):
                            logit = None
                        
                        object_info = ObjectInfo(
                            instance_id=obj_id,
                            mask=out_mask[0],
                            class_name=class_name,
                            logit=logit,
                        )
                        object_info.update_box()
                        frame_masks.labels[obj_id] = object_info
                    
                    # Set frame metadata after processing all objects
                    frame_masks.mask_name = f"mask_{frame_idx:05d}.npy"
                    if len(frame_masks.labels) > 0:
                        # Use the first mask to get dimensions
                        first_mask = next(iter(frame_masks.labels.values())).mask
                        frame_masks.mask_height = first_mask.shape[-2]
                        frame_masks.mask_width = first_mask.shape[-1]

                    self.last_mask_dict = copy.deepcopy(frame_masks)
            else:
                # No objects to track, return empty frame_masks
                frame_masks = MaskDictionaryModel()
                # Maintain consistency with last frame's masks when not detecting
                frame_masks = copy.deepcopy(self.last_mask_dict)
                
                # If in single object mode and we lose the object, exit single object mode
                if self.single_object_mode and len(self.last_mask_dict.labels) == 0:
                    print("[Single Object Mode] Object lost, returning to normal detection mode")
                    self.single_object_mode = False

            # Increment frame counter
            self.total_frames += 1

            # Return visualization
            result = self._visualize_frame(image_np, frame_masks)
            
            # Cache result for fast path
            self._last_result = result
            self._last_frame_time = time.time()
            
            return result
                
        except Exception as e:
            print(f"Error in frame tracking: {e}")
            traceback.print_exc()
            
            # If it's a CUDA OOM error, try to recover
            if "CUDA out of memory" in str(e):
                # For OOM errors, don't try to restore single object mode - just reset completely
                if self.single_object_mode:
                    self.single_object_mode = False
                
                # Use our helper function but force exit from single object mode first
                try:
                    _, _ = self._reset_inference_state_with_restoration(frame, "CUDA out of memory error")
                    print("Memory cleanup completed, inference state reset")
                except Exception as cleanup_error:
                    print(f"Error during cleanup: {cleanup_error}")
            
            self.total_frames += 1  # Still increment to avoid getting stuck
            return frame
    
    def _visualize_frame(self, image_np, frame_masks):
        """
        Visualize frame with masks for this tracker Step 5
        """
        if frame_masks is None or len(frame_masks.labels) == 0:
            return image_np
            
        # Step 5: Build mask array for this tracker 
        H, W = image_np.shape[:2]
        mask_img = torch.zeros((H, W), dtype=torch.int32)
        for obj_id, obj_info in frame_masks.labels.items():
            mask_img[obj_info.mask == True] = obj_id

        mask_array = mask_img.cpu().numpy()
        
        # Use supervision for visualization for this tracker Step 6
        result = self._draw_masks_with_supervision(image_np, mask_array, frame_masks.to_dict())
        
        return result
    
    def _draw_masks_with_supervision(self, image_np, mask_array, json_metadata):
        """
        Draw masks using supervision consistent with CommonUtils.draw_masks_and_box_with_supervision
        Now includes center dots for tracked objects
        """
        try:
            image = image_np.copy()
            _h, _w = image.shape[:2]

            # Parse metadata and build object entries
            metadata_lookup = json_metadata.get("labels", {})

            all_object_ids = []
            all_object_boxes = []
            all_object_classes = []
            all_object_masks = []
            object_centers = {}  # Store centers for drawing dots

            for _obj_id_str, obj_info in metadata_lookup.items():
                instance_id = obj_info.get("instance_id")
                if instance_id is None or instance_id == 0:
                    continue
                if instance_id not in np.unique(mask_array):
                    continue

                object_mask = mask_array == instance_id
                all_object_ids.append(instance_id)
                x1 = obj_info.get("x1", 0)
                y1 = obj_info.get("y1", 0)
                x2 = obj_info.get("x2", 0)
                y2 = obj_info.get("y2", 0)
                all_object_boxes.append([x1, y1, x2, y2])
                all_object_classes.append(obj_info.get("class_name", "unknown"))
                all_object_masks.append(object_mask[None])
                
                # Calculate center point from mask
                y_coords, x_coords = np.where(object_mask)
                if len(x_coords) > 0 and len(y_coords) > 0:
                    center_x = int(np.mean(x_coords))
                    center_y = int(np.mean(y_coords))
                    object_centers[instance_id] = (center_x, center_y)
                    
            # Store object centers for external access (e.g., self-supervise mode)
            self.object_centers = object_centers

            if len(all_object_ids) == 0:
                return image

            # Sort by instance ID
            paired = list(zip(all_object_ids, all_object_boxes, all_object_masks, all_object_classes))
            paired.sort(key=lambda x: x[0])

            all_object_ids = [p[0] for p in paired]
            all_object_boxes = [p[1] for p in paired]
            all_object_masks = [p[2] for p in paired]
            all_object_classes = [p[3] for p in paired]

            # Build detections
            all_object_masks = np.concatenate(all_object_masks, axis=0)
            detections = sv.Detections(
                xyxy=np.array(all_object_boxes),
                mask=all_object_masks,
                class_id=np.array(all_object_ids, dtype=np.int32),
            )
            labels = [f"{instance_id}: {class_name}" for instance_id, class_name in zip(all_object_ids, all_object_classes)]

            # Annotate image
            annotated_frame = image.copy()
            mask_annotator = sv.MaskAnnotator()
            box_annotator = sv.BoxAnnotator()
            label_annotator = sv.LabelAnnotator()

            annotated_frame = mask_annotator.annotate(annotated_frame, detections)
            annotated_frame = box_annotator.annotate(annotated_frame, detections)
            annotated_frame = label_annotator.annotate(annotated_frame, detections, labels)
            
            # Draw center dots
            for _obj_id, (center_x, center_y) in object_centers.items():
                # Draw a filled circle at the center
                cv2.circle(annotated_frame, (center_x, center_y), 8, (0, 255, 0), -1)  # Green filled circle
                cv2.circle(annotated_frame, (center_x, center_y), 10, (255, 255, 255), 2)  # White border
                
                # Optional: Draw crosshair
                cv2.line(annotated_frame, (center_x-15, center_y), (center_x+15, center_y), (255, 255, 255), 2)
                cv2.line(annotated_frame, (center_x, center_y-15), (center_x, center_y+15), (255, 255, 255), 2)
                
                # Optional: Add coordinates text
                coord_text = f"({center_x},{center_y})"
                cv2.putText(annotated_frame, coord_text, (center_x + 15, center_y - 15), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            return annotated_frame
            
        except Exception as e:
            print(f"Error in visualization: {e}")
            return image_np

    
    def select_closest_object_to_target_x(self, frame, target_x=340, target_y=150):
        """Detect objects and select the ONE object with center closest to target_x and target_y (for Stage 7 reset)"""
        print(f"Detecting and selecting {self.prompt_text.strip('.')} object closest to ({target_x}, {target_y})...")
        
        if frame is None:
            print("No frame provided for object selection")
            return
            
        try:
            # Convert to PIL Image for detection
            img_pil = Image.fromarray(frame)
            
            # Perform object detection
            inputs = self.processor(images=img_pil, text=self.prompt_text, return_tensors="pt").to(self.device)
            use_amp = isinstance(self.device, str) and self.device.startswith("cuda")

            with torch.no_grad():
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                    try:
                        outputs = self.grounding_model(**inputs)
                    except AttributeError as attr_e:
                        if "'NoneType' object has no attribute 'ms_deform_attn_forward'" in str(attr_e):
                            if self._reinitialize_grounding_model():
                                # Try inference again with the reinitialized model
                                outputs = self.grounding_model(**inputs)
                            else:
                                return
                        else:
                            raise  # Re-raise if it's a different AttributeError

            results = self.processor.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                box_threshold=0.25,
                text_threshold=0.25,
                target_sizes=[img_pil.size[::-1]]
            )

            boxes = results[0]["boxes"]
            labels = results[0]["labels"]
            
            # Store detected objects for overlay display
            self.last_detected_objects = labels if len(labels) > 0 else []
            
            if boxes.shape[0] == 0:
                print(f"No {self.prompt_text.strip('.')} objects detected")
                return

            print(f"Detected {boxes.shape[0]} {self.prompt_text.strip('.')} objects")
            
            # Calculate mask centers for all objects and find the one closest to target coordinates
            object_candidates = []  # List of (euclidean_distance, object_index, mask_center_x, mask_center_y)
            
            for idx in range(boxes.shape[0]):
                # Get the candidate object
                candidate_box = boxes[idx:idx+1]  # Keep tensor shape
                candidate_label = [labels[idx]]  # Keep as list
                
                # Perform segmentation on the candidate object
                self.sam2_segmentor.set_image(frame)
                masks, scores, logits = self.sam2_segmentor.predict(
                    point_coords=None,
                    point_labels=None,
                    box=candidate_box,
                    multimask_output=False,
                )
                
                # Convert the mask shape to (n, H, W)
                if masks.ndim == 2:
                    masks = masks[None]
                    scores = scores[None]
                    logits = logits[None]
                elif masks.ndim == 4:
                    masks = masks.squeeze(1)

                # Filter out objects with mask centers at specific coordinates ± 3 pixel
                filtered_masks_list, _filtered_boxes_list, _filtered_labels_list = self._filter_objects_by_coordinates(
                    masks, candidate_box, candidate_label, context="Closest XY Selection"
                )
                
                # Check if this candidate passed the filter
                if len(filtered_masks_list) > 0:
                    # Calculate mask center for this candidate
                    mask_np = filtered_masks_list[0].cpu().numpy() if torch.is_tensor(filtered_masks_list[0]) else filtered_masks_list[0]
                    y_coords, x_coords = np.where(mask_np)
                    
                    if len(x_coords) > 0:
                        center_x = int(np.mean(x_coords))
                        center_y = int(np.mean(y_coords))
                        # Calculate Euclidean distance to target point
                        distance_to_target = np.sqrt((center_x - target_x)**2 + (center_y - target_y)**2)
                        object_candidates.append((distance_to_target, idx, center_x, center_y, masks, candidate_box, candidate_label))
                        print(f"Object {idx + 1}: center=({center_x}, {center_y}), distance_to_target={distance_to_target:.1f}")
            
            # Check if we found any suitable objects
            if not object_candidates:
                print(f"[Closest XY Selection Filter] All {boxes.shape[0]} objects were filtered out, no objects to track")
                return
            
            # Sort by Euclidean distance to target coordinates and select the closest one
            object_candidates.sort(key=lambda x: x[0])  # Sort by distance (first element)
            best_distance, final_selected_idx, center_x, center_y, selected_masks, selected_box, selected_label = object_candidates[0]
            
            print(f"✓ Selected object {final_selected_idx + 1} with center=({center_x}, {center_y}) (distance={best_distance:.1f} from target=({target_x}, {target_y}))")
            
            # Reset tracking state and inference state
            self.last_mask_dict = MaskDictionaryModel()
            self.track_dict = MaskDictionaryModel()
            self.objects_count = 0
            
            # Clear CUDA cache before reset
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            # Reset inference state for this tracker 
            del self.inference_state
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            self.inference_state = self.video_predictor.init_state()
            self.inference_state["images"] = torch.empty((0, 3, 1024, 1024), device=self.device)
            self.inference_state["video_height"] = frame.shape[0]
            self.inference_state["video_width"] = frame.shape[1]

            # Build MaskDictionaryModel with only the selected object
            mask_dict = MaskDictionaryModel(
                promote_type="mask", mask_name=f"mask_{self.total_frames:05d}.npy"
            )
            mask_dict.add_new_frame_annotation(
                mask_list=torch.tensor(selected_masks).to(self.device),
                box_list=torch.tensor(selected_box),
                label_list=selected_label,
            )

            # Assign object ID (start with 1)
            self.objects_count = 1
            for _i, (mask, _box, label) in enumerate(zip(selected_masks, selected_box, selected_label)):
                object_info = ObjectInfo(
                    instance_id=self.objects_count,
                    mask=torch.tensor(mask).to(self.device),
                    class_name=label,
                    logit=None,
                )
                object_info.update_box()
                mask_dict.labels[self.objects_count] = object_info

            # Add frame to video tracker
            frame_idx = self.video_predictor.add_new_frame(self.inference_state, frame)
            self.video_predictor.reset_state(self.inference_state)

            # Add the selected object mask to tracker
            for object_id, object_info in mask_dict.labels.items():
                frame_idx, _, _ = self.video_predictor.add_new_mask(
                    self.inference_state,
                    frame_idx,
                    object_id,
                    object_info.mask,
                )

            self.track_dict = copy.deepcopy(mask_dict)
            self.last_mask_dict = mask_dict
            
            # Enable single object mode to prevent automatic re-detection
            self.single_object_mode = True
            
            # Reset frame counter to continue normal tracking
            self.total_frames = 1  # Start from 1 since we just processed frame 0
            
            print(f"[Closest XY Selection Complete] Now tracking 1 {self.prompt_text.strip('.')} object (center=({center_x}, {center_y})) in single object mode")
            
        except Exception as e:
            print(f"Error in closest object selection: {e}")
            traceback.print_exc()

    def select_random_object(self, frame):
        """Detect objects and randomly select ONE object to track (for manual 't' key press)"""
        # Delegate to the original random selection logic for backward compatibility
        print(f"Detecting and randomly selecting one {self.prompt_text.strip('.')} object...")
        
        if frame is None:
            print("No frame provided for random object selection")
            return
            
        try:
            # Convert to PIL Image for detection
            img_pil = Image.fromarray(frame)
            
            # Perform object detection
            inputs = self.processor(images=img_pil, text=self.prompt_text, return_tensors="pt").to(self.device)
            with torch.no_grad():
                try:
                    outputs = self.grounding_model(**inputs)
                except AttributeError as attr_e:
                    if "'NoneType' object has no attribute 'ms_deform_attn_forward'" in str(attr_e):
                        if self._reinitialize_grounding_model():
                            # Try inference again with the reinitialized model
                            outputs = self.grounding_model(**inputs)
                        else:
                            return
                    else:
                        raise  # Re-raise if it's a different AttributeError

            results = self.processor.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                box_threshold=0.25,
                text_threshold=0.25,
                target_sizes=[img_pil.size[::-1]]
            )

            boxes = results[0]["boxes"]
            labels = results[0]["labels"]
            
            # Store detected objects for overlay display
            self.last_detected_objects = labels if len(labels) > 0 else []
            
            if boxes.shape[0] == 0:
                print(f"No {self.prompt_text.strip('.')} objects detected")
                return

            print(f"Detected {boxes.shape[0]} {self.prompt_text.strip('.')} objects")
            
            # Try to find an unfiltered object by testing multiple candidates
            max_attempts = min(boxes.shape[0], 5)  # Try up to 5 objects or all available objects
            attempt_indices = list(range(boxes.shape[0]))
            random.shuffle(attempt_indices)  # Randomize the order we try objects
            
            selected_masks = None
            selected_box = None
            selected_label = None
            final_selected_idx = None
            
            for attempt, selected_idx in enumerate(attempt_indices[:max_attempts]):
                # Get the candidate object
                candidate_box = boxes[selected_idx:selected_idx+1]  # Keep tensor shape
                candidate_label = [labels[selected_idx]]  # Keep as list
                
                # Perform segmentation on the candidate object
                self.sam2_segmentor.set_image(frame)
                masks, scores, logits = self.sam2_segmentor.predict(
                    point_coords=None,
                    point_labels=None,
                    box=candidate_box,
                    multimask_output=False,
                )
                
                # Convert the mask shape to (n, H, W)
                if masks.ndim == 2:
                    masks = masks[None]
                    scores = scores[None]
                    logits = logits[None]
                elif masks.ndim == 4:
                    masks = masks.squeeze(1)

                # Filter out objects with mask centers at specific coordinates ± 3 pixel
                filtered_masks_list, filtered_boxes_list, filtered_labels_list = self._filter_objects_by_coordinates(
                    masks, candidate_box, candidate_label, context="Manual Selection"
                )
                
                # Check if this candidate passed the filter
                if len(filtered_masks_list) > 0:
                    # Found a good object!
                    selected_masks = np.array(filtered_masks_list)
                    selected_box = torch.stack([torch.tensor(b) if not torch.is_tensor(b) else b for b in filtered_boxes_list])
                    selected_label = filtered_labels_list
                    final_selected_idx = selected_idx
                    print(f"✓ Successfully selected object {selected_idx + 1} (attempt {attempt + 1})")
                    break
            
            # Check if we found any suitable object
            if selected_masks is None:
                print(f"[Manual Selection Filter] All {max_attempts} attempted objects were filtered out, no objects to track")
                return

            # Reset tracking state and inference state
            self.last_mask_dict = MaskDictionaryModel()
            self.track_dict = MaskDictionaryModel()
            self.objects_count = 0
            
            # Clear CUDA cache before reset
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            # Reset inference state for this tracker 
            del self.inference_state
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            self.inference_state = self.video_predictor.init_state()
            self.inference_state["images"] = torch.empty((0, 3, 1024, 1024), device=self.device)
            self.inference_state["video_height"] = frame.shape[0]
            self.inference_state["video_width"] = frame.shape[1]

            # Build MaskDictionaryModel with only the selected object
            mask_dict = MaskDictionaryModel(
                promote_type="mask", mask_name=f"mask_{self.total_frames:05d}.npy"
            )
            mask_dict.add_new_frame_annotation(
                mask_list=torch.tensor(selected_masks).to(self.device),
                box_list=torch.tensor(selected_box),
                label_list=selected_label,
            )

            # Assign object ID (start with 1)
            self.objects_count = 1
            for _i, (mask, _box, label) in enumerate(zip(selected_masks, selected_box, selected_label)):
                object_info = ObjectInfo(
                    instance_id=self.objects_count,
                    mask=torch.tensor(mask).to(self.device),
                    class_name=label,
                    logit=None,
                )
                object_info.update_box()
                mask_dict.labels[self.objects_count] = object_info

            # Add frame to video tracker
            frame_idx = self.video_predictor.add_new_frame(self.inference_state, frame)
            self.video_predictor.reset_state(self.inference_state)

            # Add the selected object mask to tracker
            for object_id, object_info in mask_dict.labels.items():
                frame_idx, _, _ = self.video_predictor.add_new_mask(
                    self.inference_state,
                    frame_idx,
                    object_id,
                    object_info.mask,
                )

            self.track_dict = copy.deepcopy(mask_dict)
            self.last_mask_dict = mask_dict
            
            # Enable single object mode to prevent automatic re-detection
            self.single_object_mode = True
            
            # Reset frame counter to continue normal tracking
            self.total_frames = 1  # Start from 1 since we just processed frame 0
            
            print(f"[Random Selection Complete] Now tracking 1 {self.prompt_text.strip('.')} object (final selection: object {final_selected_idx + 1}) in single object mode")
            
        except Exception as e:
            print(f"Error in random object selection: {e}")
            traceback.print_exc()
        
    def set_object_type(self, object_text):
        """Set the object type to detect and track for this tracker"""
        # Important: Text queries need to be lowercased and end with a dot.
        if not object_text.endswith('.'):
            object_text += '.'
        self.prompt_text = object_text.lower()
        # Reset tracking when object type changes 
        self.last_mask_dict = MaskDictionaryModel()
        self.track_dict = MaskDictionaryModel()
        self.objects_count = 0
        self.last_detected_objects = []  # Clear detected objects list
        # Exit single object mode when changing object type
        self.single_object_mode = False
        # Reset to detection frame (force immediate re-detection)
        self.total_frames = 0
        
        # Reset detection flags to trigger new initial detection
        self.initial_detection_done = False
        self.manual_detection_requested = False
        self.closest_x_detection_requested = False
        
        # Reset inference state for this tracker
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        del self.inference_state
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            
        self.inference_state = self.video_predictor.init_state()
        self.inference_state["images"] = torch.empty((0, 3, 1024, 1024), device=self.device)
        self.inference_state["video_height"] = None
        self.inference_state["video_width"] = None
    
    def get_current_object_type(self):
        """Get the current object type being detected"""
        return self.prompt_text.strip('.')
    
    def cleanup(self):
        """Clean up resources for this tracker"""
        # Reset all state
        self.last_mask_dict = MaskDictionaryModel()
        self.track_dict = MaskDictionaryModel()
        self.objects_count = 0
        self.total_frames = 0
        self.single_object_mode = False  # Reset single object mode
        self.last_detected_objects = []  # Clear detected objects list
        
        # Reset detection flags
        self.initial_detection_done = False
        self.manual_detection_requested = False
        self.closest_x_detection_requested = False
        
        # Recreate inference state
        if hasattr(self, 'video_predictor') and self.video_predictor is not None:
            self.inference_state = self.video_predictor.init_state()
            self.inference_state["images"] = torch.empty((0, 3, 1024, 1024), device=self.device)
    
    def _filter_objects_by_coordinates(self, masks, boxes, labels, _context="Detection"):
        """
        Filter out objects with mask centers at specific coordinates ± 3 pixel.
        
        Args:
            masks: Array of object masks
            boxes: Array of bounding boxes
            labels: Array of object labels
            context: String context for status messages ("Detection" or "Manual Selection")
            
        Returns:
            Tuple of (filtered_masks_list, filtered_boxes_list, filtered_labels_list)
        """
        # Define all coordinates to filter out (x, y) with ± 3 pixel tolerance
        filter_coordinates = [(335, 449), (319, 233)]
        tolerance = 3
        
        filtered_masks_list = []
        filtered_boxes_list = []
        filtered_labels_list = []
        
        for _i, (mask, box, label) in enumerate(zip(masks, boxes, labels)):
            # Calculate mask center using the same method as tracking visualization
            mask_np = mask.cpu().numpy() if torch.is_tensor(mask) else mask
            y_coords, x_coords = np.where(mask_np)
            
            if len(x_coords) > 0 and len(y_coords) > 0:
                center_x = int(np.mean(x_coords))
                center_y = int(np.mean(y_coords))
                
                
                # Check if center is within tolerance of any filter coordinate
                should_filter = False
                for filter_x, filter_y in filter_coordinates:
                    x_in_range = abs(center_x - filter_x) <= tolerance
                    y_in_range = abs(center_y - filter_y) <= tolerance
                    if x_in_range and y_in_range:
                        should_filter = True
                        break
                
                if not should_filter:
                    # Keep objects that are NOT at any of the filter coordinates
                    filtered_masks_list.append(mask)
                    filtered_boxes_list.append(box)
                    filtered_labels_list.append(label)
            else:
                # Keep objects with empty masks (shouldn't happen but be safe)
                filtered_masks_list.append(mask)
                filtered_boxes_list.append(box)
                filtered_labels_list.append(label)
        
        return filtered_masks_list, filtered_boxes_list, filtered_labels_list

    def _check_memory_usage(self):
        """Monitor GPU memory usage and return True if cleanup needed"""
        if torch.cuda.is_available():
            memory_allocated = torch.cuda.memory_allocated() / 1024**3  # GB
            _memory_reserved = torch.cuda.memory_reserved() / 1024**3  # GB
            memory_free = (torch.cuda.get_device_properties(0).total_memory / 1024**3) - memory_allocated
            

            
            # Return True if we need aggressive cleanup
            return memory_allocated > 15.0 or memory_free < 2.0
        return False


class QYSEAMonitor:
    def __init__(self, camera_name="MAIN_CAMERA", depth_model='vitb', object_text="object.",
                 camera_id=0, resolution=(224, 224), fps=30, status_fps=2, 
                 zarr_path="../data/backwards.zarr", controller_address=('localhost', 8080)):
        # Original camera_test.py features
        self.camera_name = camera_name
        self.latest_frame = None
        self.latest_cam0_frame = None
        self.latest_cam0_depth = None
        self.latest_raw_depth_map = None  # Store raw depth map for pixel value access
        self.latest_cam0_sam2 = None
        self.stopped = False
        self.frame_count = 0
        self.object_text = object_text
        
        # FPS tracking
        self.fps_start_time = time.time()
        self.fps_frame_count = 0
        self.current_fps = 0.0
        self.fps_update_interval = 30
        self.depth_processing_time = 0.0
        self.sam2_processing_time = 0.0

        # Load exclusion mask
        self.exclusion_mask = self.load_exclusion_mask("mask.png")
        self.latest_cam0_frame_masked = None
        
        # Test.py DataCollector features
        self.camera_id = camera_id  # Camera 0 for data recording
        self.resolution = resolution
        self.fps = fps
        self.status_fps = status_fps
        self.zarr_path = zarr_path
        self.controller_address = controller_address
        self.depth_model = depth_model  # Store depth model parameter

        # State
        self.recording = False
        self.auto_mode = False
        self.self_supervise_mode = False
        self.current_episode = 0
        self.episode_data = defaultdict(list)
        self.episode_timestamps = []
        self.latest_action = np.zeros(14, dtype=np.float32)
        self.latest_robot_action = np.zeros(14, dtype=np.float32)  # Track robot actions for self-supervise mode
        
        # Feature flags
        self.enable_depth = True  # Always enable depth recording like camera 0
        self.enable_sam2 = True   # Always enable SAM2 tracking like camera 0
        
        # Video recording setup
        self.enable_video_recording = True  # Enable raw video recording
        self.video_writers = {}  # Dictionary to hold video writers
        self.recording_video = False  # Video recording state
        self.video_fps = 30  # Video recording FPS
        self.video_frame_queues = {}  # Queues to collect video frames with timestamps
        self.video_file_paths = {}  # Store video file paths for deletion when discarding

        # External USB cameras (back/front left/right) configuration
        # Device paths must exist as udev symlinks
        self.external_cameras = {
            'ext_back_left': '/dev/cam_back_left',
            'ext_back_right': '/dev/cam_back_right',
            'ext_front_left': '/dev/cam_front_left',
            'ext_front_right': '/dev/cam_front_right',
        }
        self.external_threads = []
        
        # Latest frames for external cameras (for 2x2 display)
        self.latest_ext_frames = {
            'ext_back_left': None,
            'ext_back_right': None,
            'ext_front_left': None,
            'ext_front_right': None,
        }
        
        # Initialize PD controller for self-supervise mode
        try:
            self.pd_controller = PDController()
        except Exception as e:
            self.pd_controller = None
        
        # Pitch controller for Stage 7 reset
        self.pitch_controller = PitchController()
        self.target_pitch = -0.05
        
        self.current_pitch = 0.0
        self.current_depth = 0.0  # Current ROV depth from status
        self.current_compass = 0.0  # Current ROV compass from status
        self.conn = None  # Connection to controller subprocess
        
        # Self-supervise mode components for object centering
        self.latest_object_center = None  # Current tracked object center
        self.target_align = 340  # Target x-pixel position for horizontal alignment
        self.target_y_align = 300  # Target y-pixel position for depth/forward movement
        self.target_depth_y = 40  # Target y-pixel position for final depth control (Stage 3)
        self.x_settle_threshold = 20  # Pixels - x-alignment considered settled within this threshold
        self.y_settle_threshold = 10  # Pixels - y-alignment considered settled within this threshold
        self.depth_settle_threshold = 15  # Pixels - depth alignment threshold for Stage 3
        self.x_settled_time = 0.0  # Time when x-alignment last settled
        self.x_settle_duration = 0.5  # Seconds - how long x must stay settled before enabling y-control
        self.stage_settle_duration = 0.75  # Seconds - how long alignment must stay settled before advancing from Stage 1 to Stage 2
        self.stage2_settle_duration = 0.75  # Seconds - how long alignment must stay settled before advancing from Stage 2 to Stage 3
        self.stage3_settle_duration = 0.5  # Seconds - Stage 3 specific settle duration
        
        # Self-supervise mode stage tracking
        self.supervise_stage = 4  # Current stage: 4=X+Forward+Gripper, 5=Drag, 6=Regrasp, 7=Reset (Stages 1-3 skipped)
        self.stage_start_time = 0.0  # Time when current stage started
        self.stage_settled_time = 0.0  # Time when current stage settled
        self.stage_transition_cooldown = 1.0  # Minimum time between stage transitions
        
        # Stage 4: X-alignment + pitch correction + forward movement + gripper close
        self.depth_target_pixels = [(634, 530), (782, 578), (494, 578), (550, 597)]
        self.depth_close_threshold = 10.5
        self.gripper_close_duration = 3.0
        self.gripper_start_time = 0.0
        self.gripper_closing = False
        
        # Depth proximity detection timing
        self.depth_threshold_settle_duration = 0.85
        self.depth_threshold_settled_time = 0.0
        
        # Stage 5: Backward drag after gripper close
        self.drag_duration = 2.0
        self.drag_start_time = 0.0
        self.dragging = False
        # Stage 5 recording grace period (seconds) before proceeding without recording
        self.stage5_recording_grace_period = 5.0
        
        # Stage 6: Regrasp sequence
        self.regrasp_gripper_opening = False
        self.regrasp_gripper_open_start_time = 0.0
        self.regrasp_gripper_closing = False
        self.regrasp_gripper_start_time = 0.0
        self.regrasp_forward_start_time = 0.0
        self.regrasp_dragging = False
        self.regrasp_drag_start_time = 0.0
        # Note: Regrasp drag goes neutral after 2.0s while respecting normal stage transition timing
        
        # Stage 7: Reset to initial position and orientation
        self.reset_target_depth = 0.48
        self.reset_depth_settle_threshold = 0.05
        self.reset_depth_settle_duration = 1.0
        self.reset_depth_settled_time = 0.0
        self.gripper_open_duration = 3.0
        self.gripper_open_start_time = 0.0
        self.gripper_opening = False
        
        # Compass alignment for Stage 7
        self.reset_target_compass = None
        self.reset_compass_settle_threshold = 5.0
        self.reset_compass_settle_duration = 1.0
        self.reset_compass_settled_time = 0.0
        self.compass_alignment_active = False
        
        # Object selection timing for Stage 7
        self.object_selection_complete_time = 0.0
        self.object_selection_delay_duration = 1.0
        
        # Episode state tracking
        self.episode_recording_active = False
        self.current_episode_grasp_success = False
        self.current_episode_regrasp_success = False
        self.active_episode_type = None
        self.active_episode_attempt = 0
        self.pending_episode_labels = {}
        self.pending_initial_demo_episode_idx = None
        self.pending_regrasp_demo_episode_idx = None
        
        # Regrasp configuration and tracking
        self.max_regrasp_attempts = 2  # Maximum number of regrasp attempts (configurable)
        self.current_regrasp_attempt = 0  # Current regrasp attempt number (0 = initial grasp)
        self.regrasp_cycle_stage = "initial_grasp"  # Track position in regrasp cycle: "initial_grasp", "drag", "regrasp"
        
        # Episode timeout and failure handling
        self.episode_timeout_duration = 120.0  # Maximum time allowed for stages 1-5 (seconds)
        self.episode_start_time = 0.0  # Time when episode (Stage 1) started
        self.minimum_episode_duration = 2.0  # Minimum recording time before episode can end (seconds)
        self.stage1_timeout_duration = 10.0  # Stage 1 timeout - advance to Stage 2 if X-alignment takes too long (seconds)
        
        # Legacy state variables (for compatibility)
        self.x_alignment_settled = False  # Whether x-alignment has settled
        self.enable_y_control = False  # Whether to enable forward/backward control
        self.y_control_first_activation = True  # Flag to track first Y-control activation

        # Overshoot prevention variables
        self.overshoot_active = False  # Whether overshoot prevention is currently active
        self.overshoot_threshold_medium = 420  # Y-pixel threshold for medium overshoot correction
        self.overshoot_threshold_high = 450  # Y-pixel threshold for high overshoot correction
        self.overshoot_release_threshold = 340  # Y-pixel threshold to release overshoot prevention
        self.overshoot_activation_time = None  # Timestamp when overshoot prevention was first activated
        self.overshoot_release_time = None  # Timestamp when overshoot prevention was released
        self.overshoot_activation_stage = None  # Stage number when overshoot was first activated
        self.overshoot_trim_before = 2.0  # Seconds before overshoot activation to keep
        self.overshoot_trim_after = 2.0  # Seconds after overshoot release to keep

        # Thread-safe queues for each data type
        self.data_queues = {
            'camera': queue.Queue(maxsize=0),
            'qysea_camera': queue.Queue(maxsize=0),
            'action': queue.Queue(maxsize=0),
            'status': queue.Queue(maxsize=0),
            'depth': queue.Queue(maxsize=0),
            'mask': queue.Queue(maxsize=0),
            # External cameras (store (frame, timestamp))
            'ext_back_left': queue.Queue(maxsize=0),
            'ext_back_right': queue.Queue(maxsize=0),
            'ext_front_left': queue.Queue(maxsize=0),
            'ext_front_right': queue.Queue(maxsize=0),
        }

        # Hardware initialization
        self._initialize_hardware()
        self._initialize_zarr()

        # Start external camera workers
        self._start_external_camera_threads()

        # Add connection state tracking
        self.connection_lock = threading.Lock()
        self.connection_attempts = 0
        self.max_connection_attempts = 3
        
        # Initialize QYSEA camera
        self.qy_cam_media_stream_manage = None
        if self.camera_name:
            self._initialize_qysea_camera()

    def _initialize_qysea_camera(self):
        """Initialize QYSEA camera"""
        # QYSEA camera parameters for depth usage
        try:
            qy_cam_param_manage = QY_Camera_Manage.QYCameraParameterManage()
            qy_cam_param_manage.set_video_sub_stream_resolution(self.camera_name, "480P")
            qy_cam_param_manage.set_video_sub_stream_bitrate(self.camera_name, "1M")

            # QYSEA media stream manager for depth usage
            self.qy_cam_media_stream_manage = QY_Camera_Manage.QYCameraMediaStreamManage()
            self.qy_cam_media_stream_manage.capture_video(self.camera_name, "SUB_STREAM")
        except Exception:
            self.qy_cam_media_stream_manage = None

    def _initialize_hardware(self):
        # Initialize camera 0 for Grounded SAM2 (match original camera_test.py)
        self.cap = cv2.VideoCapture(self.camera_id)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 224)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 224)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        # Status (only for data collection)
        self.status_manage = QY_Rov_Manage.QYRovRealTimeStatusManage()
        connect_status = self.status_manage.connect_to_rov()
        while "Success" not in connect_status['text']:
            time.sleep(0.2)
            connect_status = self.status_manage.connect_to_rov()

        # Xbox (for action recording)
        self.xbox = XboxController()
        
        # Initialize depth estimator
        try:
            # Use CUDA if available, otherwise fall back to CPU
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
            self.depth_estimator = DepthEstimator(encoder=self.depth_model, device=device)
        except Exception as e:
            raise Exception(f"Depth estimator initialization failed: {e}")

        # Initialize Grounded SAM2 estimator
        try:
            # Use CUDA if available, otherwise fall back to CPU
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
            self.sam2_estimator = GroundedSAM2Tracker(device=device, object_text=self.object_text)
        except Exception as e:
            raise Exception(f"Grounded SAM2 estimator initialization failed: {e}")

        # Load detection region for grasp success validation
        self.detection_region = None
        self._load_detection_region()

    def _open_external_capture(self, device_path):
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

    def _external_camera_worker(self, queue_key, device_path):
        """Worker that continuously reads from an external camera and enqueues frames for zarr and raw video."""
        cap = None
        last_attempt = 0.0
        retry_interval = 2.0
        while not self.stopped:
            try:
                # Ensure capture is open
                if cap is None or not cap.isOpened():
                    now = time.time()
                    if now - last_attempt < retry_interval:
                        time.sleep(0.05)
                        continue
                    last_attempt = now
                    cap = self._open_external_capture(device_path)
                    if cap is None:
                        time.sleep(0.2)
                        continue

                ok, frame = cap.read()
                if not ok or frame is None:
                    try:
                        cap.release()
                    except Exception:
                        pass
                    cap = None
                    time.sleep(0.05)
                    continue

                # Record raw video at native resolution
                if self.recording_video:
                    stream_name = f"{queue_key}_raw"
                    self.record_video_frame(stream_name, frame)

                # Enqueue resized frame for zarr if recording
                if self.recording:
                    ts = time.time()
                    # Resize to self.resolution (e.g., 224x224) in RGB like qysea_camera storage
                    if frame.shape[:2] != self.resolution:
                        resized = cv2.resize(frame, self.resolution, interpolation=cv2.INTER_AREA)
                    else:
                        resized = frame
                    # Store as RGB so camera modalities use the same channel order.
                    resized_rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
                    q = self.data_queues.get(queue_key)
                    if q is not None and not q.full():
                        q.put((resized_rgb.copy(), ts))

                # Update latest frame for display grid
                self.latest_ext_frames[queue_key] = frame.copy()

            except Exception as e:
                # On error, reset capture and retry
                try:
                    if cap is not None:
                        cap.release()
                except Exception:
                    pass
                cap = None
                time.sleep(0.1)

        # Cleanup when stopping
        try:
            if cap is not None:
                cap.release()
        except Exception:
            pass

    def _start_external_camera_threads(self):
        """Start background workers for all configured external cameras."""
        try:
            for queue_key, device_path in self.external_cameras.items():
                t = threading.Thread(target=self._external_camera_worker, args=(queue_key, device_path), daemon=True)
                t.start()
                self.external_threads.append(t)
            print("External camera workers started")
        except Exception as e:
            print(f"Failed to start external camera workers: {e}")

    def _load_detection_region(self):
        """Load the detection region mask for grasp success validation"""
        detection_region_path = os.path.join(os.path.dirname(__file__), "detection_region.png")
        try:
            if os.path.exists(detection_region_path):
                # Load as grayscale and convert to binary mask
                detection_img = cv2.imread(detection_region_path, cv2.IMREAD_GRAYSCALE)
                if detection_img is not None:
                    # Convert to binary mask where black pixels (0) are True (detection region)
                    self.detection_region = (detection_img == 0)
                    print(f"Detection region loaded: {np.sum(self.detection_region)} pixels in detection zone")
                else:
                    print(f"Warning: Could not load detection region image from {detection_region_path}")
            else:
                print(f"Warning: Detection region file not found at {detection_region_path}")
        except Exception as e:
            print(f"Error loading detection region: {e}")
            self.detection_region = None

    def _initialize_zarr(self):
        if os.path.exists(self.zarr_path):
            self.zarr_store = zarr.open(self.zarr_path, mode='a')
            if 'meta/episode_ends' in self.zarr_store:
                self.current_episode = len(self.zarr_store['meta/episode_ends'])
            
            # Create depth array if it doesn't exist (for backwards compatibility)
            if 'data/depth' not in self.zarr_store:
                # Match the size of existing camera data
                existing_camera_size = self.zarr_store['data/camera'].shape[0] if 'data/camera' in self.zarr_store else 0
                # Use proper format: single-channel float32 with optimal chunking and compression
                from numcodecs import Blosc
                depth_compressor = Blosc(cname='zstd', clevel=5, shuffle=Blosc.SHUFFLE)
                self.zarr_store['data/depth'] = zarr.zeros((existing_camera_size, *self.resolution), dtype=np.float32, 
                                                         chunks=(1, *self.resolution), compressor=depth_compressor)
            
            # Create qysea_camera array if it doesn't exist (for backwards compatibility)
            if 'data/qysea_camera' not in self.zarr_store:
                # Match the size of existing camera data
                existing_camera_size = self.zarr_store['data/camera'].shape[0] if 'data/camera' in self.zarr_store else 0
                # Use optimal compression and chunking for images
                # Register imagecodecs with numcodecs first
                import imagecodecs.numcodecs
                imagecodecs.numcodecs.register_codecs()
                from imagecodecs.numcodecs import Jpegxl
                # Use lossless JPEGXL for high quality data collection
                image_compressor = Jpegxl(lossless=True, effort=7)
                print("✅ Using JPEGXL lossless compression for images")
                
                self.zarr_store['data/qysea_camera'] = zarr.zeros((existing_camera_size, *self.resolution, 3), dtype=np.uint8, 
                                                                chunks=(1, *self.resolution, 3), compressor=image_compressor)
            # Create external camera arrays if they don't exist
            for ext_key in ['ext_back_left', 'ext_back_right', 'ext_front_left', 'ext_front_right']:
                z_key = f'data/{ext_key}'
                if z_key not in self.zarr_store:
                    # Match the size of existing camera data
                    existing_camera_size = self.zarr_store['data/camera'].shape[0] if 'data/camera' in self.zarr_store else 0
                    import imagecodecs.numcodecs
                    imagecodecs.numcodecs.register_codecs()
                    from imagecodecs.numcodecs import Jpegxl
                    image_compressor = Jpegxl(lossless=True, effort=7)
                    self.zarr_store[z_key] = zarr.zeros((existing_camera_size, *self.resolution, 3), dtype=np.uint8,
                                                        chunks=(1, *self.resolution, 3), compressor=image_compressor)
            
            # Create mask array if it doesn't exist (for backwards compatibility)
            if 'data/mask' not in self.zarr_store:
                # Match the size of existing camera data
                existing_camera_size = self.zarr_store['data/camera'].shape[0] if 'data/camera' in self.zarr_store else 0
                # Use optimal compression for boolean masks
                from numcodecs import Blosc
                mask_compressor = Blosc(cname='zstd', clevel=5, shuffle=Blosc.SHUFFLE)
                self.zarr_store['data/mask'] = zarr.zeros((existing_camera_size, *self.resolution), dtype=np.bool_, 
                                                        chunks=(1000, *self.resolution), compressor=mask_compressor)
                print(f"Created mask dataset with shape ({existing_camera_size}, {self.resolution[0]}, {self.resolution[1]})")
            
            # Create grasp_success array if it doesn't exist (stores final success - True if any attempt succeeded) 
            if 'meta/grasp_success' not in self.zarr_store:
                # Match the number of existing episodes
                num_episodes = len(self.zarr_store['meta/episode_ends']) if 'meta/episode_ends' in self.zarr_store else 0
                self.zarr_store['meta/grasp_success'] = zarr.zeros((num_episodes,), dtype=np.bool_, chunks=(100,))
            if 'meta/episode_type' not in self.zarr_store:
                num_episodes = len(self.zarr_store['meta/episode_ends']) if 'meta/episode_ends' in self.zarr_store else 0
                self.zarr_store['meta/episode_type'] = zarr.zeros((num_episodes,), dtype='|S32', chunks=(100,))
            if 'meta/episode_attempt' not in self.zarr_store:
                num_episodes = len(self.zarr_store['meta/episode_ends']) if 'meta/episode_ends' in self.zarr_store else 0
                self.zarr_store['meta/episode_attempt'] = zarr.zeros((num_episodes,), dtype=np.int32, chunks=(100,))
        else:
            self.zarr_store = zarr.open(self.zarr_path, mode='w')
            self.zarr_store.create_group('data')
            self.zarr_store.create_group('meta')
            
            # Set up optimal compressors
            from numcodecs import Blosc
            
            # For images: try JPEGXL first, fallback to optimized Blosc
            try:
                # Register imagecodecs with numcodecs first
                import imagecodecs.numcodecs
                imagecodecs.numcodecs.register_codecs()
                from imagecodecs.numcodecs import Jpegxl
                # Use lossless JPEGXL for highest quality during data collection
                image_compressor = Jpegxl(lossless=True, effort=7)
                print("✅ Using JPEGXL lossless compression for images")
            except ImportError:
                # Fallback to optimized Blosc with zstd
                image_compressor = Blosc(cname='zstd', clevel=3, shuffle=Blosc.SHUFFLE)
                print("⚠️  JPEGXL not available, using Blosc zstd for images")
            
            # For other data: optimized Blosc with zstd
            data_compressor = Blosc(cname='zstd', clevel=5, shuffle=Blosc.SHUFFLE)
            
            # Create arrays with optimal chunking and compression
            self.zarr_store['data/camera'] = zarr.zeros((0, *self.resolution, 3), dtype=np.uint8, 
                                                      chunks=(1, *self.resolution, 3), compressor=image_compressor)
            self.zarr_store['data/qysea_camera'] = zarr.zeros((0, *self.resolution, 3), dtype=np.uint8, 
                                                            chunks=(1, *self.resolution, 3), compressor=image_compressor)
            # External cameras datasets
            for ext_key in ['ext_back_left', 'ext_back_right', 'ext_front_left', 'ext_front_right']:
                self.zarr_store[f'data/{ext_key}'] = zarr.zeros((0, *self.resolution, 3), dtype=np.uint8,
                                                                chunks=(1, *self.resolution, 3), compressor=image_compressor)
            # Depth: single-channel float32 (not RGB!)
            self.zarr_store['data/depth'] = zarr.zeros((0, *self.resolution), dtype=np.float32, 
                                                     chunks=(1, *self.resolution), compressor=data_compressor)
            # Mask: single-channel boolean for SAM2 tracking masks
            self.zarr_store['data/mask'] = zarr.zeros((0, *self.resolution), dtype=np.bool_, 
                                                    chunks=(1000, *self.resolution), compressor=data_compressor)
            self.zarr_store['data/action'] = zarr.zeros((0, 14), dtype=np.float32, chunks=(1, 14), compressor=data_compressor)
            self.zarr_store['data/status'] = zarr.zeros((0, 3), dtype=np.float32, chunks=(1, 3), compressor=data_compressor)
            self.zarr_store['data/timestamps'] = zarr.zeros((0,), dtype=np.float64, chunks=(1,), compressor=data_compressor)
            self.zarr_store['meta/episode_ends'] = zarr.zeros((0,), dtype=np.int64, chunks=(1,), compressor=data_compressor)
            self.zarr_store['meta/grasp_success'] = zarr.zeros((0,), dtype=np.bool_, chunks=(1,), compressor=data_compressor)
            self.zarr_store['meta/episode_type'] = zarr.zeros((0,), dtype='|S32', chunks=(1,), compressor=data_compressor)
            self.zarr_store['meta/episode_attempt'] = zarr.zeros((0,), dtype=np.int32, chunks=(1,), compressor=data_compressor)

    # --- Auto Control Methods ---
    
    def start_auto_mode(self):
        """Establish persistent connection for auto mode with retry logic"""
        with self.connection_lock:
            if self.auto_mode and self.conn:
                print("Auto mode already active")
                return True

            for attempt in range(self.max_connection_attempts):
                try:
                    if self.conn:
                        self.conn.close()
                    
                    self.conn = Client(self.controller_address)
                    self.conn.send('set_mode_automatic')
                    
                    # Wait for acknowledgment with timeout
                    if self.conn.poll(timeout=2.0):
                        response = self.conn.recv()
                        if response == 'ack_automatic':  # Changed from 'mode_set_automatic'
                            self.auto_mode = True
                            print("Auto mode connection established")
                            return True
                    
                    # If no acknowledgment, still proceed but warn
                    self.auto_mode = True
                    print(f"Auto mode connection established (attempt {attempt + 1}) - no ack")
                    return True
                    
                except Exception as e:
                    print(f"Auto mode connection attempt {attempt + 1} failed: {e}")
                    if self.conn:
                        try:
                            self.conn.close()
                        except:
                            pass
                        self.conn = None
                    time.sleep(0.5)

            print("Failed to establish auto mode connection after all attempts")
            self.auto_mode = False
            return False

    def stop_auto_mode(self):
        """Close auto mode connection with proper cleanup"""
        with self.connection_lock:
            if not self.auto_mode:
                print("Auto mode already inactive")
                return
                
            self.auto_mode = False  # Set this first to stop control loop
            
            if self.conn:
                try:
                    self.conn.send('set_mode_manual')
                    # Brief wait for acknowledgment
                    time.sleep(0.1)
                    self.conn.close()
                    print("Auto mode connection closed")
                except Exception as e:
                    print(f"Error closing auto mode connection: {e}")
                finally:
                    self.conn = None

    def start_self_supervise_mode(self):
        """Start self-supervise mode for object centering"""
        # Ensure PD controller is available and properly initialized
        if not self.pd_controller:
            try:
                self.pd_controller = PDController()
            except Exception:
                return False
        
        # Check if we're currently tracking any objects
        if not hasattr(self.sam2_estimator, 'last_mask_dict') or len(self.sam2_estimator.last_mask_dict.labels) == 0:
            print("Self-supervise mode requires object tracking to be active. Press 't' to select an object first.")
            return False
            
        with self.connection_lock:
            if self.self_supervise_mode and self.conn:
                print("Self-supervise mode already active")
                return True

            # Stop auto mode if it's currently active
            if self.auto_mode:
                print("Transitioning from auto mode to self-supervise mode")
                self.auto_mode = False  # Stop auto mode first
            
            # Use similar connection logic as auto mode
            for attempt in range(self.max_connection_attempts):
                try:
                    if self.conn:
                        self.conn.close()
                    
                    self.conn = Client(self.controller_address)
                    self.conn.send('set_mode_automatic')
                    
                    # Wait for acknowledgment with timeout
                    if self.conn.poll(timeout=2.0):
                        response = self.conn.recv()
                        if response == 'ack_automatic':
                            self.self_supervise_mode = True
                            
                            # Reset dual-axis control state when starting
                            self._reset_dual_axis_control_state()
                            
                            # Initialize recording state
                            self.episode_recording_active = False
                            
                            print("Self-supervise mode connection established - will perform staged object centering with automatic recording")
                            return True
                    
                    # If no acknowledgment, still proceed but warn
                    self.self_supervise_mode = True
                    
                    # Reset dual-axis control state when starting
                    self._reset_dual_axis_control_state()
                    
                    # Initialize recording state
                    self.episode_recording_active = False
                    
                    print(f"Self-supervise mode connection established (attempt {attempt + 1}) - will perform staged object centering with automatic recording")
                    return True
                    
                except Exception as e:
                    print(f"Self-supervise mode connection attempt {attempt + 1} failed: {e}")
                    if self.conn:
                        try:
                            self.conn.close()
                        except:
                            pass
                        self.conn = None
                    time.sleep(0.5)

            print("Failed to establish self-supervise mode connection after all attempts")
            self.self_supervise_mode = False
            return False

    def _reset_dual_axis_control_state(self):
        """Reset dual-axis control state to prevent None errors"""
        if hasattr(self, 'pd_controller') and self.pd_controller:
            # Reset the dual-axis state in the controller
            self.pd_controller.dual_axis_state = {
                'x_alignment_settled': False,
                'enable_y_control': False
            }
            print("Dual-axis control state reset successfully")
        else:
            print("Warning: PD controller not available for state reset")

    def stop_self_supervise_mode(self):
        """Stop self-supervise mode and return to manual control"""
        with self.connection_lock:
            if not self.self_supervise_mode:
                print("Self-supervise mode already inactive")
                return
                
            self.self_supervise_mode = False  # Set this first to stop control loop
            
            # Reset robot actions when exiting self-supervise mode
            self.latest_robot_action = np.zeros(14, dtype=np.float32)
            
            # Stop any active recording
            if self.episode_recording_active and self.recording:
                self.stop_recording(episode_label=False)
                print("Stopped recording on self-supervise mode exit")
            
            # Reset dual-axis control state when stopping
            self._reset_dual_axis_control_state()
            
            if self.conn:
                try:
                    self.conn.send('set_mode_manual')
                    # Brief wait for acknowledgment
                    time.sleep(0.1)
                    self.conn.close()
                    print("Self-supervise mode connection closed - switched to manual control")
                except Exception as e:
                    print(f"Error closing self-supervise mode connection: {e}")
                finally:
                    self.conn = None

    def get_tracked_object_center(self):
        """Get the center of the currently tracked object from SAM2"""
        if not hasattr(self.sam2_estimator, 'object_centers') or len(self.sam2_estimator.object_centers) == 0:
            return None
            
        try:
            # Return the center of the first tracked object
            # In single object mode, there should typically be only one object
            first_center = next(iter(self.sam2_estimator.object_centers.values()))
            return first_center
            
        except Exception as e:
            print(f"Error getting tracked object center: {e}")
            return None

    def get_tracked_object_top_pixel(self):
        """Get the top pixel (minimum y-value) of the currently tracked object from SAM2 mask"""
        if not hasattr(self.sam2_estimator, 'last_mask_dict') or len(self.sam2_estimator.last_mask_dict.labels) == 0:
            return None
            
        try:
            # Get the first tracked object's mask
            first_obj_id = next(iter(self.sam2_estimator.last_mask_dict.labels.keys()))
            obj_info = self.sam2_estimator.last_mask_dict.labels[first_obj_id]
            
            # Extract the mask and find minimum y-value
            if hasattr(obj_info, 'mask') and obj_info.mask is not None:
                mask = obj_info.mask
                
                # Convert tensor to numpy if needed (handle CUDA tensors)
                if hasattr(mask, 'cpu'):
                    mask = mask.cpu().numpy()
                elif hasattr(mask, 'detach'):
                    mask = mask.detach().cpu().numpy() if mask.is_cuda else mask.detach().numpy()
                elif not isinstance(mask, np.ndarray):
                    mask = np.array(mask)
                
                # Ensure mask is boolean for np.where
                if mask.dtype != bool:
                    mask = mask > 0.5
                
                # Find all y-coordinates where mask is True
                y_coords = np.where(mask)[0]
                if len(y_coords) > 0:
                    top_pixel_y = int(np.min(y_coords))
                    return top_pixel_y
            return None
            
        except Exception as e:
            print(f"Error getting tracked object top pixel: {e}")
            return None

    def check_overshoot_prevention(self):
        """
        Check if overshoot prevention should be applied based on object top pixel position.
        Records timestamps for trimming recordings.
        Continues recording even if tracking is lost (unless overshoot started in Stage 7).
        
        Returns:
            tuple: (should_apply, action_override) where:
                - should_apply: bool indicating if override should be applied
                - action_override: float value for action[3] override (-0.5 or -1.0)
        """
        top_pixel = self.get_tracked_object_top_pixel()
        current_time = time.time()
        
        if top_pixel is None:
            # No tracking data available - keep overshoot active but stop applying override
            # This allows recording to continue even when tracking is lost
            if self.overshoot_active:
                if not hasattr(self, '_overshoot_tracking_lost_logged'):
                    print("[Overshoot Prevention] Tracking lost - maintaining overshoot state for recording")
                    self._overshoot_tracking_lost_logged = True
            return False, 0.0
        
        # Check if we should activate overshoot prevention
        if top_pixel >= self.overshoot_threshold_high:
            # High overshoot - apply strong backward movement
            if not self.overshoot_active:
                current_stage = getattr(self, 'supervise_stage', None)
                print(f"[Overshoot Prevention] ACTIVATED (HIGH) in Stage {current_stage} - top pixel: {top_pixel} >= {self.overshoot_threshold_high}")
                self.overshoot_active = True
                self.overshoot_activation_time = current_time
                self.overshoot_activation_stage = current_stage
                self.overshoot_release_time = None  # Reset release time
                # Clear tracking lost flag
                if hasattr(self, '_overshoot_tracking_lost_logged'):
                    delattr(self, '_overshoot_tracking_lost_logged')
            return True, -1.0
        elif top_pixel >= self.overshoot_threshold_medium:
            # Medium overshoot - apply moderate backward movement
            if not self.overshoot_active:
                current_stage = getattr(self, 'supervise_stage', None)
                print(f"[Overshoot Prevention] ACTIVATED (MEDIUM) in Stage {current_stage} - top pixel: {top_pixel} >= {self.overshoot_threshold_medium}")
                self.overshoot_active = True
                self.overshoot_activation_time = current_time
                self.overshoot_activation_stage = current_stage
                self.overshoot_release_time = None  # Reset release time
                # Clear tracking lost flag
                if hasattr(self, '_overshoot_tracking_lost_logged'):
                    delattr(self, '_overshoot_tracking_lost_logged')
            return True, -0.75
        elif top_pixel < self.overshoot_release_threshold and self.overshoot_active:
            # Release overshoot prevention - tracking is back
            print(f"[Overshoot Prevention] RELEASED - top pixel: {top_pixel} < {self.overshoot_release_threshold}")
            if self.overshoot_release_time is None:
                self.overshoot_release_time = current_time
            self.overshoot_active = False
            # Clear tracking lost flag
            if hasattr(self, '_overshoot_tracking_lost_logged'):
                delattr(self, '_overshoot_tracking_lost_logged')
            return False, 0.0
        elif self.overshoot_active:
            # Stay in overshoot prevention zone (between release and activation thresholds)
            # Determine which override to apply based on current position
            if top_pixel >= self.overshoot_threshold_high:
                return True, -1.0
            else:
                return True, -0.75
        
        # No overshoot condition
        return False, 0.0

    def _reset_dual_axis_control_state(self):
        """Reset stage-based control state variables"""
        # Legacy state variables (for compatibility)
        self.x_alignment_settled = False
        self.enable_y_control = False
        self.x_settled_time = 0.0
        self.y_control_first_activation = True
        
        # Reset overshoot prevention
        self.overshoot_active = False
        self.overshoot_activation_time = None
        self.overshoot_release_time = None
        self.overshoot_activation_stage = None
        if hasattr(self, '_last_overshoot_log'):
            delattr(self, '_last_overshoot_log')
        if hasattr(self, '_overshoot_tracking_lost_logged'):
            delattr(self, '_overshoot_tracking_lost_logged')
        if hasattr(self, '_overshoot_tracking_loss_episode_logged'):
            delattr(self, '_overshoot_tracking_loss_episode_logged')
        
        # Reset stage tracking
        self.supervise_stage = 4  # Skip stages 1-3, start directly at stage 4
        self.stage_start_time = time.time()
        self.stage_settled_time = 0.0
        # Clear Stage 4→5 rollover flag
        if hasattr(self, '_stage4to5_rollover_in_progress'):
            try:
                delattr(self, '_stage4to5_rollover_in_progress')
            except Exception:
                self._stage4to5_rollover_in_progress = False
        
        # Reset Stage 4 variables
        self.gripper_closing = False
        self.gripper_start_time = 0.0
        self.depth_threshold_settled_time = 0.0
        if hasattr(self, '_gripper_completion_logged'):
            delattr(self, '_gripper_completion_logged')
        if hasattr(self, '_gripper_completion_logged_stage3'):
            delattr(self, '_gripper_completion_logged_stage3')
        
        # Reset Stage 5 variables
        self.dragging = False
        self.drag_start_time = 0.0
        
        # Reset Stage 6 variables
        self.regrasp_gripper_opening = False
        self.regrasp_gripper_open_start_time = 0.0
        self.regrasp_gripper_closing = False
        self.regrasp_gripper_start_time = 0.0
        self.regrasp_forward_start_time = 0.0
        self.regrasp_dragging = False
        self.regrasp_drag_start_time = 0.0
        
        # Reset Stage 7 variables
        self.gripper_opening = False
        self.gripper_open_start_time = 0.0
        self.reset_depth_settled_time = 0.0
        self.reset_target_compass = None
        self.reset_compass_settled_time = 0.0
        self.compass_alignment_active = False
        if hasattr(self, 'reset_pitch_settled_time'):
            self.reset_pitch_settled_time = 0.0
        
        # Reset episode timing
        self.episode_start_time = time.time()  # Track episode start time for timeout
        
        # Reset regrasp tracking
        self.current_regrasp_attempt = 0  # Reset to initial grasp attempt
        self.regrasp_cycle_stage = "initial_grasp"  # Reset to initial grasp stage
        
        # Reset object selection timing
        self.object_selection_complete_time = 0.0
        if hasattr(self, '_delay_logged'):
            delattr(self, '_delay_logged')
        if hasattr(self, '_delay_log_time'):
            delattr(self, '_delay_log_time')
        
        # Clear all stage-specific previous error variables
        stage_error_attrs = [
            '_prev_error_x_stage1', '_prev_error_x_stage3', '_prev_error_x_stage4',
            '_prev_error_depth_stage3', '_prev_error_reset_depth', '_prev_error_compass'
        ]
        for attr in stage_error_attrs:
            if hasattr(self, attr):
                delattr(self, attr)
        
        # Clear validation flags and logging attributes
        validation_attrs = ['_stage5_grasp_validated', '_stage6_regrasp_validated', '_drag_skipped_logged', '_stage1_timeout_logged']
        for attr in validation_attrs:
            if hasattr(self, attr):
                delattr(self, attr)
        
        stage7_logging_attrs = [
            '_neutral_period_logged', '_pitch_control_logged', '_pitch_tolerance_logged',
            '_pitch_settled_logged', '_compass_settled_logged'
        ]
        for attr in stage7_logging_attrs:
            if hasattr(self, attr):
                delattr(self, attr)
        
        # Reset PD controller dual-axis state - this will reset x_was_settled
        if hasattr(self.pd_controller, 'dual_axis_state'):
            self.pd_controller.dual_axis_state = None
        
        print("Stage-based control state reset - Starting at Stage 4 (X+Forward+Gripper)")

    def _send_action_to_controller(self, action):
        """Send action to controller subprocess with error handling"""
        with self.connection_lock:
            if not self.conn or not (self.auto_mode or self.self_supervise_mode):
                return False
            
            try:
                # Store the CLEAN robot action for recording purposes (before noise)
                self.latest_robot_action = action.copy()
                
                # Create a copy for sending with potential noise added
                action_to_send = action.copy()
                
                # Add noise for self-supervise mode in specific stages
                if self.self_supervise_mode:
                    # Add x_control noise (±0.02) for stages 1-6
                    if hasattr(self, 'supervise_stage') and 1 <= self.supervise_stage <= 6:
                        x_noise = random.uniform(-0.02, 0.02)
                        action_to_send[0] += x_noise
                        # Clip to maintain valid range
                        action_to_send[0] = np.clip(action_to_send[0], -1.0, 1.0)
                    
                    # Add y_control noise (±0.1) for stage 2 only
                    if hasattr(self, 'supervise_stage') and self.supervise_stage == 2:
                        y_noise = random.uniform(-0.1, 0.1)
                        action_to_send[3] += y_noise
                        # Clip to maintain valid range
                        action_to_send[3] = np.clip(action_to_send[3], -1.0, 1.0)
                
                action_json = json.dumps(action_to_send.tolist())
                self.conn.send(action_json)
                return True
            except Exception as e:
                print(f"Failed to send action to controller: {e}")
                # Don't immediately stop auto mode, let retry logic handle it
                return False

    # --- Staged Self-Supervise Control Methods ---
    
    def _compute_x_control(self, object_center, stage_suffix="", kp_x=0.75, kd_x=0.75):
        """Compute X-axis control (horizontal alignment) - used by all stages"""
        error_x = self.target_align - object_center[0]

        # Calculate derivative with stage-specific previous error storage
        prev_error_attr = f'_prev_error_x{stage_suffix}'
        if hasattr(self, prev_error_attr):
            error_x_derivative = error_x - getattr(self, prev_error_attr)
        else:
            error_x_derivative = 0
        setattr(self, prev_error_attr, error_x)
        
        # PD control output
        x_control = kp_x * error_x + kd_x * error_x_derivative
        x_settled = abs(error_x) < self.x_settle_threshold
        
        return x_control, x_settled, error_x
    
    def _compute_compass_control(self, target_compass, kp_compass=2.0, kd_compass=0.85):
        """Compute compass control for alignment (action[0])"""
        # Calculate shortest angular error (handle wrapping around 360 degrees)
        error_compass = -(target_compass - self.current_compass)
        if error_compass > 180:
            error_compass -= 360
        elif error_compass < -180:
            error_compass += 360
        
        # Calculate derivative with stage-specific previous error storage
        if hasattr(self, '_prev_error_compass'):
            error_compass_derivative = error_compass - self._prev_error_compass
        else:
            error_compass_derivative = 0
        self._prev_error_compass = error_compass
        
        # PD control output
        compass_control = kp_compass * error_compass + kd_compass * error_compass_derivative
        compass_settled = abs(error_compass) < self.reset_compass_settle_threshold
        
        return compass_control, compass_settled, error_compass
    
    def _execute_stage1_control(self, object_center):
        """Stage 1: X-alignment only"""
        # X-axis control
        x_control, x_settled, error_x = self._compute_x_control(object_center, "_stage1")
        
        # Stage 1 completion criteria: X-axis settled
        stage_ready_to_advance = x_settled
        
        return {
            'x_control': x_control,
            'y_control': 0,
            'depth_control': 0,
            'forward_control': 0,
            'gripper_control': 0,
            'x_settled': x_settled,
            'x_error': error_x,
            'stage_ready_to_advance': stage_ready_to_advance
        }
    
    def _execute_stage2_control(self, object_center):
        """Stage 2: X and Y alignment (dual-axis)"""
        # Use the existing enhanced dual-axis control for X and Y
        control_result = self.pd_controller.enhanced_dual_axis_control(
            current_center=object_center,
            target_x=self.target_align,
            target_y=self.target_y_align,
            x_threshold=20,
            y_threshold=20,
            settle_duration=0.25,
            kp_x=1.0,  # Horizontal alignment proportional gain
            kd_x=0.55,  # Horizontal alignment derivative gain
            kp_y=6.65,  # Forward/backward proportional gain 
            kd_y=4.7   # Forward/backward derivative gain
        )
        
        # Calculate errors for consistency
        error_x = self.target_align - object_center[0]
        error_y = self.target_y_align - object_center[1]
        
        # Add 20-second timeout for Stage 2
        import time
        current_time = time.time()
        stage2_timeout_duration = 20.0  # 20 seconds timeout for Stage 2
        stage2_elapsed_time = current_time - self.stage_start_time
        stage2_timeout_reached = stage2_elapsed_time >= stage2_timeout_duration
        
        if stage2_timeout_reached and not hasattr(self, '_stage2_timeout_logged'):
            print(f"Stage 2: 20-second timeout reached ({stage2_elapsed_time:.1f}s) - forcing advance to Stage 3")
            self._stage2_timeout_logged = True
        
        # Stage 2 completion criteria: Both X and Y settled and Y control enabled OR timeout reached
        x_settled = control_result['x_settled']
        y_settled = abs(error_y) < 20
        stage_ready_to_advance = (x_settled and y_settled and control_result['enable_y']) or stage2_timeout_reached
        
        return {
            'x_control': control_result['x_control'],
            'y_control': control_result['y_control'],
            'depth_control': 0,
            'forward_control': 0,
            'gripper_control': 0,
            'x_settled': x_settled,
            'y_settled': y_settled,
            'x_error': error_x,
            'y_error': error_y,
            'enable_y': control_result['enable_y'],
            'stage_ready_to_advance': stage_ready_to_advance
        }
    
    def _execute_stage3_control(self, object_center):
        """Stage 3: X alignment + depth control to reach target y-pixel + gripper closing when depth indicates close proximity for 1s"""
        # X-axis control with Stage 3 specific tuned gains
        # Stage 3 tuned gains: higher kp for more responsive alignment during depth control,
        # slightly lower kd to reduce oscillation when both X and depth are being controlled
        kp_x_stage3 = 0.9
        kd_x_stage3 = 0.85
        
        x_control, x_settled, error_x = self._compute_x_control(
            object_center, "_stage3", kp_x=kp_x_stage3, kd_x=kd_x_stage3
        )
        
        # Depth control (action[1]) to reach target_depth_y
        error_depth = self.target_depth_y - object_center[1]
        kp_depth = 2.0  # Depth control proportional gain
        kd_depth = 4.0  # Depth control derivative gain
        
        if hasattr(self, '_prev_error_depth_stage3'):
            error_depth_derivative = error_depth - self._prev_error_depth_stage3
        else:
            error_depth_derivative = 0
        self._prev_error_depth_stage3 = error_depth
        
        depth_control = kp_depth * error_depth + kd_depth * error_depth_derivative
        depth_settled = abs(error_depth) < self.depth_settle_threshold
        
        # Depth sensing for proximity detection with 1-second threshold requirement
        object_is_close, depth_value = self._check_depth_threshold_with_timing()
        
        # Gripper control logic
        gripper_control = 0.0
        current_time = time.time()
        
        if object_is_close and not self.gripper_closing:
            # Object is close for required duration, start gripper closing
            self.gripper_closing = True
            self.gripper_start_time = current_time
            gripper_control = 1.0  # Close gripper
            print("Stage 3: Object detected close for 1s - starting gripper closure")
        elif self.gripper_closing:
            # Continue gripper closing for specified duration
            elapsed_time = current_time - self.gripper_start_time
            if elapsed_time < self.gripper_close_duration:
                gripper_control = 1.0  # Keep gripper closing
            else:
                gripper_control = 0.0  # Stop gripper command - let it go neutral
                if not hasattr(self, '_gripper_completion_logged_stage3'):
                    print("Stage 3: Gripper closure completed - going neutral")
                    self._gripper_completion_logged_stage3 = True
        
        # Stage 3 completion criteria: Both X and depth settled OR gripper has completed closing OR 7-second timeout
        gripper_completed = (self.gripper_closing and 
                           (current_time - self.gripper_start_time) >= self.gripper_close_duration)
        
        # Add 7-second timeout for Stage 3
        stage3_timeout_duration = 7.0  # 7 seconds timeout for Stage 3
        stage3_elapsed_time = current_time - self.stage_start_time
        stage3_timeout_reached = stage3_elapsed_time >= stage3_timeout_duration
        
        if stage3_timeout_reached and not hasattr(self, '_stage3_timeout_logged'):
            print(f"Stage 3: 7-second timeout reached ({stage3_elapsed_time:.1f}s) - forcing advance to Stage 4")
            self._stage3_timeout_logged = True
        
        stage_ready_to_advance = (x_settled and depth_settled) or gripper_completed or stage3_timeout_reached
        return {
            'x_control': x_control,
            'y_control': 0,
            'depth_control': depth_control if not self.gripper_closing else 0,  # Stop depth control when gripping
            'forward_control': 0,
            'gripper_control': gripper_control,
            'x_settled': x_settled,
            'depth_settled': depth_settled,
            'x_error': error_x,
            'depth_error': error_depth,
            'object_is_close': object_is_close,
            'gripper_closing': self.gripper_closing,
            'depth_value': depth_value,
            'stage_ready_to_advance': stage_ready_to_advance
        }
    
    def _apply_pitch_correction(self, stage_name):
        """Apply pitch correction with logging for specified stage"""
        pitch_needs_correction = self.current_pitch >= -0.037
        pitch_acceptable_for_forward = self.current_pitch <= -0.037
        
        logging_attr = f'_{stage_name}_pitch_correction_logged'
        
        if pitch_needs_correction:
            depth_control = 0.25
            if not hasattr(self, logging_attr):
                print(f"{stage_name}: Pitch correction active - current pitch: {self.current_pitch:.3f}, applying upward movement")
                setattr(self, logging_attr, True)
        else:
            depth_control = 0.0
            if hasattr(self, logging_attr):
                print(f"{stage_name}: Pitch correction complete - current pitch: {self.current_pitch:.3f}")
                delattr(self, logging_attr)
        
        return depth_control, pitch_needs_correction, pitch_acceptable_for_forward

    def _execute_stage4_control(self, object_center):
        """Stage 4: X-alignment + pitch correction + forward movement until depth proximity triggers gripper"""
        # X-axis control for horizontal alignment
        x_control, x_settled, error_x = self._compute_x_control(object_center, "_stage4", kp_x = 0.9, kd_x = 0.85)
        
        # Apply pitch correction
        depth_control, _pitch_needs_correction, pitch_acceptable_for_forward = self._apply_pitch_correction("Stage 4")
        
        # Check proximity using depth estimation
        object_is_close, depth_value = self._check_depth_threshold_with_timing()
        
        # Check for timeout
        current_time = time.time()
        stage4_elapsed_time = current_time - self.stage_start_time
        stage4_timeout_reached = stage4_elapsed_time >= 12.0
        
        # Forward movement control
        forward_control = 0.22 if (pitch_acceptable_for_forward and not object_is_close and not self.gripper_closing and not stage4_timeout_reached) else 0.0
        
        # Gripper control logic
        gripper_control = 0.0
        
        if (object_is_close or stage4_timeout_reached) and not self.gripper_closing and pitch_acceptable_for_forward:
            # Start gripper closing
            self.gripper_closing = True
            self.gripper_start_time = current_time
            gripper_control = 1.0
            if stage4_timeout_reached:
                print(f"Stage 4: 12-second timeout reached ({stage4_elapsed_time:.1f}s) - starting gripper closure")
            else:
                print("Stage 4: Object detected close for 1s - starting gripper closure")
        elif self.gripper_closing:
            # Continue gripper closing
            elapsed_time = current_time - self.gripper_start_time
            if elapsed_time < self.gripper_close_duration:
                gripper_control = 1.0
            else:
                gripper_control = 0.0
                if not hasattr(self, '_gripper_completion_logged'):
                    print("Stage 4: Gripper closure completed - going neutral")
                    self._gripper_completion_logged = True
        
        # Stage completion check
        stage_ready_to_advance = (self.gripper_closing and 
                                 (current_time - self.gripper_start_time) >= self.gripper_close_duration)
        
        return {
            'x_control': x_control,
            'y_control': 0,
            'depth_control': depth_control,  
            'forward_control': forward_control,
            'gripper_control': gripper_control,
            'x_settled': x_settled,
            'x_error': error_x,
            'object_is_close': object_is_close,
            'gripper_closing': self.gripper_closing,
            'depth_value': depth_value,
            'stage_ready_to_advance': stage_ready_to_advance
        }
    
    def _execute_stage5_control(self):
        """Stage 5: Validate grasp success and drag backwards if successful"""
        current_time = time.time()
        
        # Wait for recording rollover to complete before starting any Stage 5 logic
        if hasattr(self, '_stage4to5_rollover_in_progress') and getattr(self, '_stage4to5_rollover_in_progress', False):
            # Rollover still in progress, wait
            if not hasattr(self, '_stage5_waiting_for_rollover_logged'):
                print("[Stage 5 Control] Waiting for Stage 4→5 rollover to complete")
                self._stage5_waiting_for_rollover_logged = True
            return {
                'x_control': 0,
                'y_control': 0,
                'depth_control': 0,
                'forward_control': 0,
                'gripper_control': 0,
                'stage_ready_to_advance': False
            }
        
        # Log rollover completion once
        if not hasattr(self, '_stage5_rollover_complete_logged'):
            print("[Stage 5 Control] Rollover completed, proceeding with Stage 5 logic")
            self._stage5_rollover_complete_logged = True
        
        # Validate grasp once for determining whether to start drag
        # This happens AFTER recording rollover is complete
        if not hasattr(self, '_stage5_grasp_validated'):
            print("[Stage 5 Control] Performing grasp validation")
            grasp_success = self.validate_grasp_success()
            self._stage5_initial_grasp_check = grasp_success  # Store for drag decision, but don't set final success yet
            self._stage5_grasp_validated = True
            
            if grasp_success:
                # Reflect initial validation success in episode state for any fallback decisions
                self.current_episode_grasp_success = True
                print("Stage 5: Grasp validation successful - proceeding with drag")
            else:
                print("Stage 5: Grasp validation failed - skipping drag phase")
                # If initial grasp failed, we can set the final result immediately
                self.current_episode_grasp_success = False
        
        # Start dragging if grasp was successful AND recording is active
        # Only start drag when validation recording is ready
        if not self.dragging and self._stage5_initial_grasp_check:
            # Check if recording is active (validation recording should have started)
            if self.episode_recording_active and self.recording:
                self.dragging = True
                self.drag_start_time = current_time
                print("[Stage 5 Control] Recording confirmed active, starting drag phase")
                print("Stage 5: Starting drag phase - moving backwards for 2.0 seconds")
            else:
                # Wait for recording to be ready with a short grace period
                if not hasattr(self, '_stage5_wait_for_recording_start_time'):
                    self._stage5_wait_for_recording_start_time = current_time
                wait_elapsed = current_time - getattr(self, '_stage5_wait_for_recording_start_time', current_time)

                if not hasattr(self, '_stage5_waiting_for_recording_logged'):
                    print(f"[Stage 5 Control] Waiting for validation recording (recording_active={self.episode_recording_active}, recording={self.recording})")
                    self._stage5_waiting_for_recording_logged = True

                # If we've waited long enough, attempt to auto-start recording as a fallback
                if wait_elapsed >= self.stage5_recording_grace_period:
                    if not hasattr(self, '_stage5_attempted_autostart_recording'):
                        try:
                            if not self.episode_recording_active:
                                print("[Stage 5 Control] Grace period elapsed - attempting to auto-start validation recording")
                                self.start_recording(
                                    episode_type='validation_initial_drag',
                                    attempt_index=self.current_regrasp_attempt
                                )
                                print("[Stage 5 Control] Auto-started validation recording")
                        except Exception as e:
                            print(f"[Stage 5 Control] Failed to auto-start validation recording: {e}")
                        finally:
                            self._stage5_attempted_autostart_recording = True

                    # Regardless of recording state, proceed to drag to avoid deadlock
                    self.dragging = True
                    self.drag_start_time = current_time
                    print("[Stage 5 Control] Proceeding with drag after grace period")
                else:
                    # Keep waiting until grace period elapses
                    return {
                        'x_control': 0,
                        'y_control': 0,
                        'depth_control': 0,
                        'forward_control': 0,
                        'gripper_control': 0,
                        'stage_ready_to_advance': False
                    }
        
        # Drag control logic
        if self._stage5_initial_grasp_check and self.dragging:
            elapsed_time = current_time - self.drag_start_time
            drag_complete = elapsed_time >= self.drag_duration
            backward_control = -1.0 if not drag_complete else 0.0
            
            if drag_complete and not hasattr(self, '_drag_completion_logged'):
                print("Stage 5: Drag phase completed")
                self._drag_completion_logged = True
        else:
            # Skip drag if grasp failed
            backward_control = 0.0
            drag_complete = True
            if not hasattr(self, '_drag_skipped_logged'):
                print("Stage 5: Drag phase skipped due to failed grasp")
                self._drag_skipped_logged = True
        
        return {
            'x_control': 0,
            'y_control': 0,
            'depth_control': 0,
            'forward_control': backward_control,
            'gripper_control': 0,
            'stage_ready_to_advance': drag_complete
        }
    
    def _execute_stage7_control(self):
        """Stage 7: Reset sequence - neutral period → gripper open → depth control → pitch control → compass alignment → object selection"""
        current_time = time.time()
        
        # Phase 0: Initial neutral period
        neutral_period_duration = 1.0
        stage_elapsed_time = current_time - self.stage_start_time
        
        if stage_elapsed_time < neutral_period_duration:
            gripper_control = 0.0
            if not hasattr(self, '_neutral_period_logged'):
                print("Stage 7: Neutral period - allowing gripper to settle before opening")
                self._neutral_period_logged = True
        else:
            # Phase 1: Gripper opening
            if not self.gripper_opening:
                self.gripper_opening = True
                self.gripper_open_start_time = current_time
                gripper_control = 1.0
                print("Stage 7: Starting gripper opening phase")
            else:
                elapsed_time = current_time - self.gripper_open_start_time
                if elapsed_time < self.gripper_open_duration:
                    gripper_control = 1.0
                else:
                    gripper_control = 0.0
        
        # Phase 2: Depth control to reset target
        error_depth = -(self.reset_target_depth - self.current_depth)
        kp_depth = 3.0
        kd_depth = 2.5
        
        if hasattr(self, '_prev_error_reset_depth'):
            error_depth_derivative = error_depth - self._prev_error_reset_depth
        else:
            error_depth_derivative = 0
        self._prev_error_reset_depth = error_depth
        
        depth_control = kp_depth * error_depth + kd_depth * error_depth_derivative
        depth_settled = abs(error_depth) < self.reset_depth_settle_threshold
        
        # Track depth settlement duration
        if depth_settled:
            if self.reset_depth_settled_time == 0.0:
                self.reset_depth_settled_time = current_time
                depth_settle_ready = False
            else:
                elapsed_settle_time = current_time - self.reset_depth_settled_time
                depth_settle_ready = elapsed_settle_time >= self.reset_depth_settle_duration
        else:
            self.reset_depth_settled_time = 0.0
            depth_settle_ready = False
        
        # Phase 3: Pitch control (after depth settles)
        pitch_control = 0.0
        pitch_settled = False
        pitch_settle_ready = False
        error_pitch = 0.0
        
        if depth_settle_ready:
            error_pitch = self.target_pitch - self.current_pitch
            pitch_needs_adjustment = abs(error_pitch) > 0.01
            
            if pitch_needs_adjustment:
                pitch_control = self.pitch_controller.compute_action(self.current_pitch, self.target_pitch)
                pitch_settled = abs(error_pitch) < 0.006
                
                if not hasattr(self, '_pitch_control_logged'):
                    print(f"Stage 7: Pitch adjustment needed - current: {self.current_pitch:.3f}, target: {self.target_pitch:.3f}")
                    self._pitch_control_logged = True
            else:
                pitch_control = 0.0
                pitch_settled = True
                
                if not hasattr(self, '_pitch_tolerance_logged'):
                    print(f"Stage 7: Pitch within tolerance - current: {self.current_pitch:.3f}, target: {self.target_pitch:.3f}")
                    self._pitch_tolerance_logged = True
            
            # Track pitch settlement duration
            if pitch_settled:
                if not hasattr(self, 'reset_pitch_settled_time'):
                    self.reset_pitch_settled_time = 0.0
                    
                if self.reset_pitch_settled_time == 0.0:
                    self.reset_pitch_settled_time = current_time
                    pitch_settle_ready = False
                else:
                    elapsed_settle_time = current_time - self.reset_pitch_settled_time
                    pitch_settle_ready = elapsed_settle_time >= self.reset_compass_settle_duration
                    
                    if pitch_settle_ready and not hasattr(self, '_pitch_settled_logged'):
                        print(f"Stage 7: Pitch control completed at {self.current_pitch:.3f}")
                        self._pitch_settled_logged = True
            else:
                if hasattr(self, 'reset_pitch_settled_time'):
                    self.reset_pitch_settled_time = 0.0
                pitch_settle_ready = False
        else:
            pitch_settle_ready = False
        
        # Phase 4: Compass alignment (after depth and pitch settle)
        compass_control = 0.0
        compass_settled = False
        compass_settle_ready = False
        error_compass = 0.0
        
        if depth_settle_ready and pitch_settle_ready:
            # Initialize compass target
            if self.reset_target_compass is None:
                def angular_distance(angle1, angle2):
                    diff = abs(angle1 - angle2)
                    return min(diff, 360 - diff)
                
                option_30 = 30.0
                option_190 = 190.0
                
                distance_to_30 = angular_distance(self.current_compass, option_30)
                distance_to_190 = angular_distance(self.current_compass, option_190)
                
                # Choose the furthest option
                if distance_to_30 > distance_to_190:
                    self.reset_target_compass = option_30
                    print(f"Stage 7: Current compass {self.current_compass:.1f}° - selecting 30° (distance: {distance_to_30:.1f}°)")
                else:
                    self.reset_target_compass = option_190
                    print(f"Stage 7: Current compass {self.current_compass:.1f}° - selecting 190° (distance: {distance_to_190:.1f}°)")
                
                self.compass_alignment_active = True
                print(f"Stage 7: Depth settled - starting compass alignment to {self.reset_target_compass:.0f}°")
            
            # Execute compass control
            if self.compass_alignment_active:
                compass_control, compass_settled, error_compass = self._compute_compass_control(self.reset_target_compass)
                
                # Track compass settlement duration
                if compass_settled:
                    if self.reset_compass_settled_time == 0.0:
                        self.reset_compass_settled_time = current_time
                        compass_settle_ready = False
                    else:
                        elapsed_settle_time = current_time - self.reset_compass_settled_time
                        compass_settle_ready = elapsed_settle_time >= self.reset_compass_settle_duration
                        if compass_settle_ready and not hasattr(self, '_compass_settled_logged'):
                            print(f"Stage 7: Compass alignment completed at {self.current_compass:.1f}°")
                            self._compass_settled_logged = True
                else:
                    self.reset_compass_settled_time = 0.0
                    compass_settle_ready = False
        
        # Phase 5: Check completion status
        if self.gripper_opening:
            elapsed_time = current_time - self.gripper_open_start_time
            gripper_complete = (elapsed_time >= self.gripper_open_duration)
        else:
            gripper_complete = False
        
        stage_ready_to_advance = gripper_complete and depth_settle_ready and pitch_settle_ready and compass_settle_ready
        
        return {
            'x_control': compass_control,
            'y_control': 0,
            'depth_control': depth_control,
            'forward_control': 0,
            'pitch_control': pitch_control,
            'gripper_control': gripper_control,
            'depth_settled': depth_settled,
            'depth_error': error_depth,
            'pitch_settled': pitch_settled,
            'pitch_error': error_pitch,
            'compass_settled': compass_settled,
            'compass_error': error_compass,
            'gripper_opening': self.gripper_opening,
            'gripper_complete': gripper_complete,
            'depth_settle_ready': depth_settle_ready,
            'pitch_settle_ready': pitch_settle_ready,
            'compass_settle_ready': compass_settle_ready,
            'stage_ready_to_advance': stage_ready_to_advance
        }

    def _execute_stage6_control(self, object_center):
        """Stage 6: Regrasp sequence - gripper release → movement sequence → forward approach → gripper close → drag"""
        current_time = time.time()
        _stage_elapsed_time = current_time - self.stage_start_time
        
        # Movement timing parameters
        backward_duration = 3.5
        left_start = 1.5
        left_end = 2.5
        right_start = 2.5
        right_end = 3.5
        
        # Phase 1: Gripper release
        gripper_control = 0.0
        gripper_complete = False
        
        if not self.regrasp_gripper_opening:
            self.regrasp_gripper_opening = True
            self.regrasp_gripper_open_start_time = current_time
            print("Stage 6: Starting gripper release for regrasp")
        
        if self.regrasp_gripper_opening:
            gripper_elapsed = current_time - self.regrasp_gripper_open_start_time
            if gripper_elapsed < self.gripper_open_duration:
                gripper_control = 1.0
            else:
                gripper_control = 0.0
                gripper_complete = True
                if not hasattr(self, '_regrasp_gripper_open_logged'):
                    print(f"Stage 6: Gripper opening complete after {gripper_elapsed:.1f}s")
                    self._regrasp_gripper_open_logged = True
        
        # Phase 2-5: Movement sequence (after gripper opens)
        x_control = 0.0
        x_settled = False
        error_x = 0.0
        y_control = 0.0
        forward_control = 0.0
        depth_control = 0.0
        left_right_control = 0.0
        movement_phase_complete = False
        
        # Provide x-alignment even during gripper opening
        if not gripper_complete and object_center is not None:
            # Compute X control early so action[0] can align while the gripper is reopening
            x_control, x_settled, error_x = self._compute_x_control(object_center, "_regrasp")

        if gripper_complete:
            # Continuous X-alignment
            x_control, x_settled, error_x = self._compute_x_control(object_center, "_regrasp")
            
            # Use timing relative to gripper opening to avoid drift from any prior delays
            gripper_elapsed_for_movement = current_time - self.regrasp_gripper_open_start_time
            movement_elapsed = max(0.0, gripper_elapsed_for_movement - self.gripper_open_duration)
            
            # Check if object center y-coordinate is below threshold to skip backward movement
            skip_backward_movement = object_center is not None and object_center[1] < 140
            
            if skip_backward_movement and not hasattr(self, '_backward_movement_skipped_logged'):
                print(f"Stage 6: Object y-coordinate ({object_center[1]:.1f}) < 140 - skipping backward movement sequence")
                self._backward_movement_skipped_logged = True
            
            if movement_elapsed < backward_duration and not skip_backward_movement:
                # Backward movement with left/right sequence
                forward_control = -0.47
                
                if left_start <= movement_elapsed < left_end:
                    left_right_control = -1.0
                    if not hasattr(self, '_regrasp_left_logged'):
                        print(f"Stage 6: Starting left movement ({left_end - left_start:.1f}s)")
                        self._regrasp_left_logged = True
                elif right_start <= movement_elapsed < right_end:
                    left_right_control = 1.0
                    if not hasattr(self, '_regrasp_right_logged'):
                        print(f"Stage 6: Starting right movement ({right_end - right_start:.1f}s)")
                        self._regrasp_right_logged = True
                
                if not hasattr(self, '_regrasp_backward_logged'):
                    print(f"Stage 6: Starting backward movement ({backward_duration:.1f}s)")
                    self._regrasp_backward_logged = True
                    
            elif (movement_elapsed < backward_duration + 1.0 and not skip_backward_movement) or (skip_backward_movement and movement_elapsed < 1.0):
                # Downward movement
                forward_control = 0.0
                depth_control = -0.75
                if not hasattr(self, '_regrasp_down_logged'):
                    print("Stage 6: Starting downward movement (1.0s)")
                    self._regrasp_down_logged = True
            else:
                # Forward approach with pitch correction (similar to Stage 4)
                if not hasattr(self, '_regrasp_forward_logged'):
                    print("Stage 6: Starting pitch correction and forward movement phase")
                    self._regrasp_forward_logged = True
                    self.regrasp_forward_start_time = current_time
                
                if not hasattr(self, 'regrasp_forward_start_time'):
                    self.regrasp_forward_start_time = current_time
                
                forward_phase_elapsed = current_time - self.regrasp_forward_start_time
                forward_timeout_reached = forward_phase_elapsed >= 25.0
                
                # Pitch correction logic
                depth_control, _pitch_needs_correction, pitch_acceptable_for_forward = self._apply_pitch_correction("Stage 6")
                
                # Proximity detection
                object_is_close, _depth_value = self._check_depth_threshold_with_timing()
                
                # Forward movement
                forward_control = 0.30 if (pitch_acceptable_for_forward and not object_is_close and not self.regrasp_gripper_closing and not forward_timeout_reached) else 0.0
                
                # Gripper closing logic
                if (object_is_close or forward_timeout_reached) and not self.regrasp_gripper_closing and pitch_acceptable_for_forward:
                    self.regrasp_gripper_closing = True
                    self.regrasp_gripper_start_time = current_time
                    if forward_timeout_reached:
                        print(f"Stage 6: 25-second forward timeout reached ({forward_phase_elapsed:.1f}s) - starting gripper closing")
                    else:
                        print("Stage 6: Object close - starting gripper closing")
                elif self.regrasp_gripper_closing:
                    elapsed_time = current_time - self.regrasp_gripper_start_time
                    if elapsed_time < self.gripper_close_duration:
                        gripper_control = -1.0
                    else:
                        gripper_control = 0.0
                        if not hasattr(self, '_regrasp_gripper_close_complete'):
                            print("Stage 6: Regrasp gripper closing complete - starting drag phase")
                            self._regrasp_gripper_close_complete = True
                            if not hasattr(self, 'regrasp_dragging'):
                                self.regrasp_dragging = False
                                self.regrasp_drag_start_time = 0.0
                            if self.pending_regrasp_demo_episode_idx is None:
                                demo_idx = self.stop_recording()
                                if demo_idx is not None:
                                    self.pending_regrasp_demo_episode_idx = demo_idx
                            if not self.episode_recording_active:
                                self.start_recording(
                                    episode_type='validation_regrasp_drag',
                                    attempt_index=self.current_regrasp_attempt
                                )
                
                # Drag phase after gripper closing
                if hasattr(self, '_regrasp_gripper_close_complete'):
                    if not self.regrasp_dragging:
                        # Validate regrasp before starting drag phase
                        if not hasattr(self, '_stage6_regrasp_validated'):
                            regrasp_success = self.validate_grasp_success()
                            self.current_episode_regrasp_success = regrasp_success
                            self._stage6_regrasp_validated = True
                            
                            if regrasp_success:
                                print("Stage 6: Regrasp validation successful - proceeding with drag")
                            else:
                                print("Stage 6: Regrasp validation failed - skipping drag phase")
                        
                        # Start drag if successful, or mark complete if failed
                        if self.current_episode_regrasp_success:
                            self.regrasp_dragging = True
                            # Use a fresh timestamp here to avoid including any prior blocking time
                            self.regrasp_drag_start_time = time.time()
                            # Clear any lingering completion flag from prior attempts
                            if hasattr(self, '_regrasp_drag_complete_logged'):
                                delattr(self, '_regrasp_drag_complete_logged')
                            print("Stage 6: Starting regrasp drag phase - moving backwards for 2.0 seconds")
                        else:
                            movement_phase_complete = True
                            if not hasattr(self, '_regrasp_skipped_logged'):
                                print("Stage 6: Regrasp drag phase skipped due to failed regrasp")
                                self._regrasp_skipped_logged = True
                            self._finalize_regrasp_episode(False)
                    else:
                        # Continue drag phase - using same timing logic as Stage 5
                        elapsed_time = current_time - self.regrasp_drag_start_time
                        drag_complete = elapsed_time >= self.drag_duration
                        forward_control = -1.0 if not drag_complete else 0.0  # Active dragging or neutral
                        
                        if drag_complete:
                            movement_phase_complete = True
                            if not hasattr(self, '_regrasp_drag_complete_logged'):
                                print("Stage 6: Regrasp drag phase complete - staying neutral during stage transition cooldown")
                                # Validate grasp success after drag phase
                                final_regrasp_success = self.validate_grasp_success()
                                self.current_episode_regrasp_success = final_regrasp_success  # Update with final validation
                                if final_regrasp_success:
                                    print("Stage 6: Final regrasp validation SUCCESSFUL after drag")
                                else:
                                    print("Stage 6: Final regrasp validation FAILED after drag")
                                self._finalize_regrasp_episode(final_regrasp_success)
                                self._regrasp_drag_complete_logged = True
        
        stage_ready_to_advance = gripper_complete and movement_phase_complete
        
        return {
            'x_control': x_control,
            'y_control': y_control,
            'depth_control': depth_control,
            'forward_control': forward_control,
            'left_right_control': left_right_control,
            'gripper_control': gripper_control,
            'x_settled': x_settled if gripper_complete else False,
            'x_error': error_x if gripper_complete else 0,
            'gripper_opening': self.regrasp_gripper_opening,
            'gripper_closing': self.regrasp_gripper_closing,
            'gripper_complete': gripper_complete,
            'movement_phase_complete': movement_phase_complete,
            'stage_ready_to_advance': stage_ready_to_advance
        }
    
    def _get_depth_at_pixel(self):
        """Get maximum depth value from multiple specified pixel locations from depth estimation"""
        try:
            # Use cached raw depth map to avoid re-computing depth estimation
            if hasattr(self, 'latest_raw_depth_map') and self.latest_raw_depth_map is not None:
                depth_map = self.latest_raw_depth_map
                
                # Get QYSEA camera frame dimensions if available
                if hasattr(self, 'latest_frame') and self.latest_frame is not None:
                    # latest_frame is the QYSEA frame (BGR converted from RGB)
                    qysea_height, qysea_width = self.latest_frame.shape[:2]
                else:
                    # Fallback to typical 480P resolution
                    qysea_width, qysea_height = 640, 480
                
                # Scale coordinates from QYSEA camera to depth map
                scale_y = depth_map.shape[0] / qysea_height  # height scaling
                scale_x = depth_map.shape[1] / qysea_width   # width scaling
                
                max_depth_value = None

                # Check all target pixels and find the maximum depth value
                for qysea_x, qysea_y in self.depth_target_pixels:
                    pixel_y = int(qysea_y * scale_y)
                    pixel_x = int(qysea_x * scale_x)
                    
                    if (0 <= pixel_y < depth_map.shape[0] and 
                        0 <= pixel_x < depth_map.shape[1]):
                        depth_value = float(depth_map[pixel_y, pixel_x])
                        if max_depth_value is None or depth_value > max_depth_value:
                            max_depth_value = depth_value
                
                return max_depth_value
            return None
        except Exception as e:
            print(f"Error getting depth at pixels: {e}")
            return None
    
    def _get_all_depth_values(self):
        """Get depth values for all target pixels (for display purposes)"""
        try:
            # Use cached raw depth map to avoid re-computing depth estimation
            if hasattr(self, 'latest_raw_depth_map') and self.latest_raw_depth_map is not None:
                depth_map = self.latest_raw_depth_map
                
                # Get QYSEA camera frame dimensions if available
                if hasattr(self, 'latest_frame') and self.latest_frame is not None:
                    # latest_frame is the QYSEA frame (BGR converted from RGB)
                    qysea_height, qysea_width = self.latest_frame.shape[:2]
                else:
                    # Fallback to typical 480P resolution
                    qysea_width, qysea_height = 640, 480
                
                # Scale coordinates from QYSEA camera to depth map
                scale_y = depth_map.shape[0] / qysea_height  # height scaling
                scale_x = depth_map.shape[1] / qysea_width   # width scaling
                
                depth_values = []
                
                # Check all target pixels and collect their depth values
                for qysea_x, qysea_y in self.depth_target_pixels:
                    pixel_y = int(qysea_y * scale_y)
                    pixel_x = int(qysea_x * scale_x)
                    
                    if (0 <= pixel_y < depth_map.shape[0] and 
                        0 <= pixel_x < depth_map.shape[1]):
                        depth_value = float(depth_map[pixel_y, pixel_x])
                        depth_values.append(((qysea_x, qysea_y), depth_value))
                    else:
                        depth_values.append(((qysea_x, qysea_y), None))
                
                return depth_values
            return []
        except Exception as e:
            print(f"Error getting all depth values: {e}")
            return []
    
    def _check_depth_threshold_with_timing(self):
        """Check if depth threshold has been exceeded for the required duration"""
        depth_value = self._get_depth_at_pixel()
        current_time = time.time()
        
        # Check if depth is currently over threshold
        depth_over_threshold = depth_value is not None and depth_value > self.depth_close_threshold
        
        if depth_over_threshold:
            if self.depth_threshold_settled_time == 0.0:
                # First time depth exceeded threshold
                self.depth_threshold_settled_time = current_time
                return False, depth_value  # Not settled yet
            else:
                # Check if it's been over threshold long enough
                elapsed_time = current_time - self.depth_threshold_settled_time
                return elapsed_time >= self.depth_threshold_settle_duration, depth_value
        else:
            # Depth not over threshold, reset timer
            self.depth_threshold_settled_time = 0.0
            return False, depth_value
    
    def _update_stage_progression(self, control_result):
        """Handle stage progression logic"""
        current_time = time.time()
        
        # Check if current stage is settled and ready to advance
        if control_result['stage_ready_to_advance']:
            if self.stage_settled_time == 0.0:
                # First time settling
                self.stage_settled_time = current_time
            else:
                # Determine settle duration based on stage (stages 1-3 are skipped)
                if self.supervise_stage == 4:
                    required_settle_duration = 0.2  # Stage 4 -> 5 (drag) - reduce delay
                elif self.supervise_stage == 5:
                    required_settle_duration = 1.0  # Stage 5 -> 6/7 (regrasp/reset)
                elif self.supervise_stage == 6:
                    required_settle_duration = 1.0  # Stage 6 -> 7 (regrasp to reset)
                elif self.supervise_stage == 7:
                    required_settle_duration = 2.0  # Stage 7 -> 4 (new episode, skip stages 1-3)
                else:
                    required_settle_duration = self.stage_settle_duration  # Default fallback
                    
                if (current_time - self.stage_settled_time) >= required_settle_duration:
                    # Settled long enough, advance stage (stages 1-3 are skipped)
                    if self.supervise_stage == 4:
                        # Advance to Stage 5 (Drag) - gripper has completed closing
                        stage4_to_5_cooldown = 0.1  # minimal cooldown from Stage 4 to 5  
                        if (current_time - self.stage_start_time) >= stage4_to_5_cooldown:
                            # Immediately switch to Stage 5 to keep control responsive
                            self.supervise_stage = 5
                            self.stage_start_time = current_time
                            self.stage_settled_time = 0.0
                            # Reset Stage 5 (Drag) state variables
                            self.dragging = False
                            self.drag_start_time = 0.0
                            if hasattr(self, '_drag_completion_logged'):
                                delattr(self, '_drag_completion_logged')
                            if hasattr(self, '_stage5_grasp_validated'):
                                delattr(self, '_stage5_grasp_validated')
                            if hasattr(self, '_stage5_initial_grasp_check'):
                                delattr(self, '_stage5_initial_grasp_check')
                            if hasattr(self, '_stage5_waiting_for_recording_logged'):
                                delattr(self, '_stage5_waiting_for_recording_logged')
                            if hasattr(self, '_stage5_waiting_for_rollover_logged'):
                                delattr(self, '_stage5_waiting_for_rollover_logged')
                            if hasattr(self, '_stage5_rollover_complete_logged'):
                                delattr(self, '_stage5_rollover_complete_logged')
                            if hasattr(self, '_stage5_wait_for_recording_start_time'):
                                delattr(self, '_stage5_wait_for_recording_start_time')
                            if hasattr(self, '_stage5_attempted_autostart_recording'):
                                delattr(self, '_stage5_attempted_autostart_recording')
                            if hasattr(self, '_drag_skipped_logged'):
                                delattr(self, '_drag_skipped_logged')
                            print("STAGE TRANSITION: Advancing to Stage 5 (Drag)")
                            
                            # Perform episode rollover asynchronously to avoid blocking control
                            # Mark rollover as in-progress so Stage 5 logic can wait to decide
                            self._stage4to5_rollover_in_progress = True
                            def _rollover_stage4_to_5_worker():
                                try:
                                    print("[Stage 4→5 Rollover] Starting episode rollover worker")
                                    if self.pending_initial_demo_episode_idx is None:
                                        print("[Stage 4→5 Rollover] Stopping demo_initial recording")
                                        demo_idx = self.stop_recording()
                                        if demo_idx is not None:
                                            self.pending_initial_demo_episode_idx = demo_idx
                                            print(f"[Stage 4→5 Rollover] Saved demo_initial as episode index {demo_idx}")
                                    # Only start validation recording if we're still in Stage 5
                                    if not self.episode_recording_active and self.supervise_stage == 5:
                                        print("[Stage 4→5 Rollover] Starting validation_initial_drag recording")
                                        self.start_recording(
                                            episode_type='validation_initial_drag',
                                            attempt_index=self.current_regrasp_attempt
                                        )
                                        print("[Stage 4→5 Rollover] Validation recording started successfully")
                                    else:
                                        print(f"[Stage 4→5 Rollover] Skipping validation recording - recording_active={self.episode_recording_active}, stage={self.supervise_stage}")
                                except Exception as e:
                                    print(f"[Stage 4→5 Rollover] Error during rollover: {e}")
                                    import traceback
                                    traceback.print_exc()
                                finally:
                                    # Clear rollover flag regardless of success/failure
                                    self._stage4to5_rollover_in_progress = False
                                    print("[Stage 4→5 Rollover] Rollover worker completed")
                                    # Best-effort: if validation recording didn't start due to an error above,
                                    # attempt once more here while we're still in Stage 5
                                    try:
                                        if (not self.episode_recording_active) and self.supervise_stage == 5:
                                            print("[Stage 4→5 Rollover] Attempting to start validation recording after rollover completion")
                                            self.start_recording(
                                                episode_type='validation_initial_drag',
                                                attempt_index=self.current_regrasp_attempt
                                            )
                                            print("[Stage 4→5 Rollover] Validation recording started in finally block")
                                    except Exception as e2:
                                        print(f"[Stage 4→5 Rollover] Failed to start validation recording in finally block: {e2}")
                            threading.Thread(target=_rollover_stage4_to_5_worker, daemon=True).start()
                    elif self.supervise_stage == 5:
                        # Advance to Stage 6 (Regrasp) after drag completes - recording continues  
                        stage5_to_6_cooldown = 1.0  # 1 second cooldown from Stage 5 to 6
                        if (current_time - self.stage_start_time) >= stage5_to_6_cooldown:
                            should_advance_to_stage6 = False
                            should_advance_to_stage7 = False
                            
                            if self.episode_recording_active:
                                episode_duration = current_time - self.episode_start_time
                                camera_data_count = len(self.episode_data['camera'])
                                min_validation_frames = 5
                                
                                # If validation just started with too few frames, wait before deciding
                                if camera_data_count < min_validation_frames and episode_duration < self.minimum_episode_duration:
                                    # keep recording; do not decide yet
                                    pass
                                elif camera_data_count < min_validation_frames and episode_duration >= self.minimum_episode_duration:
                                    # After minimum wait, still not enough frames – fallback to regrasp path
                                    self.current_episode_grasp_success = False
                                    self.stop_recording(episode_label=False)
                                    if self.pending_initial_demo_episode_idx is not None:
                                        self._update_episode_label(self.pending_initial_demo_episode_idx, False)
                                        self.pending_initial_demo_episode_idx = None
                                    if self.current_regrasp_attempt < self.max_regrasp_attempts:
                                        self.current_regrasp_attempt += 1
                                        
                                        self._start_new_episode_for_regrasp(self.current_regrasp_attempt)
                                        should_advance_to_stage6 = True
                                    else:
                                        print(f"Maximum regrasp attempts reached ({self.max_regrasp_attempts}) with insufficient validation data - transitioning to Stage 7 (Reset)")
                                        should_advance_to_stage7 = True
                                elif episode_duration >= self.minimum_episode_duration:
                                    grasp_success = self.validate_grasp_success()
                                    self.current_episode_grasp_success = grasp_success
                                    if self.pending_initial_demo_episode_idx is not None:
                                        self._update_episode_label(self.pending_initial_demo_episode_idx, grasp_success)
                                        self.pending_initial_demo_episode_idx = None
                                    
                                    if grasp_success:
                                        print(f"Grasp SUCCESSFUL after drag (attempt {self.current_regrasp_attempt + 1}) - ending validation and transitioning to Stage 7 (Reset)")
                                        self.stop_recording(episode_label=True)
                                        should_advance_to_stage7 = True
                                    else:
                                        print(f"Grasp FAILED after drag (attempt {self.current_regrasp_attempt + 1})")
                                        self.stop_recording(episode_label=False)
                                        if self.current_regrasp_attempt < self.max_regrasp_attempts:
                                            self.current_regrasp_attempt += 1
                                            print(f"Proceeding to regrasp {self.current_regrasp_attempt}/{self.max_regrasp_attempts}")
                                            self._start_new_episode_for_regrasp(self.current_regrasp_attempt)
                                            should_advance_to_stage6 = True
                                        else:
                                            print(f"Maximum regrasp attempts reached ({self.max_regrasp_attempts}) - transitioning to Stage 7 (Reset)")
                                            should_advance_to_stage7 = True
                            else:
                                # If rollover is still in progress, wait before making a decision
                                if hasattr(self, '_stage4to5_rollover_in_progress') and getattr(self, '_stage4to5_rollover_in_progress', False):
                                    pass
                                else:
                                    # No active recording (yet). Fall back to initial grasp validation if available.
                                    initial_check = getattr(self, '_stage5_initial_grasp_check', None)
                                    if initial_check is True:
                                        # Initial grasp was validated as success → go to reset (Stage 7)
                                        should_advance_to_stage7 = True
                                        # Reflect success in episode state to keep logic consistent
                                        self.current_episode_grasp_success = True
                                    elif initial_check is False:
                                        # Initial grasp failed → proceed to regrasp (Stage 6)
                                        should_advance_to_stage6 = True
                                        self.current_episode_grasp_success = False
                                    else:
                                        # Neither recording active nor initial validation available; keep waiting
                                        pass
                            # Only advance if conditions are met
                            if should_advance_to_stage6:
                                # Use already validated grasp success to determine timing parameters for Stage 6
                                grasp_success = self.current_episode_grasp_success
                                
                                # If we're advancing to Stage 6 without an active validation recording (fallback path),
                                # increment the regrasp attempt and start a dedicated regrasp episode now.
                                if not self.episode_recording_active:
                                    if self.current_regrasp_attempt < self.max_regrasp_attempts:
                                        self.current_regrasp_attempt += 1
                                    # Start new episode for this regrasp attempt
                                    self._start_new_episode_for_regrasp(self.current_regrasp_attempt)

                                # Advance to Stage 6 (Regrasp) only if initial grasp failed
                                self.supervise_stage = 6
                                # Use a fresh timestamp to avoid stale timing if any recording I/O occurred
                                self.stage_start_time = time.time()
                                self.stage_settled_time = 0.0
                                
                                # Reset Stage 6 (Regrasp) state variables
                                self.regrasp_gripper_opening = False
                                self.regrasp_gripper_open_start_time = 0.0
                                self.regrasp_gripper_closing = False
                                self.regrasp_gripper_start_time = 0.0
                                self.regrasp_forward_start_time = 0.0  # Reset forward movement timeout timer
                                self.regrasp_dragging = False  # Reset drag phase
                                self.regrasp_drag_start_time = 0.0  # Reset drag timing
                                
                                # Clear any regrasp logging flags
                                regrasp_logging_attrs = [
                                    '_regrasp_gripper_open_logged', '_regrasp_backward_logged', 
                                    '_regrasp_left_logged', '_regrasp_right_logged', '_regrasp_down_logged',
                                    '_regrasp_forward_logged', '_regrasp_complete_logged', '_regrasp_gripper_close_complete',
                                    '_stage6_regrasp_validated', '_regrasp_skipped_logged', '_regrasp_drag_complete_logged'
                                ]
                                for attr in regrasp_logging_attrs:
                                    if hasattr(self, attr):
                                        delattr(self, attr)
                                
                                print("STAGE TRANSITION: Grasp FAILED - Advancing to Stage 6 (Regrasp)")
                            elif should_advance_to_stage7:
                                # Advance directly to Stage 7 (Reset) since initial grasp was successful
                                self.supervise_stage = 7
                                self.stage_start_time = current_time
                                self.stage_settled_time = 0.0
                                
                                # Reset Stage 7 (Reset) state variables
                                self.gripper_closing = False  # Reset gripper closing state
                                self.gripper_opening = False
                                self.gripper_open_start_time = 0.0
                                self.reset_depth_settled_time = 0.0
                                
                                # Reset Stage 7 compass alignment variables
                                self.reset_target_compass = None
                                self.reset_compass_settled_time = 0.0
                                self.compass_alignment_active = False
                                
                                # Reset Stage 7 logging flags
                                if hasattr(self, '_prev_error_reset_depth'):
                                    delattr(self, '_prev_error_reset_depth')
                                if hasattr(self, '_prev_error_compass'):
                                    delattr(self, '_prev_error_compass')
                                if hasattr(self, '_neutral_period_logged'):
                                    delattr(self, '_neutral_period_logged')
                                
                                print("STAGE TRANSITION: Initial grasp SUCCESSFUL - Advancing directly to Stage 7 (Reset)")
                    elif self.supervise_stage == 7:
                        # Reset complete, return to Stage 1 with new object
                        # Stage 7 should only advance when ALL alignment tasks are complete (gripper, depth, compass)
                        if (current_time - self.stage_start_time) >= self.stage_transition_cooldown:
                            # Check if object selection was just triggered and we need to wait
                            if self.object_selection_complete_time == 0.0:
                                # First time reaching this point - trigger object selection closest to x=340
                                print("Stage 7: All alignment tasks complete - triggering closest-to-x object selection")
                                self.trigger_closest_x_selection()
                                self.object_selection_complete_time = current_time
                                print(f"Stage 7: Object selection initiated - waiting {self.object_selection_delay_duration}s before transition")
                            else:
                                # Object selection was triggered, check if delay has passed
                                elapsed_delay = current_time - self.object_selection_complete_time
                                if elapsed_delay >= self.object_selection_delay_duration:
                                    # Check if we have stable object tracking before transitioning
                                    object_center = self.get_tracked_object_center()
                                    if object_center is not None:
                                        # Object tracking is stable, proceed to Stage 4 (skip stages 1-3)
                                        print(f"Stage 7: Object tracking confirmed after {elapsed_delay:.1f}s delay - transitioning to Stage 4")
                                        
                                        # Reset to Stage 4 for new episode (skip stages 1-3)
                                        self._reset_dual_axis_control_state()
                                        self.supervise_stage = 4
                                        self.stage_start_time = current_time
                                        self.stage_settled_time = 0.0
                                        
                                        # Reset episode timing for new episode
                                        self.episode_start_time = current_time
                                        
                                        # Reset object selection timing for next cycle
                                        self.object_selection_complete_time = 0.0
                                        
                                        # Start recording new episode when Stage 4 begins
                                        if not self.episode_recording_active:
                                            self.current_regrasp_attempt = 0
                                            self.pending_initial_demo_episode_idx = None
                                            self.start_recording(
                                                episode_type='demo_initial',
                                                attempt_index=self.current_regrasp_attempt
                                            )
                                            print("New episode recording started for Stage 4")
                                        
                                        print("STAGE TRANSITION: Reset to Stage 4 (X+Forward+Gripper) - New Episode")
                                    else:
                                        # Object tracking lost during delay - reselect object closest to x=340
                                        print(f"Stage 7: Object tracking lost during {elapsed_delay:.1f}s delay - reselecting closest-to-x object")
                                        self.trigger_closest_x_selection()
                                        self.object_selection_complete_time = current_time
                                        print(f"Stage 7: Object reselection initiated - waiting {self.object_selection_delay_duration}s before transition")
                                else:
                                    # Still waiting for delay to complete
                                    remaining_delay = self.object_selection_delay_duration - elapsed_delay
                                    if not hasattr(self, '_delay_logged') or (current_time - getattr(self, '_delay_log_time', 0)) > 1.0:
                                        print(f"Stage 7: Waiting for object tracking stabilization ({remaining_delay:.1f}s remaining)")
                                        self._delay_logged = True
                                        self._delay_log_time = current_time
                    elif self.supervise_stage == 6:
                        # Enhanced regrasp cycle logic - check drag validation before advancing
                        stage6_to_next_cooldown = 1.0  # 1 second cooldown from Stage 6 to next stage
                        if (current_time - self.stage_start_time) >= stage6_to_next_cooldown:
                            # Check if regrasp cycle is complete (drag phase finished)
                            regrasp_cycle_complete = hasattr(self, '_regrasp_drag_complete_logged') or hasattr(self, '_regrasp_skipped_logged')
                            
                            if regrasp_cycle_complete:
                                # Validate grasp success after regrasp + drag
                                if hasattr(self, 'current_episode_regrasp_success') and self.current_episode_regrasp_success:
                                    # Regrasp was successful - end episode and go to Stage 7
                                    print(f"Regrasp SUCCESSFUL (attempt {self.current_regrasp_attempt}/{self.max_regrasp_attempts}) - ending episode and transitioning to Stage 7 (Reset)")
                                    # Stop recording if still active (fallback)
                                    if self.episode_recording_active:
                                        self.stop_recording(episode_label=self.current_episode_regrasp_success)
                                    
                                    # Advance to Stage 7 (Reset)
                                    self.supervise_stage = 7
                                    self.stage_start_time = current_time
                                    self.stage_settled_time = 0.0
                                    
                                    # Reset Stage 7 state variables
                                    self.gripper_closing = False
                                    self.gripper_opening = False
                                    self.gripper_open_start_time = 0.0
                                    self.reset_depth_settled_time = 0.0
                                    self.reset_target_compass = None
                                    self.reset_compass_settled_time = 0.0
                                    self.compass_alignment_active = False
                                    
                                    # Reset Stage 7 logging flags
                                    if hasattr(self, '_prev_error_reset_depth'):
                                        delattr(self, '_prev_error_reset_depth')
                                    if hasattr(self, '_prev_error_compass'):
                                        delattr(self, '_prev_error_compass')
                                    if hasattr(self, '_neutral_period_logged'):
                                        delattr(self, '_neutral_period_logged')
                                    
                                    print("STAGE TRANSITION: Regrasp successful - Advancing to Stage 7 (Reset)")
                                    
                                else:
                                    # Regrasp failed - check if we can attempt another regrasp
                                    if self.current_regrasp_attempt < self.max_regrasp_attempts:
                                        # Can attempt another regrasp - reset Stage 6 for new attempt
                                        self.current_regrasp_attempt += 1
                                        print(f"Regrasp FAILED (attempt {self.current_regrasp_attempt - 1}/{self.max_regrasp_attempts}) - starting regrasp attempt {self.current_regrasp_attempt}")
                                        
                                        # Start a new episode for this regrasp attempt
                                        self._start_new_episode_for_regrasp(self.current_regrasp_attempt)
                                        
                                        # Reset Stage 6 for new attempt
                                        # Use a fresh timestamp to avoid stale timing if any recording I/O occurred
                                        self.stage_start_time = time.time()
                                        self.stage_settled_time = 0.0
                                        
                                        # Reset Stage 6 state variables for new attempt
                                        self.regrasp_gripper_opening = False
                                        self.regrasp_gripper_open_start_time = 0.0
                                        self.regrasp_gripper_closing = False
                                        self.regrasp_gripper_start_time = 0.0
                                        self.regrasp_forward_start_time = 0.0
                                        self.regrasp_dragging = False
                                        self.regrasp_drag_start_time = 0.0
                                        
                                        # Clear regrasp attempt logging flags
                                        regrasp_logging_attrs = [
                                            '_regrasp_gripper_open_logged', '_regrasp_backward_logged', 
                                            '_regrasp_left_logged', '_regrasp_right_logged', '_regrasp_down_logged',
                                            '_regrasp_forward_logged', '_regrasp_complete_logged', '_regrasp_gripper_close_complete',
                                            '_stage6_regrasp_validated', '_regrasp_skipped_logged', '_regrasp_drag_complete_logged'
                                        ]
                                        for attr in regrasp_logging_attrs:
                                            if hasattr(self, attr):
                                                delattr(self, attr)
                                        
                                        print(f"STAGE TRANSITION: Starting regrasp attempt {self.current_regrasp_attempt}/{self.max_regrasp_attempts}")
                                        
                                    else:
                                        # Maximum regrasp attempts reached - end episode and go to Stage 7
                                        print(f"Maximum regrasp attempts reached ({self.max_regrasp_attempts}) - ending episode and transitioning to Stage 7 (Reset)")
                                        # Stop recording if still active (fallback)
                                        if self.episode_recording_active:
                                            self.stop_recording(episode_label=self.current_episode_regrasp_success)
                                        
                                        # Advance to Stage 7 (Reset)
                                        self.supervise_stage = 7
                                        self.stage_start_time = current_time
                                        self.stage_settled_time = 0.0
                                        
                                        # Reset Stage 7 state variables
                                        self.gripper_closing = False
                                        self.gripper_opening = False
                                        self.gripper_open_start_time = 0.0
                                        self.reset_depth_settled_time = 0.0
                                        self.reset_target_compass = None
                                        self.reset_compass_settled_time = 0.0
                                        self.compass_alignment_active = False
                                        
                                        # Reset Stage 7 logging flags
                                        if hasattr(self, '_prev_error_reset_depth'):
                                            delattr(self, '_prev_error_reset_depth')
                                        if hasattr(self, '_prev_error_compass'):
                                            delattr(self, '_prev_error_compass')
                                        if hasattr(self, '_neutral_period_logged'):
                                            delattr(self, '_neutral_period_logged')
                                        
                                        print("STAGE TRANSITION: Maximum regrasp attempts exhausted - Advancing to Stage 7 (Reset)")
        else:
            # Not settled, reset settled time
            self.stage_settled_time = 0.0

        # Stage 1-2 timeout check removed - stages 1-2 are skipped

    def _get_stage_description(self):
        """Get human-readable description of current stage"""
        descriptions = {
            1: "X alignment",
            2: "X + Y alignment", 
            3: "X + Depth control + Gripper on proximity",
            4: "X + Forward movement + Gripper close",
            5: "Drag backwards",
            6: "Regrasp",
            7: "Reset"
        }
        return descriptions.get(self.supervise_stage, f"Unknown stage {self.supervise_stage}")

    def _force_episode_end(self, reason="unknown", save_episode=None):
        """Force episode to end by advancing to Stage 7 (Reset)"""
        print(f"Forcing episode end due to: {reason}")
        
        # Stop recording if active
        if self.episode_recording_active and self.recording:
            # Determine whether to save or discard based on explicit parameter or reason
            should_discard = False
            
            if save_episode is not None:
                # Explicit save/discard decision provided
                should_discard = not save_episode
            elif "object tracking lost" in reason.lower():
                # For object tracking loss, check current stage to decide
                # Discard for stages 1-3, save for stages 4+
                should_discard = self.supervise_stage <= 3
            
            if should_discard:
                print(f"Discarding episode (stage {self.supervise_stage}) instead of saving")
                self._discard_episode_data()
            else:
                print(f"Saving episode (stage {self.supervise_stage}) before ending")
                self.stop_recording(episode_label=False)
            print("Episode recording stopped due to early termination")
        
        # Advance to Stage 7 (Reset)
        self.supervise_stage = 7
        self.stage_start_time = time.time()
        self.stage_settled_time = 0.0
        
        # Reset Stage 7 state variables
        self.gripper_opening = False
        self.gripper_open_start_time = 0.0
        self.reset_depth_settled_time = 0.0
        
        # Reset Stage 7 compass alignment variables
        self.reset_target_compass = None
        self.reset_compass_settled_time = 0.0
        self.compass_alignment_active = False
        
        # Reset Stage 7 object selection timing
        self.object_selection_complete_time = 0.0
        if hasattr(self, '_delay_logged'):
            delattr(self, '_delay_logged')
        if hasattr(self, '_delay_log_time'):
            delattr(self, '_delay_log_time')
        
        if hasattr(self, '_prev_error_reset_depth'):
            delattr(self, '_prev_error_reset_depth')
        if hasattr(self, '_prev_error_compass'):
            delattr(self, '_prev_error_compass')
        
        # Clear Stage 7 logging flags
        stage7_logging_attrs = [
            '_neutral_period_logged', '_pitch_control_logged', '_pitch_tolerance_logged',
            '_pitch_settled_logged', '_compass_settled_logged'
        ]
        for attr in stage7_logging_attrs:
            if hasattr(self, attr):
                delattr(self, attr)
        
        print(f"Advanced to Stage 7 (Reset) due to {reason}")

    def _discard_episode_data(self):
        """Common method to discard episode data without stage transitions"""
        try:
            print("Discarding current episode recording...")
            self.recording = False
            
            # Discard video recording and delete files to maintain sync with discarded .zarr data
            if self.enable_video_recording and self.recording_video:
                self.recording_video = False
                print("Discarding video recordings...")
                
                # Clear video writers
                if hasattr(self, 'video_writers'):
                    for _stream_name, (writer, _resolution) in self.video_writers.items():
                        if writer:
                            writer.release()
                    self.video_writers.clear()
                    
                if hasattr(self, 'video_frame_queues'):
                    self.video_frame_queues.clear()
                    
                # Delete the video files that were created
                if hasattr(self, 'video_file_paths'):
                    for _stream_name, filepath in self.video_file_paths.items():
                        try:
                            if os.path.exists(filepath):
                                os.remove(filepath)
                                print(f"Deleted video file: {os.path.basename(filepath)}")
                        except Exception as e:
                            print(f"Error deleting video file {filepath}: {e}")
                    self.video_file_paths.clear()
            
            # Clear episode data since we're discarding it
            self.episode_data = defaultdict(list)
            self.episode_timestamps = []
            self.episode_recording_active = False
            
            # Reset episode counter since this episode was discarded
            self.current_episode -= 1
            
            print("Episode data and video files discarded")
            print(f"Episode counter reset to {self.current_episode}")
            
        except Exception as e:
            print(f"Error discarding episode: {e}")

    def _trim_episode_data_for_overshoot(self):
        """
        Trim episode data to keep only 2 seconds before overshoot activation 
        and 2 seconds after overshoot release (or current time if tracking was lost).
        """
        if self.overshoot_activation_time is None:
            print("[Overshoot Trim] No overshoot activation detected - keeping all data")
            return
        
        try:
            # Determine release time: use actual release time or current time if tracking was lost
            if self.overshoot_release_time is not None:
                release_time = self.overshoot_release_time
                release_reason = "released"
            elif self.overshoot_active and hasattr(self, '_overshoot_tracking_lost_logged'):
                release_time = time.time()
                release_reason = "tracking lost"
            else:
                print("[Overshoot Trim] Overshoot not completed - keeping all data")
                return
            
            # Calculate trim window
            trim_start_time = self.overshoot_activation_time - self.overshoot_trim_before
            trim_end_time = release_time + self.overshoot_trim_after
            
            print(f"[Overshoot Trim] Trimming episode data:")
            print(f"  Overshoot activation: {self.overshoot_activation_time:.2f}")
            print(f"  Overshoot {release_reason}: {release_time:.2f}")
            print(f"  Trim window: {trim_start_time:.2f} to {trim_end_time:.2f}")
            print(f"  Original data length: {len(self.episode_timestamps)} frames")
            
            # Convert timestamps to numpy array for efficient indexing
            timestamps_array = np.array(self.episode_timestamps, dtype=np.float64)
            
            # Find indices within the trim window
            trim_mask = (timestamps_array >= trim_start_time) & (timestamps_array <= trim_end_time)
            trim_indices = np.where(trim_mask)[0]
            
            if len(trim_indices) == 0:
                print("[Overshoot Trim] Warning: No data points within trim window - keeping all data")
                return
            
            # Trim timestamps
            self.episode_timestamps = [self.episode_timestamps[i] for i in trim_indices]
            
            # Trim camera data (non-timestamped data)
            if 'camera' in self.episode_data and len(self.episode_data['camera']) > 0:
                self.episode_data['camera'] = [self.episode_data['camera'][i] for i in trim_indices]
            
            # Trim timestamped data (tuples of (data, timestamp))
            for key in ['qysea_camera', 'depth', 'mask', 'ext_back_left', 'ext_back_right', 
                       'ext_front_left', 'ext_front_right', 'action', 'status']:
                if key in self.episode_data and len(self.episode_data[key]) > 0:
                    # For timestamped data, filter by timestamp
                    trimmed_data = []
                    for data_item, ts in self.episode_data[key]:
                        if trim_start_time <= ts <= trim_end_time:
                            trimmed_data.append((data_item, ts))
                    self.episode_data[key] = trimmed_data
            
            print(f"  Trimmed data length: {len(self.episode_timestamps)} frames")
            print(f"  Duration: {trim_end_time - trim_start_time:.2f} seconds")
            
            # Also trim video recordings if they exist
            if self.enable_video_recording and hasattr(self, 'video_frame_queues'):
                for stream_name, frame_queue in self.video_frame_queues.items():
                    # Extract all frames from the queue
                    all_frames = []
                    while not frame_queue.empty():
                        try:
                            frame_data, ts = frame_queue.get_nowait()
                            all_frames.append((frame_data, ts))
                        except queue.Empty:
                            break
                    
                    # Filter frames by timestamp
                    trimmed_frames = []
                    for frame_data, ts in all_frames:
                        if trim_start_time <= ts <= trim_end_time:
                            trimmed_frames.append((frame_data, ts))
                    
                    # Put trimmed frames back into queue
                    for frame_data, ts in trimmed_frames:
                        frame_queue.put((frame_data, ts))
                    
                    print(f"  Trimmed {stream_name} video: {len(all_frames)} → {len(trimmed_frames)} frames")
            
        except Exception as e:
            print(f"[Overshoot Trim] Error trimming episode data: {e}")
            import traceback
            traceback.print_exc()
            # On error, keep all data rather than discarding

    def _start_new_episode_for_regrasp(self, regrasp_attempt_number):
        """
        Start a new episode specifically for a regrasp attempt.
        This ensures each regrasp gets its own episode starting from before gripper opening.
        
        Args:
            regrasp_attempt_number: The current regrasp attempt number (1, 2, etc.)
        """
        
        # Stop current recording if active
        if self.episode_recording_active and self.recording:
            self.stop_recording(episode_label=False)
        
        # Start a new episode for the regrasp
        if not self.episode_recording_active:
            self.start_recording(
                episode_type='demo_regrasp',
                attempt_index=regrasp_attempt_number
            )
        
        # Reset episode timing for the new regrasp episode
        current_time = time.time()
        self.episode_start_time = current_time
        
        # Reset success tracking for this new episode
        self.current_episode_grasp_success = False
        self.current_episode_regrasp_success = False
        self.pending_regrasp_demo_episode_idx = None

    def _auto_control_loop(self):
        """Auto control loop with improved error handling - handles self-supervise mode"""
        consecutive_failures = 0
        max_failures = 5
        
        while not self.stopped:
            # Handle self-supervise mode (staged object centering)
            if self.self_supervise_mode:
                try:
                    # Get the current tracked object center
                    object_center = self.get_tracked_object_center()
                    
                    # Handle object-based stages (1-6) vs reset stage (7)
                    if object_center is not None or self.supervise_stage == 7:
                        # Store the latest object center (for stages 1-6, maintaining visual feedback)
                        if object_center is not None:
                            self.latest_object_center = object_center
                        
                        # Start recording automatically when Stage 4 begins (if not already recording)
                        if self.supervise_stage == 4 and not self.episode_recording_active:
                            self.start_recording(
                                episode_type='demo_initial',
                                attempt_index=self.current_regrasp_attempt
                            )
                            print("Auto-started episode recording for Stage 4")
                        
                        # Check for episode timeout (only for stages 1-6, exclude stage 7 reset)
                        if self.supervise_stage <= 6:
                            current_time = time.time()
                            episode_duration = current_time - self.episode_start_time
                            if episode_duration > self.episode_timeout_duration:
                                print(f"Episode timeout after {episode_duration:.1f} seconds - forcing episode end")
                                self._force_episode_end("timeout")
                                continue  # Skip to next loop iteration
                        
                        # Execute appropriate stage control (stages 1-3 are skipped)
                        if self.supervise_stage == 4:
                            control_result = self._execute_stage4_control(object_center)
                        elif self.supervise_stage == 5:
                            # Stage 5 doesn't need object center, it's drag phase
                            control_result = self._execute_stage5_control()
                        elif self.supervise_stage == 6:
                            # Stage 6 needs object center for x-alignment during regrasp
                            control_result = self._execute_stage6_control(object_center)
                        elif self.supervise_stage == 7:
                            # Stage 7 doesn't need object center, it's reset phase
                            control_result = self._execute_stage7_control()
                        else:
                            print(f"Invalid supervise stage: {self.supervise_stage}")
                            continue

                        # Update stage progression
                        self._update_stage_progression(control_result)
                        
                        # Update stage state variables for control flow (for stages 1-4 and 6, since stage 5 is drag-only and stage 7 is reset)
                        if (self.supervise_stage <= 4 or self.supervise_stage == 6):
                            self.x_alignment_settled = control_result.get('x_settled', False)
                            self.enable_y_control = control_result.get('enable_y', False)
                        
                        # Log stage changes once as execution progresses.
                        if hasattr(self, '_last_logged_stage') and self._last_logged_stage != self.supervise_stage:
                            stage_desc = self._get_stage_description()
                            print(f"Now in Stage {self.supervise_stage}: {stage_desc}")
                        self._last_logged_stage = self.supervise_stage
                        
                        # Normalize control outputs to [-1, 1] range
                        normalized_x_control = control_result['x_control'] / (self.resolution[0] / 2)
                        _normalized_y_control = control_result['y_control'] / (self.resolution[1] / 2) if control_result['y_control'] != 0 else 0
                        
                        # Create action based on stage
                        action = np.zeros(14)
                        
                        # Normal stage controls
                        # X-axis control (active in stages 4, 6-7) - horizontal movement
                        if self.supervise_stage == 4 or self.supervise_stage == 6 or self.supervise_stage == 7:
                            action[0] = np.clip(-normalized_x_control, -0.3, 0.3)  # action[0] for horizontal alignment
                            if self.supervise_stage == 7:
                                action[0] = np.clip(-normalized_x_control, -0.5, 0.5)  # Allow wider range for compass in stage 7

                        # Stage-specific additional controls (stages 1-3 are skipped)
                        if self.supervise_stage == 4:
                            # Stage 4: Pitch correction (action[1]), forward movement (action[3]) and gripper control (action[5])
                            depth_control = control_result.get('depth_control', 0)
                            action[0] = np.clip(-normalized_x_control, -0.4, 0.4)
                            if depth_control != 0:
                                action[1] = np.clip(depth_control, -0.4, 0.4)  # action[1] for pitch correction (upward movement)
                            forward_control = control_result.get('forward_control', 0)
                            gripper_control = control_result.get('gripper_control', 0)
                            action[3] = np.clip(forward_control, -0.6, 0.6)  # action[3] for forward movement
                            action[5] = np.clip(gripper_control, 0, 1)   # action[5] for gripper control
                        elif self.supervise_stage == 5:
                            # Stage 5: Drag - Backward movement (action[3])
                            forward_control = control_result.get('forward_control', 0)
                            action[3] = np.clip(forward_control, -1, 1)  # action[3] for backward movement (-1)
                        elif self.supervise_stage == 7:
                            # Stage 7: Reset - Depth control (action[1]), pitch control (action[4]), and gripper opening (action[6])
                            depth_control = control_result.get('depth_control', 0)
                            pitch_control = control_result.get('pitch_control', 0)
                            gripper_control = control_result.get('gripper_control', 0)
                            action[1] = np.clip(depth_control, -0.2, 0.2)  # action[1] for depth movement
                            action[4] = np.clip(pitch_control, -1.25, 1.25)  # action[4] for pitch control
                            action[6] = np.clip(gripper_control, 0, 1)  # action[6] for gripper opening
                            action[3] = -0.4  # Constant backward movement to combat drift
                        elif self.supervise_stage == 6:
                            # Stage 6: Regrasp phase controls (x-alignment, y, depth, forward, gripper)
                            normalized_x_control = control_result['x_control'] / (self.resolution[0] / 2)
                            action[0] = np.clip(-normalized_x_control, -0.4, 0.4)  # action[0] for x-alignment (like other stages)
                            
                            # Left/right movement control (separate from x-alignment)
                            left_right_control = control_result.get('left_right_control', 0)
                            if left_right_control != 0:
                                action[2] = np.clip(left_right_control, -0.75, 0.75)  # action[2] for left/right movement (yaw)
                            
                            # Depth control
                            depth_control = control_result.get('depth_control', 0)
                            if depth_control != 0:
                                action[1] = np.clip(depth_control, -0.4, 0.4)  # action[1] for depth movement
                            
                            # Forward/backward movement
                            forward_control = control_result.get('forward_control', 0)
                            if forward_control != 0:
                                action[3] = np.clip(forward_control, -1, 0.8)  # action[3] for forward/backward movement
                            
                            # Gripper control - differentiate between opening and closing
                            gripper_control = control_result.get('gripper_control', 0)
                            if gripper_control > 0:
                                # Positive gripper_control = opening gripper
                                action[6] = np.clip(gripper_control, 0, 1)   # action[6] for gripper opening
                            elif gripper_control < 0:
                                # Negative gripper_control = closing gripper
                                action[5] = np.clip(-gripper_control, 0, 1)  # action[5] for gripper closing (convert to positive)
                        
                        # Apply overshoot prevention override if necessary
                        should_apply_overshoot, overshoot_value = self.check_overshoot_prevention()
                        if should_apply_overshoot:
                            original_action3 = action[3]
                            # Only override if original action is greater (more forward) than overshoot correction
                            # e.g., if original is 0.2 and overshoot is -0.5, override
                            # but if original is -0.7 and overshoot is -0.5, don't override (already more backward)
                            if original_action3 > overshoot_value:
                                top_pixel = self.get_tracked_object_top_pixel()
                                action[3] = overshoot_value
                                if not hasattr(self, '_last_overshoot_log') or time.time() - self._last_overshoot_log > 0.5:
                                    print(f"[Overshoot Prevention] Override applied - top pixel: {top_pixel}, action[3]: {original_action3:.2f} → {action[3]:.2f}")
                                    self._last_overshoot_log = time.time()
                            else:
                                # Original action is already more backward than overshoot correction
                                if not hasattr(self, '_last_overshoot_skip_log') or time.time() - self._last_overshoot_skip_log > 2.0:
                                    top_pixel = self.get_tracked_object_top_pixel()
                                    print(f"[Overshoot Prevention] Skip override - top pixel: {top_pixel}, action[3] {original_action3:.2f} already ≤ {overshoot_value:.2f}")
                                    self._last_overshoot_skip_log = time.time()
                        
                        # Send to controller subprocess
                        if self._send_action_to_controller(action):
                            consecutive_failures = 0
                        else:
                            consecutive_failures += 1
                            if consecutive_failures >= max_failures:
                                print("Too many consecutive failures, stopping self-supervise mode")
                                self.stop_self_supervise_mode()
                                consecutive_failures = 0
                    else:
                        # No object detected - handle tracking loss
                        # Don't force episode end if overshoot is active (unless it started in Stage 7)
                        if self.overshoot_active and (self.overshoot_activation_stage is None or self.overshoot_activation_stage != 7):
                            # Overshoot is active and didn't start in Stage 7 - continue recording
                            if not hasattr(self, '_overshoot_tracking_loss_episode_logged'):
                                print(f"Object tracking lost in Stage {self.supervise_stage} during overshoot - continuing recording")
                                self._overshoot_tracking_loss_episode_logged = True
                            # Don't send any control commands when tracking is lost
                            pass
                        else:
                            # Either no overshoot active, or overshoot started in Stage 7 - force episode end
                            print(f"Object tracking lost in Stage {self.supervise_stage}")
                            self._force_episode_end("object tracking lost")
                        
                except Exception as e:
                    print(f"Self-supervise control error: {e}")
                    print(f"Error type: {type(e).__name__}")
                    
                    # Recover from a common null state error in staged control.
                    if "'NoneType' object is not subscriptable" in str(e):
                        print("Stage control state is None; reinitializing.")
                        self._reset_dual_axis_control_state()
                    
                    import traceback
                    traceback.print_exc()
                    
                    consecutive_failures += 1
                    if consecutive_failures >= max_failures:
                        print("Too many consecutive failures, stopping self-supervise mode")
                        self.stop_self_supervise_mode()
                        consecutive_failures = 0
            
            time.sleep(0.01)

    # --- Data Collection Threads ---

    def camera_thread(self):
        fps_counter = deque(maxlen=30)
        
        while not self.stopped:
            try:
                ret, frame = self.cap.read()
                if ret:
                    # Update latest frame for display
                    self.latest_cam0_frame = frame.copy()
                
                    # Resize for data recording
                    if frame.shape[:2] != self.resolution:
                        frame = cv2.resize(frame, self.resolution)

                    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                    
                    # Add to data queue if recording
                    if self.recording:
                        timestamp = time.time()
                        if not self.data_queues['camera'].full():
                            self.data_queues['camera'].put((frame.copy(), timestamp))
                    
                    # FPS calculation
                    fps_counter.append(time.time())
                    if len(fps_counter) > 1:
                        self.current_fps = len(fps_counter) / (fps_counter[-1] - fps_counter[0])
                

                    
            except Exception as e:
                print(f"Error in camera thread: {e}")
                time.sleep(0.1)

    def load_latest_action(self):
        while not self.stopped:
            try:
                self.latest_action = self.xbox.get_controller_input()
                time.sleep(0.005)
            except Exception as e:
                print(f"Error reading Xbox controller: {e}")
                time.sleep(0.1)

    def action_thread(self):
        interval = 1 / self.fps
        last_mode_logged = None  # Track last logged mode to avoid spam
        while not self.stopped:
            try:
                if self.recording:
                    timestamp = time.time()
                    
                    # Choose which action to record based on mode
                    if self.self_supervise_mode:
                        # Record the robot's computed actions when in self-supervise mode
                        action_to_record = self.latest_robot_action.copy()
                        current_mode = "robot"
                    else:
                        # Record Xbox controller input for manual mode
                        action_to_record = self.latest_action.copy()
                        current_mode = "xbox"
                    
                    # Log mode changes
                    if last_mode_logged != current_mode:
                        print(f"Action recording mode: {current_mode} actions")
                        last_mode_logged = current_mode
                    
                    if not self.data_queues['action'].full():
                        self.data_queues['action'].put((action_to_record, timestamp))
                time.sleep(interval)
            except Exception as e:
                print(f"Error in action thread: {e}")
                time.sleep(0.1)

    def status_thread(self):
        interval = 1 / self.status_fps
        while not self.stopped:
            try:
                status = self.status_manage.get_rov_status()
                if status and status.get('status_code') == '200':
                    # Update current pitch for control (like Test.py)
                    self.current_pitch = status.get('Rov_Attitude_Angle', {}).get('Pitch', 0) / 360.0
                    
                    # Update current depth from ROV status
                    self.current_depth = status.get('Depth', 0.0)
                    
                    # Update current compass from ROV status
                    self.current_compass = status.get('Compass', 0.0)
                    
                    if self.recording:
                        status_data = np.array([
                            status.get('Compass', 0),
                            status.get('Rov_Attitude_Angle', {}).get('Pitch', 0),
                            status.get('Rov_Attitude_Angle', {}).get('Roll', 0)
                        ], dtype=np.float32) / 360.0
                        
                        timestamp = time.time()
                        if not self.data_queues['status'].full():
                            self.data_queues['status'].put((status_data, timestamp))
                
                time.sleep(interval)
            except Exception as e:
                print(f"Error in status thread: {e}")
                time.sleep(0.1)

    def data_collection_thread(self):
        while not self.stopped or any(not q.empty() for q in self.data_queues.values()):
            try:
                # Process camera data
                while not self.data_queues['camera'].empty():
                    frame, timestamp = self.data_queues['camera'].get()
                    self.episode_data['camera'].append(frame)
                    self.episode_timestamps.append(timestamp)
                
                # Process qysea camera data
                while not self.data_queues['qysea_camera'].empty():
                    qysea_frame, timestamp = self.data_queues['qysea_camera'].get()
                    self.episode_data['qysea_camera'].append((qysea_frame, timestamp))

                # Process external camera data (store with timestamps)
                for key in ['ext_back_left', 'ext_back_right', 'ext_front_left', 'ext_front_right']:
                    q = self.data_queues.get(key)
                    if q is None:
                        continue
                    while not q.empty():
                        frame, timestamp = q.get()
                        self.episode_data[key].append((frame, timestamp))
                
                # Process depth data
                while not self.data_queues['depth'].empty():
                    depth, timestamp = self.data_queues['depth'].get()
                    self.episode_data['depth'].append((depth, timestamp))
                
                # Process action data
                while not self.data_queues['action'].empty():
                    action, timestamp = self.data_queues['action'].get()
                    self.episode_data['action'].append((action, timestamp))
                
                # Process status data
                while not self.data_queues['status'].empty():
                    status, timestamp = self.data_queues['status'].get()
                    self.episode_data['status'].append((status, timestamp))
                
                # Process mask data
                while not self.data_queues['mask'].empty():
                    mask, timestamp = self.data_queues['mask'].get()
                    self.episode_data['mask'].append((mask, timestamp))
                
                time.sleep(0.01)
            except Exception as e:
                print(f"Error in data collection thread: {e}")
                time.sleep(0.1)

    # --- Episode Control and Saving ---

    def start_recording(self, episode_type='demo', attempt_index=0):
        self.current_episode += 1
        self.recording = True
        self.episode_recording_active = True
        self.episode_data = defaultdict(list)
        self.episode_timestamps = []
        self.current_episode_grasp_success = False  # Reset grasp success for new episode
        self.current_episode_regrasp_success = False  # Reset regrasp success for new episode
        self.active_episode_type = episode_type
        self.active_episode_attempt = attempt_index
        self.episode_start_time = time.time()
        
        # Reset overshoot prevention timing for new episode
        self.overshoot_activation_time = None
        self.overshoot_release_time = None
        self.overshoot_activation_stage = None
        if hasattr(self, '_overshoot_tracking_lost_logged'):
            delattr(self, '_overshoot_tracking_lost_logged')
        if hasattr(self, '_overshoot_tracking_loss_episode_logged'):
            delattr(self, '_overshoot_tracking_loss_episode_logged')
        
        print(f"Started recording episode {self.current_episode} [{episode_type}, attempt {attempt_index}]")
        
        # Start video recording if enabled
        if self.enable_video_recording:
            self.start_video_recording()

    def validate_grasp_success(self, _sam_frame=None):
        """
        Validate if grasp was successful by checking if any object mask overlaps with detection region.
        
        Args:
            sam_frame: Optional frame with SAM segmentation. If None, uses current frame.
            
        Returns:
            bool: True if grasp successful (object mask overlaps with detection region), False otherwise
        """
        if self.detection_region is None:
            print("Warning: No detection region loaded, cannot validate grasp success")
            return False
            
        try:
            # Get object masks from SAM tracker
            if (hasattr(self.sam2_estimator, 'last_mask_dict') and 
                self.sam2_estimator.last_mask_dict and 
                len(self.sam2_estimator.last_mask_dict.labels) > 0):
                
                mask_dict = self.sam2_estimator.last_mask_dict
                print(f"Validating grasp success with {len(mask_dict.labels)} detected objects")
                
                # Check each object mask for overlap with detection region
                for obj_id, object_info in mask_dict.labels.items():
                    object_mask = object_info.mask
                    
                    # Convert tensor to numpy if needed
                    if hasattr(object_mask, 'cpu'):
                        object_mask = object_mask.cpu().numpy()
                    elif hasattr(object_mask, 'detach'):
                        object_mask = object_mask.detach().numpy()
                    
                    # Ensure mask is boolean
                    if object_mask.dtype != bool:
                        object_mask = object_mask > 0.5
                    
                    # Ensure mask is 2D
                    if object_mask.ndim > 2:
                        object_mask = object_mask.squeeze()
                    
                    print(f"Checking object {obj_id} mask shape: {object_mask.shape}")
                    
                    # Resize mask to match detection region if needed
                    if object_mask.shape != self.detection_region.shape:
                        try:
                            # Resize mask to detection region size
                            mask_resized = cv2.resize(
                                object_mask.astype(np.uint8), 
                                (self.detection_region.shape[1], self.detection_region.shape[0]),
                                interpolation=cv2.INTER_NEAREST
                            ).astype(bool)
                            print(f"  Resized mask from {object_mask.shape} to {mask_resized.shape}")
                        except Exception as resize_error:
                            print(f"  Error resizing mask: {resize_error}")
                            continue
                    else:
                        mask_resized = object_mask
                    
                    # Check for overlap between object mask and detection region
                    overlap = np.logical_and(mask_resized, self.detection_region)
                    overlap_pixels = np.sum(overlap)
                    
                    if overlap_pixels > 0:
                        # Calculate overlap percentage for better reporting
                        object_pixels = np.sum(mask_resized)
                        overlap_percentage = (overlap_pixels / object_pixels * 100) if object_pixels > 0 else 0
                        detection_coverage = (overlap_pixels / np.sum(self.detection_region) * 100) if np.sum(self.detection_region) > 0 else 0
                        
                        print(f"✓ Grasp SUCCESS: Object {obj_id} mask overlaps with detection region")
                        print(f"  Object pixels: {object_pixels}, Overlap pixels: {overlap_pixels}")
                        print(f"  Overlap: {overlap_percentage:.1f}% of object, {detection_coverage:.1f}% of detection region")
                        return True
                    else:
                        object_pixels = np.sum(mask_resized)
                        print(f"✗ Object {obj_id} mask ({object_pixels} pixels) has NO overlap with detection region")
                
                print(f"✗ Grasp FAILED: No object masks overlap with detection region")
                return False
            else:
                print("✗ Grasp FAILED: No objects detected for validation")
                return False
                
        except Exception as e:
            print(f"Error validating grasp success: {e}")
            import traceback
            traceback.print_exc()
            return False

    def stop_recording(self, episode_label=None):
        if not self.recording:
            return None
        self.recording = False
        self.episode_recording_active = False
        print(f"Stopped recording episode {self.current_episode} [{self.active_episode_type}]")
        
        # Wait for all data queues to be processed by data_collection_thread before stopping video recording
        # This ensures that zarr data and video data end at the same point
        print("Waiting for all data queues to be processed...")
        timeout_start = time.time()
        timeout_duration = 5  # 15 second timeout
        
        while any(not q.empty() for q in self.data_queues.values()):
            if time.time() - timeout_start > timeout_duration:
                print("Warning: Timeout waiting for data queues to empty")
                break
            time.sleep(0.01)  # Small sleep to allow data_collection_thread to process
        
        print("All data queues processed")
        
        # Check if we have valid episode data before stopping video recording
        # Require minimum number of camera frames (not just any data)
        camera_frame_count = len(self.episode_data['camera']) if 'camera' in self.episode_data else 0
        min_required_frames = 10  # Minimum 10 frames for a valid episode
        has_valid_data = camera_frame_count >= min_required_frames
        
        if has_valid_data:
            print(f"Valid episode data found: {camera_frame_count} camera frames")
            
            # Check if overshoot occurred during this episode
            # Overshoot is valid if:
            # 1. It was activated (activation_time exists)
            # 2. It was released (release_time exists) OR tracking was lost but overshoot was still active
            # 3. It did NOT start in Stage 7 (reset stage)
            overshoot_activated = self.overshoot_activation_time is not None
            overshoot_released_or_lost = (self.overshoot_release_time is not None or 
                                         (self.overshoot_active and hasattr(self, '_overshoot_tracking_lost_logged')))
            overshoot_not_in_stage7 = (self.overshoot_activation_stage is None or 
                                      self.overshoot_activation_stage != 7)
            
            overshoot_occurred = overshoot_activated and overshoot_released_or_lost and overshoot_not_in_stage7
            
            if not overshoot_occurred:
                # Discard episode if no valid overshoot event occurred
                if not overshoot_activated:
                    print("[Overshoot Filter] No overshoot event detected - DISCARDING episode")
                elif not overshoot_not_in_stage7:
                    print(f"[Overshoot Filter] Overshoot occurred in Stage 7 (reset) - DISCARDING episode")
                elif not overshoot_released_or_lost:
                    print("[Overshoot Filter] Overshoot never released or completed - DISCARDING episode")
                if self.enable_video_recording and self.recording_video:
                    # Stop video recording without saving the files
                    self.recording_video = False
                    # Clear video writers and queues without writing to disk
                    if hasattr(self, 'video_writers'):
                        for _stream_name, (writer, _resolution) in self.video_writers.items():
                            if writer:
                                writer.release()
                        self.video_writers.clear()
                    if hasattr(self, 'video_frame_queues'):
                        self.video_frame_queues.clear()
                        
                    # Delete the video files that were created
                    if hasattr(self, 'video_file_paths'):
                        for _stream_name, filepath in self.video_file_paths.items():
                            try:
                                if os.path.exists(filepath):
                                    os.remove(filepath)
                                    print(f"[Overshoot Filter] Deleted video file: {os.path.basename(filepath)}")
                            except Exception as e:
                                print(f"[Overshoot Filter] Error deleting video file {filepath}: {e}")
                        self.video_file_paths.clear()
                        
                    print("[Overshoot Filter] Video recording discarded")
                
                # Clear episode data
                self.episode_data = defaultdict(list)
                self.episode_timestamps = []
                
                # Reset episode counter since this episode was discarded
                self.current_episode -= 1
                print(f"[Overshoot Filter] Episode discarded - episode counter reset to {self.current_episode}")
                saved_index = None
            else:
                # Overshoot occurred - proceed with trimming and saving
                print("[Overshoot Filter] Overshoot event detected - proceeding with trim and save")
                
                # Trim episode data for overshoot events
                self._trim_episode_data_for_overshoot()
                
                # Stop video recording if enabled - now that all zarr data has been processed
                if self.enable_video_recording:
                    self.stop_video_recording()
                
                saved_index = self.save_episode_to_zarr(
                    episode_type=self.active_episode_type,
                    episode_label=episode_label,
                    attempt_index=self.active_episode_attempt
                )
                if episode_label is None and saved_index is not None:
                    self.pending_episode_labels[saved_index] = {
                        'type': self.active_episode_type,
                        'attempt': self.active_episode_attempt
                    }
        else:
            # Insufficient data - discard video recording and skip .zarr save
            print(f"Insufficient episode data found ({camera_frame_count} frames, minimum {min_required_frames} required) - discarding video recording and skipping .zarr save")
            if self.enable_video_recording and self.recording_video:
                # Stop video recording without saving the files
                self.recording_video = False
                # Clear video writers and queues without writing to disk
                if hasattr(self, 'video_writers'):
                    for _stream_name, (writer, _resolution) in self.video_writers.items():
                        if writer:
                            writer.release()
                    self.video_writers.clear()
                if hasattr(self, 'video_frame_queues'):
                    self.video_frame_queues.clear()
                    
                # Delete the empty video files that were created
                if hasattr(self, 'video_file_paths'):
                    for _stream_name, filepath in self.video_file_paths.items():
                        try:
                            if os.path.exists(filepath):
                                os.remove(filepath)
                                print(f"Deleted empty video file: {os.path.basename(filepath)}")
                        except Exception as e:
                            print(f"Error deleting video file {filepath}: {e}")
                    self.video_file_paths.clear()
                    
                print("Video recording discarded and files deleted due to no valid data")
            
            # Reset episode counter since this episode was discarded
            self.current_episode -= 1
            saved_index = None
        
        # Reset active episode tracking
        self.active_episode_type = None
        self.active_episode_attempt = 0

        return saved_index

    def delete_most_recent_episode(self):
        episode_ends = self.zarr_store['meta/episode_ends']
        if len(episode_ends) == 0:
            print("No episodes to delete")
            return

        end_idx = int(episode_ends[-1])
        start_idx = 0 if len(episode_ends) == 1 else int(episode_ends[-2]) + 1

        print(f"Deleting episode {len(episode_ends)}: samples {start_idx} to {end_idx}")

        for key in ['camera', 'qysea_camera', 'ext_back_left', 'ext_back_right', 'ext_front_left', 'ext_front_right', 'depth', 'action', 'status', 'timestamps']:
            data_array = self.zarr_store[f'data/{key}']
            if start_idx < len(data_array):
                # Keep data before start_idx and after end_idx
                if end_idx + 1 < len(data_array):
                    remaining_data = data_array[end_idx + 1:]
                    data_array.resize(start_idx + len(remaining_data), *data_array.shape[1:])
                    data_array[start_idx:] = remaining_data
                else:
                    data_array.resize(start_idx, *data_array.shape[1:])

        episode_ends.resize(len(episode_ends) - 1)
        
        # Also delete the corresponding metadata records
        if 'meta/grasp_success' in self.zarr_store:
            grasp_success_array = self.zarr_store['meta/grasp_success']
            if len(grasp_success_array) > 0:
                grasp_success_array.resize(len(grasp_success_array) - 1)
        
        if 'meta/episode_type' in self.zarr_store:
            episode_type_array = self.zarr_store['meta/episode_type']
            if len(episode_type_array) > 0:
                episode_type_array.resize(len(episode_type_array) - 1)
        
        if 'meta/episode_attempt' in self.zarr_store:
            episode_attempt_array = self.zarr_store['meta/episode_attempt']
            if len(episode_attempt_array) > 0:
                episode_attempt_array.resize(len(episode_attempt_array) - 1)
        
        self.current_episode = max(0, self.current_episode - 1)
        print(f"Deleted episode {len(episode_ends) + 1}. Now {len(episode_ends)} episodes remain.")

    def discard_current_episode(self):
        """Discard current episode (both .zarr and raw_videos) and advance to Stage 7 (Reset)"""
        try:
            # Stop recording if active and discard the data
            if self.episode_recording_active and self.recording:
                self._discard_episode_data()
            
            # Force advance to Stage 7 (Reset)
            self._force_episode_end("manual discard via 'p' key")
            
        except Exception as e:
            print(f"Error discarding episode: {e}")
            # Still force advance to Stage 7 even if cleanup fails
            self._force_episode_end("manual discard via 'p' key (with cleanup error)")

    def save_episode_to_zarr(self, episode_type=None, episode_label=None, attempt_index=0):
        # Note: This method should only be called when valid data exists
        # The validation is now done in stop_recording() method
        print(f"Saving episode {self.current_episode} to zarr (type={episode_type}, attempt={attempt_index}, label={episode_label})...")

        # Ensure required datasets exist in the zarr store. In some error cases
        # the zarr file may be present but missing expected arrays - create
        # them on demand to avoid KeyError during rollover/save.
        try:
            if 'data/camera' not in self.zarr_store:
                from numcodecs import Blosc
                comp = Blosc(cname='zstd', clevel=5, shuffle=Blosc.SHUFFLE)
                self.zarr_store['data/camera'] = zarr.zeros((0, *self.resolution, 3), dtype=np.uint8,
                                                           chunks=(1, *self.resolution, 3), compressor=comp)
            if 'data/qysea_camera' not in self.zarr_store:
                from numcodecs import Blosc
                comp = Blosc(cname='zstd', clevel=5, shuffle=Blosc.SHUFFLE)
                self.zarr_store['data/qysea_camera'] = zarr.zeros((0, *self.resolution, 3), dtype=np.uint8,
                                                                 chunks=(1, *self.resolution, 3), compressor=comp)
            if 'data/depth' not in self.zarr_store:
                from numcodecs import Blosc
                comp = Blosc(cname='zstd', clevel=5, shuffle=Blosc.SHUFFLE)
                self.zarr_store['data/depth'] = zarr.zeros((0, *self.resolution), dtype=np.float32,
                                                           chunks=(1, *self.resolution), compressor=comp)
            if 'data/mask' not in self.zarr_store:
                from numcodecs import Blosc
                comp = Blosc(cname='zstd', clevel=5, shuffle=Blosc.SHUFFLE)
                self.zarr_store['data/mask'] = zarr.zeros((0, *self.resolution), dtype=bool,
                                                         chunks=(1000, *self.resolution), compressor=comp)
            if 'data/action' not in self.zarr_store:
                from numcodecs import Blosc
                comp = Blosc(cname='zstd', clevel=5, shuffle=Blosc.SHUFFLE)
                self.zarr_store['data/action'] = zarr.zeros((0, 14), dtype=np.float32, chunks=(1000, 14), compressor=comp)
            if 'data/status' not in self.zarr_store:
                from numcodecs import Blosc
                comp = Blosc(cname='zstd', clevel=5, shuffle=Blosc.SHUFFLE)
                self.zarr_store['data/status'] = zarr.zeros((0, 3), dtype=np.float32, chunks=(1000, 3), compressor=comp)
            if 'data/timestamps' not in self.zarr_store:
                from numcodecs import Blosc
                comp = Blosc(cname='zstd', clevel=5, shuffle=Blosc.SHUFFLE)
                self.zarr_store['data/timestamps'] = zarr.zeros((0,), dtype=np.float64, chunks=(1000,), compressor=comp)
            # Meta arrays
            if 'meta/episode_ends' not in self.zarr_store:
                self.zarr_store.create_group('meta')
                self.zarr_store['meta/episode_ends'] = zarr.zeros((0,), dtype=np.int64)
            if 'meta/grasp_success' not in self.zarr_store:
                self.zarr_store['meta/grasp_success'] = zarr.zeros((0,), dtype=bool)
            if 'meta/episode_type' not in self.zarr_store:
                self.zarr_store['meta/episode_type'] = zarr.zeros((0,), dtype='|S32')
            if 'meta/episode_attempt' not in self.zarr_store:
                self.zarr_store['meta/episode_attempt'] = zarr.zeros((0,), dtype=np.int32)
        except Exception as e:
            print(f"Warning: error ensuring zarr datasets exist: {e}")

        try:
            current_size = int(self.zarr_store['data/camera'].shape[0])
        except Exception:
            # If something still fails, fallback to 0 to avoid crashing the rollover
            print("Warning: unable to determine current zarr size, defaulting to 0")
            current_size = 0

        episode_cameras = np.array(self.episode_data['camera'], dtype=np.uint8)
        episode_timestamps = np.array(self.episode_timestamps, dtype=np.float64)
        episode_actions = self._interpolate_to_timestamps(self.episode_data['action'], episode_timestamps, 14)
        episode_statuses = self._interpolate_to_timestamps(self.episode_data['status'], episode_timestamps, 3)
        # Synchronize depth data to camera timestamps (like action/status data)
        episode_depths = self._interpolate_depth_to_camera_timestamps(self.episode_data['depth'], episode_timestamps)
        # Synchronize mask data to camera timestamps
        episode_masks = self._interpolate_masks_to_camera_timestamps(self.episode_data['mask'], episode_timestamps)
        # Synchronize qysea camera data to camera timestamps
        episode_qysea_cameras = self._interpolate_depth_to_camera_timestamps(self.episode_data['qysea_camera'], episode_timestamps)
        # Synchronize external cameras to camera timestamps (use nearest frame strategy)
        episode_ext_back_left = self._interpolate_depth_to_camera_timestamps(self.episode_data['ext_back_left'], episode_timestamps)
        episode_ext_back_right = self._interpolate_depth_to_camera_timestamps(self.episode_data['ext_back_right'], episode_timestamps)
        episode_ext_front_left = self._interpolate_depth_to_camera_timestamps(self.episode_data['ext_front_left'], episode_timestamps)
        episode_ext_front_right = self._interpolate_depth_to_camera_timestamps(self.episode_data['ext_front_right'], episode_timestamps)

        new_size = current_size + len(episode_cameras)
        self.zarr_store['data/camera'].resize(new_size, *self.resolution, 3)
        self.zarr_store['data/qysea_camera'].resize(new_size, *self.resolution, 3)
        # Ensure external camera datasets exist and resize
        for ext_key in ['ext_back_left', 'ext_back_right', 'ext_front_left', 'ext_front_right']:
            z_key = f'data/{ext_key}'
            if z_key not in self.zarr_store:
                # Create with same compressor as qysea_camera
                import imagecodecs.numcodecs
                imagecodecs.numcodecs.register_codecs()
                from imagecodecs.numcodecs import Jpegxl
                image_compressor = Jpegxl(lossless=True, effort=7)
                self.zarr_store[z_key] = zarr.zeros((0, *self.resolution, 3), dtype=np.uint8,
                                                    chunks=(1, *self.resolution, 3), compressor=image_compressor)
            self.zarr_store[z_key].resize(new_size, *self.resolution, 3)
        self.zarr_store['data/depth'].resize(new_size, *self.resolution)
        self.zarr_store['data/mask'].resize(new_size, *self.resolution)
        self.zarr_store['data/action'].resize(new_size, 14)
        self.zarr_store['data/status'].resize(new_size, 3)
        self.zarr_store['data/timestamps'].resize(new_size)

        self.zarr_store['data/camera'][current_size:new_size] = episode_cameras
        self.zarr_store['data/qysea_camera'][current_size:new_size] = episode_qysea_cameras
        self.zarr_store['data/ext_back_left'][current_size:new_size] = episode_ext_back_left
        self.zarr_store['data/ext_back_right'][current_size:new_size] = episode_ext_back_right
        self.zarr_store['data/ext_front_left'][current_size:new_size] = episode_ext_front_left
        self.zarr_store['data/ext_front_right'][current_size:new_size] = episode_ext_front_right
        self.zarr_store['data/depth'][current_size:new_size] = episode_depths
        self.zarr_store['data/mask'][current_size:new_size] = episode_masks
        self.zarr_store['data/action'][current_size:new_size] = episode_actions
        self.zarr_store['data/status'][current_size:new_size] = episode_statuses
        self.zarr_store['data/timestamps'][current_size:new_size] = episode_timestamps

        episode_ends = self.zarr_store['meta/episode_ends']
        episode_ends.resize(episode_ends.shape[0] + 1)
        episode_ends[-1] = new_size

        # Episode metadata arrays
        grasp_success_array = self.zarr_store['meta/grasp_success']
        grasp_success_array.resize(grasp_success_array.shape[0] + 1)
        # Default to False for pending labels; will be updated later if needed
        grasp_success_array[-1] = bool(episode_label) if episode_label is not None else False
        
        episode_type_array = self.zarr_store['meta/episode_type']
        episode_type_array.resize(episode_type_array.shape[0] + 1)
        episode_type_array[-1] = np.string_(episode_type or "")
        
        episode_attempt_array = self.zarr_store['meta/episode_attempt']
        episode_attempt_array.resize(episode_attempt_array.shape[0] + 1)
        episode_attempt_array[-1] = int(attempt_index)
        
        episode_idx = episode_ends.shape[0] - 1
        print(f"Episode {self.current_episode} saved as index {episode_idx}. Total samples: {new_size}. Label stored: {episode_label}")
        return episode_idx

    def _update_episode_label(self, episode_idx, label):
        """Update stored metadata for a previously saved episode when label becomes available."""
        if episode_idx is None or label is None:
            return
        if 'meta/grasp_success' not in self.zarr_store:
            return
        grasp_success_array = self.zarr_store['meta/grasp_success']
        if 0 <= episode_idx < grasp_success_array.shape[0]:
            grasp_success_array[episode_idx] = bool(label)
        if episode_idx in self.pending_episode_labels:
            del self.pending_episode_labels[episode_idx]

    def _finalize_regrasp_episode(self, success):
        """Finalize metadata for the current regrasp attempt and conclude validation recording."""
        if success is None:
            return
        if self.pending_regrasp_demo_episode_idx is not None:
            self._update_episode_label(self.pending_regrasp_demo_episode_idx, success)
            self.pending_regrasp_demo_episode_idx = None
        if self.episode_recording_active and self.active_episode_type == 'validation_regrasp_drag':
            self.stop_recording(episode_label=success)

    # --- Video Recording Methods ---
    
    def start_video_recording(self):
        """Start video recording for four streams at original resolution"""
        if not self.enable_video_recording:
            return
            
        try:
            # Create timestamp for unique filenames
            timestamp = int(time.time())
            video_dir = os.path.join(os.path.dirname(self.zarr_path), "backwards")
            
            # Ensure directory exists
            os.makedirs(video_dir, exist_ok=True)
            
            # Define video streams (add external cameras)
            video_streams = {
                'camera0_raw': f"episode_{self.current_episode:04d}_camera0_raw_{timestamp}.mp4",
                'qysea_raw': f"episode_{self.current_episode:04d}_qysea_raw_{timestamp}.mp4",
                'depth_colorized': f"episode_{self.current_episode:04d}_depth_colorized_{timestamp}.mp4", 
                'camera0_annotated': f"episode_{self.current_episode:04d}_camera0_annotated_{timestamp}.mp4",
                'ext_back_left_raw': f"episode_{self.current_episode:04d}_ext_back_left_raw_{timestamp}.mp4",
                'ext_back_right_raw': f"episode_{self.current_episode:04d}_ext_back_right_raw_{timestamp}.mp4",
                'ext_front_left_raw': f"episode_{self.current_episode:04d}_ext_front_left_raw_{timestamp}.mp4",
                'ext_front_right_raw': f"episode_{self.current_episode:04d}_ext_front_right_raw_{timestamp}.mp4",
            }
            
            # Video codec
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            
            # Create video writers and frame queues
            self.video_writers = {}
            self.video_frame_queues = {}
            self.video_file_paths = {}  # Store file paths for potential deletion
            
            # Clear any existing frame queues
            if hasattr(self, 'video_frame_queues'):
                for queue_obj in self.video_frame_queues.values():
                    while not queue_obj.empty():
                        try:
                            queue_obj.get_nowait()
                        except queue.Empty:
                            break
            for stream_name, filename in video_streams.items():
                filepath = os.path.join(video_dir, filename)
                
                # Store the file path for potential deletion later
                self.video_file_paths[stream_name] = filepath
                
                # Determine resolution for each stream
                if stream_name == 'camera0_raw' or stream_name == 'camera0_annotated':
                    # Camera 0 resolution
                    resolution = (640, 480)
                elif stream_name == 'qysea_raw':
                    # QYSEA camera resolution
                    resolution = (864, 480)
                elif stream_name == 'depth_colorized':
                    # QYSEA camera resolution
                    resolution = (864, 480)
                elif stream_name.endswith('_raw'):
                    # External cameras default
                    resolution = (640, 480)
                
                writer = cv2.VideoWriter(filepath, fourcc, self.video_fps, resolution)
                
                if writer.isOpened():
                    self.video_writers[stream_name] = (writer, resolution)
                    # Create frame queue for this stream (unlimited size)
                    self.video_frame_queues[stream_name] = queue.Queue(maxsize=0)
                else:
                    print(f"✗ Failed to start recording {stream_name}")
            
            if self.video_writers:
                self.recording_video = True
                print(f"Video recording started for episode {self.current_episode}")
            else:
                print("Failed to create video writers")
                
        except Exception as e:
            print(f"Error starting video recording: {e}")
    
    def stop_video_recording(self):
        """Stop video recording, process queued frames with proper timing, and write to videos"""
        if not self.recording_video:
            return
            
        try:
            self.recording_video = False
            
            # Process each video stream
            for stream_name, (writer, resolution) in self.video_writers.items():
                if writer and stream_name in self.video_frame_queues:
                    # Collect all frames and timestamps from queue
                    frames_with_timestamps = []
                    while not self.video_frame_queues[stream_name].empty():
                        try:
                            frame, timestamp = self.video_frame_queues[stream_name].get_nowait()
                            frames_with_timestamps.append((frame, timestamp))
                        except queue.Empty:
                            break
                    
                    if frames_with_timestamps:
                        # Generate target timestamps at consistent intervals
                        start_time = frames_with_timestamps[0][1]
                        end_time = frames_with_timestamps[-1][1]
                        duration = end_time - start_time
                        
                        if duration > 0:
                            # Calculate number of frames for consistent timing
                            target_frame_count = int(duration * self.video_fps) + 1
                            target_timestamps = np.linspace(start_time, end_time, target_frame_count)
                        
                            
                            # Interpolate frames to target timestamps
                            for target_time in target_timestamps:
                                # Find closest frame by timestamp
                                time_diffs = [abs(ts - target_time) for _, ts in frames_with_timestamps]
                                closest_idx = np.argmin(time_diffs)
                                closest_frame = frames_with_timestamps[closest_idx][0]
                                
                                # Resize frame to expected resolution if needed
                                expected_width, expected_height = resolution
                                if closest_frame.shape[:2] != (expected_height, expected_width):
                                    closest_frame = cv2.resize(closest_frame, (expected_width, expected_height))
                                
                                # Write frame to video
                                writer.write(closest_frame)
                        else:
                            print(f"  {stream_name}: Warning - zero duration, writing single frame")
                            # Write at least one frame
                            frame = frames_with_timestamps[0][0]
                            expected_width, expected_height = resolution
                            if frame.shape[:2] != (expected_height, expected_width):
                                frame = cv2.resize(frame, (expected_width, expected_height))
                            writer.write(frame)
                    
                    writer.release()
            
            self.video_writers.clear()
            self.video_frame_queues.clear()
            # Clear file paths after successful recording
            if hasattr(self, 'video_file_paths'):
                self.video_file_paths.clear()
            print(f"Video recording stopped for episode {self.current_episode}")
            
        except Exception as e:
            print(f"Error stopping video recording: {e}")
            import traceback
            traceback.print_exc()
    
    def record_video_frame(self, stream_name, frame):
        """Record a frame to the specified video stream queue with timestamp"""
        if not self.recording_video or stream_name not in self.video_frame_queues:
            return
            
        try:
            # Store frame with timestamp for later processing
            timestamp = time.time()
            
            # Ensure frame is contiguous and uint8
            if frame.dtype != np.uint8:
                frame = frame.astype(np.uint8)
            
            if not frame.flags['C_CONTIGUOUS']:
                frame = np.ascontiguousarray(frame)
            
            # Add to queue (frame, timestamp)
            if not self.video_frame_queues[stream_name].full():
                self.video_frame_queues[stream_name].put((frame.copy(), timestamp))
                
        except Exception as e:
            print(f"Error queuing frame for {stream_name}: {e}")

    def _interpolate_to_timestamps(self, data_with_ts, target_ts, dim):
        if not data_with_ts or not target_ts.any():
            return np.zeros((len(target_ts), dim), dtype=np.float32)

        data_vals = np.array([x[0] for x in data_with_ts])
        data_times = np.array([x[1] for x in data_with_ts])
        result = np.zeros((len(target_ts), dim), dtype=np.float32)

        for i in range(dim):
            result[:, i] = np.interp(target_ts, data_times, data_vals[:, i])

        return result

    def _interpolate_depth_to_camera_timestamps(self, depth_data_list, target_timestamps):
        """Interpolate depth float data to match camera timestamps"""
        if not depth_data_list:
            return np.zeros((len(target_timestamps), *self.resolution), dtype=np.float32)
        
        depth_timestamps = np.array([data[1] for data in depth_data_list])
        depth_values = [data[0] for data in depth_data_list]
        
        if len(depth_values) == 1:
            return np.tile(depth_values[0], (len(target_timestamps), 1, 1))
        
        # Find the closest depth frame for each target timestamp
        interpolated_depths = []
        for target_time in target_timestamps:
            # Find closest depth frame
            time_diffs = np.abs(depth_timestamps - target_time)
            closest_idx = np.argmin(time_diffs)
            interpolated_depths.append(depth_values[closest_idx])
        
        return np.array(interpolated_depths, dtype=np.float32)
    
    def _interpolate_masks_to_camera_timestamps(self, mask_data_list, target_timestamps):
        """Interpolate boolean mask data to match camera timestamps"""
        if not mask_data_list:
            return np.zeros((len(target_timestamps), *self.resolution), dtype=bool)
        
        mask_timestamps = np.array([data[1] for data in mask_data_list])
        mask_values = [data[0] for data in mask_data_list]
        
        if len(mask_values) == 1:
            return np.tile(mask_values[0], (len(target_timestamps), 1, 1))
        
        # Find the closest mask frame for each target timestamp
        interpolated_masks = []
        for target_time in target_timestamps:
            # Find closest mask frame
            time_diffs = np.abs(mask_timestamps - target_time)
            closest_idx = np.argmin(time_diffs)
            interpolated_masks.append(mask_values[closest_idx])
        
        return np.array(interpolated_masks, dtype=bool)

    def draw_fps_on_frame(self, frame):
        """Draw FPS information on the frame"""
        if frame is not None and self.current_fps > 0:
            fps_text = f"FPS: {self.current_fps:.1f}"
            
            # Calculate rectangle height more accurately
            rect_height = 45  # Base height for FPS line
            rect_height += 25  # ROV depth line
            rect_height += 25  # ROV compass line
            rect_height += 25  # ROV pitch line
            
            if self.enable_depth or self.enable_sam2:
                rect_height += 25  # Episode information line (replaces depth and G-SAM2 processing times)
                
            if self.enable_sam2:
                rect_height += 25  # Number of detected objects line
                
            # Add some padding to ensure text fits comfortably
            rect_height += 10
            
            cv2.rectangle(frame, (10, 10), (300, rect_height), (0, 0, 0), -1)
            
            # Draw FPS text
            cv2.putText(frame, fps_text, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            y_offset = 55
            # Show ROV depth from status
            depth_text = f"ROV Depth: {self.current_depth:.2f}m"
            cv2.putText(frame, depth_text, (15, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            y_offset += 25
            
            # Show ROV compass from status
            compass_text = f"ROV Compass: {self.current_compass:.0f}"
            cv2.putText(frame, compass_text, (15, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            y_offset += 25
            
            # Show ROV pitch from status
            pitch_text = f"ROV Pitch: {self.current_pitch:.3f}"
            cv2.putText(frame, pitch_text, (15, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
            y_offset += 25
            

            episode_text = f"Episode: {self.current_episode}"
            cv2.putText(frame, episode_text, (15, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            y_offset += 25
                
            # Show number of detected objects (simplified display)
            if hasattr(self, 'sam2_estimator') and hasattr(self.sam2_estimator, 'last_detected_objects'):
                num_objects = len(self.sam2_estimator.last_detected_objects)
                objects_text = f"# of detected objects: {num_objects}"
                cv2.putText(frame, objects_text, (15, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                y_offset += 25

        return frame
    
    def load_exclusion_mask(self, mask_path="mask.png"):
        """Load and prepare exclusion mask for object detection"""
        try:
            # Load the mask image
            mask_img = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if mask_img is None:
                print(f"Warning: Could not load exclusion mask: {mask_path}")
                return None
                
            print(f"✓ Exclusion mask loaded: {mask_path}")
            print(f"  Mask size: {mask_img.shape[1]}x{mask_img.shape[0]}")
            
            # Convert to binary mask (0 = exclude, 255 = include)
            _, binary_mask = cv2.threshold(mask_img, 127, 255, cv2.THRESH_BINARY)
            
            return binary_mask
            
        except Exception as e:
            print(f"Error loading exclusion mask: {e}")
            return None

    def apply_exclusion_mask(self, frame, mask):
        """Apply exclusion mask to frame before object detection"""
        if mask is None:
            return frame
            
        # Resize mask to match frame size if needed
        if mask.shape != frame.shape[:2]:
            mask_resized = cv2.resize(mask, (frame.shape[1], frame.shape[0]))
        else:
            mask_resized = mask
        
        # Create masked frame
        masked_frame = frame.copy()
        excluded_areas = mask_resized == 0  # Black areas in mask
        
        if np.any(excluded_areas):
            # Make excluded areas completely black to prevent object detection
            masked_frame[excluded_areas] = 0
        
        return masked_frame
    
    def _extract_boolean_mask_from_sam2(self):
        """Extract boolean mask from SAM2 tracker for data recording"""
        try:
            if (hasattr(self.sam2_estimator, 'last_mask_dict') and 
                self.sam2_estimator.last_mask_dict and 
                len(self.sam2_estimator.last_mask_dict.labels) > 0):
                
                # Create combined boolean mask for all tracked objects
                mask_dict = self.sam2_estimator.last_mask_dict
                combined_mask = np.zeros(self.resolution, dtype=bool)
                
                for _obj_id, object_info in mask_dict.labels.items():
                    object_mask = object_info.mask
                    
                    # Convert tensor to numpy if needed
                    if hasattr(object_mask, 'cpu'):
                        object_mask = object_mask.cpu().numpy()
                    elif hasattr(object_mask, 'detach'):
                        object_mask = object_mask.detach().numpy()
                    
                    # Resize mask to match recording resolution if needed
                    if object_mask.shape != self.resolution:
                        object_mask = cv2.resize(object_mask.astype(np.uint8), self.resolution, 
                                               interpolation=cv2.INTER_NEAREST).astype(bool)
                    
                    # Combine with existing masks using logical OR
                    combined_mask = np.logical_or(combined_mask, object_mask)
                
                return combined_mask
            else:
                # Return empty mask if no objects are tracked
                return np.zeros(self.resolution, dtype=bool)
                
        except Exception as e:
            print(f"Error extracting boolean mask from SAM2: {e}")
            return np.zeros(self.resolution, dtype=bool)

    def trigger_random_selection(self):
        """Trigger manual detection on the next frame (for 't' key manual selection)"""
        if hasattr(self, 'sam2_estimator') and self.sam2_estimator:
            self.sam2_estimator.trigger_manual_detection()
            print(f"Manual detection triggered for {self.sam2_estimator.get_current_object_type()} objects")

    def trigger_closest_x_selection(self):
        """Trigger closest-to-target-x object selection for Stage 7 reset"""
        if hasattr(self, 'sam2_estimator') and self.sam2_estimator:
            self.sam2_estimator.trigger_closest_x_detection()
            print(f"Closest-to-xy detection triggered for {self.sam2_estimator.get_current_object_type()} objects")

    def update_displays(self):
        """Update all display windows"""
        try:
            # QYSEA Camera Display
            if self.qy_cam_media_stream_manage:
                ret_qysea, frame_qysea = self.qy_cam_media_stream_manage.get_frame()
                if ret_qysea:
                    # QYSEA camera provides RGB frames, convert to BGR for OpenCV display
                    self.latest_frame = cv2.cvtColor(frame_qysea, cv2.COLOR_RGB2BGR)
                    
                    # Add to data queue if recording (resize to 224x224 to match camera0 data format)
                    if self.recording:
                        timestamp = time.time()
                        if not self.data_queues['qysea_camera'].full():
                            # Resize frame_qysea (RGB) to 224x224 to match camera0 data format
                            if frame_qysea.shape[:2] != self.resolution:
                                frame_qysea_resized = cv2.resize(frame_qysea, self.resolution, interpolation=cv2.INTER_AREA)
                            else:
                                frame_qysea_resized = frame_qysea.copy()
                            self.data_queues['qysea_camera'].put((frame_qysea_resized.copy(), timestamp))
                    
                    # Record raw QYSEA frame at original resolution
                    if self.recording_video:
                        self.record_video_frame('qysea_raw', self.latest_frame)
                    
                    # Process depth if enabled (QYSEA camera only)
                    if self.enable_depth:
                        depth_start = time.time()
                        depth_map = self.depth_estimator.estimate_depth(frame_qysea)
                        if depth_map is not None:
                            # Store raw depth map for pixel value access (reuse for _get_depth_at_pixel)
                            self.latest_raw_depth_map = depth_map
                            # Create colored visualization for display
                            depth_colored = self.depth_estimator.colorize_depth(depth_map)
                            # Convert depth visualization to BGR for OpenCV display
                            self.latest_cam0_depth = cv2.cvtColor(depth_colored, cv2.COLOR_RGB2BGR)
                            
                            # Record depth colorized video at original resolution
                            if self.recording_video:
                                # Ensure depth frame is properly formatted for video recording
                                depth_video_frame = self.latest_cam0_depth.copy()
                                
                                self.record_video_frame('depth_colorized', depth_video_frame)

                            
                            # Add depth to data queue if recording
                            if self.recording:
                                timestamp = time.time()
                                # Save RAW depth values (float32), not colorized RGB!
                                # Resize raw depth map to match recording resolution if needed
                                if depth_map.shape[:2] != self.resolution:
                                    depth_resized = cv2.resize(depth_map, self.resolution, interpolation=cv2.INTER_LINEAR)
                                else:
                                    depth_resized = depth_map.copy()
                                
                                if not self.data_queues['depth'].full():
                                    self.data_queues['depth'].put((depth_resized, timestamp))
                        else:
                            self.latest_raw_depth_map = None
                        self.depth_processing_time = time.time() - depth_start
                    
                    # Display main QYSEA frame
                    display_frame = self.latest_frame.copy()
                    self._add_overlay_info(display_frame)
                    cv2.imshow(f'QYSEA {self.camera_name}', display_frame)
                    
                    # Display depth if enabled (no overlay)
                    if self.enable_depth and self.latest_cam0_depth is not None:
                        cv2.imshow('Depth Estimation', self.latest_cam0_depth)
            
            # Camera 0 SAM2 Display (SEPARATE from QYSEA - use Camera 0 only)
            if self.enable_sam2 and self.latest_cam0_frame is not None:
                # Record raw camera 0 frame at original resolution
                if self.recording_video:
                    self.record_video_frame('camera0_raw', self.latest_cam0_frame)
                
                sam2_start = time.time()
                # Convert BGR to RGB for SAM2 processing
                cam0_frame_rgb = cv2.cvtColor(self.latest_cam0_frame, cv2.COLOR_BGR2RGB)
                
                # Apply exclusion mask BEFORE SAM2 processing
                if self.exclusion_mask is not None:
                    cam0_frame_rgb = self.apply_exclusion_mask(cam0_frame_rgb, self.exclusion_mask)
                
                # Store the masked frame for random selection
                self.latest_cam0_frame_masked = cam0_frame_rgb
                
                sam2_result = self.sam2_estimator.track_frame(cam0_frame_rgb)
                
                # Extract and store boolean mask data if recording
                if self.recording:
                    timestamp = time.time()
                    boolean_mask = self._extract_boolean_mask_from_sam2()
                    if boolean_mask is not None and not self.data_queues['mask'].full():
                        self.data_queues['mask'].put((boolean_mask, timestamp))
                
                # Convert back to BGR for OpenCV display
                if sam2_result is not None:
                    self.latest_cam0_sam2 = cv2.cvtColor(sam2_result, cv2.COLOR_RGB2BGR)
                else:
                    self.latest_cam0_sam2 = self.latest_cam0_frame.copy()
                self.sam2_processing_time = time.time() - sam2_start
                
                if sam2_result is not None:
                    # Convert RGB back to BGR for display
                    sam2_bgr = cv2.cvtColor(sam2_result, cv2.COLOR_RGB2BGR)
                    
                    # Add self-supervise mode visual indicators
                    if self.self_supervise_mode:
                        
                        # Draw stage-specific target positions
                        # X-target (horizontal alignment) - always active in all stages
                        target_x_pos = int(self.target_align)
                        cv2.line(sam2_bgr, (target_x_pos, 0), (target_x_pos, sam2_bgr.shape[0]), 
                                (0, 255, 0), 2)  # Green vertical line for x-target
                        cv2.putText(sam2_bgr, f"X-Target: {self.target_align}", 
                                   (target_x_pos + 5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                        
                        # Stage-specific secondary targets
                        if self.supervise_stage == 2:
                            # Stage 2: Y-target (depth/forward alignment) - horizontal line
                            target_y_pos = int(self.target_y_align)
                            color_y = (0, 255, 255) if self.enable_y_control else (128, 128, 128)  # Cyan if active, gray if waiting
                            cv2.line(sam2_bgr, (0, target_y_pos), (sam2_bgr.shape[1], target_y_pos), 
                                    color_y, 2)  # Horizontal line for y-target
                            cv2.putText(sam2_bgr, f"Y-Target: {self.target_y_align} {'ACTIVE' if self.enable_y_control else 'WAITING'}", 
                                       (5, target_y_pos + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color_y, 1)
                        elif self.supervise_stage == 3:
                            # Stage 3: Depth target (action[1] control) - horizontal line
                            target_depth_pos = int(self.target_depth_y)
                            cv2.line(sam2_bgr, (0, target_depth_pos), (sam2_bgr.shape[1], target_depth_pos), 
                                    (255, 0, 255), 2)  # Magenta horizontal line for depth-target
                            cv2.putText(sam2_bgr, f"Depth-Target: {self.target_depth_y} (action[1])", 
                                       (5, target_depth_pos + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1)
                            
                            # Gripper status indicator for Stage 3
                            gripper_text = "GRIPPER CLOSING" if self.gripper_closing else "GRIPPER WAITING"
                            gripper_color = (0, 255, 0) if self.gripper_closing else (255, 255, 255)
                            cv2.putText(sam2_bgr, gripper_text, 
                                       (5, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, gripper_color, 1)
                        elif self.supervise_stage == 4:
                            # Forward movement indicator
                            cv2.putText(sam2_bgr, "FORWARD MOVEMENT (action[3])", 
                                       (5, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 1)
                            
                            # Gripper status indicator
                            gripper_text = "GRIPPER CLOSING" if self.gripper_closing else "GRIPPER WAITING"
                            gripper_color = (0, 255, 0) if self.gripper_closing else (255, 255, 255)
                            cv2.putText(sam2_bgr, gripper_text, 
                                       (5, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, gripper_color, 1)
                        
                        # Draw object center if available
                        if self.latest_object_center is not None:
                            # Object center circle
                            cv2.circle(sam2_bgr, self.latest_object_center, 6, (0, 0, 255), 2)  # Red circle for object center
                            cv2.putText(sam2_bgr, "OBJECT", (self.latest_object_center[0] - 25, self.latest_object_center[1] - 15), 
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
                            
                            # Draw crosshair at appropriate target intersection (stages 1-3 are skipped)
                            # No specific target crosshairs for stages 4+
                            
                            # Show stage-specific errors
                            error_x = self.target_align - self.latest_object_center[0]
                            cv2.putText(sam2_bgr, f"X-Error: {error_x:.1f}px", (10, sam2_bgr.shape[0] - 85), 
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                            
                            # Stage and settlement status indicator
                            stage_text = f"Stage {self.supervise_stage}: {self._get_stage_description()}"
                            cv2.putText(sam2_bgr, stage_text, (10, sam2_bgr.shape[0] - 35), 
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                                       
                            # Settlement status indicator
                            if self.supervise_stage == 4:
                                depth_value = self._get_depth_at_pixel()
                                object_is_close = depth_value is not None and depth_value > self.depth_close_threshold
                                
                                if self.gripper_closing:
                                    elapsed_time = time.time() - self.gripper_start_time
                                    if elapsed_time < self.gripper_close_duration:
                                        status_color = (0, 255, 0)  # Green - gripper closing
                                        status_text = f"GRIPPER CLOSING ({elapsed_time:.1f}s/{self.gripper_close_duration:.1f}s)"
                                    else:
                                        status_color = (0, 255, 0)  # Green - gripper closed
                                        status_text = "GRIPPER CLOSED - COMPLETE"
                                elif object_is_close:
                                    status_color = (255, 255, 0)  # Yellow - object detected close
                                    status_text = "OBJECT CLOSE - STARTING GRIPPER"
                                else:
                                    status_color = (0, 165, 255)  # Blue - moving forward
                                    status_text = "MOVING FORWARD"
                            elif self.supervise_stage == 5:
                                # Stage 5: Drag - Moving backwards
                                if self.dragging:
                                    status_color = (128, 0, 128)  # Purple - dragging
                                    status_text = "DRAGGING BACKWARDS"
                                else:
                                    status_color = (0, 128, 255)  # Light blue - drag complete
                                    status_text = "DRAG COMPLETE"
                            elif self.supervise_stage == 7:
                                # Stage 7: Reset - Gripper opening and depth control to 0.58m
                                if self.gripper_opening:
                                    elapsed_time = time.time() - self.gripper_open_start_time
                                    if elapsed_time < self.gripper_open_duration:
                                        status_color = (255, 165, 0)  # Orange - gripper opening
                                        status_text = f"GRIPPER OPENING ({elapsed_time:.1f}s/{self.gripper_open_duration:.1f}s)"
                                    else:
                                        status_color = (255, 255, 0)  # Yellow - gripper opened, depth control
                                        status_text = f"DEPTH RESET (target: {self.reset_target_depth}m)"
                                else:
                                    status_color = (255, 165, 0)  # Orange - starting reset
                                    status_text = "STARTING RESET"
                            elif self.supervise_stage == 6:
                                # Stage 6: Regrasp
                                stage_elapsed = time.time() - self.stage_start_time
                                
                                if not self.regrasp_gripper_opening:
                                    status_color = (255, 165, 0)  # Orange - starting gripper release
                                    status_text = "REGRASP: STARTING GRIPPER RELEASE"
                                elif self.regrasp_gripper_opening and not hasattr(self, '_regrasp_gripper_open_logged'):
                                    gripper_elapsed = time.time() - self.regrasp_gripper_open_start_time
                                    status_color = (255, 165, 0)  # Orange - gripper opening
                                    status_text = f"REGRASP: OPENING GRIPPER ({gripper_elapsed:.1f}s/{self.gripper_open_duration:.1f}s)"
                                else:
                                    movement_elapsed = stage_elapsed - self.gripper_open_duration
                                    # Use unified timing for all episodes
                                    backward_duration = 3.5
                                    left_start, left_end = 1.5, 2.5
                                    right_start, right_end = 2.5, 3.5
                                    
                                    if movement_elapsed < backward_duration:
                                        status_color = (128, 0, 128)  # Purple - backward movement
                                        status_text = f"REGRASP: BACKWARD ({movement_elapsed:.1f}s/{backward_duration:.1f}s)"
                                        # Show overlapping left/right movements
                                        if left_start <= movement_elapsed < left_end:
                                            status_text += " + LEFT"
                                        elif right_start <= movement_elapsed < right_end:
                                            status_text += " + RIGHT"
                                    elif movement_elapsed < backward_duration + 0.5:
                                        status_color = (0, 255, 255)  # Cyan - down movement
                                        status_text = f"REGRASP: DOWN ({movement_elapsed-backward_duration:.1f}s/0.5s)"
                                    else:
                                        # Forward movement, gripper closing, and drag phase
                                        if hasattr(self, 'regrasp_dragging') and self.regrasp_dragging:
                                            # Drag phase
                                            drag_elapsed = time.time() - self.regrasp_drag_start_time
                                            status_color = (255, 0, 255)  # Magenta - drag phase
                                            status_text = f"REGRASP: DRAG ({drag_elapsed:.1f}s/{self.drag_duration:.1f}s)"
                                        elif self.regrasp_gripper_closing:
                                            elapsed_time = time.time() - self.regrasp_gripper_start_time
                                            status_color = (0, 255, 0)  # Green - gripper closing
                                            status_text = f"REGRASP: GRIPPER CLOSING ({elapsed_time:.1f}s/{self.gripper_close_duration:.1f}s)"
                                        else:
                                            status_color = (0, 165, 255)  # Blue - moving forward
                                            status_text = "REGRASP: FORWARD + PROXIMITY DETECT"
                            else:
                                # Fallback for unknown stages
                                status_color = (128, 128, 128)  # Gray
                                status_text = f"UNKNOWN STAGE {self.supervise_stage}"
                            
                            cv2.putText(sam2_bgr, status_text, (10, sam2_bgr.shape[0] - 10), 
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)
                    
                    # Add UI overlay for camera display
                    sam2_bgr = self.draw_fps_on_frame(sam2_bgr)
                    
                    # Record camera 0 annotated frame at original resolution (after all annotations)
                    if self.recording_video:
                        self.record_video_frame('camera0_annotated', sam2_bgr)
                    
                    cv2.imshow('Camera 0 - Grounded SAM2 Tracking', sam2_bgr)
            
            # External Cameras 2x2 Grid Display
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

                top_left = make_tile(self.latest_ext_frames.get('ext_back_left'), 'Back Left')
                top_right = make_tile(self.latest_ext_frames.get('ext_back_right'), 'Back Right')
                bottom_left = make_tile(self.latest_ext_frames.get('ext_front_left'), 'Front Left')
                bottom_right = make_tile(self.latest_ext_frames.get('ext_front_right'), 'Front Right')
                top = np.hstack((top_left, top_right))
                bottom = np.hstack((bottom_left, bottom_right))
                external_grid = np.vstack((top, bottom))
                cv2.imshow('External Cameras', external_grid)
            except Exception as grid_e:
                pass
            
            # Update frame count
            self.frame_count += 1
            
        except Exception as e:
            print(f"Error updating displays: {e}")

    def _add_overlay_info(self, frame):
        """Add overlay information to frame"""
        try:
            # Status information
            y_offset = 30
            info_lines = [
                f"FPS: {self.current_fps:.1f}",
                f"Recording: {'ON' if self.recording else 'OFF'}",
                f"Video Recording: {'ON' if self.recording_video else 'OFF'}",
                f"Episode: {self.current_episode}",
            ]
            for line in info_lines:
                cv2.putText(frame, line, (10, y_offset), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                y_offset += 25
                
        except Exception as e:
            print(f"Error adding overlay: {e}")

    def control_recording(self):
        def on_press(key):
            try:
                if key.char == 't':
                    if self.enable_sam2:
                        self.trigger_random_selection()
                        
                elif key.char == 'm':
                    # Switch to manual mode
                    if self.self_supervise_mode:
                        self.stop_self_supervise_mode()
                        print("Switched to MANUAL control")
                    else:
                        print("Already in manual mode")
                        
                elif key.char == 'a':
                    # Start self-supervise mode (object centering)
                    if not self.self_supervise_mode:
                        if self.start_self_supervise_mode():
                            print("Started SELF-SUPERVISE mode - centering tracked object")
                        else:
                            print("Failed to start self-supervise mode")
                    else:
                        print("Already in self-supervise mode")
                        
                elif key.char == 'p':
                    # Discard episode and proceed straight to Stage 5
                    print("'p' key pressed - discarding episode and advancing to Stage 5")
                    self.discard_current_episode()
                    
                elif key.char == 'q':
                    print("Quitting...")
                    self.stopped = True
                    return False
                    
            except AttributeError:
                if key == keyboard.Key.esc:
                    self.stopped = True
                    return False

        with keyboard.Listener(on_press=on_press) as listener:
            listener.join()

    def start_monitoring(self):
        """Start camera monitoring with all features"""
        print("=" * 60)
        print("QYSEA CAMERA MONITOR WITH SELF-SUPERVISED DATA COLLECTION")
        
        # Display window information
        windows = []
        if self.qy_cam_media_stream_manage:
            windows.append(f"QYSEA {self.camera_name}")
        if self.enable_depth:
            windows.append("Depth Estimation")
        if self.enable_sam2:
            windows.append("Camera 0 - Grounded SAM2 Tracking")
            
        if windows:
            print(f"Display Windows: {', '.join(windows)}")
        
        # Display video recording information
        if self.enable_video_recording:
            print("Video Recording: ENABLED")
            print("  Four video streams will be saved to data/raw_videos during episodes:")
            print("  1. camera0_raw - Raw frames from Camera 0 (original resolution)")
            print("  2. qysea_raw - Raw frames from QYSEA camera (original resolution)")
            print("  3. depth_colorized - Colorized depth maps from QYSEA camera (original resolution)")
            print("  4. camera0_annotated - Camera 0 with SAM2 annotations and overlays (original resolution)")
        else:
            print("Video Recording: DISABLED")
        
        print("Controls:")
        print(" 'a' - Switch to self-supervise mode (automatic episode recording)")
        print("       Stage 1: X-alignment only (recording starts, 10s timeout)")
        print("       Stage 2: X + Y alignment (dual-axis)")
        print("       Stage 3: X + Depth control (target y=140px via action[1])")
        print("       Stage 4: X + Forward movement until depth close, then gripper close")
        print("       Stage 5: Drag - move backwards (-1 action[3]) for 2.0 seconds")
        print("       Stage 6: Regrasp (for all episodes) - gripper release → backward (3.5s) + left/right + down → forward + close → validation + drag (recording stops after drag or validation failure)")
        print("       Stage 7: Reset - gripper open, depth to 0.58m, new object (recording stops & restarts)")
        print("       Episodes auto-end if: object lost OR timeout (120s)")
        print(" 't' - Trigger random object selection")
        print(" 'm' - Switch to manual mode")
        print(" 'q' - Quit")
        print("=" * 60)

        threads = [
            threading.Thread(target=self.camera_thread, daemon=True),
            threading.Thread(target=self.load_latest_action, daemon=True),
            threading.Thread(target=self.action_thread, daemon=True),
            threading.Thread(target=self.status_thread, daemon=True),
            threading.Thread(target=self.data_collection_thread, daemon=True),
            threading.Thread(target=self._auto_control_loop, daemon=True),
            threading.Thread(target=self.control_recording, daemon=True)
        ]

        for t in threads:
            t.start()

        try:
            while not self.stopped:
                self.update_displays()
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                    
        except KeyboardInterrupt:
            print("\nKeyboard interrupt received")

        # Cleanup
        if self.auto_mode:
            self.stop_auto_mode()

    def stop(self):
        """Stop monitoring and clean up resources"""
        self.stopped = True
        
        # Stop video recording if active
        if self.enable_video_recording and self.recording_video:
            self.stop_video_recording()
            
        time.sleep(0.1)  # Give threads time to stop
        cv2.destroyAllWindows()
        try:
            # QYSEA camera cleanup
            if hasattr(self, 'qy_cam_media_stream_manage') and self.qy_cam_media_stream_manage:
                self.qy_cam_media_stream_manage.close_video()
            # Camera 0 cleanup
            if hasattr(self, 'cap') and self.cap is not None:
                self.cap.release()
            # Status manager cleanup
            if hasattr(self, 'status_manage') and self.status_manage is not None:
                self.status_manage.disconnect_rov()
            # SAM2 estimator cleanup
            if hasattr(self, 'sam2_estimator'):
                self.sam2_estimator.cleanup()
        except Exception as e:
            print(f"Error during cleanup: {e}")
        print("Camera monitoring stopped.")


def main():
    def signal_handler(_sig, _frame):
        print('\nInterrupt received, shutting down...')
        if 'monitor' in locals():
            monitor.stop()
        sys.exit(0)
    
    signal.signal(signal.SIGINT, signal_handler)
    
    parser = argparse.ArgumentParser(description='QYSEA Camera Test with Real-time Depth Estimation (QYSEA) and Grounded SAM2 Object Detection/Tracking (Camera 0) - CUDA-accelerated')
    parser.add_argument('--depth-model', choices=['vits', 'vitb', 'vitl'], default='vits',
                        help='Depth model size (vits=small/fast, vitb=medium, vitl=large/slow)')
    parser.add_argument('--object-text', type=str, default='object.',
                        help='Object type to detect (e.g., "person.", "bottle.", "laptop.") - must end with period')
    
    args = parser.parse_args()
    
    monitor = None
    try:
        # Initialize QYSEA camera monitor
        monitor = QYSEAMonitor(
            camera_name="MAIN_CAMERA", 
            depth_model=args.depth_model,
            object_text=args.object_text
        )

        # Start monitoring
        monitor.start_monitoring()

    except KeyboardInterrupt:
        print("\nKeyboard interrupt received")
    except Exception as e:
        print(f"Error initializing cameras: {e}")
        print("Make sure the QYSEA SDK is properly installed and the camera is connected.")
        print("Make sure Depth-Anything and Grounded SAM2 dependencies are properly installed.")
    finally:
        if monitor:
            monitor.stop()


if __name__ == "__main__":
    main()
