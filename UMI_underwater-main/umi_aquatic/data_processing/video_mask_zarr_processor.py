#!/usr/bin/env python3
"""
Video Mask Processor for Zarr Dataset

This script processes raw videos from the regrasp dataset, uses Grounded SAM2 for object detection
and segmentation, allows users to click on detected objects, and saves boolean masks to the zarr dataset.

Usage:
    python video_mask_zarr_processor.py --object-text "object." --input-dir ../data/raw_videos_regrasp --zarr-path ../data/self_data_regrasp.zarr

Controls:
    - Click on detected objects to select them for tracking
    - Press 'd' to re-run object detection
    - Press 'p' to preview tracking through the video
    - Press 's' to save boolean masks to zarr dataset
    - Press 'n' for next video
    - Press 'q' to quit
    - Press 'r' to reset current video selection

Preview Controls:
    - SPACE to pause/resume playback
    - 's' to save masks from preview
    - 'q' to go back to selection
    - ESC to quit completely
"""

import os
import sys
import cv2
import numpy as np
import torch
import argparse
import glob
import re
import gc
from pathlib import Path
import time
from collections import defaultdict
import copy
import zarr

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
GROUNDED_SAM2_DIR = os.path.join(REPO_ROOT, "Grounded-SAM-2")

# Suppress torch._dynamo errors to prevent issues with complex models like Grounding DINO
torch._dynamo.config.suppress_errors = True

# Set CUDA memory management environment variable to avoid fragmentation
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

# Additional CUDA optimization settings for memory management
if torch.cuda.is_available():
    # Enable memory-efficient attention if available
    torch.backends.cuda.enable_flash_sdp(True)
    # Enable memory pool to reduce fragmentation
    torch.cuda.empty_cache()
    # Use deterministic algorithms for reproducibility
    torch.use_deterministic_algorithms(False)

# Add the necessary paths
sys.path.append(REPO_ROOT)
sys.path.append(GROUNDED_SAM2_DIR)
sys.path.append(os.path.join(GROUNDED_SAM2_DIR, "utils"))

# Import Grounded SAM2 for object detection and segmentation
from sam2.build_sam import build_sam2_video_predictor, build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
from torchvision.ops import box_convert
from PIL import Image

# Import the mask utilities used by the tracker
from mask_dictionary_model import MaskDictionaryModel, ObjectInfo

# Note: Avoid importing GroundedSAM2Tracker from self_supervise.py to keep
# this utility independent of QYSEA runtime dependencies.

print("Grounded SAM2 modules loaded successfully")


class LightweightSAM2Tracker:
    """Lightweight SAM2 tracker for video processing without QYSEA dependencies"""
    
    def __init__(self, device='cuda', object_text="object."):
        self.device = device
        # Important: text queries should be lowercase and end with a period.
        if not object_text.endswith('.'):
            object_text += '.'
        self.prompt_text = object_text.lower()
        
        # Set up environment
        if torch.cuda.is_available() and torch.cuda.get_device_properties(0).major >= 8:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        
        # Tracking state
        self.total_frames = 0
        self.objects_count = 0
        self.frame_cache_limit = 100
        
        # Detection control flags
        self.initial_detection_done = False
        self.manual_detection_requested = False
        
        # Store tracking results
        self.last_mask_dict = MaskDictionaryModel()
        self.track_dict = MaskDictionaryModel()
        
        # Single object tracking mode and persistence
        self.single_object_mode = False
        self.selected_object_id = None
        
        # Store last detected objects for overlay display
        self.last_detected_objects = []
        
        # Store object centers from last processed frame
        self.object_centers = {}
        
        # Models
        self.video_predictor = None
        self.processor = None
        self.grounding_model = None
        self.sam2_segmentor = None
        self.inference_state = None
        
        # Memory management
        self.frame_cache_limit = 100  # Reduced from self_supervise.py for memory efficiency
        self.memory_check_interval = 10  # Check memory every N frames
        self.frame_count = 0
        
        # Initialize models
        try:
            self._initialize_models()
        except Exception as e:
            raise RuntimeError(f"Failed to initialize Lightweight SAM2 tracker: {e}")
    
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
            
            # Initialize Grounding DINO
            model_id = "IDEA-Research/grounding-dino-tiny"
            self.processor = AutoProcessor.from_pretrained(model_id)
            self.grounding_model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(self.device)
            
            print("✓ Lightweight SAM2 models initialized successfully")
            
        finally:
            # Restore original working directory
            os.chdir(original_cwd)
    
    def _check_memory_usage(self):
        """Monitor GPU memory usage and return True if cleanup needed"""
        if torch.cuda.is_available():
            memory_allocated = torch.cuda.memory_allocated() / 1024**3  # GB
            _memory_reserved = torch.cuda.memory_reserved() / 1024**3  # GB
            memory_free = (torch.cuda.get_device_properties(0).total_memory / 1024**3) - memory_allocated
            

            
            # Return True if we need aggressive cleanup
            return memory_allocated > 15.0 or memory_free < 2.0
        return False
    
    def _cleanup_memory(self, reason="High memory usage"):
        """Clean up GPU memory with object restoration similar to self_supervise.py"""
        print(f"[Memory Cleanup] Cleaning up GPU memory due to: {reason}")
        
        # Store current tracking state if in single object mode
        preserved_mask_dict = copy.deepcopy(self.last_mask_dict) if self.single_object_mode else None
        preserved_track_dict = copy.deepcopy(self.track_dict) if self.single_object_mode else None
        
        # Clear CUDA cache
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        
        # Reset inference state if it exists
        if hasattr(self, 'inference_state') and self.inference_state is not None:
            # Store current state before cleanup
            preserved_height = self.inference_state.get("video_height")
            preserved_width = self.inference_state.get("video_width")
            
            # Clear old state
            del self.inference_state
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            # Create fresh inference state
            self.inference_state = self.video_predictor.init_state()
            self.inference_state["images"] = torch.empty((0, 3, 1024, 1024), device=self.device)
            if preserved_height and preserved_width:
                self.inference_state["video_height"] = preserved_height
                self.inference_state["video_width"] = preserved_width
        
        # Clear tracking dictionaries to reduce memory
        self.last_mask_dict = MaskDictionaryModel()
        self.track_dict = MaskDictionaryModel()
        self.objects_count = 0
        
        # Attempt to restore single object mode if applicable
        if self.single_object_mode and preserved_mask_dict is not None:
            print(f"[Single Object Mode] Attempting to restore tracking after memory cleanup")
            try:
                # Need to add a frame first to restore objects
                if hasattr(self, '_last_frame') and self._last_frame is not None:
                    frame_idx = self.video_predictor.add_new_frame(self.inference_state, self._last_frame)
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
                    print(f"[Single Object Mode] Successfully restored tracking after memory cleanup")
                    
            except Exception as restore_error:
                print(f"[Single Object Mode] Failed to restore tracking: {restore_error}")
                # Exit single object mode if restoration fails
                self.single_object_mode = False
                print("[Single Object Mode] Exiting single object mode due to restoration failure")
        
        print(f"[Memory Cleanup] Cleanup completed")
    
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
    
    def track_frame(self, frame):
        """Process a single frame with efficient tracking and memory management"""
        if frame is None:
            return frame
        
        # Store frame for potential restoration purposes
        self._last_frame = frame.copy()
        
        # Increment frame count for memory management
        self.frame_count += 1
        
        # Check memory usage periodically and cleanup if needed
        if self.frame_count % self.memory_check_interval == 0:
            if self._check_memory_usage():
                try:
                    self._cleanup_memory("Periodic memory cleanup")
                except Exception as e:
                    print(f"[Warning] Memory cleanup failed: {e}")
        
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
            should_detect = False
            
            # Initial detection on first frame
            if not self.initial_detection_done and self.total_frames == 0:
                should_detect = True
                print("[Initial Detection] Performing initial object detection")
            
            # Manual detection when requested
            elif self.manual_detection_requested:
                self.manual_detection_requested = False  # Reset the flag
                print("[Manual Detection] Performing manual object detection")
                should_detect = True
            
            # Skip detection if in single object mode and we still have objects being tracked
            elif self.single_object_mode and len(self.last_mask_dict.labels) > 0:
                should_detect = False
            
            # Memory management check
            if self._check_memory_usage():
                print(f"[Memory Management] Forcing reset due to high memory usage at frame {self.total_frames}")
                should_detect = True
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                
            if should_detect:
                print(f"Processing detection frame at index: {self.total_frames}")
                
                # Initialize video dimensions if needed
                if (self.inference_state is None or
                    self.inference_state.get("video_height") is None or
                    self.inference_state.get("video_width") is None):
                    
                    if self.inference_state is None:
                        self.inference_state = self.video_predictor.init_state()
                        self.inference_state["images"] = torch.empty((0, 3, 1024, 1024), device=self.device)
                    
                    self.inference_state["video_height"] = image_np.shape[0]
                    self.inference_state["video_width"] = image_np.shape[1]

                # Memory management: reset if cache limit exceeded
                if self.inference_state["images"].shape[0] > self.frame_cache_limit:
                    self._reset_inference_state_with_restoration(image_np, f"cache limit exceeded ({self.frame_cache_limit} frames)")
                    # Skip detection if we successfully restored single object tracking
                    if self.single_object_mode and len(self.last_mask_dict.labels) > 0:
                        should_detect = False

                if should_detect:
                    # 1.1 GroundingDINO object detection
                    inputs = self.processor(images=img_pil, text=self.prompt_text, return_tensors="pt").to(self.device)
                    with torch.no_grad():
                        outputs = self.grounding_model(**inputs)
                    
                    results = self.processor.post_process_grounded_object_detection(
                        outputs,
                        inputs.input_ids,
                        box_threshold=0.25,
                        text_threshold=0.25,
                        target_sizes=[(224, 224)]
                    )
                    
                    boxes = results[0]["boxes"]
                    labels = results[0]["labels"]
                    
                    if boxes.shape[0] > 0:
                        # Scale boxes back to original image size
                        scale_y = original_size[0] / 224
                        scale_x = original_size[1] / 224
                        
                        boxes[:, 0] *= scale_x  # x1
                        boxes[:, 1] *= scale_y  # y1  
                        boxes[:, 2] *= scale_x  # x2
                        boxes[:, 3] *= scale_y  # y2
                        
                        # SAM2 segmentation from detection boxes
                        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
                            self.sam2_segmentor.set_image(image_np)
                            masks, _scores, _logits = self.sam2_segmentor.predict(
                                point_coords=None,
                                point_labels=None,
                                box=boxes,
                                multimask_output=False,
                            )
                        
                        # Convert the mask shape to (n, H, W)
                        if masks.ndim == 2:
                            masks = masks[None]
                        elif masks.ndim == 4:
                            masks = masks.squeeze(1)
                        
                        # Store detection results
                        self.last_detected_objects = []
                        for i, (box, label, mask) in enumerate(zip(boxes, labels, masks)):
                            self.last_detected_objects.append({
                                'box': box,
                                'label': label,
                                'mask': mask,
                                'id': i
                            })
                        
                        print(f"[Detection] Found {len(boxes)} {self.prompt_text.strip('.')} objects")
                        self.initial_detection_done = True
                    else:
                        print(f"[Detection] No {self.prompt_text.strip('.')} objects found")
                        self.last_detected_objects = []
            
            # Step 2: Use incremental tracking for intermediate frames.
            # Check memory before adding a frame to reduce OOM risk.
            if torch.cuda.is_available():
                memory_allocated = torch.cuda.memory_allocated() / 1024**3  # GB
                if memory_allocated > 18.0:  # If using more than 18GB
                    torch.cuda.empty_cache()
            
            # Process tracking for current frame with memory error handling
            try:
                frame_idx = self.video_predictor.add_new_frame(self.inference_state, image_np)
            except torch.OutOfMemoryError as e:
                print(f"[CUDA Memory Error] In add_new_frame: {e}")
                print("[Memory Recovery] Attempting to recover from OOM error...")
                
                # Immediate memory cleanup
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                
                # Reset inference state and try again
                try:
                    frame_idx, frame_masks = self._reset_inference_state_with_restoration(image_np, "CUDA OOM during add_new_frame")
                    print("[Memory Recovery] Successfully recovered from OOM error")
                except Exception as recovery_error:
                    print(f"[Memory Recovery Failed] Could not recover: {recovery_error}")
                    # Return original frame if recovery fails
                    self._last_result = frame
                    self._last_frame_time = time.time()
                    return frame
            except Exception as e:
                print(f"[Error] Unexpected error in add_new_frame: {e}")
                self._last_result = frame
                self._last_frame_time = time.time()
                return frame
            
            # Step 3: Tracking propagation using the video predictor
            frame_masks = MaskDictionaryModel()
            
            if len(self.last_mask_dict.labels) > 0:
                # Continue tracking existing objects with infer_single_frame.
                try:
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
                        frame_idx, obj_ids, video_res_masks = self.video_predictor.infer_single_frame(
                            inference_state=self.inference_state,
                            frame_idx=frame_idx,
                        )
                    
                    # Update the mask dictionary based on tracked masks
                    for i, obj_id in enumerate(obj_ids):
                        out_mask = video_res_masks[i] > 0.0
                        
                        # Handle missing object IDs gracefully
                        class_name = f"{self.prompt_text.strip('.')}_tracked"
                        
                        object_info = ObjectInfo(
                            instance_id=obj_id,
                            mask=out_mask[0] if out_mask.ndim > 2 else out_mask,
                            class_name=class_name
                        )
                        frame_masks.labels[obj_id] = object_info
                        
                except torch.OutOfMemoryError as e:
                    print(f"[CUDA Memory Error] In tracking inference: {e}")
                    print("[Memory Recovery] Attempting to recover from tracking OOM error...")
                    
                    # Immediate memory cleanup
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
                    
                    # Reset tracking and continue with empty masks
                    self.last_mask_dict = MaskDictionaryModel()
                    self.objects_count = 0
                    frame_masks = MaskDictionaryModel()
                    
                    # Try to reset inference state for next frame
                    try:
                        self._reset_inference_state_with_restoration(image_np, "CUDA OOM during tracking")
                    except Exception as reset_error:
                        print(f"[Memory Recovery Warning] State reset failed: {reset_error}")
                        
                except (RuntimeError, AssertionError) as e:
                    if "No conditioning points provided" in str(e):
                        print(f"[Warning] No conditioning points in inference state, resetting tracking dictionaries")
                        self.last_mask_dict = MaskDictionaryModel()
                        self.objects_count = 0
                        frame_masks = MaskDictionaryModel()
                    else:
                        print(f"[Tracking Error] {e}")
                        frame_masks = MaskDictionaryModel()
            
            # Keep behavior simple when tracking is lost: continue with empty masks.
            
            # Update tracking state
            if len(frame_masks.labels) > 0:
                self.last_mask_dict = frame_masks
            
            # Update object centers for display
            self.object_centers = {}
            for obj_id, obj_info in frame_masks.labels.items():
                if hasattr(obj_info, 'mask') and obj_info.mask is not None:
                    mask = obj_info.mask
                    if torch.is_tensor(mask):
                        mask = mask.cpu().numpy()
                    
                    # Calculate center of mass
                    # Handle different mask dimensions
                    if mask.ndim > 2:
                        mask = mask.squeeze()  # Remove extra dimensions
                    
                    if mask.ndim == 2:
                        y_coords, x_coords = np.where(mask > 0)
                        if len(x_coords) > 0 and len(y_coords) > 0:
                            center_x = int(np.mean(x_coords))
                            center_y = int(np.mean(y_coords))
                            self.object_centers[obj_id] = (center_x, center_y)
                    else:
                        print(f"Warning: Unexpected mask dimensions: {mask.shape}")
                        self.object_centers[obj_id] = (0, 0)  # Fallback center
            
            # Visualize results
            result = self._visualize_frame(image_np, frame_masks)
            
            # Cache result for fast path
            self._last_result = result
            self._last_frame_time = time.time()
            
            self.total_frames += 1
            return result
            
        except torch.OutOfMemoryError as e:
            print(f"[CUDA Memory Error] Critical OOM in track_frame: {e}")
            print("[Memory Recovery] Attempting comprehensive memory cleanup...")
            
            # Comprehensive memory cleanup
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            
            # Reset all tracking state
            self.last_mask_dict = MaskDictionaryModel()
            self.objects_count = 0
            self.last_detected_objects = []
            
            # Try to reinitialize inference state
            try:
                if hasattr(self, 'inference_state') and self.inference_state is not None:
                    del self.inference_state
                    torch.cuda.empty_cache()
                
                self.inference_state = self.video_predictor.init_state()
                self.inference_state["images"] = torch.empty((0, 3, 1024, 1024), device=self.device)
                print("[Memory Recovery] Successfully reset inference state")
            except Exception as reset_error:
                print(f"[Memory Recovery Failed] Could not reset state: {reset_error}")
            
            return frame
            
        except Exception as e:
            print(f"Error in track_frame: {e}")
            import traceback
            traceback.print_exc()
            
            # Clean up in case of any error
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            return frame
    
    def _visualize_frame(self, image_np, frame_masks):
        """Visualize frame with masks"""
        if frame_masks is None or len(frame_masks.labels) == 0:
            return image_np
            
        result = image_np.copy()
        
        # Draw masks and centers
        for obj_id, obj_info in frame_masks.labels.items():
            if hasattr(obj_info, 'mask') and obj_info.mask is not None:
                mask = obj_info.mask
                if torch.is_tensor(mask):
                    mask = mask.cpu().numpy()
                
                # Create colored mask overlay
                color_mask = np.zeros_like(result, dtype=np.uint8)
                color = (0, 255, 255)  # Yellow color for tracking
                color_mask[mask > 0] = color
                
                # Blend with original frame
                alpha = 0.3
                result = cv2.addWeighted(result, 1 - alpha, color_mask, alpha, 0)
                
                # Draw center if available
                if obj_id in self.object_centers:
                    center = self.object_centers[obj_id]
                    cv2.circle(result, center, 5, (0, 0, 255), -1)  # Red center dot
        
        return result
    
    def select_object_by_index(self, object_index):
        """Select a specific object by index for single object tracking"""
        if object_index < len(self.last_detected_objects):
            # Clear existing tracking
            self.last_mask_dict = MaskDictionaryModel()
            self.objects_count = 0
            
            # Get the selected object
            selected_obj = self.last_detected_objects[object_index]
            mask = selected_obj['mask']
            if torch.is_tensor(mask):
                mask = mask.cpu().numpy()
            
            # Add to current frame in video predictor
            if self.inference_state is not None:
                current_frame_idx = self.inference_state["images"].shape[0] - 1
                if current_frame_idx >= 0:
                    obj_id = 0  # Use ID 0 for single object mode
                    
                    try:
                        _frame_idx, _object_ids, _mask_logits = self.video_predictor.add_new_mask(
                            self.inference_state,
                            current_frame_idx,
                            obj_id,
                            mask,
                        )
                        
                        # Store in tracking state
                        box = selected_obj['box']
                        if torch.is_tensor(box):
                            box = box.cpu().numpy()
                        
                        obj_info = ObjectInfo(
                            instance_id=obj_id,
                            mask=mask,
                            class_name=selected_obj['label'],
                            x1=int(box[0]),
                            y1=int(box[1]),
                            x2=int(box[2]),
                            y2=int(box[3])
                        )
                        self.last_mask_dict.labels[obj_id] = obj_info
                        self.single_object_mode = True
                        
                        print(f"Selected object {object_index} for single object tracking")
                        return True
                    except Exception as e:
                        print(f"Error selecting object: {e}")
                        return False
        
        return False
    
    def cleanup(self):
        """Clean up resources and memory comprehensively"""
        print("[Cleanup] Starting comprehensive memory cleanup...")
        
        # Reset all tracking state
        self.last_mask_dict = MaskDictionaryModel()
        self.track_dict = MaskDictionaryModel()
        self.objects_count = 0
        self.total_frames = 0
        self.frame_count = 0
        self.single_object_mode = False
        self.last_detected_objects = []
        self.object_centers = {}
        
        # Clear cache tracking
        if hasattr(self, '_last_result'):
            del self._last_result
        if hasattr(self, '_last_frame_time'):
            del self._last_frame_time
        
        # Clean up inference state
        if hasattr(self, 'inference_state') and self.inference_state is not None:
            try:
                del self.inference_state
                self.inference_state = None
            except Exception as e:
                print(f"[Cleanup Warning] Error cleaning inference state: {e}")
        
        # Comprehensive CUDA cleanup
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            # Force garbage collection
            import gc
            gc.collect()
            torch.cuda.empty_cache()
        
        print("[Cleanup] Memory cleanup completed")


class VideoMaskZarrProcessor:
    """Video processing class that uses Grounded SAM2 for object detection and saves to zarr"""
    
    def __init__(self, device='cuda', object_text="object.", zarr_path="../data/self_data_regrasp.zarr"):
        self.device = device
        self.zarr_path = zarr_path
        
        # Important: text queries should be lowercase and end with a period.
        if not object_text.endswith('.'):
            object_text += '.'
        self.prompt_text = object_text.lower()
        
        # Set up environment settings used by the tracker.
        if torch.cuda.is_available() and torch.cuda.get_device_properties(0).major >= 8:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        
        # Tracking state
        self.total_frames = 0
        self.objects_count = 0
        self.frame_cache_limit = 100
        
        # Detection control flags
        self.initial_detection_done = False
        self.manual_detection_requested = False
        
        # Store tracking results
        self.last_mask_dict = MaskDictionaryModel()
        self.track_dict = MaskDictionaryModel()
        
        # Single object tracking mode
        self.single_object_mode = False
        self.selected_object_id = None
        
        # Store last detected objects for overlay display
        self.last_detected_objects = []
        
        # Models
        self.video_predictor = None
        self.processor = None
        self.grounding_model = None
        self.sam2_segmentor = None
        self.inference_state = None
        
        # Mouse callback state
        self.click_pos = None
        self.frame_for_selection = None
        self.detected_boxes = None
        self.detected_labels = None
        self.detection_frame_idx = None  # Track which frame was used for detection
        self.overlapping_objects = []  # Track objects at last click position
        self.current_overlap_idx = 0   # Index in overlapping_objects list
        
        # Load exclusion mask (similar to self_supervise.py)
        self.exclusion_mask = self.load_exclusion_mask("mask.png")
        
        # Initialize models
        try:
            self._initialize_models()
        except Exception as e:
            raise RuntimeError(f"Failed to initialize Grounded SAM2 processor: {e}")
    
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
            
            # Initialize Grounding DINO
            model_id = "IDEA-Research/grounding-dino-tiny"
            self.processor = AutoProcessor.from_pretrained(model_id)
            self.grounding_model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(self.device)
            
            print("✓ Grounded SAM2 models initialized successfully")
            
        finally:
            # Restore original working directory
            os.chdir(original_cwd)
    
    def load_exclusion_mask(self, mask_path="mask.png"):
        """Load and prepare exclusion mask for object detection (similar to self_supervise.py)"""
        try:
            # Resolve relative mask paths across common locations.
            if not os.path.isabs(mask_path):
                script_dir = os.path.dirname(os.path.abspath(__file__))
                repo_root = os.path.abspath(os.path.join(script_dir, ".."))
                candidates = [
                    os.path.abspath(mask_path),  # current working directory
                    os.path.join(script_dir, mask_path),  # data_processing/
                    os.path.join(repo_root, "teleop_data", mask_path),  # teleop_data/
                ]
                mask_path = next((p for p in candidates if os.path.exists(p)), candidates[0])
            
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
        """Apply exclusion mask to frame before object detection (similar to self_supervise.py)"""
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
    
    def _reset_inference_state(self, image_np):
        """Reset the SAM2 inference state for a new video"""
        print("Resetting inference state for new video")
        
        # Clear CUDA cache
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        # Reset inference state completely
        if self.inference_state is not None:
            del self.inference_state
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        
        self.inference_state = self.video_predictor.init_state()
        self.inference_state["images"] = torch.empty((0, 3, 1024, 1024), device=self.device)
        self.inference_state["video_height"] = image_np.shape[0]
        self.inference_state["video_width"] = image_np.shape[1]
        
        # Reset tracking dictionaries
        self.last_mask_dict = MaskDictionaryModel()
        self.track_dict = MaskDictionaryModel()
        self.objects_count = 0
        self.total_frames = 0
        self.initial_detection_done = False
        self.single_object_mode = False
        self.selected_object_id = None
    
    def _detect_objects_in_frame(self, frame):
        """Detect objects in a single frame and return boxes, labels, masks"""
        try:
            # Convert to PIL Image and resize for processing
            image_np = frame.copy()
            
            # Apply exclusion mask for object detection (similar to self_supervise.py)
            image_np = self.apply_exclusion_mask(image_np, self.exclusion_mask)
            
            original_size = image_np.shape[:2]  # Store original (H, W) for coordinate scaling
            img_pil = cv2.resize(image_np, (224, 224), interpolation=cv2.INTER_LINEAR)
            
            # GroundingDINO object detection
            inputs = self.processor(images=img_pil, text=self.prompt_text, return_tensors="pt").to(self.device)
            with torch.no_grad():
                outputs = self.grounding_model(**inputs)
            
            results = self.processor.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                box_threshold=0.20,
                text_threshold=0.15,
                target_sizes=[(224, 224)]
            )
            
            boxes = results[0]["boxes"]
            labels = results[0]["labels"]
            
            if boxes.shape[0] > 0:
                # Scale boxes back to original image size
                scale_y = original_size[0] / 224
                scale_x = original_size[1] / 224
                
                boxes[:, 0] *= scale_x  # x1
                boxes[:, 1] *= scale_y  # y1  
                boxes[:, 2] *= scale_x  # x2
                boxes[:, 3] *= scale_y  # y2
                
                # SAM2 segmentation from detection boxes
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
                    self.sam2_segmentor.set_image(image_np)
                    masks, _scores, _logits = self.sam2_segmentor.predict(
                        point_coords=None,
                        point_labels=None,
                        box=boxes,
                        multimask_output=False,
                    )
                
                # Convert the mask shape to (n, H, W)
                if masks.ndim == 2:
                    masks = masks[None]
                elif masks.ndim == 4:
                    masks = masks.squeeze(1)
                
                return boxes, labels, masks
            else:
                return None, None, None
                
        except Exception as e:
            print(f"Error in object detection: {e}")
            return None, None, None
    
    def _draw_detections(self, frame, boxes, labels, masks=None):
        """Draw detection boxes and labels on frame"""
        if boxes is None or len(boxes) == 0:
            return frame
        
        display_frame = frame.copy()
        
        for i, (box, label) in enumerate(zip(boxes, labels)):
            if torch.is_tensor(box):
                box = box.cpu().numpy()
            x1, y1, x2, y2 = box.astype(int)
            
            # Draw bounding box
            cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Draw label
            label_text = f"{i}: {label}"
            cv2.putText(display_frame, label_text, (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            # Draw mask if available
            if masks is not None and i < len(masks):
                mask = masks[i]
                if torch.is_tensor(mask):
                    mask = mask.cpu().numpy()
                
                # Create colored mask overlay
                color_mask = np.zeros_like(frame, dtype=np.uint8)
                color = (0, 0, 255)  # Red color for mask
                color_mask[mask > 0] = color
                
                # Blend with original frame
                alpha = 0.3
                display_frame = cv2.addWeighted(display_frame, 1 - alpha, color_mask, alpha, 0)
        
        return display_frame
    
    def _mouse_callback(self, event, x, y, _flags, _param):
        """Mouse callback for object selection"""
        if event == cv2.EVENT_LBUTTONDOWN:
            self.click_pos = (x, y)
            print(f"Mouse clicked at: ({x}, {y})")
    
    def _find_clicked_object(self, click_pos, boxes):
        """Find which object was clicked based on bounding boxes with improved overlap handling"""
        if boxes is None or click_pos is None:
            return None
        
        x, y = click_pos
        candidate_boxes = []
        
        # First, find all boxes that contain the click point
        for i, box in enumerate(boxes):
            if torch.is_tensor(box):
                box = box.cpu().numpy()
            x1, y1, x2, y2 = box.astype(int)
            if x1 <= x <= x2 and y1 <= y <= y2:
                # Calculate box area and distance from click to box center
                box_area = (x2 - x1) * (y2 - y1)
                center_x = (x1 + x2) / 2
                center_y = (y1 + y2) / 2
                distance_to_center = ((x - center_x) ** 2 + (y - center_y) ** 2) ** 0.5
                
                candidate_boxes.append({
                    'index': i,
                    'area': box_area,
                    'distance': distance_to_center,
                    'box': box
                })
        
        # Store overlapping objects for cycling
        self.overlapping_objects = [c['index'] for c in candidate_boxes]
        self.current_overlap_idx = 0
        
        if not candidate_boxes:
            return None
        
        if len(candidate_boxes) == 1:
            return candidate_boxes[0]['index']
        
        # Multiple overlapping boxes - use smart selection
        print(f"Found {len(candidate_boxes)} overlapping objects at click position")
        print(f"Press 'c' to cycle through overlapping objects")
        
        # Strategy 1: Prefer smaller boxes (more specific selections)
        # But also consider distance to center to handle edge cases
        best_candidate = min(candidate_boxes, 
                           key=lambda c: (c['area'] * 0.7) + (c['distance'] * 0.3))
        
        selected_idx = best_candidate['index']
        print(f"Selected object {selected_idx} (smallest/closest among overlapping boxes)")
        
        return selected_idx
    
    def _cycle_overlapping_objects(self):
        """Cycle to the next overlapping object at the last click position"""
        if not self.overlapping_objects:
            return None
        
        self.current_overlap_idx = (self.current_overlap_idx + 1) % len(self.overlapping_objects)
        selected_idx = self.overlapping_objects[self.current_overlap_idx]
        print(f"Cycled to object {selected_idx} ({self.current_overlap_idx + 1}/{len(self.overlapping_objects)} overlapping objects)")
        return selected_idx
    
    def process_video_for_selection(self, video_path):
        """Process video to allow object selection"""
        print(f"Processing video for object selection: {video_path}")
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Error: Could not open video {video_path}")
            return None
        
        # Load all frames for navigation
        all_frames = []
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        while True:
            ret, f = cap.read()
            if not ret:
                break
            all_frames.append(f.copy())
        
        if len(all_frames) == 0:
            print("Error: No frames found in video")
            cap.release()
            return None
        
        current_frame_idx = len(all_frames) - 200  # Start on last frame instead of first
        frame = all_frames[current_frame_idx]
        
        # Reset inference state for new video
        self._reset_inference_state(frame)
        
        # Detect objects in first frame
        boxes, labels, masks = self._detect_objects_in_frame(frame)
        
        if boxes is None:
            print("No objects detected in the video")
            cap.release()
            return None
        
        print(f"Detected {len(boxes)} objects: {labels}")
        
        # Store detection results for selection
        self.frame_for_selection = frame.copy()
        self.detected_boxes = boxes
        self.detected_labels = labels
        self.detection_frame_idx = current_frame_idx  # Store which frame was used for detection
        self.click_pos = None
        
        # Create window and set mouse callback
        window_name = f"Select Object - {os.path.basename(video_path)}"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(window_name, self._mouse_callback)
        
        selected_object_idx = None
        
        while True:
            # Get current frame
            frame = all_frames[current_frame_idx]
            
            # Draw detections
            display_frame = self._draw_detections(frame, boxes, labels, masks)
            
            # Add instructions (split into multiple lines for better readability)
            cv2.putText(display_frame, "Click on an object to select it", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(display_frame, "Controls: '['/']'=prev/next frame, 's'=save, 'p'=preview", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(display_frame, "'d'=redetect, 'c'=cycle overlaps, 'n'=next, 'q'=quit, 'r'=reset", (10, 85),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(display_frame, f"Frame: {current_frame_idx + 1}/{len(all_frames)}", (10, 110),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Show mask status
            if self.exclusion_mask is not None:
                cv2.putText(display_frame, "Exclusion mask: ACTIVE", (10, 135),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            else:
                cv2.putText(display_frame, "Exclusion mask: OFF", (10, 135),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            
            # Check for object selection
            if self.click_pos is not None:
                clicked_idx = self._find_clicked_object(self.click_pos, boxes)
                if clicked_idx is not None:
                    selected_object_idx = clicked_idx
                    print(f"Selected object {clicked_idx}: {labels[clicked_idx]}")
                    
                    # Highlight selected object
                    box = boxes[clicked_idx]
                    if torch.is_tensor(box):
                        box = box.cpu().numpy()
                    x1, y1, x2, y2 = box.astype(int)
                    cv2.rectangle(display_frame, (x1, y1), (x2, y2), (255, 255, 0), 3)
                    cv2.putText(display_frame, f"SELECTED: {labels[clicked_idx]}", (x1, y1 - 10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
                
                self.click_pos = None
            
            cv2.imshow(window_name, display_frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                cv2.destroyAllWindows()
                cap.release()
                return 'quit'
            elif key == ord('n'):
                cv2.destroyAllWindows()
                cap.release()
                return 'next'
            elif key == ord('r'):
                selected_object_idx = None
                self.click_pos = None
                print("Selection reset")
            elif key == ord('c'):
                # Cycle through overlapping objects at last click position
                if self.overlapping_objects:
                    cycled_idx = self._cycle_overlapping_objects()
                    if cycled_idx is not None:
                        selected_object_idx = cycled_idx
                        print(f"Cycled to object {cycled_idx}: {labels[cycled_idx]}")
                else:
                    print("No overlapping objects to cycle through. Click on objects first.")
            elif key == ord('['):
                # Previous frame
                if current_frame_idx > 0:
                    current_frame_idx -= 1
            elif key == ord(']'):
                # Next frame
                if current_frame_idx < len(all_frames) - 1:
                    current_frame_idx += 1
            elif key == ord('d'):
                # Re-run detection on current frame
                print(f"Re-running object detection on frame {current_frame_idx + 1}...")
                frame = all_frames[current_frame_idx]
                self._reset_inference_state(frame)
                boxes, labels, masks = self._detect_objects_in_frame(frame)
                
                if boxes is None:
                    print("No objects detected after re-detection")
                    continue
                
                print(f"Re-detected {len(boxes)} objects: {labels}")
                self.detected_boxes = boxes
                self.detected_labels = labels
                self.detection_frame_idx = current_frame_idx  # Update detection frame index
                selected_object_idx = None
                self.click_pos = None
            elif key == ord('p') and selected_object_idx is not None:
                # Preview tracking - start from beginning but remember selection frame
                cv2.destroyWindow(window_name)
                preview_result = self._preview_tracking(video_path, selected_object_idx, all_frames, current_frame_idx)
                cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
                cv2.setMouseCallback(window_name, self._mouse_callback)
                if preview_result == 'save':
                    cv2.destroyAllWindows()
                    cap.release()
                    return selected_object_idx
                elif preview_result == 'quit':
                    cv2.destroyAllWindows()
                    cap.release()
                    return 'quit'
            elif key == ord('s') and selected_object_idx is not None:
                cv2.destroyAllWindows()
                cap.release()
                return selected_object_idx
        
        cv2.destroyAllWindows()
        cap.release()
        
        # Clean up memory before returning (no tracker to cleanup in this class)
        return None
    
    def _preview_tracking(self, video_path, selected_object_idx, all_frames=None, selection_frame_idx=0):
        """Preview bidirectional tracking of selected object - shows forward, backward, then combined tracking"""
        # Use the stored detection frame index instead of the selection frame index
        detection_frame_idx = self.detection_frame_idx if self.detection_frame_idx is not None else selection_frame_idx
        print(f"Previewing bidirectional tracking for object {selected_object_idx} (detection frame: {detection_frame_idx + 1})")
        
        # Use provided frames or load from video
        if all_frames is None:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                print(f"Error: Could not open video {video_path}")
                return None
            
            all_frames = []
            while True:
                ret, f = cap.read()
                if not ret:
                    break
                all_frames.append(f.copy())
            cap.release()
        
        if len(all_frames) == 0:
            print("Error: No frames found in video")
            return None
        
        print(f"Preview: {len(all_frames)} frames, detection frame: {detection_frame_idx + 1}")
        
        # Phase 1: Preprocess video into backward and forward segments
        print("\n=== PHASE 1: Preprocessing Video Segments ===")
        detection_frame = all_frames[detection_frame_idx]
        
        # Create backward segment (frames from detection frame going backward in time, but stored in forward order for tracking)
        backward_frames = []
        for i in range(detection_frame_idx, -1, -1):  # Go backward from detection frame to start
            backward_frames.append(all_frames[i])
        
        # Create forward segment (frames from detection frame going forward in time)
        forward_frames = []
        for i in range(detection_frame_idx, len(all_frames)):  # Go forward from detection frame to end
            forward_frames.append(all_frames[i])
        
        print(f"Backward segment: {len(backward_frames)} frames (detection frame to start)")
        print(f"Forward segment: {len(forward_frames)} frames (detection frame to end)")
        
        # Phase 2: Setup tracking using the exact same detection results from selection
        print("\n=== PHASE 2: Object Detection and Selection ===")
        try:
            tracker = LightweightSAM2Tracker(device=self.device, object_text=self.prompt_text)
            
            # Convert BGR to RGB for tracker
            detection_frame_rgb = cv2.cvtColor(detection_frame, cv2.COLOR_BGR2RGB)
            
            # Initialize inference state
            tracker.inference_state = tracker.video_predictor.init_state()
            tracker.inference_state["images"] = torch.empty((0, 3, 1024, 1024), device=tracker.device)
            tracker.inference_state["video_height"] = detection_frame.shape[0]
            tracker.inference_state["video_width"] = detection_frame.shape[1]
            
            # Add detection frame to tracker
            frame_idx = tracker.video_predictor.add_new_frame(tracker.inference_state, detection_frame_rgb)
            
            # Use the exact same detection results from selection phase
            if (self.detected_boxes is not None and 
                self.detected_labels is not None and 
                selected_object_idx < len(self.detected_boxes)):
                
                print(f"Using existing detection results: {len(self.detected_boxes)} objects")
                selected_box = self.detected_boxes[selected_object_idx]
                selected_label = self.detected_labels[selected_object_idx]
                
                # Convert box coordinates to mask using SAM2
                tracker.sam2_segmentor.set_image(detection_frame_rgb)
                
                # Scale box coordinates from detection frame size to actual frame size
                if torch.is_tensor(selected_box):
                    selected_box = selected_box.cpu().numpy()
                
                # Get mask using the selected box
                masks, _scores, _logits = tracker.sam2_segmentor.predict(
                    box=selected_box[None, :],  # Add batch dimension
                    multimask_output=False
                )
                
                if len(masks) > 0:
                    selected_mask = masks[0]  # Take the first (and only) mask
                    
                    # Add the selected object to tracking
                    object_id = selected_object_idx + 1  # Use 1-based ID
                    frame_idx, _object_ids, _mask_logits = tracker.video_predictor.add_new_mask(
                        tracker.inference_state,
                        frame_idx,
                        object_id,
                        selected_mask,
                    )
                    
                    # Store in tracking dictionaries
                    tracker.last_mask_dict = MaskDictionaryModel()
                    tracker.last_mask_dict.labels[object_id] = ObjectInfo(
                        instance_id=object_id,
                        mask=selected_mask,
                        class_name=selected_label,
                        x1=int(selected_box[0]), y1=int(selected_box[1]), 
                        x2=int(selected_box[2]), y2=int(selected_box[3])
                    )
                    tracker.objects_count = 1
                    tracker.single_object_mode = True
                    tracker.selected_object_id = object_id
                    
                    print(f"✓ Added object {selected_object_idx} (ID {object_id}) to tracker using existing detection")
                else:
                    print(f"✗ Could not generate mask for selected object {selected_object_idx}")
                    return None
            else:
                print(f"✗ Invalid selection: object {selected_object_idx} not in detection results")
                return None
                
        except Exception as e:
            print(f"Error initializing tracker: {e}")
            return None
        
        # Get the exact mask and tracking state from the selected object
        if (not hasattr(tracker, 'last_mask_dict') or 
            not tracker.last_mask_dict or 
            len(tracker.last_mask_dict.labels) == 0):
            print("✗ No object selected for tracking")
            return None
        
        # Store the selected object's mask for restoration in both tracking runs
        selected_object_info = list(tracker.last_mask_dict.labels.values())[0]
        selected_object_id = list(tracker.last_mask_dict.labels.keys())[0]
        selected_mask = selected_object_info.mask
        
        if torch.is_tensor(selected_mask):
            selected_mask = selected_mask.cpu().numpy()
        
        print(f"✓ Saved selected object {selected_object_id} mask for bidirectional tracking")
        
        # Phase 3: Track forward segment
        print("\n=== PHASE 3: Forward Tracking ===")
        print(f"Tracking {len(forward_frames)} frames forward from detection frame...")
        
        forward_masks = []
        forward_visualizations = []
        
        # Create preview window for forward tracking
        window_name = f"Forward Tracking - {os.path.basename(video_path)}"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        
        for i, frame in enumerate(forward_frames):
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            if i == 0:
                # First frame is detection frame - use existing tracker result
                result_rgb = tracker.track_frame(detection_frame_rgb)
            else:
                # Track subsequent frames
                result_rgb = tracker.track_frame(frame_rgb)
            
            # Extract mask
            if (hasattr(tracker, 'last_mask_dict') and 
                tracker.last_mask_dict and 
                len(tracker.last_mask_dict.labels) > 0):
                obj_info = list(tracker.last_mask_dict.labels.values())[0]
                if hasattr(obj_info, 'mask') and obj_info.mask is not None:
                    mask = obj_info.mask
                    if torch.is_tensor(mask):
                        mask = mask.cpu().numpy()
                    boolean_mask = mask.astype(bool)
                    forward_masks.append(boolean_mask)
                else:
                    forward_masks.append(np.zeros((224, 224), dtype=bool))
            else:
                forward_masks.append(np.zeros((224, 224), dtype=bool))
            
            # Convert result back to BGR for display
            result_bgr = cv2.cvtColor(result_rgb, cv2.COLOR_RGB2BGR)
            forward_visualizations.append(result_bgr.copy())
            
            # Add overlay info
            cv2.putText(result_bgr, f"Forward Tracking: Frame {i + 1}/{len(forward_frames)}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(result_bgr, f"Global Frame: {detection_frame_idx + i + 1}/{len(all_frames)}", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(result_bgr, "Processing forward segment...", (10, 90),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            cv2.imshow(window_name, result_bgr)
            
            # Check for user input during processing
            key = cv2.waitKey(30) & 0xFF
            if key == 27:  # ESC
                cv2.destroyWindow(window_name)
                tracker.cleanup()
                return 'quit'
            elif key == ord('q'):
                cv2.destroyWindow(window_name)
                tracker.cleanup()
                return 'back'
        
        cv2.destroyWindow(window_name)
        print(f"✓ Forward tracking completed: {len(forward_masks)} masks")
        
        # Phase 4: Reset tracker and track backward segment
        print("\n=== PHASE 4: Backward Tracking ===")
        print(f"Tracking {len(backward_frames)} frames backward from detection frame...")
        
        # Reset tracker for backward tracking
        tracker.cleanup()
        tracker = LightweightSAM2Tracker(device=self.device, object_text=self.prompt_text)
        
        # Initialize inference state for backward tracking
        tracker.inference_state = tracker.video_predictor.init_state()
        tracker.inference_state["images"] = torch.empty((0, 3, 1024, 1024), device=tracker.device)
        tracker.inference_state["video_height"] = detection_frame.shape[0]
        tracker.inference_state["video_width"] = detection_frame.shape[1]
        
        # Add detection frame and restore the exact same selected object using original detection
        frame_idx = tracker.video_predictor.add_new_frame(tracker.inference_state, detection_frame_rgb)
        
        # Use the same detection approach as forward tracking
        if (self.detected_boxes is not None and 
            self.detected_labels is not None and 
            selected_object_idx < len(self.detected_boxes)):
            
            selected_box = self.detected_boxes[selected_object_idx]
            selected_label = self.detected_labels[selected_object_idx]
            
            # Convert box coordinates to mask using SAM2
            tracker.sam2_segmentor.set_image(detection_frame_rgb)
            
            # Scale box coordinates if needed
            if torch.is_tensor(selected_box):
                selected_box = selected_box.cpu().numpy()
            
            # Get mask using the selected box
            masks, _scores, _logits = tracker.sam2_segmentor.predict(
                box=selected_box[None, :],  # Add batch dimension
                multimask_output=False
            )
            
            if len(masks) > 0:
                selected_mask = masks[0]  # Take the first (and only) mask
                
                # Add the selected object to tracking with same ID as forward tracking
                object_id = selected_object_idx + 1  # Use 1-based ID (same as forward)
                frame_idx, _object_ids, _mask_logits = tracker.video_predictor.add_new_mask(
                    tracker.inference_state,
                    frame_idx,
                    object_id,
                    selected_mask,
                )
                
                # Store in tracking dictionaries
                tracker.last_mask_dict = MaskDictionaryModel()
                tracker.last_mask_dict.labels[object_id] = ObjectInfo(
                    instance_id=object_id,
                    mask=selected_mask,
                    class_name=selected_label,
                    x1=int(selected_box[0]), y1=int(selected_box[1]), 
                    x2=int(selected_box[2]), y2=int(selected_box[3])
                )
                tracker.objects_count = 1
                tracker.single_object_mode = True
                tracker.selected_object_id = object_id
                
                print(f"✓ Restored exact same object {selected_object_idx} (ID {object_id}) for backward tracking")
            else:
                print(f"✗ Could not generate mask for backward tracking")
                return None
        else:
            print(f"✗ Detection results not available for backward tracking")
            return None
        
        backward_masks = []
        backward_visualizations = []
        
        # Create preview window for backward tracking
        window_name = f"Backward Tracking - {os.path.basename(video_path)}"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        
        for i, frame in enumerate(backward_frames):
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            if i == 0:
                # First frame is detection frame - already processed
                result_rgb = tracker.track_frame(detection_frame_rgb)
            else:
                # Track subsequent frames in backward segment
                result_rgb = tracker.track_frame(frame_rgb)
            
            # Extract mask
            if (hasattr(tracker, 'last_mask_dict') and 
                tracker.last_mask_dict and 
                len(tracker.last_mask_dict.labels) > 0):
                obj_info = list(tracker.last_mask_dict.labels.values())[0]
                if hasattr(obj_info, 'mask') and obj_info.mask is not None:
                    mask = obj_info.mask
                    if torch.is_tensor(mask):
                        mask = mask.cpu().numpy()
                    boolean_mask = mask.astype(bool)
                    backward_masks.append(boolean_mask)
                else:
                    backward_masks.append(np.zeros((224, 224), dtype=bool))
            else:
                backward_masks.append(np.zeros((224, 224), dtype=bool))
            
            # Convert result back to BGR for display
            result_bgr = cv2.cvtColor(result_rgb, cv2.COLOR_RGB2BGR)
            backward_visualizations.append(result_bgr.copy())
            
            # Add overlay info (show actual frame number being tracked)
            actual_frame_idx = detection_frame_idx - i
            cv2.putText(result_bgr, f"Backward Tracking: Step {i + 1}/{len(backward_frames)}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            cv2.putText(result_bgr, f"Global Frame: {actual_frame_idx + 1}/{len(all_frames)}", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(result_bgr, "Processing backward segment...", (10, 90),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            
            cv2.imshow(window_name, result_bgr)
            
            # Check for user input during processing
            key = cv2.waitKey(30) & 0xFF
            if key == 27:  # ESC
                cv2.destroyWindow(window_name)
                tracker.cleanup()
                return 'quit'
            elif key == ord('q'):
                cv2.destroyWindow(window_name)
                tracker.cleanup()
                return 'back'
        
        cv2.destroyWindow(window_name)
        print(f"✓ Backward tracking completed: {len(backward_masks)} masks")
        
        # Phase 5: Post-process and merge masks
        print("\n=== PHASE 5: Post-processing and Merging ===")
        
        # Reverse the backward masks to get correct temporal order
        backward_masks_reversed = backward_masks[::-1]
        backward_visualizations_reversed = backward_visualizations[::-1]
        
        # Merge masks: backward (excluding detection frame) + forward
        if len(backward_masks_reversed) > 1:
            combined_masks = backward_masks_reversed[:-1] + forward_masks  # Remove duplicate detection frame
            combined_visualizations = backward_visualizations_reversed[:-1] + forward_visualizations
        else:
            combined_masks = forward_masks
            combined_visualizations = forward_visualizations
        
        print(f"✓ Combined masks: {len(combined_masks)} total frames")
        print(f"  - Backward segment: {len(backward_masks_reversed) - 1 if len(backward_masks_reversed) > 1 else 0} frames")
        print(f"  - Forward segment: {len(forward_masks)} frames")
        
        # Phase 6: Preview combined result
        print("\n=== PHASE 6: Combined Result Preview ===")
        
        # Create preview window for combined result
        window_name = f"Combined Bidirectional Tracking - {os.path.basename(video_path)}"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        
        # Preview controls
        paused = False
        current_frame = 0
        fps = 30 * 15  # 15x speed playback (30 fps * 15 = 450 fps effective)
        frame_delay = max(1, int(1000 / fps))
        
        print("Combined Preview Controls: SPACE=pause/play, 's'=save masks, 'q'=back to selection, ESC=quit")
        print("Playing at 15x speed for fast preview")
        
        # Store combined results for saving
        self._combined_masks = combined_masks
        self._combined_visualizations = combined_visualizations
        
        while current_frame < len(combined_visualizations):
            if not paused:
                display_frame = combined_visualizations[current_frame].copy()
                
                # Add frame info overlay
                cv2.putText(display_frame, f"Combined: Frame {current_frame + 1}/{len(combined_visualizations)}", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
                cv2.putText(display_frame, f"Object: {self.prompt_text.strip('.')}", (10, 60),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                
                # Show which segment we're in
                if len(backward_masks_reversed) > 1 and current_frame < len(backward_masks_reversed) - 1:
                    segment_info = "Backward Segment"
                else:
                    segment_info = "Forward Segment"
                
                cv2.putText(display_frame, segment_info, (10, 120),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                cv2.putText(display_frame, "15x Speed - SPACE=pause, 's'=save, 'q'=back, ESC=quit" + (" [PAUSED]" if paused else ""), (10, 90),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                
                cv2.imshow(window_name, display_frame)
                current_frame += 1
            else:
                # Just update the display when paused
                cv2.imshow(window_name, display_frame)
            
            # Handle key input
            key = cv2.waitKey(frame_delay if not paused else 30) & 0xFF
            
            if key == 27:  # ESC key
                cv2.destroyWindow(window_name)
                tracker.cleanup()
                return 'quit'
            elif key == ord('q'):
                cv2.destroyWindow(window_name)
                tracker.cleanup()
                return 'back'
            elif key == ord('s'):
                cv2.destroyWindow(window_name)
                tracker.cleanup()
                return 'save'
            elif key == ord(' '):  # Space bar
                paused = not paused
        
        # Preview completed
        print("✓ Combined preview completed")
        cv2.destroyWindow(window_name)
        tracker.cleanup()
        return 'back'

    def _generate_masks_for_video(self, video_path, selected_object_idx):
        """Process entire video with bidirectional object tracking and save to zarr"""
        print(f"Processing video with bidirectional tracking: {video_path}")
        print(f"Selected object index: {selected_object_idx}")
        
        # Extract episode number from video filename
        episode_match = re.search(r'episode_(\d+)_', os.path.basename(video_path))
        if not episode_match:
            print(f"Could not extract episode number from {video_path}")
            return False
        
        episode_num = int(episode_match.group(1))
        print(f"Processing episode {episode_num}")
        
        # Convert to 0-based index for internal use
        episode_idx = episode_num - 1
        print(f"Episode {episode_num} corresponds to internal index {episode_idx}")
        
        # Check if we have combined masks from preview
        if hasattr(self, '_combined_masks') and self._combined_masks:
            print("Using masks from preview - skipping reprocessing")
            boolean_masks = []
            
            for mask in self._combined_masks:
                # Resize mask to 224x224 if needed
                if mask.shape != (224, 224):
                    boolean_mask_resized = cv2.resize(mask.astype(np.uint8), (224, 224), interpolation=cv2.INTER_NEAREST).astype(bool)
                else:
                    boolean_mask_resized = mask.astype(bool)
                boolean_masks.append(boolean_mask_resized)
            
            # Convert to numpy array
            boolean_masks = np.array(boolean_masks)
            print(f"Using {len(boolean_masks)} masks from preview")
            
        else:
            # Need to do full bidirectional processing (fallback if no preview)
            print("No preview masks found - performing full bidirectional processing")
            
            # Load all frames from video
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                print(f"Error: Could not open video {video_path}")
                return False
            
            all_frames = []
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                all_frames.append(frame.copy())
            cap.release()
            
            if len(all_frames) == 0:
                print("Error: No frames found in video")
                return False
            
            # Use stored detection frame index if available, otherwise use last frame
            if self.detection_frame_idx is not None and self.detection_frame_idx < len(all_frames):
                detection_frame_idx = self.detection_frame_idx
                print(f"Using stored detection frame: {detection_frame_idx + 1}")
            else:
                detection_frame_idx = len(all_frames) - 1
                print(f"Using default detection frame (last): {detection_frame_idx + 1}")
            
            detection_frame = all_frames[detection_frame_idx]
            
            print(f"Full processing: {len(all_frames)} frames, detection frame: {detection_frame_idx + 1}")
            
            # Phase 1: Preprocess video into segments
            backward_frames = []
            for i in range(detection_frame_idx, -1, -1):
                backward_frames.append(all_frames[i])
            
            forward_frames = []
            for i in range(detection_frame_idx, len(all_frames)):
                forward_frames.append(all_frames[i])
            
            print(f"Backward segment: {len(backward_frames)} frames")
            print(f"Forward segment: {len(forward_frames)} frames")
            
            # Phase 2: Forward tracking
            print("Processing forward segment...")
            try:
                tracker = LightweightSAM2Tracker(device=self.device, object_text=self.prompt_text)
                
                # Convert BGR to RGB for tracker
                detection_frame_rgb = cv2.cvtColor(detection_frame, cv2.COLOR_BGR2RGB)
                
                # Initialize inference state
                tracker.inference_state = tracker.video_predictor.init_state()
                tracker.inference_state["images"] = torch.empty((0, 3, 1024, 1024), device=tracker.device)
                tracker.inference_state["video_height"] = detection_frame.shape[0]
                tracker.inference_state["video_width"] = detection_frame.shape[1]
                
                # Add detection frame to tracker
                frame_idx = tracker.video_predictor.add_new_frame(tracker.inference_state, detection_frame_rgb)
                
                # Use stored detection results if available, otherwise re-detect
                if (self.detected_boxes is not None and 
                    self.detected_labels is not None and 
                    selected_object_idx < len(self.detected_boxes)):
                    
                    print(f"Using stored detection results: {len(self.detected_boxes)} objects")
                    selected_box = self.detected_boxes[selected_object_idx]
                    selected_label = self.detected_labels[selected_object_idx]
                    
                    # Convert box coordinates to mask using SAM2
                    tracker.sam2_segmentor.set_image(detection_frame_rgb)
                    
                    # Scale box coordinates if needed
                    if torch.is_tensor(selected_box):
                        selected_box = selected_box.cpu().numpy()
                    
                    # Get mask using the selected box
                    masks, _scores, _logits = tracker.sam2_segmentor.predict(
                        box=selected_box[None, :],  # Add batch dimension
                        multimask_output=False
                    )
                    
                    if len(masks) > 0:
                        selected_mask = masks[0]  # Take the first (and only) mask
                        
                        # Add the selected object to tracking
                        object_id = selected_object_idx + 1  # Use 1-based ID
                        frame_idx, _object_ids, _mask_logits = tracker.video_predictor.add_new_mask(
                            tracker.inference_state,
                            frame_idx,
                            object_id,
                            selected_mask,
                        )
                        
                        # Store in tracking dictionaries
                        tracker.last_mask_dict = MaskDictionaryModel()
                        tracker.last_mask_dict.labels[object_id] = ObjectInfo(
                            instance_id=object_id,
                            mask=selected_mask,
                            class_name=selected_label,
                            x1=int(selected_box[0]), y1=int(selected_box[1]), 
                            x2=int(selected_box[2]), y2=int(selected_box[3])
                        )
                        tracker.objects_count = 1
                        tracker.single_object_mode = True
                        tracker.selected_object_id = object_id
                        
                        print(f"✓ Added object {selected_object_idx} (ID {object_id}) to tracker using stored detection")
                    else:
                        print(f"✗ Could not generate mask for selected object {selected_object_idx}")
                        return False
                else:
                    # Fallback to re-detection
                    print("Stored detection results not available, performing fresh detection...")
                    tracker.manual_detection_requested = True
                    tracker.track_frame(detection_frame_rgb)
                    
                    if not tracker.select_object_by_index(selected_object_idx):
                        print(f"Error: Could not select object {selected_object_idx}")
                        return False
                
            except Exception as e:
                print(f"Error creating tracker: {e}")
                return False
            
            # Get the exact mask and tracking state from the selected object
            if (not hasattr(tracker, 'last_mask_dict') or 
                not tracker.last_mask_dict or 
                len(tracker.last_mask_dict.labels) == 0):
                print("✗ No object selected for tracking")
                return False
            
            # Store the selected object's mask for restoration in backward tracking
            selected_object_info = list(tracker.last_mask_dict.labels.values())[0]
            selected_object_id = list(tracker.last_mask_dict.labels.keys())[0]
            selected_mask = selected_object_info.mask
            
            if torch.is_tensor(selected_mask):
                selected_mask = selected_mask.cpu().numpy()
            
            forward_masks = []
            for i, frame in enumerate(forward_frames):
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                if i == 0:
                    _result_rgb = tracker.track_frame(detection_frame_rgb)
                else:
                    _result_rgb = tracker.track_frame(frame_rgb)
                
                # Extract mask
                if (hasattr(tracker, 'last_mask_dict') and 
                    tracker.last_mask_dict and 
                    len(tracker.last_mask_dict.labels) > 0):
                    obj_info = list(tracker.last_mask_dict.labels.values())[0]
                    if hasattr(obj_info, 'mask') and obj_info.mask is not None:
                        mask = obj_info.mask
                        if torch.is_tensor(mask):
                            mask = mask.cpu().numpy()
                        boolean_mask = mask.astype(bool)
                        forward_masks.append(boolean_mask)
                    else:
                        forward_masks.append(np.zeros((224, 224), dtype=bool))
                else:
                    forward_masks.append(np.zeros((224, 224), dtype=bool))
            
            print(f"Forward tracking completed: {len(forward_masks)} masks")
            
            # Phase 3: Backward tracking
            print("Processing backward segment...")
            tracker.cleanup()
            tracker = LightweightSAM2Tracker(device=self.device, object_text=self.prompt_text)
            
            # Initialize inference state for backward tracking
            tracker.inference_state = tracker.video_predictor.init_state()
            tracker.inference_state["images"] = torch.empty((0, 3, 1024, 1024), device=tracker.device)
            tracker.inference_state["video_height"] = detection_frame.shape[0]
            tracker.inference_state["video_width"] = detection_frame.shape[1]
            
            # Add detection frame and restore the exact same selected object
            frame_idx = tracker.video_predictor.add_new_frame(tracker.inference_state, detection_frame)
            
            # Add the exact same mask we selected originally
            frame_idx, _, _ = tracker.video_predictor.add_new_mask(
                tracker.inference_state,
                frame_idx,
                selected_object_id,
                selected_mask,
            )
            
            # Recreate the tracking dictionaries with the exact same object
            tracker.last_mask_dict = MaskDictionaryModel()
            tracker.last_mask_dict.labels[selected_object_id] = ObjectInfo(
                instance_id=selected_object_id,
                mask=selected_mask,
                class_name=self.prompt_text.strip('.'),
                x1=0, y1=0, x2=224, y2=224  # Placeholder bbox
            )
            tracker.objects_count = 1
            tracker.single_object_mode = True
            
            backward_masks = []
            for i, frame in enumerate(backward_frames):
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                if i == 0:
                    _result_rgb = tracker.track_frame(detection_frame_rgb)
                else:
                    _result_rgb = tracker.track_frame(frame_rgb)
                
                # Extract mask
                if (hasattr(tracker, 'last_mask_dict') and 
                    tracker.last_mask_dict and 
                    len(tracker.last_mask_dict.labels) > 0):
                    obj_info = list(tracker.last_mask_dict.labels.values())[0]
                    if hasattr(obj_info, 'mask') and obj_info.mask is not None:
                        mask = obj_info.mask
                        if torch.is_tensor(mask):
                            mask = mask.cpu().numpy()
                        boolean_mask = mask.astype(bool)
                        backward_masks.append(boolean_mask)
                    else:
                        backward_masks.append(np.zeros((224, 224), dtype=bool))
                else:
                    backward_masks.append(np.zeros((224, 224), dtype=bool))
            
            print(f"Backward tracking completed: {len(backward_masks)} masks")
            
            # Phase 4: Post-process and merge
            backward_masks_reversed = backward_masks[::-1]
            
            if len(backward_masks_reversed) > 1:
                combined_masks = backward_masks_reversed[:-1] + forward_masks
            else:
                combined_masks = forward_masks
            
            print(f"Combined masks: {len(combined_masks)} total frames")
            
            # Convert to numpy array with proper resizing
            boolean_masks = []
            for mask in combined_masks:
                if mask.shape != (224, 224):
                    boolean_mask_resized = cv2.resize(mask.astype(np.uint8), (224, 224), interpolation=cv2.INTER_NEAREST).astype(bool)
                else:
                    boolean_mask_resized = mask.astype(bool)
                boolean_masks.append(boolean_mask_resized)
            
            boolean_masks = np.array(boolean_masks)
            tracker.cleanup()
        
        print(f"Final boolean masks shape: {boolean_masks.shape}")
        
        # Save to zarr
        try:
            self._append_masks_to_zarr(boolean_masks, episode_idx, episode_num)
            print(f"✓ Successfully saved boolean masks for episode {episode_num} to zarr")
            
            # Clean up preview masks after successful save
            if hasattr(self, '_combined_masks'):
                delattr(self, '_combined_masks')
            if hasattr(self, '_combined_visualizations'):
                delattr(self, '_combined_visualizations')
            
            return True
        except Exception as e:
            print(f"✗ Failed to save masks to zarr: {e}")
            return False
    
    def _append_masks_to_zarr(self, boolean_masks, episode_idx, episode_num):
        """Append boolean masks to the zarr dataset
        
        Args:
            boolean_masks: The masks to append
            episode_idx: 0-based episode index for internal calculations
            episode_num: 1-based episode number for display
        """
        print(f"Appending {boolean_masks.shape[0]} boolean masks to zarr for episode {episode_num} (index {episode_idx})")
        
        # Open zarr in append mode
        store = zarr.open(self.zarr_path, mode='r+')
        
        # Check if mask data already exists
        if 'mask' not in store['data']:
            # Create new mask dataset with same structure as depth
            print("Creating new 'mask' dataset in zarr")
            current_shape = store['data']['depth'].shape
            store['data'].create_dataset(
                'mask',
                shape=current_shape,
                chunks=(1000, 224, 224),  # Same chunking as depth
                dtype=bool,
                fill_value=False
            )
            print(f"Created mask dataset with shape {current_shape}")
        
        # Find the data range for this episode
        episode_ends = store['meta']['episode_ends'][:]
        
        if episode_idx == 0:
            start_idx = 0
        else:
            start_idx = episode_ends[episode_idx - 1] + 1  # +1 because episode_ends contains end indices
        
        if episode_idx < len(episode_ends):
            end_idx = episode_ends[episode_idx]
        else:
            print(f"Warning: Episode index {episode_idx} (episode {episode_num}) not found in episode_ends")
            return
        
        episode_length = end_idx - start_idx + 1  # +1 because end_idx is inclusive
        print(f"Episode {episode_num} (index {episode_idx}): indices {start_idx} to {end_idx} (length: {episode_length})")
        
        # Check if we have the right number of masks
        if len(boolean_masks) != episode_length:
            print(f"Warning: Mask count ({len(boolean_masks)}) doesn't match episode length ({episode_length})")
            # Truncate or pad as needed
            if len(boolean_masks) > episode_length:
                boolean_masks = boolean_masks[:episode_length]
            else:
                # Pad with False masks if needed
                padding = np.zeros((episode_length - len(boolean_masks), 224, 224), dtype=bool)
                boolean_masks = np.concatenate([boolean_masks, padding], axis=0)
        
        # Write the masks to the zarr dataset
        print(f"Writing masks to indices {start_idx}:{end_idx+1}")
        store['data']['mask'][start_idx:end_idx+1] = boolean_masks
        
        print(f"✓ Successfully appended {len(boolean_masks)} boolean masks to zarr")
    
    def cleanup(self):
        """Clean up resources"""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    def check_episode_grasp_success(self, episode_idx):
        """Check if an episode had a successful grasp
        
        Args:
            episode_idx: 0-based episode index
            
        Returns:
            bool: True if grasp was successful, False otherwise
        """
        try:
            store = zarr.open(self.zarr_path, mode='r')
            grasp_success = store['meta']['grasp_success'][:]
            
            if episode_idx < len(grasp_success):
                return bool(grasp_success[episode_idx])
            else:
                print(f"Warning: Episode index {episode_idx} not found in grasp_success data")
                return False
                
        except Exception as e:
            print(f"Error checking grasp success for episode {episode_idx}: {e}")
            return False
    
    def check_episode_has_masks(self, episode_idx):
        """Check if an episode already has mask data
        
        Args:
            episode_idx: 0-based episode index
            
        Returns:
            bool: True if episode has mask data, False otherwise
        """
        try:
            store = zarr.open(self.zarr_path, mode='r')
            episode_ends = store['meta']['episode_ends'][:]
            
            if episode_idx >= len(episode_ends):
                print(f"Warning: Episode index {episode_idx} not found in episode_ends")
                return False
            
            # Find the data range for this episode
            if episode_idx == 0:
                start_idx = 0
            else:
                start_idx = episode_ends[episode_idx - 1] + 1
            
            end_idx = episode_ends[episode_idx]
            
            # Check if masks exist for this episode
            if 'mask' in store['data']:
                masks = store['data']['mask'][start_idx:end_idx+1]
                has_masks = np.any(masks)
                return bool(has_masks)
            else:
                return False
                
        except Exception as e:
            print(f"Error checking masks for episode {episode_idx}: {e}")
            return False
    
    def find_next_processable_episode(self, start_episode_num, require_success=True):
        """Find the next episode that should be processed
        
        Args:
            start_episode_num: 1-based episode number to start searching from
            require_success: If True, only return episodes with successful grasps
            
        Returns:
            int or None: 1-based episode number of next processable episode, or None if none found
        """
        try:
            store = zarr.open(self.zarr_path, mode='r')
            total_episodes = len(store['meta']['episode_ends'][:])
            
            for episode_num in range(start_episode_num, total_episodes + 1):
                episode_idx = episode_num - 1  # Convert to 0-based
                
                # Check if episode has mask data
                has_masks = self.check_episode_has_masks(episode_idx)
                
                # Check grasp success if required
                if require_success:
                    is_successful = self.check_episode_grasp_success(episode_idx)
                    if not is_successful:
                        continue  # Skip failed episodes
                
                # If episode doesn't have masks, it's processable
                if not has_masks:
                    return episode_num
            
            return None  # No processable episodes found
            
        except Exception as e:
            print(f"Error finding next processable episode: {e}")
            return None


def find_camera_raw_videos(input_dir):
    """Find all camera0_raw videos in the input directory"""
    pattern = os.path.join(input_dir, "*camera0_raw*.mp4")
    video_files = glob.glob(pattern)
    video_files.sort()
    return video_files


def main():
    parser = argparse.ArgumentParser(description='Process videos with Grounded SAM2 and save boolean masks to zarr dataset')
    parser.add_argument('--object-text', type=str, default='object.',
                        help='Object type to detect (e.g., "person.", "bottle.", "laptop.") - must end with period')
    parser.add_argument('--input-dir', type=str, default='../data/raw_videos_regrasp',
                        help='Directory containing input videos')
    parser.add_argument('--zarr-path', type=str, default='../data/self_data_regrasp.zarr',
                        help='Path to zarr dataset to append masks to')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use for processing (cuda/cpu)')
    parser.add_argument('--start-from', type=int, default=0,
                        help='Start processing from video index (for resuming)')
    parser.add_argument('--episode', type=int, default=None,
                        help='Process a specific episode number (1-based). Overrides --start-from and processes only this episode, even if it already has masks.')
    
    args = parser.parse_args()
    
    # Check if zarr file exists
    if not os.path.exists(args.zarr_path):
        print(f"Error: Zarr file not found: {args.zarr_path}")
        return
    
    # Find all camera0_raw videos
    video_files = find_camera_raw_videos(args.input_dir)
    print(f"Found {len(video_files)} camera0_raw videos")
    
    if len(video_files) == 0:
        print("No camera0_raw videos found in the input directory")
        return
    
    # Initialize processor
    try:
        processor = VideoMaskZarrProcessor(device=args.device, object_text=args.object_text, zarr_path=args.zarr_path)
    except Exception as e:
        print(f"Failed to initialize processor: {e}")
        return
    
    try:
        # If specific episode is requested, start from that episode and continue sequentially
        if args.episode is not None:
            start_episode = args.episode
            print(f"\nStarting from episode {start_episode} and continuing sequentially")
            
            # Find all episodes and process them starting from the target episode
            episode_videos = {}
            for video_path in video_files:
                episode_match = re.search(r'episode_(\d+)_', os.path.basename(video_path))
                if episode_match:
                    episode_num = int(episode_match.group(1))
                    episode_videos[episode_num] = video_path
            
            available_episodes = sorted(episode_videos.keys())
            
            # Start from the specified episode and continue
            episodes_to_process = [ep for ep in available_episodes if ep >= start_episode]
            
            if not episodes_to_process:
                print(f"Error: No episodes found at or after episode {start_episode}")
                return
            
            print(f"Will process episodes: {episodes_to_process}")
            
            for episode_num in episodes_to_process:
                target_video = episode_videos[episode_num]
                
                print(f"\n{'='*60}")
                print(f"Processing episode {episode_num}: {os.path.basename(target_video)}")
                
                # Show grasp success status
                episode_idx = episode_num - 1
                is_successful = processor.check_episode_grasp_success(episode_idx)
                grasp_status = "SUCCESS" if is_successful else "FAILED"
                print(f"Grasp status: {grasp_status}")
                
                if not is_successful:
                    print("Warning: This episode had a failed grasp (only processing because --episode was specified)")
                
                # Note: In episode mode, we process ALL episodes regardless of existing masks or grasp success
                # Check if episode already has masks (for information only)
                has_masks = processor.check_episode_has_masks(episode_idx)
                if has_masks:
                    print("Note: Episode already has mask data - will be overwritten")
                else:
                    print("Episode has no existing mask data")
                
                # Process the episode
                result = processor.process_video_for_selection(target_video)
                
                if result == 'quit':
                    print("User requested quit")
                    break
                elif result == 'next':
                    print("Episode skipped - continuing to next episode")
                    continue
                elif isinstance(result, int):
                    # User selected an object, process full video and save to zarr
                    success = processor._generate_masks_for_video(target_video, result)
                    if success:
                        print(f"✓ Successfully processed episode {episode_num}")
                    else:
                        print(f"✗ Failed to process episode {episode_num}")
                    # Continue to next episode automatically
                else:
                    print(f"No object selected for episode {episode_num} - continuing to next episode")
        
        else:
            # Original processing loop - only process episodes with successful grasps and no masks
            print("\nSearching for episodes with successful grasps and no mask data...")
            
            # Find the first processable episode starting from args.start_from
            episode_videos = {}
            for video_path in video_files:
                episode_match = re.search(r'episode_(\d+)_', os.path.basename(video_path))
                if episode_match:
                    episode_num = int(episode_match.group(1))
                    episode_videos[episode_num] = video_path
            
            # Start searching from the episode corresponding to args.start_from video index
            if args.start_from < len(video_files):
                start_video_path = video_files[args.start_from]
                episode_match = re.search(r'episode_(\d+)_', os.path.basename(start_video_path))
                if episode_match:
                    start_episode = int(episode_match.group(1))
                else:
                    start_episode = 1
            else:
                start_episode = 1
            
            print(f"Starting search from episode {start_episode}")
            
            # Process episodes with successful grasps and no masks
            current_episode = start_episode
            while True:
                # Find next processable episode
                next_episode = processor.find_next_processable_episode(current_episode, require_success=True)
                
                if next_episode is None:
                    print("No more processable episodes found (successful grasp + no masks)")
                    break
                
                if next_episode not in episode_videos:
                    print(f"Warning: Episode {next_episode} video file not found")
                    current_episode = next_episode + 1
                    continue
                
                video_path = episode_videos[next_episode]
                
                print(f"\n{'='*60}")
                print(f"Processing episode {next_episode}: {os.path.basename(video_path)}")
                print(f"✓ Grasp was successful")
                print(f"✓ No existing mask data")
                
                # Process video for object selection
                result = processor.process_video_for_selection(video_path)
                
                if result == 'quit':
                    print("User requested quit")
                    break
                elif result == 'next':
                    print("Episode skipped - searching for next processable episode")
                    current_episode = next_episode + 1
                    continue
                elif isinstance(result, int):
                    # User selected an object, process full video and save to zarr
                    success = processor._generate_masks_for_video(video_path, result)
                    if success:
                        print(f"✓ Successfully processed episode {next_episode}")
                    else:
                        print(f"✗ Failed to process episode {next_episode}")
                    
                    # Move to next episode after processing
                    current_episode = next_episode + 1
                else:
                    print(f"No object selected for episode {next_episode} - searching for next processable episode")
                    current_episode = next_episode + 1
        
        print("\nProcessing completed!")
        
    except KeyboardInterrupt:
        print("\nProcessing interrupted by user")
    except Exception as e:
        print(f"Error during processing: {e}")
    finally:
        processor.cleanup()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
