"""
SAM2 Inference Server for gripper indicator segmentation.

Handles loading SAM2, running segmentation with bounding box prompts,
and propagating masks through video frames.
"""

import os
import tempfile
import shutil
from typing import Dict, Optional, Tuple, List

import numpy as np
import cv2
import torch

from sam2.build_sam import build_sam2_video_predictor_hf

from .base import InferenceServer
from ..config import IndicatorConfig, SAM2Config
from ..models import SegmentationResult


class SAM2InferenceServer(InferenceServer):
    """
    Inference server for SAM2 video segmentation.

    Segments a gripper indicator piece using a bounding box prompt
    and propagates the mask through the video.
    """

    def __init__(
        self,
        indicator_config: Optional[IndicatorConfig] = None,
        sam2_config: Optional[SAM2Config] = None,
        device: Optional[str] = None,
    ):
        """
        Initialize the SAM2 inference server.

        Args:
            indicator_config: Configuration for indicator bounding box and calibration.
            sam2_config: Configuration for SAM2 model.
            device: Device to run inference on.
        """
        super().__init__(device)
        self.indicator_config = indicator_config or IndicatorConfig()
        self.sam2_config = sam2_config or SAM2Config()

    def load(self) -> None:
        """Load the SAM2 video predictor model."""
        if self._is_loaded:
            return

        print(f"Loading SAM2 model {self.sam2_config.model_id} on {self.device}...")
        self._model = build_sam2_video_predictor_hf(
            self.sam2_config.model_id,
            device=self.device
        )
        self._is_loaded = True
        print("SAM2 model loaded.")

    def run(
        self,
        video_path: str = None,
        frames_dir: Optional[str] = None,
        frames_array: Optional[np.ndarray] = None,
        upscale_resolution: Optional[Tuple[int, int]] = None,
        downscale_masks: bool = False,
        original_resolution: Optional[Tuple[int, int]] = None,
    ) -> SegmentationResult:
        """
        Run SAM2 segmentation on a video or frame array.

        Args:
            video_path: Path to the input video. Mutually exclusive with frames_array.
            frames_dir: Directory to extract frames to. If None, uses a temp directory.
            frames_array: Pre-loaded frames as numpy array (T, H, W, 3). Mutually exclusive with video_path.
            upscale_resolution: Optional (width, height) to upscale frames to before SAM2 processing.
                              Use this when frames_array is low-resolution (e.g., 224x224) but you want
                              to work with original resolution bounding boxes.
            downscale_masks: If True and upscale_resolution was used, downscale masks back to original size.
            original_resolution: The original frame resolution (W, H) for downscaling masks.

        Returns:
            SegmentationResult containing video segments, openness values, and frame count.
        """
        if video_path is None and frames_array is None:
            raise ValueError("Either video_path or frames_array must be provided")
        if video_path is not None and frames_array is not None:
            raise ValueError("Only one of video_path or frames_array should be provided")
        
        # Track if we need to downscale masks
        self._downscale_masks = downscale_masks and upscale_resolution is not None
        if self._downscale_masks:
            if original_resolution is None:
                raise ValueError("original_resolution must be provided when downscale_masks=True")
            self._original_width, self._original_height = original_resolution
            self._upscaled_width, self._upscaled_height = upscale_resolution
        
        # Extract frames
        cleanup_frames = frames_dir is None
        if frames_dir is None:
            frames_dir = tempfile.mkdtemp(prefix="sam2_frames_")

        try:
            if frames_array is not None:
                num_frames = self._write_frames_from_array(frames_array, frames_dir, target_resolution=upscale_resolution)
            else:
                num_frames = self._extract_frames(video_path, frames_dir)

            # Initialize SAM2
            inference_state = self._model.init_state(video_path=frames_dir)
            self._model.reset_state(inference_state)

            # Add indicator bounding box prompt
            box = np.array(self.indicator_config.box, dtype=np.float32)
            self._model.add_new_points_or_box(
                inference_state=inference_state,
                frame_idx=0,
                obj_id=1,
                box=box,
            )
            print(f"Added indicator prompt with bounding box: {self.indicator_config.box}")

            # Propagate masks through video
            print("Propagating indicator mask through video...")
            video_segments = {}
            for out_frame_idx, out_obj_ids, out_mask_logits in self._model.propagate_in_video(inference_state):
                masks = {
                    out_obj_id: (out_mask_logits[i] > 0.0).cpu().numpy().squeeze()
                    for i, out_obj_id in enumerate(out_obj_ids)
                }
                
                # Downscale masks if needed
                if self._downscale_masks:
                    masks = {
                        obj_id: cv2.resize(
                            mask.astype(np.uint8), 
                            (self._original_width, self._original_height), 
                            interpolation=cv2.INTER_NEAREST
                        ).astype(bool)
                        for obj_id, mask in masks.items()
                    }
                
                video_segments[out_frame_idx] = masks

            # Calculate openness values
            openness_values = self._calculate_openness(video_segments, num_frames)

            return SegmentationResult(
                video_segments=video_segments,
                openness_values=openness_values,
                num_frames=num_frames
            )

        finally:
            if cleanup_frames and os.path.exists(frames_dir):
                shutil.rmtree(frames_dir)

    def _extract_frames(self, video_path: str, output_dir: str) -> int:
        """Extract frames from video to a directory."""
        os.makedirs(output_dir, exist_ok=True)

        cap = cv2.VideoCapture(video_path)
        frame_count = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_path = os.path.join(output_dir, f"{frame_count:05d}.jpg")
            cv2.imwrite(frame_path, frame)
            frame_count += 1

        cap.release()
        print(f"Extracted {frame_count} frames to {output_dir}")
        return frame_count
    
    def _write_frames_from_array(self, frames_array: np.ndarray, output_dir: str, target_resolution: Optional[Tuple[int, int]] = None) -> int:
        """
        Write frames from numpy array to a directory.
        
        Args:
            frames_array: Input frames (T, H, W, 3)
            output_dir: Directory to write frames to
            target_resolution: Optional (width, height) to resize frames to. 
                             If provided, frames will be upscaled to this resolution.
        
        Returns:
            Number of frames written
        """
        os.makedirs(output_dir, exist_ok=True)
        
        num_frames = frames_array.shape[0]
        for frame_idx in range(num_frames):
            frame = frames_array[frame_idx]
            
            # Resize if target resolution specified
            if target_resolution is not None:
                target_w, target_h = target_resolution
                frame = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
            
            # Convert RGB to BGR for cv2
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            frame_path = os.path.join(output_dir, f"{frame_idx:05d}.jpg")
            cv2.imwrite(frame_path, frame_bgr)
        
        if target_resolution:
            print(f"Wrote {num_frames} frames from array to {output_dir} (resized to {target_resolution[0]}x{target_resolution[1]})")
        else:
            print(f"Wrote {num_frames} frames from array to {output_dir}")
        return num_frames

    def _calculate_openness(
        self,
        video_segments: Dict[int, Dict[int, np.ndarray]],
        num_frames: int
    ) -> List[float]:
        """
        Calculate gripper openness from indicator mask positions.

        Uses the TOP of the indicator mask (minimum Y) for more accurate tracking.

        Args:
            video_segments: Dict mapping frame_idx -> {obj_id: mask}
            num_frames: Total number of frames

        Returns:
            List of openness values (0=closed, 1=open), with None for missing frames.
        """
        raw_openness = []

        for frame_idx in range(num_frames):
            if frame_idx in video_segments:
                masks = video_segments[frame_idx]
                indicator_mask = masks.get(1, np.zeros((1, 1)))

                if indicator_mask.sum() > 0:
                    # Get TOP Y position of indicator (minimum Y value)
                    coords = np.argwhere(indicator_mask)
                    top_y = coords[:, 0].min()

                    # Normalize: 1.0 when at open_y (top), 0.0 when at closed_y (bottom)
                    openness = (self.indicator_config.closed_y - top_y) / self.indicator_config.y_range
                    openness = max(0.0, min(1.0, openness))
                    raw_openness.append(openness)
                else:
                    raw_openness.append(None)
            else:
                raw_openness.append(None)

        # Apply smoothing
        return self._smooth_openness(raw_openness, window_size=11)

    def _smooth_openness(self, values: List, window_size: int = 11) -> List[float]:
        """
        Apply median filter smoothing to openness values.

        Median filter is robust to outliers from mask errors.
        """
        if window_size % 2 == 0:
            window_size += 1

        n = len(values)
        half_window = window_size // 2
        smoothed = []

        for i in range(n):
            if values[i] is None:
                smoothed.append(None)
                continue

            window_vals = []
            for j in range(max(0, i - half_window), min(n, i + half_window + 1)):
                if values[j] is not None:
                    window_vals.append(values[j])

            if window_vals:
                smoothed.append(float(np.median(window_vals)))
            else:
                smoothed.append(values[i])

        return smoothed
