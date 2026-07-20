"""
SAM2 Object Tracker for mask-based supervision.

Instead of tracking a single point with TAPNet, this uses SAM2 to segment
the grasped object and propagate the mask backward through time.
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
from ..config import SAM2Config
from ..models import GripperStreak, MaskTrackingResult


class SAM2ObjectTracker(InferenceServer):
    """
    SAM2-based object tracking for pick supervision.

    Instead of tracking points with TAPNet, this:
    1. Uses the TAPNet-selected point at the grasp frame as a prompt
    2. Runs SAM2 to segment the object at that point
    3. Propagates the mask backward through time

    The output is dense object masks rather than single points.
    """

    def __init__(
        self,
        sam2_config: Optional[SAM2Config] = None,
        device: Optional[str] = None,
    ):
        super().__init__(device)
        self.sam2_config = sam2_config or SAM2Config()
        self._frames_dir = None

    def load(self) -> None:
        """Load the SAM2 video predictor model."""
        if self._is_loaded:
            return

        print(f"Loading SAM2 object tracker ({self.sam2_config.model_id}) on {self.device}...")
        self._model = build_sam2_video_predictor_hf(
            self.sam2_config.model_id,
            device=self.device
        )
        self._is_loaded = True
        print("SAM2 object tracker loaded.")

    def run(
        self,
        video: np.ndarray,
        prompt_point: Tuple[float, float],
        prompt_frame_idx: int,
        streak: GripperStreak,
        propagate_backward: bool = True,
    ) -> MaskTrackingResult:
        """
        Run SAM2 object tracking.

        Args:
            video: Full video as numpy array (T, H, W, 3) in RGB format.
            prompt_point: (x, y) point to prompt SAM2 with at grasp frame.
            prompt_frame_idx: Frame index where the object is grasped.
            streak: GripperStreak defining the pick-place cycle.
            propagate_backward: If True, propagate from grasp backward to start.
                              If False, propagate forward from grasp.

        Returns:
            MaskTrackingResult with object masks for each frame.
        """
        # Extract the relevant segment
        if propagate_backward:
            # For pick supervision: segment from start to grasp, prompt at grasp
            segment = video[streak.start_idx:streak.first_closed_idx + 1]
            # Local frame index for the prompt (last frame of segment)
            local_prompt_idx = len(segment) - 1
        else:
            # For place supervision: segment from grasp to end
            segment = video[streak.first_closed_idx:streak.end_idx + 1]
            local_prompt_idx = 0

        if len(segment) == 0:
            return MaskTrackingResult.empty(streak)

        # Create temporary directory for frames
        frames_dir = tempfile.mkdtemp(prefix="sam2_object_")

        try:
            # Write frames to disk (SAM2 requires frame directory)
            self._write_frames(segment, frames_dir)

            # Initialize SAM2 state
            inference_state = self._model.init_state(video_path=frames_dir)
            self._model.reset_state(inference_state)

            # Add point prompt at grasp frame
            point = np.array([[prompt_point[0], prompt_point[1]]], dtype=np.float32)
            label = np.array([1], dtype=np.int32)  # 1 = foreground

            _, out_obj_ids, out_mask_logits = self._model.add_new_points_or_box(
                inference_state=inference_state,
                frame_idx=local_prompt_idx,
                obj_id=1,
                points=point,
                labels=label,
            )

            print(f"    Added point prompt at local frame {local_prompt_idx}: ({prompt_point[0]:.1f}, {prompt_point[1]:.1f})")

            # Propagate masks through video
            video_segments = {}
            for out_frame_idx, out_obj_ids, out_mask_logits in self._model.propagate_in_video(
                inference_state, reverse=propagate_backward
            ):
                mask = (out_mask_logits[0] > 0.0).cpu().numpy().squeeze()
                video_segments[out_frame_idx] = mask

            # Convert local indices to global indices
            masks = {}
            for local_idx, mask in video_segments.items():
                global_idx = streak.start_idx + local_idx
                masks[global_idx] = mask

            print(f"    Tracked object mask across {len(masks)} frames")

            return MaskTrackingResult(
                masks=masks,
                prompt_frame_idx=prompt_frame_idx,
                prompt_point=prompt_point,
                streak=streak,
            )

        finally:
            if os.path.exists(frames_dir):
                shutil.rmtree(frames_dir)

    def track_pick_supervision(
        self,
        video: np.ndarray,
        streak: GripperStreak,
        grasp_point: Tuple[float, float],
    ) -> MaskTrackingResult:
        """
        Track object mask backward from grasp for pick supervision.

        Args:
            video: Full video as numpy array (T, H, W, 3).
            streak: GripperStreak defining the pick-place cycle.
            grasp_point: (x, y) point at the grasped object at grasp frame.

        Returns:
            MaskTrackingResult with object masks from start to grasp.
        """
        return self.run(
            video=video,
            prompt_point=grasp_point,
            prompt_frame_idx=streak.first_closed_idx,
            streak=streak,
            propagate_backward=True,
        )

    def _write_frames(self, video: np.ndarray, output_dir: str) -> None:
        """Write video frames to directory as JPG files."""
        os.makedirs(output_dir, exist_ok=True)
        for i, frame in enumerate(video):
            # Convert RGB to BGR for OpenCV
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            frame_path = os.path.join(output_dir, f"{i:05d}.jpg")
            cv2.imwrite(frame_path, frame_bgr)
