"""
TAPNet Inference Server for point tracking.

Handles loading TAPNet, tracking points through video segments,
and managing the pick/place supervision workflow.
"""

import sys
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from tapnet.tapnext import tapnext_torch
from tapnet.tapnext.tapnext_torch_utils import restore_model_from_jax_checkpoint

# Add Modular-Preprocessing for utilities
import os
modular_preprocessing_path = os.path.join(os.path.dirname(__file__), '..', '..', 'Modular-Preprocessing')
sys.path.insert(0, os.path.abspath(modular_preprocessing_path))
from tap_utils import TAPUtils
from utils import Utils

from .base_point_tracker import BasePointTrackerServer
from ..config import TAPNetConfig
from ..models import TrackingResult, GripperStreak


class TAPNetInferenceServer(BasePointTrackerServer):
    """
    Inference server for TAPNet point tracking.

    Tracks points through video using the TAPNext model,
    supporting both forward and backward tracking with
    point selection based on gripper geometry.
    """

    def __init__(
        self,
        config: Optional[TAPNetConfig] = None,
        device: Optional[str] = None,
    ):
        """
        Initialize the TAPNet inference server.

        Args:
            config: TAPNet configuration.
            device: Device to run inference on.
        """
        super().__init__(device)
        self.config = config or TAPNetConfig()
        self.tap_utils = TAPUtils()
        self.utils = Utils()

    @property
    def seed_frames_before_grasp(self) -> int:
        """Number of frames before grasp to seed points."""
        return self.config.seed_frames_before_grasp

    def load(self) -> None:
        """Load the TAPNet model."""
        if self._is_loaded:
            return

        print(f"Loading TAPNet model from {self.config.checkpoint_path}...")
        self._model = tapnext_torch.TAPNext(image_size=self.config.image_size)
        self._model = restore_model_from_jax_checkpoint(
            self._model,
            self.config.checkpoint_path
        )
        self._model.to(self.device).eval()
        self._is_loaded = True
        print("TAPNet model loaded.")

    def run(
        self,
        video: np.ndarray,
        seed_points: np.ndarray,
        seed_frame_idx: int,
        direction: str = "forward",
        selection_target: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        """
        Run TAPNet tracking on a video segment.

        Args:
            video: Video frames as numpy array (T, H, W, 3).
            seed_points: Points to track, shape (N, 2) as (x, y).
            seed_frame_idx: Frame index where points are seeded.
            direction: "forward" or "backward" tracking.
            selection_target: Optional (x, y) point for selecting best track.

        Returns:
            Dict with 'pred_tracks' (T, 2) and 'pred_visible' (T,).
        """
        if direction == "backward":
            video = video[::-1]
            seed_frame_idx = len(video) - 1 - seed_frame_idx

        with torch.inference_mode():
            if selection_target is not None:
                # Track multiple points and select best one
                result = self.tap_utils.track_tapnext_from_points_single_lastframe(
                    self._model,
                    video,
                    pixel_locations_xy=seed_points,
                    selection_target_xy_last=selection_target,
                    seed_mask_frame0=None,
                )
            else:
                # Track single point
                result = self.tap_utils.track_tapnext_single_point_chunked(
                    self._model,
                    video,
                    pixel_xy=(float(seed_points[0, 0]), float(seed_points[0, 1])),
                    chunk_size=self.config.chunk_size,
                    overlap=self.config.overlap,
                )

        if direction == "backward":
            result = {k: v[::-1] for k, v in result.items()}

        return result

    def _track_forward_select_best(
        self,
        video_segment: np.ndarray,
        seed_points: np.ndarray,
        target_centroid: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Track multiple points forward and select the best one.

        Uses TAPNet's built-in selection mechanism via tap_utils.
        """
        # Reverse for tracking (TAPNet tracks from frame 0, we want to select at last frame)
        sub_segment_rev = video_segment[::-1]

        with torch.inference_mode():
            res_rev = self.tap_utils.track_tapnext_from_points_single_lastframe(
                self._model,
                sub_segment_rev,
                pixel_locations_xy=seed_points,
                selection_target_xy_last=target_centroid,
                seed_mask_frame0=None,
            )

        # Reverse back to forward time
        res_forward = {k: v[::-1] for k, v in res_rev.items()}

        # Get best track - tap_utils returns the single best track
        best_track = np.asarray(res_forward["pred_tracks"])
        best_visible = np.asarray(res_forward["pred_visible"])

        # Ensure 2D track shape (T, 2)
        if best_track.ndim == 3:
            best_track = best_track[0]
        if best_track.ndim == 1:
            # Single point case - reshape to (1, 2)
            best_track = best_track.reshape(-1, 2)

        # Ensure 1D visible shape (T,)
        best_visible = best_visible.flatten()

        # Chosen point at grasp frame (last frame)
        chosen_point = best_track[-1].copy()

        return best_track, best_visible, chosen_point

    def _track_single_point_backward(
        self,
        video_segment: np.ndarray,
        seed_point: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Track a single point backward through the video segment.

        The seed_point is at the last frame of video_segment.
        Returns trajectory in forward temporal order.
        """
        # Reverse video so seed point is at frame 0
        backward_segment = video_segment[::-1]
        backward_len = len(backward_segment)

        with torch.inference_mode():
            rest = self.tap_utils.track_tapnext_single_point_chunked(
                self._model,
                backward_segment,
                pixel_xy=(float(seed_point[0]), float(seed_point[1])),
                chunk_size=backward_len + 100,  # No chunking
                overlap=0,
            )

        # Reverse back to forward temporal order
        track = np.asarray(rest["pred_tracks"])[::-1]
        visible = np.asarray(rest["pred_visible"])[::-1]

        # Ensure 2D track shape (T, 2)
        if track.ndim == 3:
            track = track[0]
        if track.ndim == 1:
            track = track.reshape(-1, 2)

        # Ensure 1D visible shape (T,)
        visible = visible.flatten()

        return track, visible

    def load_video(self, video_path: str) -> np.ndarray:
        """
        Load video frames from file.

        Args:
            video_path: Path to video file.

        Returns:
            Video as numpy array (T, H, W, 3) in RGB format.
        """
        return self.utils.load_data(video_path)

    def track_place_supervision(
        self,
        video: np.ndarray,
        streak: GripperStreak,
        grid_rows: int = 10,
        grid_cols: int = 10,
    ) -> TrackingResult:
        """
        Run place supervision tracking.

        Seeds a grid of points in the lower region and tracks forward
        during the closed phase, filtering for high-motion points.

        Args:
            video: Full video as numpy array (T, H, W, 3).
            streak: GripperStreak defining the pick-place cycle.
            grid_rows: Number of rows in seed grid.
            grid_cols: Number of columns in seed grid.

        Returns:
            TrackingResult with high-motion point trajectories.
        """
        # Extract forward segment (closed phase only)
        forward_segment = video[streak.first_closed_idx:streak.last_closed_idx + 1]
        T_fwd = len(forward_segment)
        H, W = forward_segment.shape[1:3]

        if T_fwd == 0:
            return TrackingResult.empty(0)

        # Define ROI in lower region
        lower_y = H
        upper_y = int(0.6 * H)
        left_x = int(0.25 * W)
        right_x = int(0.75 * W)

        box = self.tap_utils.make_roi_box(H, W, left_x, upper_y, right_x, lower_y)
        points_seed = self.tap_utils.generate_grid_points_in_box(*box, rows=grid_rows, cols=grid_cols)

        print(f"    Seeding {len(points_seed)} grid points in ROI")

        # Track backward from last frame
        video_rev = forward_segment[::-1]

        with torch.inference_mode():
            tracks, visible = self.tap_utils.track_points_backwards_chunked_multipoint(
                model=self._model,
                video_rev=video_rev,
                points_seed=points_seed,
                model_hw=self.config.image_size,
                device=self.device,
                chunk_size=T_fwd + 100,  # No chunking
                overlap=0,
                point_batch_size=64,
                use_autocast=True
            )

        # Cluster high-motion points
        high_idx, _, _, _, _ = self.tap_utils.cluster_high_motion_indices_k2(
            tracks=tracks,
            visible=visible,
            image_height=H,
            min_frac_height=0.20
        )

        print(f"    Found {len(high_idx)} high-motion points")

        if len(high_idx) > 0:
            high_tracks = tracks[high_idx][:, ::-1, :]  # Reverse to forward time
            high_visible = visible[high_idx][:, ::-1]

            return TrackingResult(
                pred_tracks=high_tracks,
                pred_visible=high_visible,
                seed_points=points_seed,
                chosen_point=high_tracks[0, 0] if len(high_tracks) > 0 else np.zeros(2),
                seed_frame_idx=streak.first_closed_idx,
                seed_box=(left_x, upper_y, right_x, lower_y)
            )
        else:
            return TrackingResult.empty(T_fwd)
