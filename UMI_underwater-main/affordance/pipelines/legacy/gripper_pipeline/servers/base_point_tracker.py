"""
Abstract base class for point tracking servers.

Provides common logic for TAPNet and CoTracker3 pick supervision workflows,
reducing code duplication while allowing model-specific implementations.
"""

import abc
from typing import Dict, Optional, Tuple

import numpy as np

from .base import InferenceServer
from ..models import TrackingResult, GripperStreak


class BasePointTrackerServer(InferenceServer):
    """
    Abstract base class for point tracking servers (TAPNet, CoTracker3).

    Implements the common pick supervision workflow:
    1. Extract pick segment (start to first closed)
    2. Calculate seed frame (N frames before grasp)
    3. Track points forward from seed to grasp
    4. Select best point closest to target centroid
    5. Track single point backward to start
    6. Concatenate and format results

    Subclasses implement model-specific tracking via abstract methods.
    """

    @property
    @abc.abstractmethod
    def seed_frames_before_grasp(self) -> int:
        """Number of frames before grasp to seed points."""
        raise NotImplementedError

    @abc.abstractmethod
    def _track_forward_select_best(
        self,
        video_segment: np.ndarray,
        seed_points: np.ndarray,
        target_centroid: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Track multiple points forward and select the best one.

        Args:
            video_segment: Video from seed frame to grasp frame (T, H, W, 3).
            seed_points: Points to track, shape (N, 2) as (x, y).
            target_centroid: Target (x, y) for point selection at last frame.

        Returns:
            Tuple of:
                - best_track: Best point trajectory (T, 2)
                - best_visible: Visibility flags (T,)
                - chosen_point: The selected point at grasp frame (2,)
        """
        raise NotImplementedError

    @abc.abstractmethod
    def _track_single_point_backward(
        self,
        video_segment: np.ndarray,
        seed_point: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Track a single point backward through the video segment.

        Args:
            video_segment: Video from start to seed frame (T, H, W, 3).
                           The seed_point is at the last frame.
            seed_point: Point to track, shape (2,) as (x, y).

        Returns:
            Tuple of:
                - track: Point trajectory in forward temporal order (T, 2)
                - visible: Visibility flags in forward temporal order (T,)
        """
        raise NotImplementedError

    @abc.abstractmethod
    def load_video(self, video_path: str) -> np.ndarray:
        """
        Load video frames from file.

        Args:
            video_path: Path to video file.

        Returns:
            Video as numpy array (T, H, W, 3) in RGB format.
        """
        raise NotImplementedError

    def track_pick_supervision(
        self,
        video: np.ndarray,
        streak: GripperStreak,
        seed_points: np.ndarray,
        seed_box: Tuple[int, int, int, int],
        target_centroid: np.ndarray,
    ) -> TrackingResult:
        """
        Run pick supervision tracking.

        Strategy: Seed near the grasp where we can detect the object, then track backward.
        
        1. Seed points N frames before grasp (where object is between gripper fingers)
        2. Track forward to grasp and select best point closest to target
        3. Track that single point backward to start of pick
        
        Note: Backward tracking often has low visibility for long segments due to
        occlusions and appearance changes. This is a fundamental limitation of 
        point tracking models.

        Args:
            video: Full video as numpy array (T, H, W, 3).
            streak: GripperStreak defining the pick-place cycle.
            seed_points: Points to seed, shape (N, 2) as (x, y).
            seed_box: Bounding box where points were seeded.
            target_centroid: Target (x, y) for point selection.

        Returns:
            TrackingResult with the tracked point trajectory.
        """
        # Extract pick segment (start to first closed)
        pick_segment = video[streak.start_idx:streak.first_closed_idx]
        T_pick = len(pick_segment)

        if T_pick == 0:
            return TrackingResult.empty(0)

        # Determine seed frame (N frames before grasp, or start if shorter)
        sub_len = min(self.seed_frames_before_grasp, T_pick)
        seed_local_idx = T_pick - sub_len
        seed_frame_idx = streak.start_idx + seed_local_idx

        print(f"    Pick segment: {T_pick} frames (start={streak.start_idx}, first_closed={streak.first_closed_idx})")
        print(f"    Seed {len(seed_points)} points at frame {seed_frame_idx} ({self.seed_frames_before_grasp} before grasp)")

        # Extract sub-segment for forward tracking (seed frame to grasp)
        sub_segment = pick_segment[seed_local_idx:]

        # Track forward and select best point
        best_track_forward, best_visible_forward, chosen_point = self._track_forward_select_best(
            sub_segment, seed_points, target_centroid
        )

        # Track backward from seed frame to start if needed
        if seed_local_idx > 0:
            backward_segment = pick_segment[:seed_local_idx + 1]
            seed_xy = best_track_forward[0]

            print(f"    Tracking backward {len(backward_segment)} frames (seed at {seed_xy})")

            backward_track, backward_visible = self._track_single_point_backward(
                backward_segment, seed_xy
            )

            # Concatenate: backward + forward (skip first frame of forward to avoid duplicate)
            pred_tracks = np.concatenate([backward_track, best_track_forward[1:]], axis=0)
            pred_visible = np.concatenate([backward_visible, best_visible_forward[1:]], axis=0)

            num_visible = np.sum(pred_visible > 0.5)
            print(f"    Total visibility: {num_visible}/{T_pick} frames ({100*num_visible/T_pick:.1f}%)")
        else:
            pred_tracks = best_track_forward
            pred_visible = best_visible_forward

        # Ensure correct shape: (1, T, 2)
        pred_tracks = pred_tracks.reshape(1, -1, 2)
        pred_visible = pred_visible.reshape(1, -1)

        return TrackingResult(
            pred_tracks=pred_tracks,
            pred_visible=pred_visible,
            seed_points=seed_points,
            chosen_point=chosen_point,
            seed_frame_idx=seed_frame_idx,
            seed_box=seed_box
        )
