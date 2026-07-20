"""
Pick phase tracking processors.

Tracks points or masks during the pick phase (from start of streak
to the grasp frame at first_closed_idx).

Two implementations:
- PickPointTracker: Uses TAPNet for single-point tracking
- PickMaskTracker: Uses SAM2 for dense mask tracking
"""

import sys
from typing import Optional, Tuple

import numpy as np
import torch

from ..config import TAPNetConfig, SAM2Config, SeedBoxConfig, IndicatorConfig
from ..models import GripperStreak, SegmentationResult, TrackingResult
from ..servers import TAPNetInferenceServer, SAM2ObjectTracker, MaskTrackingResult
from ..point_seeder import PointSeeder
from .base import AbstractStreakProcessor, StreakProcessorResult


class PickPointTracker(AbstractStreakProcessor):
    """
    Tracks a single point during the pick phase using TAPNet.

    Following demo_preprocessing logic:
    1. Seeds N points near the gripper at a seed frame (N frames before grasp)
    2. Tracks all points forward to the grasp frame
    3. Selects the point closest to the target centroid
    4. Tracks that single point backward to the start of the streak

    This results in a single-point trajectory for the entire pick phase.
    """

    def __init__(
        self,
        tapnet_config: Optional[TAPNetConfig] = None,
        seed_box_config: Optional[SeedBoxConfig] = None,
        indicator_config: Optional[IndicatorConfig] = None,
        device: Optional[str] = None,
    ):
        """
        Initialize the pick point tracker.

        Args:
            tapnet_config: Configuration for TAPNet model.
            seed_box_config: Configuration for seed box geometry.
            indicator_config: Configuration for indicator calibration.
            device: Device to run on.
        """
        super().__init__(device)
        self.tapnet_config = tapnet_config or TAPNetConfig()
        self.point_seeder = PointSeeder(
            seed_box_config=seed_box_config,
            indicator_config=indicator_config,
        )
        self._server: Optional[TAPNetInferenceServer] = None

    def load(self) -> None:
        """Load the TAPNet model."""
        if self._is_loaded:
            return

        self._server = TAPNetInferenceServer(
            config=self.tapnet_config,
            device=self.device,
        )
        self._server.load()
        self._model = self._server._model
        self._is_loaded = True

    def unload(self) -> None:
        """Unload the TAPNet model."""
        if self._server is not None:
            self._server.unload()
            self._server = None
        super().unload()

    def process(
        self,
        streak: GripperStreak,
        video: np.ndarray,
        segmentation: SegmentationResult,
        **kwargs
    ) -> StreakProcessorResult:
        """
        Track a single point through the pick phase.

        Args:
            streak: The streak to process.
            video: Full video as numpy array (T, H, W, 3).
            segmentation: Segmentation result with indicator masks.

        Returns:
            StreakProcessorResult with point tracking data.
        """
        T_pick = streak.first_closed_idx - streak.start_idx
        if T_pick == 0:
            return StreakProcessorResult(
                streak=streak,
                tracking_result=TrackingResult.empty(0),
                metadata={'error': 'zero_length_pick'}
            )

        # Calculate seed frame (N frames before grasp)
        sub_len = min(self.tapnet_config.seed_frames_before_grasp, T_pick)
        seed_local_idx = T_pick - sub_len
        seed_frame_idx = streak.start_idx + seed_local_idx

        # Get indicator mask at seed frame
        indicator_mask = segmentation.video_segments.get(seed_frame_idx, {}).get(1)
        if indicator_mask is None:
            return StreakProcessorResult(
                streak=streak,
                tracking_result=TrackingResult.empty(T_pick),
                metadata={'error': 'missing_indicator_mask', 'frame': seed_frame_idx}
            )

        # Sample seed points
        seed_points, seed_box = self.point_seeder.sample_points(
            indicator_mask,
            num_points=self.tapnet_config.num_seed_points,
        )

        # Get target centroid at grasp frame
        target_mask = segmentation.video_segments.get(
            streak.first_closed_idx, {}
        ).get(1, indicator_mask)
        target_centroid = self.point_seeder.get_box_centroid(target_mask)

        print(f"    Seed frame {seed_frame_idx}: {len(seed_points)} points, "
              f"target at ({target_centroid[0]:.1f}, {target_centroid[1]:.1f})")

        # Run tracking
        tracking_result = self._server.track_pick_supervision(
            video, streak, seed_points, seed_box, target_centroid
        )

        return StreakProcessorResult(
            streak=streak,
            tracking_result=tracking_result,
            metadata={
                'seed_frame_idx': seed_frame_idx,
                'num_seed_points': len(seed_points),
                'target_centroid': target_centroid.tolist(),
            }
        )


class PickMaskTracker(AbstractStreakProcessor):
    """
    Tracks object masks during the pick phase using SAM2.

    Instead of tracking a single point, this:
    1. Uses the indicator centroid at the grasp frame as a prompt
    2. Segments the grasped object at that point using SAM2
    3. Propagates the object mask backward through time

    This results in dense object masks for the entire pick phase.
    """

    def __init__(
        self,
        sam2_config: Optional[SAM2Config] = None,
        seed_box_config: Optional[SeedBoxConfig] = None,
        indicator_config: Optional[IndicatorConfig] = None,
        device: Optional[str] = None,
    ):
        """
        Initialize the pick mask tracker.

        Args:
            sam2_config: Configuration for SAM2 model.
            seed_box_config: Configuration for seed box geometry.
            indicator_config: Configuration for indicator calibration.
            device: Device to run on.
        """
        super().__init__(device)
        self.sam2_config = sam2_config or SAM2Config()
        self.point_seeder = PointSeeder(
            seed_box_config=seed_box_config,
            indicator_config=indicator_config,
        )
        self._tracker: Optional[SAM2ObjectTracker] = None

    def load(self) -> None:
        """Load the SAM2 model."""
        if self._is_loaded:
            return

        self._tracker = SAM2ObjectTracker(
            sam2_config=self.sam2_config,
            device=self.device,
        )
        self._tracker.load()
        self._model = self._tracker._model
        self._is_loaded = True

    def unload(self) -> None:
        """Unload the SAM2 model."""
        if self._tracker is not None:
            self._tracker.unload()
            self._tracker = None
        super().unload()

    def process(
        self,
        streak: GripperStreak,
        video: np.ndarray,
        segmentation: SegmentationResult,
        **kwargs
    ) -> StreakProcessorResult:
        """
        Track object mask through the pick phase.

        Args:
            streak: The streak to process.
            video: Full video as numpy array (T, H, W, 3).
            segmentation: Segmentation result with indicator masks.

        Returns:
            StreakProcessorResult with mask tracking data.
        """
        # Get indicator mask at grasp frame
        grasp_mask = segmentation.video_segments.get(
            streak.first_closed_idx, {}
        ).get(1)

        if grasp_mask is None:
            return StreakProcessorResult(
                streak=streak,
                mask_result=MaskTrackingResult.empty(streak),
                metadata={'error': 'missing_grasp_mask', 'frame': streak.first_closed_idx}
            )

        # Use indicator centroid as the grasp point
        grasp_point = self.point_seeder.get_box_centroid(grasp_mask)
        print(f"    Grasp point: ({grasp_point[0]:.1f}, {grasp_point[1]:.1f})")

        # Track object mask backward
        mask_result = self._tracker.track_pick_supervision(
            video, streak, tuple(grasp_point)
        )

        return StreakProcessorResult(
            streak=streak,
            mask_result=mask_result,
            metadata={
                'grasp_point': grasp_point.tolist(),
                'num_frames_tracked': mask_result.num_frames,
            }
        )
