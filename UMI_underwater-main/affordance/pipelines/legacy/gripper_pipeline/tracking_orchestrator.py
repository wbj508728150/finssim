"""
Tracking orchestrator for coordinating multiple tracking methods.

This module provides a unified interface for running TAPNet, CoTracker3,
and SAM2 mask tracking on video streaks.
"""

import gc
from typing import List, Optional, Tuple

import numpy as np
import torch

from .config import PipelineConfig
from .models import (
    GripperStreak,
    SegmentationResult,
    TrackingResult,
    MaskTrackingResult,
    TrackingResults,
    GripperStateData,
)
from .servers import (
    TAPNetInferenceServer,
    CoTrackerInferenceServer,
    SAM2ObjectTracker,
)
from .point_seeder import PointSeeder


class TrackingOrchestrator:
    """
    Coordinates multiple tracking methods on video streaks.

    This class encapsulates the common tracking orchestration logic that was
    previously duplicated in pipeline.py and batch.py.

    Usage:
        orchestrator = TrackingOrchestrator(config, point_seeder)
        results = orchestrator.run_all_tracking(
            video_path, segmentation, streaks,
            use_tapnet=True, use_cotracker=True, use_sam=True
        )
    """

    def __init__(
        self,
        config: PipelineConfig,
        point_seeder: PointSeeder,
    ):
        """
        Initialize the tracking orchestrator.

        Args:
            config: Pipeline configuration.
            point_seeder: Point seeder for generating seed points.
        """
        self.config = config
        self.point_seeder = point_seeder

        # Servers are created lazily
        self._tapnet_server: Optional[TAPNetInferenceServer] = None
        self._cotracker_server: Optional[CoTrackerInferenceServer] = None
        self._sam2_tracker: Optional[SAM2ObjectTracker] = None

    @property
    def tapnet_server(self) -> TAPNetInferenceServer:
        """Lazily create TAPNet server."""
        if self._tapnet_server is None:
            self._tapnet_server = TAPNetInferenceServer(
                config=self.config.tapnet,
                device=self.config.device,
            )
        return self._tapnet_server

    @property
    def cotracker_server(self) -> CoTrackerInferenceServer:
        """Lazily create CoTracker server."""
        if self._cotracker_server is None:
            self._cotracker_server = CoTrackerInferenceServer(
                config=self.config.cotracker,
                device=self.config.device,
            )
        return self._cotracker_server

    @property
    def sam2_tracker(self) -> SAM2ObjectTracker:
        """Lazily create SAM2 object tracker."""
        if self._sam2_tracker is None:
            self._sam2_tracker = SAM2ObjectTracker(
                sam2_config=self.config.sam2,
                device=self.config.device,
            )
        return self._sam2_tracker

    def run_all_tracking(
        self,
        video_path: str,
        segmentation: SegmentationResult,
        streaks: List[GripperStreak],
        use_tapnet: bool = False,
        use_cotracker: bool = False,
        use_sam: bool = False,
        keep_models_loaded: bool = False,
    ) -> TrackingResults:
        """
        Run all enabled tracking methods on the video.

        Args:
            video_path: Path to the video file.
            segmentation: Segmentation result with video_segments.
            streaks: List of gripper streaks to track.
            use_tapnet: Whether to run TAPNet point tracking.
            use_cotracker: Whether to run CoTracker3 point tracking.
            use_sam: Whether to run SAM2 mask tracking.
            keep_models_loaded: If True, don't unload models after use.
                               Useful for batch processing.

        Returns:
            TrackingResults with results from all enabled methods.
        """
        results = TrackingResults()

        if use_tapnet:
            print("\n  Running TAPNet point tracking...")
            self.tapnet_server.load()
            results.tapnet_results = self._run_point_tracking(
                video_path, segmentation, streaks, self.tapnet_server,
                self.config.tapnet.seed_frames_before_grasp,
                self.config.tapnet.num_seed_points,
            )
            if not keep_models_loaded:
                self.tapnet_server.unload()
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        if use_cotracker:
            print("\n  Running CoTracker3 point tracking...")
            self.cotracker_server.load()
            results.cotracker_results = self._run_point_tracking(
                video_path, segmentation, streaks, self.cotracker_server,
                self.config.cotracker.seed_frames_before_grasp,
                self.config.cotracker.num_seed_points,
            )
            if not keep_models_loaded:
                self.cotracker_server.unload()
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        if use_sam:
            print("\n  Running SAM2 mask tracking...")
            results.mask_results = self._run_mask_tracking(
                video_path, segmentation, streaks
            )

        return results

    def run_all_tracking_from_state(
        self,
        video_path: str,
        state_data: GripperStateData,
        streaks: List[GripperStreak],
        use_tapnet: bool = False,
        use_cotracker: bool = False,
        use_sam: bool = False,
    ) -> TrackingResults:
        """
        Run all enabled tracking methods using pre-computed state data.

        This is a convenience method that creates a SegmentationResult from
        GripperStateData.

        Args:
            video_path: Path to the video file.
            state_data: Pre-computed gripper state data.
            streaks: List of gripper streaks to track.
            use_tapnet: Whether to run TAPNet point tracking.
            use_cotracker: Whether to run CoTracker3 point tracking.
            use_sam: Whether to run SAM2 mask tracking.

        Returns:
            TrackingResults with results from all enabled methods.
        """
        segmentation = SegmentationResult(
            video_segments=state_data.video_segments,
            openness_values=state_data.openness_values,
            num_frames=state_data.num_frames,
        )
        return self.run_all_tracking(
            video_path, segmentation, streaks,
            use_tapnet, use_cotracker, use_sam
        )

    def _run_point_tracking(
        self,
        video_path: str,
        segmentation: SegmentationResult,
        streaks: List[GripperStreak],
        server,  # TAPNetInferenceServer or CoTrackerInferenceServer
        seed_frames_before_grasp: int,
        num_seed_points: int,
    ) -> List[TrackingResult]:
        """
        Run point tracking for all streaks using the given server.

        Args:
            video_path: Path to the video file.
            segmentation: Segmentation result with video_segments.
            streaks: List of gripper streaks to track.
            server: Inference server (TAPNet or CoTracker).
            seed_frames_before_grasp: Frames before grasp to seed points.
            num_seed_points: Number of seed points to use.

        Returns:
            List of TrackingResult, one per streak.
        """
        video = server.load_video(video_path)
        tracking_results = []

        for i, streak in enumerate(streaks):
            print(f"\n    Streak {i+1}/{len(streaks)}: "
                  f"frames {streak.start_idx}-{streak.end_idx}, "
                  f"closed at {streak.first_closed_idx}-{streak.last_closed_idx}")

            result = self._track_single_streak_with_points(
                video, segmentation, streak, server,
                seed_frames_before_grasp, num_seed_points
            )
            tracking_results.append(result)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        return tracking_results

    def _track_single_streak_with_points(
        self,
        video: np.ndarray,
        segmentation: SegmentationResult,
        streak: GripperStreak,
        server,
        seed_frames_before_grasp: int,
        num_seed_points: int,
    ) -> TrackingResult:
        """Track a single streak using point tracking."""
        # Calculate seed frame
        T_pick = streak.first_closed_idx - streak.start_idx
        if T_pick == 0:
            return TrackingResult.empty(0)

        sub_len = min(seed_frames_before_grasp, T_pick)
        seed_local_idx = T_pick - sub_len
        seed_frame_idx = streak.start_idx + seed_local_idx

        # Get indicator mask at seed frame
        indicator_mask = segmentation.video_segments.get(seed_frame_idx, {}).get(1)

        if indicator_mask is None:
            print(f"      Warning: Missing indicator mask at frame {seed_frame_idx}")
            # Fallback: create a synthetic mask from seed_box configuration
            # This allows tracking to work without SAM2 segmentation
            H, W = video.shape[1:3]
            indicator_mask = self._create_mask_from_seed_box(H, W)
            if indicator_mask is None:
                print(f"      Error: No seed_box configuration available")
                return TrackingResult.empty(T_pick)

        # Sample seed points
        seed_points, seed_box = self.point_seeder.sample_points(
            indicator_mask,
            num_points=num_seed_points,
        )

        # Get target centroid at grasp frame
        target_mask = segmentation.video_segments.get(
            streak.first_closed_idx, {}
        ).get(1, indicator_mask)
        target_centroid = self.point_seeder.get_box_centroid(target_mask)

        # Run tracking
        return server.track_pick_supervision(
            video, streak, seed_points, seed_box, target_centroid
        )

    def _run_mask_tracking(
        self,
        video_path: str,
        segmentation: SegmentationResult,
        streaks: List[GripperStreak],
    ) -> List[MaskTrackingResult]:
        """
        Run SAM2 mask tracking for all streaks.

        Args:
            video_path: Path to the video file.
            segmentation: Segmentation result with video_segments.
            streaks: List of gripper streaks to track.

        Returns:
            List of MaskTrackingResult, one per streak.
        """
        import sys
        sys.path.insert(0, '/home/jgoler/demo_preprocessing')
        from utils import Utils
        utils = Utils()

        video = utils.load_data(video_path)
        mask_results = []

        self.sam2_tracker.load()

        for i, streak in enumerate(streaks):
            print(f"\n    Streak {i+1}/{len(streaks)}: "
                  f"frames {streak.start_idx}-{streak.end_idx}, "
                  f"closed at {streak.first_closed_idx}-{streak.last_closed_idx}")

            result = self._track_single_streak_with_mask(video, segmentation, streak)
            mask_results.append(result)

        self.sam2_tracker.unload()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return mask_results

    def _track_single_streak_with_mask(
        self,
        video: np.ndarray,
        segmentation: SegmentationResult,
        streak: GripperStreak,
    ) -> MaskTrackingResult:
        """Track a single streak using mask tracking."""
        # Get indicator mask at grasp frame
        grasp_mask = segmentation.video_segments.get(
            streak.first_closed_idx, {}
        ).get(1)

        if grasp_mask is None:
            print(f"      Warning: Missing indicator mask at grasp frame {streak.first_closed_idx}")
            return MaskTrackingResult.empty(streak)

        # Use indicator centroid as the grasp point
        grasp_point = self.point_seeder.get_box_centroid(grasp_mask)
        print(f"      Grasp point: ({grasp_point[0]:.1f}, {grasp_point[1]:.1f})")

        # Track object mask backward with SAM2
        return self.sam2_tracker.track_pick_supervision(
            video, streak, tuple(grasp_point)
        )

    def unload_all(self):
        """Unload all loaded servers."""
        if self._tapnet_server is not None:
            self._tapnet_server.unload()
        if self._cotracker_server is not None:
            self._cotracker_server.unload()
        if self._sam2_tracker is not None:
            self._sam2_tracker.unload()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _create_mask_from_seed_box(self, H: int, W: int) -> Optional[np.ndarray]:
        """
        Create a synthetic indicator mask from seed_box configuration.

        This allows point tracking to work without SAM2 segmentation when
        tracked_gripper_pct is available.

        Args:
            H: Frame height
            W: Frame width

        Returns:
            Binary mask covering the seed_box region, or None if no config available.
        """
        seed_box = self.config.seed_box
        if seed_box is None:
            return None

        # Create binary mask
        mask = np.zeros((H, W), dtype=bool)

        # Use open_width to define the seed region (widest box for best point seeding)
        half_width = seed_box.open_width // 2

        # Fill the seed box region
        x1 = max(0, int(seed_box.center_x - half_width))
        x2 = min(W, int(seed_box.center_x + half_width))
        y1 = max(0, int(seed_box.y_top))
        y2 = min(H, int(seed_box.y_bottom))

        mask[y1:y2, x1:x2] = True

        return mask
