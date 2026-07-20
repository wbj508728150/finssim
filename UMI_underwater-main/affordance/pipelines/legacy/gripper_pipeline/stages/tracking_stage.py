"""
Tracking stage for the pipeline.

Runs streak processors to track points or masks through video.
"""

import sys
from typing import Optional

import numpy as np

from ..config import TAPNetConfig, SAM2Config, SeedBoxConfig, IndicatorConfig
from ..streak_processors import PickPointTracker, PickMaskTracker, PlacePointTracker
from .base import AbstractPipelineStage, PipelineContext


class TrackingStage(AbstractPipelineStage):
    """
    Runs tracking on all streaks.

    Supports two tracking modes:
    - Point tracking (TAPNet): Tracks single points through pick phase
    - Mask tracking (SAM2): Tracks object masks through pick phase

    Can optionally run place tracking as well.
    """

    def __init__(
        self,
        tapnet_config: Optional[TAPNetConfig] = None,
        sam2_config: Optional[SAM2Config] = None,
        seed_box_config: Optional[SeedBoxConfig] = None,
        indicator_config: Optional[IndicatorConfig] = None,
        use_mask_tracking: bool = False,
        include_place_tracking: bool = False,
        device: Optional[str] = None,
    ):
        """
        Initialize the tracking stage.

        Args:
            tapnet_config: Configuration for TAPNet (point tracking).
            sam2_config: Configuration for SAM2 (mask tracking).
            seed_box_config: Configuration for seed box geometry.
            indicator_config: Configuration for indicator calibration.
            use_mask_tracking: If True, use SAM2 mask tracking instead of TAPNet.
            include_place_tracking: If True, also run place phase tracking.
            device: Device to run on.
        """
        self.tapnet_config = tapnet_config or TAPNetConfig()
        self.sam2_config = sam2_config or SAM2Config()
        self.seed_box_config = seed_box_config or SeedBoxConfig()
        self.indicator_config = indicator_config or IndicatorConfig()
        self.use_mask_tracking = use_mask_tracking
        self.include_place_tracking = include_place_tracking
        self.device = device

    @property
    def name(self) -> str:
        mode = "Mask" if self.use_mask_tracking else "Point"
        return f"{mode} Tracking"

    def run(self, context: PipelineContext) -> PipelineContext:
        """
        Run tracking on all streaks.

        Args:
            context: Pipeline context with streaks and top_video_path.

        Returns:
            Updated context with streak_results.
        """
        if not context.streaks:
            print("No streaks to track")
            return context

        if not context.top_video_path:
            raise ValueError("top_video_path is required for tracking")

        if context.segmentation is None:
            raise ValueError("Segmentation results required for tracking")

        # Load video
        print(f"Loading video: {context.top_video_path}")
        video = self._load_video(context.top_video_path)
        context.top_video = video

        # Create appropriate processor
        if self.use_mask_tracking:
            print("Using SAM2 mask tracking")
            processor = PickMaskTracker(
                sam2_config=self.sam2_config,
                seed_box_config=self.seed_box_config,
                indicator_config=self.indicator_config,
                device=self.device,
            )
        else:
            print("Using TAPNet point tracking")
            processor = PickPointTracker(
                tapnet_config=self.tapnet_config,
                seed_box_config=self.seed_box_config,
                indicator_config=self.indicator_config,
                device=self.device,
            )

        # Process all streaks
        print(f"\nProcessing {len(context.streaks)} streaks...")
        context.streak_results = processor(
            context.streaks,
            video,
            context.segmentation,
        )

        # Optionally run place tracking
        if self.include_place_tracking:
            print("\nRunning place phase tracking...")
            place_processor = PlacePointTracker(
                tapnet_config=self.tapnet_config,
                device=self.device,
            )
            place_results = place_processor(
                context.streaks,
                video,
                context.segmentation,
            )
            # Store place results in metadata
            context.metadata['place_results'] = place_results

        return context

    def _load_video(self, video_path: str) -> np.ndarray:
        """Load video frames from file."""
        # Use Utils from Modular-Preprocessing
        import os
        modular_preprocessing_path = os.path.join(os.path.dirname(__file__), '..', '..', 'Modular-Preprocessing')
        sys.path.insert(0, os.path.abspath(modular_preprocessing_path))
        from utils import Utils
        return Utils().load_data(video_path)
