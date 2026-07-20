"""
Place phase tracking processor.

Tracks multiple high-motion points during the place phase
(from first_closed_idx to end of streak).

Following demo_preprocessing logic:
1. Seeds a grid of points in the lower region of the frame
2. Tracks all points backward from the last frame
3. Clusters points by motion magnitude
4. Selects high-motion cluster (objects being moved)
"""

from typing import Optional

import numpy as np
import torch

from ..config import TAPNetConfig
from ..models import GripperStreak, SegmentationResult, TrackingResult
from ..servers import TAPNetInferenceServer
from .base import AbstractStreakProcessor, StreakProcessorResult


class PlacePointTracker(AbstractStreakProcessor):
    """
    Tracks multiple high-motion points during the place phase using TAPNet.

    Following demo_preprocessing logic:
    1. Seeds a grid of points in ROI (lower 40% of frame)
    2. Tracks all points backward from the end of the closed phase
    3. Uses k-means clustering to separate high-motion from low-motion points
    4. Filters to keep only high-motion points (likely the placed object)

    This results in multiple point trajectories for the place phase.
    """

    def __init__(
        self,
        tapnet_config: Optional[TAPNetConfig] = None,
        grid_rows: int = 10,
        grid_cols: int = 10,
        min_motion_frac: float = 0.20,
        device: Optional[str] = None,
    ):
        """
        Initialize the place point tracker.

        Args:
            tapnet_config: Configuration for TAPNet model.
            grid_rows: Number of rows in seed grid.
            grid_cols: Number of columns in seed grid.
            min_motion_frac: Minimum motion as fraction of image height.
            device: Device to run on.
        """
        super().__init__(device)
        self.tapnet_config = tapnet_config or TAPNetConfig()
        self.grid_rows = grid_rows
        self.grid_cols = grid_cols
        self.min_motion_frac = min_motion_frac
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
        Track high-motion points through the place phase.

        Args:
            streak: The streak to process.
            video: Full video as numpy array (T, H, W, 3).
            segmentation: Segmentation result (unused for place tracking).

        Returns:
            StreakProcessorResult with multi-point tracking data.
        """
        # Run place supervision tracking
        tracking_result = self._server.track_place_supervision(
            video,
            streak,
            grid_rows=self.grid_rows,
            grid_cols=self.grid_cols,
        )

        num_points = tracking_result.pred_tracks.shape[0] if tracking_result.pred_tracks.ndim == 3 else 1

        return StreakProcessorResult(
            streak=streak,
            tracking_result=tracking_result,
            metadata={
                'phase': 'place',
                'num_high_motion_points': num_points,
                'grid_size': (self.grid_rows, self.grid_cols),
            }
        )
