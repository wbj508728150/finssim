"""
Abstract base class for streak processors.

Following the pattern from demo_preprocessing/inference_server.py,
each processor:
1. Has a load()/unload() lifecycle for model management
2. Has a process() method for single-streak processing
3. Has a __call__() method that handles multiple streaks with automatic load/unload

This enables efficient batch processing by loading models once and
reusing them across multiple streaks.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union
import numpy as np
import torch

from ..models import GripperStreak, SegmentationResult, TrackingResult
from ..servers import MaskTrackingResult


@dataclass
class StreakProcessorResult:
    """
    Result from processing a single streak.

    Can contain either point-based tracking results or mask-based results.
    This unified result type allows processors to be swapped without
    changing downstream code.
    """
    streak: GripperStreak
    tracking_result: Optional[TrackingResult] = None
    mask_result: Optional[MaskTrackingResult] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def has_tracking(self) -> bool:
        """Whether this result contains point tracking data."""
        return self.tracking_result is not None

    @property
    def has_mask(self) -> bool:
        """Whether this result contains mask data."""
        return self.mask_result is not None

    @property
    def is_empty(self) -> bool:
        """Whether this result has no data."""
        return not self.has_tracking and not self.has_mask


class AbstractStreakProcessor(ABC):
    """
    Abstract base class for streak processors.

    Pattern inspired by demo_preprocessing/inference_server.py:
    - load()/unload() handle model lifecycle
    - process() handles single streak
    - __call__() orchestrates multiple streaks

    Subclasses implement:
    - load(): Load the ML model
    - unload(): Free model resources
    - process(): Process a single streak

    Usage:
        # Option 1: Context manager (recommended)
        with PickPointTracker(config) as tracker:
            for streak in streaks:
                result = tracker.process(streak, video, segmentation)

        # Option 2: __call__ for batch processing
        tracker = PickPointTracker(config)
        results = tracker(streaks, video, segmentation)

        # Option 3: Manual load/unload
        tracker = PickPointTracker(config)
        tracker.load()
        try:
            result = tracker.process(streak, video, segmentation)
        finally:
            tracker.unload()
    """

    def __init__(self, device: Optional[str] = None):
        """
        Initialize the processor.

        Args:
            device: Device to run on. Auto-detects CUDA if None.
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._model = None
        self._is_loaded = False

    @property
    def is_loaded(self) -> bool:
        """Check if the model is loaded."""
        return self._is_loaded

    @abstractmethod
    def load(self) -> None:
        """
        Load the model into memory.

        Should set self._model and self._is_loaded = True.
        """
        raise NotImplementedError

    def unload(self) -> None:
        """
        Unload the model and free GPU resources.
        """
        if self._model is not None:
            del self._model
            self._model = None
        self._is_loaded = False
        torch.cuda.empty_cache()

    @abstractmethod
    def process(
        self,
        streak: GripperStreak,
        video: np.ndarray,
        segmentation: SegmentationResult,
        **kwargs
    ) -> StreakProcessorResult:
        """
        Process a single streak.

        Args:
            streak: The streak to process.
            video: Full video as numpy array (T, H, W, 3).
            segmentation: Segmentation result with indicator masks.
            **kwargs: Additional processor-specific arguments.

        Returns:
            StreakProcessorResult with tracking or mask data.
        """
        raise NotImplementedError

    def __call__(
        self,
        streaks: List[GripperStreak],
        video: np.ndarray,
        segmentation: SegmentationResult,
        **kwargs
    ) -> List[StreakProcessorResult]:
        """
        Process multiple streaks.

        Handles model loading/unloading automatically.

        Args:
            streaks: List of streaks to process.
            video: Full video as numpy array (T, H, W, 3).
            segmentation: Segmentation result with indicator masks.
            **kwargs: Additional processor-specific arguments.

        Returns:
            List of StreakProcessorResult, one per streak.
        """
        if not self._is_loaded:
            self.load()

        results = []
        try:
            for i, streak in enumerate(streaks):
                print(f"  Processing streak {i+1}/{len(streaks)}: "
                      f"frames {streak.start_idx}-{streak.end_idx}")

                result = self.process(streak, video, segmentation, **kwargs)
                results.append(result)

                # Clear GPU cache between streaks
                torch.cuda.empty_cache()

        finally:
            self.unload()

        return results

    def __enter__(self):
        """Context manager entry - load model."""
        self.load()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit - unload model."""
        self.unload()
        return False
