"""
Abstract base class for pipeline stages.

Each stage transforms a PipelineContext and returns the updated context.
Stages are composable and can be chained together in a Pipeline.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import numpy as np

from ..models import (
    GripperStreak,
    StateInfo,
    SegmentationResult,
    GripperStateData,
)
from ..streak_processors.base import StreakProcessorResult


@dataclass
class PipelineContext:
    """
    Context object passed through pipeline stages.

    Contains all data accumulated during pipeline execution.
    Each stage reads from and writes to this context.
    """
    # Input paths
    bottom_video_path: Optional[str] = None
    top_video_path: Optional[str] = None
    output_dir: Optional[str] = None

    # Video data (loaded lazily)
    bottom_video: Optional[np.ndarray] = None
    top_video: Optional[np.ndarray] = None

    # Segmentation results (from SegmentationStage)
    segmentation: Optional[SegmentationResult] = None

    # State detection results (from StateDetectionStage)
    state_info: Optional[StateInfo] = None
    streaks: List[GripperStreak] = field(default_factory=list)

    # Tracking results (from TrackingStage)
    streak_results: List[StreakProcessorResult] = field(default_factory=list)

    # Pre-loaded state data (for skipping segmentation)
    state_data: Optional[GripperStateData] = None

    # Output paths
    zarr_path: Optional[str] = None
    json_path: Optional[str] = None
    closed_frames_path: Optional[str] = None
    visualization_path: Optional[str] = None

    # Metadata
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def num_frames(self) -> int:
        """Get total number of frames."""
        if self.segmentation:
            return self.segmentation.num_frames
        if self.state_data:
            return self.state_data.num_frames
        return 0

    @property
    def openness_values(self) -> List[float]:
        """Get openness values."""
        if self.segmentation:
            return self.segmentation.openness_values
        if self.state_data:
            return self.state_data.openness_values
        return []


class AbstractPipelineStage(ABC):
    """
    Abstract base class for pipeline stages.

    Each stage:
    1. Takes a PipelineContext as input
    2. Performs some processing
    3. Returns the updated PipelineContext

    Stages can be composed into a Pipeline for sequential execution.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable name for this stage."""
        raise NotImplementedError

    @abstractmethod
    def run(self, context: PipelineContext) -> PipelineContext:
        """
        Run this stage.

        Args:
            context: The pipeline context with accumulated data.

        Returns:
            Updated pipeline context.
        """
        raise NotImplementedError

    def __call__(self, context: PipelineContext) -> PipelineContext:
        """Alias for run()."""
        return self.run(context)


class Pipeline:
    """
    A sequence of pipeline stages.

    Executes stages in order, passing the context through each stage.

    Usage:
        pipeline = Pipeline([
            SegmentationStage(config),
            StateDetectionStage(config),
            TrackingStage(config),
        ])
        result_context = pipeline.run(initial_context)
    """

    def __init__(self, stages: List[AbstractPipelineStage]):
        """
        Initialize the pipeline.

        Args:
            stages: List of stages to execute in order.
        """
        self.stages = stages

    def run(self, context: PipelineContext) -> PipelineContext:
        """
        Run all stages in sequence.

        Args:
            context: Initial pipeline context.

        Returns:
            Final pipeline context after all stages.
        """
        for i, stage in enumerate(self.stages):
            print(f"\n[Stage {i+1}/{len(self.stages)}] {stage.name}")
            print("-" * 50)
            context = stage.run(context)

        return context

    def __call__(self, context: PipelineContext) -> PipelineContext:
        """Alias for run()."""
        return self.run(context)
