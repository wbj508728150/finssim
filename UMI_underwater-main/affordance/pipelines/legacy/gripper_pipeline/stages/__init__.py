"""
Pipeline stages for the gripper segmentation pipeline.

Each stage transforms a PipelineContext and returns the updated context.
Stages are composable and can be chained together.

Usage:
    from gripper_pipeline.stages import (
        SegmentationStage,
        StateDetectionStage,
        TrackingStage,
        Pipeline
    )

    # Create pipeline with stages
    pipeline = Pipeline([
        SegmentationStage(indicator_config, sam2_config),
        StateDetectionStage(state_config),
        TrackingStage(tapnet_config),  # or TrackingStage(sam2_config, use_mask=True)
    ])

    # Run pipeline
    context = PipelineContext(bottom_video_path=..., top_video_path=...)
    result = pipeline.run(context)
"""

from .base import AbstractPipelineStage, PipelineContext, Pipeline
from .segmentation_stage import SegmentationStage
from .state_detection_stage import StateDetectionStage
from .tracking_stage import TrackingStage

__all__ = [
    "AbstractPipelineStage",
    "PipelineContext",
    "Pipeline",
    "SegmentationStage",
    "StateDetectionStage",
    "TrackingStage",
]
