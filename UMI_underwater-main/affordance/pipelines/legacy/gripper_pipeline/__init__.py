"""
Gripper Segmentation Pipeline

A modular pipeline for gripper indicator tracking and point-based supervision.

This package provides two APIs:

1. High-Level API (GripperPipeline):
    Simple interface for common workflows.

    from gripper_pipeline import GripperPipeline, PipelineConfig

    pipeline = GripperPipeline()
    result = pipeline.process_dual_camera(
        bottom_camera_path="path/to/bottom.mp4",
        top_camera_path="path/to/top.mp4",
    )

2. Modular API (Stages and Streak Processors):
    Fine-grained control with composable stages and processors.

    from gripper_pipeline.stages import (
        Pipeline, PipelineContext,
        SegmentationStage, StateDetectionStage, TrackingStage
    )
    from gripper_pipeline.streak_processors import PickPointTracker, PickMaskTracker

    # Compose a custom pipeline
    pipeline = Pipeline([
        SegmentationStage(indicator_config),
        StateDetectionStage(state_config),
        TrackingStage(tapnet_config, use_mask_tracking=False),
    ])
    result = pipeline.run(context)

    # Or use streak processors directly for maximum control
    with PickPointTracker(tapnet_config) as tracker:
        for streak in streaks:
            result = tracker.process(streak, video, segmentation)

Main Components:
    - GripperPipeline: High-level orchestrator
    - stages: Composable pipeline stages (SegmentationStage, StateDetectionStage, TrackingStage)
    - streak_processors: Per-streak processors (PickPointTracker, PickMaskTracker, PlacePointTracker)
    - servers: Low-level model wrappers (SAM2InferenceServer, TAPNetInferenceServer)
    - outputs: Output writers (ZarrWriter, JsonWriter, VisualizationWriter)
"""

# Configuration
from .config import (
    PipelineConfig,
    IndicatorConfig,
    SeedBoxConfig,
    StateDetectionConfig,
    TAPNetConfig,
    SAM2Config,
    DEFAULT_CONFIG,
)

# Data models
from .models import (
    GripperStreak,
    StateInfo,
    SegmentationResult,
    TrackingResult,
    PipelineResult,
    GripperStateData,
)

# Core components (always available)
from .state_detector import StateDetector
from .point_seeder import PointSeeder

# Optional imports - these may fail if heavy dependencies (TAPNet, SAM2, etc.) aren't installed
try:
    from .pipeline import GripperPipeline
except ImportError:
    GripperPipeline = None

try:
    from .servers import (
        InferenceServer,
        SAM2InferenceServer,
        TAPNetInferenceServer,
        SAM2ObjectTracker,
        MaskTrackingResult,
    )
except ImportError:
    InferenceServer = None
    SAM2InferenceServer = None
    TAPNetInferenceServer = None
    SAM2ObjectTracker = None
    MaskTrackingResult = None

try:
    from .batch import (
        BatchStateExtractor,
        BatchTracker,
        BatchResult,
    )
except ImportError:
    BatchStateExtractor = None
    BatchTracker = None
    BatchResult = None

try:
    from .outputs import (
        ZarrWriter,
        JsonWriter,
        VisualizationWriter,
        OutputWriter,
    )
except ImportError:
    ZarrWriter = None
    JsonWriter = None
    VisualizationWriter = None
    OutputWriter = None

try:
    from .stages import (
        AbstractPipelineStage,
        PipelineContext,
        Pipeline,
        SegmentationStage,
        StateDetectionStage,
        TrackingStage,
    )
except ImportError:
    AbstractPipelineStage = None
    PipelineContext = None
    Pipeline = None
    SegmentationStage = None
    StateDetectionStage = None
    TrackingStage = None

try:
    from .streak_processors import (
        AbstractStreakProcessor,
        StreakProcessorResult,
        PickPointTracker,
        PickMaskTracker,
        PlacePointTracker,
    )
except ImportError:
    AbstractStreakProcessor = None
    StreakProcessorResult = None
    PickPointTracker = None
    PickMaskTracker = None
    PlacePointTracker = None

__version__ = "3.0.0"

__all__ = [
    # High-level pipeline
    "GripperPipeline",

    # Configuration
    "PipelineConfig",
    "IndicatorConfig",
    "SeedBoxConfig",
    "StateDetectionConfig",
    "TAPNetConfig",
    "SAM2Config",
    "DEFAULT_CONFIG",

    # Data models
    "GripperStreak",
    "StateInfo",
    "SegmentationResult",
    "TrackingResult",
    "PipelineResult",
    "GripperStateData",

    # Core components
    "StateDetector",
    "PointSeeder",

    # Inference servers
    "InferenceServer",
    "SAM2InferenceServer",
    "TAPNetInferenceServer",
    "SAM2ObjectTracker",
    "MaskTrackingResult",

    # Batch processing
    "BatchStateExtractor",
    "BatchTracker",
    "BatchResult",

    # Output writers
    "ZarrWriter",
    "JsonWriter",
    "VisualizationWriter",
    "OutputWriter",

    # Modular API - Stages
    "AbstractPipelineStage",
    "PipelineContext",
    "Pipeline",
    "SegmentationStage",
    "StateDetectionStage",
    "TrackingStage",

    # Modular API - Streak Processors
    "AbstractStreakProcessor",
    "StreakProcessorResult",
    "PickPointTracker",
    "PickMaskTracker",
    "PlacePointTracker",
]
