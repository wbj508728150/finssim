"""
Inference servers for the gripper segmentation pipeline.

Following the pattern from demo_preprocessing/inference_server.py,
these servers provide clean, modular interfaces for model inference.
"""

from .base import InferenceServer
from .base_point_tracker import BasePointTrackerServer

# Optional server imports - fail gracefully if dependencies are missing
try:
    from .sam2_server import SAM2InferenceServer
except ImportError:
    SAM2InferenceServer = None

try:
    from .tapnet_server import TAPNetInferenceServer
except ImportError:
    TAPNetInferenceServer = None

try:
    from .cotracker_server import CoTrackerInferenceServer
except ImportError:
    CoTrackerInferenceServer = None

try:
    from .sam2_object_tracker import SAM2ObjectTracker
except ImportError:
    SAM2ObjectTracker = None

# Re-export MaskTrackingResult from models for backward compatibility
from ..models import MaskTrackingResult

__all__ = [
    "InferenceServer",
    "BasePointTrackerServer",
    "SAM2InferenceServer",
    "TAPNetInferenceServer",
    "CoTrackerInferenceServer",
    "SAM2ObjectTracker",
    "MaskTrackingResult",
]
