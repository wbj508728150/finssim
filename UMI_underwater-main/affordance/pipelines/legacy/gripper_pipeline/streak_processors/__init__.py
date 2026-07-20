"""
Streak processors for the gripper segmentation pipeline.

Each processor operates on a GripperStreak and produces tracking results.
This follows the pattern from demo_preprocessing/inference_server.py
where each InferenceServer operates on streaks.

Usage:
    from gripper_pipeline.streak_processors import PickPointTracker, PickMaskTracker

    # Create processor
    tracker = PickPointTracker(config)

    # Process streaks (model loaded once, reused for all streaks)
    results = tracker(streaks, video, segmentation)

    # Or process individually
    with tracker:
        for streak in streaks:
            result = tracker.process(streak, video, segmentation)
"""

from .base import AbstractStreakProcessor, StreakProcessorResult
from .pick_tracker import PickPointTracker, PickMaskTracker
from .place_tracker import PlacePointTracker

__all__ = [
    "AbstractStreakProcessor",
    "StreakProcessorResult",
    "PickPointTracker",
    "PickMaskTracker",
    "PlacePointTracker",
]
