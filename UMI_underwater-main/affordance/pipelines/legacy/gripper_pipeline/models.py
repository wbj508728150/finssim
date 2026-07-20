"""
Data models and structures for the gripper segmentation pipeline.

Contains dataclasses for representing pipeline inputs, outputs, and intermediate
data structures.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
import numpy as np


@dataclass
class GripperStreak:
    """
    A segment of video representing a single pick-and-place cycle.

    The streak spans from when the gripper starts closing to when it
    finishes opening after releasing the object.
    """
    start_idx: int          # First frame of streak (gripper starts closing)
    first_closed_idx: int   # First frame where gripper is fully closed (grasp)
    last_closed_idx: int    # Last frame where gripper is closed (before release)
    end_idx: int            # Last frame of streak (gripper fully open again)

    @property
    def pick_length(self) -> int:
        """Number of frames in the pick phase (start to first closed)."""
        return self.first_closed_idx - self.start_idx

    @property
    def hold_length(self) -> int:
        """Number of frames gripper is closed."""
        return self.last_closed_idx - self.first_closed_idx + 1

    @property
    def place_length(self) -> int:
        """Number of frames in the place phase (last closed to end)."""
        return self.end_idx - self.last_closed_idx

    @property
    def total_length(self) -> int:
        """Total number of frames in the streak."""
        return self.end_idx - self.start_idx + 1


@dataclass
class StateInfo:
    """Results from gripper state detection."""
    states: List[str]                     # State per frame: 'open', 'closing', 'closed', 'opening'
    velocities: List[float]               # Velocity per frame
    closed_frames: List[int]              # Frame indices where gripper is closed
    closed_segments: List[Tuple[int, int]]  # (start, end) tuples for closed periods
    state_changes: List[Tuple[int, str]]  # (frame_idx, new_state) tuples

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            'states': self.states,
            'velocities': self.velocities,
            'closed_frames': self.closed_frames,
            'closed_segments': self.closed_segments,
            'state_changes': self.state_changes
        }

    @classmethod
    def from_dict(cls, data: dict) -> "StateInfo":
        """Create from dictionary."""
        return cls(
            states=data['states'],
            velocities=data['velocities'],
            closed_frames=data['closed_frames'],
            closed_segments=[tuple(s) for s in data['closed_segments']],
            state_changes=[(f, s) for f, s in data['state_changes']]
        )


@dataclass
class SegmentationResult:
    """Results from SAM2 segmentation."""
    video_segments: Dict[int, Dict[int, np.ndarray]]  # frame_idx -> {obj_id: mask}
    openness_values: List[float]                       # Openness per frame (0=closed, 1=open)
    num_frames: int                                    # Total number of frames

    @property
    def indicator_masks(self) -> Dict[int, np.ndarray]:
        """Get indicator masks (object ID 1) for all frames."""
        return {
            frame_idx: masks.get(1)
            for frame_idx, masks in self.video_segments.items()
            if 1 in masks
        }


@dataclass
class TrackingResult:
    """Results from TAPNet point tracking."""
    pred_tracks: np.ndarray      # (N, T, 2) tracked point positions
    pred_visible: np.ndarray     # (N, T) visibility flags
    seed_points: np.ndarray      # (M, 2) initial seed points
    chosen_point: np.ndarray     # (2,) selected point at grasp frame
    seed_frame_idx: int          # Frame index where points were seeded
    seed_box: Tuple[int, int, int, int]  # Bounding box where points were seeded

    @classmethod
    def empty(cls, num_frames: int = 0) -> "TrackingResult":
        """Create an empty tracking result."""
        return cls(
            pred_tracks=np.zeros((1, num_frames, 2), dtype=np.float32),
            pred_visible=np.zeros((1, num_frames), dtype=bool),
            seed_points=np.zeros((0, 2), dtype=np.float32),
            chosen_point=np.zeros((2,), dtype=np.float32),
            seed_frame_idx=0,
            seed_box=(0, 0, 0, 0)
        )


@dataclass
class PipelineResult:
    """Complete results from the gripper pipeline."""
    segmentation: SegmentationResult
    state_info: StateInfo
    streaks: List[GripperStreak]
    tracking_results: List[TrackingResult]  # One per streak

    # Output file paths
    zarr_path: Optional[str] = None
    visualization_path: Optional[str] = None
    json_path: Optional[str] = None
    closed_frames_path: Optional[str] = None


@dataclass
class GripperStateData:
    """
    Pre-computed gripper state data for use without SAM2.

    This can be saved/loaded to skip SAM2 processing when only
    TAPNet tracking is needed.
    """
    num_frames: int
    openness_values: List[float]
    state_info: StateInfo
    video_segments: Dict[int, Dict[int, np.ndarray]]
    config: dict = field(default_factory=dict)
    video_path: Optional[str] = None

    def to_dict(self) -> dict:
        """Convert to dictionary for pickling."""
        return {
            'num_frames': self.num_frames,
            'openness_values': self.openness_values,
            'state_info': self.state_info.to_dict(),
            'video_segments': self.video_segments,
            'config': self.config,
            'video_path': self.video_path
        }

    @classmethod
    def from_dict(cls, data: dict) -> "GripperStateData":
        """Create from dictionary (for unpickling)."""
        return cls(
            num_frames=data['num_frames'],
            openness_values=data['openness_values'],
            state_info=StateInfo.from_dict(data['state_info']),
            video_segments=data['video_segments'],
            config=data.get('config', {}),
            video_path=data.get('video_path')
        )


class MaskTrackingResult:
    """Result of mask-based tracking for a single streak."""

    def __init__(
        self,
        masks: Dict[int, np.ndarray],  # frame_idx -> binary mask (H, W)
        prompt_frame_idx: int,
        prompt_point: Tuple[float, float],
        streak: "GripperStreak",
    ):
        self.masks = masks
        self.prompt_frame_idx = prompt_frame_idx
        self.prompt_point = prompt_point
        self.streak = streak

    @property
    def num_frames(self) -> int:
        return len(self.masks)

    @classmethod
    def empty(cls, streak: "GripperStreak") -> "MaskTrackingResult":
        return cls(
            masks={},
            prompt_frame_idx=streak.first_closed_idx,
            prompt_point=(0, 0),
            streak=streak,
        )


@dataclass
class TrackingResults:
    """Combined results from all tracking methods for a video."""
    tapnet_results: List[TrackingResult] = field(default_factory=list)
    cotracker_results: List[TrackingResult] = field(default_factory=list)
    mask_results: List["MaskTrackingResult"] = field(default_factory=list)
