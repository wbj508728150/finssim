"""
Configuration constants for the gripper segmentation pipeline.

All calibration values, thresholds, and default parameters are defined here
for easy modification and consistency across the codebase.
"""

from dataclasses import dataclass, field
from typing import Tuple, Optional
import os


@dataclass
class IndicatorConfig:
    """Configuration for the gripper indicator tracking (bottom camera - qysea_camera)."""

    # Bounding box for SAM2 prompt (x_min, y_min, x_max, y_max)
    # This box should tightly contain the indicator piece
    # DEFAULT VALUES ARE FOR QYSEA_CAMERA 864x480 RESOLUTION (bottom camera)
    box: Tuple[int, int, int, int] = (415, 365, 445, 425)

    # Calibrated Y positions for the TOP of the indicator
    # These define the range of vertical movement
    # DEFAULT VALUES ARE FOR QYSEA_CAMERA 864x480 RESOLUTION (bottom camera)
    closed_y: int = 410  # Y position when gripper is fully closed (indicator DOWN)
    open_y: int = 365    # Y position when gripper is fully open (indicator UP)
    
    # Reference resolution for the default values (qysea_camera original MP4 resolution)
    reference_width: int = 864
    reference_height: int = 480

    @property
    def y_range(self) -> int:
        """Vertical range of indicator movement in pixels."""
        return self.closed_y - self.open_y
    
    def scale_to_resolution(self, target_width: int, target_height: int) -> "IndicatorConfig":
        """
        Create a scaled version of this config for a different resolution.
        
        Args:
            target_width: Target frame width.
            target_height: Target frame height.
            
        Returns:
            New IndicatorConfig with scaled coordinates.
        """
        scale_x = target_width / self.reference_width
        scale_y = target_height / self.reference_height
        
        x_min, y_min, x_max, y_max = self.box
        scaled_box = (
            int(round(x_min * scale_x)),
            int(round(y_min * scale_y)),
            int(round(x_max * scale_x)),
            int(round(y_max * scale_y)),
        )
        
        return IndicatorConfig(
            box=scaled_box,
            closed_y=int(round(self.closed_y * scale_y)),
            open_y=int(round(self.open_y * scale_y)),
            reference_width=target_width,
            reference_height=target_height,
        )


@dataclass
class SeedBoxConfig:
    """Configuration for TAPNet point seeding (top camera - camera)."""

    # Center X of the seed box (between gripper fingertips)
    # DEFAULT VALUES ARE FOR TOP CAMERA 640x480 RESOLUTION
    center_x: int = 331

    # Width of seed box when gripper is fully open
    open_width: int = 100

    # Width of seed box when gripper is fully closed
    closed_width: int = 0

    # Y range for seed box (vertical extent)
    # changed for underwater dataset (need to doublecheck for onland)
    y_top: int = 415
    y_bottom: int = 430
    
    # Reference resolution for the default values (top camera original MP4 resolution)
    reference_width: int = 640
    reference_height: int = 480

    @property
    def height(self) -> int:
        """Height of the seed box."""
        return self.y_bottom - self.y_top
    
    def scale_to_resolution(self, target_width: int, target_height: int) -> "SeedBoxConfig":
        """
        Create a scaled version of this config for a different resolution.
        
        Args:
            target_width: Target frame width.
            target_height: Target frame height.
            
        Returns:
            New SeedBoxConfig with scaled coordinates.
        """
        scale_x = target_width / self.reference_width
        scale_y = target_height / self.reference_height
        
        return SeedBoxConfig(
            center_x=int(round(self.center_x * scale_x)),
            open_width=int(round(self.open_width * scale_x)),
            closed_width=int(round(self.closed_width * scale_x)),
            y_top=int(round(self.y_top * scale_y)),
            y_bottom=int(round(self.y_bottom * scale_y)),
            reference_width=target_width,
            reference_height=target_height,
        )


@dataclass
class StateDetectionConfig:
    """Configuration for gripper state detection."""

    # Sliding window size for velocity calculation (must be odd)
    window_size: int = 15

    # Velocity thresholds
    velocity_threshold: float = 0.005      # Below this = stopped
    closing_velocity: float = -0.003       # Below this = closing
    opening_velocity: float = 0.003        # Above this = opening

    # Openness threshold for closed state
    closed_openness_threshold: float = 0.85

    # Minimum frames a state must persist
    min_state_duration: int = 2

    # Smoothing window for openness values
    smoothing_window: int = 11


@dataclass
class TAPNetConfig:
    """Configuration for TAPNet tracking."""

    # Model checkpoint path
    checkpoint_path: str = "CHECKPOINTS/bootstapnext_ckpt.npz"

    # Input image size for the model
    image_size: Tuple[int, int] = (256, 256)

    # Chunk processing parameters
    chunk_size: int = 170
    overlap: int = 5

    # Number of seed points for tracking
    num_seed_points: int = 50

    # Frames before grasp to seed points
    seed_frames_before_grasp: int = 15


@dataclass
class SAM2Config:
    """Configuration for SAM2 segmentation."""

    # HuggingFace model ID
    model_id: str = "facebook/sam2.1-hiera-large"


@dataclass
class CoTrackerConfig:
    """Configuration for CoTracker3 point tracking."""

    # Mode: "online" for streaming (better for long videos), "offline" for full video (better quality)
    # Recommendation: Use "offline" when video < 300 frames, "online" for longer videos
    mode: str = "offline"

    # Frames before grasp to seed points
    # Higher values = more context for establishing track before backward propagation
    # Note: The object must be clearly visible at this frame for tracking to work well
    seed_frames_before_grasp: int = 5

    # Number of seed points for tracking
    num_seed_points: int = 50

    # Maximum frames per chunk for memory efficiency (longer videos are processed in chunks)
    # IMPORTANT: Set this high enough to avoid chunking if possible
    # Chunking can cause tracking drift due to re-seeding
    # For 640x480 videos, 300+ frames should fit in 24GB GPU
    # For 112x112 heatmaps, can handle much more (1000+ frames)
    max_chunk_frames: int = 30
    


@dataclass
class PipelineConfig:
    """Complete pipeline configuration."""

    indicator: IndicatorConfig = field(default_factory=IndicatorConfig)
    seed_box: SeedBoxConfig = field(default_factory=SeedBoxConfig)
    state_detection: StateDetectionConfig = field(default_factory=StateDetectionConfig)
    tapnet: TAPNetConfig = field(default_factory=TAPNetConfig)
    sam2: SAM2Config = field(default_factory=SAM2Config)
    cotracker: CoTrackerConfig = field(default_factory=CoTrackerConfig)

    # Device configuration
    device: Optional[str] = None  # None = auto-detect (cuda if available)
    
    def scale_to_resolution(self, target_width: int, target_height: int) -> "PipelineConfig":
        """
        Create a scaled version of this config for a different resolution.
        
        Args:
            target_width: Target frame width.
            target_height: Target frame height.
            
        Returns:
            New PipelineConfig with scaled coordinates.
        """
        return PipelineConfig(
            indicator=self.indicator.scale_to_resolution(target_width, target_height),
            seed_box=self.seed_box.scale_to_resolution(target_width, target_height),
            state_detection=self.state_detection,
            tapnet=self.tapnet,
            sam2=self.sam2,
            cotracker=self.cotracker,
            device=self.device,
        )

    def __post_init__(self):
        """Set device if not specified."""
        if self.device is None:
            import torch
            self.device = "cuda" if torch.cuda.is_available() else "cpu"

    @classmethod
    def from_dict(cls, config_dict: dict) -> "PipelineConfig":
        """Create config from dictionary."""
        indicator = IndicatorConfig(**config_dict.get("indicator", {}))
        seed_box = SeedBoxConfig(**config_dict.get("seed_box", {}))
        state_detection = StateDetectionConfig(**config_dict.get("state_detection", {}))
        tapnet = TAPNetConfig(**config_dict.get("tapnet", {}))
        sam2 = SAM2Config(**config_dict.get("sam2", {}))
        cotracker = CoTrackerConfig(**config_dict.get("cotracker", {}))
        device = config_dict.get("device")

        return cls(
            indicator=indicator,
            seed_box=seed_box,
            state_detection=state_detection,
            tapnet=tapnet,
            sam2=sam2,
            cotracker=cotracker,
            device=device
        )

    def to_dict(self) -> dict:
        """Convert config to dictionary."""
        from dataclasses import asdict
        return {
            "indicator": asdict(self.indicator),
            "seed_box": asdict(self.seed_box),
            "state_detection": asdict(self.state_detection),
            "tapnet": asdict(self.tapnet),
            "sam2": asdict(self.sam2),
            "cotracker": asdict(self.cotracker),
            "device": self.device
        }


# Default configuration instance
DEFAULT_CONFIG = PipelineConfig()
