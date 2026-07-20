"""
State detection stage for the pipeline.

Detects gripper states from openness values and creates streaks.
"""

from typing import Optional

from ..config import StateDetectionConfig
from ..state_detector import StateDetector
from .base import AbstractPipelineStage, PipelineContext


class StateDetectionStage(AbstractPipelineStage):
    """
    Detects gripper states and creates streaks.

    Uses velocity-based state machine to classify frames:
    - open: gripper is stationary and open
    - closing: gripper is actively closing
    - closed: gripper stopped after closing
    - opening: gripper is actively opening

    Creates GripperStreak objects from closed segments.
    """

    def __init__(self, config: Optional[StateDetectionConfig] = None):
        """
        Initialize the state detection stage.

        Args:
            config: State detection configuration.
        """
        self.config = config or StateDetectionConfig()
        self.detector = StateDetector(self.config)

    @property
    def name(self) -> str:
        return "State Detection"

    def run(self, context: PipelineContext) -> PipelineContext:
        """
        Detect gripper states and create streaks.

        Args:
            context: Pipeline context with segmentation results.

        Returns:
            Updated context with state_info and streaks.
        """
        # Use pre-computed state info if available
        if context.state_data is not None:
            print("Using pre-computed state info from state data")
            context.state_info = context.state_data.state_info
            context.streaks = self.detector.create_streaks(
                context.state_info,
                context.state_data.num_frames
            )
            print(f"Found {len(context.streaks)} streaks from state data")
            return context

        if context.segmentation is None:
            raise ValueError("Segmentation results required for state detection")

        # Detect states
        context.state_info = self.detector.detect_states(
            context.segmentation.openness_values
        )

        print(f"States detected: {len(context.state_info.closed_segments)} closed segments")

        # Create streaks
        context.streaks = self.detector.create_streaks(
            context.state_info,
            context.segmentation.num_frames
        )

        print(f"Created {len(context.streaks)} streaks:")
        for i, streak in enumerate(context.streaks):
            print(f"  Streak {i+1}: frames {streak.start_idx}-{streak.end_idx}, "
                  f"closed at {streak.first_closed_idx}-{streak.last_closed_idx}")

        return context
