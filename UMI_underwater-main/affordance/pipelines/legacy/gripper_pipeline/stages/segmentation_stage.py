"""
Segmentation stage for the pipeline.

Runs SAM2 segmentation on the bottom camera video to extract
gripper indicator masks and openness values.
"""

from typing import Optional

from ..config import IndicatorConfig, SAM2Config
from ..models import SegmentationResult
from ..servers import SAM2InferenceServer
from .base import AbstractPipelineStage, PipelineContext


class SegmentationStage(AbstractPipelineStage):
    """
    Runs SAM2 segmentation on the bottom camera video.

    Extracts:
    - Indicator masks for each frame
    - Openness values (0=closed, 1=open)

    If context.state_data is provided, this stage is skipped
    and the pre-computed segmentation is used instead.
    """

    def __init__(
        self,
        indicator_config: Optional[IndicatorConfig] = None,
        sam2_config: Optional[SAM2Config] = None,
        device: Optional[str] = None,
    ):
        """
        Initialize the segmentation stage.

        Args:
            indicator_config: Configuration for indicator bounding box.
            sam2_config: Configuration for SAM2 model.
            device: Device to run on.
        """
        self.indicator_config = indicator_config or IndicatorConfig()
        self.sam2_config = sam2_config or SAM2Config()
        self.device = device

    @property
    def name(self) -> str:
        return "SAM2 Segmentation"

    def run(self, context: PipelineContext) -> PipelineContext:
        """
        Run SAM2 segmentation.

        Args:
            context: Pipeline context with bottom_video_path.

        Returns:
            Updated context with segmentation results.
        """
        # Skip if we have pre-computed state data
        if context.state_data is not None:
            print("Using pre-computed segmentation from state data")
            context.segmentation = SegmentationResult(
                video_segments=context.state_data.video_segments,
                openness_values=context.state_data.openness_values,
                num_frames=context.state_data.num_frames,
            )
            return context

        if not context.bottom_video_path:
            raise ValueError("bottom_video_path is required for segmentation")

        # Create and run server
        server = SAM2InferenceServer(
            indicator_config=self.indicator_config,
            sam2_config=self.sam2_config,
            device=self.device,
        )

        try:
            print(f"Processing: {context.bottom_video_path}")
            context.segmentation = server(context.bottom_video_path)
            print(f"Extracted {context.segmentation.num_frames} frames")
        finally:
            server.unload()

        return context
