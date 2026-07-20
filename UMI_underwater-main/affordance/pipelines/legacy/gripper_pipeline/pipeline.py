"""
Main pipeline orchestrator for gripper segmentation and tracking.

This module provides two ways to use the pipeline:

1. GripperPipeline class (high-level API):
   - Simple interface for common workflows
   - Manages model loading/unloading automatically
   - Supports dual-camera, state-only, and pre-computed state workflows

2. Stage-based pipeline (modular API):
   - Compose custom pipelines from stages
   - Fine-grained control over processing
   - Easy to extend with new stages

Example (high-level API):
    pipeline = GripperPipeline()
    result = pipeline.process_dual_camera(
        bottom_camera_path="bottom.mp4",
        top_camera_path="top.mp4",
    )

Example (modular API):
    from gripper_pipeline.stages import (
        Pipeline, PipelineContext,
        SegmentationStage, StateDetectionStage, TrackingStage
    )
    from gripper_pipeline.streak_processors import PickPointTracker, PickMaskTracker

    # Option 1: Use the stage-based pipeline
    pipeline = Pipeline([
        SegmentationStage(indicator_config),
        StateDetectionStage(state_config),
        TrackingStage(tapnet_config),
    ])

    context = PipelineContext(
        bottom_video_path="bottom.mp4",
        top_video_path="top.mp4",
        output_dir="output/",
    )
    result = pipeline.run(context)

    # Option 2: Use streak processors directly
    with PickPointTracker(tapnet_config) as tracker:
        for streak in streaks:
            result = tracker.process(streak, video, segmentation)
"""

import os
import gc
from pathlib import Path
from typing import Optional, List

import torch

from .config import PipelineConfig
from .models import (
    GripperStreak,
    StateInfo,
    SegmentationResult,
    TrackingResult,
    PipelineResult,
    GripperStateData,
    TrackingResults,
)
from .servers import SAM2InferenceServer
from .state_detector import StateDetector
from .point_seeder import PointSeeder
from .tracking_orchestrator import TrackingOrchestrator
from .outputs import ZarrWriter, JsonWriter, VisualizationWriter

# Import the new modular components for users who want them
from .stages import Pipeline as ModularPipeline
from .stages import PipelineContext
from .streak_processors import (
    AbstractStreakProcessor,
    StreakProcessorResult,
    PickPointTracker,
    PickMaskTracker,
    PlacePointTracker,
)


class GripperPipeline:
    """
    Main pipeline for gripper segmentation and point tracking.

    Orchestrates the complete workflow:
    1. SAM2 segmentation of gripper indicator (bottom camera)
    2. State detection from openness values
    3. Point seeding based on indicator position
    4. TAPNet/CoTracker/SAM2 tracking for pick supervision (top camera)

    Supports both single-camera and dual-camera workflows.
    """

    def __init__(self, config: PipelineConfig = None):
        """
        Initialize the pipeline.

        Args:
            config: Pipeline configuration. Uses defaults if None.
        """
        self.config = config or PipelineConfig()

        # Initialize components
        self.sam2_server = SAM2InferenceServer(
            indicator_config=self.config.indicator,
            sam2_config=self.config.sam2,
            device=self.config.device,
        )
        self.state_detector = StateDetector(self.config.state_detection)
        self.point_seeder = PointSeeder(
            seed_box_config=self.config.seed_box,
            indicator_config=self.config.indicator,
        )
        self.tracking_orchestrator = TrackingOrchestrator(
            config=self.config,
            point_seeder=self.point_seeder,
        )

    def extract_gripper_state(
        self,
        video_path: str,
        output_dir: Optional[str] = None,
        save_pickle: bool = True,
    ) -> GripperStateData:
        """
        Run only SAM2 segmentation and state detection (no TAPNet tracking).

        Use this to:
        - Pre-compute gripper state for later use with process_with_state_data()
        - Analyze gripper behavior without running tracking
        - Debug state detection issues

        Args:
            video_path: Path to video (typically bottom camera).
            output_dir: Output directory for state files.
            save_pickle: Whether to save state data as pickle file.

        Returns:
            GripperStateData that can be used with process_with_state_data().
        """
        video_path = os.path.abspath(video_path)
        video_name = Path(video_path).stem

        if output_dir is None:
            output_dir = os.path.dirname(video_path)
        os.makedirs(output_dir, exist_ok=True)

        print(f"\n{'='*60}")
        print(f"Extracting gripper state from: {Path(video_path).name}")
        print(f"{'='*60}")

        # Step 1: SAM2 segmentation
        print("\n[Step 1] Running SAM2 segmentation...")
        segmentation = self.sam2_server(video_path)

        # Step 2: State detection
        print("\n[Step 2] Detecting gripper states...")
        state_info = self.state_detector.detect_states(segmentation.openness_values)

        print(f"Found {len(state_info.closed_segments)} closed segments:")
        for i, (start, end) in enumerate(state_info.closed_segments):
            print(f"  Segment {i+1}: frames {start}-{end} ({end - start + 1} frames)")

        # Create state data object
        state_data = GripperStateData(
            num_frames=segmentation.num_frames,
            openness_values=segmentation.openness_values,
            state_info=state_info,
            video_segments=segmentation.video_segments,
            config={
                'indicator_closed_y': self.config.indicator.closed_y,
                'indicator_open_y': self.config.indicator.open_y,
                'indicator_box': self.config.indicator.box,
            },
            video_path=video_path,
        )

        # Save state files
        json_path, closed_frames_path = self._save_state_files(
            output_dir, segmentation.openness_values, state_info
        )
        print(f"\nSaved openness data to: {os.path.abspath(json_path)}")
        print(f"Saved closed frames to: {os.path.abspath(closed_frames_path)}")

        # Save pickle for later use
        if save_pickle:
            import pickle
            pickle_path = os.path.join(output_dir, f"{video_name}_gripper_state.pkl")
            with open(pickle_path, 'wb') as f:
                pickle.dump(state_data.to_dict(), f)
            print(f"Saved gripper state to: {os.path.abspath(pickle_path)}")

        # Unload SAM2 to free memory
        self.sam2_server.unload()

        return state_data

    def process_dual_camera(
        self,
        bottom_camera_path: str,
        top_camera_path: str,
        output_dir: Optional[str] = None,
        generate_visualization: bool = True,
        use_point_tracking: bool = True,
        use_cotracker_tracking: bool = False,
        use_mask_tracking: bool = False,
    ) -> PipelineResult:
        """
        Process dual camera videos through the full pipeline.

        - Bottom camera: SAM2 indicator segmentation and state detection
        - Top camera: Tracking (point and/or mask based)

        Tracking methods (NOT mutually exclusive):
        - Point tracking (TAPNet): Tracks a single point through time -> 'tapnet' array
        - CoTracker tracking: Alternative point tracker using CoTracker3 -> 'cotracker' array
        - Mask tracking (SAM2): Tracks full object mask through time -> 'sam' array

        Args:
            bottom_camera_path: Path to bottom camera video.
            top_camera_path: Path to top camera video.
            output_dir: Output directory. Defaults to bottom camera location.
            generate_visualization: Whether to create visualization video.
            use_point_tracking: Run TAPNet point tracking (outputs to 'tapnet' array).
            use_cotracker_tracking: Run CoTracker3 point tracking (outputs to 'cotracker' array).
            use_mask_tracking: Run SAM2 mask tracking (outputs to 'sam' array).

        Returns:
            PipelineResult with all outputs.
        """
        bottom_camera_path = os.path.abspath(bottom_camera_path)
        top_camera_path = os.path.abspath(top_camera_path)

        if output_dir is None:
            output_dir = os.path.dirname(bottom_camera_path)
        os.makedirs(output_dir, exist_ok=True)

        # Build tracking mode description
        tracking_modes = []
        if use_point_tracking:
            tracking_modes.append("TAPNet")
        if use_cotracker_tracking:
            tracking_modes.append("CoTracker3")
        if use_mask_tracking:
            tracking_modes.append("SAM2 mask")
        tracking_desc = " + ".join(tracking_modes)

        print(f"\n{'='*60}")
        print(f"Processing dual camera videos:")
        print(f"  Bottom: {Path(bottom_camera_path).name}")
        print(f"  Top: {Path(top_camera_path).name}")
        print(f"  Tracking: {tracking_desc}")
        print(f"{'='*60}")

        # Step 1: SAM2 segmentation on bottom camera
        print("\n[Step 1] Running SAM2 segmentation...")
        segmentation = self.sam2_server(bottom_camera_path)

        # Step 2: Detect gripper states
        print("\n[Step 2] Detecting gripper states...")
        state_info = self.state_detector.detect_states(segmentation.openness_values)
        print(f"Found {len(state_info.closed_segments)} closed segments")

        # Step 3: Create streaks
        streaks = self.state_detector.create_streaks(state_info, segmentation.num_frames)
        print(f"[Step 3] Created {len(streaks)} streaks")

        if len(streaks) == 0:
            print("No closed segments found, skipping tracking")
            return self._create_empty_result(segmentation, state_info, output_dir)

        # Step 4: Free SAM2 for indicator segmentation
        print("\n[Step 4] Unloading indicator SAM2...")
        self.sam2_server.unload()
        gc.collect()
        torch.cuda.empty_cache()

        # Step 5: Run tracking methods using orchestrator
        print("\n[Step 5] Running tracking...")
        tracking_results = self.tracking_orchestrator.run_all_tracking(
            top_camera_path, segmentation, streaks,
            use_tapnet=use_point_tracking,
            use_cotracker=use_cotracker_tracking,
            use_sam=use_mask_tracking,
        )

        # Step 6: Save outputs using writers
        return self._save_and_return_results(
            output_dir, top_camera_path, segmentation, state_info, streaks,
            tracking_results, use_point_tracking, use_cotracker_tracking,
            use_mask_tracking, generate_visualization
        )

    def process_with_state_data(
        self,
        state_data: GripperStateData,
        top_camera_path: str,
        output_dir: Optional[str] = None,
        generate_visualization: bool = True,
    ) -> PipelineResult:
        """
        Process using pre-computed gripper state data with TAPNet tracking.

        Skips SAM2 processing entirely. For more control over tracking methods,
        use process_with_tracking() instead.

        Args:
            state_data: Pre-computed gripper state data.
            top_camera_path: Path to top camera video.
            output_dir: Output directory.
            generate_visualization: Whether to create visualization.

        Returns:
            PipelineResult with tracking outputs.
        """
        return self.process_with_tracking(
            state_data=state_data,
            top_camera_path=top_camera_path,
            output_dir=output_dir,
            generate_visualization=generate_visualization,
            use_point_tracking=True,
            use_cotracker_tracking=False,
            use_mask_tracking=False,
        )

    def process_with_tracking(
        self,
        state_data: GripperStateData,
        top_camera_path: str,
        output_dir: Optional[str] = None,
        generate_visualization: bool = True,
        use_point_tracking: bool = True,
        use_cotracker_tracking: bool = False,
        use_mask_tracking: bool = False,
    ) -> PipelineResult:
        """
        Process using one or more tracking methods (NOT mutually exclusive).

        Tracking methods:
        - Point tracking (TAPNet): Tracks a single point through time -> 'tapnet' array
        - CoTracker tracking: Alternative point tracker using CoTracker3 -> 'cotracker' array
        - Mask tracking (SAM2): Tracks full object mask through time -> 'sam' array

        All can be enabled simultaneously for comparison or ensemble use.

        Args:
            state_data: Pre-computed gripper state data.
            top_camera_path: Path to top camera video.
            output_dir: Output directory.
            generate_visualization: Whether to create visualization.
            use_point_tracking: Run TAPNet point tracking (outputs to 'tapnet' array).
            use_cotracker_tracking: Run CoTracker3 point tracking (outputs to 'cotracker' array).
            use_mask_tracking: Run SAM2 mask tracking (outputs to 'sam' array).

        Returns:
            PipelineResult with tracking outputs.
        """
        if output_dir is None:
            output_dir = os.path.dirname(os.path.abspath(top_camera_path))
        os.makedirs(output_dir, exist_ok=True)

        # Build tracking mode description
        tracking_modes = []
        if use_point_tracking:
            tracking_modes.append("TAPNet")
        if use_cotracker_tracking:
            tracking_modes.append("CoTracker3")
        if use_mask_tracking:
            tracking_modes.append("SAM2 mask")
        tracking_desc = " + ".join(tracking_modes)

        print(f"\n{'='*60}")
        print(f"Processing with tracking: {tracking_desc}")
        print(f"  Top camera: {Path(top_camera_path).name}")
        print(f"{'='*60}")

        # Create segmentation result from state data
        segmentation = SegmentationResult(
            video_segments=state_data.video_segments,
            openness_values=state_data.openness_values,
            num_frames=state_data.num_frames,
        )

        # Create streaks
        streaks = self.state_detector.create_streaks(
            state_data.state_info, state_data.num_frames
        )
        print(f"Created {len(streaks)} streaks")

        if len(streaks) == 0:
            return self._create_empty_result(segmentation, state_data.state_info, output_dir)

        # Run tracking with all enabled methods using orchestrator
        tracking_results = self.tracking_orchestrator.run_all_tracking(
            top_camera_path, segmentation, streaks,
            use_tapnet=use_point_tracking,
            use_cotracker=use_cotracker_tracking,
            use_sam=use_mask_tracking,
        )

        # Save outputs using writers
        return self._save_and_return_results(
            output_dir, top_camera_path, segmentation, state_data.state_info, streaks,
            tracking_results, use_point_tracking, use_cotracker_tracking,
            use_mask_tracking, generate_visualization
        )

    def process_with_mask_tracking(
        self,
        state_data: GripperStateData,
        top_camera_path: str,
        output_dir: Optional[str] = None,
        generate_visualization: bool = True,
    ) -> PipelineResult:
        """
        Process using mask-based tracking instead of point tracking.

        DEPRECATED: Use process_with_tracking(use_mask_tracking=True) instead.

        Args:
            state_data: Pre-computed gripper state data.
            top_camera_path: Path to top camera video.
            output_dir: Output directory.
            generate_visualization: Whether to create visualization.

        Returns:
            PipelineResult with mask-based tracking outputs.
        """
        return self.process_with_tracking(
            state_data=state_data,
            top_camera_path=top_camera_path,
            output_dir=output_dir,
            generate_visualization=generate_visualization,
            use_point_tracking=False,
            use_cotracker_tracking=False,
            use_mask_tracking=True,
        )

    def _save_and_return_results(
        self,
        output_dir: str,
        video_path: str,
        segmentation: SegmentationResult,
        state_info: StateInfo,
        streaks: List[GripperStreak],
        tracking_results: TrackingResults,
        use_point_tracking: bool,
        use_cotracker_tracking: bool,
        use_mask_tracking: bool,
        generate_visualization: bool,
    ) -> PipelineResult:
        """Save outputs using writers and return the PipelineResult."""
        video_name = Path(video_path).stem

        # Write zarr using the ZarrWriter
        zarr_writer = ZarrWriter(output_dir)
        zarr_path = zarr_writer.write_multi_tracker(
            video_path=video_path,
            streaks=streaks,
            tracking_results=tracking_results,
            use_tapnet=use_point_tracking,
            use_cotracker=use_cotracker_tracking,
            use_sam=use_mask_tracking,
        )

        # Write state files using JsonWriter
        json_writer = JsonWriter(output_dir)
        json_path = json_writer.write(segmentation.openness_values, state_info)
        closed_frames_path = json_writer.write_closed_frames(state_info.closed_frames)

        # Generate visualization
        vis_path = None
        if generate_visualization:
            vis_writer = VisualizationWriter(output_dir)
            vis_path = vis_writer.write_combined(
                video_path=video_path,
                zarr_path=zarr_path,
                state_info=state_info,
                openness_values=segmentation.openness_values,
                streaks=streaks,
                tracking_results=tracking_results,
                use_tapnet=use_point_tracking,
                use_cotracker=use_cotracker_tracking,
                use_sam=use_mask_tracking,
            )

        return PipelineResult(
            segmentation=segmentation,
            state_info=state_info,
            streaks=streaks,
            tracking_results=tracking_results.tapnet_results,
            zarr_path=zarr_path,
            visualization_path=vis_path,
            json_path=json_path,
            closed_frames_path=closed_frames_path,
        )

    def _save_state_files(
        self,
        output_dir: str,
        openness_values: List[float],
        state_info: StateInfo,
    ) -> tuple:
        """Save state detection files."""
        import json

        # Save JSON
        json_path = os.path.join(output_dir, "gripper_openness.json")
        data = {
            "openness_per_frame": openness_values,
            "num_frames": len(openness_values),
            "states": state_info.states,
            "closed_frames": state_info.closed_frames,
            "closed_segments": state_info.closed_segments,
        }
        with open(json_path, 'w') as f:
            json.dump(data, f, indent=2)

        # Save closed frames
        closed_frames_path = os.path.join(output_dir, "gripper_closed_frames.txt")
        with open(closed_frames_path, 'w') as f:
            f.write(','.join(map(str, state_info.closed_frames)))

        return json_path, closed_frames_path

    def _create_empty_result(
        self,
        segmentation: SegmentationResult,
        state_info: StateInfo,
        output_dir: str,
    ) -> PipelineResult:
        """Create empty result when no streaks found."""
        json_path, closed_frames_path = self._save_state_files(
            output_dir, segmentation.openness_values, state_info
        )
        return PipelineResult(
            segmentation=segmentation,
            state_info=state_info,
            streaks=[],
            tracking_results=[],
            json_path=json_path,
            closed_frames_path=closed_frames_path,
        )
