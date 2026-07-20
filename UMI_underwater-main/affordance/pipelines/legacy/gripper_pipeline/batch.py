"""
Batch processing for gripper segmentation pipeline.

Processes multiple videos efficiently by loading models once
and reusing them across all videos in a batch.

Supports running multiple tracking methods (point + mask) simultaneously.
"""

import os
import pickle
import json
from pathlib import Path
from typing import List, Optional, Tuple, Callable
from dataclasses import dataclass
import numpy as np
import cv2

from .config import PipelineConfig, IndicatorConfig, SeedBoxConfig
from .models import GripperStateData, TrackingResult, GripperStreak, SegmentationResult, MaskTrackingResult
from .servers import SAM2InferenceServer
from .state_detector import StateDetector
from .point_seeder import PointSeeder
from .tracking_orchestrator import TrackingOrchestrator
from .outputs import ZarrWriter, VisualizationWriter
from .zarr_adapter import ZarrEpisodeAdapter


@dataclass
class BatchResult:
    """Result from batch processing a single video."""
    video_path: str
    output_dir: str
    success: bool
    error: Optional[str] = None


def find_videos(folder: str, extensions: Tuple[str, ...] = (".mp4", ".avi", ".mov")) -> List[Path]:
    """Find all video files in a folder."""
    folder = Path(folder)
    videos = []
    for ext in extensions:
        videos.extend(folder.glob(f"*{ext}"))
        videos.extend(folder.glob(f"*{ext.upper()}"))
    return sorted(videos)


def find_pickles(folder: str) -> List[Path]:
    """Find all pickle files in a folder."""
    return sorted(Path(folder).glob("*.pkl"))


def find_json_files(folder: str) -> List[Path]:
    """Find all JSON state files in a folder."""
    return sorted(Path(folder).glob("*_openness.json"))


class BatchStateExtractor:
    """
    Batch extractor for gripper state from multiple videos.

    Loads SAM2 once and processes all videos without reloading.

    Usage:
        extractor = BatchStateExtractor()
        results = extractor.process_folder("videos/", "output/")
    """

    def __init__(self, config: PipelineConfig = None):
        """
        Initialize the batch extractor.

        Args:
            config: Pipeline configuration.
        """
        self.config = config or PipelineConfig()
        self.sam2_server = SAM2InferenceServer(
            indicator_config=self.config.indicator,
            sam2_config=self.config.sam2,
            device=self.config.device,
        )
        self.state_detector = StateDetector(self.config.state_detection)

    def process_folder(
        self,
        input_folder: str,
        output_folder: Optional[str] = None,
        on_video_complete: Optional[Callable[[str, GripperStateData], None]] = None,
    ) -> List[BatchResult]:
        """
        Process all videos in a folder.

        Args:
            input_folder: Folder containing video files.
            output_folder: Output folder for state files. If None, uses input folder.
            on_video_complete: Optional callback called after each video.

        Returns:
            List of BatchResult for each video.
        """
        input_folder = Path(input_folder)
        output_folder = Path(output_folder) if output_folder else input_folder
        output_folder.mkdir(parents=True, exist_ok=True)

        videos = find_videos(input_folder)
        if not videos:
            print(f"No videos found in {input_folder}")
            return []

        print(f"\n{'='*60}")
        print(f"BATCH STATE EXTRACTION")
        print(f"{'='*60}")
        print(f"Input folder: {input_folder}")
        print(f"Output folder: {output_folder}")
        print(f"Videos found: {len(videos)}")
        print(f"{'='*60}\n")

        # Load SAM2 once
        print("[Loading SAM2 model...]")
        self.sam2_server.load()

        results = []
        try:
            for i, video_path in enumerate(videos):
                print(f"\n[{i+1}/{len(videos)}] Processing: {video_path.name}")

                try:
                    state_data = self._process_single(video_path, output_folder)
                    results.append(BatchResult(
                        video_path=str(video_path),
                        output_dir=str(output_folder),
                        success=True,
                    ))

                    if on_video_complete:
                        on_video_complete(str(video_path), state_data)

                except Exception as e:
                    print(f"  ERROR: {e}")
                    results.append(BatchResult(
                        video_path=str(video_path),
                        output_dir=str(output_folder),
                        success=False,
                        error=str(e),
                    ))
        finally:
            # Always unload model
            print("\n[Unloading SAM2 model...]")
            self.sam2_server.unload()

        # Print summary
        self._print_summary(results)
        return results

    def _process_single(self, video_path: Path, output_folder: Path) -> GripperStateData:
        """Process a single video."""
        # Run segmentation
        segmentation = self.sam2_server.run(str(video_path))

        # Detect states
        state_info = self.state_detector.detect_states(segmentation.openness_values)
        print(f"  Found {len(state_info.closed_segments)} closed segments")

        # Create state data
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
            video_path=str(video_path),
        )

        # Save outputs
        video_name = video_path.stem

        # Save pickle
        pickle_path = output_folder / f"{video_name}_gripper_state.pkl"
        with open(pickle_path, 'wb') as f:
            pickle.dump(state_data.to_dict(), f)
        print(f"  Saved: {pickle_path.resolve()}")

        # Save JSON
        import json
        json_path = output_folder / f"{video_name}_openness.json"
        with open(json_path, 'w') as f:
            json.dump({
                'openness_per_frame': segmentation.openness_values,
                'num_frames': segmentation.num_frames,
                'closed_segments': state_info.closed_segments,
                'closed_frames': state_info.closed_frames,
            }, f, indent=2)

        return state_data

    def _print_summary(self, results: List[BatchResult]):
        """Print processing summary."""
        success = sum(1 for r in results if r.success)
        failed = len(results) - success

        print(f"\n{'='*60}")
        print(f"BATCH COMPLETE")
        print(f"{'='*60}")
        print(f"Total: {len(results)}")
        print(f"Success: {success}")
        print(f"Failed: {failed}")

        if failed > 0:
            print(f"\nFailed videos:")
            for r in results:
                if not r.success:
                    print(f"  - {Path(r.video_path).name}: {r.error}")
    
    def process_zarr_dataset(
        self,
        zarr_path: str,
        output_folder: Optional[str] = None,
        episode_range: Optional[Tuple[int, int]] = None,
        min_frames: int = 60,
        camera_key: str = "qysea_camera",
        on_episode_complete: Optional[Callable[[str, GripperStateData], None]] = None,
    ) -> List[BatchResult]:
        """
        Process all episodes in a zarr dataset.

        Args:
            zarr_path: Path to zarr dataset.
            output_folder: Output folder for state files. If None, creates 'states/' next to zarr.
            episode_range: Optional (start_idx, end_idx) tuple to process subset of episodes.
            min_frames: Minimum frames required for an episode to be processed.
            camera_key: Which camera to use for gripper state detection (default: 'qysea_camera').
            on_episode_complete: Optional callback called after each episode.

        Returns:
            List of BatchResult for each episode.
        """
        # Load zarr adapter
        adapter = ZarrEpisodeAdapter(zarr_path)
        
        # Determine output folder
        if output_folder is None:
            output_folder = Path(zarr_path).parent / "states"
        output_folder = Path(output_folder)
        output_folder.mkdir(parents=True, exist_ok=True)
        
        # Get frame shape and original resolution for the specific camera
        H, W, C = adapter.frame_shape
        orig_W, orig_H = adapter.get_original_resolution(camera_key)
        
        # Create a config with the correct original resolution for this camera
        original_config = PipelineConfig(
            indicator=IndicatorConfig(
                box=self.config.indicator.box,
                closed_y=self.config.indicator.closed_y,
                open_y=self.config.indicator.open_y,
                reference_width=orig_W,
                reference_height=orig_H,
            ),
            seed_box=self.config.seed_box,
            state_detection=self.config.state_detection,
            tapnet=self.config.tapnet,
            sam2=self.config.sam2,
            cotracker=self.config.cotracker,
            device=self.config.device,
        )
        
        # Only scale down for metadata/logging purposes
        scaled_config = original_config.scale_to_resolution(W, H)
        
        # Update server with original config (will be used directly)
        self.sam2_server.indicator_config = original_config.indicator
        self.state_detector.config = original_config.state_detection
        
        print(f"\n{'='*60}")
        print(f"BATCH STATE EXTRACTION FROM ZARR")
        print(f"{'='*60}")
        print(f"Zarr dataset: {zarr_path}")
        print(f"Output folder: {output_folder}")
        print(f"Episodes: {adapter.num_episodes}")
        print(f"Available cameras: {adapter.available_cameras}")
        print(f"Using camera: {camera_key}")
        print(f"Original resolution: {orig_W}x{orig_H}")
        print(f"Zarr resolution: {W}x{H}")
        print(f"Original indicator box: {original_config.indicator.box}")
        print(f"Scaled indicator box: {scaled_config.indicator.box}")
        print(f"Min frames filter: {min_frames}")
        
        if episode_range:
            start_idx, end_idx = episode_range
            print(f"Episode range: {start_idx} to {end_idx-1}")
        else:
            start_idx, end_idx = None, None
        print(f"{'='*60}\n")

        # Check if tracked_gripper_pct is available
        use_tracked_pct = adapter.tracked_gripper_pct is not None
        if use_tracked_pct:
            print("✓ Using tracked_gripper_pct from zarr (no SAM2 needed)")
        else:
            print("✗ tracked_gripper_pct not found, will use SAM2 detection")
            # Load SAM2 only if needed
            print("[Loading SAM2 model...]")
            self.sam2_server.load()

        results = []
        try:
            for i, (episode_idx, episode_name, frames) in enumerate(
                adapter.iter_episodes(start_idx, end_idx, min_frames, camera_key=camera_key)
            ):
                print(f"\n[Episode {episode_idx}] {episode_name}: {len(frames)} frames")

                try:
                    # Get gripper percentage if available
                    gripper_pct = adapter.get_episode_gripper_pct(episode_idx) if use_tracked_pct else None
                    
                    state_data = self._process_single_array(
                        frames, episode_name, output_folder, 
                        original_config, scaled_config,
                        current_resolution=(W, H),
                        original_resolution=(orig_W, orig_H),
                        gripper_pct=gripper_pct,
                    )
                    results.append(BatchResult(
                        video_path=f"{zarr_path}::{episode_name}",
                        output_dir=str(output_folder),
                        success=True,
                    ))

                    if on_episode_complete:
                        on_episode_complete(episode_name, state_data)

                except Exception as e:
                    print(f"  ERROR: {e}")
                    import traceback
                    traceback.print_exc()
                    results.append(BatchResult(
                        video_path=f"{zarr_path}::{episode_name}",
                        output_dir=str(output_folder),
                        success=False,
                        error=str(e),
                    ))
        finally:
            # Always unload model if it was loaded
            if not use_tracked_pct:
                print("\n[Unloading SAM2 model...]")
                self.sam2_server.unload()

        # Print summary
        self._print_summary(results)
        return results
    
    def _process_single_array(
        self, 
        frames: np.ndarray, 
        name: str,
        output_folder: Path,
        original_config: PipelineConfig,
        scaled_config: PipelineConfig,
        current_resolution: Tuple[int, int],
        original_resolution: Tuple[int, int],
        gripper_pct: Optional[np.ndarray] = None,
        force_sam2: bool = False,
    ) -> GripperStateData:
        """
        Process a single frame array (episode).
        
        Args:
            gripper_pct: Optional pre-computed gripper percentage (1.0=open, 0.0=closed).
                        If provided, uses it for openness values. If force_sam2=False, skips SAM2.
            force_sam2: If True, always run SAM2 to get video_segments even when gripper_pct is available.
        
        For zarr frames at 224x224:
        1. If gripper_pct provided and force_sam2=False: use it directly as openness values (no video_segments)
        2. If gripper_pct provided and force_sam2=True: run SAM2 for video_segments, use gripper_pct for openness
        3. Otherwise: Upscale to original resolution for SAM2 processing
        """
        current_w, current_h = current_resolution
        orig_w, orig_h = original_resolution
        
        # Determine if we need to run SAM2
        should_run_sam2 = (gripper_pct is None) or force_sam2
        
        if not should_run_sam2:
            # Use tracked_gripper_pct directly (already 1.0=open, 0.0=closed)
            print(f"  Using tracked_gripper_pct (skipping SAM2)")
            openness_values = gripper_pct.tolist()
            num_frames = len(openness_values)
            video_segments = {}  # Empty since we're not using SAM2
        else:
            # Run SAM2 detection
            needs_upscaling = (current_w != orig_w or current_h != orig_h)
            
            if needs_upscaling:
                print(f"  Upscaling frames from {current_w}x{current_h} to {orig_w}x{orig_h} for better SAM2 detection")
                print(f"  Using original bounding box: {original_config.indicator.box}")
                
                # Run segmentation with upscaling, using original config directly
                segmentation = self.sam2_server.run(
                    frames_array=frames,
                    upscale_resolution=(orig_w, orig_h),
                    downscale_masks=True,
                    original_resolution=(current_w, current_h),
                )
            else:
                # Run segmentation normally (already at original resolution)
                segmentation = self.sam2_server.run(frames_array=frames)
            
            openness_values = segmentation.openness_values
            num_frames = segmentation.num_frames
            video_segments = segmentation.video_segments

        # Detect states
        state_info = self.state_detector.detect_states(openness_values)
        print(f"  Found {len(state_info.closed_segments)} closed segments")

        # Create state data
        state_data = GripperStateData(
            num_frames=num_frames,
            openness_values=openness_values,
            state_info=state_info,
            video_segments=video_segments,
            config={
                'indicator_closed_y': scaled_config.indicator.closed_y,
                'indicator_open_y': scaled_config.indicator.open_y,
                'indicator_box': scaled_config.indicator.box,
                'frame_width': frames.shape[2],
                'frame_height': frames.shape[1],
            },
            video_path=name,
        )

        # Save outputs
        # Save pickle
        pickle_path = output_folder / f"{name}_gripper_state.pkl"
        with open(pickle_path, 'wb') as f:
            pickle.dump(state_data.to_dict(), f)
        print(f"  Saved: {pickle_path.resolve()}")

        # Save JSON
        import json
        json_path = output_folder / f"{name}_openness.json"
        with open(json_path, 'w') as f:
            json.dump({
                'openness_per_frame': openness_values,
                'num_frames': num_frames,
                'closed_segments': state_info.closed_segments,
                'closed_frames': state_info.closed_frames,
            }, f, indent=2)

        return state_data


class BatchTracker:
    """
    Batch tracker for processing multiple videos with multiple tracking methods.

    Loads models once and processes all videos without reloading.
    Supports running multiple point tracking methods (TAPNet, CoTracker3) and
    mask tracking (SAM2) simultaneously - they are NOT mutually exclusive.

    Output arrays:
        - tapnet: Shape (T, H, W, 2) - TAPNet point tracking
        - cotracker: Shape (T, H, W, 2) - CoTracker3 point tracking
        - sam: Shape (T, H, W, 1) - SAM2 mask tracking

    Usage:
        # Run all three tracking methods
        tracker = BatchTracker(use_point_tracking=True, use_cotracker_tracking=True, use_mask_tracking=True)
        results = tracker.process_folders(
            state_folder="states/",
            video_folder="top_camera/",
            output_folder="output/",
        )

        # Run only TAPNet point tracking (default)
        tracker = BatchTracker(use_point_tracking=True)

        # Run only CoTracker3 point tracking
        tracker = BatchTracker(use_point_tracking=False, use_cotracker_tracking=True)

        # Run only mask tracking
        tracker = BatchTracker(use_point_tracking=False, use_mask_tracking=True)
    """

    def __init__(
        self,
        config: PipelineConfig = None,
        use_point_tracking: bool = True,
        use_cotracker_tracking: bool = False,
        use_mask_tracking: bool = False,
        use_json_state: bool = False,
    ):
        """
        Initialize the batch tracker.

        Args:
            config: Pipeline configuration.
            use_point_tracking: Run TAPNet point tracking (outputs to 'tapnet' array).
            use_cotracker_tracking: Run CoTracker3 point tracking (outputs to 'cotracker' array).
            use_mask_tracking: Run SAM2 mask tracking (outputs to 'sam' array).
            use_json_state: Read state from JSON files instead of pickle files.
        """
        self.config = config or PipelineConfig()
        self.use_point_tracking = use_point_tracking
        self.use_cotracker_tracking = use_cotracker_tracking
        self.use_mask_tracking = use_mask_tracking
        self.use_json_state = use_json_state

        self.state_detector = StateDetector(self.config.state_detection)
        self.point_seeder = PointSeeder(
            seed_box_config=self.config.seed_box,
            indicator_config=self.config.indicator,
        )
        self.tracking_orchestrator = TrackingOrchestrator(
            config=self.config,
            point_seeder=self.point_seeder,
        )

    def process_folders(
        self,
        state_folder: str,
        video_folder: str,
        output_folder: Optional[str] = None,
        generate_visualization: bool = True,
        on_video_complete: Optional[Callable[[str, str], None]] = None,
    ) -> List[BatchResult]:
        """
        Process all state/video pairs from folders.

        Matches pickle files to videos by name:
        - video_name_gripper_state.pkl -> video_name.mp4

        Args:
            state_folder: Folder containing gripper state pickle files.
            video_folder: Folder containing top camera videos.
            output_folder: Output folder for tracking results. If None, uses video folder.
            generate_visualization: Whether to generate visualization videos.
            on_video_complete: Optional callback called after each video.

        Returns:
            List of BatchResult for each video.
        """
        state_folder = Path(state_folder)
        video_folder = Path(video_folder)
        output_folder = Path(output_folder) if output_folder else video_folder
        output_folder.mkdir(parents=True, exist_ok=True)

        # Find and match files
        pairs = self._match_files(state_folder, video_folder)
        if not pairs:
            print(f"No matching state/video pairs found")
            return []

        # Build tracking mode description
        tracking_modes = []
        if self.use_point_tracking:
            tracking_modes.append("TAPNet")
        if self.use_cotracker_tracking:
            tracking_modes.append("CoTracker3")
        if self.use_mask_tracking:
            tracking_modes.append("SAM2 mask")
        tracking_desc = " + ".join(tracking_modes)

        print(f"\n{'='*60}")
        print(f"BATCH TRACKING: {tracking_desc}")
        print(f"{'='*60}")
        print(f"State folder: {state_folder}")
        print(f"Video folder: {video_folder}")
        print(f"Output folder: {output_folder}")
        print(f"Pairs found: {len(pairs)}")
        print(f"{'='*60}\n")

        # Load models once through orchestrator
        if self.use_point_tracking:
            print("[Loading TAPNet model...]")
            _ = self.tracking_orchestrator.tapnet_server  # Lazy initialization
            self.tracking_orchestrator.tapnet_server.load()

        if self.use_cotracker_tracking:
            print("[Loading CoTracker3 model...]")
            _ = self.tracking_orchestrator.cotracker_server  # Lazy initialization
            self.tracking_orchestrator.cotracker_server.load()

        if self.use_mask_tracking:
            print("[Loading SAM2 object tracker model...]")
            _ = self.tracking_orchestrator.sam2_tracker  # Lazy initialization
            self.tracking_orchestrator.sam2_tracker.load()

        results = []
        try:
            for i, (state_path, video_path) in enumerate(pairs):
                print(f"\n[{i+1}/{len(pairs)}] Processing: {video_path.name}")

                try:
                    zarr_path = self._process_single(
                        state_path, video_path, output_folder, generate_visualization
                    )
                    results.append(BatchResult(
                        video_path=str(video_path),
                        output_dir=str(output_folder),
                        success=True,
                    ))

                    if on_video_complete:
                        on_video_complete(str(video_path), zarr_path)

                except Exception as e:
                    print(f"  ERROR: {e}")
                    import traceback
                    traceback.print_exc()
                    results.append(BatchResult(
                        video_path=str(video_path),
                        output_dir=str(output_folder),
                        success=False,
                        error=str(e),
                    ))
        finally:
            # Always unload models
            print("\n[Unloading models...]")
            self.tracking_orchestrator.unload_all()

        # Print summary
        self._print_summary(results)
        return results

    def _match_files(
        self,
        state_folder: Path,
        video_folder: Path,
    ) -> List[Tuple[Path, Path]]:
        """
        Match state files (pickle or JSON) to video files.

        Matching strategy:
        1. Try exact match (video_name_gripper_state.pkl/.json -> video_name.mp4)
        2. Try episode+timestamp match (episode_XXXX_*_TIMESTAMP_gripper_state.pkl/.json -> episode_XXXX_*_TIMESTAMP.mp4)
        """
        # Use JSON or pickle files based on flag
        if self.use_json_state:
            state_files = find_json_files(state_folder)
        else:
            state_files = find_pickles(state_folder)
        videos = find_videos(video_folder)

        # Build video lookup by stem and by episode+timestamp
        video_map = {v.stem: v for v in videos}
        video_by_episode_ts = {}
        for v in videos:
            key = self._extract_episode_timestamp(v.stem)
            if key:
                video_by_episode_ts[key] = v

        pairs = []
        for state_file in state_files:
            # Extract video name from state file name
            state_stem = state_file.stem
            if state_stem.endswith("_gripper_state"):
                video_name = state_stem[:-14]  # Remove "_gripper_state"
            elif state_stem.endswith("_openness"):
                video_name = state_stem[:-9]  # Remove "_openness"
            else:
                video_name = state_stem

            # Try exact match first
            if video_name in video_map:
                pairs.append((state_file, video_map[video_name]))
                continue

            # Try episode+timestamp match
            key = self._extract_episode_timestamp(video_name)
            if key and key in video_by_episode_ts:
                pairs.append((pkl, video_by_episode_ts[key]))
                continue

            print(f"Warning: No matching video for {pkl.name}")

        return pairs

    def _extract_episode_timestamp(self, name: str) -> Optional[str]:
        """
        Extract episode number and timestamp from filename.

        Handles formats like:
        - episode_0001_qysea_raw_1761878904
        - episode_0001_camera0_raw_1761878904

        Returns: "episode_0001_1761878904" or None
        """
        import re
        # Match: episode_XXXX_<anything>_<timestamp>
        match = re.match(r'(episode_\d+)_.*?_(\d{10})$', name)
        if match:
            return f"{match.group(1)}_{match.group(2)}"
        return None

    def _process_single(
        self,
        state_path: Path,
        video_path: Path,
        output_folder: Path,
        generate_visualization: bool,
    ) -> str:
        """Process a single state/video pair with all enabled tracking methods."""
        # Load state data
        if self.use_json_state:
            with open(state_path, 'r') as f:
                state_dict = json.load(f)
            # Convert JSON format to expected dict format
            # JSON has: openness_per_frame, num_frames, closed_segments, closed_frames
            # We need to create a minimal state_info with required fields
            state_dict = {
                'num_frames': state_dict['num_frames'],
                'openness_values': state_dict['openness_per_frame'],
                'state_info': {
                    'states': ['unknown'] * state_dict['num_frames'],  # Placeholder states
                    'velocities': [0.0] * state_dict['num_frames'],     # Placeholder velocities
                    'closed_segments': state_dict.get('closed_segments', []),
                    'closed_frames': state_dict.get('closed_frames', []),
                    'state_changes': []  # Empty state changes
                },
                'video_segments': {},  # No masks in JSON
                'config': {},
                'video_path': None
            }
        else:
            with open(state_path, 'rb') as f:
                state_dict = pickle.load(f)
        state_data = GripperStateData.from_dict(state_dict)

        # Create streaks
        streaks = self.state_detector.create_streaks(
            state_data.state_info, state_data.num_frames
        )
        print(f"  Streaks: {len(streaks)}")

        if not streaks:
            print(f"  No streaks found, skipping")
            return None

        # Create segmentation result from state data
        segmentation = SegmentationResult(
            video_segments=state_data.video_segments,
            openness_values=state_data.openness_values,
            num_frames=state_data.num_frames,
        )

        # Run tracking using orchestrator (models are already loaded)
        tracking_results = self.tracking_orchestrator.run_all_tracking(
            str(video_path), segmentation, streaks,
            use_tapnet=self.use_point_tracking,
            use_cotracker=self.use_cotracker_tracking,
            use_sam=self.use_mask_tracking,
            keep_models_loaded=True,  # Models are pre-loaded in batch mode
        )

        # Write zarr using ZarrWriter
        video_name = video_path.stem
        zarr_writer = ZarrWriter(str(output_folder))
        zarr_path = zarr_writer.write_multi_tracker(
            video_path=str(video_path),
            streaks=streaks,
            tracking_results=tracking_results,
            use_tapnet=self.use_point_tracking,
            use_cotracker=self.use_cotracker_tracking,
            use_sam=self.use_mask_tracking,
            name=f"{video_name}_keypoint.zarr",
        )

        # Generate visualization using VisualizationWriter
        if generate_visualization:
            vis_writer = VisualizationWriter(str(output_folder))
            vis_path = vis_writer.write_combined(
                video_path=str(video_path),
                zarr_path=zarr_path,
                state_info=state_data.state_info,
                openness_values=state_data.openness_values,
                streaks=streaks,
                tracking_results=tracking_results,
                use_tapnet=self.use_point_tracking,
                use_cotracker=self.use_cotracker_tracking,
                use_sam=self.use_mask_tracking,
                name=f"{video_name}_tracking_vis.mp4",
            )
            print(f"  Saved: {vis_path}")

        return zarr_path

    def _print_summary(self, results: List[BatchResult]):
        """Print processing summary."""
        success = sum(1 for r in results if r.success)
        failed = len(results) - success

        print(f"\n{'='*60}")
        print(f"BATCH COMPLETE")
        print(f"{'='*60}")
        print(f"Total: {len(results)}")
        print(f"Success: {success}")
        print(f"Failed: {failed}")

        if failed > 0:
            print(f"\nFailed videos:")
            for r in results:
                if not r.success:
                    print(f"  - {Path(r.video_path).name}: {r.error}")    
    def process_zarr_tracking(
        self,
        zarr_path: str,
        state_folder: str,
        output_folder: Optional[str] = None,
        episode_range: Optional[Tuple[int, int]] = None,
        min_frames: int = 60,
        camera_key: str = "camera",
        generate_visualization: bool = True,
        on_episode_complete: Optional[Callable[[str, str], None]] = None,
    ) -> List[BatchResult]:
        """
        Process tracking for all episodes in a zarr dataset.

        Args:
            zarr_path: Path to zarr dataset with camera data.
            state_folder: Folder containing gripper state pickle files.
            output_folder: Output folder for tracking results. If None, creates 'output/' next to zarr.
            episode_range: Optional (start_idx, end_idx) tuple to process subset of episodes.
            min_frames: Minimum frames required for an episode.
            camera_key: Which camera to use for object tracking (default: 'camera').
            generate_visualization: Whether to generate visualization videos.
            on_episode_complete: Optional callback called after each episode.

        Returns:
            List of BatchResult for each episode.
        """
        # Load zarr adapter
        adapter = ZarrEpisodeAdapter(zarr_path)
        state_folder = Path(state_folder)
        
        # Determine output folder
        if output_folder is None:
            output_folder = Path(zarr_path).parent / "output"
        output_folder = Path(output_folder)
        output_folder.mkdir(parents=True, exist_ok=True)
        
        # Get frame shape and original resolution for the specific camera
        H, W, C = adapter.get_frame_shape(camera_key)
        orig_W, orig_H = adapter.get_original_resolution(camera_key)
        
        # Create a config with the correct original resolution for this camera
        # Then scale it to the zarr resolution (224x224)
        camera_config = PipelineConfig(
            indicator=self.config.indicator,  # Keep indicator config as-is (for bottom camera)
            seed_box=SeedBoxConfig(
                center_x=self.config.seed_box.center_x,
                open_width=self.config.seed_box.open_width,
                closed_width=self.config.seed_box.closed_width,
                y_top=self.config.seed_box.y_top,
                y_bottom=self.config.seed_box.y_bottom,
                reference_width=orig_W,
                reference_height=orig_H,
            ),
            state_detection=self.config.state_detection,
            tapnet=self.config.tapnet,
            sam2=self.config.sam2,
            cotracker=self.config.cotracker,
            device=self.config.device,
        )
        scaled_config = camera_config.scale_to_resolution(W, H)
        
        # Update components with scaled config
        self.point_seeder.seed_box = scaled_config.seed_box
        self.point_seeder.indicator = scaled_config.indicator
        self.state_detector.config = scaled_config.state_detection
        
        # Build tracking mode description
        tracking_modes = []
        if self.use_point_tracking:
            tracking_modes.append("TAPNet")
        if self.use_cotracker_tracking:
            tracking_modes.append("CoTracker3")
        if self.use_mask_tracking:
            tracking_modes.append("SAM2 mask")
        tracking_desc = " + ".join(tracking_modes)

        print(f"\n{'='*60}")
        print(f"BATCH TRACKING FROM ZARR: {tracking_desc}")
        print(f"{'='*60}")
        print(f"Zarr dataset: {zarr_path}")
        print(f"State folder: {state_folder}")
        print(f"Output folder: {output_folder}")
        print(f"Episodes: {adapter.num_episodes}")
        print(f"Available cameras: {adapter.available_cameras}")
        print(f"Using camera: {camera_key}")
        print(f"Original resolution: {orig_W}x{orig_H}")
        print(f"Zarr resolution: {W}x{H}")
        print(f"Scaled seed box: center_x={scaled_config.seed_box.center_x}, y_top={scaled_config.seed_box.y_top}")
        print(f"Min frames filter: {min_frames}")
        
        if episode_range:
            start_idx, end_idx = episode_range
            print(f"Episode range: {start_idx} to {end_idx-1}")
        else:
            start_idx, end_idx = None, None
        print(f"{'='*60}\n")

        # Load models once through orchestrator
        if self.use_point_tracking:
            print("[Loading TAPNet model...]")
            _ = self.tracking_orchestrator.tapnet_server
            self.tracking_orchestrator.tapnet_server.load()

        if self.use_cotracker_tracking:
            print("[Loading CoTracker3 model...]")
            _ = self.tracking_orchestrator.cotracker_server
            self.tracking_orchestrator.cotracker_server.load()

        if self.use_mask_tracking:
            print("[Loading SAM2 object tracker model...]")
            _ = self.tracking_orchestrator.sam2_tracker
            self.tracking_orchestrator.sam2_tracker.load()

        results = []
        try:
            for i, (episode_idx, episode_name, frames) in enumerate(
                adapter.iter_episodes(start_idx, end_idx, min_frames, camera_key=camera_key)
            ):
                print(f"\n[Episode {episode_idx}] {episode_name}: {len(frames)} frames")

                try:
                    # Load state file (try JSON first if use_json_state, else pickle)
                    if self.use_json_state:
                        state_path = state_folder / f"{episode_name}_openness.json"
                    else:
                        state_path = state_folder / f"{episode_name}_gripper_state.pkl"
                    
                    if not state_path.exists():
                        print(f"  WARNING: State file not found: {state_path.name}")
                        results.append(BatchResult(
                            video_path=f"{zarr_path}::{episode_name}",
                            output_dir=str(output_folder),
                            success=False,
                            error=f"State file not found: {state_path.name}",
                        ))
                        continue
                    
                    zarr_output_path = self._process_single_array_tracking(
                        frames, state_path, episode_name, output_folder, 
                        scaled_config, generate_visualization
                    )
                    results.append(BatchResult(
                        video_path=f"{zarr_path}::{episode_name}",
                        output_dir=str(output_folder),
                        success=True,
                    ))

                    if on_episode_complete:
                        on_episode_complete(episode_name, zarr_output_path)

                except Exception as e:
                    print(f"  ERROR: {e}")
                    import traceback
                    traceback.print_exc()
                    results.append(BatchResult(
                        video_path=f"{zarr_path}::{episode_name}",
                        output_dir=str(output_folder),
                        success=False,
                        error=str(e),
                    ))
        finally:
            # Always unload models
            print("\n[Unloading models...]")
            self.tracking_orchestrator.unload_all()

        # Print summary
        self._print_summary(results)
        return results
    
    def _process_single_array_tracking(
        self,
        frames: np.ndarray,
        state_path: Path,
        episode_name: str,
        output_folder: Path,
        scaled_config: PipelineConfig,
        generate_visualization: bool,
    ) -> str:
        """Process tracking for a single episode from array."""
        # Load state data
        if self.use_json_state:
            with open(state_path, 'r') as f:
                state_dict = json.load(f)
            # Convert JSON format to expected dict format
            # JSON has: openness_per_frame, num_frames, closed_segments, closed_frames
            # We need to create a minimal state_info with required fields
            state_dict = {
                'num_frames': state_dict['num_frames'],
                'openness_values': state_dict['openness_per_frame'],
                'state_info': {
                    'states': ['unknown'] * state_dict['num_frames'],  # Placeholder states
                    'velocities': [0.0] * state_dict['num_frames'],     # Placeholder velocities
                    'closed_segments': state_dict.get('closed_segments', []),
                    'closed_frames': state_dict.get('closed_frames', []),
                    'state_changes': []  # Empty state changes
                },
                'video_segments': {},  # No masks in JSON
                'config': {},
                'video_path': None
            }
        else:
            with open(state_path, 'rb') as f:
                state_dict = pickle.load(f)
        state_data = GripperStateData.from_dict(state_dict)

        # Create streaks
        streaks = self.state_detector.create_streaks(
            state_data.state_info, state_data.num_frames
        )
        print(f"  Streaks: {len(streaks)}")

        if not streaks:
            print(f"  No streaks found, skipping")
            return None

        # Create segmentation result from state data
        segmentation = SegmentationResult(
            video_segments=state_data.video_segments,
            openness_values=state_data.openness_values,
            num_frames=state_data.num_frames,
        )

        # Run tracking using orchestrator (models are already loaded)
        # We need to save frames temporarily for tracking
        import tempfile
        import cv2
        temp_video = None
        try:
            # Create temporary video file for tracking
            with tempfile.NamedTemporaryFile(suffix='.mp4', delete=False) as tmp:
                temp_video = tmp.name
            
            # Write frames to temporary video
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(temp_video, fourcc, 30.0, (frames.shape[2], frames.shape[1]))
            for frame in frames:
                # Convert RGB to BGR for cv2
                frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                out.write(frame_bgr)
            out.release()
            
            tracking_results = self.tracking_orchestrator.run_all_tracking(
                temp_video, segmentation, streaks,
                use_tapnet=self.use_point_tracking,
                use_cotracker=self.use_cotracker_tracking,
                use_sam=self.use_mask_tracking,
                keep_models_loaded=True,
            )
        finally:
            # Clean up temp video
            if temp_video and os.path.exists(temp_video):
                os.remove(temp_video)

        # Write zarr using ZarrWriter
        zarr_writer = ZarrWriter(str(output_folder))
        zarr_path = zarr_writer.write_multi_tracker_from_array(
            frames_array=frames,
            streaks=streaks,
            tracking_results=tracking_results,
            use_tapnet=self.use_point_tracking,
            use_cotracker=self.use_cotracker_tracking,
            use_sam=self.use_mask_tracking,
            name=f"{episode_name}_keypoint.zarr",
        )

        # Generate visualization if requested
        if generate_visualization:
            # TODO: Update VisualizationWriter to handle arrays
            print(f"  Skipping visualization (not yet implemented for zarr input)")

        return zarr_path