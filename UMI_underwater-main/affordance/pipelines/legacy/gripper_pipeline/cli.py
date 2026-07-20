#!/usr/bin/env python3
"""
Command-line interface for the gripper segmentation pipeline.

Supports both single-video and batch processing modes.
Tracking methods can be combined (not mutually exclusive).

Examples:
    # Single video - full pipeline
    python -m gripper_pipeline --bottom-camera bottom.mp4 --top-camera top.mp4

    # Single video - extract state only
    python -m gripper_pipeline --extract-state bottom.mp4

    # Batch - extract state from folder of videos
    python -m gripper_pipeline --batch-extract-state videos/ -o states/

    # Batch - run tracking on folder of videos with pre-computed states
    python -m gripper_pipeline --batch-track --state-folder states/ --video-folder top_videos/ -o output/

    # Batch - run BOTH point and mask tracking
    python -m gripper_pipeline --batch-track --state-folder states/ --video-folder top_videos/ --point-tracking --mask-tracking -o output/
"""

import argparse
import pickle
import sys
from pathlib import Path

from .config import PipelineConfig
from .pipeline import GripperPipeline
from .models import GripperStateData


def main():
    parser = argparse.ArgumentParser(
        description="Gripper segmentation and tracking pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Single video processing
  %(prog)s --bottom-camera bottom.mp4 --top-camera top.mp4
  %(prog)s --extract-state bottom.mp4
  %(prog)s --gripper-state state.pkl --top-camera top.mp4

  # Batch processing (loads model once for all videos)
  %(prog)s --batch-extract-state videos/ -o states/
  %(prog)s --batch-track --state-folder states/ --video-folder top_videos/ -o output/

  # Run multiple tracking methods (outputs to different zarr channels)
  %(prog)s --batch-track --state-folder states/ --video-folder top_videos/ --point-tracking --mask-tracking -o output/
        """
    )

    # ===== Mode selection (mutually exclusive) =====
    mode_group = parser.add_mutually_exclusive_group(required=True)

    # Single video modes
    mode_group.add_argument(
        "--bottom-camera",
        help="Single video: full dual-camera pipeline"
    )
    mode_group.add_argument(
        "--gripper-state",
        help="Single video: track using pre-computed state pickle"
    )
    mode_group.add_argument(
        "--extract-state",
        metavar="VIDEO",
        help="Single video: extract gripper state only (no tracking)"
    )

    # Batch modes
    mode_group.add_argument(
        "--batch-extract-state",
        metavar="FOLDER",
        help="Batch: extract state from all videos in folder"
    )
    mode_group.add_argument(
        "--batch-track",
        action="store_true",
        help="Batch: run tracking on folder of videos with pre-computed states"
    )
    mode_group.add_argument(
        "--batch-zarr-extract-state",
        metavar="ZARR_PATH",
        help="Batch: extract state from all episodes in zarr dataset"
    )
    mode_group.add_argument(
        "--batch-zarr-track",
        action="store_true",
        help="Batch: run tracking on zarr dataset episodes with pre-computed states"
    )

    # ===== Input options =====
    parser.add_argument(
        "--top-camera",
        help="Path to top camera video (for single-video tracking)"
    )
    parser.add_argument(
        "--state-folder",
        help="Folder containing state pickle files (for --batch-track or --batch-zarr-track)"
    )
    parser.add_argument(
        "--video-folder",
        help="Folder containing top camera videos (for --batch-track)"
    )
    parser.add_argument(
        "--zarr-path",
        help="Path to zarr dataset (for --batch-zarr-track)"
    )
    parser.add_argument(
        "--episode-range",
        nargs=2,
        type=int,
        metavar=("START", "END"),
        help="Process only episodes in range [START, END) (for zarr batch modes)"
    )
    parser.add_argument(
        "--min-frames",
        type=int,
        default=60,
        help="Minimum frames required for episode to be processed (default: 60)"
    )
    parser.add_argument(
        "--use-json-state",
        action="store_true",
        help="Read state from JSON files (*_openness.json) instead of pickle files (*_gripper_state.pkl). Use when masks are not needed (e.g., cotracker-only tracking)"
    )
    parser.add_argument(
        "--gripper-camera",
        type=str,
        default="qysea_camera",
        help="Camera key for gripper state detection (default: qysea_camera)"
    )
    parser.add_argument(
        "--tracking-camera",
        type=str,
        default="camera",
        help="Camera key for object tracking (default: camera)"
    )

    # ===== Output options =====
    parser.add_argument(
        "--output-dir", "-o",
        help="Output directory (default: same as input)"
    )
    parser.add_argument(
        "--no-visualization",
        action="store_true",
        help="Skip generating visualization videos"
    )

    # ===== Model options =====
    parser.add_argument(
        "--tapnet-checkpoint",
        default="CHECKPOINTS/bootstapnext_ckpt.npz",
        help="Path to TAPNet checkpoint"
    )
    parser.add_argument(
        "--device",
        choices=["cuda", "cpu"],
        help="Device to run on (default: auto-detect)"
    )

    # ===== Tracking mode options (NOT mutually exclusive) =====
    parser.add_argument(
        "--point-tracking",
        action="store_true",
        help="Run TAPNet point tracking (outputs to 'tapnet' zarr array). "
             "Seeds points, tracks to grasp, selects best point, tracks backward."
    )
    parser.add_argument(
        "--cotracker-tracking",
        action="store_true",
        help="Run CoTracker3 point tracking (outputs to 'cotracker' zarr array). "
             "Alternative to TAPNet using Meta's CoTracker3 model."
    )
    parser.add_argument(
        "--mask-tracking",
        action="store_true",
        help="Run SAM2 mask tracking (outputs to 'sam' zarr array). "
             "At grasp frame, segments the object and propagates mask backward."
    )

    args = parser.parse_args()

    # ===== Validate arguments =====
    if args.batch_track:
        if not args.state_folder or not args.video_folder:
            parser.error("--batch-track requires --state-folder and --video-folder")
    
    if args.batch_zarr_track:
        if not args.state_folder or not args.zarr_path:
            parser.error("--batch-zarr-track requires --state-folder and --zarr-path")

    if args.bottom_camera or args.gripper_state:
        if not args.top_camera:
            parser.error("--top-camera is required for tracking")

    # Default to point tracking if no tracking method specified
    if not args.point_tracking and not args.cotracker_tracking and not args.mask_tracking:
        args.point_tracking = True
    
    # Parse episode range if provided
    episode_range = None
    if args.episode_range:
        episode_range = tuple(args.episode_range)

    # ===== Create config =====
    config = PipelineConfig(device=args.device)
    config.tapnet.checkpoint_path = args.tapnet_checkpoint

    # ===== Run based on mode =====

    # ----- Batch: Extract state from zarr dataset -----
    if args.batch_zarr_extract_state:
        from .batch import BatchStateExtractor

        extractor = BatchStateExtractor(config)
        results = extractor.process_zarr_dataset(
            zarr_path=args.batch_zarr_extract_state,
            output_folder=args.output_dir,
            episode_range=episode_range,
            min_frames=args.min_frames,
            camera_key=args.gripper_camera,
        )
        return 0 if all(r.success for r in results) else 1

    # ----- Batch: Track zarr dataset with pre-computed states -----
    if args.batch_zarr_track:
        from .batch import BatchTracker

        tracker = BatchTracker(
            config,
            use_point_tracking=args.point_tracking,
            use_cotracker_tracking=args.cotracker_tracking,
            use_mask_tracking=args.mask_tracking,
            use_json_state=args.use_json_state,
        )
        results = tracker.process_zarr_tracking(
            zarr_path=args.zarr_path,
            state_folder=args.state_folder,
            output_folder=args.output_dir,
            episode_range=episode_range,
            min_frames=args.min_frames,
            camera_key=args.tracking_camera,
            generate_visualization=not args.no_visualization,
        )
        return 0 if all(r.success for r in results) else 1

    # ----- Batch: Extract state from folder -----
    if args.batch_extract_state:
        from .batch import BatchStateExtractor

        extractor = BatchStateExtractor(config)
        results = extractor.process_folder(
            input_folder=args.batch_extract_state,
            output_folder=args.output_dir,
        )
        return 0 if all(r.success for r in results) else 1

    # ----- Batch: Track with pre-computed states -----
    if args.batch_track:
        from .batch import BatchTracker

        tracker = BatchTracker(
            config,
            use_point_tracking=args.point_tracking,
            use_cotracker_tracking=args.cotracker_tracking,
            use_mask_tracking=args.mask_tracking,
            use_json_state=args.use_json_state,
        )
        results = tracker.process_folders(
            state_folder=args.state_folder,
            video_folder=args.video_folder,
            output_folder=args.output_dir,
            generate_visualization=not args.no_visualization,
        )
        return 0 if all(r.success for r in results) else 1

    # ----- Single: Extract state only -----
    if args.extract_state:
        pipeline = GripperPipeline(config)
        state_data = pipeline.extract_gripper_state(
            video_path=args.extract_state,
            output_dir=args.output_dir,
            save_pickle=True,
        )

        print("\n" + "=" * 60)
        print("STATE EXTRACTION COMPLETE")
        print("=" * 60)
        print(f"Frames: {state_data.num_frames}")
        print(f"Closed segments: {len(state_data.state_info.closed_segments)}")
        print("\nTo run tracking later:")
        print(f"  python run_pipeline.py --gripper-state <pickle> --top-camera <video>")
        return 0

    # ----- Single: Track with pre-computed state -----
    if args.gripper_state:
        print(f"Loading gripper state from: {args.gripper_state}")
        with open(args.gripper_state, 'rb') as f:
            state_dict = pickle.load(f)

        if isinstance(state_dict, dict):
            state_data = GripperStateData.from_dict(state_dict)
        else:
            state_data = state_dict

        print(f"  - {state_data.num_frames} frames")
        print(f"  - {len(state_data.state_info.closed_segments)} closed segments")

        pipeline = GripperPipeline(config)

        result = pipeline.process_with_tracking(
            state_data=state_data,
            top_camera_path=args.top_camera,
            output_dir=args.output_dir,
            use_point_tracking=args.point_tracking,
            use_cotracker_tracking=args.cotracker_tracking,
            use_mask_tracking=args.mask_tracking,
            generate_visualization=not args.no_visualization,
        )

    # ----- Single: Full dual camera pipeline -----
    else:
        pipeline = GripperPipeline(config)
        result = pipeline.process_dual_camera(
            bottom_camera_path=args.bottom_camera,
            top_camera_path=args.top_camera,
            output_dir=args.output_dir,
            use_point_tracking=args.point_tracking,
            use_cotracker_tracking=args.cotracker_tracking,
            use_mask_tracking=args.mask_tracking,
            generate_visualization=not args.no_visualization,
        )

    # Print summary for single-video modes
    print("\n" + "=" * 60)
    print("PROCESSING COMPLETE")
    print("=" * 60)

    if result.closed_frames_path:
        print(f"Closed frames: {result.closed_frames_path}")
    if result.json_path:
        print(f"Openness data: {result.json_path}")
    if result.zarr_path:
        print(f"Keypoint zarr: {result.zarr_path}")
    if result.visualization_path:
        print(f"Visualization: {result.visualization_path}")

    print(f"Number of streaks: {len(result.streaks)}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
