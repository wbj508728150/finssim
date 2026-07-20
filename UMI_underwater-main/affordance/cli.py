from __future__ import annotations

import argparse
from pathlib import Path

from affordance.pipelines.runner import run_legacy_pipeline
from affordance.tools.camera_calibration import run_calibrate_intrinsics
from affordance.tools.schema import inspect_affordance_zarr, print_report
from affordance.training.runner import run_affordance_training


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m affordance.cli",
        description="Affordance pipeline CLI for preprocessing, dataset build, training, and schema inspection.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    preprocess = subparsers.add_parser("preprocess", help="Run migrated on-land preprocessing script.")
    preprocess.add_argument("--dry-run", action="store_true", help="Print command only.")
    preprocess.add_argument("script_args", nargs=argparse.REMAINDER, help="Args forwarded to legacy script.")

    track = subparsers.add_parser("track-zarr", help="Run migrated CoTracker append script.")
    track.add_argument("--dry-run", action="store_true", help="Print command only.")
    track.add_argument("script_args", nargs=argparse.REMAINDER, help="Args forwarded to legacy script.")

    depth_add = subparsers.add_parser("depth-add", help="Run migrated depth generation script.")
    depth_add.add_argument("--dry-run", action="store_true", help="Print command only.")
    depth_add.add_argument("script_args", nargs=argparse.REMAINDER, help="Args forwarded to legacy script.")

    build = subparsers.add_parser("build-dataset", help="Run migrated affordance zarr build script.")
    build.add_argument("--dry-run", action="store_true", help="Print command only.")
    build.add_argument("script_args", nargs=argparse.REMAINDER, help="Args forwarded to legacy script.")

    train = subparsers.add_parser("train", help="Run affordance training with config normalization.")
    train.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parent / "configs" / "train_affordance_depth_unet.yaml",
        help="Path to release affordance config.",
    )
    train.add_argument(
        "--local-overrides",
        type=Path,
        default=None,
        help="Optional local path override yaml.",
    )
    train.add_argument("--dry-run", action="store_true", help="Load/normalize config and print, without training.")
    train.add_argument("--print-config", action="store_true", help="Print normalized config before launching trainer.")

    inspect_cmd = subparsers.add_parser("inspect-zarr", help="Validate zarr schema for affordance pipeline.")
    inspect_cmd.add_argument("zarr_path", type=Path, help="Path to zarr dataset.")

    inspect_filter = subparsers.add_parser(
        "inspect-filter",
        help="Inspect post-CoTracker episode quality and optionally delete bad episodes.",
    )
    inspect_filter.add_argument("zarr_path", type=Path, help="Path to zarr dataset.")
    inspect_filter.add_argument("--episode", type=int, default=0, help="Starting episode index (0-based).")
    inspect_filter.add_argument("--chunk-size", type=int, default=100, help="Chunk size for rewritten arrays.")
    inspect_filter.add_argument(
        "--metric",
        type=str,
        choices=["auto", "cotracker_visibility", "tracked_gripper_pct"],
        default="auto",
        help="Inspection metric. auto prefers cotracker_visibility if available.",
    )

    prune_empty = subparsers.add_parser(
        "prune-empty-frames",
        help="Remove frames with no CoTracker detection and rebuild episode boundaries.",
    )
    prune_empty.add_argument("zarr_path", type=Path, help="Path to zarr dataset.")
    prune_empty.add_argument("--chunk-size", type=int, default=200, help="Chunk size for rewritten arrays.")

    calibrate = subparsers.add_parser(
        "calibrate-intrinsics",
        help="Estimate camera intrinsics from a checkerboard video and save UMI-style JSON.",
    )
    calibrate.add_argument("--video", type=Path, required=True, help="Path to checkerboard video.")
    calibrate.add_argument(
        "--rows",
        type=int,
        required=True,
        help="Checkerboard inner-corner rows (height).",
    )
    calibrate.add_argument(
        "--cols",
        type=int,
        required=True,
        help="Checkerboard inner-corner columns (width).",
    )
    calibrate.add_argument(
        "--square-size",
        type=float,
        default=0.025,
        help="Checkerboard square size in meters (default: 0.025).",
    )
    calibrate.add_argument(
        "--frame-stride",
        type=int,
        default=5,
        help="Sample every Nth frame while scanning the video (default: 5).",
    )
    calibrate.add_argument(
        "--max-frames",
        type=int,
        default=3000,
        help="Maximum sampled frames to process (default: 3000).",
    )
    calibrate.add_argument(
        "--max-detections",
        type=int,
        default=300,
        help="Maximum checkerboard detections to use (default: 300).",
    )
    calibrate.add_argument(
        "--min-detections",
        type=int,
        default=15,
        help="Minimum successful detections required (default: 15).",
    )
    calibrate.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output UMI-style intrinsics JSON path.",
    )
    calibrate.add_argument(
        "--opencv-raw-output",
        type=Path,
        default=None,
        help="Optional sidecar path to save raw OpenCV calibration details.",
    )

    return parser


def _strip_double_dash(args: list[str]) -> list[str]:
    if args and args[0] == "--":
        return args[1:]
    return args


def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()

    if args.command == "preprocess":
        return run_legacy_pipeline(
            script_name="batch_demos_with_tracking.py",
            script_args=_strip_double_dash(args.script_args),
            dry_run=args.dry_run,
        )
    if args.command == "track-zarr":
        return run_legacy_pipeline(
            script_name="add_cotracker_to_zarr.py",
            script_args=_strip_double_dash(args.script_args),
            dry_run=args.dry_run,
        )
    if args.command == "depth-add":
        return run_legacy_pipeline(
            script_name="add_depth_anything_v2_to_zarr.py",
            script_args=_strip_double_dash(args.script_args),
            dry_run=args.dry_run,
        )
    if args.command == "build-dataset":
        return run_legacy_pipeline(
            script_name="build_affordance_zarr.py",
            script_args=_strip_double_dash(args.script_args),
            dry_run=args.dry_run,
        )
    if args.command == "train":
        return run_affordance_training(
            config_path=args.config,
            local_override_path=args.local_overrides,
            dry_run=args.dry_run,
            print_config=args.print_config,
        )
    if args.command == "inspect-zarr":
        report = inspect_affordance_zarr(args.zarr_path)
        print_report(report)
        return 0 if report.ok else 2
    if args.command == "inspect-filter":
        from affordance.tools.inspect_filter import run_inspection

        return run_inspection(
            zarr_path=args.zarr_path,
            start_episode=args.episode,
            chunk_size=args.chunk_size,
            metric=args.metric,
        )
    if args.command == "prune-empty-frames":
        from affordance.tools.inspect_filter import remove_frames_without_cotracker

        backup_path, summary = remove_frames_without_cotracker(
            zarr_path=args.zarr_path,
            chunk_size=max(1, int(args.chunk_size)),
        )
        print("\nDone.")
        print(f"Updated dataset: {args.zarr_path}")
        print(f"Backup saved at: {backup_path}")
        print(
            "Summary: "
            f"episodes {summary['episodes_kept']}/{summary['episodes_total']} kept, "
            f"frames {summary['frames_kept']}/{summary['frames_original']} kept."
        )
        return 0

    if args.command == "calibrate-intrinsics":
        return run_calibrate_intrinsics(
            video_path=args.video,
            checkerboard_rows=int(args.rows),
            checkerboard_cols=int(args.cols),
            square_size=float(args.square_size),
            frame_stride=max(1, int(args.frame_stride)),
            max_frames=max(1, int(args.max_frames)),
            max_detections=max(1, int(args.max_detections)),
            min_detections=max(1, int(args.min_detections)),
            output_path=args.output,
            opencv_raw_output_path=args.opencv_raw_output,
        )

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
