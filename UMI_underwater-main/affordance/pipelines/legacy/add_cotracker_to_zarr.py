"""
Add CoTracker3 point tracking to an existing zarr dataset.

Step 1: Run batch_demos_with_tracking.py to create zarr with tracked_gripper_pct
Step 2: Run this script to add CoTracker point tracking

Frames can come from the zarr camera or from original video files.

Usage:
    # Track on zarr camera frames (warped 224x224)
    python add_cotracker_to_zarr.py paper_supplement_videos.zarr

    # Track on original video files
    python add_cotracker_to_zarr.py paper_supplement_videos.zarr \
        --video-dir paper_supplement_videos/ \
        --gripper-tips 1678,1260,2158,1237 \
        --resize 960x540
"""

import argparse
import gc
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import zarr

from gripper_pipeline.config import PipelineConfig, CoTrackerConfig, SeedBoxConfig
from gripper_pipeline.state_detector import StateDetector
from gripper_pipeline.point_seeder import PointSeeder
from gripper_pipeline.zarr_adapter import ZarrEpisodeAdapter
from gripper_pipeline.servers.cotracker_server import CoTrackerInferenceServer


def load_video_frames(video_path: str, resize: tuple = None) -> np.ndarray:
    """Load all frames from a video file as RGB numpy array."""
    cap = cv2.VideoCapture(video_path)
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if resize:
            frame = cv2.resize(frame, resize, interpolation=cv2.INTER_AREA)
        frames.append(frame)
    cap.release()
    return np.array(frames)


def collect_videos(video_dir: str) -> list:
    """Collect and sort video files from a directory."""
    video_dir = Path(video_dir)
    extensions = ['*.mp4', '*.mov', '*.avi', '*.MP4', '*.MOV', '*.AVI']
    paths = []
    for ext in extensions:
        paths.extend(video_dir.glob(ext))
    return sorted(set(p.resolve() for p in paths))


def seed_box_from_tips(x1, y1, x2, y2, ref_w, ref_h):
    """Create SeedBoxConfig from gripper fingertip coordinates."""
    center_x = int(round((x1 + x2) / 2))
    open_width = int(round(abs(x2 - x1)))
    y_top = int(round(min(y1, y2)))
    y_bottom = int(round(max(y1, y2)))
    return SeedBoxConfig(
        center_x=center_x,
        open_width=open_width,
        closed_width=0,
        y_top=y_top,
        y_bottom=y_bottom,
        reference_width=ref_w,
        reference_height=ref_h,
    )


def process_episode(
    ep_idx: int,
    frames: np.ndarray,
    gripper_pct: np.ndarray,
    ep_name: str,
    state_detector: StateDetector,
    point_seeder: PointSeeder,
    cotracker: CoTrackerInferenceServer,
    config: PipelineConfig,
):
    """
    Process a single episode: detect grasps, track points.

    Returns:
        Tuple of (tracks, visibility) arrays for the episode.
        tracks: (T, 2) float32 - tracked point (x, y) per frame
        visibility: (T,) float32 - visibility flag per frame
    """
    T = len(frames)
    print(f"\n  Episode {ep_idx} ({ep_name}): {T} frames, shape={frames.shape}")

    if gripper_pct is None:
        print(f"    No tracked_gripper_pct data, skipping")
        return np.zeros((T, 2), dtype=np.float32), np.zeros(T, dtype=np.float32)

    # Detect gripper states
    openness_list = gripper_pct.tolist()
    state_info = state_detector.detect_states(openness_list)
    streaks = state_detector.create_streaks(state_info, T)

    print(f"    Detected {len(streaks)} grasp event(s)")
    if not streaks:
        print(f"    No grasps found (min gripper_pct={gripper_pct.min():.3f})")
        return np.zeros((T, 2), dtype=np.float32), np.zeros(T, dtype=np.float32)

    # Initialize output arrays for this episode
    ep_tracks = np.zeros((T, 2), dtype=np.float32)
    ep_visible = np.zeros(T, dtype=np.float32)

    for si, streak in enumerate(streaks):
        print(f"\n    Streak {si+1}/{len(streaks)}: "
              f"frames {streak.start_idx}-{streak.end_idx}, "
              f"closed at {streak.first_closed_idx}-{streak.last_closed_idx}")

        pick_len = streak.first_closed_idx - streak.start_idx
        if pick_len <= 0:
            print(f"      Pick length is 0, skipping")
            continue

        # Determine seed frame
        seed_frames_before = config.cotracker.seed_frames_before_grasp
        sub_len = min(seed_frames_before, pick_len)
        seed_local_idx = pick_len - sub_len
        seed_frame_idx = streak.start_idx + seed_local_idx

        # Get openness at seed frame for point seeding
        seed_openness = float(gripper_pct[seed_frame_idx])
        print(f"      Seed frame {seed_frame_idx} (openness={seed_openness:.3f})")

        # Seed points using openness directly (no indicator mask needed)
        seed_points, seed_box = point_seeder.sample_points(
            openness=seed_openness,
            num_points=config.cotracker.num_seed_points,
        )
        print(f"      Seeded {len(seed_points)} points in box {seed_box}")

        # Get target centroid at grasp frame
        grasp_openness = float(gripper_pct[streak.first_closed_idx])
        target_box = point_seeder.get_seed_box(openness=grasp_openness)
        target_centroid = np.array([
            (target_box[0] + target_box[2]) / 2,
            (target_box[1] + target_box[3]) / 2,
        ], dtype=np.float32)

        # Run CoTracker tracking
        result = cotracker.track_pick_supervision(
            video=frames,
            streak=streak,
            seed_points=seed_points,
            seed_box=seed_box,
            target_centroid=target_centroid,
        )

        # Store results for the pick phase (start_idx to first_closed_idx)
        track_data = result.pred_tracks[0]  # (T_pick, 2)
        vis_data = result.pred_visible[0]   # (T_pick,)
        t_pick = len(track_data)

        # Map back to episode frame indices
        for t in range(t_pick):
            frame_idx = streak.start_idx + t
            if frame_idx < T:
                ep_tracks[frame_idx] = track_data[t]
                ep_visible[frame_idx] = vis_data[t]

        torch.cuda.empty_cache()

    return ep_tracks, ep_visible


def main():
    parser = argparse.ArgumentParser(
        description="Add CoTracker3 point tracking to an existing zarr dataset."
    )
    parser.add_argument("zarr_path", help="Path to zarr dataset (for gripper state + saving results)")
    parser.add_argument("--video-dir", default=None,
                        help="Directory of video files to track on (default: use zarr camera)")
    parser.add_argument("--camera-key", default="camera_1",
                        help="Camera key in zarr (default: camera_1). Ignored if --video-dir is set.")
    parser.add_argument("--resize", default=None,
                        help="Resize video frames to WxH before tracking (e.g., 960x540). Only with --video-dir.")
    parser.add_argument("--gripper-tips", default=None,
                        help="Gripper tip coords when fully open: x1,y1,x2,y2 (in original video resolution)")
    parser.add_argument("--num-points", type=int, default=50,
                        help="Number of seed points for tracking (default: 50)")
    parser.add_argument("--seed-frames-before-grasp", type=int, default=5,
                        help="Frames before grasp to seed points (default: 5)")
    parser.add_argument("--max-chunk-frames", type=int, default=30,
                        help="Max frames per CoTracker chunk (default: 30)")
    parser.add_argument("--episodes", type=str, default=None,
                        help="Comma-separated episode indices to process (default: all)")
    parser.add_argument("--overwrite", action="store_true",
                        help="Overwrite existing cotracker arrays in zarr")
    args = parser.parse_args()

    # Build config
    config = PipelineConfig(
        cotracker=CoTrackerConfig(
            num_seed_points=args.num_points,
            seed_frames_before_grasp=args.seed_frames_before_grasp,
            max_chunk_frames=args.max_chunk_frames,
        ),
    )

    # Load zarr (for gripper state and episode structure)
    print(f"Loading zarr: {args.zarr_path}")
    adapter = ZarrEpisodeAdapter(args.zarr_path)
    print(f"  Episodes: {adapter.num_episodes}")
    print(f"  Total frames: {adapter.total_frames}")

    if adapter.tracked_gripper_pct is None:
        print("ERROR: No tracked_gripper_pct data in zarr. Run batch_demos_with_tracking.py first.")
        sys.exit(1)

    # Set up frame source
    video_paths = None
    resize = None

    if args.video_dir:
        # Frames from video files
        video_paths = collect_videos(args.video_dir)
        if len(video_paths) != adapter.num_episodes:
            print(f"ERROR: Found {len(video_paths)} videos but zarr has {adapter.num_episodes} episodes")
            sys.exit(1)

        print(f"  Video dir: {args.video_dir} ({len(video_paths)} videos)")
        for i, vp in enumerate(video_paths):
            print(f"    ep{i}: {vp.name}")

        if args.resize:
            w, h = args.resize.lower().split('x')
            resize = (int(w), int(h))
            print(f"  Resize: {resize[0]}x{resize[1]}")

        # Get native video resolution for seed box reference
        cap = cv2.VideoCapture(str(video_paths[0]))
        vid_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        vid_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        print(f"  Video resolution: {vid_w}x{vid_h}")

        # Build seed box from gripper tips (in native video resolution)
        if args.gripper_tips:
            parts = [float(x) for x in args.gripper_tips.split(',')]
            x1, y1, x2, y2 = parts
            seed_box_cfg = seed_box_from_tips(x1, y1, x2, y2, vid_w, vid_h)
        else:
            print("WARNING: No --gripper-tips provided, using default seed box (may not match original video)")
            seed_box_cfg = config.seed_box

        # Scale seed box to actual tracking resolution
        frame_w = resize[0] if resize else vid_w
        frame_h = resize[1] if resize else vid_h
        scaled_seed_box = seed_box_cfg.scale_to_resolution(frame_w, frame_h)

        config = PipelineConfig(
            seed_box=scaled_seed_box,
            state_detection=config.state_detection,
            cotracker=config.cotracker,
            device=config.device,
        )
        print(f"  Seed box (at {frame_w}x{frame_h}): center_x={scaled_seed_box.center_x}, "
              f"y={scaled_seed_box.y_top}-{scaled_seed_box.y_bottom}, "
              f"open_w={scaled_seed_box.open_width}")
    else:
        # Frames from zarr camera
        if args.camera_key not in adapter.available_cameras:
            print(f"ERROR: Camera '{args.camera_key}' not found. Available: {adapter.available_cameras}")
            sys.exit(1)

        H, W, C = adapter.get_frame_shape(args.camera_key)
        print(f"  Frame shape: {H}x{W}x{C}")

        config = config.scale_to_resolution(W, H)
        print(f"  Seed box (at {W}x{H}): center_x={config.seed_box.center_x}, "
              f"y={config.seed_box.y_top}-{config.seed_box.y_bottom}, "
              f"open_w={config.seed_box.open_width}")

    # Determine which episodes to process
    if args.episodes:
        episode_indices = [int(x.strip()) for x in args.episodes.split(",")]
    else:
        episode_indices = list(range(adapter.num_episodes))

    print(f"  Processing episodes: {episode_indices}")

    # Initialize components
    state_detector = StateDetector(config.state_detection)
    point_seeder = PointSeeder(
        seed_box_config=config.seed_box,
        indicator_config=config.indicator,
    )
    cotracker = CoTrackerInferenceServer(
        config=config.cotracker,
        device=config.device,
    )
    cotracker.load()

    # Process episodes and collect results
    total_frames = adapter.total_frames
    all_tracks = np.zeros((total_frames, 2), dtype=np.float32)
    all_visible = np.zeros(total_frames, dtype=np.float32)
    mask_height = None
    mask_width = None

    for ep_idx in episode_indices:
        start_frame, end_frame = adapter.get_episode_range(ep_idx)
        gripper_pct = adapter.get_episode_gripper_pct(ep_idx)
        ep_name = adapter.get_episode_name(ep_idx)
        ep_len = end_frame - start_frame

        # Load frames
        if video_paths:
            print(f"\n  Loading video: {video_paths[ep_idx].name}")
            frames = load_video_frames(str(video_paths[ep_idx]), resize=resize)
            # Truncate to match zarr episode length if off by a few frames
            if len(frames) > ep_len:
                frames = frames[:ep_len]
            elif len(frames) < ep_len:
                print(f"    WARNING: Video has {len(frames)} frames but episode expects {ep_len}")
        else:
            frames = adapter.get_episode_frames(ep_idx, camera_key=args.camera_key)
        if mask_height is None or mask_width is None:
            mask_height = int(frames.shape[1])
            mask_width = int(frames.shape[2])

        ep_tracks, ep_visible = process_episode(
            ep_idx=ep_idx,
            frames=frames,
            gripper_pct=gripper_pct,
            ep_name=ep_name,
            state_detector=state_detector,
            point_seeder=point_seeder,
            cotracker=cotracker,
            config=config,
        )

        all_tracks[start_frame:end_frame] = ep_tracks[:ep_len]
        all_visible[start_frame:end_frame] = ep_visible[:ep_len]

        del frames
        gc.collect()
        torch.cuda.empty_cache()

    # Save results to zarr
    print(f"\nSaving CoTracker results to zarr...")
    root = zarr.open(args.zarr_path, mode="a")

    data_group = root["data"]
    if "cotracker_tracks" in data_group and not args.overwrite:
        print("ERROR: cotracker_tracks already exists. Use --overwrite to replace.")
        sys.exit(1)
    if "cotracker_tracks" in data_group and args.overwrite:
        del data_group["cotracker_tracks"]
    data_group.create_dataset(
        "cotracker_tracks",
        data=all_tracks,
        chunks=(100, 2),
    )

    vis_data = all_visible.reshape(-1, 1)
    if "cotracker_visibility" in data_group and args.overwrite:
        del data_group["cotracker_visibility"]
    data_group.create_dataset(
        "cotracker_visibility",
        data=vis_data,
        chunks=(100, 1),
    )

    # Also export a sparse per-frame mask used by affordance zarr builder.
    if mask_height is None or mask_width is None:
        raise RuntimeError("Could not infer frame size for cotracker mask export.")
    cotracker_mask = np.zeros((total_frames, mask_height, mask_width), dtype=np.bool_)
    valid = all_visible > 0.5
    valid_idx = np.where(valid)[0]
    if len(valid_idx) > 0:
        x = np.round(all_tracks[valid_idx, 0]).astype(np.int64)
        y = np.round(all_tracks[valid_idx, 1]).astype(np.int64)
        x = np.clip(x, 0, mask_width - 1)
        y = np.clip(y, 0, mask_height - 1)
        cotracker_mask[valid_idx, y, x] = True

    if "cotracker" in data_group and args.overwrite:
        del data_group["cotracker"]
    data_group.create_dataset(
        "cotracker",
        data=cotracker_mask,
        chunks=(100, mask_height, mask_width),
    )

    # Print summary
    num_tracked = np.sum(all_visible > 0.5)
    print(f"\nDone!")
    print(f"  Tracked frames: {num_tracked}/{total_frames} ({100*num_tracked/total_frames:.1f}%)")
    print(f"  Saved: data/cotracker_tracks ({all_tracks.shape})")
    print(f"  Saved: data/cotracker_visibility ({all_visible.reshape(-1, 1).shape})")
    print(f"  Saved: data/cotracker ({cotracker_mask.shape})")

    cotracker.unload()


if __name__ == "__main__":
    main()
