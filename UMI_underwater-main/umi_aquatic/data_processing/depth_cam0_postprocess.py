#!/usr/bin/env python3
"""
Post-process camera 0 raw videos with Depth-Anything V2 (non-metric checkpoints) and store aligned depth maps in Zarr.

The pipeline mirrors the qysea depth handling in self_supervise.py:
- run Depth-Anything V2 on each raw camera0 frame
- resize depth maps to the Zarr resolution (e.g., 224x224)
- resample depth frames when video and episode frame counts differ
- write results to data/depth_cam0 inside the target Zarr store
"""

import argparse
import os
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import zarr
from numcodecs import Blosc

# Match runtime settings used in self_supervise.py.
torch._dynamo.config.suppress_errors = True
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

REPO_ROOT = Path(__file__).resolve().parent.parent
DEPTH_ANYTHING_V2_DIR = REPO_ROOT / "Depth-Anything-V2"

# Make Depth-Anything-V2 importable.
sys.path.append(str(DEPTH_ANYTHING_V2_DIR))

from depth_anything_v2.dpt import DepthAnythingV2  # type: ignore  # noqa: E402
from depth_anything_v2.util.transform import NormalizeImage, PrepareForNet, Resize  # type: ignore  # noqa: E402
from torchvision.transforms import Compose  # type: ignore  # noqa: E402


MODEL_CONFIGS = {
    "vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]},
    "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
    "vitl": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]},
    "vitg": {"encoder": "vitg", "features": 384, "out_channels": [1536, 1536, 1536, 1536]},
}


class DepthEstimator:
    """Wrapper around the Depth-Anything V2 model (non-metric checkpoints)."""

    def __init__(
        self,
        encoder: str = "vits",
        checkpoint: Optional[Path] = None,
        input_size: int = 224,
        device: str = "cpu",
    ) -> None:
        if encoder not in MODEL_CONFIGS:
            raise ValueError(f"Unsupported encoder: {encoder}")

        self.device = torch.device(device)
        self.input_size = input_size

        checkpoint_path = (
            checkpoint
            if checkpoint is not None
            else DEPTH_ANYTHING_V2_DIR / "checkpoints" / f"depth_anything_v2_{encoder}.pth"
        )
        if not Path(checkpoint_path).exists():
            raise FileNotFoundError(f"Missing checkpoint: {checkpoint_path}")

        self.model = DepthAnythingV2(**MODEL_CONFIGS[encoder])
        state_dict = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(state_dict)
        self.model.to(self.device).eval().float()

        try:
            self.model = torch.compile(self.model, mode="reduce-overhead")  # type: ignore[attr-defined]
        except Exception:
            pass

        self.transform = Compose(
            [
                Resize(
                    width=self.input_size,
                    height=self.input_size,
                    resize_target=False,
                    keep_aspect_ratio=True,
                    ensure_multiple_of=14,
                    resize_method="lower_bound",
                    image_interpolation_method=cv2.INTER_CUBIC,
                ),
                NormalizeImage(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                PrepareForNet(),
            ]
        )

    def estimate_depth(self, image_bgr: np.ndarray) -> np.ndarray:
        """Estimate relative depth from a BGR image. Returns a float32 depth map."""
        with torch.no_grad():
            image = image_bgr.astype(np.float32)
            if image.max() > 1.0:
                image /= 255.0

            # Depth-Anything V2 expects RGB channel order
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image_tensor = self.transform({"image": image})["image"]
            image_tensor = torch.from_numpy(image_tensor).unsqueeze(0).to(self.device, non_blocking=True)

            depth = self.model(image_tensor)
            depth = depth.squeeze().detach().float().cpu().numpy()

        return depth.astype(np.float32)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate depth_cam0 from raw camera0 videos using Depth-Anything V2 (relative depth).")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=REPO_ROOT / "data" / "backwards_filtered",
        help="Directory containing episode_XXXX_camera0_raw_*.mp4 files.",
    )
    parser.add_argument(
        "--zarr-path",
        type=Path,
        default=REPO_ROOT / "data" / "backwards_depth.zarr",
        help="Zarr dataset to augment.",
    )
    parser.add_argument(
        "--encoder",
        choices=["vits", "vitb", "vitl", "vitg"],
        default="vits",
        help="Depth-Anything V2 encoder backbone.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Optional path to a Depth-Anything V2 checkpoint. Defaults to Depth-Anything-V2/checkpoints/depth_anything_v2_{encoder}.pth.",
    )
    parser.add_argument(
        "--input-size",
        type=int,
        default=518,
        help="Input size for Depth-Anything V2 preprocessing (higher = finer detail, slower).",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device for inference.",
    )
    parser.add_argument("--start-episode", type=int, default=1, help="First episode (1-indexed) to process.")
    parser.add_argument("--end-episode", type=int, default=None, help="Last episode (inclusive) to process.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Recompute depth_cam0 even if it already exists.",
    )
    return parser.parse_args()


def episode_ranges(episode_ends: np.ndarray) -> List[Tuple[int, int]]:
    """Return (start, end) slices for each episode using meta/episode_ends only."""
    if len(episode_ends) == 0:
        return []
    starts = np.concatenate([[0], episode_ends[:-1]])
    return list(zip(starts.tolist(), episode_ends.tolist()))


def prepare_output_array(store: zarr.Group, resolution: Tuple[int, int], total_frames: int, overwrite: bool) -> zarr.Array:
    key = "data/depth_cam0"
    target_shape = (total_frames, *resolution)

    if key in store:
        arr = store[key]
        if arr.shape != target_shape:
            arr.resize(target_shape)
        if not overwrite:
            raise RuntimeError(f"{key} already exists (shape={arr.shape}). Use --overwrite to recompute.")
        arr[:] = 0
        return arr

    compressor = store["data/depth_cam0"].compressor if "data/depth_cam0" in store else Blosc(cname="zstd", clevel=5, shuffle=Blosc.SHUFFLE)
    store[key] = zarr.zeros(
        target_shape,
        dtype=np.float32,
        chunks=(1, *resolution),
        compressor=compressor,
    )
    return store[key]


def depth_from_video(
    video_path: Path,
    estimator: DepthEstimator,
    target_timestamps: np.ndarray,
    resolution: Tuple[int, int],
) -> np.ndarray:
    """Run Depth-Anything on a single episode video and align to the episode frames.

    The video is processed frame-by-frame and resampled by frame index when
    the video frame count differs from the target episode frame count.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    depth_maps: List[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        depth_map = estimator.estimate_depth(frame)
        if depth_map.shape[:2] != resolution:
            depth_map = cv2.resize(depth_map, resolution, interpolation=cv2.INTER_LINEAR)
        depth_maps.append(depth_map.astype(np.float32))

    cap.release()

    if not depth_maps:
        print(f"Warning: no frames read from {video_path}")
        return np.zeros((len(target_timestamps), *resolution), dtype=np.float32)

    video_frame_count = len(depth_maps)
    target_frame_count = len(target_timestamps)
    
    # If frame counts match, use direct mapping.
    if video_frame_count == target_frame_count:
        return np.array(depth_maps, dtype=np.float32)

    # Otherwise, resample to the target length with linear interpolation.
    target_indices = np.linspace(0, video_frame_count - 1, target_frame_count)
    
    output = np.empty((target_frame_count, *resolution), dtype=np.float32)
    for i, target_idx in enumerate(target_indices):
        lower_idx = int(np.floor(target_idx))
        upper_idx = int(np.ceil(target_idx))
        
        if lower_idx == upper_idx:
            output[i] = depth_maps[lower_idx]
        else:
            # Linearly interpolate between adjacent source frames.
            weight = target_idx - lower_idx
            output[i] = (1 - weight) * depth_maps[lower_idx] + weight * depth_maps[upper_idx]
    
    return output


def main() -> None:
    args = parse_args()
    if not args.raw_dir.exists():
        raise FileNotFoundError(f"Raw video directory not found: {args.raw_dir}")

    store = zarr.open(args.zarr_path, mode="a")
    camera_arr = store["data/camera"]
    timestamps = np.array(store["data/timestamps"])
    episode_ends = np.array(store["meta/episode_ends"])

    total_frames = camera_arr.shape[0]
    resolution = tuple(camera_arr.shape[1:3])  # (H, W)
    depth_cam0 = prepare_output_array(store, resolution, total_frames, overwrite=args.overwrite)

    estimator = DepthEstimator(
        encoder=args.encoder,
        checkpoint=args.checkpoint,
        input_size=args.input_size,
        device=args.device,
    )
    ranges = episode_ranges(episode_ends)
    available_videos = {
        int(p.name.split("_")[1])
        for p in args.raw_dir.glob("episode_*_camera0_raw_*.mp4")
        if p.name.split("_")[1].isdigit()
    }

    for ep_idx, (start, end) in enumerate(ranges, start=1):
        if ep_idx < args.start_episode:
            continue
        if args.end_episode is not None and ep_idx > args.end_episode:
            break
        target_len = end - start
        if target_len <= 0:
            print(f"Episode {ep_idx:04d}: empty range, skipping")
            continue

        target_ts = timestamps[start:end]
        matches = sorted(args.raw_dir.glob(f"episode_{ep_idx:04d}_camera0_raw_*.mp4"))
        if not matches:
            print(f"Episode {ep_idx:04d}: missing video, writing zeros")
            depth_cam0[start:end] = np.zeros((target_len, *resolution), dtype=np.float32)
            continue

        video_file = matches[0]
        print(f"Episode {ep_idx:04d}: frames {target_len}, video={video_file.name}")
        depth_cam0[start:end] = depth_from_video(video_file, estimator, target_ts, resolution)

    missing_videos = sorted(set(range(1, len(ranges) + 1)) - available_videos)
    extra_videos = sorted(available_videos - set(range(1, len(ranges) + 1)))
    if missing_videos:
        print(f"Warning: {len(missing_videos)} episode(s) have no camera0 video: {missing_videos[:10]}{'...' if len(missing_videos) > 10 else ''}")
    if extra_videos:
        print(f"Warning: {len(extra_videos)} extra video(s) not present in Zarr episodes: {extra_videos[:10]}{'...' if len(extra_videos) > 10 else ''}")

    # Fill trailing frames with zeros if camera data extends beyond final episode end.
    final_end = int(episode_ends[-1]) if len(episode_ends) else 0
    if total_frames > final_end:
        trailing = total_frames - final_end
        print(f"Filling {trailing} trailing frame(s) after episode {len(ranges)} with zeros to match camera length")
        depth_cam0[final_end:] = 0

    print("Done. depth_cam0 written to", args.zarr_path)


if __name__ == "__main__":
    main()
