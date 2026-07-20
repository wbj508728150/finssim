#!/usr/bin/env python3
"""
Generate Depth Anything V2 depth maps for replay-buffer zarr datasets.

Two modes:
  1) pick-anchor: interactively select a static anchor ROI on a sample frame.
  2) add-depth: run Depth Anything V2, anchor-scale per frame, compute global
     min/max, normalize, and write depth into data/<depth_key>.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import zarr

try:
    import cv2
except ImportError:  # pragma: no cover - optional for add-depth
    cv2 = None

try:
    import torch
except ImportError:  # pragma: no cover - required for add-depth
    torch = None


MODEL_CONFIGS = {
    "vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]},
    "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
    "vitl": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]},
}


def _open_root(path: str, mode: str):
    if path.endswith(".zip"):
        store = zarr.ZipStore(path, mode=mode)
        root = zarr.group(store=store)
        return root, store
    return zarr.open(path, mode=mode), None


def _convert_color(frame: np.ndarray, in_order: str, out_order: str) -> np.ndarray:
    if in_order == out_order:
        return frame
    if {in_order, out_order} == {"rgb", "bgr"}:
        return frame[..., ::-1]
    raise ValueError(f"Unsupported color conversion: {in_order} -> {out_order}")


def _load_anchors(path: str | None) -> Dict[str, dict]:
    if path is None:
        return {}
    if not Path(path).exists():
        return {}
    with open(path, "r") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError("Anchor config must be a JSON object")
    return data


def _save_anchors(path: str, anchors: Dict[str, dict]) -> None:
    with open(path, "w") as f:
        json.dump(anchors, f, indent=2, sort_keys=True)


def _resolve_anchor(
    dataset_path: str,
    anchors: Dict[str, dict],
    anchor_override: Tuple[int, int, int, int] | None,
    anchor_distance_m: float | None,
) -> Tuple[Tuple[int, int, int, int], float]:
    if anchor_override is not None:
        if anchor_distance_m is None:
            raise ValueError("--anchor-distance-m is required when using --anchor")
        return anchor_override, anchor_distance_m

    dataset_id = str(Path(dataset_path).resolve())
    candidates = [
        dataset_id,
        dataset_path,
        str(Path(dataset_path).name),
    ]
    cfg = None
    for key in candidates:
        if key in anchors:
            cfg = anchors[key]
            break
    if cfg is None:
        raise ValueError(f"No anchor found for dataset: {dataset_path}")

    if "anchor_top_left" not in cfg or "anchor_bottom_right" not in cfg:
        raise ValueError(f"Anchor config missing coordinates for dataset: {dataset_path}")

    x1, y1 = cfg["anchor_top_left"]
    x2, y2 = cfg["anchor_bottom_right"]
    distance = cfg.get("anchor_distance_m", anchor_distance_m)
    if distance is None:
        raise ValueError(f"anchor_distance_m missing for dataset: {dataset_path}")
    return (int(x1), int(y1), int(x2), int(y2)), float(distance)


def _load_depth_anything_v2(model_type: str, checkpoint: str, device: str):
    if torch is None:
        raise ImportError("torch is required for add-depth mode")
    try:
        from depth_anything_v2.dpt import DepthAnythingV2
    except ImportError as exc:  # pragma: no cover - depends on user env
        raise ImportError(
            "depth_anything_v2 is not available. Install it or add it to PYTHONPATH."
        ) from exc

    if model_type not in MODEL_CONFIGS:
        raise ValueError(f"Unsupported model_type {model_type}. Choose from {list(MODEL_CONFIGS)}")

    model = DepthAnythingV2(**MODEL_CONFIGS[model_type])
    state = torch.load(checkpoint, map_location="cpu")
    if isinstance(state, dict):
        if "model" in state:
            state = state["model"]
        elif "state_dict" in state:
            state = state["state_dict"]
    if isinstance(state, dict) and any(k.startswith("module.") for k in state.keys()):
        state = {k.replace("module.", "", 1): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()
    if not hasattr(model, "infer_image"):
        raise AttributeError("DepthAnythingV2 model does not expose infer_image()")
    return model


def _infer_depth(model, frame: np.ndarray, input_order: str, model_order: str) -> np.ndarray:
    frame_model = _convert_color(frame, input_order, model_order)
    depth = model.infer_image(frame_model)
    if isinstance(depth, (tuple, list)):
        depth = depth[0]
    if torch is not None and isinstance(depth, torch.Tensor):
        depth = depth.detach().float().cpu().numpy()
    depth = np.asarray(depth, dtype=np.float32)
    if depth.ndim == 3:
        depth = depth.squeeze()
    return depth


def _anchor_depth_batch(
    depth_batch: np.ndarray,
    anchor: Tuple[int, int, int, int],
    anchor_distance_m: float,
) -> np.ndarray:
    if depth_batch.ndim != 3:
        raise ValueError(f"Expected depth batch [T, H, W], got {depth_batch.shape}")
    x1, y1, x2, y2 = anchor
    _, height, width = depth_batch.shape

    x1 = max(0, min(int(x1), width - 1))
    x2 = max(0, min(int(x2), width - 1))
    y1 = max(0, min(int(y1), height - 1))
    y2 = max(0, min(int(y2), height - 1))

    if x1 > x2:
        x1, x2 = x2, x1
    if y1 > y2:
        y1, y2 = y2, y1

    anchor_region = depth_batch[:, y1 : y2 + 1, x1 : x2 + 1]
    if anchor_region.size == 0:
        anchor_mean = np.ones(depth_batch.shape[0], dtype=np.float32)
    else:
        anchor_mean = np.nanmean(anchor_region, axis=(1, 2))
        anchor_mean = np.where(np.isfinite(anchor_mean), anchor_mean, 1.0)
        anchor_mean = np.maximum(anchor_mean, 1e-6)

    scale = anchor_distance_m / anchor_mean
    return depth_batch * scale[:, None, None]


def _parse_anchor(value: str) -> Tuple[int, int, int, int]:
    parts = value.split(",")
    if len(parts) != 4:
        raise ValueError("--anchor must be x1,y1,x2,y2")
    return tuple(int(p.strip()) for p in parts)  # type: ignore[return-value]


def _pick_anchor(args) -> int:
    if cv2 is None:
        raise RuntimeError("opencv-python is required for pick-anchor mode")

    dataset_path = str(Path(args.dataset).resolve())
    root, store = _open_root(dataset_path, mode="r")
    try:
        if "data" not in root:
            raise KeyError("Missing data group in dataset")
        if args.rgb_key not in root["data"]:
            raise KeyError(f"Missing data/{args.rgb_key} in dataset")

        rgb_arr = root["data"][args.rgb_key]
        total = rgb_arr.shape[0]
        frame_idx = args.frame_index
        if frame_idx is None:
            frame_idx = total // 2
        if frame_idx < 0:
            frame_idx = total + frame_idx
        frame_idx = max(0, min(frame_idx, total - 1))

        frame = rgb_arr[frame_idx]
        frame_bgr = _convert_color(frame, args.input_color_order, "bgr")
        height, width = frame_bgr.shape[:2]

        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        image_path = out_dir / f"{Path(dataset_path).stem}_frame_{frame_idx}.png"
        cv2.imwrite(str(image_path), frame_bgr)
        print(f"Saved sample frame: {image_path}")

        if args.no_gui:
            print("No GUI mode enabled; set --anchor manually using the saved frame.")
            return 0

        display_scale = args.display_scale
        if display_scale <= 0:
            raise ValueError("--display-scale must be > 0")
        if display_scale != 1.0:
            disp_size = (int(round(width * display_scale)), int(round(height * display_scale)))
            display = cv2.resize(frame_bgr, disp_size, interpolation=cv2.INTER_LINEAR)
        else:
            display = frame_bgr

        roi = cv2.selectROI("Select anchor ROI", display, fromCenter=False, showCrosshair=True)
        cv2.destroyAllWindows()
        x, y, w, h = [int(v) for v in roi]
        if w == 0 or h == 0:
            raise RuntimeError("Anchor ROI selection canceled or invalid")
        if display_scale != 1.0:
            x = int(round(x / display_scale))
            y = int(round(y / display_scale))
            w = int(round(w / display_scale))
            h = int(round(h / display_scale))
        w = max(1, w)
        h = max(1, h)
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(width - 1, x1 + w - 1), min(height - 1, y1 + h - 1)

        anchors = _load_anchors(args.out)
        anchors[dataset_path] = {
            "anchor_top_left": [x1, y1],
            "anchor_bottom_right": [x2, y2],
            "anchor_distance_m": args.anchor_distance_m,
            "rgb_key": args.rgb_key,
            "frame_index": frame_idx,
        }
        _save_anchors(args.out, anchors)
        print(f"Wrote anchor config: {args.out}")
    finally:
        if store is not None:
            store.close()
    return 0


def _add_depth(args) -> int:
    if torch is None:
        raise RuntimeError("torch is required for add-depth mode")

    device = args.device
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = _load_depth_anything_v2(args.model_type, args.checkpoint, device)
    anchors = _load_anchors(args.anchor_config)

    for dataset_path in args.datasets:
        dataset_path = str(Path(dataset_path).resolve())
        anchor, anchor_distance_m = _resolve_anchor(
            dataset_path,
            anchors,
            args.anchor,
            args.anchor_distance_m,
        )

        root, store = _open_root(dataset_path, mode="r+")
        try:
            if "data" not in root:
                raise KeyError("Missing data group in dataset")
            if args.rgb_key not in root["data"]:
                raise KeyError(f"Missing data/{args.rgb_key} in dataset")

            rgb_arr = root["data"][args.rgb_key]
            if rgb_arr.ndim != 4 or rgb_arr.shape[-1] != 3:
                raise ValueError(f"Expected [T, H, W, 3] RGB array, got {rgb_arr.shape}")

            total = rgb_arr.shape[0]
            height, width = rgb_arr.shape[1], rgb_arr.shape[2]
            if args.max_frames is not None:
                total = min(total, args.max_frames)

            chunk_len = args.chunk_len or (rgb_arr.chunks[0] if rgb_arr.chunks else 1)
            chunks = (chunk_len, height, width, 1)
            compressor = None if args.no_compress else rgb_arr.compressor

            data_group = root["data"]
            tmp_key = f"{args.depth_key}_anchored_tmp"

            if args.depth_key in data_group:
                if args.skip_existing:
                    print(f"Skipping {dataset_path}: data/{args.depth_key} already exists")
                    continue
                if not args.overwrite:
                    raise ValueError(f"Depth key data/{args.depth_key} already exists (use --overwrite)")
                del data_group[args.depth_key]
            if tmp_key in data_group:
                if not args.overwrite:
                    raise ValueError(f"Temp key data/{tmp_key} already exists (use --overwrite)")
                del data_group[tmp_key]

            tmp_arr = data_group.create_dataset(
                tmp_key,
                shape=(total, height, width, 1),
                chunks=chunks,
                dtype=np.float32,
                compressor=compressor,
                overwrite=False,
            )

            print(f"\nProcessing {dataset_path}")
            print(f"  rgb_key={args.rgb_key} depth_key={args.depth_key}")
            print(f"  frames={total} chunk_len={chunk_len} anchor={anchor} distance_m={anchor_distance_m}")

            global_min = np.inf
            global_max = -np.inf

            with torch.inference_mode():
                for start in range(0, total, chunk_len):
                    end = min(start + chunk_len, total)
                    rgb_chunk = rgb_arr[start:end]
                    depth_list = []
                    for i in range(rgb_chunk.shape[0]):
                        depth = _infer_depth(
                            model,
                            rgb_chunk[i],
                            args.input_color_order,
                            args.model_color_order,
                        )
                        depth_list.append(depth)

                    depth_batch = np.stack(depth_list, axis=0).astype(np.float32)
                    depth_batch = np.nan_to_num(depth_batch, nan=0.0, posinf=0.0, neginf=0.0)
                    anchored = _anchor_depth_batch(depth_batch, anchor, anchor_distance_m)
                    global_min = min(global_min, float(np.nanmin(anchored)))
                    global_max = max(global_max, float(np.nanmax(anchored)))
                    tmp_arr[start:end] = anchored[..., None]
                    if args.progress:
                        print(f"  anchored frames {start}:{end} / {total}")

            print(f"  anchored min={global_min:.6f} max={global_max:.6f}")

            depth_arr = data_group.create_dataset(
                args.depth_key,
                shape=(total, height, width, 1),
                chunks=chunks,
                dtype=args.depth_dtype,
                compressor=compressor,
                overwrite=False,
            )

            if args.no_normalize:
                for start in range(0, total, chunk_len):
                    end = min(start + chunk_len, total)
                    anchored = tmp_arr[start:end, ..., 0]
                    depth_arr[start:end] = anchored.astype(args.depth_dtype)[..., None]
                    if args.progress:
                        print(f"  wrote frames {start}:{end} / {total}")
            else:
                denom = global_max - global_min
                for start in range(0, total, chunk_len):
                    end = min(start + chunk_len, total)
                    anchored = tmp_arr[start:end, ..., 0]
                    anchored = np.nan_to_num(anchored, nan=global_min, posinf=global_max, neginf=global_min)
                    if denom > 0:
                        clipped = np.clip(anchored, global_min, global_max)
                        norm = (clipped - global_min) / denom
                    else:
                        norm = np.zeros_like(anchored, dtype=np.float32)
                    depth_arr[start:end] = norm.astype(args.depth_dtype)[..., None]
                    if args.progress:
                        print(f"  normalized frames {start}:{end} / {total}")

            depth_arr.attrs["depth_anything_v2"] = {
                "model_type": args.model_type,
                "checkpoint": str(Path(args.checkpoint).resolve()),
                "input_color_order": args.input_color_order,
                "model_color_order": args.model_color_order,
                "anchor_top_left": [anchor[0], anchor[1]],
                "anchor_bottom_right": [anchor[2], anchor[3]],
                "anchor_distance_m": anchor_distance_m,
                "anchored_min": float(global_min),
                "anchored_max": float(global_max),
                "normalized": not args.no_normalize,
            }

            if not args.keep_temp:
                del data_group[tmp_key]
        finally:
            if store is not None:
                store.close()

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Add Depth Anything V2 depth to zarr datasets.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    pick = subparsers.add_parser("pick-anchor", help="Interactively choose an anchor ROI.")
    pick.add_argument("--dataset", required=True, help="Path to .zarr directory (or .zarr.zip)")
    pick.add_argument("--rgb-key", default="camera", help="RGB key under data/ (default: camera)")
    pick.add_argument(
        "--input-color-order",
        default="rgb",
        choices=["rgb", "bgr"],
        help="Color order stored in the dataset (default: rgb)",
    )
    pick.add_argument("--frame-index", type=int, default=None, help="Frame index to sample (default: middle)")
    pick.add_argument("--out", required=True, help="Anchor JSON output path")
    pick.add_argument(
        "--out-dir",
        default="outputs/depth_anchor_picker",
        help="Directory to save the sample frame",
    )
    pick.add_argument(
        "--display-scale",
        type=float,
        default=4.0,
        help="Scale factor for the ROI selection window (default: 4.0)",
    )
    pick.add_argument("--anchor-distance-m", type=float, default=None, help="Known anchor distance in meters")
    pick.add_argument("--no-gui", action="store_true", help="Skip GUI selection and only save a frame image")

    add = subparsers.add_parser("add-depth", help="Generate and write depth arrays.")
    add.add_argument(
        "--datasets",
        nargs="+",
        required=True,
        help="Paths to .zarr directories (or .zarr.zip)",
    )
    add.add_argument("--rgb-key", default="camera", help="RGB key under data/ (default: camera)")
    add.add_argument("--depth-key", default="camera0_main_depth", help="Depth key to create under data/")
    add.add_argument("--model-type", default="vitb", choices=sorted(MODEL_CONFIGS.keys()))
    add.add_argument("--checkpoint", required=True, help="Path to Depth Anything V2 checkpoint")
    add.add_argument("--device", default=None, help="Torch device (default: cuda if available)")
    add.add_argument(
        "--input-color-order",
        default="rgb",
        choices=["rgb", "bgr"],
        help="Color order stored in the dataset (default: rgb)",
    )
    add.add_argument(
        "--model-color-order",
        default="bgr",
        choices=["rgb", "bgr"],
        help="Color order expected by the model (default: bgr)",
    )
    add.add_argument(
        "--anchor",
        type=_parse_anchor,
        default=None,
        help="Anchor ROI as x1,y1,x2,y2 (overrides --anchor-config)",
    )
    add.add_argument("--anchor-config", default=None, help="Anchor JSON path from pick-anchor")
    add.add_argument("--anchor-distance-m", type=float, default=None, help="Known anchor distance in meters")
    add.add_argument("--chunk-len", type=int, default=None, help="Chunk length along time dimension")
    add.add_argument("--max-frames", type=int, default=None, help="Limit frames for debugging")
    add.add_argument("--depth-dtype", default="float16", help="Depth dtype for output array")
    add.add_argument("--no-normalize", action="store_true", help="Store anchored depth without min/max normalization")
    add.add_argument("--no-compress", action="store_true", help="Disable compression for depth arrays")
    add.add_argument("--keep-temp", action="store_true", help="Keep anchored temp array")
    add.add_argument("--overwrite", action="store_true", help="Overwrite existing depth/temp arrays")
    add.add_argument("--skip-existing", action="store_true", help="Skip datasets that already have depth")
    add.add_argument("--progress", action="store_true", help="Print progress per chunk")

    args = parser.parse_args()
    if args.command == "pick-anchor":
        return _pick_anchor(args)
    if args.command == "add-depth":
        return _add_depth(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
