"""
Utility to convert an existing replay buffer directory (.zarr) into a zip store
compatible with the affordance UNet training pipeline.

What it does:
1) Copies required metadata and fills missing fields (episode/task names, labels).
2) Copies the RGB array (default: data/camera).
3) Builds a multi-channel affordance tensor from a mask array
   (default: data/mask) and writes it as data/keypoint_affordance_maps
   with shape [T, H, W, num_primitives].
4) Writes everything into a .zarr.zip file (ZipStore) expected by the loader.

Usage example:
python build_affordance_zarr.py \\
  --input /path/to/input_dataset.zarr \\
  --output /path/to/output_affordance_dataset.zarr \\
  --rgb-key camera \\
  --mask-key mask \\
  --num-primitives 1
"""

import argparse
import json
import os

import numpy as np
import zarr


def load_zarray_meta(path: str) -> dict:
    with open(os.path.join(path, ".zarray"), "r") as f:
        return json.load(f)


def ensure_group(root: zarr.Group, name: str) -> zarr.Group:
    return root.require_group(name, overwrite=True)


def main():
    parser = argparse.ArgumentParser(description="Convert replay buffer directory store to affordance ZipStore")
    parser.add_argument("--input", required=True, help="Path to source directory .zarr (not zipped)")
    parser.add_argument("--output", required=True, help="Path to output zarr ('.zarr.zip' for ZipStore or directory for DirectoryStore)")
    parser.add_argument("--store-type", choices=["zip", "dir"], default="dir", help="Force store type; defaults to zip if output endswith .zip else dir")
    parser.add_argument("--rgb-key", default="camera", help="Key under data/ containing RGB frames")
    parser.add_argument("--mask-key", default="cotracker", help="Key under data/ containing binary mask")
    parser.add_argument("--num-primitives", type=int, default=1, help="Number of affordance channels to write")
    parser.add_argument("--keep-mask", action="store_true", help="Also copy the raw mask array into output data/")
    args = parser.parse_args()

    src_root = os.path.expanduser(args.input)
    if not os.path.isdir(src_root):
        raise FileNotFoundError(f"Source directory store not found: {src_root}")

    rgb_meta = load_zarray_meta(os.path.join(src_root, "data", args.rgb_key))
    mask_meta = load_zarray_meta(os.path.join(src_root, "data", args.mask_key))

    total_frames, height, width, rgb_channels = rgb_meta["shape"]
    if rgb_channels != 3:
        raise ValueError(f"Expected 3 channels for RGB, found {rgb_channels}")

    if mask_meta["shape"][0] != total_frames or mask_meta["shape"][1:3] != [height, width]:
        raise ValueError(
            f"Mask shape {mask_meta['shape']} is inconsistent with RGB shape {rgb_meta['shape']}"
        )

    # Load episode_ends; small array so safe to read.
    episode_ends = zarr.open(os.path.join(src_root, "meta", "episode_ends"), mode="r")[:]
    if episode_ends[-1] != total_frames:
        raise ValueError(
            f"episode_ends last value {episode_ends[-1]} does not match total frames {total_frames}"
        )

    # Prepare output store
    output_path = os.path.expanduser(args.output)
    store_type = args.store_type
    if store_type is None:
        store_type = "zip" if output_path.endswith(".zip") else "dir"

    if store_type == "zip":
        dst_store = zarr.ZipStore(output_path, mode="w")
    else:
        dst_store = zarr.DirectoryStore(output_path)
    dst_root = zarr.group(dst_store)

    # --- meta ---
    meta_group = ensure_group(dst_root, "meta")

    def copy_meta_array(name: str):
        src_path = os.path.join(src_root, "meta", name)
        if os.path.exists(src_path):
            zarr.copy(
                source=zarr.open(src_path, mode="r"),
                dest=meta_group,
                name=name,
                if_exists="replace",
            )

    # Copy what exists
    for key in ["episode_ends", "episode_attempt", "episode_type", "grasp_success"]:
        copy_meta_array(key)

    # Required meta fields we need to fill if missing
    n_episodes = len(episode_ends)
    if "episode_names" not in meta_group:
        episode_names = np.array([f"episode_{i:04d}" for i in range(n_episodes)], dtype="U32")
        meta_group.array("episode_names", data=episode_names, chunks=episode_names.shape)
    if "task_names" not in meta_group:
        task_names = np.array(["task_0"], dtype="U32")
        meta_group.array("task_names", data=task_names, chunks=task_names.shape)
    if "task_lengths" not in meta_group:
        task_lengths = np.array([total_frames], dtype=np.int64)
        meta_group.array("task_lengths", data=task_lengths, chunks=task_lengths.shape)
    if "task_data_ends" not in meta_group:
        task_data_ends = np.array([total_frames], dtype=np.int64)
        meta_group.array("task_data_ends", data=task_data_ends, chunks=task_data_ends.shape)
    if "task_labels_ends" not in meta_group:
        task_labels_ends = np.array([total_frames], dtype=np.int64)
        meta_group.array("task_labels_ends", data=task_labels_ends, chunks=task_labels_ends.shape)

    # --- labels ---
    ensure_group(dst_root, "labels")  # empty group is acceptable

    # --- data ---
    data_group = ensure_group(dst_root, "data")

    # Copy RGB
    print(f"Copying RGB array data/{args.rgb_key} -> output (this may take a while)...")
    zarr.copy(
        source=zarr.open(os.path.join(src_root, "data", args.rgb_key), mode="r"),
        dest=data_group,
        name=args.rgb_key,
        if_exists="replace",
    )

    # Optionally copy raw mask
    if args.keep_mask:
        print(f"Copying raw mask data/{args.mask_key} -> output ...")
        zarr.copy(
            source=zarr.open(os.path.join(src_root, "data", args.mask_key), mode="r"),
            dest=data_group,
            name=args.mask_key,
            if_exists="replace",
        )

    # Build keypoint/affordance maps from mask
    print("Building keypoint_affordance_maps from mask ...")
    mask_arr = zarr.open(os.path.join(src_root, "data", args.mask_key), mode="r")

    # Determine chunking/compression for the new array
    mask_chunks = mask_arr.chunks
    mask_compressor = mask_arr.compressor
    
    # Handle multi-channel masks: take only spatial chunks (T, H, W)
    if len(mask_chunks) == 4:
        # Mask already has channels: (T, H, W, C)
        kp_chunks = mask_chunks[:3] + (args.num_primitives,)
    elif len(mask_chunks) == 3:
        # Mask is 3D: (T, H, W)
        kp_chunks = mask_chunks + (args.num_primitives,)
    else:
        raise ValueError(f"Unexpected mask chunks dimension: {mask_chunks}")

    kp_arr = data_group.create_dataset(
        "keypoint_affordance_maps",
        shape=(total_frames, height, width, args.num_primitives),
        chunks=kp_chunks,
        dtype=mask_arr.dtype,
        compressor=mask_compressor,
        overwrite=True,
    )

    chunk_len = mask_chunks[0] if isinstance(mask_chunks, tuple) else mask_arr.shape[0]
    for start in range(0, total_frames, chunk_len):
        end = min(start + chunk_len, total_frames)
        chunk = mask_arr[start:end]
        
        # Normalize to 4D: [T, H, W, C]
        if chunk.ndim == 3:
            chunk = chunk[..., None]  # [T, H, W] -> [T, H, W, 1]
        elif chunk.ndim == 2:
            chunk = chunk[..., None]  # [H, W] -> [H, W, 1]
        # chunk.ndim == 4 is already [T, H, W, C]
        
        # Handle num_primitives vs existing channels
        existing_channels = chunk.shape[-1]
        if existing_channels == args.num_primitives:
            # Already has correct number of channels
            kp_arr[start:end] = chunk
        elif args.num_primitives == 1 and existing_channels > 1:
            # Take first channel only
            kp_arr[start:end] = chunk[..., :1]
        elif args.num_primitives > existing_channels:
            # Expand by repeating
            chunk = np.repeat(chunk, args.num_primitives // existing_channels, axis=-1)
            if chunk.shape[-1] < args.num_primitives:
                # Pad if needed
                chunk = np.concatenate([chunk, chunk[..., :args.num_primitives - chunk.shape[-1]]], axis=-1)
            kp_arr[start:end] = chunk
        else:
            # Take first num_primitives channels
            kp_arr[start:end] = chunk[..., :args.num_primitives]

    dst_store.close()
    print(f"Finished. Wrote affordance-ready zarr to: {args.output} (store_type={store_type})")


if __name__ == "__main__":
    main()
