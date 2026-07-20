#!/usr/bin/env python3
"""
Interactive post-CoTracker inspection and episode filtering.

Primary use:
1) Run preprocessing + add_cotracker_to_zarr.
2) Inspect episodes using cotracker visibility quality.
3) Delete bad episodes before building affordance training data.
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import zarr
from matplotlib.widgets import Button


def compute_episode_bounds(episode_ends: np.ndarray, n_frames: int):
    episode_ends = np.asarray(episode_ends).astype(np.int64).flatten()
    if episode_ends.size == 0:
        raise ValueError("No episodes found (meta/episode_ends is empty).")

    last_end = int(episode_ends[-1])
    if last_end == n_frames:
        is_one_indexed = True
        ends_exclusive = episode_ends.copy()
    elif last_end == n_frames - 1:
        is_one_indexed = False
        ends_exclusive = episode_ends + 1
    else:
        raise ValueError(
            "Cannot infer episode indexing format. "
            f"episode_ends[-1]={last_end}, n_frames={n_frames}"
        )

    starts = np.concatenate(([0], ends_exclusive[:-1]))
    lengths = ends_exclusive - starts
    if np.any(lengths <= 0):
        raise ValueError("Invalid episode boundaries detected (non-positive episode length).")

    return starts, ends_exclusive, is_one_indexed


def get_unique_backup_path(zarr_path: Path) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = Path(f"{zarr_path}.backup_{timestamp}")
    if not base.exists():
        return base
    suffix = 1
    while True:
        candidate = Path(f"{base}_{suffix}")
        if not candidate.exists():
            return candidate
        suffix += 1


def close_zarr_store(zarr_obj):
    store = getattr(zarr_obj, "store", None)
    if store is not None and hasattr(store, "close"):
        store.close()


def delete_selected_episodes(zarr_path: Path, episodes_to_delete_0: list[int], chunk_size: int):
    demos_zarr = zarr.open(str(zarr_path), mode="r")
    try:
        if "meta" not in demos_zarr or "episode_ends" not in demos_zarr["meta"]:
            raise ValueError("Dataset missing meta/episode_ends.")
        if "data" not in demos_zarr:
            raise ValueError("Dataset missing data group.")

        data_keys = list(demos_zarr["data"].keys())
        if not data_keys:
            raise ValueError("No arrays found under data/ in zarr dataset.")

        episode_ends_raw = demos_zarr["meta"]["episode_ends"][:]
        n_frames = int(demos_zarr["data"][data_keys[0]].shape[0])
        starts, ends_exclusive, is_one_indexed = compute_episode_bounds(episode_ends_raw, n_frames)

        n_episodes = len(episode_ends_raw)
        episodes_to_delete_0 = sorted(set(episodes_to_delete_0))
        for ep_idx in episodes_to_delete_0:
            if ep_idx < 0 or ep_idx >= n_episodes:
                raise ValueError(f"Episode index {ep_idx} out of range [0, {n_episodes - 1}]")

        keep_mask = np.ones(n_episodes, dtype=bool)
        keep_mask[episodes_to_delete_0] = False
        keep_indices = np.where(keep_mask)[0]
        if len(keep_indices) == 0:
            raise ValueError("Refusing to delete all episodes. Keep at least one episode.")

        episode_lengths = ends_exclusive - starts
        kept_lengths = episode_lengths[keep_mask]
        total_frames_filtered = int(kept_lengths.sum()) if kept_lengths.size else 0

        cumulative = np.cumsum(kept_lengths, dtype=np.int64) if kept_lengths.size else np.array([], dtype=np.int64)
        if is_one_indexed:
            filtered_episode_ends = cumulative.astype(np.asarray(episode_ends_raw).dtype)
        else:
            filtered_episode_ends = (cumulative - 1).astype(np.asarray(episode_ends_raw).dtype)

        print("\nDeletion plan:")
        print(f"  Episodes total: {n_episodes}")
        print(f"  Episodes deleted: {len(episodes_to_delete_0)}")
        print(f"  Episodes kept: {len(keep_indices)}")
        print(f"  Frames original: {n_frames}")
        print(f"  Frames filtered: {total_frames_filtered}")

        temp_dir = Path(tempfile.mkdtemp(prefix="inspect_filter_", dir=str(zarr_path.parent)))
        temp_zarr_path = temp_dir / zarr_path.name
        output_zarr = None
        try:
            output_zarr = zarr.open_group(str(temp_zarr_path), mode="w")
            out_meta = output_zarr.create_group("meta")
            for key in demos_zarr["meta"].keys():
                if key == "episode_ends":
                    continue
                src_meta_arr = demos_zarr["meta"][key]
                if hasattr(src_meta_arr, "shape"):
                    out_meta.create_dataset(key, data=src_meta_arr[:], dtype=src_meta_arr.dtype)

            out_meta.create_dataset("episode_ends", data=filtered_episode_ends, dtype=filtered_episode_ends.dtype)
            out_data = output_zarr.create_group("data")

            for key in data_keys:
                src_arr = demos_zarr["data"][key]
                dest_shape = (total_frames_filtered,) + src_arr.shape[1:]
                src_chunks = src_arr.chunks
                first_dim_chunk = max(1, min(chunk_size, max(total_frames_filtered, 1)))
                if src_chunks is None:
                    chunks = (first_dim_chunk,) + src_arr.shape[1:]
                else:
                    chunks = (min(src_chunks[0], max(total_frames_filtered, 1)),) + tuple(src_chunks[1:])

                dest_arr = out_data.create_dataset(
                    key,
                    shape=dest_shape,
                    chunks=chunks,
                    dtype=src_arr.dtype,
                )

                dest_idx = 0
                for ep_idx in keep_indices:
                    src_start = int(starts[ep_idx])
                    src_end = int(ends_exclusive[ep_idx])
                    n = src_end - src_start
                    if n <= 0:
                        continue
                    dest_arr[dest_idx:dest_idx + n] = src_arr[src_start:src_end]
                    dest_idx += n

                if dest_idx != total_frames_filtered:
                    raise RuntimeError(
                        f"Frame count mismatch while copying data/{key}: copied={dest_idx}, expected={total_frames_filtered}"
                    )

            close_zarr_store(output_zarr)
            backup_path = get_unique_backup_path(zarr_path)
            shutil.move(str(zarr_path), str(backup_path))
            shutil.move(str(temp_zarr_path), str(zarr_path))
            shutil.rmtree(temp_dir, ignore_errors=True)
            return backup_path
        except Exception:
            if output_zarr is not None:
                close_zarr_store(output_zarr)
            if temp_zarr_path.exists():
                shutil.rmtree(temp_zarr_path, ignore_errors=True)
            if temp_dir.exists():
                shutil.rmtree(temp_dir, ignore_errors=True)
            raise
    finally:
        close_zarr_store(demos_zarr)


def remove_frames_without_cotracker(
    zarr_path: Path,
    chunk_size: int = 200,
):
    """
    Remove frames with no CoTracker detection and rebuild episode boundaries.

    Priority of detection signal:
    1) non-empty data/cotracker mask (binary point-exists check)
    2) data/cotracker_tracks has non-zero coordinates (fallback)
    3) data/cotracker_visibility > 0 (fallback, still binary)
    """
    demos_zarr = zarr.open(str(zarr_path), mode="r")
    try:
        if "meta" not in demos_zarr or "episode_ends" not in demos_zarr["meta"]:
            raise ValueError("Dataset missing meta/episode_ends.")
        if "data" not in demos_zarr:
            raise ValueError("Dataset missing data group.")

        data_keys = list(demos_zarr["data"].keys())
        if not data_keys:
            raise ValueError("No arrays found under data/ in zarr dataset.")

        episode_ends_raw = demos_zarr["meta"]["episode_ends"][:]
        n_frames = int(demos_zarr["data"][data_keys[0]].shape[0])
        starts, ends_exclusive, is_one_indexed = compute_episode_bounds(episode_ends_raw, n_frames)
        n_episodes = len(episode_ends_raw)

        data_group = demos_zarr["data"]
        if "cotracker" in data_group:
            cotracker = data_group["cotracker"]
            keep_frame_mask = np.zeros(cotracker.shape[0], dtype=bool)
            probe_chunk = max(1, int(chunk_size))
            for start_idx in range(0, cotracker.shape[0], probe_chunk):
                end_idx = min(start_idx + probe_chunk, cotracker.shape[0])
                batch = np.asarray(cotracker[start_idx:end_idx])
                reduce_axes = tuple(range(1, batch.ndim))
                keep_frame_mask[start_idx:end_idx] = np.any(batch != 0, axis=reduce_axes)
            detection_source = "non-empty cotracker mask"
        elif "cotracker_tracks" in data_group:
            tracks = np.asarray(data_group["cotracker_tracks"][:])
            keep_frame_mask = np.any(np.abs(tracks) > 0, axis=tuple(range(1, tracks.ndim)))
            detection_source = "non-zero cotracker_tracks"
        elif "cotracker_visibility" in data_group:
            visibility = np.asarray(data_group["cotracker_visibility"][:]).reshape(-1)
            keep_frame_mask = visibility > 0
            detection_source = "cotracker_visibility > 0"
        else:
            raise ValueError(
                "No CoTracker detection signal found. Expected data/cotracker, data/cotracker_tracks, or data/cotracker_visibility."
            )

        keep_frame_indices = np.flatnonzero(keep_frame_mask).astype(np.int64)
        if keep_frame_indices.size == 0:
            raise ValueError("No frames satisfy CoTracker detection criteria. Refusing to create empty dataset.")

        keep_episode_indices = []
        kept_lengths = []
        for ep_idx in range(n_episodes):
            ep_start = int(starts[ep_idx])
            ep_end = int(ends_exclusive[ep_idx])
            kept_in_ep = int(np.sum(keep_frame_mask[ep_start:ep_end]))
            if kept_in_ep > 0:
                keep_episode_indices.append(ep_idx)
                kept_lengths.append(kept_in_ep)

        if not keep_episode_indices:
            raise ValueError("All episodes would be removed after frame pruning.")

        keep_episode_indices = np.asarray(keep_episode_indices, dtype=np.int64)
        kept_lengths = np.asarray(kept_lengths, dtype=np.int64)
        total_frames_filtered = int(kept_lengths.sum())
        cumulative = np.cumsum(kept_lengths, dtype=np.int64)
        if is_one_indexed:
            filtered_episode_ends = cumulative.astype(np.asarray(episode_ends_raw).dtype)
        else:
            filtered_episode_ends = (cumulative - 1).astype(np.asarray(episode_ends_raw).dtype)

        print("\nFrame-prune plan:")
        print(f"  Detection source: {detection_source}")
        print(f"  Episodes total: {n_episodes}")
        print(f"  Episodes kept: {len(keep_episode_indices)}")
        print(f"  Episodes removed: {n_episodes - len(keep_episode_indices)}")
        print(f"  Frames original: {n_frames}")
        print(f"  Frames kept: {total_frames_filtered}")
        print(f"  Frames removed: {n_frames - total_frames_filtered}")

        temp_dir = Path(tempfile.mkdtemp(prefix="prune_frames_", dir=str(zarr_path.parent)))
        temp_zarr_path = temp_dir / zarr_path.name
        output_zarr = None
        try:
            output_zarr = zarr.open_group(str(temp_zarr_path), mode="w")
            out_meta = output_zarr.create_group("meta")

            for key in demos_zarr["meta"].keys():
                if key == "episode_ends":
                    continue
                src_meta_arr = demos_zarr["meta"][key]
                if not hasattr(src_meta_arr, "shape"):
                    continue
                meta_data = src_meta_arr[:]
                if getattr(meta_data, "ndim", 0) >= 1 and meta_data.shape[0] == n_episodes:
                    meta_data = meta_data[keep_episode_indices]
                out_meta.create_dataset(key, data=meta_data, dtype=meta_data.dtype)

            out_meta.create_dataset("episode_ends", data=filtered_episode_ends, dtype=filtered_episode_ends.dtype)
            out_data = output_zarr.create_group("data")

            copy_chunk = max(1, int(chunk_size))
            for key in data_keys:
                src_arr = demos_zarr["data"][key]
                dest_shape = (total_frames_filtered,) + src_arr.shape[1:]
                src_chunks = src_arr.chunks
                if src_chunks is None:
                    first_dim_chunk = max(1, min(copy_chunk, max(total_frames_filtered, 1)))
                    chunks = (first_dim_chunk,) + src_arr.shape[1:]
                else:
                    chunks = (min(src_chunks[0], max(total_frames_filtered, 1)),) + tuple(src_chunks[1:])

                dest_arr = out_data.create_dataset(
                    key,
                    shape=dest_shape,
                    chunks=chunks,
                    dtype=src_arr.dtype,
                )

                for dst_start in range(0, total_frames_filtered, copy_chunk):
                    dst_end = min(dst_start + copy_chunk, total_frames_filtered)
                    src_idx = keep_frame_indices[dst_start:dst_end]
                    dest_arr[dst_start:dst_end] = src_arr[src_idx]

            close_zarr_store(output_zarr)
            backup_path = get_unique_backup_path(zarr_path)
            shutil.move(str(zarr_path), str(backup_path))
            shutil.move(str(temp_zarr_path), str(zarr_path))
            shutil.rmtree(temp_dir, ignore_errors=True)

            summary = {
                "detection_source": detection_source,
                "episodes_total": int(n_episodes),
                "episodes_kept": int(len(keep_episode_indices)),
                "episodes_removed": int(n_episodes - len(keep_episode_indices)),
                "frames_original": int(n_frames),
                "frames_kept": int(total_frames_filtered),
                "frames_removed": int(n_frames - total_frames_filtered),
            }
            return backup_path, summary
        except BaseException:
            if output_zarr is not None:
                close_zarr_store(output_zarr)
            if temp_zarr_path.exists():
                shutil.rmtree(temp_zarr_path, ignore_errors=True)
            if temp_dir.exists():
                shutil.rmtree(temp_dir, ignore_errors=True)
            raise
    finally:
        close_zarr_store(demos_zarr)


class EpisodeInspectUI:
    def __init__(self, zarr_path: Path, start_episode: int, metric: str):
        self.zarr_path = zarr_path
        self.zarr_data = zarr.open(str(zarr_path), mode="r")

        if "meta" not in self.zarr_data or "episode_ends" not in self.zarr_data["meta"]:
            raise ValueError("No meta/episode_ends found in zarr dataset.")
        if "data" not in self.zarr_data:
            raise ValueError("No data group found in zarr dataset.")

        data_group = self.zarr_data["data"]
        self.has_gripper = "tracked_gripper_pct" in data_group
        self.has_cotracker_vis = "cotracker_visibility" in data_group

        if metric == "auto":
            self.metric = "cotracker_visibility" if self.has_cotracker_vis else "tracked_gripper_pct"
        else:
            self.metric = metric

        if self.metric == "tracked_gripper_pct" and not self.has_gripper:
            raise ValueError("Metric tracked_gripper_pct requested but data/tracked_gripper_pct is missing.")
        if self.metric == "cotracker_visibility" and not self.has_cotracker_vis:
            raise ValueError("Metric cotracker_visibility requested but data/cotracker_visibility is missing.")

        self.signal = self.zarr_data["data"][self.metric][:].reshape(-1).astype(np.float32)
        self.n_frames = len(self.signal)
        self.episode_ends_raw = self.zarr_data["meta"]["episode_ends"][:]
        self.episode_starts, self.episode_ends_exclusive, self.is_one_indexed = compute_episode_bounds(
            self.episode_ends_raw, self.n_frames
        )

        self.n_episodes = len(self.episode_ends_raw)
        self.current_episode = min(max(start_episode, 0), self.n_episodes - 1)
        self.to_delete = set()
        self.apply_requested = False

    def get_episode_data(self, episode_idx: int):
        start = int(self.episode_starts[episode_idx])
        end = int(self.episode_ends_exclusive[episode_idx])
        values = self.signal[start:end]
        has_data = np.any(values > 0)
        return values, has_data, start, end

    def _toggle_current_episode(self):
        if self.current_episode in self.to_delete:
            self.to_delete.remove(self.current_episode)
        else:
            self.to_delete.add(self.current_episode)
        self.plot_episode(self.current_episode)

    def _next_episode(self):
        if self.current_episode < self.n_episodes - 1:
            self.current_episode += 1
            self.plot_episode(self.current_episode)

    def _prev_episode(self):
        if self.current_episode > 0:
            self.current_episode -= 1
            self.plot_episode(self.current_episode)

    def _clear_selection(self):
        self.to_delete.clear()
        self.plot_episode(self.current_episode)

    def _apply_and_close(self):
        self.apply_requested = True
        plt.close(self.fig)

    def on_key(self, event):
        key = event.key
        if key in ("q", "escape"):
            plt.close(self.fig)
        elif key in ("n", "right"):
            self._next_episode()
        elif key in ("p", "left"):
            self._prev_episode()
        elif key == "d":
            self._toggle_current_episode()
        elif key == "c":
            self._clear_selection()
        elif key in ("x", "enter") and self.to_delete:
            self._apply_and_close()

    def _build_buttons(self):
        ax_prev = self.fig.add_axes([0.08, 0.02, 0.08, 0.06])
        ax_next = self.fig.add_axes([0.17, 0.02, 0.08, 0.06])
        ax_toggle = self.fig.add_axes([0.29, 0.02, 0.14, 0.06])
        ax_clear = self.fig.add_axes([0.45, 0.02, 0.10, 0.06])
        ax_apply = self.fig.add_axes([0.72, 0.02, 0.20, 0.06])
        Button(ax_prev, "Prev").on_clicked(lambda _event: self._prev_episode())
        Button(ax_next, "Next").on_clicked(lambda _event: self._next_episode())
        Button(ax_toggle, "Toggle Delete").on_clicked(lambda _event: self._toggle_current_episode())
        Button(ax_clear, "Clear").on_clicked(lambda _event: self._clear_selection())
        Button(ax_apply, "Apply Delete").on_clicked(lambda _event: self._apply_and_close() if self.to_delete else None)

    def plot_episode(self, episode_idx: int):
        self.ax.clear()
        values, has_data, start, end = self.get_episode_data(episode_idx)
        n_frames = len(values)
        frames = np.arange(n_frames)
        marked = episode_idx in self.to_delete

        if self.metric == "tracked_gripper_pct":
            y = values * 100.0
            ylabel = "Gripper Opening (%)"
            self.ax.axhline(y=100, color="g", linestyle="--", alpha=0.3)
            self.ax.axhline(y=0, color="r", linestyle="--", alpha=0.3)
            stats = f"Mean: {float(np.mean(y)):.1f}% | Std: {float(np.std(y)):.1f}%"
        else:
            y = values * 100.0
            ylabel = "CoTracker Visibility (%)"
            self.ax.axhline(y=50, color="r", linestyle="--", alpha=0.3, label="50% threshold")
            visible_ratio = float(np.mean(values > 0.5)) * 100.0
            stats = f"Visible frames: {visible_ratio:.1f}%"

        if has_data:
            self.ax.plot(frames, y, "b-", linewidth=1.5, label=self.metric)
            self.ax.text(
                0.02,
                0.98,
                stats,
                transform=self.ax.transAxes,
                verticalalignment="top",
                bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
                fontsize=9,
            )
        else:
            self.ax.text(
                0.5,
                0.5,
                "NO TRACKING DATA",
                transform=self.ax.transAxes,
                horizontalalignment="center",
                verticalalignment="center",
                fontsize=20,
                color="red",
                alpha=0.5,
            )

        if marked:
            self.ax.set_facecolor("#ffeeee")
            self.ax.text(
                0.99,
                0.98,
                "MARKED FOR DELETION",
                transform=self.ax.transAxes,
                horizontalalignment="right",
                verticalalignment="top",
                fontsize=10,
                color="#b00020",
                fontweight="bold",
            )

        self.ax.set_xlim(0, max(n_frames - 1, 1))
        self.ax.set_ylim(-5, 105)
        self.ax.set_xlabel("Frame (within episode)", fontsize=11)
        self.ax.set_ylabel(ylabel, fontsize=11)
        self.ax.set_title(
            f"Episode {episode_idx + 1}/{self.n_episodes} | Frames: {start}-{end - 1} ({n_frames} frames)",
            fontsize=12,
            fontweight="bold",
        )
        self.ax.grid(True, alpha=0.3)
        self.ax.legend(loc="upper right", fontsize=8)

        selected = sorted(self.to_delete)
        selected_1_indexed = [idx + 1 for idx in selected]
        preview = ", ".join(str(x) for x in selected_1_indexed[:15]) or "(none)"
        if len(selected_1_indexed) > 15:
            preview += ", ..."
        self.queue_text.set_text(f"Delete queue ({len(selected_1_indexed)}): {preview}")
        self.fig.canvas.draw_idle()

    def run(self):
        self.fig, self.ax = plt.subplots(figsize=(13, 6.8))
        self.fig.subplots_adjust(bottom=0.15, top=0.90)
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self._build_buttons()
        instructions = (
            "Controls: N/Right=Next | P/Left=Prev | D=Toggle Delete | "
            "C=Clear Queue | X/Enter=Apply Delete | Q=Quit"
        )
        self.fig.text(0.5, 0.94, instructions, ha="center", fontsize=10)
        self.queue_text = self.fig.text(0.5, 0.885, "Delete queue (0): (none)", ha="center", fontsize=10)
        self.plot_episode(self.current_episode)
        plt.show()
        close_zarr_store(self.zarr_data)
        return sorted(self.to_delete), self.apply_requested


def run_inspection(zarr_path: Path, start_episode: int = 0, chunk_size: int = 100, metric: str = "auto") -> int:
    if not zarr_path.exists():
        raise FileNotFoundError(f"Zarr path not found: {zarr_path}")

    print(f"Loading dataset: {zarr_path}")
    ui = EpisodeInspectUI(zarr_path=zarr_path, start_episode=start_episode, metric=metric)
    selected_episodes_0, apply_requested = ui.run()

    if not selected_episodes_0:
        print("\nNo episodes selected for deletion. Exiting.")
        return 0
    if not apply_requested:
        print("Deletion was not applied (you quit without pressing Apply Delete / X / Enter).")
        return 0

    selected_episodes_1 = [idx + 1 for idx in selected_episodes_0]
    print(f"\nSelected episodes (1-indexed): {selected_episodes_1}")
    confirm = input('Type "delete" to confirm permanent deletion from dataset: ').strip().lower()
    if confirm != "delete":
        print("Deletion cancelled.")
        return 0

    backup_path = delete_selected_episodes(
        zarr_path=zarr_path,
        episodes_to_delete_0=selected_episodes_0,
        chunk_size=max(1, int(chunk_size)),
    )
    print("\nDone.")
    print(f"Updated dataset: {zarr_path}")
    print(f"Backup saved at: {backup_path}")
    return 0


def main():
    parser = argparse.ArgumentParser(
        description="Inspect post-CoTracker episode quality and delete selected bad episodes."
    )
    parser.add_argument("--zarr-path", type=str, default="./demos.zarr", help="Path to zarr dataset")
    parser.add_argument("--episode", type=int, default=0, help="Starting episode index (0-based)")
    parser.add_argument("--chunk-size", type=int, default=100, help="Chunk size for rewritten arrays")
    parser.add_argument(
        "--metric",
        type=str,
        choices=["auto", "cotracker_visibility", "tracked_gripper_pct"],
        default="auto",
        help="Inspection signal. auto prefers cotracker_visibility if present.",
    )
    args = parser.parse_args()
    raise SystemExit(
        run_inspection(
            zarr_path=Path(args.zarr_path),
            start_episode=int(args.episode),
            chunk_size=int(args.chunk_size),
            metric=args.metric,
        )
    )


if __name__ == "__main__":
    main()
