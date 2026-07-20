#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import zarr

try:
    import streamlit as st
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "streamlit is required. Install with: pip install streamlit"
    ) from exc

from affordance.tools.inspect_filter import delete_selected_episodes, remove_frames_without_cotracker


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Web inspector for CoTracker zarr outputs.")
    parser.add_argument("--zarr-path", required=True, help="Path to zarr dataset.")
    parser.add_argument("--camera-key", default=None, help="Optional camera key override.")
    return parser.parse_args()


@st.cache_resource(show_spinner=False)
def _open_zarr(path: str):
    return zarr.open(path, mode="r")


def _rerun():
    if hasattr(st, "rerun"):
        st.rerun()
    else:  # pragma: no cover - streamlit compatibility
        st.experimental_rerun()


def _frame_to_hwc_uint8(frame: np.ndarray) -> np.ndarray:
    arr = np.asarray(frame)
    if arr.ndim == 3 and arr.shape[0] in (1, 3) and arr.shape[-1] not in (1, 3):
        arr = np.transpose(arr, (1, 2, 0))
    if arr.ndim == 2:
        arr = arr[..., None]
    if arr.ndim != 3:
        raise ValueError(f"Unsupported frame shape: {arr.shape}")

    if arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)

    if arr.dtype != np.uint8:
        arr = np.nan_to_num(arr, nan=0.0, posinf=255.0, neginf=0.0)
        min_v = float(np.min(arr))
        max_v = float(np.max(arr))
        if max_v > min_v:
            arr = (arr - min_v) / (max_v - min_v)
        arr = (arr * 255.0).clip(0, 255).astype(np.uint8)
    return arr


def _draw_point(frame: np.ndarray, x: int, y: int, color: tuple[int, int, int], radius: int = 4):
    h, w = frame.shape[:2]
    x = int(np.clip(x, 0, w - 1))
    y = int(np.clip(y, 0, h - 1))
    yy, xx = np.ogrid[:h, :w]
    mask = (xx - x) ** 2 + (yy - y) ** 2 <= radius ** 2
    frame[mask] = np.asarray(color, dtype=np.uint8)


def _overlay_mask(frame: np.ndarray, mask: np.ndarray, color=(0, 255, 0), alpha: float = 0.35):
    m = np.asarray(mask)
    if m.ndim == 3:
        m = m[..., 0]
    m = m > 0
    if not np.any(m):
        return
    color_arr = np.asarray(color, dtype=np.float32)
    blended = frame[m].astype(np.float32) * (1.0 - alpha) + color_arr * alpha
    frame[m] = blended.astype(np.uint8)


def _autoplay_timing(speed: float, source_fps: float = 30.0, max_ui_fps: float = 8.0) -> tuple[int, float]:
    """
    Compute frame step and sleep interval for autoplay.

    This caps rerun rate to keep Streamlit responsive while approximating target playback speed.
    """
    s = max(float(speed), 0.1)
    target_fps = source_fps * s
    step = max(1, int(np.ceil(target_fps / max_ui_fps)))
    sleep_s = max(1.0 / max_ui_fps, step / target_fps)
    return step, sleep_s


def main():
    args = _parse_args()
    zarr_path = str(Path(args.zarr_path).resolve())

    st.set_page_config(page_title="CoTracker Inspector", layout="wide")
    st.title("CoTracker Web Inspector")
    st.caption(f"Dataset: {zarr_path}")

    root = _open_zarr(zarr_path)
    if "data" not in root or "meta" not in root:
        st.error("Invalid zarr: missing data/meta groups.")
        st.stop()
    if "episode_ends" not in root["meta"]:
        st.error("Invalid zarr: missing meta/episode_ends.")
        st.stop()

    data_group = root["data"]
    keys = list(data_group.keys())
    camera_candidates = [k for k in keys if "camera" in k.lower()]
    if not camera_candidates:
        st.error(f"No camera-like key found. Available keys: {keys}")
        st.stop()

    default_camera = args.camera_key if args.camera_key in camera_candidates else camera_candidates[0]
    camera_key = st.sidebar.selectbox("Camera key", camera_candidates, index=camera_candidates.index(default_camera))

    tracks_key = "cotracker_tracks" if "cotracker_tracks" in data_group else None
    visibility_key = "cotracker_visibility" if "cotracker_visibility" in data_group else None
    mask_key = "cotracker" if "cotracker" in data_group else None

    episode_ends = np.asarray(root["meta"]["episode_ends"][:], dtype=np.int64)
    episode_starts = np.concatenate(([0], episode_ends[:-1]))
    n_episodes = len(episode_ends)

    selection_key = f"bad_episode_selection::{zarr_path}"
    if selection_key not in st.session_state:
        st.session_state[selection_key] = []
    episode_key = f"episode_idx::{zarr_path}"
    frame_key = f"frame_rel::{zarr_path}"
    autoplay_key = f"autoplay::{zarr_path}"
    autoplay_speed_key = f"autoplay_speed::{zarr_path}"
    pending_episode_key = f"pending_episode_idx::{zarr_path}"
    pending_frame_key = f"pending_frame_rel::{zarr_path}"
    if episode_key not in st.session_state:
        st.session_state[episode_key] = 0
    if frame_key not in st.session_state:
        st.session_state[frame_key] = 0
    if autoplay_key not in st.session_state:
        st.session_state[autoplay_key] = False
    if autoplay_speed_key not in st.session_state:
        st.session_state[autoplay_speed_key] = 5.0

    # Apply deferred autoplay navigation before widget instantiation.
    if pending_episode_key in st.session_state:
        st.session_state[episode_key] = int(st.session_state.pop(pending_episode_key))
    if pending_frame_key in st.session_state:
        st.session_state[frame_key] = int(st.session_state.pop(pending_frame_key))

    st.session_state[episode_key] = int(np.clip(st.session_state[episode_key], 0, max(0, n_episodes - 1)))
    ep_idx = st.sidebar.slider(
        "Episode",
        min_value=0,
        max_value=max(0, n_episodes - 1),
        step=1,
        key=episode_key,
    )
    ep_start = int(episode_starts[ep_idx])
    ep_end = int(episode_ends[ep_idx])
    ep_len = ep_end - ep_start
    st.session_state[frame_key] = int(np.clip(st.session_state[frame_key], 0, max(0, ep_len - 1)))
    frame_rel = st.sidebar.slider(
        "Frame (episode-local)",
        min_value=0,
        max_value=max(0, ep_len - 1),
        step=1,
        key=frame_key,
    )
    frame_idx = ep_start + frame_rel
    selected_bad = set(int(x) for x in st.session_state.get(selection_key, []))

    st.sidebar.markdown("### Playback")
    st.sidebar.select_slider(
        "Speed (x)",
        options=[0.5, 1.0, 2.0, 5.0, 10.0],
        key=autoplay_speed_key,
    )
    col_play, col_pause = st.sidebar.columns(2)
    if col_play.button("Play", use_container_width=True):
        st.session_state[autoplay_key] = True
    if col_pause.button("Pause", use_container_width=True):
        st.session_state[autoplay_key] = False
    st.sidebar.write(f"Autoplay: `{'ON' if st.session_state[autoplay_key] else 'OFF'}`")

    st.sidebar.markdown("### Episode QC")
    is_marked_bad = ep_idx in selected_bad
    if st.sidebar.button(
        "Unmark Current Episode" if is_marked_bad else "Mark Current Episode as Bad",
        use_container_width=True,
    ):
        if is_marked_bad:
            selected_bad.remove(ep_idx)
        else:
            selected_bad.add(ep_idx)
        st.session_state[selection_key] = sorted(selected_bad)
        _rerun()

    if st.sidebar.button("Clear All Marks", use_container_width=True):
        st.session_state[selection_key] = []
        _rerun()

    selected_bad = set(int(x) for x in st.session_state.get(selection_key, []))
    selected_bad_sorted = sorted(selected_bad)
    selected_bad_1 = [x + 1 for x in selected_bad_sorted]
    st.sidebar.write(f"Marked bad episodes: `{len(selected_bad_sorted)}`")
    if selected_bad_1:
        preview = ", ".join(str(x) for x in selected_bad_1[:20])
        if len(selected_bad_1) > 20:
            preview += ", ..."
        st.sidebar.caption(f"1-indexed preview: {preview}")
        st.sidebar.download_button(
            "Download Marked List (JSON)",
            data=json.dumps(
                {
                    "zarr_path": zarr_path,
                    "episodes_0_indexed": selected_bad_sorted,
                    "episodes_1_indexed": selected_bad_1,
                },
                indent=2,
            ),
            file_name="bad_episodes.json",
            mime="application/json",
            use_container_width=True,
        )

    st.sidebar.markdown("### Delete Marked Episodes")
    chunk_size = st.sidebar.number_input("Rewrite chunk size", min_value=1, max_value=100000, value=100, step=10)
    confirm_token = st.sidebar.text_input('Type "delete" to confirm')
    delete_disabled = (len(selected_bad_sorted) == 0) or (confirm_token.strip().lower() != "delete")
    if st.sidebar.button("Apply Deletion (with backup)", type="primary", use_container_width=True, disabled=delete_disabled):
        try:
            with st.spinner("Applying deletion plan and rewriting zarr... this can take a few minutes."):
                backup_path = delete_selected_episodes(
                    zarr_path=Path(zarr_path),
                    episodes_to_delete_0=selected_bad_sorted,
                    chunk_size=int(chunk_size),
                )
        except Exception as exc:  # pragma: no cover
            st.sidebar.error(f"Deletion failed: {exc}")
        else:
            st.sidebar.success(f"Deletion complete. Backup: {backup_path}")
            st.session_state[selection_key] = []
            st.cache_resource.clear()
            _rerun()

    st.sidebar.markdown("### Frame Prune")
    st.sidebar.caption("Optional post-inspection step: keep only frames with at least one CoTracker point.")
    prune_chunk_size = st.sidebar.number_input(
        "Prune rewrite chunk size",
        min_value=1,
        max_value=100000,
        value=200,
        step=50,
        key=f"prune_chunk_size::{zarr_path}",
    )
    prune_confirm_token = st.sidebar.text_input(
        'Type "prune" to confirm',
        key=f"prune_confirm::{zarr_path}",
    )
    prune_disabled = prune_confirm_token.strip().lower() != "prune"
    if st.sidebar.button(
        "Prune Empty CoTracker Frames (with backup)",
        type="primary",
        use_container_width=True,
        disabled=prune_disabled,
        key=f"prune_button::{zarr_path}",
    ):
        try:
            with st.spinner("Pruning frames without CoTracker detection... this can take several minutes."):
                backup_path, summary = remove_frames_without_cotracker(
                    zarr_path=Path(zarr_path),
                    chunk_size=int(prune_chunk_size),
                )
        except Exception as exc:  # pragma: no cover
            st.sidebar.error(f"Frame pruning failed: {exc}")
        else:
            st.sidebar.success(
                "Frame pruning complete. "
                f"Kept {summary['frames_kept']}/{summary['frames_original']} frames. "
                f"Backup: {backup_path}"
            )
            st.cache_resource.clear()
            _rerun()

    frame = _frame_to_hwc_uint8(data_group[camera_key][frame_idx])

    vis_value = None
    if visibility_key is not None:
        vis_value = float(np.asarray(data_group[visibility_key][frame_idx]).reshape(-1)[0])

    if mask_key is not None:
        _overlay_mask(frame, data_group[mask_key][frame_idx], color=(0, 255, 0), alpha=0.30)

    if tracks_key is not None:
        xy = np.asarray(data_group[tracks_key][frame_idx]).reshape(-1)
        if xy.size >= 2:
            color = (255, 64, 64) if (vis_value is None or vis_value > 0.5) else (128, 128, 128)
            _draw_point(frame, int(round(float(xy[0]))), int(round(float(xy[1]))), color=color, radius=4)

    col_a, col_b = st.columns([3, 2])
    with col_a:
        st.image(frame, caption=f"Episode {ep_idx} | global frame {frame_idx}", use_container_width=True)
    with col_b:
        st.markdown("### Metadata")
        st.write(f"- episode start/end: `{ep_start}` / `{ep_end}`")
        st.write(f"- episode length: `{ep_len}`")
        st.write(f"- marked bad: `{ep_idx in selected_bad}`")
        if vis_value is not None:
            st.write(f"- cotracker visibility (frame): `{vis_value:.3f}`")
        st.write(f"- keys: `{', '.join(keys)}`")

        if visibility_key is not None:
            vis_curve = np.asarray(data_group[visibility_key][ep_start:ep_end]).reshape(-1)
            visible_ratio = float(np.mean(vis_curve > 0.5) * 100.0) if vis_curve.size else 0.0
            st.write(f"- visibility > 0.5 in this episode: `{visible_ratio:.1f}%`")
            st.markdown("### Visibility Curve")
            st.line_chart(vis_curve)

    if st.session_state[autoplay_key] and n_episodes > 0 and ep_len > 0:
        speed = float(st.session_state[autoplay_speed_key])
        frame_step, sleep_s = _autoplay_timing(speed=speed, source_fps=30.0, max_ui_fps=8.0)
        next_ep = ep_idx
        next_rel = int(frame_rel) + frame_step
        while True:
            cur_len = int(episode_ends[next_ep] - episode_starts[next_ep])
            if cur_len <= 0:
                next_ep = (next_ep + 1) % n_episodes
                next_rel = 0
                continue
            if next_rel < cur_len:
                break
            next_rel -= cur_len
            next_ep = (next_ep + 1) % n_episodes

        st.session_state[pending_episode_key] = int(next_ep)
        st.session_state[pending_frame_key] = int(next_rel)
        time.sleep(sleep_s)
        _rerun()


if __name__ == "__main__":
    main()
