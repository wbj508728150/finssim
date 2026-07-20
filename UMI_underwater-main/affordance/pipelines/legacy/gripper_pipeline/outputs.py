"""
Output writers for the gripper segmentation pipeline.

Handles writing pipeline results to various formats:
- Zarr: Binary masks for tracking data
- JSON: Openness values and state info
- Video: Visualization overlays
"""

import json
import os
import shutil
from pathlib import Path
from typing import List, Optional, Dict, Any, Tuple

import cv2
import numpy as np
import zarr

from .models import GripperStreak, StateInfo, TrackingResult, MaskTrackingResult, TrackingResults
from .streak_processors.base import StreakProcessorResult
from .stages.base import PipelineContext


class ZarrWriter:
    """
    Writes tracking results to zarr format.

    Output format: (T, H, W, 2) boolean array
    - Channel 0: Pick phase tracking
    - Channel 1: Place phase tracking (if available)
    """

    def __init__(self, output_dir: str):
        """
        Initialize the zarr writer.

        Args:
            output_dir: Directory to write zarr files to.
        """
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def write(
        self,
        video_path: str,
        streak_results: List[StreakProcessorResult],
        name: str = "right_keypoint.zarr",
    ) -> str:
        """
        Write tracking results to zarr.

        Args:
            video_path: Path to source video (for dimensions).
            streak_results: List of streak processing results.
            name: Name of the zarr file.

        Returns:
            Path to the created zarr file.
        """
        # Get video dimensions
        cap = cv2.VideoCapture(video_path)
        T = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()

        zarr_path = os.path.join(self.output_dir, name)
        if os.path.exists(zarr_path):
            shutil.rmtree(zarr_path)

        root = zarr.open(zarr_path, mode='w')
        binary_masks = root.create_dataset(
            'binary_masks',
            shape=(T, H, W, 2),
            chunks=(1, H, W, 2),
            dtype=bool
        )

        # Write tracking data
        for result in streak_results:
            if result.has_tracking:
                self._write_point_tracking(binary_masks, result, T, H, W)
            elif result.has_mask:
                self._write_mask_tracking(binary_masks, result, T)

        # Add metadata
        tracking_mode = 'mask' if any(r.has_mask for r in streak_results) else 'point'
        root.attrs.update({
            'shape': (T, H, W, 2),
            'pick_channel': 0,
            'place_channel': 1,
            'total_frames': T,
            'num_streaks': len(streak_results),
            'frame_shape': (H, W),
            'tracking_mode': tracking_mode,
        })

        print(f"Saved zarr to: {os.path.abspath(zarr_path)}")
        return zarr_path

    def _write_point_tracking(
        self,
        binary_masks: zarr.Array,
        result: StreakProcessorResult,
        T: int,
        H: int,
        W: int,
    ):
        """Write point-based tracking to zarr."""
        tracking = result.tracking_result
        streak = result.streak
        T_pick = tracking.pred_tracks.shape[1]

        for t in range(T_pick):
            global_t = streak.start_idx + t
            if global_t < T and tracking.pred_visible[0, t]:
                x, y = tracking.pred_tracks[0, t]
                x, y = int(round(x)), int(round(y))
                if 0 <= x < W and 0 <= y < H:
                    frame_data = binary_masks[global_t]
                    frame_data[y, x, 0] = True
                    binary_masks[global_t] = frame_data

    def _write_mask_tracking(
        self,
        binary_masks: zarr.Array,
        result: StreakProcessorResult,
        T: int,
    ):
        """Write mask-based tracking to zarr."""
        mask_result = result.mask_result
        for frame_idx, mask in mask_result.masks.items():
            if frame_idx < T:
                frame_data = binary_masks[frame_idx]
                frame_data[:, :, 0] = np.logical_or(frame_data[:, :, 0], mask)
                binary_masks[frame_idx] = frame_data

    def write_multi_tracker(
        self,
        video_path: str,
        streaks: List[GripperStreak],
        tracking_results: TrackingResults,
        use_tapnet: bool = False,
        use_cotracker: bool = False,
        use_sam: bool = False,
        name: str = "right_keypoint.zarr",
    ) -> str:
        """
        Write tracking results from multiple trackers to zarr with separate arrays.

        Structure:
        - tapnet: shape (T, H, W, 2) - channel 0 = pick, channel 1 = place
        - cotracker: shape (T, H, W, 2) - channel 0 = pick, channel 1 = place
        - sam: shape (T, H, W, 1) - channel 0 = object mask

        Args:
            video_path: Path to source video (for dimensions).
            streaks: List of gripper streaks.
            tracking_results: Combined tracking results from all methods.
            use_tapnet: Whether TAPNet tracking was enabled.
            use_cotracker: Whether CoTracker3 tracking was enabled.
            use_sam: Whether SAM2 mask tracking was enabled.
            name: Name of the zarr file.

        Returns:
            Path to the created zarr file.
        """
        # Get video dimensions
        cap = cv2.VideoCapture(video_path)
        T = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()

        zarr_path = os.path.join(self.output_dir, name)
        if os.path.exists(zarr_path):
            shutil.rmtree(zarr_path)

        root = zarr.open(zarr_path, mode='w')

        # Create separate arrays for each enabled tracking method
        tapnet_masks = None
        cotracker_masks = None
        sam_masks = None

        if use_tapnet:
            tapnet_masks = root.create_dataset(
                'tapnet',
                shape=(T, H, W, 2),
                chunks=(1, H, W, 2),
                dtype=bool
            )

        if use_cotracker:
            cotracker_masks = root.create_dataset(
                'cotracker',
                shape=(T, H, W, 2),
                chunks=(1, H, W, 2),
                dtype=bool
            )

        if use_sam:
            sam_masks = root.create_dataset(
                'sam',
                shape=(T, H, W, 1),
                chunks=(1, H, W, 1),
                dtype=bool
            )

        # Write TAPNet point tracking data
        if use_tapnet and tracking_results.tapnet_results:
            self._write_point_results(
                tapnet_masks, streaks, tracking_results.tapnet_results, T, H, W
            )

        # Write CoTracker3 point tracking data
        if use_cotracker and tracking_results.cotracker_results:
            self._write_point_results(
                cotracker_masks, streaks, tracking_results.cotracker_results, T, H, W
            )

        # Write SAM2 mask tracking data
        if use_sam and tracking_results.mask_results:
            self._write_mask_results(sam_masks, tracking_results.mask_results, T)

        # Build tracking modes list
        tracking_modes = []
        if use_tapnet:
            tracking_modes.append('tapnet')
        if use_cotracker:
            tracking_modes.append('cotracker')
        if use_sam:
            tracking_modes.append('sam')

        # Add root metadata
        root.attrs.update({
            'total_frames': T,
            'num_streaks': len(streaks),
            'frame_shape': (H, W),
            'tracking_modes': tracking_modes,
        })

        # Add array-specific metadata
        if use_tapnet:
            root['tapnet'].attrs.update({
                'shape': (T, H, W, 2),
                'channel_0': 'pick_supervision',
                'channel_1': 'place_supervision',
            })

        if use_cotracker:
            root['cotracker'].attrs.update({
                'shape': (T, H, W, 2),
                'channel_0': 'pick_supervision',
                'channel_1': 'place_supervision',
            })

        if use_sam:
            root['sam'].attrs.update({
                'shape': (T, H, W, 1),
                'channel_0': 'object_mask',
            })

        print(f"Saved multi-tracker zarr to: {os.path.abspath(zarr_path)}")
        return zarr_path    
    def write_multi_tracker_from_array(
        self,
        frames_array: np.ndarray,
        streaks: List[GripperStreak],
        tracking_results: TrackingResults,
        use_tapnet: bool = False,
        use_cotracker: bool = False,
        use_sam: bool = False,
        name: str = "right_keypoint.zarr",
    ) -> str:
        """
        Write tracking results from multiple trackers to zarr with separate arrays.
        Uses pre-loaded frame array instead of video file for dimensions.

        Structure:
        - tapnet: shape (T, H, W, 2) - channel 0 = pick, channel 1 = place
        - cotracker: shape (T, H, W, 2) - channel 0 = pick, channel 1 = place
        - sam: shape (T, H, W, 1) - channel 0 = object mask

        Args:
            frames_array: Frame array (T, H, W, 3) for dimensions.
            streaks: List of gripper streaks.
            tracking_results: Combined tracking results from all methods.
            use_tapnet: Whether TAPNet tracking was enabled.
            use_cotracker: Whether CoTracker3 tracking was enabled.
            use_sam: Whether SAM2 mask tracking was enabled.
            name: Name of the zarr file.

        Returns:
            Path to the created zarr file.
        """
        # Get dimensions from array
        T, H, W, C = frames_array.shape

        zarr_path = os.path.join(self.output_dir, name)
        if os.path.exists(zarr_path):
            shutil.rmtree(zarr_path)

        root = zarr.open(zarr_path, mode='w')

        # Create separate arrays for each enabled tracking method
        tapnet_masks = None
        cotracker_masks = None
        sam_masks = None

        if use_tapnet:
            tapnet_masks = root.create_dataset(
                'tapnet',
                shape=(T, H, W, 2),
                chunks=(1, H, W, 2),
                dtype=bool
            )

        if use_cotracker:
            cotracker_masks = root.create_dataset(
                'cotracker',
                shape=(T, H, W, 2),
                chunks=(1, H, W, 2),
                dtype=bool
            )

        if use_sam:
            sam_masks = root.create_dataset(
                'sam',
                shape=(T, H, W, 1),
                chunks=(1, H, W, 1),
                dtype=bool
            )

        # Write TAPNet point tracking data
        if use_tapnet and tracking_results.tapnet_results:
            self._write_point_results(
                tapnet_masks, streaks, tracking_results.tapnet_results, T, H, W
            )

        # Write CoTracker3 point tracking data
        if use_cotracker and tracking_results.cotracker_results:
            self._write_point_results(
                cotracker_masks, streaks, tracking_results.cotracker_results, T, H, W
            )

        # Write SAM2 mask tracking data
        if use_sam and tracking_results.mask_results:
            self._write_mask_results(sam_masks, tracking_results.mask_results, T)

        # Build tracking modes list
        tracking_modes = []
        if use_tapnet:
            tracking_modes.append('tapnet')
        if use_cotracker:
            tracking_modes.append('cotracker')
        if use_sam:
            tracking_modes.append('sam')

        # Add root metadata
        root.attrs.update({
            'total_frames': T,
            'num_streaks': len(streaks),
            'frame_shape': (H, W),
            'tracking_modes': tracking_modes,
        })

        # Add array-specific metadata
        if use_tapnet:
            root['tapnet'].attrs.update({
                'shape': (T, H, W, 2),
                'channel_0': 'pick_supervision',
                'channel_1': 'place_supervision',
            })

        if use_cotracker:
            root['cotracker'].attrs.update({
                'shape': (T, H, W, 2),
                'channel_0': 'pick_supervision',
                'channel_1': 'place_supervision',
            })

        if use_sam:
            root['sam'].attrs.update({
                'shape': (T, H, W, 1),
                'channel_0': 'object_mask',
            })

        print(f"Saved zarr to: {os.path.abspath(zarr_path)}")
        return zarr_path
    def _write_point_results(
        self,
        masks: zarr.Array,
        streaks: List[GripperStreak],
        results: List[TrackingResult],
        T: int,
        H: int,
        W: int,
    ):
        """Write point tracking results to zarr array, channel 0 (pick)."""
        for streak, result in zip(streaks, results):
            pred_tracks = result.pred_tracks
            pred_visible = result.pred_visible

            # Flatten to get the actual track data
            # pred_tracks can be (1, T, 2), (N, T, 2), or (T, 2)
            # pred_visible can be (1, T), (N, T), or (T,)
            pred_tracks = np.asarray(pred_tracks)
            pred_visible = np.asarray(pred_visible)

            # For single-point tracking, extract the first point's track
            if pred_tracks.ndim == 3:
                pred_tracks = pred_tracks[0]  # (T, 2)
            if pred_visible.ndim == 2:
                pred_visible = pred_visible[0]  # (T,)

            # Ensure pred_visible is 1D and matches pred_tracks length
            pred_visible = pred_visible.flatten()

            T_pick = pred_tracks.shape[0]
            T_vis = len(pred_visible)

            for t in range(T_pick):
                global_t = streak.start_idx + t
                # Check visibility if we have visibility data for this frame
                is_visible = pred_visible[t] if t < T_vis else True
                if global_t < T and is_visible:
                    x, y = pred_tracks[t]
                    x, y = int(round(x)), int(round(y))
                    if 0 <= x < W and 0 <= y < H:
                        frame_data = masks[global_t]
                        frame_data[y, x, 0] = True
                        masks[global_t] = frame_data

    def _write_mask_results(
        self,
        masks: zarr.Array,
        mask_results: List[MaskTrackingResult],
        T: int,
    ):
        """Write mask tracking results to zarr array, channel 0."""
        for mask_result in mask_results:
            for frame_idx, mask in mask_result.masks.items():
                if frame_idx < T:
                    frame_data = masks[frame_idx]
                    frame_data[:, :, 0] = np.logical_or(frame_data[:, :, 0], mask)
                    masks[frame_idx] = frame_data


class JsonWriter:
    """
    Writes state info to JSON format.
    """

    def __init__(self, output_dir: str):
        """
        Initialize the JSON writer.

        Args:
            output_dir: Directory to write JSON files to.
        """
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def write(
        self,
        openness_values: List[float],
        state_info: StateInfo,
        name: str = "gripper_openness.json",
    ) -> str:
        """
        Write openness and state info to JSON.

        Args:
            openness_values: Per-frame openness values.
            state_info: State detection results.
            name: Name of the JSON file.

        Returns:
            Path to the created JSON file.
        """
        json_path = os.path.join(self.output_dir, name)

        data = {
            "openness_per_frame": openness_values,
            "num_frames": len(openness_values),
            "states": state_info.states,
            "closed_frames": state_info.closed_frames,
            "closed_segments": state_info.closed_segments,
        }

        with open(json_path, 'w') as f:
            json.dump(data, f, indent=2)

        print(f"Saved JSON to: {os.path.abspath(json_path)}")
        return json_path

    def write_closed_frames(
        self,
        closed_frames: List[int],
        name: str = "gripper_closed_frames.txt",
    ) -> str:
        """
        Write closed frame indices to text file.

        Args:
            closed_frames: List of frame indices where gripper is closed.
            name: Name of the text file.

        Returns:
            Path to the created text file.
        """
        txt_path = os.path.join(self.output_dir, name)

        with open(txt_path, 'w') as f:
            f.write(','.join(map(str, closed_frames)))

        return txt_path


class VisualizationWriter:
    """
    Writes visualization videos with tracking overlays.
    """

    STATE_COLORS = {
        'open': (0, 255, 0),      # Green
        'closing': (0, 165, 255),  # Orange
        'closed': (0, 0, 255),     # Red
        'opening': (255, 255, 0),  # Yellow
    }

    def __init__(self, output_dir: str):
        """
        Initialize the visualization writer.

        Args:
            output_dir: Directory to write videos to.
        """
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def write(
        self,
        video_path: str,
        zarr_path: str,
        state_info: StateInfo,
        openness_values: List[float],
        streaks: List[GripperStreak],
        streak_results: List[StreakProcessorResult],
        name: Optional[str] = None,
    ) -> str:
        """
        Write visualization video.

        Args:
            video_path: Path to source video.
            zarr_path: Path to zarr with tracking data.
            state_info: State detection results.
            openness_values: Per-frame openness values.
            streaks: List of streaks.
            streak_results: List of streak processing results.
            name: Name of output video. Defaults to {video_name}_tracking_vis.mp4.

        Returns:
            Path to the created video.
        """
        video_name = Path(video_path).stem
        if name is None:
            # Determine if mask or point tracking
            is_mask = any(r.has_mask for r in streak_results)
            suffix = "_mask_tracking_vis.mp4" if is_mask else "_tracking_vis.mp4"
            name = f"{video_name}{suffix}"

        output_path = os.path.join(self.output_dir, name)

        # Check if mask or point tracking
        is_mask_tracking = any(r.has_mask for r in streak_results)

        if is_mask_tracking:
            self._write_mask_visualization(
                video_path, zarr_path, state_info, openness_values,
                streaks, streak_results, output_path
            )
        else:
            self._write_point_visualization(
                video_path, zarr_path, state_info, openness_values,
                streaks, streak_results, output_path
            )

        print(f"Saved visualization to: {os.path.abspath(output_path)}")
        return output_path

    def _write_point_visualization(
        self,
        video_path: str,
        zarr_path: str,
        state_info: StateInfo,
        openness_values: List[float],
        streaks: List[GripperStreak],
        streak_results: List[StreakProcessorResult],
        output_path: str,
    ):
        """Write point-based tracking visualization."""
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        root = zarr.open(zarr_path, mode='r')
        binary_masks = root['binary_masks']

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (W, H))

        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Draw state info
            self._draw_state_info(frame, frame_idx, state_info, openness_values, W)

            # Draw tracked points
            if frame_idx < binary_masks.shape[0]:
                mask_data = binary_masks[frame_idx]
                pick_points = np.where(mask_data[:, :, 0])
                for y, x in zip(pick_points[0], pick_points[1]):
                    cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)
                    cv2.circle(frame, (x, y), 5, (0, 0, 0), 1)

            # Draw streak labels
            self._draw_streak_labels(frame, frame_idx, streaks, streak_results, W)

            out.write(frame)
            frame_idx += 1

        cap.release()
        out.release()

    def _write_mask_visualization(
        self,
        video_path: str,
        zarr_path: str,
        state_info: StateInfo,
        openness_values: List[float],
        streaks: List[GripperStreak],
        streak_results: List[StreakProcessorResult],
        output_path: str,
    ):
        """Write mask-based tracking visualization."""
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        root = zarr.open(zarr_path, mode='r')
        binary_masks = root['binary_masks']

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (W, H))

        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Draw state info
            self._draw_state_info(frame, frame_idx, state_info, openness_values, W)

            # Draw object mask as semi-transparent overlay
            if frame_idx < binary_masks.shape[0]:
                mask_data = binary_masks[frame_idx]
                pick_mask = mask_data[:, :, 0]

                if pick_mask.any():
                    overlay = frame.copy()
                    overlay[pick_mask] = [0, 255, 0]
                    frame = cv2.addWeighted(frame, 0.7, overlay, 0.3, 0)

                    contours, _ = cv2.findContours(
                        pick_mask.astype(np.uint8),
                        cv2.RETR_EXTERNAL,
                        cv2.CHAIN_APPROX_SIMPLE
                    )
                    cv2.drawContours(frame, contours, -1, (0, 255, 0), 2)

            # Draw streak labels and prompt points
            self._draw_streak_labels(frame, frame_idx, streaks, streak_results, W)

            # Draw prompt points for mask tracking
            for i, result in enumerate(streak_results):
                if result.has_mask and frame_idx == result.mask_result.prompt_frame_idx:
                    px, py = result.mask_result.prompt_point
                    cv2.circle(frame, (int(px), int(py)), 8, (255, 0, 255), -1)
                    cv2.circle(frame, (int(px), int(py)), 8, (0, 0, 0), 2)

            out.write(frame)
            frame_idx += 1

        cap.release()
        out.release()

    def _draw_state_info(
        self,
        frame: np.ndarray,
        frame_idx: int,
        state_info: StateInfo,
        openness_values: List[float],
        W: int,
    ):
        """Draw state info overlay on frame."""
        if frame_idx < len(state_info.states):
            state = state_info.states[frame_idx]
            openness = openness_values[frame_idx] if frame_idx < len(openness_values) else 1.0
            color = self.STATE_COLORS.get(state, (255, 255, 255))

            cv2.rectangle(frame, (10, 10), (200, 70), (0, 0, 0), -1)
            cv2.putText(frame, f"State: {state}", (20, 35),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            cv2.putText(frame, f"Openness: {openness:.2f}", (20, 55),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        cv2.putText(frame, f"Frame: {frame_idx}", (W - 150, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    def _draw_streak_labels(
        self,
        frame: np.ndarray,
        frame_idx: int,
        streaks: List[GripperStreak],
        streak_results: List[StreakProcessorResult],
        W: int,
    ):
        """Draw streak labels on frame."""
        for i, streak in enumerate(streaks):
            if frame_idx == streak.first_closed_idx:
                cv2.putText(frame, "GRASP", (W // 2 - 50, 50),
                           cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
            elif frame_idx == streak.last_closed_idx:
                cv2.putText(frame, "RELEASE", (W // 2 - 70, 50),
                           cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 3)

            # Draw seed info for point tracking
            if i < len(streak_results):
                result = streak_results[i]
                if result.has_tracking:
                    tracking = result.tracking_result
                    if frame_idx == tracking.seed_frame_idx:
                        cv2.putText(frame, "SEED", (W // 2 - 40, 50),
                                   cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 3)
                        x1, y1, x2, y2 = tracking.seed_box
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 0), 2)

    def write_combined(
        self,
        video_path: str,
        zarr_path: str,
        state_info: StateInfo,
        openness_values: List[float],
        streaks: List[GripperStreak],
        tracking_results: TrackingResults,
        use_tapnet: bool = False,
        use_cotracker: bool = False,
        use_sam: bool = False,
        name: Optional[str] = None,
    ) -> str:
        """
        Write visualization video showing all enabled tracking methods.

        Colors:
        - TAPNet: Green circles
        - CoTracker3: Magenta circles
        - SAM2 mask: Blue overlay

        Args:
            video_path: Path to source video.
            zarr_path: Path to zarr with tracking data.
            state_info: State detection results.
            openness_values: Per-frame openness values.
            streaks: List of gripper streaks.
            tracking_results: Combined tracking results from all methods.
            use_tapnet: Whether TAPNet tracking was enabled.
            use_cotracker: Whether CoTracker3 tracking was enabled.
            use_sam: Whether SAM2 mask tracking was enabled.
            name: Name of output video. Defaults to {video_name}_tracking_vis.mp4.

        Returns:
            Path to the created video.
        """
        video_name = Path(video_path).stem
        if name is None:
            name = f"{video_name}_tracking_vis.mp4"

        output_path = os.path.join(self.output_dir, name)

        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        root = zarr.open(zarr_path, mode='r')

        # Load arrays based on what's available
        tapnet_masks = root['tapnet'] if 'tapnet' in root else None
        cotracker_masks = root['cotracker'] if 'cotracker' in root else None
        sam_masks = root['sam'] if 'sam' in root else None

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (W, H))

        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Draw state info
            self._draw_state_info(frame, frame_idx, state_info, openness_values, W)

            # Draw TAPNet point tracking (green circles)
            if tapnet_masks is not None and frame_idx < tapnet_masks.shape[0]:
                tapnet_data = tapnet_masks[frame_idx]
                point_mask = tapnet_data[:, :, 0]
                points = np.where(point_mask)
                for y, x in zip(points[0], points[1]):
                    cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)
                    cv2.circle(frame, (x, y), 5, (0, 0, 0), 1)

            # Draw CoTracker3 point tracking (magenta circles)
            if cotracker_masks is not None and frame_idx < cotracker_masks.shape[0]:
                cotracker_data = cotracker_masks[frame_idx]
                point_mask = cotracker_data[:, :, 0]
                points = np.where(point_mask)
                for y, x in zip(points[0], points[1]):
                    cv2.circle(frame, (x, y), 5, (255, 0, 255), -1)
                    cv2.circle(frame, (x, y), 5, (0, 0, 0), 1)

            # Draw SAM mask tracking (blue overlay)
            if sam_masks is not None and frame_idx < sam_masks.shape[0]:
                sam_data = sam_masks[frame_idx]
                obj_mask = sam_data[:, :, 0]
                if obj_mask.any():
                    overlay = frame.copy()
                    overlay[obj_mask] = [255, 100, 0]  # Blue-ish
                    frame = cv2.addWeighted(frame, 0.7, overlay, 0.3, 0)

                    contours, _ = cv2.findContours(
                        obj_mask.astype(np.uint8),
                        cv2.RETR_EXTERNAL,
                        cv2.CHAIN_APPROX_SIMPLE
                    )
                    cv2.drawContours(frame, contours, -1, (255, 100, 0), 2)

            # Draw streak labels
            for i, streak in enumerate(streaks):
                if frame_idx == streak.first_closed_idx:
                    cv2.putText(frame, "GRASP", (W // 2 - 50, 50),
                               cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
                elif frame_idx == streak.last_closed_idx:
                    cv2.putText(frame, "RELEASE", (W // 2 - 70, 50),
                               cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 3)

                # Draw seed info for point tracking
                if use_tapnet and i < len(tracking_results.tapnet_results):
                    result = tracking_results.tapnet_results[i]
                    if frame_idx == result.seed_frame_idx:
                        cv2.putText(frame, "SEED", (W // 2 - 40, 50),
                                   cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 3)
                        x1, y1, x2, y2 = result.seed_box
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 0), 2)

                # Draw prompt point for mask tracking
                if use_sam and i < len(tracking_results.mask_results):
                    result = tracking_results.mask_results[i]
                    if frame_idx == result.prompt_frame_idx:
                        px, py = result.prompt_point
                        cv2.circle(frame, (int(px), int(py)), 8, (255, 0, 255), -1)
                        cv2.circle(frame, (int(px), int(py)), 8, (0, 0, 0), 2)

            # Draw legend
            self._draw_legend(frame, H, tapnet_masks, cotracker_masks, sam_masks)

            out.write(frame)
            frame_idx += 1

        cap.release()
        out.release()
        print(f"Saved combined visualization to: {os.path.abspath(output_path)}")
        return output_path

    def _draw_legend(
        self,
        frame: np.ndarray,
        H: int,
        tapnet_masks: Optional[zarr.Array],
        cotracker_masks: Optional[zarr.Array],
        sam_masks: Optional[zarr.Array],
    ):
        """Draw tracker legend on frame."""
        legend_y = H - 80
        legend_offset = 0

        if tapnet_masks is not None:
            cv2.circle(frame, (20, legend_y + legend_offset), 5, (0, 255, 0), -1)
            cv2.putText(frame, "TAPNet", (35, legend_y + legend_offset + 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            legend_offset += 20

        if cotracker_masks is not None:
            cv2.circle(frame, (20, legend_y + legend_offset), 5, (255, 0, 255), -1)
            cv2.putText(frame, "CoTracker3", (35, legend_y + legend_offset + 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            legend_offset += 20

        if sam_masks is not None:
            cv2.rectangle(frame, (15, legend_y + legend_offset - 5),
                         (25, legend_y + legend_offset + 5), (255, 100, 0), -1)
            cv2.putText(frame, "SAM mask", (35, legend_y + legend_offset + 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)


class OutputWriter:
    """
    Unified output writer that combines all output formats.

    Usage:
        writer = OutputWriter(output_dir)
        writer.write(context)
    """

    def __init__(self, output_dir: str):
        """
        Initialize the output writer.

        Args:
            output_dir: Directory to write all outputs to.
        """
        self.output_dir = output_dir
        self.zarr_writer = ZarrWriter(output_dir)
        self.json_writer = JsonWriter(output_dir)
        self.vis_writer = VisualizationWriter(output_dir)

    def write(
        self,
        context: PipelineContext,
        generate_visualization: bool = True,
    ) -> PipelineContext:
        """
        Write all outputs from pipeline context.

        Args:
            context: Pipeline context with all results.
            generate_visualization: Whether to generate visualization video.

        Returns:
            Updated context with output paths.
        """
        if not context.top_video_path:
            raise ValueError("top_video_path required for output")

        # Write zarr
        if context.streak_results:
            context.zarr_path = self.zarr_writer.write(
                context.top_video_path,
                context.streak_results,
            )

        # Write JSON
        if context.state_info and context.openness_values:
            context.json_path = self.json_writer.write(
                context.openness_values,
                context.state_info,
            )
            context.closed_frames_path = self.json_writer.write_closed_frames(
                context.state_info.closed_frames,
            )

        # Write visualization
        if generate_visualization and context.zarr_path:
            context.visualization_path = self.vis_writer.write(
                context.top_video_path,
                context.zarr_path,
                context.state_info,
                context.openness_values,
                context.streaks,
                context.streak_results,
            )

        return context
