"""
CoTracker3 Inference Server for point tracking.

Handles loading CoTracker3, tracking points through video segments,
and managing the pick supervision workflow.

CoTracker3 is a point tracking model from Meta that tracks any pixel
across video frames, handling occlusions and out-of-view scenarios.
"""

import sys
from typing import Dict, Optional, Tuple

import numpy as np
import torch

# Add Modular-Preprocessing for utilities (optional - only needed for load_video)
import os
try:
    modular_preprocessing_path = os.path.join(os.path.dirname(__file__), '..', '..', 'Modular-Preprocessing')
    sys.path.insert(0, os.path.abspath(modular_preprocessing_path))
    from utils import Utils
except ImportError:
    Utils = None

from .base_point_tracker import BasePointTrackerServer
from ..config import CoTrackerConfig
from ..models import TrackingResult, GripperStreak


class CoTrackerInferenceServer(BasePointTrackerServer):
    """
    Inference server for CoTracker3 point tracking.

    Tracks points through video using the CoTracker3 model,
    supporting both online and offline modes.

    Uses torch.hub to load the model, which auto-downloads weights.
    """

    def __init__(
        self,
        config: Optional[CoTrackerConfig] = None,
        device: Optional[str] = None,
    ):
        """
        Initialize the CoTracker3 inference server.

        Args:
            config: CoTracker configuration.
            device: Device to run inference on.
        """
        super().__init__(device)
        self.config = config or CoTrackerConfig()
        self.utils = Utils() if Utils is not None else None

    @property
    def seed_frames_before_grasp(self) -> int:
        """Number of frames before grasp to seed points."""
        return self.config.seed_frames_before_grasp

    def load(self) -> None:
        """Load the CoTracker3 model via torch.hub."""
        if self._is_loaded:
            return

        print(f"Loading CoTracker3 model (mode={self.config.mode})...")

        if self.config.mode == "online":
            self._model = torch.hub.load(
                "facebookresearch/co-tracker",
                "cotracker3_online"
            )
        else:
            self._model = torch.hub.load(
                "facebookresearch/co-tracker",
                "cotracker3_offline"
            )

        self._model.to(self.device).eval()
        self._is_loaded = True
        print("CoTracker3 model loaded.")

    def run(
        self,
        video: np.ndarray,
        seed_points: np.ndarray,
        seed_frame_idx: int = 0,
        direction: str = "forward",
    ) -> Dict[str, np.ndarray]:
        """
        Run CoTracker3 tracking on a video segment.

        For long videos (>max_chunk_frames), processes in overlapping chunks
        to manage GPU memory usage.

        Args:
            video: Video frames as numpy array (T, H, W, 3).
            seed_points: Points to track, shape (N, 2) as (x, y).
            seed_frame_idx: Frame index where points are seeded.
            direction: "forward" or "backward" tracking.

        Returns:
            Dict with 'pred_tracks' (N, T, 2) and 'pred_visible' (N, T).
        """
        if direction == "backward":
            video = video[::-1].copy()
            # After reversing, seed point is at frame 0 (was at seed_frame_idx in original)
            seed_frame_idx = 0

        T = len(video)
        max_frames = self.config.max_chunk_frames

        # If video is short enough, process in one go
        if T <= max_frames:
            return self._run_single_chunk(video, seed_points, seed_frame_idx, direction)

        # For long videos, process in chunks with overlapping windows
        return self._run_chunked(video, seed_points, seed_frame_idx, direction, max_frames)

    def _run_single_chunk(
        self,
        video: np.ndarray,
        seed_points: np.ndarray,
        seed_frame_idx: int,
        direction: str,
    ) -> Dict[str, np.ndarray]:
        """Run tracking on a single chunk that fits in memory."""
        # Convert video to tensor: (T, H, W, 3) -> (1, T, 3, H, W)
        video_tensor = torch.from_numpy(video).permute(0, 3, 1, 2).unsqueeze(0).float()
        video_tensor = video_tensor.to(self.device)

        # Prepare queries: (1, N, 3) where each row is (frame_idx, x, y)
        N = len(seed_points)
        queries = torch.zeros(1, N, 3, device=self.device)
        queries[0, :, 0] = seed_frame_idx
        queries[0, :, 1] = torch.from_numpy(seed_points[:, 0].astype(np.float32))
        queries[0, :, 2] = torch.from_numpy(seed_points[:, 1].astype(np.float32))

        with torch.inference_mode():
            if self.config.mode == "online":
                pred_tracks, pred_visibility = self._run_online(video_tensor, queries)
            else:
                pred_tracks, pred_visibility = self._model(
                    video_tensor,
                    queries=queries,
                )

        # Convert outputs: (1, T, N, 2) -> (N, T, 2)
        pred_tracks = pred_tracks[0].permute(1, 0, 2).cpu().numpy()
        pred_visibility = pred_visibility[0].permute(1, 0).cpu().numpy()

        # Free GPU memory
        del video_tensor, queries
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if direction == "backward":
            pred_tracks = pred_tracks[:, ::-1, :].copy()
            pred_visibility = pred_visibility[:, ::-1].copy()

        return {
            "pred_tracks": pred_tracks,
            "pred_visible": pred_visibility,
        }

    def _run_chunked(
        self,
        video: np.ndarray,
        seed_points: np.ndarray,
        seed_frame_idx: int,
        direction: str,
        max_frames: int,
    ) -> Dict[str, np.ndarray]:
        """
        Run tracking on a long video by processing in overlapping chunks.

        Strategy:
        1. First chunk starts at seed_frame_idx and goes forward to end of video
        2. Each subsequent chunk overlaps with the previous by `overlap` frames
        3. Re-seed each chunk at the overlap position using tracked coordinates
        4. If seed_frame_idx > 0, also track backward from seed to start

        Note: The video is already reversed if direction=="backward" (done in run()),
        so we always process forward here. The final reversal at the end restores
        the original temporal order.
        """
        T = len(video)
        N = len(seed_points)
        overlap = min(20, max_frames // 4)  # Overlap between chunks for continuity

        # Initialize output arrays
        all_tracks = np.zeros((N, T, 2), dtype=np.float32)
        all_visible = np.zeros((N, T), dtype=np.float32)

        # Track forward from seed frame to end
        if seed_frame_idx < T:
            forward_video = video[seed_frame_idx:]
            forward_tracks, forward_visible = self._track_direction(
                forward_video, seed_points, max_frames, overlap
            )
            all_tracks[:, seed_frame_idx:, :] = forward_tracks
            all_visible[:, seed_frame_idx:] = forward_visible

        # Track backward from seed frame to start (if seed frame is not at start)
        if seed_frame_idx > 0:
            # Reverse video from start to seed frame (inclusive)
            backward_video = video[:seed_frame_idx + 1][::-1].copy()
            # Seed points are at position 0 in the reversed video (which is seed_frame_idx in original)
            backward_tracks, backward_visible = self._track_direction(
                backward_video, seed_points, max_frames, overlap
            )
            # Reverse back and store (excluding the seed frame which we already have)
            backward_tracks = backward_tracks[:, ::-1, :]
            backward_visible = backward_visible[:, ::-1]
            all_tracks[:, :seed_frame_idx, :] = backward_tracks[:, :seed_frame_idx, :]
            all_visible[:, :seed_frame_idx] = backward_visible[:, :seed_frame_idx]

        if direction == "backward":
            all_tracks = all_tracks[:, ::-1, :].copy()
            all_visible = all_visible[:, ::-1].copy()

        return {
            "pred_tracks": all_tracks,
            "pred_visible": all_visible,
        }

    def _track_direction(
        self,
        video: np.ndarray,
        seed_points: np.ndarray,
        max_frames: int,
        overlap: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Track points through a video segment using chunked processing.

        Always tracks forward from frame 0 (where seed_points are located).

        Args:
            video: Video segment (T, H, W, 3)
            seed_points: Initial point positions (N, 2)
            max_frames: Maximum frames per chunk
            overlap: Number of overlapping frames between chunks

        Returns:
            Tuple of (tracks, visibility) both with shape (N, T, ...)
        """
        T = len(video)
        N = len(seed_points)

        if T <= max_frames:
            # Short enough to process in one go
            result = self._run_single_chunk(video, seed_points, 0, "forward")
            return result["pred_tracks"], result["pred_visible"]

        # Initialize output
        all_tracks = np.zeros((N, T, 2), dtype=np.float32)
        all_visible = np.zeros((N, T), dtype=np.float32)

        current_positions = seed_points.copy()
        processed_up_to = 0

        while processed_up_to < T:
            # Determine chunk boundaries
            chunk_start = max(0, processed_up_to - overlap) if processed_up_to > 0 else 0
            chunk_end = min(chunk_start + max_frames, T)
            chunk = video[chunk_start:chunk_end]

            # Seed index within chunk
            if processed_up_to == 0:
                local_seed_idx = 0
            else:
                # Seed at the overlap region start
                local_seed_idx = processed_up_to - chunk_start

            # Run tracking
            chunk_result = self._run_single_chunk(chunk, current_positions, local_seed_idx, "forward")
            chunk_tracks = chunk_result["pred_tracks"]
            chunk_visible = chunk_result["pred_visible"]

            # Copy new frames (those after processed_up_to)
            for t in range(chunk_tracks.shape[1]):
                global_t = chunk_start + t
                if global_t >= processed_up_to and global_t < T:
                    all_tracks[:, global_t, :] = chunk_tracks[:, t, :]
                    all_visible[:, global_t] = chunk_visible[:, t]

            # Update for next iteration
            processed_up_to = chunk_end
            current_positions = chunk_tracks[:, -1, :].copy()

        return all_tracks, all_visible

    def _run_online(
        self,
        video: torch.Tensor,
        queries: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Run CoTracker3 in online (streaming) mode.

        Args:
            video: Video tensor (1, T, C, H, W).
            queries: Query points (1, N, 3).

        Returns:
            Tuple of (pred_tracks, pred_visibility).
        """
        T = video.shape[1]

        # Initialize with first chunk
        self._model(
            video_chunk=video[:, :self._model.step * 2],
            is_first_step=True,
            queries=queries,
        )

        # Process remaining chunks
        pred_tracks = None
        pred_visibility = None

        for ind in range(0, T - self._model.step, self._model.step):
            end_idx = min(ind + self._model.step * 2, T)
            pred_tracks, pred_visibility = self._model(
                video_chunk=video[:, ind:end_idx]
            )

        return pred_tracks, pred_visibility

    def _track_forward_select_best(
        self,
        video_segment: np.ndarray,
        seed_points: np.ndarray,
        target_centroid: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Track multiple points forward and select the best one.

        Uses CoTracker3's multi-point tracking and then selects the point
        closest to target_centroid at the final frame.
        """
        # Track from seed frame (frame 0) to grasp frame (last frame)
        result = self.run(
            video_segment,
            seed_points,
            seed_frame_idx=0,
            direction="forward",
        )

        # Select best point at grasp frame (last frame)
        final_positions = result["pred_tracks"][:, -1, :]  # (N, 2)
        final_visible = result["pred_visible"][:, -1]  # (N,)

        # Compute distances to target centroid
        distances = np.linalg.norm(final_positions - target_centroid, axis=1)

        # Penalize non-visible points
        distances[~final_visible.astype(bool)] = np.inf

        best_idx = np.argmin(distances)
        chosen_point = final_positions[best_idx].copy()

        # Extract single best track
        best_track = result["pred_tracks"][best_idx]  # (T, 2)
        best_visible = result["pred_visible"][best_idx]  # (T,)

        return best_track, best_visible, chosen_point

    def _track_single_point_backward(
        self,
        video_segment: np.ndarray,
        seed_point: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Track a single point backward through the video segment.

        The seed_point is at the last frame of video_segment.
        Returns trajectory in forward temporal order.
        
        Uses the reverse-track-reverse approach: reverse video, track forward
        from frame 0, then reverse results back.
        """
        T = len(video_segment)
        print(f"      Reversing video ({T} frames) and tracking forward from frame 0")
        
        # Reverse the video so seed frame becomes frame 0
        video_reversed = video_segment[::-1].copy()
        
        # Track forward through reversed video (seed at frame 0)
        backward_result = self.run(
            video_reversed,
            seed_point.reshape(1, 2),
            seed_frame_idx=0,  # Seed at frame 0 of reversed video
            direction="forward",  # Track forward through reversed video
        )

        # Reverse results back to forward temporal order
        track = backward_result["pred_tracks"][0, ::-1, :].copy()  # (T, 2)
        visible = backward_result["pred_visible"][0, ::-1].copy()  # (T,)
        
        # Count visible frames
        num_visible = np.sum(visible > 0.5)
        print(f"      Backward tracking complete: {num_visible}/{T} frames visible")

        return track, visible

    def load_video(self, video_path: str) -> np.ndarray:
        """
        Load video frames from file.

        Args:
            video_path: Path to video file.

        Returns:
            Video as numpy array (T, H, W, 3) in RGB format.
        """
        if self.utils is None:
            raise ImportError(
                "Modular-Preprocessing not found. Install it or pass numpy arrays directly via run()."
            )
        return self.utils.load_data(video_path)

    def track_place_supervision(
        self,
        video: np.ndarray,
        streak: GripperStreak,
        grid_size: int = 10,
    ) -> TrackingResult:
        """
        Run place supervision tracking using CoTracker3 with grid sampling.

        Seeds a grid of points and tracks forward during the closed phase,
        filtering for high-motion points.

        Args:
            video: Full video as numpy array (T, H, W, 3).
            streak: GripperStreak defining the pick-place cycle.
            grid_size: Grid size for point sampling (grid_size x grid_size).

        Returns:
            TrackingResult with high-motion point trajectories.
        """
        # Extract forward segment (closed phase only)
        forward_segment = video[streak.first_closed_idx:streak.last_closed_idx + 1]
        T_fwd = len(forward_segment)
        H, W = forward_segment.shape[1:3]

        if T_fwd == 0:
            return TrackingResult.empty(0)

        # Use CoTracker's built-in grid sampling
        # Convert to tensor: (T, H, W, 3) -> (1, T, 3, H, W)
        video_tensor = torch.from_numpy(forward_segment).permute(0, 3, 1, 2).unsqueeze(0).float()
        video_tensor = video_tensor.to(self.device)

        print(f"    Using CoTracker grid tracking with grid_size={grid_size}")

        with torch.inference_mode():
            if self.config.mode == "offline":
                pred_tracks, pred_visibility = self._model(
                    video_tensor,
                    grid_size=grid_size,
                )
            else:
                # Online mode with grid
                self._model(
                    video_chunk=video_tensor[:, :self._model.step * 2],
                    is_first_step=True,
                    grid_size=grid_size,
                )

                pred_tracks = None
                pred_visibility = None

                for ind in range(0, T_fwd - self._model.step, self._model.step):
                    end_idx = min(ind + self._model.step * 2, T_fwd)
                    pred_tracks, pred_visibility = self._model(
                        video_chunk=video_tensor[:, ind:end_idx]
                    )

        # Convert: (1, T, N, 2) -> (N, T, 2)
        tracks = pred_tracks[0].permute(1, 0, 2).cpu().numpy()
        visible = pred_visibility[0].permute(1, 0).cpu().numpy()

        # Filter for high-motion points
        # Calculate total displacement for each point
        displacements = np.linalg.norm(tracks[:, -1, :] - tracks[:, 0, :], axis=1)
        min_displacement = 0.20 * H  # At least 20% of image height

        high_motion_mask = displacements > min_displacement
        high_idx = np.where(high_motion_mask)[0]

        print(f"    Found {len(high_idx)} high-motion points")

        if len(high_idx) > 0:
            high_tracks = tracks[high_idx]
            high_visible = visible[high_idx]

            # Generate seed points for metadata
            # Create a grid of points in the image
            y_coords = np.linspace(0, H - 1, grid_size)
            x_coords = np.linspace(0, W - 1, grid_size)
            xx, yy = np.meshgrid(x_coords, y_coords)
            seed_points = np.stack([xx.flatten(), yy.flatten()], axis=1)

            return TrackingResult(
                pred_tracks=high_tracks,
                pred_visible=high_visible,
                seed_points=seed_points,
                chosen_point=high_tracks[0, 0] if len(high_tracks) > 0 else np.zeros(2),
                seed_frame_idx=streak.first_closed_idx,
                seed_box=(0, 0, W, H)  # Full image as seed box
            )
        else:
            return TrackingResult.empty(T_fwd)
