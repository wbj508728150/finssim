"""
Zarr Dataset Adapter for gripper segmentation pipeline.

Handles loading zarr datasets and iterating through episodes
for batch processing without requiring video file conversion.
"""

from pathlib import Path
from typing import Iterator, Tuple, Optional, List
import numpy as np
import zarr


class ZarrEpisodeAdapter:
    """
    Adapter for zarr datasets organized by episodes.
    
    Expects zarr structure:
        data/
            camera: (T_total, H, W, 3)
        meta/
            episode_ends: (N_episodes,)
            episode_names: (N_episodes,)
    """
    
    def __init__(self, zarr_path: str):
        """
        Initialize the zarr adapter.
        
        Args:
            zarr_path: Path to zarr dataset.
        """
        self.zarr_path = Path(zarr_path)
        self._root = None
        self._load()
    
    def _load(self):
        """Load the zarr dataset and validate structure."""
        self._root = zarr.open(str(self.zarr_path), mode='r')
        
        # Validate structure
        if 'data' not in self._root:
            raise ValueError(f"Zarr dataset missing 'data' group: {self.zarr_path}")
        if 'meta' not in self._root:
            raise ValueError(f"Zarr dataset missing 'meta' group: {self.zarr_path}")
        if 'episode_ends' not in self._root['meta']:
            raise ValueError(f"Zarr dataset missing 'meta/episode_ends': {self.zarr_path}")
        
        # Load camera arrays (support both single and dual camera setups)
        # Scan for any camera arrays in 'data' group
        self.cameras = {}
        for key in self._root['data'].keys():
            # Look for camera-related arrays (exclude non-camera data like tracked_gripper_pct)
            if 'camera' in key.lower() or key.startswith('cam_'):
                self.cameras[key] = self._root['data'][key]
        
        if not self.cameras:
            raise ValueError(f"Zarr dataset missing camera arrays in 'data/': {self.zarr_path}. Available keys: {list(self._root['data'].keys())}")
        
        # Load gripper percentage data if available
        self.tracked_gripper_pct = None
        if 'tracked_gripper_pct' in self._root['data']:
            self.tracked_gripper_pct = self._root['data/tracked_gripper_pct']
        
        # Use first available camera for shape/metadata
        self.camera_data = list(self.cameras.values())[0]
        self.episode_ends = self._root['meta/episode_ends'][:]
        
        # Get episode names if available
        if 'episode_names' in self._root['meta']:
            self.episode_names = self._root['meta/episode_names'][:]
        else:
            # Generate default names
            self.episode_names = [f"episode_{i:04d}" for i in range(len(self.episode_ends))]
    
    @property
    def num_episodes(self) -> int:
        """Number of episodes in the dataset."""
        return len(self.episode_ends)
    
    @property
    def total_frames(self) -> int:
        """Total number of frames in the dataset."""
        return self.camera_data.shape[0]
    
    @property
    def frame_shape(self) -> Tuple[int, int, int]:
        """Shape of each frame (H, W, C)."""
        # Camera data is in (T, C, H, W) format, convert to (H, W, C)
        if len(self.camera_data.shape) == 4:
            _, C, H, W = self.camera_data.shape
            return (H, W, C)
        else:
            # Fallback for unexpected formats
            return self.camera_data.shape[1:]
    
    def get_frame_shape(self, camera_key: str) -> Tuple[int, int, int]:
        """Get frame shape (H, W, C) for a specific camera."""
        if camera_key not in self.cameras:
            raise ValueError(f"Camera '{camera_key}' not found. Available: {list(self.cameras.keys())}")
        
        camera_array = self.cameras[camera_key]
        # Camera data is in (T, C, H, W) format, convert to (H, W, C)
        if len(camera_array.shape) == 4:
            _, C, H, W = camera_array.shape
            return (H, W, C)
        else:
            # Fallback for unexpected formats
            return camera_array.shape[1:]
    
    @property
    def available_cameras(self) -> List[str]:
        """List of available camera keys."""
        return list(self.cameras.keys())
    
    def get_original_resolution(self, camera_key: str) -> Tuple[int, int]:
        """
        Get the original MP4 resolution for a camera before zarr resizing.
        
        Args:
            camera_key: Camera identifier ('camera', 'qysea_camera', 'cam_gripper', etc.)
            
        Returns:
            Tuple of (width, height) for the original MP4 resolution.
            
        Note:
            - 'camera' (top camera): 640x480
            - 'qysea_camera' (bottom camera): 864x480
            - 'cam_gripper': 640x480
            - All zarr images are typically resized to 224x224
        """
        if camera_key == 'qysea_camera':
            return (864, 480)
        elif camera_key in ['camera', 'cam_gripper', 'camera_1']:
            return (640, 480)
        else:
            # Default to 640x480 for unknown cameras
            return (640, 480)
    
    def get_episode_range(self, episode_idx: int) -> Tuple[int, int]:
        """
        Get frame range for an episode.
        
        Args:
            episode_idx: Episode index (0-based).
            
        Returns:
            Tuple of (start_frame, end_frame) inclusive.
        """
        if episode_idx < 0 or episode_idx >= self.num_episodes:
            raise ValueError(f"Episode index {episode_idx} out of range [0, {self.num_episodes})")
        
        start_frame = 0 if episode_idx == 0 else int(self.episode_ends[episode_idx - 1])
        end_frame = int(self.episode_ends[episode_idx])
        
        return start_frame, end_frame
    
    def get_episode_frames(self, episode_idx: int, camera_key: Optional[str] = None) -> np.ndarray:
        """
        Extract frames for a specific episode.
        
        Args:
            episode_idx: Episode index (0-based).
            camera_key: Which camera to use ('camera', 'qysea_camera', etc.).
                       If None, uses first available camera.
            
        Returns:
            Numpy array of shape (T, H, W, 3) for the episode.
        """
        # Select camera array
        if camera_key is None:
            camera_array = self.camera_data
        elif camera_key in self.cameras:
            camera_array = self.cameras[camera_key]
        else:
            available = list(self.cameras.keys())
            raise ValueError(f"Camera '{camera_key}' not found. Available: {available}")
        
        start_frame, end_frame = self.get_episode_range(episode_idx)
        frames = camera_array[start_frame:end_frame]
        
        # Convert to numpy array if it's a zarr array
        if isinstance(frames, zarr.Array):
            frames = np.array(frames)
        
        # Convert from (T, C, H, W) to (T, H, W, C) if needed
        if len(frames.shape) == 4 and frames.shape[1] == 3:
            # Transpose from channel-first to channel-last
            frames = np.transpose(frames, (0, 2, 3, 1))
        
        return frames
    
    def get_episode_gripper_pct(self, episode_idx: int) -> Optional[np.ndarray]:
        """
        Extract tracked gripper percentage for a specific episode.
        
        Args:
            episode_idx: Episode index (0-based).
            
        Returns:
            Numpy array of shape (T,) with gripper openness values (1.0=open, 0.0=closed),
            or None if tracked_gripper_pct is not available.
        """
        if self.tracked_gripper_pct is None:
            return None
        
        start_frame, end_frame = self.get_episode_range(episode_idx)
        gripper_pct = self.tracked_gripper_pct[start_frame:end_frame]
        
        # Convert to numpy array and squeeze to 1D
        if isinstance(gripper_pct, zarr.Array):
            gripper_pct = np.array(gripper_pct)
        
        return gripper_pct.squeeze()
    
    def get_episode_name(self, episode_idx: int) -> str:
        """
        Get name for an episode.
        
        Args:
            episode_idx: Episode index (0-based).
            
        Returns:
            Episode name string.
        """
        if episode_idx < 0 or episode_idx >= self.num_episodes:
            raise ValueError(f"Episode index {episode_idx} out of range [0, {self.num_episodes})")
        
        name = self.episode_names[episode_idx]
        # Handle numpy string types
        if isinstance(name, (np.str_, np.bytes_)):
            name = str(name)
        return name
    
    def iter_episodes(
        self,
        start_idx: Optional[int] = None,
        end_idx: Optional[int] = None,
        min_frames: int = 0,
        camera_key: Optional[str] = None,
    ) -> Iterator[Tuple[int, str, np.ndarray]]:
        """
        Iterate through episodes.
        
        Args:
            start_idx: Start episode index (inclusive). None = start from beginning.
            end_idx: End episode index (exclusive). None = go to end.
            min_frames: Minimum number of frames required for an episode.
            
        Yields:
            Tuples of (episode_idx, episode_name, frames_array).
        """
        start = start_idx if start_idx is not None else 0
        end = end_idx if end_idx is not None else self.num_episodes
        
        for episode_idx in range(start, end):
            start_frame, end_frame = self.get_episode_range(episode_idx)
            num_frames = end_frame - start_frame
            
            if num_frames < min_frames:
                continue
            
            episode_name = self.get_episode_name(episode_idx)
            frames = self.get_episode_frames(episode_idx, camera_key=camera_key)
            
            yield episode_idx, episode_name, frames
    
    def get_episode_info(self) -> List[dict]:
        """
        Get information about all episodes.
        
        Returns:
            List of dicts with episode metadata.
        """
        info = []
        for episode_idx in range(self.num_episodes):
            start_frame, end_frame = self.get_episode_range(episode_idx)
            info.append({
                'episode_idx': episode_idx,
                'episode_name': self.get_episode_name(episode_idx),
                'start_frame': start_frame,
                'end_frame': end_frame,
                'num_frames': end_frame - start_frame,
            })
        return info
    
    def __repr__(self) -> str:
        """String representation."""
        H, W, C = self.frame_shape
        return (
            f"ZarrEpisodeAdapter({self.zarr_path.name})\n"
            f"  Episodes: {self.num_episodes}\n"
            f"  Total frames: {self.total_frames}\n"
            f"  Frame shape: {H}x{W}x{C}"
        )
