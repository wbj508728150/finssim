"""
Multi-primitive affordance training dataset for new replay buffer format.
Handles current view + goal view inputs from replay buffer episodes.
"""

import torch
import numpy as np
from pathlib import Path
import zarr
from torch.utils.data import Dataset
import logging
from typing import Dict, Optional
import random

from umi_day.common.replay_buffer import ReplayBuffer
def _strip_data_prefix(key: Optional[str]) -> Optional[str]:
    if key is None:
        return None
    key = str(key).strip()
    if key.startswith("data/"):
        return key[len("data/"):]
    return key


class _SimpleReplayBuffer:
    """Minimal replay-buffer-like adapter for raw zarr datasets."""

    def __init__(self, group):
        if "data" not in group or "meta" not in group or "episode_ends" not in group["meta"]:
            raise ValueError("Raw zarr fallback requires data/, meta/, and meta/episode_ends.")
        self._group = group

    def keys(self):
        return list(self._group["data"].keys())

    def __getitem__(self, key):
        return self._group["data"][key]

    @property
    def episode_ends(self):
        return self._group["meta"]["episode_ends"]


SUPPORTED_GOAL_SAMPLING_STRATEGIES = {
    "episode_end",
    "episode_random",
    "episode_future",
    "goal_end_random",
    "random",
}


class MultiPrimitiveTrainDataset(Dataset):
    """
    Dataset for training multi-primitive affordance models using new replay buffer format.
    
    Input: concatenated current view + goal view based on input type
    - RGB+RGB: [6, H, W] 
    - depth+depth: [2, H, W]
    Output: multi-channel affordance maps [num_primitives, H, W]
    
    Uses episode boundaries from replay buffer meta data for goal sampling.
    """
    
    def __init__(
        self,
        dataset_path: str,
        input_type: str = 'rgb',
        input_key: str = None,
        depth_normalization: dict = None,
        validation: bool = False,
        validation_ratio: float = 0.2,
        repeat: int = 1,
        seed: int = 42,
        goal_sampling_strategy: str = 'episode_end',  # 'episode_end', 'episode_random', 'episode_future', 'goal_end_random', 'random'
        num_primitives: int = None,
        cfg = None,  # Full config object for augmentation
        skip_keypoints: bool = False,  # Skip loading keypoints for inference-only mode
        load_into_memory: bool = False,  # If True, copy full replay buffer into RAM
        resize_to: tuple = None,  # If provided, resize images to this resolution (H, W)
        use_prev_affordance: bool = False,  # Compatibility flag; not used in public pipeline
        future_horizon_frames: int = 50,  # Goal sampling window
    ):
        """
        Args:
            dataset_path: Path to replay buffer .zarr file
            input_type: 'rgb' or 'depth'
            validation: Whether this is for validation
            validation_ratio: Ratio of episodes for validation
            repeat: Repeat factor for training data
            seed: Random seed
            goal_sampling_strategy: How to sample goal images within episodes
            num_primitives: Expected number of primitive channels (will validate against data)
            cfg: Full config object for augmentation (like in train_affordance.py)
            skip_keypoints: Skip loading keypoints for inference-only mode
            resize_to: Optional (H, W) tuple to resize images (e.g., (112, 112))
        """
        self.dataset_path = Path(dataset_path)
        self.resize_to = resize_to
        self.input_type = input_type
        self.depth_normalization = depth_normalization
        self.validation = validation
        self.validation_ratio = validation_ratio
        self.repeat = repeat
        self.seed = seed
        self.goal_sampling_strategy = goal_sampling_strategy
        cfg_horizon = cfg.get("future_horizon_frames", future_horizon_frames) if cfg is not None else future_horizon_frames
        self.future_horizon_frames = int(cfg_horizon)
        if self.future_horizon_frames <= 0:
            raise ValueError("future_horizon_frames must be >= 1.")
        cfg_goal_window = cfg.get("goal_end_window_frames", 50) if cfg is not None else 50
        self.goal_end_window_frames = int(cfg_goal_window)
        if self.goal_end_window_frames <= 0:
            raise ValueError("goal_end_window_frames must be >= 1.")
        if self.goal_sampling_strategy not in SUPPORTED_GOAL_SAMPLING_STRATEGIES:
            raise ValueError(
                f"Unknown goal_sampling_strategy '{self.goal_sampling_strategy}'. "
                f"Supported: {sorted(SUPPORTED_GOAL_SAMPLING_STRATEGIES)}"
            )
        self.num_primitives = num_primitives  # Store expected number for validation
        self.cfg = cfg  # Store config for augmentation
        self.skip_keypoints = skip_keypoints  # Whether to skip keypoint loading
        self.load_into_memory = load_into_memory
        self.use_prev_affordance = bool(use_prev_affordance)
        self.input_key_override = _strip_data_prefix(input_key)
        if self.input_key_override is None and cfg is not None:
            self.input_key_override = _strip_data_prefix(cfg.get("input_key"))
        self.target_key_override = _strip_data_prefix(cfg.get("target_key")) if cfg is not None else None
        self.depth_norm_enabled = False
        self.depth_norm_scale = 1.0
        self.depth_norm_shift = 0.0
        self.depth_norm_clamp = True

        # Load replay buffer
        self._load_replay_buffer()
        self._resolve_depth_normalization()

        # Only discover and validate primitives if not skipping keypoints
        if not self.skip_keypoints:
            self._discover_primitives()
            self._validate_primitive_channels()  # New validation method
        elif self.num_primitives is None:
            raise ValueError("skip_keypoints=True requires num_primitives to be specified")

        self._load_episode_boundaries()
        self._create_episode_splits()

    def _read_depth_attrs(self, dataset_path: Path, key: str) -> dict:
        path_str = str(dataset_path)
        if path_str.endswith(".zip"):
            store = zarr.ZipStore(path_str, mode='r')
            try:
                root = zarr.group(store=store)
                data_group = root['data'] if 'data' in root else root
                if key not in data_group:
                    raise KeyError(f"Depth key '{key}' not found in zarr data group.")
                return dict(data_group[key].attrs)
            finally:
                store.close()

        root = zarr.open(path_str, mode='r')
        data_group = root['data'] if 'data' in root else root
        if key not in data_group:
            raise KeyError(f"Depth key '{key}' not found in zarr data group.")
        return dict(data_group[key].attrs)

    def _extract_depth_stats(self, stats: dict) -> tuple[float, float, bool]:
        if "anchored_min" in stats and "anchored_max" in stats:
            return stats["anchored_min"], stats["anchored_max"], stats.get("normalized", False)
        for value in stats.values():
            if isinstance(value, dict) and "anchored_min" in value and "anchored_max" in value:
                return value["anchored_min"], value["anchored_max"], value.get("normalized", False)
        raise ValueError("anchored_min/anchored_max not found in depth zattrs")

    def _resolve_depth_normalization(self):
        if self.input_type != 'depth':
            return
        if not self.depth_normalization:
            return
        if not self.depth_normalization.get('enabled', True):
            return

        global_min = self.depth_normalization.get('global_min', None)
        global_max = self.depth_normalization.get('global_max', None)
        if global_min is None or global_max is None:
            logging.warning("Depth normalization enabled but global_min/max missing; skipping.")
            return

        global_min = float(global_min)
        global_max = float(global_max)
        global_range = global_max - global_min
        if global_range <= 0:
            raise ValueError(
                f"Invalid global depth range: global_min={global_min}, global_max={global_max}"
            )

        dataset_key = str(self.dataset_path)
        per_dataset = self.depth_normalization.get('per_dataset', {})
        stats = per_dataset.get(dataset_key, None)
        if stats is None:
            try:
                stats = self._read_depth_attrs(self.dataset_path, self.base_key)
            except Exception as e:
                logging.warning(
                    "Depth normalization enabled but failed to read zattrs for %s: %s",
                    self.dataset_path,
                    e,
                )
                return

        try:
            anchored_min, anchored_max, normalized = self._extract_depth_stats(stats)
        except ValueError:
            logging.warning(
                "Depth normalization enabled but anchored_min/max missing for %s; skipping.",
                self.dataset_path,
            )
            return

        anchored_min = float(anchored_min)
        anchored_max = float(anchored_max)
        if anchored_max <= anchored_min:
            raise ValueError(
                f"Invalid anchored depth range for {self.dataset_path}: "
                f"anchored_min={anchored_min}, anchored_max={anchored_max}"
            )

        if normalized:
            local_range = anchored_max - anchored_min
            self.depth_norm_scale = local_range / global_range
            self.depth_norm_shift = (anchored_min - global_min) / global_range
        else:
            self.depth_norm_scale = 1.0 / global_range
            self.depth_norm_shift = -global_min / global_range

        self.depth_norm_clamp = bool(self.depth_normalization.get('clamp', True))
        self.depth_norm_enabled = True

    def _apply_depth_normalization(self, frame: torch.Tensor) -> torch.Tensor:
        frame = frame.float() * self.depth_norm_scale + self.depth_norm_shift
        if self.depth_norm_clamp:
            frame = torch.clamp(frame, 0.0, 1.0)
        return frame

    def _load_replay_buffer(self):
        """Load the replay buffer from zarr file."""
        if not self.dataset_path.exists():
            raise FileNotFoundError(f"Dataset not found: {self.dataset_path}")

        self._store = None

        # Optionally load everything into RAM (may be large)
        if self.load_into_memory:
            try:
                if str(self.dataset_path).endswith(".zip"):
                    src_store = zarr.ZipStore(str(self.dataset_path), mode='r')
                else:
                    src_store = zarr.DirectoryStore(str(self.dataset_path))
                self.replay_buffer = ReplayBuffer.copy_from_store(
                    src_store=src_store,
                    store=zarr.MemoryStore()
                )
            except (AssertionError, KeyError, ValueError):
                logging.warning(
                    "ReplayBuffer memory-load schema requirements not met for %s; "
                    "falling back to raw zarr streaming mode.",
                    self.dataset_path,
                )
                self.load_into_memory = False
        else:
            # Stream from disk (ZipStore or DirectoryStore)
            if str(self.dataset_path).endswith(".zip"):
                self._store = zarr.ZipStore(str(self.dataset_path), mode='r')
                group = zarr.group(store=self._store)
            else:
                group = zarr.open(str(self.dataset_path), mode='r')
            try:
                self.replay_buffer = ReplayBuffer.create_from_group(group)
            except (AssertionError, KeyError, ValueError):
                logging.warning(
                    "ReplayBuffer schema requirements not met for %s; using raw zarr fallback adapter.",
                    self.dataset_path,
                )
                self.replay_buffer = _SimpleReplayBuffer(group)

        # If memory-load was requested but fell back, initialize streaming mode.
        if self.load_into_memory is False and not hasattr(self, "replay_buffer"):
            if str(self.dataset_path).endswith(".zip"):
                self._store = zarr.ZipStore(str(self.dataset_path), mode='r')
                group = zarr.group(store=self._store)
            else:
                group = zarr.open(str(self.dataset_path), mode='r')
            try:
                self.replay_buffer = ReplayBuffer.create_from_group(group)
            except (AssertionError, KeyError, ValueError):
                self.replay_buffer = _SimpleReplayBuffer(group)
        
        # Discover available image keys
        self.image_keys = {}
        self.depth_keys = {}
        available_keys = list(self.replay_buffer.keys())

        # Find RGB keys
        rgb_candidates = [k for k in self.replay_buffer.keys() if 'rgb' in k.lower()]
        # Fallback: common naming 'camera' for RGB frames
        if not rgb_candidates and 'camera' in self.replay_buffer.keys():
            rgb_candidates = ['camera']
        if rgb_candidates:
            self.image_keys['rgb'] = rgb_candidates[0]  # Use first available RGB key
        
        # Find depth keys
        depth_candidates = [k for k in self.replay_buffer.keys() if 'depth' in k.lower()]
        if depth_candidates:
            self.image_keys['depth'] = depth_candidates[0]  # Use first available depth key

        # Honor explicit input key from config when provided.
        if self.input_key_override is not None:
            if self.input_key_override not in available_keys:
                raise ValueError(
                    f"Configured input_key '{self.input_key_override}' not found in replay buffer keys: {available_keys}"
                )
            self.image_keys[self.input_type] = self.input_key_override

        if self.input_type not in self.image_keys:
            available = list(self.image_keys.keys())
            raise ValueError(f"Input type '{self.input_type}' not found. Available: {available}")
        
        self.base_key = self.image_keys[self.input_type]
        self.total_frames = len(self.replay_buffer[self.base_key])
        
    def _discover_primitives(self):
        """Discover keypoint/affordance tensor and validate channel count."""
        all_keys = list(self.replay_buffer.keys())

        # Priority:
        # 1) Explicit config target_key
        # 2) Existing keypoint/affordance tensor
        # 3) Raw CoTracker mask (single-channel target)
        if self.target_key_override is not None:
            if self.target_key_override not in all_keys:
                raise ValueError(
                    f"Configured target_key '{self.target_key_override}' not found in replay buffer keys: {all_keys}"
                )
            self.keypoint_key = self.target_key_override
        else:
            keypoint_keys = [k for k in all_keys if 'keypoint' in k.lower() or 'affordance' in k.lower()]
            if keypoint_keys:
                self.keypoint_key = keypoint_keys[0]
            elif "cotracker" in all_keys:
                self.keypoint_key = "cotracker"
                logging.info(
                    "No keypoint/affordance key found; using data/cotracker as sparse single-channel target."
                )
            else:
                raise ValueError(
                    "No training target key found. Expected key containing 'keypoint'/'affordance' "
                    "or explicit cfg.target_key (e.g. data/cotracker)."
                )

        # Validate the data shape and extract number of channels
        # Always assume T,H,W,C format with channels last
        try:
            # Test multiple indices to ensure consistency
            sample_data = self.replay_buffer[self.keypoint_key][0]  # Get first time step

            # Test a few more indices to ensure shape consistency
            if len(self.replay_buffer[self.keypoint_key]) > 1:
                sample_data_1 = self.replay_buffer[self.keypoint_key][1]
                if sample_data_1.shape != sample_data.shape:
                    logging.warning(f"Shape inconsistency detected between indices 0 and 1!")

            if len(sample_data.shape) == 4:  # [T, H, W, C] - expected format
                self.discovered_channels = sample_data.shape[-1]  # Last dimension is channels
                self.channel_format = 'last'  # [T, H, W, C]
            elif len(sample_data.shape) == 3:  # [H, W, C] - no time dimension
                self.discovered_channels = sample_data.shape[-1]  # Last dimension is channels
                self.channel_format = 'last'  # [H, W, C]
            elif len(sample_data.shape) == 2:  # [H, W] - single-channel sparse mask
                self.discovered_channels = 1
                self.channel_format = 'single'  # [H, W]
            else:
                raise ValueError(
                    f"Unexpected keypoint data shape: {sample_data.shape}. "
                    "Expected [T,H,W,C], [H,W,C], or [H,W]."
                )
        except Exception as e:
            raise ValueError(f"Could not validate keypoint data shape: {e}")

        # Validate against expected number of primitives if provided
        if self.num_primitives is not None:
            if self.discovered_channels != self.num_primitives:
                raise ValueError(f"Config specifies {self.num_primitives} primitives but data has {self.discovered_channels} channels. "
                               f"Keypoint key: {self.keypoint_key}, shape: {sample_data.shape}")

        # Set the actual number of primitives based on discovered channels
        self.num_primitives = self.discovered_channels


    def _validate_primitive_channels(self):
        """Additional validation to ensure channel consistency."""
        if self.num_primitives is None:
            raise ValueError("Number of primitives not set")
        
    def _load_episode_boundaries(self):
        """Load episode boundaries from replay buffer meta data."""
        # Try to access episode ends through replay buffer's episode_ends property
        try:
            episode_ends = self.replay_buffer.episode_ends[:]
            self.episode_ends = episode_ends.tolist()
        except (KeyError, AttributeError):
            # Fallback: treat as single episode
            self.episode_ends = [self.total_frames]

        # Create episode start indices
        self.episode_starts = [0]
        for end in self.episode_ends[:-1]:
            self.episode_starts.append(end)

        # Number of frames per episode (include all frames)
        self.episode_lengths = [end - start for start, end in zip(self.episode_starts, self.episode_ends)]

        # Total frames across all episodes (no exclusion)
        self.total_pairs = sum(self.episode_lengths)
        
        # Create frame index mapping (episode_idx, frame_in_episode) -> global_idx
        self.frame_indices = []
        for episode_idx, (start, length) in enumerate(zip(self.episode_starts, self.episode_lengths)):
            # Include all frames in the episode
            for frame_idx in range(length):
                global_idx = start + frame_idx
                self.frame_indices.append({
                    'global_idx': global_idx,
                    'episode_idx': episode_idx,
                    'frame_in_episode': frame_idx,
                    'episode_start': start,
                    'episode_end': start + length,
                    'episode_length': length
                })
        
    def _create_episode_splits(self):
        """Create train/validation split by episode to avoid frame-level leakage."""
        total_episodes = len(self.episode_ends)
        episode_indices = np.arange(total_episodes)

        if self.validation_ratio > 0:
            n_val_episodes = max(1, int(total_episodes * self.validation_ratio))
            rs = np.random.RandomState(self.seed)
            shuffled_episodes = rs.permutation(episode_indices)
            val_episode_indices = set(shuffled_episodes[:n_val_episodes].tolist())

            selected_frame_indices = []
            for frame_idx, frame_info in enumerate(self.frame_indices):
                in_val_episode = frame_info['episode_idx'] in val_episode_indices
                if (self.validation and in_val_episode) or ((not self.validation) and (not in_val_episode)):
                    selected_frame_indices.append(frame_idx)
            self.indices = np.array(selected_frame_indices, dtype=np.int64)
        else:
            self.indices = np.arange(len(self.frame_indices), dtype=np.int64)

        # Apply repeat factor for training data
        if not self.validation and self.repeat > 1:
            self.indices = np.repeat(self.indices, self.repeat)

        self.length = len(self.indices)

        # Keep episode metadata for goal sampling
        self.episode_metadata = self.frame_indices  # Store for _sample_goal method

        # Augmentation is applied in the training loop on GPU.
        # Keep dataset deterministic and focused on sample loading.
        self.augmentation = None

        # Print episode distribution for debugging
        if hasattr(self.cfg, 'debug_episodes') and self.cfg.debug_episodes:
            self.print_episode_distribution()
        
    def _sample_goal(self, frame_info: Dict) -> int:
        """Sample goal frame index based on strategy and episode boundaries."""
        episode_start = frame_info['episode_start']
        episode_end = frame_info['episode_end']
        current_frame = frame_info['global_idx']
        strategy = self.goal_sampling_strategy

        if strategy == 'episode_end':
            # Use the last frame of the episode as the goal
            return episode_end - 1

        elif strategy == 'episode_random':
            # Random goal from current frame to end of episode (inclusive)
            goal_candidates = list(range(current_frame, episode_end))
            return random.choice(goal_candidates)

        elif strategy == 'episode_future':
            # Sample from future frames within episode (including current frame)
            future_start = current_frame
            future_end = min(current_frame + self.future_horizon_frames, episode_end)
            goal_candidates = list(range(future_start, future_end))
            return random.choice(goal_candidates)

        elif strategy == 'goal_end_random':
            # Canonical behavior: sample from the last fixed tail window of the episode.
            # If current frame is already in that tail window, sample from current forward.
            tail_start = max(episode_start, episode_end - self.goal_end_window_frames)
            if current_frame >= tail_start:
                future_start = current_frame
                future_end = min(current_frame + self.goal_end_window_frames, episode_end)
                goal_candidates = list(range(future_start, future_end))
            else:
                goal_candidates = list(range(tail_start, episode_end))
            return random.choice(goal_candidates)

        elif strategy == 'random':
            # Random goal from entire dataset
            return random.randint(0, self.total_frames - 1)

        raise ValueError(
            f"Unsupported goal_sampling_strategy '{strategy}'. "
            f"Supported: {sorted(SUPPORTED_GOAL_SAMPLING_STRATEGIES)}"
        )
    
    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        """
        Returns:
            input_tensor: Concatenated current + goal based on input type
                - RGB: [6, H, W]
                - depth: [2, H, W]
            target_tensor: [num_primitives, H, W] multi-channel affordance maps
        """
        try:
            return self._get_item_internal(idx)
        except Exception as e:
            logging.error(f"Error in dataset __getitem__ at idx={idx}: {e}")
            keypoint_key = getattr(self, 'keypoint_key', 'N/A (skip_keypoints=True)')
            logging.error(f"num_primitives={self.num_primitives}, keypoint_key={keypoint_key}")
            raise

    def _get_item_internal(self, idx):
        if self.use_prev_affordance:
            raise NotImplementedError(
                "use_prev_affordance is not supported in the public UMI_underwater pipeline."
            )

        # Get the frame info using the simplified indexing
        frame_info = self.episode_metadata[self.indices[idx]]
        current_idx = frame_info['global_idx']

        # Load current frame
        current_frame = self.replay_buffer[self.base_key][current_idx]
        current_frame = torch.from_numpy(current_frame).float()

        # Sample goal frame
        goal_idx = self._sample_goal(frame_info)
        goal_frame = self.replay_buffer[self.base_key][goal_idx]
        goal_frame = torch.from_numpy(goal_frame).float()

        if self.input_type == 'depth' and self.depth_norm_enabled:
            current_frame = self._apply_depth_normalization(current_frame)
            goal_frame = self._apply_depth_normalization(goal_frame)

        # Resize if requested (e.g., 224x224 -> 112x112)
        if self.resize_to is not None:
            import torch.nn.functional as F

            def _to_chw(frame: torch.Tensor) -> torch.Tensor:
                # Normalize to [C, H, W] for interpolation.
                if frame.ndim == 4:
                    frame = frame[0]
                if frame.ndim == 2:
                    return frame.unsqueeze(0)
                if frame.ndim == 3:
                    if frame.shape[0] in (1, 3):
                        return frame
                    if frame.shape[-1] in (1, 3):
                        return frame.permute(2, 0, 1)
                    return frame[:1]
                raise ValueError(f"Unsupported frame shape for resize: {tuple(frame.shape)}")

            current_frame = _to_chw(current_frame)
            goal_frame = _to_chw(goal_frame)
            current_frame = F.interpolate(
                current_frame.unsqueeze(0),
                size=self.resize_to,
                mode='bilinear',
                align_corners=False,
            ).squeeze(0)
            goal_frame = F.interpolate(
                goal_frame.unsqueeze(0),
                size=self.resize_to,
                mode='bilinear',
                align_corners=False,
            ).squeeze(0)

        # Handle targets based on skip_keypoints mode
        if self.skip_keypoints:
            # Create dummy targets - return zeros for all primitive channels
            # Get image dimensions from current frame (handle all formats like input processing)
            frame_for_sizing = current_frame

            # Remove time dimension if present (consistent with input processing)
            if len(frame_for_sizing.shape) == 4:  # [T, C, H, W]
                frame_for_sizing = frame_for_sizing[0]  # Take first time step -> [C, H, W]

            # Now extract H, W from [C, H, W], [H, W, C], or [H, W]
            if len(frame_for_sizing.shape) == 3 and frame_for_sizing.shape[0] in [1, 3]:  # [C, H, W]
                _, H, W = frame_for_sizing.shape
            elif len(frame_for_sizing.shape) == 3 and frame_for_sizing.shape[-1] in [1, 3]:  # [H, W, C]
                H, W, _ = frame_for_sizing.shape
            elif len(frame_for_sizing.shape) == 2:  # [H, W]
                H, W = frame_for_sizing.shape
            else:
                # Fallback - shouldn't happen but provide reasonable default
                H, W = 224, 224
                logging.warning(f"Unexpected frame shape {current_frame.shape}, using default dimensions {H}x{W}")

            target_tensor = torch.zeros((self.num_primitives, H, W), dtype=torch.float32)
        else:
            # Load keypoint tensor with all primitive channels (consistent with train_affordance.py)
            keypoint_data = self.replay_buffer[self.keypoint_key][current_idx]

            keypoint_tensor = torch.from_numpy(keypoint_data).float()

            # Normalize to [num_primitives, H, W] format (consistent with train_affordance.py channel-first)
            # Always assume T,H,W,C format from discovery phase

            if len(keypoint_tensor.shape) == 4:  # [T, H, W, C] - expected format
                keypoint_tensor = keypoint_tensor[0]  # Take first time step [H, W, C]
                keypoint_tensor = keypoint_tensor.permute(2, 0, 1)  # [C, H, W] - channel-first
            elif len(keypoint_tensor.shape) == 3:  # [H, W, C] - no time dimension
                keypoint_tensor = keypoint_tensor.permute(2, 0, 1)  # [C, H, W] - channel-first
            elif len(keypoint_tensor.shape) == 2:  # [H, W] - single channel, no channel dimension
                keypoint_tensor = keypoint_tensor.unsqueeze(0)  # [1, H, W]
            else:
                raise ValueError(f"Unexpected keypoint tensor shape: {keypoint_tensor.shape}. Expected [T,H,W,C], [H,W,C], or [H,W] format.")

            # Validate final shape
            if keypoint_tensor.shape[0] != self.num_primitives:
                raise ValueError(f"Expected {self.num_primitives} primitive channels but got {keypoint_tensor.shape[0]}. "
                               f"Tensor shape: {keypoint_tensor.shape}, original shape: {keypoint_data.shape}")

            target_tensor = keypoint_tensor  # [num_primitives, H, W] - channel-first format (consistent with train_affordance.py)
        
        # Resize target affordance maps if requested (must match input resolution)
        if self.resize_to is not None and not self.skip_keypoints:
            import torch.nn.functional as F
            target_tensor = F.interpolate(target_tensor.unsqueeze(0), size=self.resize_to, mode='nearest').squeeze(0)
        
        # Process input based on type
        if self.input_type == 'rgb':
            # Ensure RGB format [3, H, W]
            if len(current_frame.shape) == 4:  # [T, C, H, W]
                current_frame = current_frame[0]
                goal_frame = goal_frame[0]
            elif len(current_frame.shape) == 3 and current_frame.shape[-1] == 3:  # [H, W, C]
                current_frame = current_frame.permute(2, 0, 1)
                goal_frame = goal_frame.permute(2, 0, 1)
            elif len(current_frame.shape) == 2:  # [H, W]
                current_frame = current_frame.unsqueeze(0).repeat(3, 1, 1)
                goal_frame = goal_frame.unsqueeze(0).repeat(3, 1, 1)
            
            # Concatenate current + goal [6, H, W]
            input_tensor = torch.cat([current_frame, goal_frame], dim=0)
            expected_channels = 6
            
        elif self.input_type == 'depth':
            # Ensure depth format [1, H, W]
            if len(current_frame.shape) == 4:  # [T, C, H, W]
                current_frame = current_frame[0]
                goal_frame = goal_frame[0]
            elif len(current_frame.shape) == 3 and current_frame.shape[0] > 1:
                current_frame = current_frame[:1]  # Take first channel
                goal_frame = goal_frame[:1]
            elif len(current_frame.shape) == 2:  # [H, W]
                current_frame = current_frame.unsqueeze(0)
                goal_frame = goal_frame.unsqueeze(0)
            
            # Concatenate current + goal [2, H, W]
            input_tensor = torch.cat([current_frame, goal_frame], dim=0)
            expected_channels = 2
        
        # Ensure consistent spatial dimensions
        expected_h, expected_w = input_tensor.shape[-2:]
        for i in range(self.num_primitives):
            assert target_tensor[i].shape[-2:] == (expected_h, expected_w), \
                f"Keypoint map {i} shape mismatch: {target_tensor[i].shape[-2:]} vs {(expected_h, expected_w)}"

        # Final validation
        assert input_tensor.shape[0] == expected_channels, \
            f"Expected {expected_channels} input channels, got {input_tensor.shape[0]}"
        assert target_tensor.shape[0] == self.num_primitives, \
            f"Expected {self.num_primitives} target channels, got {target_tensor.shape[0]}"
        assert input_tensor.shape[-2:] == target_tensor.shape[-2:], \
            f"Spatial dimensions don't match: {input_tensor.shape[-2:]} vs {target_tensor.shape[-2:]}"

        return input_tensor, target_tensor
    
    def set_augmentation_mode(self, training: bool):
        """No-op; augmentation is handled by the training loop."""
        return

    def get_num_primitives(self):
        """Return number of primitives."""
        return self.num_primitives
    
    def get_episode_info(self):
        """Return episode information for debugging."""
        return {
            'num_episodes': len(self.episode_ends),
            'episode_lengths': self.episode_lengths,
            'total_pairs': self.total_pairs,
            'dataset_length': self.length
        }

    def sample_percentage_frames_from_random_episode(self, percentages: list = [0.2, 0.4, 0.6, 0.8]) -> list:
        """
        Sample frames at specific percentages through a randomly selected episode.

        Args:
            percentages: List of percentages (0.0 to 1.0) at which to sample frames

        Returns:
            List of dataset indices that can be passed directly to __getitem__
        """
        # Build a mapping of episodes to their available frames in the current dataset split
        # Key insight: self.indices contains indices that can be passed directly to __getitem__
        # and self.indices[idx] gives the global index into episode_metadata
        episode_to_frames = {}
        for local_idx in range(len(self.indices)):  # local_idx is what gets passed to __getitem__
            global_idx = self.indices[local_idx]
            frame_info = self.episode_metadata[global_idx]
            episode_idx = frame_info['episode_idx']
            if episode_idx not in episode_to_frames:
                episode_to_frames[episode_idx] = []
            episode_to_frames[episode_idx].append({
                'local_idx': local_idx,  # This is the index that can be passed to __getitem__
                'global_idx': global_idx,
                'frame_in_episode': frame_info['frame_in_episode']
            })

        # Get available episodes
        available_episodes = list(episode_to_frames.keys())
        if not available_episodes:
            raise ValueError("No episodes found in dataset split")

        # Randomly select an episode that has frames in this split
        random_episode_idx = random.choice(available_episodes)
        episode_frames = episode_to_frames[random_episode_idx]

        if len(episode_frames) < len(percentages):
            # Return all available frames from this episode
            selected_frames = episode_frames
        else:
            # Sort frames by their position in the episode to ensure proper ordering
            episode_frames.sort(key=lambda x: x['frame_in_episode'])

            # Sample frames at specified percentages
            episode_length = len(episode_frames)
            selected_frames = []
            for percentage in percentages:
                frame_idx = int(percentage * (episode_length - 1))  # -1 because we want 0-based indexing
                selected_frames.append(episode_frames[frame_idx])

        # Return the local indices that can be passed directly to __getitem__
        selected_indices = [frame['local_idx'] for frame in selected_frames]

        return selected_indices

    def print_episode_distribution(self):
        """Print detailed episode distribution analysis."""
        print(f"\n📊 EPISODE DISTRIBUTION ANALYSIS:")
        print(f"  Total episodes: {len(self.episode_ends)}")
        print(f"  Dataset type: {'Validation' if self.validation else 'Training'}")
        print(f"  Goal sampling strategy: {self.goal_sampling_strategy}")
        print(f"  Dataset length: {self.length} samples")
        print(f"  Total frames across all episodes: {self.total_pairs}")

        # Analyze episode lengths
        lengths = np.array(self.episode_lengths)
        print(f"  Episode length statistics:")
        print(f"    Min: {lengths.min()}")
        print(f"    Max: {lengths.max()}")
        print(f"    Mean: {lengths.mean():.1f}")
        print(f"    Median: {np.median(lengths):.1f}")
        print(f"    Std: {lengths.std():.1f}")

        # Show first few episodes
        print(f"  Episode boundaries (first 5):")
        for i in range(min(5, len(self.episode_starts))):
            start = self.episode_starts[i]
            end = self.episode_ends[i]
            length = end - start
            print(f"    Episode {i}: frames [{start}, {end}), length {length}")

        # Analyze train/val split
        if self.validation_ratio > 0:
            total_frames = len(self.frame_indices)
            train_frames = int(total_frames * (1 - self.validation_ratio))
            val_frames = total_frames - train_frames
            print(f"  Train/val split: {train_frames}/{val_frames} frames ({self.validation_ratio:.1%} validation)")
            print(f"  Current dataset contains: {self.length} frames")

        print()
