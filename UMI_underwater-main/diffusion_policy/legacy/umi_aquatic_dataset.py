import copy
from typing import Dict, Optional

import os
from datetime import datetime
import pathlib
from diffusion_policy.dataset.umi_dataset import UmiDataset
from diffusion_policy.dataset.base_dataset import BaseDataset
from diffusion_policy.common.sampler import SequenceSampler, get_val_mask
import numpy as np
import torch
import zarr
from threadpoolctl import threadpool_limits
from tqdm import trange, tqdm
from filelock import FileLock
import shutil

from diffusion_policy.codecs.imagecodecs_numcodecs import register_codecs
from diffusion_policy.common.normalize_util import (
    array_to_stats, concatenate_normalizer, get_identity_normalizer_from_stat,
    get_image_identity_normalizer, get_range_normalizer_from_stat)
from diffusion_policy.common.pose_repr_util import convert_pose_mat_rep
from diffusion_policy.common.pytorch_util import dict_apply
from diffusion_policy.common.replay_buffer import ReplayBuffer
from diffusion_policy.model.common.normalizer import LinearNormalizer
from umi.common.pose_util import pose_to_mat, mat_to_pose10d

register_codecs()

class UmiAquaticDataset(BaseDataset):
    def __init__(self, shape_meta: dict, dataset_path: str, cache_dir: Optional[str]=None,
                 pose_repr: dict={}, action_padding: bool=False,
                 temporally_independent_normalization: bool=False, repeat_frame_prob: float=0.0,
                 seed: int=42, val_ratio: float=0.0, max_duration: Optional[float]=None, **kwargs):
        
        self.pose_repr = pose_repr
        self.obs_pose_repr = self.pose_repr.get('obs_pose_repr', 'rel')
        self.action_pose_repr = self.pose_repr.get('action_pose_repr', 'rel')
        self.temporally_independent_normalization = temporally_independent_normalization
        
        # Determine if the dataset path is a directory or a zip file
        print(f"Loading dataset from: {dataset_path}")
        if os.path.isdir(dataset_path):
            src_store = zarr.DirectoryStore(dataset_path)
        elif os.path.isfile(dataset_path) and dataset_path.endswith('.zip'):
            src_store = zarr.ZipStore(dataset_path)
        else:
            raise ValueError(f"Unsupported dataset path: {dataset_path}. Must be a directory or a zip file.")

        # Optional cache to local fast storage (e.g., NVMe)
        if cache_dir is None:
            store = src_store
        else:
            mod_time = os.path.getmtime(dataset_path)
            stamp = datetime.fromtimestamp(mod_time).isoformat()
            stem_name = os.path.basename(dataset_path).split('.')[0]
            cache_name = '_'.join([stem_name, stamp])
            cache_dir = pathlib.Path(os.path.expanduser(cache_dir))
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache_path = cache_dir.joinpath(cache_name + '.zarr.mdb')
            lock_path = cache_dir.joinpath(cache_name + '.lock')

            print(f"Acquiring cache lock at {lock_path}")
            # Set reasonable map_size (300GB) instead of zarr's default 1.1TB
            # For 187GB dataset, 300GB provides ~1.6x headroom
            map_size = 300 * (1024**3)  # 300GB in bytes
            
            with FileLock(lock_path):
                if not cache_path.exists():
                    try:
                        print(f"Caching dataset to {cache_path} (map_size: {map_size/(1024**3):.0f}GB)")
                        with zarr.LMDBStore(str(cache_path),
                                            map_size=map_size,
                                            writemap=True, metasync=False, sync=False,
                                            map_async=True, lock=False) as lmdb_store:
                            ReplayBuffer.copy_from_store(
                                src_store=src_store,
                                store=lmdb_store
                            )
                        print("Cache created.")
                    except Exception as e:
                        if cache_path.exists():
                            shutil.rmtree(cache_path)
                        raise e
            store = zarr.LMDBStore(str(cache_path), map_size=map_size, readonly=True, lock=False)

        # Load the replay buffer from the store
        print("Creating replay buffer from zarr store...")
        replay_buffer = ReplayBuffer.create_from_group(zarr.group(store))
        print(f"Replay buffer created. Keys: {list(replay_buffer.keys())}")

        # Add mock gripper_width for aquatic robot (since it doesn't have a gripper)
        # We'll set it to a value > threshold so before_first_grasp is always False
        if 'robot0_gripper_width' not in replay_buffer.data:
            print("Adding mock gripper_width...")
            action_shape = replay_buffer['action'].shape
            print(f"Action shape: {action_shape}")
            mock_gripper_width = np.full((action_shape[0], 1), 0.1, dtype=np.float32)  # > 0.08 threshold
            replay_buffer.data['robot0_gripper_width'] = zarr.array(mock_gripper_width)
            print("Mock gripper_width added.")

        # Initialize the base dataset attributes manually
        # Copy the relevant initialization from UmiDataset but adapted for directory stores
        self.num_robot = 0
        rgb_keys = list()
        lowdim_keys = list()
        key_horizon = dict()
        key_down_sample_steps = dict()
        key_latency_steps = dict()
        obs_shape_meta = shape_meta['obs']

        for key, attr in obs_shape_meta.items():
            # solve obs type
            type_val = attr.get('type', 'low_dim')
            ignore_by_policy = attr.get('ignore_by_policy', False)

            if type_val == 'rgb' and not ignore_by_policy:
                rgb_keys.append(key)
            elif type_val == 'low_dim' and not ignore_by_policy:
                lowdim_keys.append(key)

            if key.endswith('eef_pos'):
                self.num_robot += 1

            # solve obs_horizon
            horizon = shape_meta['obs'][key]['horizon']
            key_horizon[key] = horizon

            # solve latency_steps
            latency_steps = shape_meta['obs'][key]['latency_steps']
            key_latency_steps[key] = latency_steps

            # solve down_sample_steps
            down_sample_steps = shape_meta['obs'][key]['down_sample_steps']
            key_down_sample_steps[key] = down_sample_steps

        # solve action
        key_horizon['action'] = shape_meta['action']['horizon']
        key_latency_steps['action'] = shape_meta['action']['latency_steps']
        key_down_sample_steps['action'] = shape_meta['action']['down_sample_steps']

        # Set up validation split
        val_mask = get_val_mask(
            n_episodes=replay_buffer.n_episodes, 
            val_ratio=val_ratio,
            seed=seed
        )
        train_mask = ~val_mask

        self.sampler_lowdim_keys = list()
        for key in lowdim_keys:
            if not 'wrt' in key:
                self.sampler_lowdim_keys.append(key)

        for key in replay_buffer.keys():
            if key.endswith('_demo_start_pose') or key.endswith('_demo_end_pose'):
                self.sampler_lowdim_keys.append(key)
                query_key = key.split('_')[0] + '_eef_pos'
                key_horizon[key] = shape_meta['obs'][query_key]['horizon']
                key_latency_steps[key] = shape_meta['obs'][query_key]['latency_steps']
                key_down_sample_steps[key] = shape_meta['obs'][query_key]['down_sample_steps']

        print("Creating sequence sampler...")
        sampler = SequenceSampler(
            shape_meta=shape_meta,
            replay_buffer=replay_buffer,
            rgb_keys=rgb_keys,
            lowdim_keys=self.sampler_lowdim_keys,
            key_horizon=key_horizon,
            key_latency_steps=key_latency_steps,
            key_down_sample_steps=key_down_sample_steps,
            max_duration=max_duration,
            action_padding=action_padding,
            repeat_frame_prob=repeat_frame_prob
        )

        print(f"DEBUG: sampler created with {len(sampler.indices)} indices")
        print(f"DEBUG: action_horizon = {shape_meta['action']['horizon']}")
        print(f"DEBUG: action_padding = {action_padding}")
        print(f"DEBUG: replay_buffer length = {replay_buffer['action'].shape[0]}")
        print(f"DEBUG: n_episodes = {replay_buffer.n_episodes}")

        # Initialize base class attributes
        self.replay_buffer = replay_buffer
        self.sampler = sampler
        self.shape_meta = shape_meta
        self.rgb_keys = rgb_keys
        self.lowdim_keys = lowdim_keys
        self.temporally_independent_normalization = temporally_independent_normalization
        self.threadpool_limits_is_applied = False
        self.train_mask = train_mask
        self.val_mask = val_mask

        # Override for aquatic robot - we only use selected action dimensions
        self.selected_action_indices = [0, 1, 2, 3, 5, 6]
    
    def __len__(self) -> int:
        return len(self.sampler.indices)
    
   # uncomment if you want to use validation dataset for MLP training
    # def get_validation_dataset(self):
    #     """Create validation dataset using the validation mask."""
    #     val_set = copy.copy(self)
    #     val_set.sampler = SequenceSampler(
    #         shape_meta=self.shape_meta,
    #         replay_buffer=self.replay_buffer,
    #         rgb_keys=self.rgb_keys,
    #         lowdim_keys=self.sampler_lowdim_keys,
    #         key_horizon=self.sampler.key_horizon,
    #         key_latency_steps=self.sampler.key_latency_steps,
    #         key_down_sample_steps=self.sampler.key_down_sample_steps,
    #         episode_mask=self.val_mask,
    #         action_padding=False,  # Use same as original dataset
    #         repeat_frame_prob=0.0,  # No augmentation in validation
    #         max_duration=None
    #     )
    #     val_set.train_mask = ~self.val_mask
    #     val_set.val_mask = ~self.val_mask
    #     return val_set
    
    def get_normalizer(self, **kwargs) -> LinearNormalizer:
        normalizer = LinearNormalizer()

        # Compute action statistics efficiently without loading entire dataset
        print("Computing action statistics...")
        
        # Use online statistics computation to avoid memory issues
        action_stats = self._compute_action_statistics_online()
        # This creates a normalizer that maps actions to [-1, 1] range
        normalizer['action'] = get_range_normalizer_from_stat(action_stats)

        # image normalization for camera, qysea_camera, mask, and depth
        for key in self.rgb_keys:
            normalizer[key] = get_image_identity_normalizer()

        # low-dim normalization for status
        for key in self.lowdim_keys:
            if key in self.replay_buffer.data:
                # Compute statistics for low-dim data
                data = self.replay_buffer[key][:]
                data_stats = array_to_stats(data)
                normalizer[key] = get_range_normalizer_from_stat(data_stats)
            
        return normalizer

    def _compute_action_statistics_online(self):
        """
        Compute action statistics quickly by vectorizing over the full action buffer.
        Falls back to sane defaults if the buffer is missing or contains no finite values.
        """
        import numpy as np
        from tqdm import tqdm

        actions = None
        if hasattr(self, 'sampler') and hasattr(self.sampler, 'replay_buffer'):
            actions = self.sampler.replay_buffer.get('action', None)

        if actions is None:
            print("Warning: action buffer not found; using identity stats.")
            return {
                'min': np.zeros(6, dtype=np.float32),
                'max': np.zeros(6, dtype=np.float32),
                'mean': np.zeros(6, dtype=np.float32),
                'std': np.ones(6, dtype=np.float32)
            }

        # Extract only the action dimensions we actually use.
        selected_indices = getattr(self, 'selected_action_indices', [0, 1, 2, 3, 5, 6])
        actions = np.asarray(actions, dtype=np.float32)
        if actions.ndim != 2 or actions.shape[1] < max(selected_indices) + 1:
            raise ValueError(f"Unexpected action buffer shape {actions.shape}")

        filtered_action = actions[:, selected_indices]
        finite_mask = np.isfinite(filtered_action).all(axis=1)
        filtered_action = filtered_action[finite_mask]

        if filtered_action.size == 0:
            print("Warning: no finite actions found; using identity stats.")
            return {
                'min': np.zeros(6, dtype=np.float32),
                'max': np.zeros(6, dtype=np.float32),
                'mean': np.zeros(6, dtype=np.float32),
                'std': np.ones(6, dtype=np.float32)
            }

        # Chunked pass with progress bar
        chunk = 50000
        mins = np.full(6, np.inf, dtype=np.float64)
        maxs = np.full(6, -np.inf, dtype=np.float64)
        sum_ = np.zeros(6, dtype=np.float64)
        sumsq = np.zeros(6, dtype=np.float64)
        n_total = 0

        for start in tqdm(range(0, filtered_action.shape[0], chunk),
                          desc="Computing action stats", mininterval=0.5):
            end = start + chunk
            part = filtered_action[start:end].astype(np.float64, copy=False)
            if part.size == 0:
                continue
            mins = np.minimum(mins, part.min(axis=0))
            maxs = np.maximum(maxs, part.max(axis=0))
            sum_ += part.sum(axis=0)
            sumsq += np.square(part).sum(axis=0)
            n_total += part.shape[0]

        action_mean = sum_ / max(n_total, 1)
        variance = np.maximum(sumsq / max(n_total, 1) - np.square(action_mean), 0.0)
        action_std = np.sqrt(variance)

        action_min = mins
        action_max = maxs

        action_stats = {
            'min': action_min.astype(np.float32),
            'max': action_max.astype(np.float32),
            'mean': action_mean.astype(np.float32),
            'std': np.maximum(action_std, 1e-6).astype(np.float32)
        }

        print(f"Action statistics computed from {filtered_action.shape[0]} samples:")
        print(f"  Min: {action_stats['min']}")
        print(f"  Max: {action_stats['max']}")
        print(f"  Mean: {action_stats['mean']}")
        print(f"  Std: {action_stats['std']}")

        return action_stats

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        if not self.threadpool_limits_is_applied:
            threadpool_limits(1)
            self.threadpool_limits_is_applied = True
        data = self.sampler.sample_sequence(idx)

        obs_dict = dict()
        
        # Process RGB camera data - specifically handle 'camera', 'qysea_camera', 'mask', and 'depth'
        for key in self.rgb_keys:
            if not key in data:
                continue
            
            if key == 'mask':
                # Handle mask modality - convert to single channel if needed and normalize to 0-1
                mask_data = data[key]  # Shape: (T, H, W)
                # Add channel dimension (T, H, W) -> (T, 1, H, W)
                obs_dict[key] = np.expand_dims(mask_data, axis=1).astype(np.float32)
                # Ensure mask values are in [0, 1] range
                if obs_dict[key].max() > 1.0:
                    obs_dict[key] = obs_dict[key] / 255.0
            elif key == 'depth_cam0':
                # Handle depth modality - convert to single channel and normalize using a static anchor patch
                depth_data = data[key].astype(np.float32)  # Shape: (T, H, W)

                # Anchor bounding box (x, y) coordinates for a region that stays fixed in view
                anchor_top_left = (107, 218)
                anchor_bottom_right = (120, 223)
                anchor_distance_m = 8  # ~8 cm from camera

                x1, y1 = anchor_top_left
                x2, y2 = anchor_bottom_right
                H, W = depth_data.shape[1], depth_data.shape[2]
                x1 = max(0, min(x1, W - 1))
                x2 = max(0, min(x2, W - 1))
                y1 = max(0, min(y1, H - 1))
                y2 = max(0, min(y2, H - 1))

                anchor_region = depth_data[:, y1:y2 + 1, x1:x2 + 1]
                if anchor_region.size == 0:
                    anchor_mean = np.ones(depth_data.shape[0], dtype=np.float32)
                else:
                    anchor_mean = np.nanmean(anchor_region, axis=(1, 2))
                    # Avoid divide-by-zero and NaNs
                    anchor_mean = np.where(np.isfinite(anchor_mean), anchor_mean, 1.0)
                    anchor_mean = np.maximum(anchor_mean, 1e-6)

                scale = anchor_distance_m / anchor_mean
                scale = scale[:, None, None]  
                depth_anchored = depth_data * scale  

                # Second stage: map anchored values from [0, 10] -> [0, 1]
                min_val = 0.0
                max_val = 10.0
                depth_clipped = np.clip(depth_anchored, min_val, max_val)
                depth_01 = (depth_clipped - min_val) / (max_val - min_val)

                # Add channel dimension (T, H, W) -> (T, 1, H, W)
                obs_dict[key] = np.expand_dims(depth_01, axis=1)

            elif key == 'depth':
                # Handle depth modality - convert to single channel and normalize using a static anchor patch
                depth_data = data[key].astype(np.float32)  # Shape: (T, H, W)

                # Anchor bounding box (x, y) coordinates for a region that stays fixed in view
                anchor_top_left = (78, 196)
                anchor_bottom_right = (81, 206)
                anchor_distance_m = 11  # ~11 cm from camera

                x1, y1 = anchor_top_left
                x2, y2 = anchor_bottom_right
                H, W = depth_data.shape[1], depth_data.shape[2]
                x1 = max(0, min(x1, W - 1))
                x2 = max(0, min(x2, W - 1))
                y1 = max(0, min(y1, H - 1))
                y2 = max(0, min(y2, H - 1))

                anchor_region = depth_data[:, y1:y2 + 1, x1:x2 + 1]
                if anchor_region.size == 0:
                    anchor_mean = np.ones(depth_data.shape[0], dtype=np.float32)
                else:
                    anchor_mean = np.nanmean(anchor_region, axis=(1, 2))
                    # Avoid divide-by-zero and NaNs
                    anchor_mean = np.where(np.isfinite(anchor_mean), anchor_mean, 1.0)
                    anchor_mean = np.maximum(anchor_mean, 1e-6)

                scale = anchor_distance_m / anchor_mean
                scale = scale[:, None, None]  
                depth_anchored = depth_data * scale  

                # Second stage: map anchored values from [0, 10] -> [0, 1]
                min_val = 0.0
                max_val = 14.5
                depth_clipped = np.clip(depth_anchored, min_val, max_val)
                depth_01 = (depth_clipped - min_val) / (max_val - min_val)

                # Add channel dimension (T, H, W) -> (T, 1, H, W)
                obs_dict[key] = np.expand_dims(depth_01, axis=1)
            elif key == 'affordance_final':
                # Keep affordance heatmaps in their native range [0, 1]
                affordance = data[key].astype(np.float32)
                if affordance.ndim == 4 and affordance.shape[-1] == 1:
                    affordance = np.squeeze(affordance, axis=-1)
                obs_dict[key] = np.expand_dims(np.clip(affordance, 0.0, 1.0), axis=1)
            else:
                # Handle regular RGB camera data
                # move channel last to channel first
                # T,H,W,C -> T,C,H,W
                # convert uint8 image to float32
                obs_dict[key] = np.moveaxis(data[key], -1, 1).astype(np.float32) / 255.
            del data[key]
            
        # Process low-dimensional observation data
        for key in self.sampler_lowdim_keys:
            obs_dict[key] = data[key].astype(np.float32)
            del data[key]
        
        # Process action data for underwater ROV
        # Original action dimension is [14], but we only use indices [0,1,2,3,5,6]
        if 'action' in data:
            full_action = data['action']  # Shape: (T, 14)
            # Extract only the used action dimensions
            selected_indices = [0, 1, 2, 3, 5, 6]
            filtered_action = full_action[..., selected_indices]  # Shape: (T, 6)
            data['action'] = filtered_action
        
        torch_data = {
            'obs': dict_apply(obs_dict, torch.from_numpy),
            'action': torch.from_numpy(data['action'].astype(np.float32))
        }
        return torch_data
