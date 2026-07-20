#!/usr/bin/env python3
"""
Multi-primitive affordance training script using accelerator.
Standalone training for multiple primitives with goal-conditioned inputs.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, ConcatDataset, Subset
import hydra
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm
import logging
import time
import random
from io import BytesIO
from accelerate import Accelerator
from accelerate.utils import set_seed
import numpy as np
import matplotlib.pyplot as plt
import os
import pathlib
import json
import zarr
from typing import Optional

from umi_day.common import import_umi_source
try:
    from diffusion_policy.codecs.imagecodecs_numcodecs import register_codecs, JpegXl
    register_codecs()
except ImportError:
    # Optional dependency; proceed without custom codec registration
    register_codecs = None

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

from umi_day.train_network.dataset.multi_primitive_train_dataset import MultiPrimitiveTrainDataset
from umi_day.train_network.model.vision.simple_multi_primitive_unet import SimpleMultiPrimitiveUnet, SimpleMultiPrimitiveUnetLight
from umi_day.train_network.common.affordance_augmentation_gpu import GPUBatchAugmentation
from umi_day.train_network.common.affordance_utils import (
    get_input_channels,
    normalize_inputs,
    append_goal_difference,
    create_model_checkpoint,
    process_dataset_name,
)
from umi_day.train_network.common.affordance_visualization import (
    save_validation_visualizations_extended, create_validation_visualization_grid
)


def save_validation_visualizations(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    predictions: torch.Tensor,
    epoch: int,
    save_dir: str,
    num_primitives: int,
    num_samples: int = 4
):
    """Save visualization of multi-primitive affordance maps with RGB overlay using shared module."""
    save_validation_visualizations_extended(
        inputs=inputs,
        targets=targets,
        predictions=predictions,
        epoch=epoch,
        save_dir=save_dir,
        num_primitives=num_primitives,
        num_samples=num_samples,
        include_overlays=True,
        overlay_alpha=0.7
    )


def _resolve_dataset_paths(cfg: DictConfig) -> list[str]:
    dataset_paths = None
    if hasattr(cfg, 'dataset_paths') and cfg.dataset_paths:
        dataset_paths = cfg.dataset_paths
    elif hasattr(cfg, 'dataset_path') and cfg.dataset_path is not None:
        dataset_paths = cfg.dataset_path

    if dataset_paths is None:
        raise ValueError("Either dataset_path or dataset_paths must be specified in config")

    if isinstance(dataset_paths, (str, pathlib.Path)):
        paths = [dataset_paths]
    else:
        try:
            paths = list(dataset_paths)
        except TypeError:
            paths = [dataset_paths]

    paths = [str(p) for p in paths if p]
    if not paths:
        raise ValueError("No dataset paths provided after filtering empty values")
    return paths


def _normalize_data_key(key: Optional[str]) -> Optional[str]:
    if key is None:
        return None
    key = str(key).replace("\\", "/")
    if "/data/" in key:
        key = key.split("/data/", 1)[1]
    if key.startswith("data/"):
        key = key[len("data/"):]
    if key.startswith("/"):
        key = key[1:]
    return key


def _open_zarr_root(dataset_path: str):
    if str(dataset_path).endswith(".zip"):
        store = zarr.ZipStore(str(dataset_path), mode="r")
        root = zarr.group(store=store)
        return root, store
    return zarr.open(str(dataset_path), mode="r"), None


def _resolve_depth_key_for_dataset(dataset_path: str, input_key: Optional[str]) -> str:
    normalized = _normalize_data_key(input_key)
    if normalized:
        return normalized
    root, store = _open_zarr_root(dataset_path)
    try:
        data_group = root["data"] if "data" in root else root
        keys = list(data_group.keys())
    finally:
        if store is not None:
            store.close()
    depth_candidates = [k for k in keys if "depth" in k.lower()]
    if not depth_candidates:
        raise ValueError(f"No depth keys found in dataset: {dataset_path}")
    return depth_candidates[0]


def _read_depth_attrs(dataset_path: str, data_key: str) -> dict:
    root, store = _open_zarr_root(dataset_path)
    try:
        data_group = root["data"] if "data" in root else root
        if data_key not in data_group:
            raise KeyError(f"Depth key '{data_key}' not found in dataset: {dataset_path}")
        return dict(data_group[data_key].attrs)
    finally:
        if store is not None:
            store.close()


def _extract_depth_stats(attrs: dict) -> tuple[float, float, bool]:
    if "anchored_min" in attrs and "anchored_max" in attrs:
        return attrs["anchored_min"], attrs["anchored_max"], attrs.get("normalized", False)
    for value in attrs.values():
        if isinstance(value, dict) and "anchored_min" in value and "anchored_max" in value:
            return value["anchored_min"], value["anchored_max"], value.get("normalized", False)
    raise ValueError("anchored_min/anchored_max not found in depth zattrs")


def _compute_depth_normalization(dataset_paths: list[str], input_key: Optional[str], cfg: DictConfig) -> dict:
    per_dataset = {}
    global_min = None
    global_max = None
    for dataset_path in dataset_paths:
        data_key = _resolve_depth_key_for_dataset(dataset_path, input_key)
        attrs = _read_depth_attrs(dataset_path, data_key)

        try:
            anchored_min, anchored_max, normalized = _extract_depth_stats(attrs)
        except ValueError:
            raise ValueError(
                f"Missing anchored_min/max in {dataset_path}/data/{data_key}/.zattrs"
            )

        anchored_min = float(anchored_min)
        anchored_max = float(anchored_max)
        if anchored_max <= anchored_min:
            raise ValueError(
                f"Invalid anchored range for {dataset_path}: min={anchored_min}, max={anchored_max}"
            )

        per_dataset[str(dataset_path)] = {
            "input_key": data_key,
            "anchored_min": anchored_min,
            "anchored_max": anchored_max,
            "normalized": bool(normalized),
        }

        global_min = anchored_min if global_min is None else min(global_min, anchored_min)
        global_max = anchored_max if global_max is None else max(global_max, anchored_max)

    if global_min is None or global_max is None:
        raise ValueError("Failed to compute global depth normalization; no datasets provided.")

    if global_max <= global_min:
        raise ValueError(
            f"Invalid global depth range: global_min={global_min}, global_max={global_max}"
        )

    override_min = cfg.get("global_min", None)
    override_max = cfg.get("global_max", None)
    if override_min is not None or override_max is not None:
        if override_min is None or override_max is None:
            raise ValueError(
                "depth_normalization.global_min and depth_normalization.global_max must be set together."
            )
        try:
            override_min = float(override_min)
            override_max = float(override_max)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "depth_normalization.global_min and depth_normalization.global_max must be numeric."
            ) from exc
        if override_max <= override_min:
            raise ValueError(
                f"Invalid global depth range override: global_min={override_min}, global_max={override_max}"
            )
        global_min = override_min
        global_max = override_max

    return {
        "enabled": True,
        "method": "anchored_minmax",
        "input_key": _normalize_data_key(input_key),
        "global_min": float(global_min),
        "global_max": float(global_max),
        "clamp": bool(cfg.get("clamp", True)),
        "per_dataset": per_dataset,
    }


def _save_depth_normalization(depth_norm: dict, save_dir: str):
    checkpoint_dir = pathlib.Path(save_dir) / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    norm_path = checkpoint_dir / "depth_normalization.json"
    with open(norm_path, "w", encoding="utf-8") as f:
        json.dump(depth_norm, f, indent=2, sort_keys=True)


def _sanitize_wandb_key(value: str) -> str:
    cleaned = []
    for ch in value:
        if ch.isalnum() or ch in ("_", "-", "."):
            cleaned.append(ch)
        else:
            cleaned.append("_")
    cleaned_str = "".join(cleaned).strip("_")
    return cleaned_str or "dataset"


def _sample_dataset_indices(dataset: torch.utils.data.Dataset, num_samples: int) -> list[int]:
    if num_samples <= 0:
        return []

    if hasattr(dataset, "sample_percentage_frames_from_random_episode"):
        try:
            if num_samples == 1:
                percentages = [0.5]
            else:
                step = 1.0 / (num_samples + 1)
                percentages = [(i + 1) * step for i in range(num_samples)]
            indices = dataset.sample_percentage_frames_from_random_episode(percentages=percentages)
            if indices:
                return indices[:num_samples]
        except Exception:
            pass

    dataset_len = len(dataset)
    if dataset_len <= num_samples:
        return list(range(dataset_len))
    return np.random.choice(dataset_len, size=num_samples, replace=False).tolist()


def _sample_random_episode_indices(
    dataset: MultiPrimitiveTrainDataset,
    seed: int,
) -> tuple[int, list[int]]:
    if not hasattr(dataset, "episode_metadata") or not hasattr(dataset, "indices"):
        raise ValueError("Dataset does not expose episode metadata; cannot sample episode")

    episode_to_indices = {}
    for local_idx, meta_idx in enumerate(dataset.indices):
        frame_info = dataset.episode_metadata[meta_idx]
        episode_idx = frame_info["episode_idx"]
        episode_to_indices.setdefault(episode_idx, []).append(local_idx)

    if not episode_to_indices:
        raise ValueError("No episodes available to sample from dataset")

    rng = random.Random(seed)
    episode_idx = rng.choice(list(episode_to_indices.keys()))
    indices = sorted(episode_to_indices[episode_idx])
    return episode_idx, indices


def _log_wandb_figure(fig: plt.Figure, tag: str):
    img_buffer = BytesIO()
    fig.savefig(img_buffer, format='png', dpi=150, bbox_inches='tight')
    img_buffer.seek(0)

    try:
        from PIL import Image
        pil_img = Image.open(img_buffer)
        wandb.log({tag: wandb.Image(pil_img)})
    except Exception:
        import tempfile
        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp:
            tmp_path = tmp.name
            fig.savefig(tmp_path, dpi=150, bbox_inches='tight')
        wandb.log({tag: wandb.Image(tmp_path)})
        os.unlink(tmp_path)
    finally:
        plt.close(fig)


def _range_mean(value, default: float) -> float:
    if value is None:
        return default
    try:
        if len(value) == 2:
            return 0.5 * (float(value[0]) + float(value[1]))
    except TypeError:
        pass
    if isinstance(value, (int, float)):
        return float(value)
    return default


def center_crop_and_resize(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    crop_scale: float,
    crop_ratio: float,
):
    """Center-crop inputs/targets and resize back to original size."""
    if crop_scale <= 0:
        return inputs, targets
    _, _, height, width = inputs.shape
    crop_h = max(1, min(height, int(round(height * crop_scale))))
    crop_w = max(1, min(width, int(round(width * crop_scale * crop_ratio))))
    if crop_h == height and crop_w == width:
        return inputs, targets
    top = max(0, (height - crop_h) // 2)
    left = max(0, (width - crop_w) // 2)
    inputs_crop = inputs[:, :, top:top + crop_h, left:left + crop_w]
    targets_crop = targets[:, :, top:top + crop_h, left:left + crop_w]
    inputs = F.interpolate(inputs_crop, size=(height, width), mode='bilinear', align_corners=False)
    targets = F.interpolate(targets_crop, size=(height, width), mode='nearest')
    targets = (targets > 0.5).to(targets.dtype)
    return inputs, targets


def _resolve_kernel_size(sigma: float, kernel_size: int = None) -> int:
    if kernel_size is None or kernel_size <= 0:
        size = int(round(6 * sigma)) + 1
    else:
        size = int(kernel_size)
    size = max(size, 3)
    if size % 2 == 0:
        size += 1
    return size


def _make_gaussian_kernel(kernel_size: int, sigma: float) -> torch.Tensor:
    coords = torch.arange(kernel_size, dtype=torch.float32)
    coords = coords - (kernel_size - 1) / 2.0
    grid_y, grid_x = torch.meshgrid(coords, coords)
    kernel = torch.exp(-(grid_x ** 2 + grid_y ** 2) / (2 * sigma ** 2))
    kernel = kernel / kernel.max()
    return kernel


def _apply_target_smoothing(
    targets: torch.Tensor,
    kernel: torch.Tensor,
    clamp: bool = True,
) -> torch.Tensor:
    if kernel is None:
        return targets
    if targets.dim() != 4:
        return targets
    targets_f = targets.float()
    kernel_f = kernel.to(device=targets_f.device, dtype=targets_f.dtype)
    k = kernel_f.shape[-1]
    weight = kernel_f.view(1, 1, k, k).repeat(targets_f.shape[1], 1, 1, 1)
    smoothed = F.conv2d(targets_f, weight, padding=k // 2, groups=targets_f.shape[1])
    if clamp:
        smoothed = smoothed.clamp(0.0, 1.0)
    return smoothed.to(dtype=targets.dtype)


@hydra.main(version_base=None, config_path="config", config_name="train_multi_primitive_affordance")
def train(cfg: DictConfig):
    """Main training loop for multi-primitive affordance models."""

    # Initialize accelerator
    accelerator = Accelerator(
        mixed_precision=cfg.get('mixed_precision', 'no'),
        gradient_accumulation_steps=cfg.get('gradient_accumulation_steps', 1),
        log_with="wandb" if WANDB_AVAILABLE and hasattr(cfg, 'logging') else None
    )

    # Ada-friendly TF32 for faster matmul/conv kernels (safe default for training).
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True  # Auto-tune kernels for fixed input sizes
        try:
            torch.set_float32_matmul_precision("high")
        except AttributeError:
            pass

    # One-line per rank to verify GPU assignment under torchrun/accelerate.
    if torch.cuda.is_available():
        torch.cuda.set_device(accelerator.local_process_index)
        device_name = torch.cuda.get_device_name(torch.cuda.current_device())
        print(
            f"[rank {accelerator.process_index} local_rank {accelerator.local_process_index}] "
            f"cuda={torch.cuda.current_device()} name={device_name}",
            flush=True,
        )
    else:
        print(
            f"[rank {accelerator.process_index} local_rank {accelerator.local_process_index}] device=cpu",
            flush=True,
        )

    # Set random seed for reproducibility
    set_seed(cfg.get('seed', 42))

    dataset_paths = _resolve_dataset_paths(cfg)

    # Setup logging
    if accelerator.is_main_process:
        logging.basicConfig(level=logging.INFO)
        logger = logging.getLogger(__name__)
        logger.info("Starting multi-primitive affordance training")
        logger.info(
            "Config snapshot -> dataset_paths=%s resize_to=%s batch_size=%s mixed_precision=%s",
            dataset_paths,
            cfg.get('resize_to'),
            cfg.get('batch_size'),
            cfg.get('mixed_precision', 'no'),
        )

        logger.info("Model config (effective) -> model_type=%s", cfg.get("model_type", "simple"))

    device = accelerator.device
    if accelerator.is_main_process:
        # Basic debug logging to avoid empty block syntax issues
        logging.getLogger(__name__).info(
            "Device=%s | primitives=%s | input=%s",
            device,
            cfg.get('num_primitives', 3),
            cfg.get('input_type', 'rgb')
        )

    # Core config values
    test_dataset_path = cfg.get('test_dataset_path', None)
    include_test_episode_in_train = cfg.get('include_test_episode_in_train', False)
    input_type = cfg.get('input_type', 'rgb')
    input_key = cfg.get('input_key', None)
    num_primitives = cfg.get('num_primitives', None)
    load_into_memory = cfg.get('load_into_memory', False)
    use_prev_affordance = cfg.get('use_prev_affordance', False)  # Get toggle setting
    use_goal_difference = cfg.get('use_goal_difference', False)
    if num_primitives is None:
        raise ValueError("num_primitives must be set in config or via override")

    visualization_cfg = cfg.get("visualization", {}) or {}
    depth_colormap = visualization_cfg.get("depth_colormap", "gray") or "gray"
    viz_kwargs = {"depth_colormap": depth_colormap}

    depth_normalization = None
    if input_type == "depth":
        depth_norm_cfg = cfg.get("depth_normalization", {}) or {}
        if depth_norm_cfg.get("enabled", True):
            norm_dataset_paths = list(dataset_paths)
            include_test = bool(depth_norm_cfg.get("include_test_dataset", False))
            if include_test and test_dataset_path:
                if str(test_dataset_path) not in norm_dataset_paths:
                    norm_dataset_paths.append(str(test_dataset_path))
            depth_normalization = _compute_depth_normalization(norm_dataset_paths, input_key, depth_norm_cfg)
            cfg.depth_normalization = depth_normalization
            if accelerator.is_main_process:
                _save_depth_normalization(depth_normalization, cfg.save_dir)
                logging.getLogger(__name__).info(
                    "Depth normalization -> global_min=%.6f global_max=%.6f clamp=%s",
                    depth_normalization["global_min"],
                    depth_normalization["global_max"],
                    depth_normalization.get("clamp", True),
                )

    # Create training and validation datasets (support multiple dataset paths)
    train_datasets = []
    val_datasets = []
    for dataset_path in dataset_paths:
        train_datasets.append(MultiPrimitiveTrainDataset(
            dataset_path=dataset_path,
            input_type=input_type,
            input_key=input_key,
            depth_normalization=depth_normalization,
            validation=False,
            validation_ratio=cfg.get('validation_ratio', 0.2),
            repeat=cfg.get('repeat', 1),
            seed=cfg.get('seed', 42),
            goal_sampling_strategy=cfg.get('goal_sampling_strategy', 'episode_end'),
            num_primitives=num_primitives,  # Pass expected number of primitives
            cfg=cfg,  # Pass full config for augmentation (like train_affordance.py)
            load_into_memory=load_into_memory,
            resize_to=tuple(cfg.resize_to) if cfg.get('resize_to') else None,
            use_prev_affordance=use_prev_affordance,  # Pass toggle setting
            future_horizon_frames=cfg.get('future_horizon_frames', 50)
        ))
        val_datasets.append(MultiPrimitiveTrainDataset(
            dataset_path=dataset_path,
            input_type=input_type,
            input_key=input_key,
            depth_normalization=depth_normalization,
            validation=True,
            validation_ratio=cfg.get('validation_ratio', 0.2),
            repeat=1,
            seed=cfg.get('seed', 42),
            goal_sampling_strategy=cfg.get('goal_sampling_strategy', 'episode_end'),
            num_primitives=num_primitives,  # Pass expected number of primitives
            cfg=cfg,  # Pass full config for augmentation (like train_affordance.py)
            load_into_memory=load_into_memory,
            resize_to=tuple(cfg.resize_to) if cfg.get('resize_to') else None,
            use_prev_affordance=use_prev_affordance,  # Pass toggle setting
            future_horizon_frames=cfg.get('future_horizon_frames', 50)
        ))

    train_dataset = train_datasets[0] if len(train_datasets) == 1 else ConcatDataset(train_datasets)
    val_dataset = val_datasets[0] if len(val_datasets) == 1 else ConcatDataset(val_datasets)

    # Validate that datasets match expected number of primitives
    detected_primitives = train_datasets[0].get_num_primitives()
    for idx, dataset in enumerate(train_datasets[1:], start=1):
        dataset_primitives = dataset.get_num_primitives()
        if dataset_primitives != detected_primitives:
            raise ValueError(
                f"Dataset {dataset_paths[idx]} has {dataset_primitives} primitives; "
                f"expected {detected_primitives} to match other datasets."
            )
    if detected_primitives != num_primitives:
        raise ValueError(
            f"Config specifies {num_primitives} primitives but dataset has {detected_primitives} primitive channels. "
            f"Please update config num_primitives to {detected_primitives} to match your data."
        )

    test_dataset = None
    test_episode_subset = None
    if test_dataset_path:
        test_dataset = MultiPrimitiveTrainDataset(
            dataset_path=test_dataset_path,
            input_type=input_type,
            input_key=input_key,
            depth_normalization=depth_normalization,
            validation=False,
            validation_ratio=0.0,
            repeat=1,
            seed=cfg.get('seed', 42),
            goal_sampling_strategy=cfg.get('goal_sampling_strategy', 'episode_end'),
            num_primitives=num_primitives,
            cfg=cfg,
            load_into_memory=load_into_memory,
            resize_to=tuple(cfg.resize_to) if cfg.get('resize_to') else None,
            use_prev_affordance=use_prev_affordance,
            future_horizon_frames=cfg.get('future_horizon_frames', 50)
        )

    if test_dataset is not None and include_test_episode_in_train:
        try:
            episode_idx, episode_indices = _sample_random_episode_indices(
                test_dataset,
                cfg.get('seed', 42),
            )
            test_episode_subset = Subset(test_dataset, episode_indices)
            train_dataset = ConcatDataset([train_dataset, test_episode_subset])
            if accelerator.is_main_process:
                logging.getLogger(__name__).info(
                    "Including test episode %s (%s frames) in training dataset",
                    episode_idx,
                    len(episode_indices),
                )
        except Exception as e:
            if accelerator.is_main_process:
                logging.getLogger(__name__).warning(
                    "include_test_episode_in_train enabled but failed to sample episode: %s",
                    e,
                )
    elif include_test_episode_in_train and test_dataset is None:
        if accelerator.is_main_process:
            logging.getLogger(__name__).warning(
                "include_test_episode_in_train is true but test_dataset_path is not set; skipping."
            )

    # Use accelerator's batch size (accelerator handles multi-GPU automatically)
    effective_batch_size = cfg.batch_size

    # Auto-optimize num_workers based on CPU cores and GPU count
    import os
    cpu_count = os.cpu_count() or 1
    gpu_count = accelerator.num_processes

    # For large batches from disk (zarr), need many workers to keep GPU fed
    # Rule: aim for ~4-8 samples per worker for good throughput
    samples_per_worker = 8
    min_workers_for_batch = max(4, effective_batch_size // samples_per_worker)
    
    optimal_workers = min(
        min_workers_for_batch,
        cpu_count - 2,  # Leave 2 cores for main process
        cfg.get('num_workers', 32)  # Use config value as cap
    )

    if accelerator.is_main_process:
        logging.getLogger(__name__).info(
            "Dataloader settings -> batch=%s workers=%s eff_batch=%s",
            effective_batch_size,
            optimal_workers,
            effective_batch_size * cfg.get('gradient_accumulation_steps', 1)
        )

    # Optimized DataLoader settings for continuous GPU utilization
    # Key insight: When load_into_memory=True, use 'fork' to share memory across workers
    # When load_into_memory=False, use 'spawn' for better zarr compatibility
    mp_context = None if optimal_workers == 0 else ('fork' if cfg.get('load_into_memory', False) else 'spawn')
    
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=effective_batch_size,
        shuffle=True,
        num_workers=optimal_workers,
        pin_memory=cfg.get('pin_memory', True),
        persistent_workers=cfg.get('persistent_workers', True) if optimal_workers > 0 else False,
        prefetch_factor=cfg.get('prefetch_factor', 4),
        drop_last=True,  # Ensure consistent batch sizes
        multiprocessing_context=mp_context,
        timeout=60 if optimal_workers > 0 else 0,  # Prevent blocking on slow workers
    )

    val_dataloader = DataLoader(
        val_dataset,
        batch_size=effective_batch_size,
        shuffle=False,
        num_workers=optimal_workers,
        pin_memory=cfg.get('pin_memory', True),
        persistent_workers=cfg.get('persistent_workers', True) if optimal_workers > 0 else False,
        prefetch_factor=cfg.get('prefetch_factor', 4),
        multiprocessing_context=mp_context,
        timeout=60 if optimal_workers > 0 else 0,  # Prevent blocking on slow workers
    )

    test_dataloader = None
    if test_dataset is not None:
        test_dataloader = DataLoader(
            test_dataset,
            batch_size=effective_batch_size,
            shuffle=False,
            num_workers=optimal_workers,
            pin_memory=cfg.get('pin_memory', True),
            persistent_workers=cfg.get('persistent_workers', True) if optimal_workers > 0 else False,
            prefetch_factor=cfg.get('prefetch_factor', 4),
            multiprocessing_context=mp_context,
            timeout=60 if optimal_workers > 0 else 0,  # Prevent blocking on slow workers
        )

    if accelerator.is_main_process:
        dataset_msg = (
            f"Dataset sizes -> train={len(train_dataset)} val={len(val_dataset)} "
            f"batches(train/val)={len(train_dataloader)}/{len(val_dataloader)}"
        )
        if test_episode_subset is not None:
            dataset_msg += f" train+=test_episode({len(test_episode_subset)})"
        if test_dataset is not None and test_dataloader is not None:
            dataset_msg += f" test={len(test_dataset)} batches(test)={len(test_dataloader)}"
        logging.getLogger(__name__).info(dataset_msg)

    # Determine input channels based on input type (goal-conditioned doubles the channels)
    # Add previous affordance channels if enabled
    in_channels = get_input_channels(
        input_type,
        use_prev_affordance=use_prev_affordance,
        num_primitives=num_primitives,
        use_goal_difference=use_goal_difference,
    )

    # Public clean-room path supports only simple U-Net.
    model_type = cfg.get('model_type', 'simple')
    if model_type != 'simple':
        raise ValueError(
            f"Unsupported model_type: '{model_type}'. "
            "This public repository supports only 'simple'."
        )
    if cfg.get('use_lightweight_model', False):
        model = SimpleMultiPrimitiveUnetLight(
            in_channels=in_channels,
            out_channels=num_primitives,
            base_channels=cfg.get('base_channels', 32),
            depth=cfg.get('depth', 3),
        )
    else:
        model = SimpleMultiPrimitiveUnet(
            in_channels=in_channels,
            out_channels=num_primitives,
        )

    if accelerator.is_main_process:
        logging.getLogger(__name__).info(
            "Model=%s (%s) params=%s",
            model_type,
            "lightweight" if cfg.get('use_lightweight_model', False) else "full",
            f"{sum(p.numel() for p in model.parameters()):,}"
        )
    
    # Compile model for 30-50% speedup (PyTorch 2.0+)
    if cfg.get('compile_model', False):
        if accelerator.is_main_process:
            logging.getLogger(__name__).info("Compiling model with torch.compile...")
        try:
            model = torch.compile(model, mode='max-autotune')
            if accelerator.is_main_process:
                logging.getLogger(__name__).info("Model compiled successfully")
        except Exception as e:
            if accelerator.is_main_process:
                logging.getLogger(__name__).warning(f"torch.compile failed: {e}, continuing without compilation")

    # Initialize augmentation - use GPU-accelerated version
    augmentation = GPUBatchAugmentation(cfg)
    val_center_crop = cfg.get('val_center_crop', False)
    val_center_crop_scale = 1.0
    val_center_crop_ratio = 1.0
    if val_center_crop:
        geom_cfg = cfg.get('augmentation', {}).get('geometric', cfg.get('augmentation', {}))
        val_center_crop_scale = _range_mean(geom_cfg.get('crop_scale', None), 1.0)
        val_center_crop_ratio = _range_mean(geom_cfg.get('crop_ratio', None), 1.0)
        if accelerator.is_main_process:
            logging.getLogger(__name__).info(
                "Validation center crop -> scale=%s ratio=%s",
                val_center_crop_scale,
                val_center_crop_ratio,
            )

    # Validation outputs will be handled in-memory for wandb logging

    # Balanced BCE loss for lit/unlit pixels
    class BalancedBCELoss(nn.Module):
        """Balanced BCE loss for binary or soft targets across all primitives."""

        def __init__(self, lit_weight=0.5, unlit_weight=0.5):
            super().__init__()
            self.lit_weight = lit_weight
            self.unlit_weight = unlit_weight

        def forward(self, predictions, targets):
            """
            Compute balanced BCE loss across all primitive channels.

            Args:
                predictions: [B, num_primitives, H, W] predicted affordance logits
                targets: [B, num_primitives, H, W] ground truth affordance maps (0-1)

            Returns:
                Balanced loss value
            """
            # Validate inputs
            if torch.isnan(predictions).any() or torch.isinf(predictions).any():
                return torch.tensor(0.0, device=predictions.device, requires_grad=True)

            if torch.isnan(targets).any() or torch.isinf(targets).any():
                return torch.tensor(0.0, device=predictions.device, requires_grad=True)

            # Compute BCE loss for all pixels
            bce = F.binary_cross_entropy_with_logits(
                predictions, targets, reduction='none'
            )

            # Soft masks for lit/unlit weighting
            lit_mask = targets
            unlit_mask = 1.0 - targets

            lit_bce = bce * lit_mask
            unlit_bce = bce * unlit_mask

            # Sum losses for each category
            lit_loss = lit_bce.sum()
            unlit_loss = unlit_bce.sum()

            # Count pixels in each category
            lit_count = lit_mask.sum()
            unlit_count = unlit_mask.sum()

            # Handle edge cases where there are no pixels in a category
            if lit_count == 0 and unlit_count == 0:
                # No valid pixels at all - return zero loss with gradient
                return torch.tensor(0.0, device=predictions.device, requires_grad=True)
            elif lit_count == 0:
                # Only unlit pixels - use unlit loss only
                return unlit_loss / (unlit_count + 1e-8)
            elif unlit_count == 0:
                # Only lit pixels - use lit loss only
                return lit_loss / (lit_count + 1e-8)
            else:
                # Both categories have pixels - compute balanced loss
                avg_lit_loss = lit_loss / (lit_count + 1e-8)
                avg_unlit_loss = unlit_loss / (unlit_count + 1e-8)

                # Weighted combination
                total_loss = self.lit_weight * avg_lit_loss + self.unlit_weight * avg_unlit_loss
                return total_loss

    # Initialize balanced loss with config parameters
    criterion = BalancedBCELoss(
        lit_weight=cfg.loss.get('lit_weight', 0.5),
        unlit_weight=cfg.loss.get('unlit_weight', 0.5)
    )

    target_smoothing_cfg = cfg.get('target_smoothing', {})
    target_smoothing_enabled = bool(target_smoothing_cfg.get('enabled', False))
    target_smoothing_kernel = None
    target_smoothing_clamp = bool(target_smoothing_cfg.get('clamp', True))
    if target_smoothing_enabled:
        smoothing_method = target_smoothing_cfg.get('method', 'gaussian')
        if smoothing_method != 'gaussian':
            raise ValueError(
                f"Unsupported target smoothing method '{smoothing_method}'. Use 'gaussian'."
            )
        smoothing_sigma = float(target_smoothing_cfg.get('sigma', 2.0))
        kernel_size = target_smoothing_cfg.get('kernel_size', None)
        kernel_size = _resolve_kernel_size(smoothing_sigma, kernel_size)
        target_smoothing_kernel = _make_gaussian_kernel(kernel_size, smoothing_sigma)
        if accelerator.is_main_process:
            logging.getLogger(__name__).info(
                "Target smoothing enabled -> method=%s sigma=%.3f kernel=%s clamp=%s",
                smoothing_method,
                smoothing_sigma,
                kernel_size,
                target_smoothing_clamp,
            )

    def _spatial_softmax_ce_loss(
        logits: torch.Tensor,
        targets: torch.Tensor,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        """Spatial softmax + cross-entropy over pixel index."""
        if logits.dim() != 4 or targets.dim() != 4:
            return torch.tensor(0.0, device=logits.device, requires_grad=True)

        batch, primitives, height, width = logits.shape
        logits_flat = logits.view(batch * primitives, height * width)
        targets_flat = targets.view(batch * primitives, height * width)

        target_sum = targets_flat.sum(dim=1)
        valid = target_sum > 0
        if not torch.any(valid):
            return torch.tensor(0.0, device=logits.device, requires_grad=True)

        target_idx = targets_flat.argmax(dim=1)
        temperature = max(float(temperature), 1e-6)
        log_probs = F.log_softmax(logits_flat / temperature, dim=1)
        idx = torch.arange(logits_flat.size(0), device=logits.device)
        loss = -log_probs[idx, target_idx]
        return loss[valid].mean()

    def _sparsity_penalty(logits: torch.Tensor) -> torch.Tensor:
        """Encourage sparse predictions by penalizing mean probability."""
        return torch.sigmoid(logits).mean()

    loss_cfg = cfg.get('loss', {})
    sparsity_cfg = loss_cfg.get('sparsity_penalty', {})
    sparsity_enabled = bool(sparsity_cfg.get('enabled', False))
    sparsity_weight = float(sparsity_cfg.get('weight', 0.0))

    spatial_cfg = loss_cfg.get('spatial_softmax', {})
    spatial_enabled = bool(spatial_cfg.get('enabled', False))
    spatial_weight = float(spatial_cfg.get('weight', 0.0))
    spatial_temperature = float(spatial_cfg.get('temperature', 1.0))
    spatial_use_smoothed_targets = bool(spatial_cfg.get('use_smoothed_targets', True))

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.optimizer.lr, weight_decay=1e-4)

    # Simple learning rate scheduler
    scheduler = None

    # Initialize wandb
    if WANDB_AVAILABLE and hasattr(cfg, 'logging'):
        wandb_cfg = OmegaConf.to_container(cfg, resolve=True)
        accelerator.init_trackers(
            project_name=cfg.logging.project,
            config=wandb_cfg,
            init_kwargs={
                "wandb": {
                    "entity": cfg.logging.entity,
                    "name": cfg.logging.name,
                    "tags": cfg.logging.tags + [f"primitives_{num_primitives}", f"input_{input_type}"],
                    "notes": cfg.logging.notes,
                    "mode": cfg.logging.mode,
                }
            }
        )

    # Prepare everything with accelerator
    if test_dataloader is not None:
        model, optimizer, train_dataloader, val_dataloader, test_dataloader = accelerator.prepare(
            model, optimizer, train_dataloader, val_dataloader, test_dataloader
        )
    else:
        model, optimizer, train_dataloader, val_dataloader = accelerator.prepare(
            model, optimizer, train_dataloader, val_dataloader
        )

    lr_scheduler_type = cfg.get('lr_scheduler', 'plateau')
    scheduler_step_on = "epoch"
    if lr_scheduler_type == "warmup_cosine":
        # Warmup + cosine schedule per optimizer step (not per epoch).
        grad_accum_steps = cfg.get('gradient_accumulation_steps', 1)
        steps_per_epoch = (len(train_dataloader) + grad_accum_steps - 1) // grad_accum_steps
        total_steps = max(1, steps_per_epoch * cfg.epochs)
        warmup_steps = min(cfg.get('lr_warmup_steps', 0), total_steps)
        warmup_start_factor = max(cfg.get('lr_warmup_start_factor', 1e-3), 1e-8)
        min_lr = cfg.get('lr_min', 0.0)

        if warmup_steps >= total_steps:
            scheduler = torch.optim.lr_scheduler.LinearLR(
                optimizer,
                start_factor=warmup_start_factor,
                end_factor=1.0,
                total_iters=total_steps,
            )
        elif warmup_steps > 0:
            warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
                optimizer,
                start_factor=warmup_start_factor,
                end_factor=1.0,
                total_iters=warmup_steps,
            )
            cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=max(1, total_steps - warmup_steps),
                eta_min=min_lr,
            )
            scheduler = torch.optim.lr_scheduler.SequentialLR(
                optimizer,
                schedulers=[warmup_scheduler, cosine_scheduler],
                milestones=[warmup_steps],
            )
        else:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=total_steps,
                eta_min=min_lr,
            )

        scheduler_step_on = "step"
        if accelerator.is_main_process:
            logging.getLogger(__name__).info(
                "LR schedule -> type=%s base_lr=%s warmup_steps=%s total_steps=%s min_lr=%s",
                lr_scheduler_type,
                cfg.optimizer.lr,
                warmup_steps,
                total_steps,
                min_lr,
            )
    elif lr_scheduler_type == "plateau":
        scheduler_patience = cfg.get('scheduler_patience', 10)
        scheduler_factor = cfg.get('scheduler_factor', 0.5)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=scheduler_factor,
            patience=scheduler_patience,
            verbose=accelerator.is_main_process,
        )
        if accelerator.is_main_process:
            logging.getLogger(__name__).info(
                "LR schedule -> type=%s patience=%s factor=%s",
                lr_scheduler_type,
                scheduler_patience,
                scheduler_factor,
            )
    else:
        raise ValueError(
            f"Unsupported lr_scheduler '{lr_scheduler_type}'. Use 'warmup_cosine' or 'plateau'."
        )

    max_grad_norm = cfg.get('max_grad_norm', 1.0)  # Gradient clipping threshold

    # Resume from checkpoint if specified
    start_epoch = 0
    best_val_loss = float('inf')
    if cfg.get('resume_from'):
        resume_path = pathlib.Path(cfg.resume_from).expanduser()
        if resume_path.exists():
            if accelerator.is_main_process:
                logging.getLogger(__name__).info(f"Resuming from checkpoint: {resume_path}")
            checkpoint = torch.load(resume_path, map_location='cpu')
            
            # Load model state
            unwrapped_model = accelerator.unwrap_model(model)
            unwrapped_model.load_state_dict(checkpoint['model_state_dict'])
            
            # Load optimizer and scheduler states
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            try:
                scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            except Exception as e:
                logging.getLogger(__name__).warning(
                    "Failed to load scheduler state; continuing with new schedule: %s", e
                )
            
            # Resume from next epoch
            start_epoch = checkpoint.get('epoch', 0) + 1
            best_val_loss = checkpoint.get('best_val_loss', checkpoint.get('val_loss', float('inf')))
            
            if accelerator.is_main_process:
                logging.getLogger(__name__).info(f"Resumed from epoch {start_epoch}, best_val_loss={best_val_loss:.6f}")
        else:
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")

    # Training loop
    for epoch in range(start_epoch, cfg.epochs):
        epoch_start_time = time.time()

        # Training phase
        model.train()
        train_loss = 0.0
        num_train_batches = 0
        train_target_energy = 0.0
        train_target_energy_batches = 0

        train_pbar = tqdm(
            train_dataloader,
            desc=f"Epoch {epoch+1}/{cfg.epochs} - Training",
            disable=not accelerator.is_main_process
        )

        for batch_idx, (inputs, targets) in enumerate(train_pbar):
            # Move to GPU first (accelerator already handles device placement)
            
            # Validate tensor shapes
            if inputs.dim() != 4:
                continue
            if targets.dim() != 4:
                continue

            # Validate input ranges (before normalization)
            # if input_type == 'rgb' and inputs.max() > 300:
            #     logging.getLogger(__name__).warning(
            #         "RGB inputs appear unnormalized (max=%s)", inputs.max().item()
            #     )

            # Normalize inputs based on input type (happens on GPU, very fast)
            inputs = normalize_inputs(inputs, input_type, use_prev_affordance=use_prev_affordance)
            # if accelerator.is_main_process and batch_idx % 50 == 0:
            #     lit_before = (targets > 0.5).sum().item()
            #     zero_before = (targets.sum(dim=(-2, -1)) == 0).sum().item()
            #     logging.getLogger(__name__).info(
            #         "📊 Batch %d BEFORE aug: total_lit=%d, zero_lit_samples=%d/%d",
            #         batch_idx, lit_before, zero_before, targets.shape[0]
            #     )
            # Apply augmentation only if enabled
            if cfg.get('use_augmentation', False):
                # Save debug visualizations (first batch of first epoch only)
                if cfg.get('debug_augmentation', False) and epoch == 0 and batch_idx == 0 and accelerator.is_main_process:
                    import os
                    debug_dir = cfg.get('debug_save_dir', './outputs/augmentation_debug')
                    os.makedirs(debug_dir, exist_ok=True)
                    
                    # Save a few samples before augmentation
                    num_debug_samples = min(4, inputs.shape[0])
                    for i in range(num_debug_samples):
                        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
                        
                        # Current RGB (first 3 channels) - already normalized to [0, 1] range
                        current_rgb = inputs[i, :3].cpu().permute(1, 2, 0).numpy()
                        axes[0].imshow(current_rgb.clip(0, 1))
                        axes[0].set_title('Before Aug: Current RGB (normalized)')
                        axes[0].axis('off')
                        
                        # Goal RGB (next 3 channels) - already normalized to [0, 1] range
                        goal_rgb = inputs[i, 3:6].cpu().permute(1, 2, 0).numpy()
                        axes[1].imshow(goal_rgb.clip(0, 1))
                        axes[1].set_title('Before Aug: Goal RGB (normalized)')
                        axes[1].axis('off')
                        
                        # Target mask overlay
                        axes[2].imshow(current_rgb)
                        if targets[i].max() > 0:
                            mask = targets[i, 0].cpu().numpy()
                            axes[2].imshow(mask, alpha=0.5, cmap='jet')
                        axes[2].set_title('Before Aug: Current + Mask')
                        axes[2].axis('off')
                        
                        plt.tight_layout()
                        plt.savefig(f'{debug_dir}/epoch{epoch}_batch{batch_idx}_sample{i}_before.png', dpi=100, bbox_inches='tight')
                        plt.close()
                
                augmentation.train()
                inputs_aug, targets_aug = augmentation(inputs, targets)
                
                # Save after augmentation
                if cfg.get('debug_augmentation', False) and epoch == 0 and batch_idx == 0 and accelerator.is_main_process:
                    for i in range(num_debug_samples):
                        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
                        
                        # Current RGB (first 3 channels) - normalized [0, 1] range after aug
                        current_rgb = inputs_aug[i, :3].cpu().permute(1, 2, 0).numpy()
                        axes[0].imshow(current_rgb.clip(0, 1))
                        axes[0].set_title('After Aug: Current RGB (augmented)')
                        axes[0].axis('off')
                        
                        # Goal RGB (next 3 channels) - normalized [0, 1] range after aug
                        goal_rgb = inputs_aug[i, 3:6].cpu().permute(1, 2, 0).numpy()
                        axes[1].imshow(goal_rgb.clip(0, 1))
                        axes[1].set_title('After Aug: Goal RGB (augmented)')
                        axes[1].axis('off')
                        
                        # Target mask overlay
                        axes[2].imshow(current_rgb.clip(0, 1))
                        if targets_aug[i].max() > 0:
                            mask = targets_aug[i, 0].cpu().numpy()
                            axes[2].imshow(mask, alpha=0.5, cmap='jet')
                        axes[2].set_title('After Aug: Current + Mask')
                        axes[2].axis('off')
                        
                        plt.tight_layout()
                        plt.savefig(f'{debug_dir}/epoch{epoch}_batch{batch_idx}_sample{i}_after.png', dpi=100, bbox_inches='tight')
                        plt.close()
                    
                    logging.getLogger(__name__).info(f"Debug augmentation visualizations saved to {debug_dir}")
                
                inputs, targets = inputs_aug, targets_aug

            # Append goal-current difference after all augmentations/crops
            inputs = append_goal_difference(
                inputs,
                input_type,
                use_goal_difference=use_goal_difference,
            )

            # Ensure consistent dtype with model
            model_dtype = next(model.parameters()).dtype
            inputs = inputs.to(model_dtype)
            targets = targets.to(model_dtype)

            # === SANITY CHECK: Log lit pixel statistics ===
            # if accelerator.is_main_process and batch_idx % 50 == 0:
            #     lit_pixels_per_sample = (targets > 0.5).sum(dim=(-2, -1))  # [B, num_primitives]
            #     total_lit = lit_pixels_per_sample.sum().item()
            #     samples_with_lit = (lit_pixels_per_sample.sum(dim=-1) > 0).sum().item()
            #     avg_lit_per_sample = lit_pixels_per_sample.float().mean().item()
            #     max_lit = lit_pixels_per_sample.max().item()
            #     min_lit = lit_pixels_per_sample.min().item()
            #     zero_lit_samples = (lit_pixels_per_sample.sum(dim=-1) == 0).sum().item()
                
            #     logging.getLogger(__name__).info(
            #         "🔍 Batch %d lit pixel stats: total=%d, samples_with_lit=%d/%d, "
            #         "avg_per_sample=%.2f, min=%d, max=%d, zero_lit_samples=%d",
            #         batch_idx, total_lit, samples_with_lit, targets.shape[0],
            #         avg_lit_per_sample, min_lit, max_lit, zero_lit_samples
            #     )

            # Forward pass - model outputs [B, num_primitives, H, W]
            output = model(inputs)

            # Compute balanced loss directly on multi-dimensional output
            # The BalancedBCELoss handles the multi-primitive structure
            loss_targets = targets
            if target_smoothing_enabled:
                loss_targets = _apply_target_smoothing(
                    targets,
                    target_smoothing_kernel,
                    clamp=target_smoothing_clamp
                )
            base_loss = criterion(output, loss_targets)
            loss = base_loss
            if target_smoothing_enabled:
                train_target_energy += float(loss_targets.float().mean().item())
                train_target_energy_batches += 1

            spatial_loss = None
            if spatial_enabled and spatial_weight != 0.0:
                spatial_targets = loss_targets if spatial_use_smoothed_targets else targets
                spatial_loss = _spatial_softmax_ce_loss(
                    output,
                    spatial_targets,
                    temperature=spatial_temperature,
                )
                loss = loss + spatial_weight * spatial_loss

            sparsity_loss = None
            if sparsity_enabled and sparsity_weight != 0.0:
                sparsity_loss = _sparsity_penalty(output)
                loss = loss + sparsity_weight * sparsity_loss

            # Check for invalid loss values
            if torch.isnan(loss) or torch.isinf(loss):
                # print(f"⚠️ Warning: Invalid loss detected (NaN/Inf) at batch {batch_idx}, epoch {epoch+1}")
                # print(f"   Loss value: {loss}")
                # print(f"   Output stats - min: {output.min().item():.4f}, max: {output.max().item():.4f}")
                # print(f"   Target stats - min: {targets.min().item():.4f}, max: {targets.max().item():.4f}")

                # Skip this batch by using zero loss
                loss = torch.tensor(0.0, device=output.device, requires_grad=True)

            # Use gradient accumulation context manager
            with accelerator.accumulate(model):
                # Backward pass
                accelerator.backward(loss)
                accelerator.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()
                optimizer.zero_grad()
                if (
                    scheduler is not None
                    and scheduler_step_on == "step"
                    and accelerator.sync_gradients
                ):
                    scheduler.step()

            # Accumulate loss
            train_loss += loss.item()
            num_train_batches += 1

            if accelerator.is_main_process:
                train_pbar.set_postfix({'train_loss': loss.item()})

            # Debug: Log gradient accumulation status
            if accelerator.is_main_process and batch_idx % 64 == 0:
                is_accumulating = not accelerator.sync_gradients
                if not is_accumulating:
                    if accelerator.num_processes > 1:
                        logging.getLogger(__name__).info(
                            "Optimizer step at batch %s (DDP gradients synced)", batch_idx
                        )
                    else:
                        logging.getLogger(__name__).info(
                            "Optimizer step at batch %s (single GPU)", batch_idx
                        )
                else:
                    logging.getLogger(__name__).info(
                        "Gradient accumulation at batch %s (gradients accumulating)",
                        batch_idx
                    )

                # Log to wandb
                if WANDB_AVAILABLE and hasattr(cfg, 'logging'):
                    log_payload = {
                        'train_loss': loss.item(),
                        'train_bce_loss': base_loss.item(),
                        'epoch': epoch,
                        'batch': batch_idx,
                        'learning_rate': optimizer.param_groups[0]['lr'],
                    }
                    if spatial_loss is not None:
                        log_payload['train_spatial_loss'] = spatial_loss.item()
                    if sparsity_loss is not None:
                        log_payload['train_sparsity_penalty'] = sparsity_loss.item()
                    accelerator.log(log_payload)

        # Validation phase
        model.eval()
        val_loss = 0.0
        num_val_batches = 0
        val_target_energy = 0.0
        val_target_energy_batches = 0

        did_log_val_viz = False
        val_pbar = tqdm(
            val_dataloader,
            desc=f"Epoch {epoch+1}/{cfg.epochs} - Validation",
            disable=not accelerator.is_main_process
        )

        with torch.no_grad():
            for batch_idx, (inputs, targets) in enumerate(val_pbar):
                # Validate tensor shapes
                if inputs.dim() != 4:
                #     print(f"⚠️ Warning: Unexpected validation input dimensions {inputs.dim()}, expected 4")
                    loss = torch.tensor(0.0, device=inputs.device, requires_grad=True)
                    val_loss += loss.item()
                    num_val_batches += 1
                    continue
                if targets.dim() != 4:
                #     print(f"⚠️ Warning: Unexpected validation target dimensions {targets.dim()}, expected 4")
                    loss = torch.tensor(0.0, device=inputs.device, requires_grad=True)
                    val_loss += loss.item()
                    num_val_batches += 1
                    continue

                # Normalize inputs based on input type
                inputs = normalize_inputs(inputs, input_type, use_prev_affordance=use_prev_affordance)

                if val_center_crop:
                    inputs, targets = center_crop_and_resize(
                        inputs,
                        targets,
                        crop_scale=val_center_crop_scale,
                        crop_ratio=val_center_crop_ratio,
                    )

                # Append goal-current difference after resizing/cropping
                inputs = append_goal_difference(
                    inputs,
                    input_type,
                    use_goal_difference=use_goal_difference,
                )

                # Ensure consistent dtype with model
                model_dtype = next(model.parameters()).dtype
                inputs = inputs.to(model_dtype)
                targets = targets.to(model_dtype)

                # No stochastic augmentation during validation
                augmentation.eval()

                # Forward pass
                output = model(inputs)

                # Compute balanced loss directly on multi-dimensional output
                loss_targets = targets
                if target_smoothing_enabled:
                    loss_targets = _apply_target_smoothing(
                        targets,
                        target_smoothing_kernel,
                        clamp=target_smoothing_clamp
                    )
                base_loss = criterion(output, loss_targets)
                loss = base_loss
                if target_smoothing_enabled:
                    val_target_energy += float(loss_targets.float().mean().item())
                    val_target_energy_batches += 1

                if spatial_enabled and spatial_weight != 0.0:
                    spatial_targets = loss_targets if spatial_use_smoothed_targets else targets
                    spatial_loss = _spatial_softmax_ce_loss(
                        output,
                        spatial_targets,
                        temperature=spatial_temperature,
                    )
                    loss = loss + spatial_weight * spatial_loss

                if sparsity_enabled and sparsity_weight != 0.0:
                    sparsity_loss = _sparsity_penalty(output)
                    loss = loss + sparsity_weight * sparsity_loss

                # Check for invalid loss values
                if torch.isnan(loss) or torch.isinf(loss):
                #     print(f"⚠️ Warning: Invalid validation loss detected (NaN/Inf) at batch {batch_idx}, epoch {epoch+1}")
                #     print(f"   Loss value: {loss}")
                    loss = torch.tensor(0.0, device=output.device, requires_grad=True)

                val_loss += loss.item()
                num_val_batches += 1

                if accelerator.is_main_process:
                    val_pbar.set_postfix({'val_loss': loss.item()})

                # Save visualization every validation pass (first batch only)
                if accelerator.is_main_process and not did_log_val_viz:
                    did_log_val_viz = True

                    if WANDB_AVAILABLE and hasattr(cfg, 'logging'):
                        if len(val_datasets) <= 1:
                            # Use frames from the current validation batch for visualization
                            # This ensures we don't have index out of bounds issues
                            try:
                                # Sample frames evenly distributed across the current batch
                                batch_size = len(inputs)
                                num_samples = min(4, batch_size)  # Don't try to sample more than available

                                if batch_size >= 4:
                                    # Sample at 20%, 40%, 60%, 80% positions in the current batch
                                    step = batch_size // (num_samples + 1)
                                    viz_indices = [step * (i + 1) for i in range(num_samples)]
                                else:
                                    # If batch is smaller than 4, just use available samples
                                    viz_indices = list(range(batch_size))

                                # Select frames from current batch
                                sample_inputs = inputs[viz_indices]
                                sample_targets = targets[viz_indices]
                                sample_predictions = output[viz_indices]

                            except Exception:
                                # Fallback to first few frames
                                num_samples = min(4, len(inputs))
                                sample_inputs = inputs[:num_samples]
                                sample_targets = targets[:num_samples]
                                sample_predictions = output[:num_samples]

                            try:
                                # Create comprehensive visualization using shared module
                                fig = create_validation_visualization_grid(
                                    inputs=sample_inputs,
                                    targets=sample_targets,
                                    predictions=sample_predictions,
                                    epoch=epoch,
                                    num_primitives=num_primitives,
                                    num_samples=min(4, len(sample_inputs)),
                                    include_overlays=True,
                                    overlay_alpha=0.7,
                                    **viz_kwargs
                                )

                                _log_wandb_figure(fig, "validation_visualizations")
                                if target_smoothing_enabled and target_smoothing_cfg.get('visualize', False):
                                    smoothed_targets = _apply_target_smoothing(
                                        sample_targets,
                                        target_smoothing_kernel,
                                        clamp=target_smoothing_clamp
                                    )
                                    fig = create_validation_visualization_grid(
                                        inputs=sample_inputs,
                                        targets=smoothed_targets,
                                        predictions=sample_predictions,
                                        epoch=epoch,
                                        num_primitives=num_primitives,
                                        num_samples=min(4, len(sample_inputs)),
                                        include_overlays=True,
                                        overlay_alpha=0.7,
                                        **viz_kwargs
                                    )
                                    _log_wandb_figure(fig, "validation_visualizations_smoothed")

                            except Exception as e:
                                print(f"Warning: Failed to create validation visualization: {e}")
                        else:
                            for dataset_idx, dataset in enumerate(val_datasets):
                                try:
                                    sample_indices = _sample_dataset_indices(dataset, num_samples=4)
                                    if not sample_indices:
                                        continue

                                    samples = [dataset[i] for i in sample_indices]
                                    sample_inputs = torch.stack([sample[0] for sample in samples]).to(device)
                                    sample_targets = torch.stack([sample[1] for sample in samples]).to(device)

                                    sample_inputs = normalize_inputs(
                                        sample_inputs, input_type, use_prev_affordance=use_prev_affordance
                                    )
                                    if val_center_crop:
                                        sample_inputs, sample_targets = center_crop_and_resize(
                                            sample_inputs,
                                            sample_targets,
                                            crop_scale=val_center_crop_scale,
                                            crop_ratio=val_center_crop_ratio,
                                        )

                                    sample_inputs = append_goal_difference(
                                        sample_inputs,
                                        input_type,
                                        use_goal_difference=use_goal_difference,
                                    )

                                    sample_inputs = sample_inputs.to(model_dtype)
                                    sample_targets = sample_targets.to(model_dtype)
                                    sample_predictions = model(sample_inputs)

                                    fig = create_validation_visualization_grid(
                                        inputs=sample_inputs,
                                        targets=sample_targets,
                                        predictions=sample_predictions,
                                        epoch=epoch,
                                        num_primitives=num_primitives,
                                        num_samples=min(4, len(sample_inputs)),
                                        include_overlays=True,
                                        overlay_alpha=0.7,
                                        **viz_kwargs
                                    )

                                    dataset_name = process_dataset_name(dataset_paths[dataset_idx])
                                    dataset_tag = _sanitize_wandb_key(f"{dataset_idx + 1}_{dataset_name}")
                                    wandb_key = f"validation_visualizations/{dataset_tag}"
                                    _log_wandb_figure(fig, wandb_key)
                                    if target_smoothing_enabled and target_smoothing_cfg.get('visualize', False):
                                        smoothed_targets = _apply_target_smoothing(
                                            sample_targets,
                                            target_smoothing_kernel,
                                            clamp=target_smoothing_clamp
                                        )
                                        fig = create_validation_visualization_grid(
                                            inputs=sample_inputs,
                                            targets=smoothed_targets,
                                            predictions=sample_predictions,
                                            epoch=epoch,
                                            num_primitives=num_primitives,
                                            num_samples=min(4, len(sample_inputs)),
                                            include_overlays=True,
                                            overlay_alpha=0.7,
                                            **viz_kwargs
                                        )
                                        smoothed_key = f"validation_visualizations_smoothed/{dataset_tag}"
                                        _log_wandb_figure(fig, smoothed_key)

                                except Exception as e:
                                    logging.getLogger(__name__).warning(
                                        "Failed to create validation visualization for dataset %s: %s",
                                        dataset_paths[dataset_idx],
                                        e
                                    )

        test_loss = 0.0
        num_test_batches = 0
        test_target_energy = 0.0
        test_target_energy_batches = 0
        if test_dataloader is not None:
            test_pbar = tqdm(
                test_dataloader,
                desc=f"Epoch {epoch+1}/{cfg.epochs} - Test",
                disable=not accelerator.is_main_process
            )
            with torch.no_grad():
                for batch_idx, (inputs, targets) in enumerate(test_pbar):
                    if inputs.dim() != 4:
                        loss = torch.tensor(0.0, device=inputs.device, requires_grad=True)
                        test_loss += loss.item()
                        num_test_batches += 1
                        continue
                    if targets.dim() != 4:
                        loss = torch.tensor(0.0, device=inputs.device, requires_grad=True)
                        test_loss += loss.item()
                        num_test_batches += 1
                        continue

                    inputs = normalize_inputs(inputs, input_type, use_prev_affordance=use_prev_affordance)

                    if val_center_crop:
                        inputs, targets = center_crop_and_resize(
                            inputs,
                            targets,
                            crop_scale=val_center_crop_scale,
                            crop_ratio=val_center_crop_ratio,
                        )

                    inputs = append_goal_difference(
                        inputs,
                        input_type,
                        use_goal_difference=use_goal_difference,
                    )

                    model_dtype = next(model.parameters()).dtype
                    inputs = inputs.to(model_dtype)
                    targets = targets.to(model_dtype)

                    augmentation.eval()

                    output = model(inputs)
                    loss_targets = targets
                    if target_smoothing_enabled:
                        loss_targets = _apply_target_smoothing(
                            targets,
                            target_smoothing_kernel,
                            clamp=target_smoothing_clamp
                        )
                    base_loss = criterion(output, loss_targets)
                    loss = base_loss
                    if target_smoothing_enabled:
                        test_target_energy += float(loss_targets.float().mean().item())
                        test_target_energy_batches += 1

                    if spatial_enabled and spatial_weight != 0.0:
                        spatial_targets = loss_targets if spatial_use_smoothed_targets else targets
                        spatial_loss = _spatial_softmax_ce_loss(
                            output,
                            spatial_targets,
                            temperature=spatial_temperature,
                        )
                        loss = loss + spatial_weight * spatial_loss

                    if sparsity_enabled and sparsity_weight != 0.0:
                        sparsity_loss = _sparsity_penalty(output)
                        loss = loss + sparsity_weight * sparsity_loss

                    if torch.isnan(loss) or torch.isinf(loss):
                        loss = torch.tensor(0.0, device=output.device, requires_grad=True)

                    test_loss += loss.item()
                    num_test_batches += 1

                    if accelerator.is_main_process:
                        test_pbar.set_postfix({'test_loss': loss.item()})

                    if accelerator.is_main_process and batch_idx == 0:
                        try:
                            batch_size = len(inputs)
                            num_samples = min(4, batch_size)

                            if batch_size >= 4:
                                step = batch_size // (num_samples + 1)
                                viz_indices = [step * (i + 1) for i in range(num_samples)]
                            else:
                                viz_indices = list(range(batch_size))

                            sample_inputs = inputs[viz_indices]
                            sample_targets = targets[viz_indices]
                            sample_predictions = output[viz_indices]

                        except Exception as e:
                            num_samples = min(4, len(inputs))
                            sample_inputs = inputs[:num_samples]
                            sample_targets = targets[:num_samples]
                            sample_predictions = output[:num_samples]

                        if WANDB_AVAILABLE and hasattr(cfg, 'logging'):
                            try:
                                fig = create_validation_visualization_grid(
                                    inputs=sample_inputs,
                                    targets=sample_targets,
                                    predictions=sample_predictions,
                                    epoch=epoch,
                                    num_primitives=num_primitives,
                                    num_samples=min(4, len(sample_inputs)),
                                    include_overlays=True,
                                    overlay_alpha=0.7,
                                    **viz_kwargs
                                )

                                img_buffer = BytesIO()
                                fig.savefig(img_buffer, format='png', dpi=150, bbox_inches='tight')
                                img_buffer.seek(0)

                                try:
                                    from PIL import Image
                                    pil_img = Image.open(img_buffer)
                                    wandb.log({'test_visualizations': wandb.Image(pil_img)})
                                except Exception as e:
                                    import tempfile
                                    with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp:
                                        tmp_path = tmp.name
                                        fig.savefig(tmp_path, dpi=150, bbox_inches='tight')
                                    wandb.log({'test_visualizations': wandb.Image(tmp_path)})
                                    os.unlink(tmp_path)

                                plt.close(fig)
                                if target_smoothing_enabled and target_smoothing_cfg.get('visualize', False):
                                    smoothed_targets = _apply_target_smoothing(
                                        sample_targets,
                                        target_smoothing_kernel,
                                        clamp=target_smoothing_clamp
                                    )
                                    fig = create_validation_visualization_grid(
                                        inputs=sample_inputs,
                                        targets=smoothed_targets,
                                        predictions=sample_predictions,
                                        epoch=epoch,
                                        num_primitives=num_primitives,
                                        num_samples=min(4, len(sample_inputs)),
                                        include_overlays=True,
                                        overlay_alpha=0.7,
                                        **viz_kwargs
                                    )

                                    img_buffer = BytesIO()
                                    fig.savefig(img_buffer, format='png', dpi=150, bbox_inches='tight')
                                    img_buffer.seek(0)

                                    try:
                                        from PIL import Image
                                        pil_img = Image.open(img_buffer)
                                        wandb.log({'test_visualizations_smoothed': wandb.Image(pil_img)})
                                    except Exception as e:
                                        import tempfile
                                        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp:
                                            tmp_path = tmp.name
                                            fig.savefig(tmp_path, dpi=150, bbox_inches='tight')
                                        wandb.log({'test_visualizations_smoothed': wandb.Image(tmp_path)})
                                        os.unlink(tmp_path)

                                    plt.close(fig)

                            except Exception as e:
                                print(f"Warning: Failed to create test visualization: {e}")

        # Calculate average losses
        avg_train_loss = train_loss / max(num_train_batches, 1)
        avg_val_loss = val_loss / max(num_val_batches, 1)
        avg_test_loss = None
        if test_dataloader is not None:
            avg_test_loss = test_loss / max(num_test_batches, 1)

        epoch_duration = time.time() - epoch_start_time

        # Get GPU memory usage
        gpu_memory = {}
        if torch.cuda.is_available() and accelerator.is_main_process:
            try:
                gpu_memory = {
                    'gpu_memory_allocated': torch.cuda.memory_allocated() / 1024**3,  # GB
                    'gpu_memory_reserved': torch.cuda.memory_reserved() / 1024**3,   # GB
                    'gpu_memory_cached': torch.cuda.memory_reserved() / 1024**3,     # GB
                    'gpu_memory_peak': torch.cuda.max_memory_allocated() / 1024**3,  # GB
                }

                # Reset peak memory stats for next epoch
                torch.cuda.reset_peak_memory_stats()
            except:
                gpu_memory = {}

        if scheduler is not None and scheduler_step_on == "epoch":
            scheduler.step(avg_val_loss)

        # Log epoch metrics
        if WANDB_AVAILABLE and hasattr(cfg, 'logging'):
            log_data = {
                'epoch': epoch + 1,
                'train_loss': avg_train_loss,
                'val_loss': avg_val_loss,
                'learning_rate': optimizer.param_groups[0]['lr'],
                'epoch_duration': epoch_duration,
                **gpu_memory
            }
            if avg_test_loss is not None:
                log_data['test_loss'] = avg_test_loss
            if target_smoothing_enabled:
                if train_target_energy_batches > 0:
                    log_data['train_target_energy'] = train_target_energy / train_target_energy_batches
                if val_target_energy_batches > 0:
                    log_data['val_target_energy'] = val_target_energy / val_target_energy_batches
                if test_target_energy_batches > 0:
                    log_data['test_target_energy'] = test_target_energy / test_target_energy_batches
            accelerator.log(log_data)

        if accelerator.is_main_process:
            # print(f"Epoch {epoch+1}/{cfg.epochs} - Train Loss: {avg_train_loss:.6f}, Val Loss: {avg_val_loss:.6f}")

            # Save best model to wandb only (no local saving)
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                # print(f"New best validation loss: {best_val_loss:.6f}")

                # Save best model locally
                if accelerator.is_main_process:
                    try:
                        unwrapped_model = accelerator.unwrap_model(model)
                        checkpoint_dir = pathlib.Path(cfg.save_dir) / "checkpoints"
                        checkpoint_dir.mkdir(parents=True, exist_ok=True)

                        best_checkpoint_path = checkpoint_dir / "best_model.pt"

                        # Create comprehensive checkpoint with metadata
                        best_checkpoint = create_model_checkpoint(
                            model=unwrapped_model,
                            optimizer=optimizer,
                            scheduler=scheduler,
                            epoch=epoch,
                            train_loss=avg_train_loss,
                            val_loss=avg_val_loss,
                            num_primitives=num_primitives,
                            input_type=input_type,
                            cfg=OmegaConf.to_container(cfg, resolve=True),
                            best_val_loss=best_val_loss
                        )

                        # Save checkpoint locally
                        torch.save(best_checkpoint, best_checkpoint_path)
                        # print(f"💾 Best model saved locally: {best_checkpoint_path}")

                    except Exception as e:
                        logging.getLogger(__name__).warning(
                            "Failed to save best model locally: %s", e
                        )

        # Save checkpoint locally every N epochs
        if accelerator.is_main_process and (epoch + 1) % cfg.get('save_every_epochs', 10) == 0:
            try:
                checkpoint_dir = pathlib.Path(cfg.save_dir) / "checkpoints"
                checkpoint_dir.mkdir(parents=True, exist_ok=True)

                checkpoint_path = checkpoint_dir / f"checkpoint_epoch_{epoch+1}.pt"

                # Create comprehensive checkpoint with metadata
                checkpoint = create_model_checkpoint(
                    model=accelerator.unwrap_model(model),
                    optimizer=optimizer,
                    scheduler=scheduler,
                    epoch=epoch,
                    train_loss=avg_train_loss,
                    val_loss=avg_val_loss,
                    num_primitives=num_primitives,
                    input_type=input_type,
                    cfg=OmegaConf.to_container(cfg, resolve=True)
                )

                # Save checkpoint locally
                torch.save(checkpoint, checkpoint_path)
                print(f"💾 Checkpoint saved locally: {checkpoint_path}")

            except Exception as e:
                print(f"Warning: Failed to save checkpoint locally: {e}")

        # Save latest checkpoint locally
        if accelerator.is_main_process:
            try:
                checkpoint_dir = pathlib.Path(cfg.save_dir) / "checkpoints"
                checkpoint_dir.mkdir(parents=True, exist_ok=True)

                latest_checkpoint_path = checkpoint_dir / "latest_checkpoint.pt"

                # Create comprehensive latest checkpoint with metadata
                latest_checkpoint = create_model_checkpoint(
                    model=accelerator.unwrap_model(model),
                    optimizer=optimizer,
                    scheduler=scheduler,
                    epoch=epoch,
                    train_loss=avg_train_loss,
                    val_loss=avg_val_loss,
                    num_primitives=num_primitives,
                    input_type=input_type,
                    cfg=OmegaConf.to_container(cfg, resolve=True)
                )

                # Save latest checkpoint locally
                torch.save(latest_checkpoint, latest_checkpoint_path)
                print(f"💾 Latest checkpoint saved locally: {latest_checkpoint_path}")

            except Exception as e:
                print(f"Warning: Failed to save latest checkpoint locally: {e}")

    # Save final model locally
    if accelerator.is_main_process:
        try:
            unwrapped_model = accelerator.unwrap_model(model)
            checkpoint_dir = pathlib.Path(cfg.save_dir) / "checkpoints"
            checkpoint_dir.mkdir(parents=True, exist_ok=True)

            final_checkpoint_path = checkpoint_dir / "final_model.pt"

            # Create comprehensive final checkpoint with metadata
            final_checkpoint = create_model_checkpoint(
                model=unwrapped_model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                train_loss=avg_train_loss,
                val_loss=avg_val_loss,
                num_primitives=num_primitives,
                input_type=input_type,
                cfg=OmegaConf.to_container(cfg, resolve=True),
                best_val_loss=best_val_loss,
                is_final=True
            )

            # Save final checkpoint locally
            torch.save(final_checkpoint, final_checkpoint_path)
            print(f"💾 Final model saved locally: {final_checkpoint_path}")
        except Exception as e:
            print(f"Warning: Failed to save final model locally: {e}")

    # End wandb tracking
    if WANDB_AVAILABLE and hasattr(cfg, 'logging'):
        accelerator.end_training()

    if accelerator.is_main_process:
        print("Training completed!")


if __name__ == "__main__":
    train()
