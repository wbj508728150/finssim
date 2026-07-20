from pathlib import Path
import os

import numpy as np
import pytest
import zarr

from affordance.training.legacy.umi_day.train_network.dataset.multi_primitive_train_dataset import (
    MultiPrimitiveTrainDataset,
)


def test_episode_split_has_no_overlap_on_local_sample_if_available():
    sample_env = os.environ.get("UMI_AFFORDANCE_SAMPLE_ZARR", "").strip()
    if not sample_env:
        pytest.skip("set UMI_AFFORDANCE_SAMPLE_ZARR to run local episode-split check")
    sample_path = Path(sample_env)
    if not sample_path.exists():
        pytest.skip("UMI_AFFORDANCE_SAMPLE_ZARR path does not exist")

    cfg = {
        "future_horizon_frames": 50,
        "input_key": "data/camera0_main_depth",
    }
    train_ds = MultiPrimitiveTrainDataset(
        dataset_path=str(sample_path),
        input_type="depth",
        validation=False,
        validation_ratio=0.1,
        repeat=1,
        seed=42,
        goal_sampling_strategy="goal_end_random",
        num_primitives=1,
        cfg=cfg,
        skip_keypoints=True,
        load_into_memory=False,
        resize_to=(112, 112),
    )
    val_ds = MultiPrimitiveTrainDataset(
        dataset_path=str(sample_path),
        input_type="depth",
        validation=True,
        validation_ratio=0.1,
        repeat=1,
        seed=42,
        goal_sampling_strategy="goal_end_random",
        num_primitives=1,
        cfg=cfg,
        skip_keypoints=True,
        load_into_memory=False,
        resize_to=(112, 112),
    )

    train_eps = {train_ds.episode_metadata[i]["episode_idx"] for i in train_ds.indices.tolist()}
    val_eps = {val_ds.episode_metadata[i]["episode_idx"] for i in val_ds.indices.tolist()}
    assert train_eps.isdisjoint(val_eps)


def test_sparse_target_resize_preserves_binary_values(tmp_path: Path):
    zarr_path = tmp_path / "toy_affordance.zarr"
    root = zarr.open(str(zarr_path), mode="w")
    data = root.create_group("data")
    meta = root.create_group("meta")

    depth = np.random.rand(2, 8, 8, 1).astype(np.float32)
    keypoint = np.zeros((2, 8, 8, 1), dtype=np.float32)
    keypoint[:, 2:6, 2:6, 0] = 1.0

    data.create_dataset("camera0_main_depth", data=depth, chunks=(1, 8, 8, 1))
    data.create_dataset("camera0_main_keypoint", data=keypoint, chunks=(1, 8, 8, 1))
    meta.create_dataset("episode_ends", data=np.array([2], dtype=np.int64))

    ds = MultiPrimitiveTrainDataset(
        dataset_path=str(zarr_path),
        input_type="depth",
        validation=True,
        validation_ratio=0.5,
        repeat=1,
        seed=42,
        goal_sampling_strategy="episode_end",
        num_primitives=1,
        cfg={"future_horizon_frames": 50},
        skip_keypoints=False,
        load_into_memory=False,
        resize_to=(4, 4),
    )

    _, target = ds[0]
    unique_vals = np.unique(target.numpy())
    assert set(unique_vals.tolist()).issubset({0.0, 1.0})
