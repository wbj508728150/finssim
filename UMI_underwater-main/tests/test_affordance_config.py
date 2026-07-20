from pathlib import Path

import pytest

from affordance.training.config import load_and_normalize_training_config, normalize_training_config


def test_public_affordance_config_loads_and_normalizes():
    repo = Path(__file__).resolve().parents[1]
    cfg_path = repo / "affordance" / "configs" / "train_affordance_depth_unet.yaml"
    local_tpl = repo / "affordance" / "configs" / "local_paths.template.yaml"
    cfg, notes = load_and_normalize_training_config(cfg_path, local_tpl)

    assert isinstance(cfg["dataset_paths"], list)
    assert cfg["dataset_path"] == cfg["dataset_paths"][0]
    assert cfg["input_type"] == "depth"
    assert cfg["augmentation"]["photometric"]["mode"] == "none"
    assert cfg["augmentation"]["photometric"]["color_jitter"]["enabled"] is False
    assert cfg["goal_sampling_strategy"] == "goal_end_random"
    assert cfg["future_horizon_frames"] == 50
    assert cfg["goal_end_window_frames"] == 50
    assert len(notes) >= 1


def test_optional_rgb_profile_loads_and_normalizes():
    repo = Path(__file__).resolve().parents[1]
    cfg_path = repo / "affordance" / "configs" / "train_affordance_rgb_optional.yaml"
    cfg, notes = load_and_normalize_training_config(cfg_path)

    assert cfg["input_type"] == "rgb"
    assert cfg["augmentation"]["photometric"]["mode"] == "both"
    assert cfg["dataset_path"] == cfg["dataset_paths"][0]
    assert isinstance(notes, list)


def test_legacy_dataset_path_compatibility():
    normalized, _ = normalize_training_config(
        {
            "dataset_path": "/tmp/sample.zarr",
            "goal_sampling_strategy": "goal_end_random",
        }
    )
    assert normalized["dataset_paths"] == ["/tmp/sample.zarr"]
    assert normalized["dataset_path"] == "/tmp/sample.zarr"
    assert normalized["goal_sampling_strategy"] == "goal_end_random"


def test_defaults_num_primitives_and_model_type():
    normalized, notes = normalize_training_config(
        {
            "dataset_paths": ["/tmp/sample.zarr"],
        }
    )
    assert normalized["num_primitives"] == 1
    assert normalized["model_type"] == "simple"
    assert any("num_primitives" in note for note in notes)
    assert any("model_type" in note for note in notes)


def test_reject_non_simple_model_type():
    with pytest.raises(ValueError):
        normalize_training_config(
            {
                "dataset_paths": ["/tmp/sample.zarr"],
                "model_type": "dinov3_dpt",
            }
        )
