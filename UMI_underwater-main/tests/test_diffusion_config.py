from diffusion_policy.train import (
    load_training_config,
    resolve_default_config,
    validate_training_config,
)


def test_diffusion_default_config_loads_and_validates():
    cfg = load_training_config(resolve_default_config())
    errors = validate_training_config(cfg)
    assert errors == []
    assert cfg["_target_"].endswith("TrainDiffusionUnetImageWorkspace")
    assert cfg["policy"]["_target_"].endswith("DiffusionUnetTimmPolicy")
    assert cfg["task"]["name"] == "underwater"
    assert "affordance_final" in cfg["task"]["shape_meta"]["obs"]
    assert cfg["task"]["shape_meta"]["obs"]["affordance_final"]["ignore_by_policy"] is False
