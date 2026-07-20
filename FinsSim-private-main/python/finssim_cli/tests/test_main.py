from __future__ import annotations

from pathlib import Path

from finssim_cli.main import BackendSpec, _build_backend_command, _resolved_config_payload
from finssim_core.config_loader import load_experiment_config


def _write_config(path: Path, content: str) -> Path:
    path.write_text(content, encoding="utf-8")
    return path


def test_build_backend_command_only_forwards_explicit_unity_overrides(tmp_path):
    config_path = _write_config(
        tmp_path / "marl.yaml",
        """
base_config: chasing_3_chase_1_end_to_end
experiment:
  name: smoke
unity:
  env_base_port: 3100
trainer:
  backend: marl
  overrides:
    overwrite: true
""",
    )
    config = load_experiment_config(config_path)

    command = _build_backend_command(
        spec=BackendSpec("marl", tmp_path, "finssim-marl"),
        action="train",
        experiment_config=config,
        output_dir=tmp_path / "artifacts",
        resolved_config_path=tmp_path / "artifacts" / "resolved_config.yaml",
    )

    assert command == [
        "uv",
        "run",
        "finssim-marl",
        "train",
        "--config",
        "chasing_3_chase_1_end_to_end",
        "--exp-name",
        "smoke",
        "--output-dir",
        str(tmp_path / "artifacts"),
        "--resolved-config",
        str(tmp_path / "artifacts" / "resolved_config.yaml"),
        "--env-base-port",
        "3100",
        "--overwrite",
    ]


def test_build_backend_command_preserves_explicit_zero_and_false_overrides(tmp_path):
    config_path = _write_config(
        tmp_path / "rl.yaml",
        """
base_config: control_for_pose
experiment:
  name: smoke
unity:
  port_offset: 0
  no_graphics: false
trainer:
  backend: rl
  overrides: {}
""",
    )
    config = load_experiment_config(config_path)

    command = _build_backend_command(
        spec=BackendSpec("rl", tmp_path, "finssim-rl"),
        action="train",
        experiment_config=config,
        output_dir=tmp_path / "artifacts",
        resolved_config_path=tmp_path / "artifacts" / "resolved_config.yaml",
    )

    assert "--port-offset" in command
    assert "0" in command
    assert "--show-graphics" in command
    assert "--num-envs" not in command
    assert "--time-scale" not in command


def test_build_marllib_backend_command_uses_extra_and_subcommand(tmp_path):
    config_path = _write_config(
        tmp_path / "marllib.yaml",
        """
base_config: unity_3chase1
experiment:
  name: smoke
unity:
  env_base_port: 7100
trainer:
  backend: marllib
  overrides:
    algorithm: mappo
    stop_iters: 1
""",
    )
    config = load_experiment_config(config_path)

    command = _build_backend_command(
        spec=BackendSpec("marllib", tmp_path, "finssim-marl", ("--extra", "marllib")),
        action="train",
        experiment_config=config,
        output_dir=tmp_path / "artifacts",
        resolved_config_path=tmp_path / "artifacts" / "resolved_config.yaml",
    )

    assert command[:6] == ["uv", "run", "--extra", "marllib", "finssim-marl", "marllib-train"]
    assert "--config" in command
    assert "unity_3chase1" in command
    assert "--algorithm" in command
    assert "mappo" in command


def test_build_umi_backend_rollout_command(tmp_path):
    config_path = _write_config(
        tmp_path / "umi.yaml",
        """
base_config: umi_underwater
experiment:
  name: umi_smoke
unity:
  env_path: /tmp/FinsSimUnity.x86_64
  env_base_port: 5005
trainer:
  backend: umi
  overrides:
    policy_host: localhost
    policy_port: 8766
    steps_per_inference: 8
""",
    )
    config = load_experiment_config(config_path)

    command = _build_backend_command(
        spec=BackendSpec("umi", tmp_path, "finssim-umi"),
        action="rollout",
        experiment_config=config,
        output_dir=tmp_path / "artifacts",
        resolved_config_path=tmp_path / "artifacts" / "resolved_config.yaml",
    )

    assert command[:4] == ["uv", "run", "finssim-umi", "rollout"]
    assert "--config" in command
    assert "umi_underwater" in command
    assert "--env-path" in command
    assert "/tmp/FinsSimUnity.x86_64" in command
    assert "--policy-host" in command
    assert "--policy-port" in command


def test_resolved_config_payload_only_records_explicit_unity_overrides(tmp_path):
    config_path = _write_config(
        tmp_path / "rl.yaml",
        """
base_config: control_for_pose
experiment:
  name: smoke
unity:
  env_path: /tmp/env.x86_64
  no_graphics: false
trainer:
  backend: rl
  overrides: {}
""",
    )
    config = load_experiment_config(config_path)

    payload = _resolved_config_payload(config, tmp_path / "artifacts")

    assert payload["unity"] == {
        "env_path": "/tmp/env.x86_64",
        "no_graphics": False,
    }
