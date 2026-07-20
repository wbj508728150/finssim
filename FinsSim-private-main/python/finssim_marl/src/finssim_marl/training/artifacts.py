from __future__ import annotations

from pathlib import Path
from typing import Any


def build_run_name(config_name: str, exp_name: str | None) -> str:
    return f"{config_name}__{exp_name}" if exp_name else config_name


def resolve_training_output_paths(config: Any, run_name: str, backend: str = "marl") -> Path:
    """Resolve standard output paths on a config-like object."""
    output_dir = Path(config.output_dir) if getattr(config, "output_dir", None) else Path("artifacts") / "runs" / backend / run_name
    config.output_dir = str(output_dir)

    if not getattr(config, "log_dir", None) or config.log_dir == "runs":
        config.log_dir = str(output_dir / "logs")
    if not getattr(config, "checkpoint_dir", None) or config.checkpoint_dir == "checkpoints":
        config.checkpoint_dir = str(output_dir / "checkpoints")
    if getattr(config, "tensorboard_dir", None) is None:
        config.tensorboard_dir = str(output_dir / "tensorboard")

    return output_dir
