from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

from finssim_core.experiment import ExperimentConfig
from finssim_core.runtime import UnityRuntimeConfig

BackendName = Literal["rl", "marl", "marllib", "umi"]


@dataclass(frozen=True)
class TrainerConfig:
    """Backend selector and backend-specific override payload."""

    backend: BackendName
    overrides: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, data: dict[str, Any] | None) -> "TrainerConfig":
        if data is None:
            raise ValueError("Missing required 'trainer' section")

        backend = data.get("backend")
        if backend not in {"rl", "marl", "marllib", "umi"}:
            raise ValueError("trainer.backend must be one of: rl, marl, marllib, umi")

        overrides = data.get("overrides") or {}
        if not isinstance(overrides, dict):
            raise ValueError("trainer.overrides must be a mapping")

        return cls(backend=backend, overrides=dict(overrides))


@dataclass(frozen=True)
class FinsSimExperimentConfig:
    """Parsed FinsSim YAML experiment file."""

    path: Path
    base_config: str
    experiment: ExperimentConfig
    unity: UnityRuntimeConfig
    trainer: TrainerConfig
    raw: dict[str, Any]
    unity_explicit_fields: tuple[str, ...] = field(default_factory=tuple)

    @property
    def backend(self) -> BackendName:
        return self.trainer.backend

    def has_unity_override(self, field_name: str) -> bool:
        return field_name in self.unity_explicit_fields

    def unity_overrides(self) -> dict[str, Any]:
        return {
            field_name: getattr(self.unity, field_name)
            for field_name in self.unity_explicit_fields
        }


def load_experiment_config(path: str | Path) -> FinsSimExperimentConfig:
    """Load and validate a FinsSim experiment YAML file."""
    config_path = Path(path).expanduser().resolve()
    with config_path.open("r", encoding="utf-8") as stream:
        raw = yaml.safe_load(stream) or {}

    if not isinstance(raw, dict):
        raise ValueError(f"Experiment file must contain a YAML mapping: {config_path}")

    base_config = raw.get("base_config")
    if not base_config:
        raise ValueError("base_config is required")

    experiment = ExperimentConfig.from_mapping(raw.get("experiment"))
    unity_raw = raw.get("unity")
    unity = UnityRuntimeConfig.from_mapping(unity_raw)
    unity_explicit_fields = tuple(unity_raw.keys()) if isinstance(unity_raw, dict) else ()
    if "seed" not in (raw.get("unity") or {}):
        unity = UnityRuntimeConfig(
            env_path=unity.env_path,
            num_envs=unity.num_envs,
            env_base_port=unity.env_base_port,
            port_offset=unity.port_offset,
            time_scale=unity.time_scale,
            no_graphics=unity.no_graphics,
            seed=experiment.seed,
        )
    trainer = TrainerConfig.from_mapping(raw.get("trainer"))

    return FinsSimExperimentConfig(
        path=config_path,
        base_config=str(base_config),
        experiment=experiment,
        unity=unity,
        trainer=trainer,
        unity_explicit_fields=unity_explicit_fields,
        raw=raw,
    )
