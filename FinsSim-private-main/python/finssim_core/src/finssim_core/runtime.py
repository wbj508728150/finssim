from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class UnityRuntimeConfig:
    """Backend-neutral Unity binary runtime settings."""

    env_path: str | None = None
    num_envs: int = 1
    env_base_port: int = 5005
    port_offset: int = 0
    time_scale: float = 10.0
    no_graphics: bool = True
    seed: int = 42

    def worker_id(self, index: int) -> int:
        if index < 0:
            raise ValueError("worker index must be non-negative")
        return self.port_offset + index

    def port_for(self, index: int) -> int:
        return self.env_base_port + self.worker_id(index)

    @classmethod
    def from_mapping(cls, data: dict[str, Any] | None) -> "UnityRuntimeConfig":
        """Build a runtime config from a YAML mapping."""
        if data is None:
            return cls()

        allowed = {
            "env_path",
            "num_envs",
            "env_base_port",
            "port_offset",
            "time_scale",
            "no_graphics",
            "seed",
        }
        unknown = sorted(set(data) - allowed)
        if unknown:
            raise ValueError(f"Unknown unity config fields: {', '.join(unknown)}")

        return cls(
            env_path=data.get("env_path"),
            num_envs=int(data.get("num_envs", cls.num_envs)),
            env_base_port=int(data.get("env_base_port", cls.env_base_port)),
            port_offset=int(data.get("port_offset", cls.port_offset)),
            time_scale=float(data.get("time_scale", cls.time_scale)),
            no_graphics=bool(data.get("no_graphics", cls.no_graphics)),
            seed=int(data.get("seed", cls.seed)),
        )
