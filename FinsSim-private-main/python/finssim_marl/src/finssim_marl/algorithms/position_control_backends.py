"""
Position-control backends for hierarchical MAPPO.

The high-level policy outputs a target pose command. A backend converts each
agent's current observation plus target position / target orientation into the
8 thruster values expected by the Unity chase environment.
"""

from __future__ import annotations

import os
import sys
import types
import json
import zipfile
from dataclasses import dataclass, field
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np
import torch


THRUSTER_ACTION_DIM = 8
CONTROL_FOR_POSITION_OBS_DIM = 20
DEFAULT_TRADITIONAL_PID_PARAMS: Tuple[float, ...] = (
    5.0, 0.1, 0.5,
    5.0, 0.3, 0.5,
    5.0, 0.3, 0.5,
)
DEFAULT_TRADITIONAL_YAW_PID_PARAMS: Tuple[float, float, float] = (
    1e-3, 0.0, 0.0,
)


def _find_workspace_root(start: Optional[Path] = None) -> Optional[Path]:
    current = (start or Path(__file__).resolve()).resolve()
    for candidate in (current, *current.parents):
        if (
            (candidate / "configs").exists()
            and (candidate / "python" / "finssim_core").exists()
        ):
            return candidate
    return None


def _resolve_relative_path(path_value: str, *, expect_dir: bool) -> str:
    raw_path = Path(path_value).expanduser()
    if raw_path.is_absolute():
        return str(raw_path)

    workspace_root = _find_workspace_root()
    candidates = [Path.cwd() / raw_path]
    if workspace_root is not None:
        candidates.append(workspace_root / raw_path)

    for candidate in candidates:
        resolved = candidate.resolve()
        if expect_dir and resolved.is_dir():
            return str(resolved)
        if not expect_dir and resolved.is_file():
            return str(resolved)

    return str(candidates[0].resolve())


def _slice_or_default(
    array: np.ndarray,
    item_slice: Optional[Tuple[int, int]],
    width: int,
    default: Sequence[float],
) -> np.ndarray:
    batch_shape = array.shape[:-1]
    result = np.broadcast_to(
        np.asarray(default, dtype=np.float32).reshape((1,) * len(batch_shape) + (width,)),
        batch_shape + (width,),
    ).copy()

    if item_slice is None:
        return result

    start, end = item_slice
    if start >= array.shape[-1]:
        return result

    clipped_end = min(end, array.shape[-1])
    values = array[..., start:clipped_end].astype(np.float32, copy=False)
    result[..., : values.shape[-1]] = values
    return result


def _fit_action_dim(actions: np.ndarray, action_dim: int = THRUSTER_ACTION_DIM) -> np.ndarray:
    actions_np = np.nan_to_num(np.asarray(actions, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    actions_np = np.clip(actions_np, -1.0, 1.0)

    if actions_np.shape[-1] < action_dim:
        pad_width = [(0, 0)] * actions_np.ndim
        pad_width[-1] = (0, action_dim - actions_np.shape[-1])
        actions_np = np.pad(actions_np, pad_width, constant_values=0.0)
    elif actions_np.shape[-1] > action_dim:
        actions_np = actions_np[..., :action_dim]
    return actions_np.astype(np.float32, copy=False)


@dataclass
class ControlForPositionObservationAdapterConfig:
    """Field mapping from MARL observations to ControlForPosition observations."""

    self_pos_slice: Tuple[int, int] = (0, 3)
    self_quat_slice: Optional[Tuple[int, int]] = None
    linear_vel_slice: Optional[Tuple[int, int]] = None
    angular_vel_slice: Optional[Tuple[int, int]] = None
    default_target_quat: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    default_self_quat: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)


class ControlForPositionObservationAdapter:
    """Build the 20D observation used by the external ControlForPosition models."""

    def __init__(self, config: Optional[ControlForPositionObservationAdapterConfig] = None):
        self.config = config or ControlForPositionObservationAdapterConfig()

    def build(
        self,
        obs: np.ndarray,
        target_positions: np.ndarray,
        target_quaternions: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        obs_np = np.asarray(obs, dtype=np.float32)
        target_np = np.asarray(target_positions, dtype=np.float32)
        if obs_np.shape[:-1] != target_np.shape[:-1] or target_np.shape[-1] != 3:
            raise ValueError(
                "obs and target_positions must share leading dimensions and target_positions must end in 3; "
                f"got obs={obs_np.shape}, target_positions={target_np.shape}"
            )

        cfg = self.config
        self_pos = _slice_or_default(obs_np, cfg.self_pos_slice, 3, (0.0, 0.0, 0.0))
        self_quat = _slice_or_default(obs_np, cfg.self_quat_slice, 4, cfg.default_self_quat)
        linear_vel = _slice_or_default(obs_np, cfg.linear_vel_slice, 3, (0.0, 0.0, 0.0))
        angular_vel = _slice_or_default(obs_np, cfg.angular_vel_slice, 3, (0.0, 0.0, 0.0))
        if target_quaternions is None:
            target_quat = np.broadcast_to(
                np.asarray(cfg.default_target_quat, dtype=np.float32).reshape((1,) * (target_np.ndim - 1) + (4,)),
                target_np.shape[:-1] + (4,),
            )
        else:
            target_quat = np.asarray(target_quaternions, dtype=np.float32)
            if target_quat.shape[:-1] != target_np.shape[:-1] or target_quat.shape[-1] != 4:
                raise ValueError(
                    "target_quaternions must share leading dimensions with target_positions and end in 4; "
                    f"got target_positions={target_np.shape}, target_quaternions={target_quat.shape}"
                )

        control_obs = np.concatenate(
            [target_np, target_quat, self_pos, self_quat, linear_vel, angular_vel],
            axis=-1,
        )
        return control_obs.astype(np.float32, copy=False)


class PositionControlBackend:
    """Base backend interface."""

    name = "base"

    def act(
        self,
        obs: np.ndarray,
        target_positions: np.ndarray,
        role_ids: np.ndarray,
        target_quaternions: Optional[np.ndarray] = None,
        deterministic: bool = False,
    ) -> np.ndarray:
        raise NotImplementedError

    def reset(self, env_mask: Optional[object] = None) -> None:
        """Optional state reset hook for stateful controllers."""
        del env_mask
        return None


class ZeroPositionControllerBackend(PositionControlBackend):
    """Small fallback/test backend that always returns zero thrusters."""

    name = "zero"

    def act(
        self,
        obs,
        target_positions,
        role_ids,
        target_quaternions: Optional[np.ndarray] = None,
        deterministic: bool = False,
    ):
        del target_positions, role_ids, target_quaternions, deterministic
        return np.zeros(obs.shape[:-1] + (THRUSTER_ACTION_DIM,), dtype=np.float32)


@dataclass
class TraditionalPositionControllerConfig:
    rl_project_src: str = "./python/finssim_rl/src"
    pid_params: Tuple[float, float, float, float, float, float, float, float, float] = DEFAULT_TRADITIONAL_PID_PARAMS
    yaw_pid_params: Tuple[float, float, float] = DEFAULT_TRADITIONAL_YAW_PID_PARAMS
    dt: float = 0.02
    integral_decay: float = 0.95
    output_range: Tuple[float, float] = (-250.0, 250.0)
    surge_output_limit: float = 120.0
    sway_output_limit: float = 120.0
    yaw_deadband_deg: float = 0.5
    yaw_output_limit: float = 40.0
    debug_print_interval: int = 200
    enable_logging: bool = False
    action_dim: int = THRUSTER_ACTION_DIM
    use_thrust_allocator: bool = True
    device: str = "cpu"


class TraditionalPositionControllerBackend(PositionControlBackend):
    """Traditional fixed-gain position PID controller from finssim_rl."""

    name = "traditional"

    def __init__(
        self,
        adapter: Optional[ControlForPositionObservationAdapter] = None,
        config: Optional[TraditionalPositionControllerConfig] = None,
    ):
        self.adapter = adapter or ControlForPositionObservationAdapter()
        self.config = config or TraditionalPositionControllerConfig()
        self._rl_project_src = self._resolve_rl_project_src()
        self.model = self._build_pid_model()

    def _resolve_rl_project_src(self) -> str:
        rl_project_src = self.config.rl_project_src or "./python/finssim_rl/src"
        resolved = _resolve_relative_path(rl_project_src, expect_dir=True)
        if not os.path.isdir(resolved):
            raise FileNotFoundError(
                "TraditionalPositionControllerBackend could not resolve finssim_rl source dir: "
                f"{rl_project_src!r}"
            )
        return resolved

    def _load_pid_classes(self):
        try:
            if self._rl_project_src not in sys.path:
                sys.path.insert(0, self._rl_project_src)
            from finssim_rl.models.pid_controller import PIDController
            from finssim_rl.models.traditional_position_pid import TraditionalPositionPIDModel
        except Exception as exc:
            raise ImportError(
                "TraditionalPositionControllerBackend requires "
                "finssim_rl.models.traditional_position_pid and finssim_rl.models.pid_controller; "
                f"rl_project_src={self._rl_project_src!r}."
            ) from exc
        return PIDController, TraditionalPositionPIDModel

    def _build_pid_model(self):
        PIDController, TraditionalPositionPIDModel = self._load_pid_classes()
        controller = PIDController(
            action_dim=int(self.config.action_dim),
            device=str(self.config.device),
            dt=float(self.config.dt),
            integral_decay=float(self.config.integral_decay),
            output_range=tuple(float(v) for v in self.config.output_range),
            yaw_deadband_deg=float(self.config.yaw_deadband_deg),
            yaw_output_limit=float(self.config.yaw_output_limit),
            surge_output_limit=float(self.config.surge_output_limit),
            sway_output_limit=float(self.config.sway_output_limit),
            use_thrust_allocator=bool(self.config.use_thrust_allocator),
            debug_print_interval=int(self.config.debug_print_interval) if self.config.enable_logging else 0,
        )
        return TraditionalPositionPIDModel(
            controller=controller,
            pid_params=self.config.pid_params,
            yaw_pid_params=self.config.yaw_pid_params,
            action_dim=int(self.config.action_dim),
            enable_logging=bool(self.config.enable_logging),
        )

    def reset(self, env_mask: Optional[object] = None) -> None:
        if not hasattr(self.model, "reset"):
            return

        if env_mask is None:
            self.model.reset()
            return

        mask = np.asarray(env_mask, dtype=bool).reshape(-1)
        controller = getattr(self.model, "controller", None)
        integral = getattr(self.model, "_yaw_integral_np", None)
        if integral is None or int(getattr(integral, "shape", (0,))[0]) != mask.shape[0]:
            self.model.reset()
            return

        if controller is not None and hasattr(controller, "reset"):
            controller.reset(mask)

        for attr_name in ("_yaw_integral_np", "_yaw_prev_error_np", "_yaw_derivative_filter_np"):
            values = getattr(self.model, attr_name, None)
            if isinstance(values, np.ndarray) and values.shape == mask.shape:
                values[mask] = 0.0
        if hasattr(self.model, "_latest_yaw_debug"):
            self.model._latest_yaw_debug = {}

    def act(
        self,
        obs,
        target_positions,
        role_ids,
        target_quaternions: Optional[np.ndarray] = None,
        deterministic: bool = False,
    ):
        del role_ids
        obs_np = np.asarray(obs, dtype=np.float32)
        leading_shape = obs_np.shape[:-1]

        control_obs = self.adapter.build(
            obs_np,
            target_positions,
            target_quaternions=target_quaternions,
        ).reshape(-1, CONTROL_FOR_POSITION_OBS_DIM)
        with torch.no_grad():
            thrust, _ = self.model.predict(control_obs, deterministic=deterministic)
        thrust = np.asarray(thrust, dtype=np.float32).reshape(control_obs.shape[0], -1)
        return _fit_action_dim(thrust).reshape(leading_shape + (THRUSTER_ACTION_DIM,))


@dataclass
class SB3PositionControllerConfig:
    checkpoint_path: str = ""
    rl_project_src: str = ""
    model_class: str = "auto"
    device: str = "cpu"
    frozen: bool = True


class SB3PositionControllerBackend(PositionControlBackend):
    """Backend for SB3 .zip ControlForPosition checkpoints."""

    name = "sb3"

    def __init__(
        self,
        adapter: Optional[ControlForPositionObservationAdapter] = None,
        config: Optional[SB3PositionControllerConfig] = None,
    ):
        self.adapter = adapter or ControlForPositionObservationAdapter()
        self.config = config or SB3PositionControllerConfig()
        if not self.config.checkpoint_path:
            raise ValueError("SB3PositionControllerBackend requires checkpoint_path.")
        self.config.checkpoint_path = _resolve_relative_path(
            self.config.checkpoint_path,
            expect_dir=False,
        )
        if self.config.rl_project_src:
            self.config.rl_project_src = _resolve_relative_path(
                self.config.rl_project_src,
                expect_dir=True,
            )
        if not self.config.frozen:
            raise NotImplementedError(
                "Trainable SB3 position controllers are not supported by the current MAPPO "
                "position-control pipeline. The current code path uses SB3 `predict()`, "
                "which internally runs under `torch.no_grad()` and returns NumPy actions, "
                "and `MAPPOMultiHeadPositionControlAlgorithm.update()` only optimizes the "
                "high-level meta actor and critic. Joint optimization of the low-level SB3 "
                "controller requires a separate trainable controller interface, rollout "
                "storage for low-level actions/log-probs, and a dedicated update rule."
            )
        self.model = self._load_model()
        if self.config.frozen:
            self._freeze_model()

    def _infer_project_src_from_checkpoint(self) -> Optional[str]:
        checkpoint_path = os.path.abspath(self.config.checkpoint_path)
        current = os.path.dirname(checkpoint_path)
        while current and current != os.path.dirname(current):
            candidate = os.path.join(current, "src")
            if os.path.exists(os.path.join(candidate, "underwater_rl")):
                return candidate
            if os.path.exists(os.path.join(candidate, "finssim_rl")):
                return candidate
            current = os.path.dirname(current)
        workspace_root = _find_workspace_root()
        if workspace_root is not None:
            workspace_candidate = workspace_root / "python" / "finssim_rl" / "src"
            if (workspace_candidate / "finssim_rl").exists():
                return str(workspace_candidate)
        fallback = "/home/fins/UnderwaterSim/Code/RL/src"
        if os.path.exists(os.path.join(fallback, "underwater_rl")):
            return fallback
        if os.path.exists(os.path.join(fallback, "finssim_rl")):
            return fallback
        return None

    def _project_layout(self, project_src: Optional[str]) -> Optional[str]:
        if not project_src:
            return None
        if os.path.isdir(os.path.join(project_src, "underwater_rl")):
            return "underwater_rl"
        if os.path.isdir(os.path.join(project_src, "finssim_rl")):
            return "finssim_rl"
        return None

    def _load_module_from_file(self, module_name: str, file_path: str):
        existing = sys.modules.get(module_name)
        if existing is not None:
            return existing
        spec = spec_from_file_location(module_name, file_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not load spec for {module_name} from {file_path}")
        module = module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        return module

    def _install_underwater_rl_stubs(self, project_src: str):
        """Install minimal package stubs to avoid executing external package __init__ files."""
        if self._project_layout(project_src) != "underwater_rl":
            raise ImportError(
                f"project_src={project_src!r} does not contain an underwater_rl package."
            )
        project_root = os.path.dirname(project_src)
        if project_root not in sys.path:
            sys.path.insert(0, project_root)
        if project_src not in sys.path:
            sys.path.insert(0, project_src)

        package_specs = {
            "underwater_rl": os.path.join(project_src, "underwater_rl"),
            "underwater_rl.models": os.path.join(project_src, "underwater_rl", "models"),
            "underwater_rl.training": os.path.join(project_src, "underwater_rl", "training"),
        }
        for name, path in package_specs.items():
            module = sys.modules.get(name)
            if module is None:
                module = types.ModuleType(name)
                module.__path__ = [path]
                sys.modules[name] = module

        config_name = "underwater_rl.training.config"
        if config_name not in sys.modules:
            config_module = types.ModuleType(config_name)

            @dataclass
            class BaseEnvironmentConfig:
                no_graphics: bool = True
                flatten_branched: bool = True
                allow_multiple_obs: bool = False
                uint8_visual: bool = False
                env_path: Optional[str] = None
                time_scale: float = 10.0
                num_envs: int = 32
                port_offset: int = 0
                env_base_port: int = 5005

            @dataclass
            class BaseTrainingConfig:
                learning_rate: object = 3e-4
                gamma: float = 0.99
                total_timesteps: int = 5_000_000
                checkpoint_freq: int = 50_000
                eval_freq: int = 5_000

            @dataclass
            class BaseConfig:
                name: str
                model_type: str
                description: str = ""
                env_config: BaseEnvironmentConfig = field(default_factory=BaseEnvironmentConfig)
                training_config: BaseTrainingConfig = field(default_factory=BaseTrainingConfig)

            config_module.BaseEnvironmentConfig = BaseEnvironmentConfig
            config_module.BaseTrainingConfig = BaseTrainingConfig
            config_module.BaseConfig = BaseConfig
            sys.modules[config_name] = config_module

        self._load_module_from_file(
            "underwater_rl.training.utils",
            os.path.join(project_src, "underwater_rl", "training", "utils.py"),
        )
        self._load_module_from_file(
            "underwater_rl.models.thrust_allocator",
            os.path.join(project_src, "underwater_rl", "models", "thrust_allocator.py"),
        )
        self._load_module_from_file(
            "underwater_rl.models.ppo_rewrite",
            os.path.join(project_src, "underwater_rl", "models", "ppo_rewrite.py"),
        )
        self._load_module_from_file(
            "underwater_rl.models.ppo_control",
            os.path.join(project_src, "underwater_rl", "models", "ppo_control.py"),
        )

    def _normalize_model_class(self, model_class: str, project_src: Optional[str]) -> str:
        if not model_class.startswith("underwater_rl."):
            return model_class

        if self._project_layout(project_src) == "finssim_rl":
            return f"finssim_rl.{model_class[len('underwater_rl.'):]}"
        return model_class

    def _resolve_model_class(self) -> str:
        configured = (self.config.model_class or "").strip()
        if configured and configured.lower() != "auto":
            return configured

        try:
            with zipfile.ZipFile(self.config.checkpoint_path) as archive:
                data = json.loads(archive.read("data"))
        except Exception as exc:
            raise ValueError(
                "Could not inspect SB3 checkpoint metadata to auto-detect model_class. "
                "Set sb3_controller_model_class explicitly, e.g. 'stable_baselines3:PPO' "
                "or 'underwater_rl.models.ppo_control_v2:PPOVirtualControlModel'."
            ) from exc

        policy_action_dim = data.get("policy_action_dim")
        actual_action_dim = data.get("actual_action_dim")
        if policy_action_dim is None:
            return "stable_baselines3:PPO"
        if int(policy_action_dim) == 6 and (actual_action_dim is None or int(actual_action_dim) == THRUSTER_ACTION_DIM):
            return "underwater_rl.models.ppo_control_v2:PPOVirtualControlModel"
        raise ValueError(
            "Could not auto-detect the SB3 controller model_class from checkpoint metadata: "
            f"policy_action_dim={policy_action_dim!r}, actual_action_dim={actual_action_dim!r}. "
            "Set sb3_controller_model_class explicitly for this checkpoint."
        )

    def _load_model(self):
        project_src = self.config.rl_project_src or self._infer_project_src_from_checkpoint()
        try:
            model_class = self._normalize_model_class(
                self._resolve_model_class(),
                project_src,
            )
            if project_src and os.path.isdir(project_src) and project_src not in sys.path:
                sys.path.insert(0, project_src)
            if (
                model_class.startswith("underwater_rl.")
                and project_src
                and os.path.isdir(project_src)
            ):
                self._install_underwater_rl_stubs(project_src)

            module_name, class_name = model_class.split(":")
            if module_name in {
                "underwater_rl.models.ppo_control_v2",
                "finssim_rl.models.ppo_control_v2",
            } and project_src:
                package_root = module_name.split(".", 1)[0]
                module = self._load_module_from_file(
                    module_name,
                    os.path.join(project_src, package_root, "models", "ppo_control_v2.py"),
                )
            else:
                module = __import__(module_name, fromlist=[class_name])
            model_cls = getattr(module, class_name)
            return model_cls.load(self.config.checkpoint_path, device=self.config.device)
        except ModuleNotFoundError as exc:
            if exc.name == "stable_baselines3":
                raise ModuleNotFoundError(
                    "The SB3 position controller backend requires stable-baselines3 in the "
                    "UnderwaterMARL Python environment. Install project dependencies again, "
                    "or install the matching SB3 package used by the external RL checkpoint. "
                    "For this repo, pyproject.toml now includes stable-baselines3[extra]>=2.7.1. "
                    "The external checkpoint still also requires the underwater_rl source tree "
                    f"to be importable; inferred project_src={project_src!r}."
                ) from exc
            if exc.name == "underwater_rl.models.ppo_rewrite":
                raise ModuleNotFoundError(
                    "The external ControlForPosition v2 model imports "
                    "underwater_rl.models.ppo_rewrite.PPORewrite. Make sure "
                    "PPORewrite lives in the external RL project at "
                    f"{os.path.join(project_src or '<unknown>', 'underwater_rl', 'models', 'ppo_rewrite.py')!r}."
                ) from exc
            raise

    def _freeze_model(self) -> None:
        """Put the loaded SB3 controller in eval mode and disable gradients."""
        policy = getattr(self.model, "policy", None)
        if policy is not None:
            if hasattr(policy, "set_training_mode"):
                policy.set_training_mode(False)
            elif hasattr(policy, "eval"):
                policy.eval()
            if hasattr(policy, "parameters"):
                for param in policy.parameters():
                    param.requires_grad_(False)

        for value in vars(self.model).values():
            if isinstance(value, torch.nn.Module):
                value.eval()
                for param in value.parameters():
                    param.requires_grad_(False)

    def act(
        self,
        obs,
        target_positions,
        role_ids,
        target_quaternions: Optional[np.ndarray] = None,
        deterministic: bool = False,
    ):
        del role_ids
        obs_np = np.asarray(obs, dtype=np.float32)
        leading_shape = obs_np.shape[:-1]
        control_obs = self.adapter.build(
            obs_np,
            target_positions,
            target_quaternions=target_quaternions,
        ).reshape(-1, CONTROL_FOR_POSITION_OBS_DIM)
        with torch.no_grad():
            actions, _ = self.model.predict(control_obs, deterministic=deterministic)
        actions = np.asarray(actions, dtype=np.float32).reshape(control_obs.shape[0], -1)
        return _fit_action_dim(actions).reshape(leading_shape + (THRUSTER_ACTION_DIM,))


@dataclass
class HybridPositionControllerConfig:
    neural_weight: float = 0.5
    traditional_weight: float = 0.5
    neural: SB3PositionControllerConfig = field(default_factory=SB3PositionControllerConfig)
    traditional: TraditionalPositionControllerConfig = field(default_factory=TraditionalPositionControllerConfig)


class HybridPositionControllerBackend(PositionControlBackend):
    """Weighted blend of a neural backend and a traditional controller."""

    name = "hybrid"

    def __init__(
        self,
        adapter: Optional[ControlForPositionObservationAdapter] = None,
        config: Optional[HybridPositionControllerConfig] = None,
    ):
        self.adapter = adapter or ControlForPositionObservationAdapter()
        self.config = config or HybridPositionControllerConfig()
        self.neural = SB3PositionControllerBackend(self.adapter, self.config.neural)
        self.traditional = TraditionalPositionControllerBackend(self.adapter, self.config.traditional)

    def act(
        self,
        obs,
        target_positions,
        role_ids,
        target_quaternions: Optional[np.ndarray] = None,
        deterministic: bool = False,
    ):
        neural_actions = self.neural.act(
            obs,
            target_positions,
            role_ids,
            target_quaternions=target_quaternions,
            deterministic=deterministic,
        )
        traditional_actions = self.traditional.act(
            obs,
            target_positions,
            role_ids,
            target_quaternions=target_quaternions,
            deterministic=deterministic,
        )
        mixed = (
            float(self.config.neural_weight) * neural_actions
            + float(self.config.traditional_weight) * traditional_actions
        )
        return _fit_action_dim(mixed)

    def reset(self, env_mask: Optional[object] = None) -> None:
        if hasattr(self.neural, "reset"):
            self.neural.reset(env_mask)
        if hasattr(self.traditional, "reset"):
            self.traditional.reset(env_mask)


def make_position_control_backend(
    backend_type: str,
    adapter: Optional[ControlForPositionObservationAdapter] = None,
    sb3_config: Optional[SB3PositionControllerConfig] = None,
    traditional_config: Optional[TraditionalPositionControllerConfig] = None,
    hybrid_config: Optional[HybridPositionControllerConfig] = None,
) -> PositionControlBackend:
    backend_type = backend_type.lower()
    if backend_type in {"zero", "fake"}:
        return ZeroPositionControllerBackend()
    if backend_type in {"traditional", "pid", "pd"}:
        return TraditionalPositionControllerBackend(adapter=adapter, config=traditional_config)
    if backend_type in {"sb3", "neural"}:
        return SB3PositionControllerBackend(adapter=adapter, config=sb3_config)
    if backend_type == "hybrid":
        return HybridPositionControllerBackend(adapter=adapter, config=hybrid_config)
    raise ValueError(f"Unknown position control backend: {backend_type}")
