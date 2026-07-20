"""
Unified training script for MARL algorithms.

Usage:
    # Start new training (uses config_name as directory name)
    python scripts/train.py

    # Start with specific config and experiment name (creates runs/chasing_3_chase_1__my_experiment/)
    python scripts/train.py --config chasing_3_chase_1 --exp-name my_experiment

    # Resume from latest checkpoint in exp_name directory
    python scripts/train.py --exp-name my_experiment --auto-resume

    # Resume from explicit checkpoint path
    python scripts/train.py --resume-from checkpoints/chasing_3_chase_1__my_experiment/step_1000.pt

    # Overwrite existing run
    python scripts/train.py --exp-name my_experiment --overwrite

For Unity environments with Xvfb (headless):
    xvfb-run --auto-servernum --server-args='-screen 0 1280x1024x24' \
        python scripts/train.py --config chasing_3_chase_1 --env-base-port 9969
"""

from __future__ import annotations

import os
import sys
import random
import math
from multiprocessing import Pipe, Process
from multiprocessing.connection import Connection
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np
import torch
import tyro
from tqdm import tqdm
import debugpy

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from finssim_marl.algorithms.networks.rollout_buffer import RolloutBuffer
from finssim_marl.envs.unity.worker import env_worker, EnvConfig
from finssim_marl.utils.logging import Logger, LoggerConfig
from finssim_marl.utils.checkpoint import CheckpointManager, CheckpointConfig
from finssim_marl.training.config import merge_args_to_dict, get_config, BaseConfig, TrainConfig
from finssim_marl.training.artifacts import resolve_training_output_paths


@dataclass
class TrainArgs:
    """CLI arguments for training script."""
    config: Optional[str] = None # 必须设为None，否则会覆写config里面设定好的配置！
    exp_name: Optional[str] = None
    output_dir: Optional[str] = None
    resolved_config: Optional[str] = None
    env_type: Optional[str] = None
    env_path: Optional[str] = None
    num_envs: Optional[int] = None
    num_eval_envs: Optional[int] = None
    total_timesteps: Optional[int] = None
    device: Optional[str] = None
    seed: Optional[int] = None
    overwrite: bool = False  # Pass --overwrite on CLI to set True
    auto_resume: bool = False  # Pass --auto-resume to auto-find latest checkpoint and resume
    resume_from: Optional[str] = None  # Explicit checkpoint path to resume from
    env_base_port: Optional[int] = None
    time_scale: Optional[float] = None
    env_restart_attempts: Optional[int] = None
    show_graphics: bool = False
    controller_backend: Optional[str] = None
    sb3_controller_checkpoint: Optional[str] = None
    sb3_controller_rl_project_src: Optional[str] = None
    position_delta_limit: Optional[Tuple[float, float, float]] = None
    critic_variant: Optional[str] = None
    critic_attention_heads: Optional[int] = None
    debug: bool = False  # Pass --debug to enable debugpy for VS Code attach


@dataclass
class ManagedEnvSlot:
    """Tracks one Unity worker process and its restart metadata."""

    slot_id: int
    group: str
    env_config: EnvConfig
    seed: int
    conn: Optional[Connection] = None
    process: Optional[Process] = None
    disabled: bool = False


def merge_cli_args(target, args: TrainArgs, fields: Tuple[str | Tuple[str, str], ...]):
    """Merge CLI overrides into a config-like object.

    Optional arguments only override when they are not None. Boolean flags only
    override when True, because False is also the tyro default for absent flags.
    """
    for field in fields:
        if isinstance(field, tuple):
            field_name, target_name = field
        else:
            field_name = field
            target_name = field

        if not hasattr(target, target_name):
            continue

        value = getattr(args, field_name)
        if value is None:
            continue
        if isinstance(value, bool) and not value:
            continue

        setattr(target, target_name, value)
    return target


def resolve_output_paths(config: TrainConfig, run_name: str) -> Path:
    """Resolve standard FinsSim artifact paths for MARL runs."""
    return resolve_training_output_paths(config, run_name, backend="marl")


def setup_run(config_name: str, config: TrainConfig):
    """Setup run directory. Uses exp_name as the stable directory name.

    Checks if run already exists and handles overwrite logic. If --resume is set,
    allows existing directories (checkpoint will be loaded separately).

    Args:
        config_name: Name of the config (e.g., "chasing_3_chase_1")
        config: TrainConfig instance (contains exp_name, overwrite, auto_resume, resume_from, etc.)

    Returns:
        run_name: Name of the run
    """
    if config.exp_name:
        run_name = f"{config_name}__{config.exp_name}"
    else:
        run_name = config_name

    resolve_output_paths(config, run_name)

    run_dir = config.log_dir
    ckpt_dir = config.checkpoint_dir

    is_resuming = config.auto_resume or config.resume_from is not None

    if os.path.exists(run_dir) or os.path.exists(ckpt_dir):
        if is_resuming:
            # Resume is allowed to use existing directories
            pass
        elif not config.overwrite:
            print(f"[ERROR] Run '{run_name}' already exists at {run_dir} or {ckpt_dir}.")
            print(f"        Use --overwrite to overwrite, or --resume to continue training.")
            sys.exit(1)
        else:
            print(f"[WARN] Overwriting existing run '{run_name}' (--overwrite specified).")

    os.makedirs(run_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)
    if config.tensorboard_dir:
        os.makedirs(config.tensorboard_dir, exist_ok=True)

    config.run_name = run_name
    return run_name


def _active_slots(slots: Sequence[ManagedEnvSlot]) -> list[ManagedEnvSlot]:
    return [slot for slot in slots if not slot.disabled]


def _start_env_slot(slot: ManagedEnvSlot):
    parent_conn, child_conn = Pipe()
    process = Process(target=env_worker, args=(child_conn, slot.env_config, slot.seed))
    process.daemon = True
    process.start()
    slot.conn = parent_conn
    slot.process = process


def _close_env_slot(slot: ManagedEnvSlot):
    conn = slot.conn
    process = slot.process

    if conn is not None:
        try:
            conn.send(("close", None))
        except Exception:
            pass
        try:
            conn.close()
        except Exception:
            pass
        slot.conn = None

    if process is not None:
        try:
            process.join(timeout=1.0)
        except Exception:
            pass
        if process.is_alive():
            process.terminate()
            process.join(timeout=1.0)
        slot.process = None


def _request_env(slot: ManagedEnvSlot, task: str, content=None):
    if slot.disabled:
        raise RuntimeError(f"{slot.group} env slot {slot.slot_id} is disabled.")
    if slot.conn is None:
        raise RuntimeError(f"{slot.group} env slot {slot.slot_id} has no live connection.")

    try:
        slot.conn.send((task, content))
    except (BrokenPipeError, ConnectionResetError, EOFError, OSError) as exc:
        raise RuntimeError(
            f"{slot.group} env slot {slot.slot_id} failed to send '{task}': {exc}"
        ) from exc

    try:
        response = slot.conn.recv()
    except (BrokenPipeError, ConnectionResetError, EOFError, OSError) as exc:
        raise RuntimeError(
            f"{slot.group} env slot {slot.slot_id} died while waiting for '{task}': {exc}"
        ) from exc

    if isinstance(response, dict) and "error" in response:
        trace_suffix = ""
        if response.get("traceback"):
            trace_suffix = f"\n{response['traceback']}"
        raise RuntimeError(
            f"{slot.group} env slot {slot.slot_id} returned error on '{task}': "
            f"{response['error']}{trace_suffix}"
        )
    return response


def _disable_env_slot(
    slot: ManagedEnvSlot,
    config: TrainConfig,
    count_attr: str,
    reason: str,
):
    if slot.disabled:
        return

    slot.disabled = True
    _close_env_slot(slot)
    current = max(0, getattr(config, count_attr) - 1)
    setattr(config, count_attr, current)
    print(
        f"[WARN] Disabled {slot.group} env slot {slot.slot_id} after repeated failures "
        f"({reason}). {count_attr} is now {current}."
    )


def _recover_env_slot(
    slot: ManagedEnvSlot,
    config: TrainConfig,
    count_attr: str,
    reason: str,
    reset_after_create: bool = False,
):
    max_attempts = max(1, config.env_restart_attempts)
    last_error = None

    for attempt in range(1, max_attempts + 1):
        print(
            f"[WARN] Recovering {slot.group} env slot {slot.slot_id} "
            f"(attempt {attempt}/{max_attempts}) after {reason}."
        )
        _close_env_slot(slot)
        try:
            _start_env_slot(slot)
            _request_env(slot, "create_env")
            if reset_after_create:
                reset_response = _request_env(slot, "reset")
                print(f"[INFO] Restarted {slot.group} env slot {slot.slot_id}.")
                return reset_response
            print(f"[INFO] Restarted {slot.group} env slot {slot.slot_id}.")
            return True
        except Exception as exc:
            last_error = exc
            print(
                f"[WARN] Restart attempt {attempt}/{max_attempts} failed for "
                f"{slot.group} env slot {slot.slot_id}: {exc}"
            )

    _disable_env_slot(slot, config, count_attr, f"{reason}; last_error={last_error}")
    return None


def _spawn_env_slots(
    slots: Sequence[ManagedEnvSlot],
    config: TrainConfig,
    count_attr: str,
    progress_desc: str,
):
    print(f"Creating {progress_desc.lower()}...")
    pbar = tqdm(total=len(slots), desc=progress_desc)
    pending_create: list[ManagedEnvSlot] = []

    for slot in slots:
        try:
            _start_env_slot(slot)
        except Exception as exc:
            recovered = _recover_env_slot(
                slot,
                config,
                count_attr,
                f"initial worker start failure: {exc}",
                reset_after_create=False,
            )
            if recovered is None and count_attr == "num_envs" and config.num_envs <= 0:
                pbar.close()
                raise RuntimeError("No training environments could be created.") from exc
            pbar.update(1)
            continue

        try:
            if slot.conn is None:
                raise RuntimeError("missing connection")
            slot.conn.send(("create_env", None))
            pending_create.append(slot)
        except Exception as exc:
            recovered = _recover_env_slot(
                slot,
                config,
                count_attr,
                f"initial create_env send failure: {exc}",
                reset_after_create=False,
            )
            if recovered is None and count_attr == "num_envs" and config.num_envs <= 0:
                pbar.close()
                raise RuntimeError("No training environments could be created.") from exc
            pbar.update(1)

    for slot in pending_create:
        try:
            if slot.conn is None:
                raise RuntimeError("missing connection")
            response = slot.conn.recv()
            if isinstance(response, dict) and "error" in response:
                trace_suffix = ""
                if response.get("traceback"):
                    trace_suffix = f"\n{response['traceback']}"
                raise RuntimeError(f"{response['error']}{trace_suffix}")
        except Exception as exc:
            recovered = _recover_env_slot(
                slot,
                config,
                count_attr,
                f"initial create_env recv failure: {exc}",
                reset_after_create=False,
            )
            if recovered is None and count_attr == "num_envs" and config.num_envs <= 0:
                pbar.close()
                raise RuntimeError("No training environments could be created.") from exc
        finally:
            pbar.update(1)
    pbar.close()


def _shutdown_env_slots(slots: Sequence[ManagedEnvSlot]):
    for slot in slots:
        _close_env_slot(slot)


def _reset_slots(
    slots: Sequence[ManagedEnvSlot],
    config: TrainConfig,
    count_attr: str,
    reason_prefix: str,
) -> dict[int, dict]:
    reset_results: dict[int, dict] = {}
    pending_reset: list[ManagedEnvSlot] = []

    for slot in slots:
        try:
            if slot.conn is None:
                raise RuntimeError("missing connection")
            slot.conn.send(("reset", None))
            pending_reset.append(slot)
        except Exception as exc:
            content = _recover_env_slot(
                slot,
                config,
                count_attr,
                f"{reason_prefix} send failure: {exc}",
                reset_after_create=True,
            )
            if content is not None:
                reset_results[slot.slot_id] = content

    for slot in pending_reset:
        try:
            if slot.conn is None:
                raise RuntimeError("missing connection")
            content = slot.conn.recv()
            if isinstance(content, dict) and "error" in content:
                trace_suffix = ""
                if content.get("traceback"):
                    trace_suffix = f"\n{content['traceback']}"
                raise RuntimeError(f"{content['error']}{trace_suffix}")
            reset_results[slot.slot_id] = content
        except Exception as exc:
            content = _recover_env_slot(
                slot,
                config,
                count_attr,
                f"{reason_prefix} recv failure: {exc}",
                reset_after_create=True,
            )
            if content is not None:
                reset_results[slot.slot_id] = content

    return reset_results


def create_parallel_envs(config: TrainConfig):
    """Create managed training Unity environments."""
    slots = [
        ManagedEnvSlot(
            slot_id=i,
            group="train",
            env_config=EnvConfig(
                worker_id=i,
                env_base_port=config.env_base_port,
                unity_env_binary_path=config.unity_env_binary_path,
                time_scale=config.training_time_scale,
                env_type=config.env_type,
                no_graphics=config.no_graphics,
                herder_action_source=config.herder_action_source,
                netter_action_source=config.netter_action_source,
                prey_action_source=config.prey_action_source,
            ),
            seed=config.seed + i,
        )
        for i in range(config.num_envs)
    ]

    _spawn_env_slots(slots, config, "num_envs", "Creating Environments")
    active_count = len(_active_slots(slots))
    if active_count <= 0:
        raise RuntimeError("No training environments are available after startup.")
    print(f"Created {active_count} training environments")
    return slots


def _select_env_and_buffer_actions(algorithm, obs, role_ids, deterministic: bool = False):
    """Select actions according to the algorithm's explicit action interface."""
    action_interface = getattr(algorithm, "action_interface", "direct_thruster")
    result = algorithm.select_action(obs, role_ids, deterministic=deterministic)

    if action_interface == "direct_thruster":
        if len(result) == 4:
            env_actions, _aux_actions, log_probs, _chosen_heads = result
            return env_actions, env_actions, log_probs
        env_actions, log_probs, _chosen_heads = result
        return env_actions, env_actions, log_probs

    if action_interface == "position_controller":
        if not (len(result) == 4 and isinstance(result[3], dict) and "buffer_actions" in result[3]):
            raise RuntimeError(
                "position_controller algorithms must return "
                "(env_actions, log_probs, chosen_heads, {'buffer_actions': ...})."
            )
        env_actions, log_probs, _chosen_heads, extra = result
        return env_actions, extra["buffer_actions"], log_probs

    raise ValueError(f"Unknown action_interface: {action_interface}")


def _maybe_reset_controller_state(algorithm, env_mask=None):
    reset_fn = getattr(algorithm, "reset_controller_state", None)
    if callable(reset_fn):
        reset_fn(env_mask)


def _resolve_reward_agent_labels(info: dict) -> tuple[str, ...]:
    labels = info.get("reward_all_agents_labels") or info.get("agent_names")
    if labels is None:
        return tuple(f"agent_{i}" for i in range(info["n_agents"]))
    return tuple(str(label) for label in labels)


def _sanitize_metric_label(label: str) -> str:
    sanitized = "".join(ch.lower() if ch.isalnum() else "_" for ch in label).strip("_")
    while "__" in sanitized:
        sanitized = sanitized.replace("__", "_")
    return sanitized or "agent"


def _extract_reward_all_agents(info: Optional[dict], reward_agent_labels: Sequence[str]) -> np.ndarray:
    num_reward_agents = len(reward_agent_labels)
    if info is None or "reward_all_agents_ordered" not in info:
        return np.zeros(num_reward_agents, dtype=np.float32)

    reward_all_agents = np.asarray(info["reward_all_agents_ordered"], dtype=np.float32)
    if reward_all_agents.shape[0] != num_reward_agents:
        raise ValueError(
            "reward_all_agents_ordered length does not match reward_all_agents_labels: "
            f"{reward_all_agents.shape[0]} vs {num_reward_agents}"
        )

    info_labels = info.get("reward_all_agents_labels")
    if info_labels is not None and tuple(info_labels) != tuple(reward_agent_labels):
        raise ValueError(
            "reward_all_agents_labels changed during rollout: "
            f"{tuple(info_labels)} vs {tuple(reward_agent_labels)}"
        )
    return reward_all_agents


def _build_agent_reward_metrics(
    metric_prefix: str,
    reward_all_agents: np.ndarray,
    reward_agent_labels: Sequence[str],
) -> dict[str, float]:
    return {
        f"{metric_prefix}/ep_reward_by_agent/{_sanitize_metric_label(label)}": float(
            reward_all_agents[:, idx].mean()
        )
        for idx, label in enumerate(reward_agent_labels)
    }


def collect_rollout(
    env_slots,
    algorithm,
    config: TrainConfig,
    rb: RolloutBuffer,
    reward_agent_labels: Sequence[str],
):
    """Collect rollout data from parallel environments.

    Args:
        env_slots: Managed training env slots
        algorithm: Algorithm instance
        config: Training config
        rb: RolloutBuffer to fill

    Returns:
        ep_rewards: List of episode rewards
        ep_lengths: List of episode lengths
    """
    active_slots = _active_slots(env_slots)
    if not active_slots:
        raise RuntimeError("No active training environments remain.")

    episodes = {
        slot.slot_id: {
            "obs": [],
            "actions": [],
            "log_prob": [],
            "reward": [],
            "states": [],
            "done": [],
            "obs_chaser_team": [],
            "reward_chaser_team": [],
        }
        for slot in active_slots
    }

    reset_results = _reset_slots(
        active_slots,
        config,
        "num_envs",
        "reset before rollout",
    )
    _maybe_reset_controller_state(algorithm)
    obs_by_slot = {
        slot_id: content["obs"]
        for slot_id, content in reset_results.items()
    }
    state_by_slot = {
        slot_id: content["state"]
        for slot_id, content in reset_results.items()
    }
    alive_slots = [slot for slot in active_slots if slot.slot_id in reset_results]

    if not alive_slots:
        raise RuntimeError("All training environments failed during reset/restart.")

    completed_rewards = []
    completed_lengths = []
    completed_reward_chaser_team = []
    num_reward_agents = len(reward_agent_labels)
    completed_reward_all_agents = []
    ep_reward = {slot.slot_id: 0.0 for slot in alive_slots}
    ep_length = {slot.slot_id: 0 for slot in alive_slots}
    ep_reward_chaser_team = {
        slot.slot_id: np.zeros(config.chaser_team_reward_dim, dtype=np.float32)
        for slot in alive_slots
    }
    ep_reward_all_agents = {
        slot.slot_id: np.zeros(num_reward_agents, dtype=np.float32)
        for slot in alive_slots
    }

    role_ids = algorithm.role_ids

    while alive_slots:
        num_envs = len(alive_slots)
        role_ids_current = np.tile(role_ids, (num_envs, 1))
        obs = np.stack([obs_by_slot[slot.slot_id] for slot in alive_slots], axis=0)
        state = np.stack([state_by_slot[slot.slot_id] for slot in alive_slots], axis=0)
        actions_np, buffer_actions_np, log_probs_np = _select_env_and_buffer_actions(
            algorithm, obs, role_ids_current, deterministic=False
        )

        pending = []
        next_alive_slots = []

        for idx, slot in enumerate(alive_slots):
            try:
                if slot.conn is None:
                    raise RuntimeError("missing connection")
                slot.conn.send(("step", actions_np[idx]))
                pending.append((slot, idx))
            except Exception as exc:
                reset_content = _recover_env_slot(
                    slot,
                    config,
                    "num_envs",
                    f"step send failure: {exc}",
                    reset_after_create=True,
                )
                episodes[slot.slot_id] = {
                    "obs": [],
                    "actions": [],
                    "log_prob": [],
                    "reward": [],
                    "states": [],
                    "done": [],
                    "obs_chaser_team": [],
                    "reward_chaser_team": [],
                }
                ep_reward[slot.slot_id] = 0.0
                ep_length[slot.slot_id] = 0
                ep_reward_chaser_team[slot.slot_id] = np.zeros(
                    config.chaser_team_reward_dim,
                    dtype=np.float32,
                )
                ep_reward_all_agents[slot.slot_id] = np.zeros(
                    num_reward_agents,
                    dtype=np.float32,
                )
                if reset_content is not None:
                    env_mask = np.zeros((num_envs,), dtype=bool)
                    env_mask[idx] = True
                    _maybe_reset_controller_state(algorithm, env_mask)
                    obs_by_slot[slot.slot_id] = reset_content["obs"]
                    state_by_slot[slot.slot_id] = reset_content["state"]
                    next_alive_slots.append(slot)

        for slot, idx in pending:
            try:
                if slot.conn is None:
                    raise RuntimeError("missing connection")
                content = slot.conn.recv()
                if isinstance(content, dict) and "error" in content:
                    raise RuntimeError(content["error"])
            except Exception as exc:
                reset_content = _recover_env_slot(
                    slot,
                    config,
                    "num_envs",
                    f"step recv failure: {exc}",
                    reset_after_create=True,
                )
                episodes[slot.slot_id] = {
                    "obs": [],
                    "actions": [],
                    "log_prob": [],
                    "reward": [],
                    "states": [],
                    "done": [],
                    "obs_chaser_team": [],
                    "reward_chaser_team": [],
                }
                ep_reward[slot.slot_id] = 0.0
                ep_length[slot.slot_id] = 0
                ep_reward_chaser_team[slot.slot_id] = np.zeros(
                    config.chaser_team_reward_dim,
                    dtype=np.float32,
                )
                ep_reward_all_agents[slot.slot_id] = np.zeros(
                    num_reward_agents,
                    dtype=np.float32,
                )
                if reset_content is not None:
                    env_mask = np.zeros((num_envs,), dtype=bool)
                    env_mask[idx] = True
                    _maybe_reset_controller_state(algorithm, env_mask)
                    obs_by_slot[slot.slot_id] = reset_content["obs"]
                    state_by_slot[slot.slot_id] = reset_content["state"]
                    next_alive_slots.append(slot)
                continue

            info = content.get("infos")
            if info is not None and "obs_chaser_team" in info:
                obs_chaser_team = info["obs_chaser_team"]
            else:
                obs_chaser_team = np.zeros(config.chaser_team_obs_dim * 3)

            if info is not None and "reward_chaser_team" in info:
                reward_chaser_team = info["reward_chaser_team"]
            else:
                reward_chaser_team = np.zeros(config.chaser_team_reward_dim)

            reward_all_agents = _extract_reward_all_agents(info, reward_agent_labels)

            episodes[slot.slot_id]["obs"].append(obs[idx])
            episodes[slot.slot_id]["actions"].append(buffer_actions_np[idx])
            episodes[slot.slot_id]["log_prob"].append(log_probs_np[idx])
            episodes[slot.slot_id]["reward"].append(content["reward"])
            episodes[slot.slot_id]["states"].append(state[idx])
            episodes[slot.slot_id]["done"].append(content["done"])
            episodes[slot.slot_id]["obs_chaser_team"].append(obs_chaser_team)
            episodes[slot.slot_id]["reward_chaser_team"].append(reward_chaser_team)

            ep_reward[slot.slot_id] += content["reward"]
            ep_length[slot.slot_id] += 1
            ep_reward_chaser_team[slot.slot_id] += reward_chaser_team
            ep_reward_all_agents[slot.slot_id] += reward_all_agents

            if content["done"] or content["truncated"]:
                rb.add(episodes[slot.slot_id])
                completed_rewards.append(ep_reward[slot.slot_id])
                completed_lengths.append(ep_length[slot.slot_id])
                completed_reward_chaser_team.append(ep_reward_chaser_team[slot.slot_id].copy())
                completed_reward_all_agents.append(ep_reward_all_agents[slot.slot_id].copy())
                del obs_by_slot[slot.slot_id]
                del state_by_slot[slot.slot_id]
            else:
                obs_by_slot[slot.slot_id] = content["next_obs"]
                state_by_slot[slot.slot_id] = content["next_state"]
                next_alive_slots.append(slot)

        alive_slots = [slot for slot in next_alive_slots if not slot.disabled]

    if not completed_rewards:
        raise RuntimeError("Rollout ended without any completed episodes.")

    return {
        "ep_reward_team_sum": completed_rewards,
        "ep_length": completed_lengths,
        "ep_reward_chaser_team": np.stack(completed_reward_chaser_team, axis=0),
        "ep_reward_all_agents": np.stack(completed_reward_all_agents, axis=0),
    }


def create_eval_envs(config: TrainConfig):
    """Create parallel evaluation Unity environments.

    Args:
        config: TrainConfig instance

    Returns:
        List of managed eval env slots
    """
    eval_base_port = config.env_base_port + config.num_envs + 100
    num_eval_envs = config.num_eval_envs

    slots = [
        ManagedEnvSlot(
            slot_id=i,
            group="eval",
            env_config=EnvConfig(
                worker_id=100 + i,
                env_base_port=eval_base_port + i,
                unity_env_binary_path=config.unity_env_binary_path,
                time_scale=config.eval_time_scale,
                env_type=config.env_type,
                no_graphics=config.no_graphics,
                herder_action_source=config.herder_action_source,
                netter_action_source=config.netter_action_source,
                prey_action_source=config.prey_action_source,
            ),
            seed=config.seed + 1000 + i,
        )
        for i in range(num_eval_envs)
    ]

    if not slots:
        return []

    _spawn_env_slots(slots, config, "num_eval_envs", "Creating Eval Environments")
    active_count = len(_active_slots(slots))
    if active_count <= 0:
        print("[WARN] No evaluation environments are available after startup. Evaluation will be disabled.")
        return slots
    print(f"Created {active_count} evaluation environments")
    return slots


def evaluate(eval_slots, algorithm, config: TrainConfig, reward_agent_labels: Sequence[str]):
    """Evaluate the current policy.

    Runs config.num_eval_ep complete episodes (until done/truncated or max_steps),
    using num_eval_envs parallel environments.
    """
    active_slots = _active_slots(eval_slots)
    num_eval_envs = len(active_slots)
    if num_eval_envs <= 0:
        raise RuntimeError("No active evaluation environments remain.")
    target_total_eps = config.num_eval_ep

    reset_results = _reset_slots(
        active_slots,
        config,
        "num_eval_envs",
        "eval reset",
    )
    _maybe_reset_controller_state(algorithm)
    obs_by_slot = {
        slot_id: content["obs"]
        for slot_id, content in reset_results.items()
    }

    active_slots = [slot for slot in active_slots if slot.slot_id in obs_by_slot]
    if not active_slots:
        raise RuntimeError("All evaluation environments failed during reset/restart.")

    # Tracking
    ep_reward = {slot.slot_id: 0.0 for slot in active_slots}
    ep_length = {slot.slot_id: 0 for slot in active_slots}
    completed_ep_rewards = []
    completed_ep_lengths = []
    num_reward_agents = len(reward_agent_labels)
    ep_reward_all_agents = {
        slot.slot_id: np.zeros(num_reward_agents, dtype=np.float32)
        for slot in active_slots
    }
    completed_ep_reward_all_agents = []

    pbar = tqdm(total=target_total_eps, desc="Evaluating")

    role_ids = algorithm.role_ids

    while len(completed_ep_rewards) < target_total_eps:
        active_slots = [slot for slot in _active_slots(eval_slots) if slot.slot_id in obs_by_slot]
        if not active_slots:
            pbar.close()
            raise RuntimeError("No evaluation environments remain while evaluation is still in progress.")

        num_active = len(active_slots)
        active_role_ids = np.tile(role_ids, (num_active, 1))
        actions_np, _, _ = _select_env_and_buffer_actions(
            algorithm,
            np.stack([obs_by_slot[slot.slot_id] for slot in active_slots], axis=0),
            active_role_ids,
            deterministic=True,
        )

        pending = []
        for idx, slot in enumerate(active_slots):
            try:
                if slot.conn is None:
                    raise RuntimeError("missing connection")
                slot.conn.send(("step", actions_np[idx]))
                pending.append((slot, idx))
            except Exception as exc:
                reset_content = _recover_env_slot(
                    slot,
                    config,
                    "num_eval_envs",
                    f"eval step send failure: {exc}",
                    reset_after_create=True,
                )
                if reset_content is None:
                    obs_by_slot.pop(slot.slot_id, None)
                    continue
                env_mask = np.zeros((num_active,), dtype=bool)
                env_mask[idx] = True
                _maybe_reset_controller_state(algorithm, env_mask)
                obs_by_slot[slot.slot_id] = reset_content["obs"]
                ep_reward[slot.slot_id] = 0.0
                ep_length[slot.slot_id] = 0
                ep_reward_all_agents[slot.slot_id] = np.zeros(num_reward_agents, dtype=np.float32)

        for slot, idx in pending:
            try:
                if slot.conn is None:
                    raise RuntimeError("missing connection")
                content = slot.conn.recv()
                if isinstance(content, dict) and "error" in content:
                    raise RuntimeError(content["error"])
            except Exception as exc:
                reset_content = _recover_env_slot(
                    slot,
                    config,
                    "num_eval_envs",
                    f"eval step recv failure: {exc}",
                    reset_after_create=True,
                )
                if reset_content is None:
                    obs_by_slot.pop(slot.slot_id, None)
                    continue
                env_mask = np.zeros((num_active,), dtype=bool)
                env_mask[idx] = True
                _maybe_reset_controller_state(algorithm, env_mask)
                obs_by_slot[slot.slot_id] = reset_content["obs"]
                ep_reward[slot.slot_id] = 0.0
                ep_length[slot.slot_id] = 0
                ep_reward_all_agents[slot.slot_id] = np.zeros(num_reward_agents, dtype=np.float32)
                continue

            info = content.get("infos")
            ep_reward[slot.slot_id] += content["reward"]
            ep_length[slot.slot_id] += 1
            ep_reward_all_agents[slot.slot_id] += _extract_reward_all_agents(info, reward_agent_labels)

            if content["done"] or content["truncated"]:
                completed_ep_rewards.append(ep_reward[slot.slot_id])
                completed_ep_lengths.append(ep_length[slot.slot_id])
                completed_ep_reward_all_agents.append(ep_reward_all_agents[slot.slot_id].copy())
                pbar.update(1)

                if len(completed_ep_rewards) < target_total_eps:
                    try:
                        reset_content = _request_env(slot, "reset")
                    except Exception as exc:
                        reset_content = _recover_env_slot(
                            slot,
                            config,
                            "num_eval_envs",
                            f"eval reset after completion failure: {exc}",
                            reset_after_create=True,
                        )
                    if reset_content is None:
                        obs_by_slot.pop(slot.slot_id, None)
                        continue
                    env_mask = np.zeros((num_active,), dtype=bool)
                    env_mask[idx] = True
                    _maybe_reset_controller_state(algorithm, env_mask)
                    obs_by_slot[slot.slot_id] = reset_content["obs"]
                    ep_reward[slot.slot_id] = 0.0
                    ep_length[slot.slot_id] = 0
                    ep_reward_all_agents[slot.slot_id] = np.zeros(num_reward_agents, dtype=np.float32)
                else:
                    obs_by_slot.pop(slot.slot_id, None)
            else:
                obs_by_slot[slot.slot_id] = content["next_obs"]

    pbar.close()

    completed_ep_reward_all_agents_np = np.stack(completed_ep_reward_all_agents, axis=0)

    metrics = {
        "ep_reward": np.mean(completed_ep_rewards),
        "std_ep_reward": np.std(completed_ep_rewards),
        "ep_length": np.mean(completed_ep_lengths),
    }
    metrics.update(
        _build_agent_reward_metrics(
            "ep_reward",
            completed_ep_reward_all_agents_np,
            reward_agent_labels,
        )
    )
    return metrics


def main(config_name: str, base_config: BaseConfig, config):
    """Main training loop.

    Args:
        config_name: Name of the config (for run naming)
        base_config: BaseConfig with factory functions
        config: TrainConfig instance from base_config.create_train_config()
    """
    # Set random seeds
    seed = config.seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = torch.device(config.device)
    print(f"Using device: {device}")

    # Setup run
    run_name = setup_run(config_name, config)

    # Create parallel environments
    train_env_slots = create_parallel_envs(config)

    # Create evaluation environments
    eval_env_slots = create_eval_envs(config)

    # Get environment info from an active env
    info_slot = _active_slots(eval_env_slots)
    if info_slot:
        info_slot = info_slot[0]
    else:
        info_slot = _active_slots(train_env_slots)[0]
    info = _request_env(info_slot, "get_info")
    obs_size = info["obs_size"]
    action_size = info["action_size"]
    n_agents = info["n_agents"]
    state_size = info["state_size"]
    max_steps = info["max_steps"]
    role_ids = info["role_ids"]
    reward_agent_labels = _resolve_reward_agent_labels(info)

    print(f"obs_size: {obs_size}, action_size: {action_size}, n_agents: {n_agents}, state_size: {state_size}")
    print(f"Max steps per episode: {max_steps}")
    print(f"Role IDs: {role_ids}")
    print(f"Reward agent labels: {reward_agent_labels}")

    # Create MAPPO config and algorithm using config factory functions
    mappo_config = base_config.create_mappo_config(config)
    algorithm = base_config.create_algorithm(
        obs_dim=obs_size,
        action_dim=action_size,
        state_dim=state_size,
        n_agents=n_agents,
        role_ids=role_ids,
        mappo_config=mappo_config,
    )

    # Resume from checkpoint if specified
    start_step = 0
    start_training_step = 0
    best_eval_reward = -math.inf
    best_eval_step = 0
    if config.auto_resume or config.resume_from is not None:
        checkpoint_manager = CheckpointManager(CheckpointConfig(checkpoint_dir=config.checkpoint_dir))
        if config.auto_resume:
            # Auto-find latest checkpoint in the run's directory
            # todo: 没有区分training_state.py和普通的.pt，导致载入失败！
            if not hasattr(config, 'run_name') or not config.run_name:
                print("[ERROR] Cannot auto-resume without a run name. Use --exp-name.")
                sys.exit(1)
            resume_path = checkpoint_manager.get_latest(config.run_name)
            if resume_path is None:
                print(f"[ERROR] No checkpoint found for run '{config.run_name}'. Cannot resume.")
                sys.exit(1)
            print(f"[INFO] Auto-resume from latest: {resume_path}")
        else:
            # Explicit checkpoint path
            resume_path = config.resume_from
        training_state = checkpoint_manager.load(resume_path, algorithm)
        start_step = training_state.get("step", 0)
        start_training_step = int(training_state.get("training_step", 0))
        loaded_best_eval_reward = training_state.get("best_eval_reward")
        if loaded_best_eval_reward is not None:
            best_eval_reward = float(loaded_best_eval_reward)
        best_eval_step = int(training_state.get("best_eval_step", 0))
        print(f"[INFO] Resumed from step {start_step} (training_step={start_training_step})")

    # Adjust batch_size to be at least num_envs (one episode per env) and divisible by num_envs
    original_batch_size = config.batch_size
    effective_num_envs = max(1, config.num_envs)
    adjusted_batch_size = max(original_batch_size, effective_num_envs)
    if adjusted_batch_size % effective_num_envs != 0:
        adjusted_batch_size = (adjusted_batch_size // effective_num_envs) * effective_num_envs
    if adjusted_batch_size != original_batch_size:
        print(f"[INFO] batch_size ({original_batch_size}) adjusted to {adjusted_batch_size} "
              f"(min num_envs={effective_num_envs}) to avoid buffer overflow.")
        config.batch_size = adjusted_batch_size

    # Create rollout buffer using config factory function
    # buffer_size = batch_size: 收集够batch_size个episode后才进行训练
    rollout_action_size = getattr(algorithm, "rollout_action_dim", action_size)
    rb = base_config.create_rollout_buffer(
        buffer_size=config.batch_size,
        obs_space=obs_size,
        state_space=state_size,
        action_space=rollout_action_size,
        num_agents=n_agents,
        role_ids=role_ids,
        chaser_team_obs_dim=config.chaser_team_obs_dim,
        chaser_team_reward_dim=config.chaser_team_reward_dim,
        device=device,
    )

    # Initialize logger
    logger_config = LoggerConfig(
        log_dir=config.log_dir,
        use_wandb=config.use_wandb,
        wandb_project=config.wandb_project,
        wandb_entity=config.wandb_entity,
        run_name=run_name,
        tensorboard_dir=config.tensorboard_dir,
    )
    logger = Logger(logger_config)
    experiment_metadata = merge_args_to_dict(config)
    experiment_metadata.update(algorithm.get_experiment_metadata())
    experiment_metadata["reward_all_agents_labels"] = ",".join(reward_agent_labels)
    logger.log_hyperparams(experiment_metadata)
    metadata_scalars = {
        key: float(value)
        for key, value in experiment_metadata.items()
        if isinstance(value, (int, float, bool))
    }
    if metadata_scalars:
        logger.log(metadata_scalars, step=0, prefix="run/")
    if "critic_variant" in experiment_metadata:
        logger.log_text("run/critic_variant", str(experiment_metadata["critic_variant"]), 0)
    if "controller_backend" in experiment_metadata:
        logger.log_text("run/controller_backend", str(experiment_metadata["controller_backend"]), 0)
    logger.log_text("run/reward_all_agents_labels", experiment_metadata["reward_all_agents_labels"], 0)

    # Initialize checkpoint manager
    checkpoint_manager = CheckpointManager(
        CheckpointConfig(
            checkpoint_dir=config.checkpoint_dir,
            save_freq=config.save_freq,
        )
    )

    def _build_training_state() -> dict:
        return {
            "step": step,
            "training_step": training_step,
            "best_eval_reward": None if not math.isfinite(best_eval_reward) else best_eval_reward,
            "best_eval_step": best_eval_step,
        }

    # Training loop
    ep_rewards = []
    ep_lengths = []
    step = start_step
    training_step = start_training_step
    num_episodes = 0
    last_checkpoint = start_step
    rollout_ep_rewards = []  # 用于累积到batch_size后的日志
    rollout_ep_lengths = []
    rollout_ep_all_agent_rewards = []

    pbar = tqdm(total=config.total_timesteps, initial=start_step, desc="Training Progress")

    while step < config.total_timesteps:
        # 收集 episode 直到 buffer 满了（收集够 batch_size 个 episode）
        # 注意：collect_rollout 会运行 num_envs 个并行环境各1个episode，然后返回
        rollout_stats = collect_rollout(train_env_slots, algorithm, config, rb, reward_agent_labels)
        ep_reward = rollout_stats["ep_reward_team_sum"]
        ep_length = rollout_stats["ep_length"]

        # 累积 episode 信息
        rollout_ep_rewards.extend(ep_reward)
        rollout_ep_lengths.extend(ep_length)
        rollout_ep_all_agent_rewards.append(rollout_stats["ep_reward_all_agents"])
        num_episodes += len(ep_reward)
        step += int(np.sum(ep_length))

        # Update progress bar
        pbar.update(int(np.sum(ep_length)))
        pbar.set_postfix({
            'reward': f"{np.mean(ep_reward):.2f}",
            'episodes': num_episodes
        })

        # 检查 buffer 是否已收集够 batch_size 个 episode
        if rb.is_full():
            # Logging（累积的 rollout 信息）
            if len(rollout_ep_rewards) > 0:
                rollout_ep_all_agent_rewards_np = np.concatenate(rollout_ep_all_agent_rewards, axis=0)
                rollout_metrics = {
                    "rollout/ep_reward": np.mean(rollout_ep_rewards),
                    "rollout/ep_length": np.mean(rollout_ep_lengths),
                    "rollout/num_episodes": num_episodes,
                }
                rollout_metrics.update(
                    _build_agent_reward_metrics(
                        "rollout",
                        rollout_ep_all_agent_rewards_np,
                        reward_agent_labels,
                    )
                )
                logger.log(rollout_metrics, step)

            # Get batch from buffer and update algorithm
            batch = rb.get_batch()
            metrics = algorithm.update(batch)

            # Log training metrics
            logger.log(metrics, step, prefix="train/")
            logger.log({"train/num_updates": training_step}, step)

            training_step += 1

            # 清空累积的 rollout 信息
            rollout_ep_rewards = []
            rollout_ep_lengths = []
            rollout_ep_all_agent_rewards = []

            # Evaluation
            if training_step > 0 and training_step % config.eval_steps == 0 and config.num_eval_envs > 0:
                print(f"\n[Eval @ step {step}] Running evaluation...")
                algorithm.eval()
                try:
                    eval_metrics = evaluate(eval_env_slots, algorithm, config, reward_agent_labels)
                except Exception as exc:
                    print(f"[WARN] Evaluation skipped after env failures: {exc}")
                    eval_metrics = None
                if eval_metrics is not None:
                    logger.log(eval_metrics, step, prefix="eval/")
                algorithm.train()
                if eval_metrics is not None:
                    print(f"[Eval @ step {step}] Done - ep_reward: {eval_metrics['ep_reward']:.3f} ± {eval_metrics['std_ep_reward']:.3f}")
                    current_eval_reward = float(eval_metrics["ep_reward"])
                    if current_eval_reward > best_eval_reward:
                        best_eval_reward = current_eval_reward
                        best_eval_step = step
                        best_checkpoint_path = checkpoint_manager.save_named(
                            run_name,
                            "best",
                            algorithm,
                            _build_training_state(),
                        )
                        print(
                            f"[Checkpoint @ step {step}] New best eval reward {best_eval_reward:.3f}, "
                            f"saved to {best_checkpoint_path}"
                        )

            # Checkpointing
            if step >= last_checkpoint + config.save_freq:
                checkpoint_path = checkpoint_manager.save_interval(
                    run_name, step, algorithm, _build_training_state()
                )
                if checkpoint_path:
                    print(f"[Checkpoint @ step {step}] Saved to {checkpoint_path}")
                last_checkpoint = step

    final_checkpoint_path = checkpoint_manager.save_named(
        run_name,
        "final",
        algorithm,
        _build_training_state(),
    )
    print(f"[Checkpoint @ step {step}] Saved final checkpoint to {final_checkpoint_path}")

    pbar.close()
    logger.close()

    _shutdown_env_slots(eval_env_slots)
    _shutdown_env_slots(train_env_slots)

    print("Training complete!")


if __name__ == "__main__":
    # Parse CLI args first to get config name
    args = tyro.cli(TrainArgs)

    # Enable debugpy if --debug flag is set
    if args.debug:
        debugpy.listen(("0.0.0.0", 10092))
        print("🔍 Waiting for debugger attach on port 10092... Please attach your VS Code debugger.")
        debugpy.wait_for_client()

    # Get BaseConfig (includes factory methods)
    base_config = get_config(args.config)
    config = base_config.create_train_config()

    # Override config fields from CLI args
    merge_cli_args(
        config,
        args,
        (
            "exp_name",
            "output_dir",
            "resolved_config",
            "env_type",
            ("env_path", "unity_env_binary_path"),
            "num_envs",
            "num_eval_envs",
            "total_timesteps",
            "device",
            "seed",
            "overwrite",
            "auto_resume",
            "resume_from",
            "env_base_port",
            ("time_scale", "training_time_scale"),
            "env_restart_attempts",
        ),
    )
    if args.show_graphics:
        config.no_graphics = False
    merge_cli_args(
        base_config,
        args,
        (
            "controller_backend",
            "sb3_controller_checkpoint",
            "sb3_controller_rl_project_src",
            "position_delta_limit",
            "critic_variant",
            "critic_attention_heads",
        ),
    )

    main(args.config, base_config, config)
