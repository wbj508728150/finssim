from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path

import click
import dill
import hydra
import numpy as np
import omegaconf
import torch
import zmq

# Backward-compat for older diffusion_policy code expecting huggingface_hub.cached_download
try:
    import huggingface_hub as _hh
    if not hasattr(_hh, 'cached_download') and hasattr(_hh, 'hf_hub_download'):
        _hh.cached_download = _hh.hf_hub_download  # type: ignore[attr-defined]
except Exception:
    pass


def _resolve_policy_code_root() -> Path:
    candidates: list[Path] = []
    for env_key in ('UMI_POLICY_CODE_ROOT', 'UMI_UPSTREAM_ROOT', 'DETACHED_UMI_POLICY_DIR'):
        env_path = os.environ.get(env_key)
        if env_path:
            candidates.append(Path(env_path).expanduser())

    repo_root = Path(__file__).resolve().parents[2]
    candidates.extend([
        repo_root.parent / 'universal_manipulation_interface',
        repo_root.parent / 'detached-umi-policy',
        Path.home() / 'Desktop' / 'universal_manipulation_interface',
        Path.home() / 'Desktop' / 'detached-umi-policy',
        Path.home() / 'universal_manipulation_interface',
        Path.home() / 'detached-umi-policy',
    ])

    seen: set[str] = set()
    for candidate in candidates:
        try:
            key = str(candidate.resolve())
        except Exception:
            key = str(candidate)
        if key in seen:
            continue
        seen.add(key)
        if (candidate / 'diffusion_policy').is_dir():
            return candidate.resolve()

    raise FileNotFoundError(
        'Could not locate a policy code root with diffusion_policy/. '        'Set UMI_POLICY_CODE_ROOT or UMI_UPSTREAM_ROOT.'
    )


POLICY_CODE_ROOT = _resolve_policy_code_root()
if str(POLICY_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(POLICY_CODE_ROOT))
print(f'[policy] using code root: {POLICY_CODE_ROOT}')

from diffusion_policy.policy.base_image_policy import BaseImagePolicy
from diffusion_policy.workspace.base_workspace import BaseWorkspace
from diffusion_policy.common.pytorch_util import dict_apply


def _echo_exception() -> str:
    exc_type, exc_value, exc_traceback = sys.exc_info()
    return ''.join(traceback.format_exception(exc_type, exc_value, exc_traceback))




def _prune_ignored_obs(cfg: omegaconf.DictConfig) -> None:
    # Remove ignore_by_policy observation entries before workspace construction.
    # Archived checkpoints can include heterogeneous-shape obs that are not used
    # by the policy but can still trigger encoder shape assertions.
    try:
        omegaconf.OmegaConf.set_readonly(cfg, False)
        omegaconf.OmegaConf.set_struct(cfg, False)
    except Exception:
        pass

    def _prune(obs_cfg) -> list[str]:
        to_drop = []
        for key, value in obs_cfg.items():
            try:
                if bool(value.get('ignore_by_policy', False)):
                    to_drop.append(key)
            except Exception:
                pass
        for key in to_drop:
            try:
                del obs_cfg[key]
            except Exception:
                pass
        return to_drop

    targets = []
    for name, getter in (
        ('task.shape_meta.obs', lambda c: c.task.shape_meta.obs),
        ('policy.obs_encoder.shape_meta.obs', lambda c: c.policy.obs_encoder.shape_meta.obs),
        ('policy.shape_meta.obs', lambda c: c.policy.shape_meta.obs),
    ):
        try:
            obs_cfg = getter(cfg)
            targets.append((name, obs_cfg))
        except Exception:
            pass

    for name, obs_cfg in targets:
        dropped = _prune(obs_cfg)
        if dropped:
            print(f"[policy] pruned ignore_by_policy obs keys from {name}: {dropped}")
def _resolve_checkpoint(input_path: str) -> Path:
    p = Path(input_path).expanduser()
    if p.is_dir():
        candidates = [
            p / 'checkpoints' / 'latest.ckpt',
            p / 'checkpoints' / 'latest_checkpoint.pt',
            p / 'latest.ckpt',
            p / 'latest_checkpoint.pt',
        ]
        for c in candidates:
            if c.exists():
                return c
        raise FileNotFoundError(f'No checkpoint found under directory: {p}')

    if not p.exists():
        raise FileNotFoundError(f'Checkpoint not found: {p}')
    return p


class PolicyInferenceNode:
    def __init__(self, ckpt_path: str, ip: str, port: int, device: str):
        self.ckpt_path = _resolve_checkpoint(ckpt_path)

        payload = torch.load(open(self.ckpt_path, 'rb'), map_location='cpu', pickle_module=dill)
        cfg = payload.get('cfg', payload.get('config', None))
        if cfg is None:
            raise KeyError("Checkpoint must contain either 'cfg' or 'config' key")
        if isinstance(cfg, dict) and not isinstance(cfg, omegaconf.DictConfig):
            cfg = omegaconf.OmegaConf.create(cfg)

        _prune_ignored_obs(cfg)
        self.cfg = cfg

        cls = hydra.utils.get_class(self.cfg._target_)
        self.workspace = cls(self.cfg)
        self.workspace: BaseWorkspace
        self.workspace.load_payload(payload, exclude_keys=None, include_keys=None)

        self.policy: BaseImagePolicy = self.workspace.model
        if getattr(self.cfg.training, 'use_ema', False):
            self.policy = self.workspace.ema_model
            print('[policy] Using EMA model')

        if hasattr(self.policy, 'num_inference_steps'):
            self.policy.num_inference_steps = 16

        self.device = torch.device(device)
        self.policy.eval().to(self.device)
        if hasattr(self.policy, 'reset'):
            self.policy.reset()

        self.ip = ip
        self.port = port

    def predict_action(self, obs_dict_np: dict) -> np.ndarray:
        with torch.no_grad():
            obs_dict = dict_apply(obs_dict_np, lambda x: torch.from_numpy(x).unsqueeze(0).to(self.device))
            result = self.policy.predict_action(obs_dict)
            action = result['action_pred'][0].detach().to('cpu').numpy()
            del result
            del obs_dict
        return action

    def run_node(self) -> None:
        context = zmq.Context()
        socket = context.socket(zmq.REP)
        socket.bind(f'tcp://{self.ip}:{self.port}')
        print(f'PolicyInferenceNode is listening on {self.ip}:{self.port}')
        while True:
            obs_dict_np = socket.recv_pyobj()
            try:
                action = self.predict_action(obs_dict_np)
            except Exception:
                action = _echo_exception()
                print(action)
            socket.send_pyobj(action)


@click.command()
@click.option('--input', '-i', required=True, help='Path to checkpoint')
@click.option('--ip', default='0.0.0.0')
@click.option('--port', default=8766, help='Port to listen on')
@click.option('--device', default='cuda', help='Device to run on')
def main(input: str, ip: str, port: int, device: str) -> None:
    node = PolicyInferenceNode(input, ip, port, device)
    node.run_node()


if __name__ == '__main__':
    main()
