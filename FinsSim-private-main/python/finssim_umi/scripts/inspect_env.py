"""Connect to a Unity build and print exactly what it emits — no policy needed.

This is a beginner-friendly diagnostic for the UMI Unity migration. It launches
a Unity build, prints the observation-space structure (so you can see which slot
is the camera image and which is the status vector), resets, and prints the
shape of every observation the env returns. Use it to fill in
``env_config.obs_key_map`` before wiring the real policy.

Usage (run from python/finssim_umi, with the [unity] extra installed):

    PYTHONPATH=src python scripts/inspect_env.py --env-path /path/to/YourBuild.exe --show-graphics

    # headless (no window), custom port if 5005 is busy:
    PYTHONPATH=src python scripts/inspect_env.py --env-path ./Build/YourBuild.x86_64 --base-port 5010

It steps the env once with a zero action so you can confirm the action size too.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np

from finssim_umi.env import make_unity_env
from finssim_umi.training.config import UmiEnvironmentConfig


def _describe(obs, prefix: str = "obs") -> None:
    """Print the runtime shape/dtype of a reset/step observation."""
    if isinstance(obs, (list, tuple)):
        print(f"  {prefix}: {type(obs).__name__} of {len(obs)} entries")
        for i, item in enumerate(obs):
            _describe(item, prefix=f"{prefix}[{i}]")
        return
    arr = np.asarray(obs)
    print(f"  {prefix}: shape={arr.shape}, dtype={arr.dtype}, "
          f"min={arr.min():.3f}, max={arr.max():.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect a Unity build's obs/action for UMI.")
    parser.add_argument("--env-path", required=True, help="Path to the Unity build executable.")
    parser.add_argument("--base-port", type=int, default=5005, help="Unity base port (default 5005).")
    parser.add_argument("--worker-id", type=int, default=0, help="Worker id offset (default 0).")
    parser.add_argument("--show-graphics", action="store_true", help="Show the Unity window.")
    args = parser.parse_args()

    env_config = UmiEnvironmentConfig(
        env_path=args.env_path,
        env_base_port=args.base_port,
        port_offset=args.worker_id,
        no_graphics=not args.show_graphics,
        allow_multiple_obs=True,
    )

    print("Connecting to Unity... (first launch can take 10-30s)")
    env = make_unity_env(args.env_path, 0, env_config)()
    try:
        print("\n=== action_space ===")
        print(f"  {env.action_space}")

        print("\n=== reset() observation ===")
        result = env.reset()
        obs = result[0] if isinstance(result, tuple) and len(result) == 2 else result
        _describe(obs)

        print("\n=== one zero-action step ===")
        action = np.zeros(env.action_space.shape, dtype=np.float32)
        step = env.step(action)
        step_obs = step[0]
        reward = step[1]
        _describe(step_obs)
        print(f"  reward={reward}")

        print("\nDone. Map each UMI key to the [i] index above via env_config.obs_key_map,")
        print("e.g. obs_key_map = {\"camera\": 0, \"status\": 1}.")
    finally:
        env.close()


if __name__ == "__main__":
    main()