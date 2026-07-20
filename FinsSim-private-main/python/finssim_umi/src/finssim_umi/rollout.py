from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from finssim_umi.action_mapping import UmiActionMapper
from finssim_umi.observation_adapter import UmiObservationAdapter
from finssim_umi.policy_client import PolicyClient
from finssim_umi.training.config import UmiRolloutConfig


class UmiRolloutRunner:
    """Policy rollout loop with an injectable FinsSim env.

    The env is expected to expose Gym-like reset/step methods. It is injected
    because the Unity RL backend currently lives outside this checkout.
    """

    def __init__(
        self,
        config: UmiRolloutConfig,
        env: Any | None = None,
        policy_client: PolicyClient | None = None,
        obs_adapter: UmiObservationAdapter | None = None,
        action_mapper: UmiActionMapper | None = None,
        require_env: bool = True,
    ):
        self.config = config
        self.env = env
        self.policy_client = policy_client
        self.obs_adapter = obs_adapter or UmiObservationAdapter()
        self.action_mapper = action_mapper or UmiActionMapper()
        self.require_env = require_env
        self.obs_key_map = config.env_config.obs_key_map

    def run(self) -> int:
        if self.env is None:
            if self.require_env:
                raise RuntimeError(
                    "No FinsSim environment was provided. Initialize the Unity RL backend/submodule "
                    "or inject a Gym-like env into UmiRolloutRunner."
                )
            return 0

        client = self.policy_client or PolicyClient(
            host=self.config.policy_config.host,
            port=self.config.policy_config.port,
            timeout_ms=self.config.policy_config.timeout_ms,
        )
        close_client = self.policy_client is None
        try:
            obs, _info = self._reset_env()
            self.obs_adapter.reset()
            done = False
            step_count = 0
            while not done and step_count < self.config.max_steps:
                policy_obs = self.obs_adapter.append(self._to_obs_mapping(obs))
                policy_action = client.predict_action(policy_obs)
                actions = self.action_mapper.select_executable_actions(
                    policy_action,
                    steps_per_inference=self.config.policy_config.steps_per_inference,
                    output=self.config.policy_config.action_output,
                )
                for action in actions:
                    obs, _reward, terminated, truncated, _info = self._step_env(action)
                    step_count += 1
                    if terminated or truncated or step_count >= self.config.max_steps:
                        done = True
                        break
            return step_count
        finally:
            if close_client:
                client.close()

    def _to_obs_mapping(self, obs: Any) -> Mapping[str, Any]:
        """Normalize a raw env observation into the named UMI observation dict.

        UMI policies consume a mapping of named keys (camera, qysea_camera,
        depth, depth_cam0, affordance_final, status). The Unity gym wrapper
        returns a *list* of arrays when ``allow_multiple_obs=True``, so an
        explicit ``env_config.obs_key_map`` (UMI key -> Unity observation index)
        is required to name them.
        """
        if isinstance(obs, Mapping):
            return obs
        if self.obs_key_map and isinstance(obs, Sequence) and not isinstance(obs, (str, bytes)):
            return {key: obs[index] for key, index in self.obs_key_map.items()}
        raise TypeError(
            "UMI rollout expects the environment observation to be a mapping of named UMI keys "
            "(camera, qysea_camera, depth, depth_cam0, affordance_final, status). The Unity gym "
            "env returns a list when allow_multiple_obs=True; set env_config.obs_key_map to map "
            "each UMI key to its Unity observation index, or wrap the env so it emits a dict. "
            f"Got observation of type {type(obs).__name__}."
        )

    def _reset_env(self) -> tuple[Any, dict[str, Any]]:
        result = self.env.reset()
        if isinstance(result, tuple) and len(result) == 2:
            return result
        return result, {}

    def _step_env(self, action) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        result = self.env.step(action)
        if isinstance(result, tuple) and len(result) == 5:
            return result
        if isinstance(result, tuple) and len(result) == 4:
            obs, reward, done, info = result
            return obs, reward, done, False, info
        raise TypeError("env.step(action) must return Gymnasium 5-tuple or Gym 4-tuple")