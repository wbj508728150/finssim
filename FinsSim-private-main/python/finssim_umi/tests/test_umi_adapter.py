from __future__ import annotations

import numpy as np

from finssim_umi.action_mapping import UmiActionMapper
from finssim_umi.observation_adapter import UMI_OBS_SHAPES, UmiObservationAdapter
from finssim_umi.rollout import UmiRolloutRunner
from finssim_umi.training.args import RolloutArgs
from finssim_umi.training.config import get_config, merge_args_with_config


def test_observation_adapter_builds_umi_policy_shapes():
    adapter = UmiObservationAdapter()
    obs = adapter.append(
        {
            "camera": np.ones((480, 640, 3), dtype=np.uint8) * 255,
            "qysea_camera": np.ones((3, 100, 120), dtype=np.float32),
            "status": np.array([1.0, 0.0, -1.0], dtype=np.float32),
        }
    )

    for key, shape in UMI_OBS_SHAPES.items():
        assert obs[key].shape == (2, *shape)
        assert obs[key].dtype == np.float32
    assert obs["camera"].max() == 1.0


def test_action_mapper_outputs_canonical_thrusters():
    mapper = UmiActionMapper(yaw_scale=0.5)
    # UMI 6D action = [strafe, vertical, yaw, forward, gripper_close, gripper_open]
    action = np.array([0.2, 0.4, 0.1, -0.3, 0.0, 1.0], dtype=np.float32)

    thrusters = mapper.movement6_to_thrusters8(action)

    # vertical=0.4 drives all four V_* thrusters (heave); gripper channels dropped.
    assert thrusters.shape == (8,)
    np.testing.assert_allclose(thrusters[:4], [0.4, 0.4, 0.4, 0.4], atol=1e-6)
    # forward=-0.3, strafe=0.2, yaw_cmd=0.5*0.1=0.05
    #   H_LF = f + s - y = -0.15, H_RF = f - s + y = -0.45
    #   H_RB = f + s + y = -0.05, H_LB = f - s - y = -0.55
    np.testing.assert_allclose(thrusters[4:], [-0.15, -0.45, -0.05, -0.55], atol=1e-6)


def test_action_mapper_selects_horizon_and_output_mode():
    mapper = UmiActionMapper()
    actions = np.zeros((16, 6), dtype=np.float32)

    selected = mapper.select_executable_actions(actions, steps_per_inference=8)

    assert selected.shape == (8, 8)


def test_training_config_merges_cli_overrides():
    config = get_config("umi_underwater")
    args = RolloutArgs(
        env_path="/tmp/unity.x86_64",
        env_base_port=6000,
        policy_host="127.0.0.1",
        policy_port=9999,
        steps_per_inference=4,
        max_steps=12,
        show_graphics=True,
    )

    merged = merge_args_with_config(args, config)

    assert merged.env_config.env_path == "/tmp/unity.x86_64"
    assert merged.env_config.env_base_port == 6000
    assert merged.env_config.no_graphics is False
    assert merged.policy_config.host == "127.0.0.1"
    assert merged.policy_config.port == 9999
    assert merged.policy_config.steps_per_inference == 4
    assert merged.max_steps == 12


def test_rollout_runner_steps_fake_env_with_mapped_actions():
    class FakePolicyClient:
        def __init__(self):
            self.calls = 0
            self.closed = False

        def predict_action(self, _obs):
            self.calls += 1
            actions = np.zeros((16, 6), dtype=np.float32)
            actions[:, 1] = 0.25
            return actions

        def close(self):
            self.closed = True

    class FakeEnv:
        def __init__(self):
            self.actions = []

        def reset(self):
            return {"status": np.zeros(3, dtype=np.float32)}, {}

        def step(self, action):
            self.actions.append(np.asarray(action))
            done = len(self.actions) >= 3
            return {"status": np.zeros(3, dtype=np.float32)}, 0.0, done, False, {}

    config = get_config("umi_underwater")
    config.policy_config.steps_per_inference = 2
    config.max_steps = 3
    env = FakeEnv()
    policy = FakePolicyClient()

    steps = UmiRolloutRunner(config, env=env, policy_client=policy).run()

    assert steps == 3
    assert policy.calls == 2
    assert len(env.actions) == 3
    assert env.actions[0].shape == (8,)
