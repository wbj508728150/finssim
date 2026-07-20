## 3Chase1

### 八推单独作用

```bash
# 测试用
export DISPLAY=:0
source /home/fins/UnderwaterSim/Code/UnderwaterMARL/.venv/bin/activate
python scripts/train.py --config chasing_3_chase_1_test --exp-name mappo_test --env_base_port=2422
```

debug

```bash
export DISPLAY=:0
source /home/fins/UnderwaterSim/Code/UnderwaterMARL/.venv/bin/activate
python scripts/train.py --config chasing_3_chase_1_test --exp-name mappo_test --env_base_port=2422 --overwrite --debug

```

```bash
export DISPLAY=:0
source /home/fins/UnderwaterSim/Code/UnderwaterMARL/.venv/bin/activate

# 主机训练 2026.5.28最新
python -m scripts.train --config chasing_3_chase_1_end_to_end --exp-name mappo_end_to_end_new_net --env_base_port=9940
```

### Position Control分层版本

position-control 分层版本（上层输出目标位置，下层输出8推进器）：

```bash
export DISPLAY=:0
source /home/fins/UnderwaterSim/Code/UnderwaterMARL/.venv/bin/activate

# 当前配置默认 sb3 后端，使用 chasing_3_chase_1_config.py 里的默认 checkpoint
python scripts/train.py \
  --config chasing_3_chase_1_position_control \
  --exp-name posctrl_sb3 \
  --env_base_port=9940 \
  --overwrite

# 如需切到 traditional 后端
python scripts/train.py \
  --config chasing_3_chase_1_position_control \
  --exp-name posctrl_traditional \
  --env_base_port=9940 \
  --controller-backend traditional \
  --overwrite

# 使用外部 ControlForPosition SB3 权重
python -m scripts.train \
  --config chasing_3_chase_1_position_control \
  --exp-name posctrl_sb3_new_net \
  --env_base_port=9940 \
  --controller-backend sb3 \
  --sb3-controller-checkpoint /home/fins/UnderwaterSim/Code/RL/checkpoints/ppo_v2_pose/best_model.zip \
  --overwrite

# 训练使用的 2026.5.28最新
python -m scripts.train \
  --config chasing_3_chase_1_position_control \
  --exp-name posctrl_sb3_new_net \
  --env_base_port 1500 \
  --overwrite

# eval 2026.6.5 position-control
uv run finssim-marl eval \
  --config chasing_3_chase_1_position_control \
  --exp-name chasing_position_control \
  --output-dir /home/fins/UnderwaterSim/Code/FinsSim/artifacts/runs/marl/chasing_position_control \
  --env-base-port 9000 \
  --num-envs 1 \
  --num-episodes 10 --show-graphics

# eval 2026.6.5 end-to-end
uv run finssim-marl eval \
  --config chasing_3_chase_1_end_to_end \
  --exp-name chasing_end_to_end \
  --output-dir /home/fins/UnderwaterSim/Code/FinsSim/artifacts/runs/marl/chasing_end_to_end \
  --env-base-port 3000 \
  --num-envs 1 \
  --num-episodes 10 --show-graphics

# 2026.6.8 eval
uv run finssim-marl eval \
  --config chasing_3_chase_1_traditional_pose_controller \
  --exp-name chasing_traditional_pose_controller_critic_multihead \
  --output-dir /home/fins/UnderwaterSim/Code/FinsSim/artifacts/runs/marl/chasing_traditional_pose_controller_critic_multihead \
  --env-base-port 3000 \
  --num-envs 1 \
  --num-episodes 10 --show-graphics

uv run finssim-marl eval \
  --config chasing_3_chase_1_traditional_pose_controller \
  --exp-name chasing_traditional_pose_controller_critic_flat_state \
  --output-dir /home/fins/UnderwaterSim/Code/FinsSim/artifacts/runs/marl/chasing_traditional_pose_controller_critic_flat_state \
  --env-base-port 3000 \
  --num-envs 1 \
  --num-episodes 10 --show-graphics

# 2026.7.1 eval
uv run finssim-marl eval \
  --config chasing_3_chase_1_traditional_pose_controller \
  --exp-name chasing_traditional_pose_controller_critic_multihead_new_reward \
  --output-dir /home/fins/UnderwaterSim/Code/FinsSim/artifacts/runs/marl/chasing_traditional_pose_controller_critic_multihead_new_reward \
  --env-base-port 3000 \
  --num-envs 1 \
  --num-episodes 10 --show-graphics

uv run finssim-marl eval \
  --config chasing_3_chase_1_traditional_pose_controller \
  --exp-name chasing_traditional_pose_controller_critic_flat_state_new_reward \
  --output-dir /home/fins/UnderwaterSim/Code/FinsSim/artifacts/runs/marl/chasing_traditional_pose_controller_critic_flat_state_new_reward \
  --env-base-port 3000 \
  --num-envs 1 \
  --num-episodes 10 --show-graphics
```

完整说明见：

- `docs/position_control_hierarchical_mappo.md`
- `docs/position_control_training_flow.md`

eval

```bash
source .venv/bin/activate
python -m scripts.eval \
  --config chasing_3_chase_1_position_control \
  --exp-name posctrl_sb3_2 \
  --env_base_port=10040 \
  --num-envs 1 \
  --num-episodes 5 \
  --time-scale 1.0
```

```bash
export DISPLAY=:0
source .venv/bin/activate

python scripts/train.py \
  --config chasing_3_chase_1_position_control \
  --exp-name posctrl_sb3_new \
  --env_base_port 2000 \
  --overwrite
```

debug

```bash
export DISPLAY=:0
source .venv/bin/activate

python scripts/train.py \
  --config chasing_3_chase_1_position_control \
  --exp-name posctrl_sb3_debug \
  --env_base_port 1500 \
  --num-envs=1 \
  --num-eval-envs=1 \
  --overwrite --debug

# smoke test
python scripts/train.py \
  --config chasing_3_chase_1_position_control \
  --exp-name posctrl_sb3_debug \
  --env_base_port 1500 \
  --num-envs=1 \
  --num-eval-envs=1 \
  --overwrite
```

SB3 checkpoint 对应的外部 RL 源码目录在 `Chasing3Chase1PositionControlConfig.sb3_controller_rl_project_src`
里配置，默认是 `/home/fins/UnderwaterSim/Code/RL/src`。运行解释器仍然使用
`/home/fins/UnderwaterSim/Code/UnderwaterMARL/.venv/bin/python`。

SB3 下层控制器默认是冻结的，对应配置项是 `Chasing3Chase1PositionControlConfig.sb3_controller_frozen = True`。

### Prune old checkpoints

```bash
uv run --project python/finssim_marl python python/finssim_marl/scripts/prune_checkpoints.py \
  artifacts/runs/marl \
  --min-step 4000000 \
  --keep-last-n 2

uv run --project python/finssim_marl python python/finssim_marl/scripts/prune_checkpoints.py \
  artifacts/runs/marl \
  --min-step 500000 \
  --keep-last-n 2 \
  --keep-every 100000 \
  --apply
```
