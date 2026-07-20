"""
统一的评估脚本

使用方式:
    python -m scripts.eval --config=sac_default
    python -m scripts.eval --config=sac_default --exp-name my_sac_test --num-episodes 10
    python -m scripts.eval --config=ppo_chase --model-type best
    python -m scripts.eval --config=sac_default --save-video --video-path ./output.mp4
"""

import numpy as np
import signal
import sys
import tyro
import dataclasses
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from finssim_rl.training.eval_args import EvalArgs
from finssim_rl.training.config import get_config, list_configs
from finssim_rl.models import make_unity_env, make_unity_env_for_eval


def evaluate_model(args: EvalArgs) -> None:
    """
    评估模型
    
    Args:
        args: 评估参数
    """
    # 获取配置
    try:
        config = get_config(args.config)
    except ValueError as e:
        print(f"Error: {e}")
        print(f"\nAvailable configs: {', '.join(list_configs())}")
        return
    
    # 如果没有指定 exp_name，使用 config 的名称
    if args.exp_name == "":
        print(f"No exp_name specified, using config name ({args.config}) as exp_name.")
        args.exp_name = args.config

    # 如果在config中指定了unity二进制env_path，则覆盖命令行参数
    if config.env_config.env_path and not args.env_path:
        args.env_path = config.env_config.env_path
    
    if not args.env_path: # 两处都没有指定env_path
        print("Error: No Unity environment path specified!")
        print("Please provide the path using --env-path or specify it in the config.")
        return

    if args.checkpoint_dir is None:
        print("Error: checkpoint_dir is not set.")
        return

    env_config = config.env_config
    if args.port_offset is not None:
        env_config = dataclasses.replace(env_config, port_offset=int(args.port_offset))
    if args.env_base_port is not None:
        env_config = dataclasses.replace(env_config, env_base_port=int(args.env_base_port))
    if args.time_scale is not None:
        env_config = dataclasses.replace(env_config, time_scale=float(args.time_scale))
    config = dataclasses.replace(config, env_config=env_config)
    
    # 查找模型。传统控制器没有可训练权重，不需要checkpoint。
    requires_checkpoint = getattr(config, "requires_checkpoint", True)
    model_path = ""
    if requires_checkpoint:
        from finssim_rl.training.trainer import find_model_for_eval

        print(f"Looking for {args.model_type} model in {args.checkpoint_dir}...")
        found_model_path = find_model_for_eval(args.checkpoint_dir, args.model_type)
        
        if not found_model_path:
            print(f"Error: No model found in {args.checkpoint_dir}")
            print(f"Available model types: best, latest, final")
            return
        
        model_path = found_model_path
        print(f"Found model: {model_path}\n")
    else:
        print("Static controller config: no checkpoint lookup needed.\n")
    
    # 创建环境（评估时使用实时速度）
    eval_port = config.env_config.env_base_port + config.env_config.port_offset
    print(
        f"Creating environment (no_graphics={args.no_graphics}, "
        f"base_port={config.env_config.env_base_port}, worker_id={config.env_config.port_offset}, "
        f"mlagents_port={eval_port})..."
    )
    env = make_unity_env_for_eval(
        args.env_path,
        env_config=config.env_config,
        no_graphics=args.no_graphics,
        time_scale=args.time_scale if args.time_scale is not None else 1.0,
        worker_id=config.env_config.port_offset,
        base_port=config.env_config.env_base_port,
        window_width=args.window_width,
        window_height=args.window_height,
    )
    env = env()
    
    print(f"Observation space: {env.observation_space}")
    print(f"Action space: {env.action_space}")
    print(f"Experiment: {args.exp_name}")
    print(f"Model type: {config.model_type}")
    print(f"Number of episodes: {args.num_episodes}\n")
    if args.output_dir:
        print(f"Output Directory: {args.output_dir}")
    if args.resolved_config:
        print(f"Resolved FinsSim Config: {args.resolved_config}")
    if args.force_zero_thrust:
        print("Force-zero-thrust mode: ON (all actions are set to 0.0 each step)\n")

    # 注册信号处理和清理函数
    def cleanup_and_exit(_signum, _frame):
        print("\n\nReceived interrupt signal! Cleaning up...")
        print("Closing Unity environment...")
        env.close()
        sys.exit(0)

    signal.signal(signal.SIGINT, cleanup_and_exit)
    signal.signal(signal.SIGTERM, cleanup_and_exit)

    # 加载模型
    print(f"Loading model...")
    model = config.load_model_for_eval(model_path, device=args.device)
    
    # 运行评估
    print(f"Starting evaluation ({args.num_episodes} episodes)...\n")
    episode_rewards = []
    episode_steps = []
    
    try:
        for episode in range(args.num_episodes):
            # 处理不同版本 gym 的返回值差异
            reset_result = env.reset()
            obs = reset_result[0] if isinstance(reset_result, tuple) else reset_result
            if hasattr(model, "reset"):
                model.reset()

            episode_reward = 0
            done = False
            step = 0

            while not done:
                # 使用确定性策略进行评估
                action, _states = model.predict(obs, deterministic=True)

                # 基线测试：强制零推力动作
                if args.force_zero_thrust:
                    action = np.zeros_like(action, dtype=np.float32)

                step_result = env.step(action)

                # 处理不同版本的返回值（Gym vs Gymnasium）
                if len(step_result) == 5:
                    obs, reward, terminated, truncated, info = step_result
                    done = terminated or truncated
                else:
                    obs, reward, done, info = step_result

                episode_reward += reward
                step += 1

            episode_rewards.append(episode_reward)
            episode_steps.append(step)
            print(f"Episode {episode + 1:3d}: Reward = {episode_reward:8.2f}, Steps = {step:5d}")

        # 输出统计结果
        print(f"\n{'='*60}")
        print(f"Evaluation Results ({args.num_episodes} episodes)")
        print(f"{'='*60}")
        print(f"Mean Reward:       {np.mean(episode_rewards):8.2f}")
        print(f"Std Reward:        {np.std(episode_rewards):8.2f}")
        print(f"Min Reward:        {np.min(episode_rewards):8.2f}")
        print(f"Max Reward:        {np.max(episode_rewards):8.2f}")
        print(f"Mean Steps:        {np.mean(episode_steps):8.2f}")
        print(f"Total Steps:       {np.sum(episode_steps):8.0f}")
        print(f"{'='*60}\n")
    except KeyboardInterrupt:
        print("\n\nEvaluation interrupted by user!")
    finally:
        print("Closing Unity environment...")
        env.close()

    print("✓ Evaluation completed!")


def main():
    """主函数"""
    args = tyro.cli(EvalArgs)
    evaluate_model(args)


if __name__ == '__main__':
    main()
