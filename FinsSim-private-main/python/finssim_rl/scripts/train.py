"""
统一的训练脚本

使用方式:
    python -m scripts.train --config=ppo_chase --exp-name ppo_test --overwrite
    python -m scripts.train --config=sac_default --exp-name sac_test --resume
    python -m scripts.train --config=sac_aggressive --num-envs 64
"""

import signal
import sys
import tyro
import dataclasses
from pathlib import Path
from stable_baselines3.common.vec_env import SubprocVecEnv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from finssim_rl.training.args import TrainArgs
from finssim_rl.training.config import get_config, list_configs, merge_args_with_config
from finssim_rl.models import make_unity_env
from finssim_rl.training.trainer import (
    find_latest_checkpoint,
    setup_directories,
    make_callbacks,
    create_model,
)
from finssim_rl.training.artifacts import resolve_training_output_paths


def resolve_output_paths(args: TrainArgs) -> Path:
    """Resolve standard artifact paths for standalone or FinsSim-managed runs."""
    return resolve_training_output_paths(args, backend="rl")


def main(args: TrainArgs) -> None:
    """
    主训练函数
    
    Args:
        args: 命令行参数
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
        args.exp_name = args.config
        
    # 生成最终配置：命令行参数只用于覆盖 config，后续统一读取 config。
    env_config = merge_args_with_config(args, config.env_config)
    config = dataclasses.replace(config, env_config=env_config)

    if not config.env_config.env_path: # 两处都没有指定env_path
        print("Error: No Unity environment path specified!")
        print("Please provide the path using --env-path or specify it in the config.")
        return

    # Resolve logs/checkpoints/TensorBoard after exp_name and FinsSim output_dir are known.
    resolve_output_paths(args)
    
    # 设置目录
    setup_directories(args)
    
    # 创建并行环境
    print(f"Creating {config.env_config.num_envs} parallel environments...")
    env = SubprocVecEnv(
        [
            make_unity_env(
                config.env_config.env_path,
                i,
                config.env_config,
            )
            for i in range(config.env_config.num_envs)
        ]
    )
    
    # 打印信息
    print(f"\n{'='*60}")
    print(f"Configuration: {config.name}")
    print(f"Model Type: {config.model_type}")
    print(f"Experiment Name: {args.exp_name}")
    print(f"Observation Space: {env.observation_space}")
    print(f"Action Space: {env.action_space}")
    print(f"Number of Parallel Envs: {config.env_config.num_envs}")
    print(f"Unity Graphics: {'shown' if not config.env_config.no_graphics else 'hidden'}")
    print(f"Log Directory: {args.log_dir}")
    print(f"Checkpoint Directory: {args.checkpoint_dir}")
    print(f"TensorBoard Directory: {args.tensorboard_dir}")
    if args.resolved_config:
        print(f"Resolved FinsSim Config: {args.resolved_config}")
    print(f"Device: {args.device}")
    print(f"{'='*60}\n")
    
    # 创建回调函数
    callback_list = make_callbacks(env, args, config)
    
    # 创建或加载模型
    checkpoint_path = None
    if args.resume:
        checkpoint_path = find_latest_checkpoint(args.checkpoint_dir)
        if checkpoint_path:
            print(f"Resuming from checkpoint: {checkpoint_path}")
    
    model = create_model(
        env=env,
        config=config,
        args=args,
        load_checkpoint=checkpoint_path,
    )

    # 注册信号处理和清理函数
    def cleanup_and_exit(_signum, _frame):
        print("\n\nReceived interrupt signal! Cleaning up...")
        print("Closing Unity environments...")
        env.close()
        sys.exit(0)

    signal.signal(signal.SIGINT, cleanup_and_exit)
    signal.signal(signal.SIGTERM, cleanup_and_exit)

    # 开始训练
    print(f"Starting training...")
    try:
        model.learn(
            total_timesteps=config.training_config.total_timesteps,
            callback=callback_list,
            progress_bar=True,
            reset_num_timesteps=False if args.resume else True,
            tb_log_name=args.exp_name,
        )
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user! Cleaning up...")
    finally:
        # 确保环境被关闭
        print("Closing Unity environments...")
        env.close()
    
    # 保存最终模型
    final_model_path = str(Path(args.checkpoint_dir) / "final_model.zip")
    print(f"\nTraining complete! Saving final model to {final_model_path}")
    model.save(final_model_path)
    
    print(f"Experiment '{args.exp_name}' finished successfully!")


if __name__ == '__main__':
    args = tyro.cli(TrainArgs)
    if args.debug:
        import debugpy

        debugpy.listen(("0.0.0.0", 10092))
        print("🔍 Waiting for debugger attach on port 10092... Please attach your VS Code debugger.")
        debugpy.wait_for_client()
    main(args)

"""
使用说明：
1. 注意开代理，因为unity ml-agents通信的时候不知道为什么就会从google下载一个proto相关的通信协议
2. 小心端口冲突。有时候运行训练脚本发现环境创建失败无法连接，则需要查看是否还有别人在运行的训练脚本，需要在命令行中指定一下`--port_offset`。因为`--num-cpu`比较多的话，对端口占用还是比较大的
3. 训练中断（Ctrl+C）后会自动清理启动的 Unity 进程，无需手动清理

"""
