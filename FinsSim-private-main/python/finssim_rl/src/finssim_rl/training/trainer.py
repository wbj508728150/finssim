"""
训练工具函数
"""
import os
import shutil
from pathlib import Path
from typing import Optional

from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback, CallbackList
from stable_baselines3.common.vec_env import VecEnv

from finssim_rl.training.args import Args
from finssim_rl.training.config import BaseConfig


def find_latest_checkpoint(model_save_path: str) -> Optional[str]:
    """
    找到最新的检查点文件
    
    Args:
        model_save_path: 模型保存路径
    
    Returns:
        最新的检查点路径，如果没有则返回 None
    """
    model_save_path_obj = Path(model_save_path)
    if not model_save_path_obj.exists():
        return None

    # 查找所有 .zip 文件
    checkpoint_files = sorted(model_save_path_obj.glob("*_underwater_model_*.zip"))

    if checkpoint_files:
        return str(checkpoint_files[-1])

    return None


def setup_directories(args: Args) -> None:
    """
    设置日志和检查点目录
    
    Args:
        args: 命令行参数
    """
    if not args.checkpoint_dir or not args.log_dir:
        raise ValueError("checkpoint_dir and log_dir must not be None")
    
    model_dir_exists = os.path.exists(args.checkpoint_dir)
    log_dir_exists = os.path.exists(args.log_dir)

    if (model_dir_exists or log_dir_exists) and not args.resume and not args.overwrite:
        raise RuntimeError(
            f"Error: Experiment '{args.exp_name}' already exists!\n"
            f"Please use one of the following options:\n"
            f"  1. --resume: Resume training from checkpoint\n"
            f"  2. --overwrite: Overwrite existing files\n"
            f"  3. Use a different --exp-name"
        )

    if (model_dir_exists or log_dir_exists) and args.overwrite and not args.resume:
        print(f"Warning: Overwriting existing experiment '{args.exp_name}'")
        if model_dir_exists:
            shutil.rmtree(args.checkpoint_dir)
        if log_dir_exists:
            shutil.rmtree(args.log_dir)

    os.makedirs(args.log_dir, exist_ok=True)
    os.makedirs(args.checkpoint_dir, exist_ok=True)


def make_callbacks(
    env: VecEnv,
    args: Args,
    config: BaseConfig,
) -> CallbackList:
    """
    创建训练回调函数列表
    
    Args:
        env: 向量化环境
        args: 命令行参数
        config: 配置对象
    
    Returns:
        回调函数列表
    """
    if not args.checkpoint_dir or not args.log_dir:
        raise ValueError("checkpoint_dir and log_dir must not be None")
    
    training_config = config.training_config
    num_envs = config.env_config.num_envs
    
    # CheckpointCallback：定期保存模型
    checkpoint_callback = CheckpointCallback(
        save_freq=max(int(training_config.checkpoint_freq / num_envs), 1),
        save_path=args.checkpoint_dir,
        name_prefix=f"{config.model_type.lower()}_underwater_model",
    )

    # EvalCallback：自动保存最佳模型
    eval_callback = EvalCallback(
        env,
        best_model_save_path=args.checkpoint_dir,
        log_path=args.log_dir,
        eval_freq=max(int(training_config.eval_freq / num_envs), 1),
        deterministic=True,
        render=False,
    )
    
    return CallbackList([checkpoint_callback, eval_callback])


def create_model(
    env: VecEnv,
    config: BaseConfig,
    args: Args,
    load_checkpoint: Optional[str] = None,
):
    """
    创建强化学习模型
    
    Args:
        env: 向量化环境
        config: 配置对象
        args: 命令行参数
        load_checkpoint: 要加载的检查点路径
    
    Returns:
        训练好的模型对象
    """
    # 委托给配置对象创建模型（工厂方法由各模型配置实现）
    return config.create_model(env, args, load_checkpoint)


def find_model_for_eval(
    checkpoint_dir: str,
    model_type: str = "best",
) -> Optional[str]:
    """
    查找用于评估的模型文件
    
    Args:
        checkpoint_dir: 检查点目录
        model_type: 模型类型，可选值：
            - 'best': best_model.zip（评估时的最佳模型）
            - 'latest': 最新的检查点
            - 'final': final_model.zip（训练完成后保存的最终模型）
    
    Returns:
        模型路径，如果没有找到则返回 None
    """
    checkpoint_dir_path = Path(checkpoint_dir)
    
    if not checkpoint_dir_path.exists():
        return None
    
    if model_type == "best":
        best_model_path = checkpoint_dir_path / "best_model.zip"
        if best_model_path.exists():
            return str(best_model_path)
    
    elif model_type == "final":
        final_model_path = checkpoint_dir_path / "final_model.zip"
        if final_model_path.exists():
            return str(final_model_path)
    
    elif model_type == "latest":
        checkpoint_files = sorted(checkpoint_dir_path.glob("*_underwater_model_*.zip"))
        if checkpoint_files:
            return str(checkpoint_files[-1])
    
    # 如果指定类型没有找到，尝试其他类型（降级）
    fallback_order = {
        "best": ["final", "latest"],
        "final": ["best", "latest"],
        "latest": ["best", "final"],
    }
    
    for fallback_type in fallback_order.get(model_type, []):
        model_path = find_model_for_eval(checkpoint_dir, fallback_type)
        if model_path:
            print(f"Warning: {model_type} model not found, using {fallback_type} instead")
            return model_path
    
    return None


def load_model_for_eval(
    model_path: str,
    config,
    device: str = "auto",
):
    """
    加载用于评估的模型
    
    Args:
        model_path: 模型文件路径
        config: 配置对象
        device: 计算设备
    
    Returns:
        加载的模型对象
    """
    return config.load_model_for_eval(model_path, device=device)
