"""
Checkpoint management for saving and loading model states.
"""

import os
import torch
from pathlib import Path
from dataclasses import dataclass


@dataclass
class CheckpointConfig:
    """Configuration for checkpointing."""
    checkpoint_dir: str = "checkpoints"
    save_freq: int = 10  # Save every N environment steps


class CheckpointManager:
    """Manages saving and loading of model checkpoints.

    Handles:
    - Creating checkpoint directories
    - Saving model state, optimizer state, and training progress
    - Loading from checkpoint for resuming training
    """

    def __init__(self, config: CheckpointConfig):
        self.config = config
        self.checkpoint_dir = Path(config.checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def save(self, path: str, algorithm, training_state: dict):
        """Save checkpoint.

        Args:
            path: Full path to save checkpoint
            algorithm: Algorithm instance with save() method
            training_state: Dict with training progress info (step, etc.)
        """
        algorithm.save(path)
        # Also save training state alongside
        state_path = path.replace(".pt", "_training_state.pt")
        torch.save(training_state, state_path)

    def load(self, path: str, algorithm):
        """Load checkpoint.

        Args:
            path: Full path to checkpoint
            algorithm: Algorithm instance with load() method

        Returns:
            training_state: Dict with training progress info, or empty dict
        """
        algorithm.load(path)
        state_path = path.replace(".pt", "_training_state.pt")
        if os.path.exists(state_path):
            return torch.load(state_path)
        return {}

    def get_latest(self, run_name: str):
        """Get the latest checkpoint path for a run.

        Args:
            run_name: Name of the run

        Returns:
            Path to latest checkpoint or None
        """
        run_dir = self.checkpoint_dir / run_name
        if not run_dir.exists():
            return None
        checkpoints = [
            path
            for path in run_dir.glob("step_*.pt")
            if not path.name.endswith("_training_state.pt")
        ]
        if not checkpoints:
            return None
        return max(checkpoints, key=lambda p: int(p.stem.split("_")[1]))

    def save_interval(self, run_name: str, iteration: int, algorithm, training_state: dict):
        """Save checkpoint for the current interval crossing.

        Args:
            run_name: Name of the run
            iteration: Current environment step
            algorithm: Algorithm instance
            training_state: Training progress dict
        """
        run_dir = self.checkpoint_dir / run_name
        run_dir.mkdir(parents=True, exist_ok=True)
        path = run_dir / f"step_{iteration}.pt"
        self.save(str(path), algorithm, training_state)
        return str(path)

    def save_named(self, run_name: str, checkpoint_name: str, algorithm, training_state: dict):
        """Save a named checkpoint such as ``best.pt`` or ``final.pt``.

        Args:
            run_name: Name of the run
            checkpoint_name: Checkpoint stem or filename
            algorithm: Algorithm instance
            training_state: Training progress dict
        """
        run_dir = self.checkpoint_dir / run_name
        run_dir.mkdir(parents=True, exist_ok=True)

        filename = checkpoint_name if checkpoint_name.endswith(".pt") else f"{checkpoint_name}.pt"
        path = run_dir / filename
        self.save(str(path), algorithm, training_state)
        return str(path)

    def exists(self, run_name: str) -> bool:
        """Check if any checkpoint exists for a run."""
        run_dir = self.checkpoint_dir / run_name
        return run_dir.exists() and any(run_dir.glob("step_*.pt"))
