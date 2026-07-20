"""
Abstract base class for inference servers.

Defines the common interface and patterns for all model inference servers
in the gripper segmentation pipeline.
"""

import abc
from typing import Any, Dict, Optional
import torch


class InferenceServer(abc.ABC):
    """
    Abstract base class for inference servers.

    Provides a consistent interface for loading models, running inference,
    and managing GPU resources. Subclasses implement specific model logic.

    Pattern inspired by demo_preprocessing/inference_server.py.
    """

    def __init__(self, device: Optional[str] = None):
        """
        Initialize the inference server.

        Args:
            device: Device to run inference on. If None, auto-detects CUDA.
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._model = None
        self._is_loaded = False

    @property
    def is_loaded(self) -> bool:
        """Check if the model is loaded."""
        return self._is_loaded

    @abc.abstractmethod
    def load(self) -> None:
        """
        Load the model into memory.

        Should set self._model and self._is_loaded = True.
        """
        raise NotImplementedError

    @abc.abstractmethod
    def run(self, *args, **kwargs) -> Any:
        """
        Run inference on the input data.

        Args and return type depend on the specific server implementation.
        """
        raise NotImplementedError

    def unload(self) -> None:
        """
        Unload the model from memory and free GPU resources.
        """
        if self._model is not None:
            del self._model
            self._model = None
        self._is_loaded = False
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def __call__(self, *args, **kwargs) -> Any:
        """
        Run inference, loading the model if necessary.

        This is the main entry point for using the server.
        """
        if not self._is_loaded:
            self.load()
        return self.run(*args, **kwargs)

    def __enter__(self):
        """Context manager entry - load model."""
        self.load()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit - unload model."""
        self.unload()
        return False
