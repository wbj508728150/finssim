from __future__ import annotations

from typing import Any

import numpy as np
import zmq


class PolicyClient:
    """Thin ZMQ REQ client for detached diffusion-policy inference servers."""

    def __init__(self, host: str = "localhost", port: int = 8766, timeout: int = 5000):
        self.host = host
        self.port = port
        self.timeout = timeout

        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.REQ)
        self.socket.setsockopt(zmq.RCVTIMEO, timeout)
        self.socket.setsockopt(zmq.SNDTIMEO, timeout)
        self.socket.setsockopt(zmq.LINGER, 0)
        self.socket.connect(f"tcp://{host}:{port}")

    def predict_action(self, obs_dict: dict[str, np.ndarray]) -> np.ndarray:
        self.socket.send_pyobj(obs_dict)
        response: Any = self.socket.recv_pyobj()

        if isinstance(response, str):
            raise RuntimeError(f"Policy server returned error string: {response}")
        if not isinstance(response, np.ndarray):
            raise TypeError(f"Expected numpy.ndarray action, got {type(response)}")
        return response

    def close(self) -> None:
        self.socket.close()
        self.context.term()

    def __enter__(self) -> "PolicyClient":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
