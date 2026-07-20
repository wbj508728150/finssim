import torch

from finssim_rl.models.pid_controller import PIDController


def test_pid_controller_partial_reset_only_clears_done_slots() -> None:
    controller = PIDController(device="cpu", use_thrust_allocator=False)

    error = torch.tensor(
        [
            [1.0, -0.5, 0.25, 0.0],
            [0.5, 0.25, -0.75, 0.0],
            [-0.25, 0.75, 0.5, 0.0],
        ],
        dtype=torch.float32,
    )
    pid_params = torch.ones((3, PIDController.PARAM_DIM), dtype=torch.float32)

    controller(error, pid_params, return_thrust=False)

    integral_before = controller.integral_state.clone()
    prev_before = controller.prev_error_state.clone()
    derivative_before = controller.derivative_filter_state.clone()

    controller.reset(torch.tensor([False, True, False]))

    assert torch.allclose(controller.integral_state[:, 1], torch.zeros_like(controller.integral_state[:, 1]))
    assert torch.allclose(controller.prev_error_state[:, 1], torch.zeros_like(controller.prev_error_state[:, 1]))
    assert torch.allclose(
        controller.derivative_filter_state[:, 1],
        torch.zeros_like(controller.derivative_filter_state[:, 1]),
    )

    assert torch.allclose(controller.integral_state[:, 0], integral_before[:, 0])
    assert torch.allclose(controller.integral_state[:, 2], integral_before[:, 2])
    assert torch.allclose(controller.prev_error_state[:, 0], prev_before[:, 0])
    assert torch.allclose(controller.prev_error_state[:, 2], prev_before[:, 2])
    assert torch.allclose(controller.derivative_filter_state[:, 0], derivative_before[:, 0])
    assert torch.allclose(controller.derivative_filter_state[:, 2], derivative_before[:, 2])
