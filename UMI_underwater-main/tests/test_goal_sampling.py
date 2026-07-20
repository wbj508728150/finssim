from affordance.training.legacy.umi_day.train_network.dataset.multi_primitive_train_dataset import (
    MultiPrimitiveTrainDataset,
)


def _make_dataset(strategy: str, future_horizon: int = 2000, goal_end_window: int = 50):
    ds = MultiPrimitiveTrainDataset.__new__(MultiPrimitiveTrainDataset)
    ds.goal_sampling_strategy = strategy
    ds.future_horizon_frames = future_horizon
    ds.goal_end_window_frames = goal_end_window
    ds.total_frames = 10_000
    return ds


def test_goal_end_random_uses_last_50_window_before_tail():
    ds = _make_dataset("goal_end_random", future_horizon=2000, goal_end_window=50)
    frame_info = {
        "episode_start": 100,
        "episode_end": 500,
        "global_idx": 200,
    }
    for _ in range(200):
        goal = ds._sample_goal(frame_info)
        assert 450 <= goal < 500


def test_goal_end_random_uses_future_only_within_tail():
    ds = _make_dataset("goal_end_random", future_horizon=2000, goal_end_window=50)
    frame_info = {
        "episode_start": 100,
        "episode_end": 500,
        "global_idx": 490,
    }
    for _ in range(200):
        goal = ds._sample_goal(frame_info)
        assert 490 <= goal < 500


def test_episode_future_uses_future_horizon_frames():
    ds = _make_dataset("episode_future", future_horizon=12, goal_end_window=50)
    frame_info = {
        "episode_start": 100,
        "episode_end": 500,
        "global_idx": 200,
    }
    for _ in range(200):
        goal = ds._sample_goal(frame_info)
        assert 200 <= goal < 212
