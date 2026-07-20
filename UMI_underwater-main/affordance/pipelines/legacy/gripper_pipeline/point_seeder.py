"""
Point seeding for TAPNet tracking.

Seeds points in the region between gripper fingers based on
indicator position and gripper geometry.
"""

from typing import Tuple, Optional

import numpy as np

from .config import SeedBoxConfig, IndicatorConfig


class PointSeeder:
    """
    Seeds points for TAPNet tracking based on gripper indicator position.

    Uses the indicator mask's Y position to determine gripper openness,
    then seeds points in the region between gripper fingers based on
    known gripper geometry.
    """

    def __init__(
        self,
        seed_box_config: SeedBoxConfig = None,
        indicator_config: IndicatorConfig = None,
    ):
        """
        Initialize the point seeder.

        Args:
            seed_box_config: Configuration for seed box geometry.
            indicator_config: Configuration for indicator calibration.
        """
        self.seed_box = seed_box_config or SeedBoxConfig()
        self.indicator = indicator_config or IndicatorConfig()

    def get_openness_from_indicator(self, indicator_mask: np.ndarray) -> Optional[float]:
        """
        Calculate gripper openness from indicator mask position.

        Uses the TOP of the indicator (minimum Y value) for accurate tracking.

        Args:
            indicator_mask: Binary mask of the indicator piece.

        Returns:
            Openness value (0=closed, 1=open), or None if mask is empty.
        """
        if indicator_mask is None or indicator_mask.sum() == 0:
            return None

        coords = np.argwhere(indicator_mask)
        top_y = coords[:, 0].min()

        openness = (self.indicator.closed_y - top_y) / self.indicator.y_range
        return max(0.0, min(1.0, openness))

    def get_seed_box(
        self,
        indicator_mask: Optional[np.ndarray] = None,
        openness: Optional[float] = None,
    ) -> Tuple[int, int, int, int]:
        """
        Get the seed box based on gripper openness.

        The box width interpolates between closed_width and open_width
        based on the current gripper openness.

        Args:
            indicator_mask: Binary mask of the indicator piece (optional if openness provided).
            openness: Direct openness value 0-1 (optional if indicator_mask provided).

        Returns:
            Bounding box (x_min, y_min, x_max, y_max).
        """
        if openness is None:
            if indicator_mask is not None:
                openness = self.get_openness_from_indicator(indicator_mask)
            
        if openness is None:
            openness = 0.0  # Fallback to closed position

        # Interpolate width based on openness
        current_width = (
            self.seed_box.closed_width +
            openness * (self.seed_box.open_width - self.seed_box.closed_width)
        )

        x_min = int(self.seed_box.center_x - current_width / 2)
        x_max = int(self.seed_box.center_x + current_width / 2)
        y_min = self.seed_box.y_top
        y_max = self.seed_box.y_bottom

        return (x_min, y_min, x_max, y_max)

    def sample_points(
        self,
        indicator_mask: Optional[np.ndarray] = None,
        openness: Optional[float] = None,
        num_points: int = 50,
        seed: int = 0,
    ) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
        """
        Sample points uniformly in the seed box.

        Args:
            indicator_mask: Binary mask of the indicator piece (optional if openness provided).
            openness: Direct openness value 0-1 (optional if indicator_mask provided).
            num_points: Number of points to sample.
            seed: Random seed for reproducibility.

        Returns:
            Tuple of:
                - Points array (N, 2) as (x, y) coordinates.
                - Seed box (x_min, y_min, x_max, y_max).
        """
        box = self.get_seed_box(indicator_mask=indicator_mask, openness=openness)
        x_min, y_min, x_max, y_max = box

        box_width = x_max - x_min
        box_height = y_max - y_min

        if box_width <= 0 or box_height <= 0:
            # Fallback to center point
            center_x = self.seed_box.center_x
            center_y = (self.seed_box.y_top + self.seed_box.y_bottom) // 2
            center = np.array([center_x, center_y], dtype=np.float32)
            return np.array([center], dtype=np.float32), box

        rng = np.random.default_rng(seed)
        xs = rng.uniform(x_min, x_max, size=num_points)
        ys = rng.uniform(y_min, y_max, size=num_points)

        points = np.stack([xs, ys], axis=1).astype(np.float32)
        return points, box

    def get_box_centroid(self, indicator_mask: np.ndarray) -> np.ndarray:
        """
        Get the centroid of the seed box.

        Args:
            indicator_mask: Binary mask of the indicator piece.

        Returns:
            Centroid (x, y) as numpy array.
        """
        box = self.get_seed_box(indicator_mask)
        x_min, y_min, x_max, y_max = box
        center_x = (x_min + x_max) / 2
        center_y = (y_min + y_max) / 2
        return np.array([center_x, center_y], dtype=np.float32)

    def sample_between_grippers(
        self,
        left_mask: np.ndarray,
        right_mask: np.ndarray,
        num_points: int = 50,
        margin: int = 5,
        seed: int = 0,
    ) -> np.ndarray:
        """
        Sample points in the region between gripper fingers.

        Uses farthest point sampling for good spatial coverage.

        Args:
            left_mask: Binary mask for left gripper finger.
            right_mask: Binary mask for right gripper finger.
            num_points: Number of points to sample.
            margin: Pixels to shrink from each finger edge.
            seed: Random seed.

        Returns:
            Points array (N, 2) as (x, y) coordinates.
        """
        between_mask = self._get_between_region(left_mask, right_mask, margin)

        ys, xs = np.where(between_mask > 0)
        if len(xs) == 0:
            return self._fallback_centroid(left_mask, right_mask, num_points)

        pts = np.stack([xs, ys], axis=1).astype(np.float32)
        return self._farthest_point_sample(pts, num_points, seed)

    def _get_between_region(
        self,
        left_mask: np.ndarray,
        right_mask: np.ndarray,
        margin: int,
    ) -> np.ndarray:
        """Create mask for region between gripper fingers."""
        H, W = left_mask.shape
        between_mask = np.zeros((H, W), dtype=np.uint8)

        for y in range(H):
            left_pixels = np.where(left_mask[y, :] > 0)[0]
            right_pixels = np.where(right_mask[y, :] > 0)[0]

            if len(left_pixels) > 0 and len(right_pixels) > 0:
                left_inner = left_pixels[-1] + margin
                right_inner = right_pixels[0] - margin

                if left_inner < right_inner:
                    between_mask[y, left_inner:right_inner] = 1

        return between_mask

    def _farthest_point_sample(
        self,
        pts: np.ndarray,
        num_points: int,
        seed: int,
    ) -> np.ndarray:
        """Sample points using farthest point sampling."""
        rng = np.random.default_rng(seed)
        K = min(num_points, len(pts))

        first = int(rng.integers(0, len(pts)))
        chosen_idx = [first]
        last = pts[first]
        d2 = np.full(len(pts), np.inf, dtype=np.float64)

        for _ in range(1, K):
            diff = pts - last
            d2 = np.minimum(d2, (diff[:, 0] ** 2 + diff[:, 1] ** 2))
            idx = int(np.argmax(d2))
            chosen_idx.append(idx)
            last = pts[idx]

        return pts[chosen_idx]

    def _fallback_centroid(
        self,
        left_mask: np.ndarray,
        right_mask: np.ndarray,
        num_points: int,
    ) -> np.ndarray:
        """Fallback: generate points around midpoint between fingers."""
        left_ys, left_xs = np.where(left_mask > 0)
        right_ys, right_xs = np.where(right_mask > 0)

        if len(left_xs) == 0 or len(right_xs) == 0:
            return np.array([[0, 0]], dtype=np.float32)

        left_centroid = np.array([left_xs.mean(), left_ys.mean()])
        right_centroid = np.array([right_xs.mean(), right_ys.mean()])
        center = (left_centroid + right_centroid) / 2

        rng = np.random.default_rng(0)
        offsets = rng.normal(0, 10, size=(num_points, 2))
        return (center + offsets).astype(np.float32)
