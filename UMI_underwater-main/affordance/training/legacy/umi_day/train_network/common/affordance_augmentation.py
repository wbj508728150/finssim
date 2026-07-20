"""
Torch-only synchronized augmentation for affordance training.

This module supports both the legacy flat schema:
    augmentation.random_rotation, augmentation.random_crop, ...
and the nested schema currently used by configs:
    augmentation.geometric.*, augmentation.photometric.*, augmentation.depth.*
"""

import torch
import torch.nn as nn

try:
    import torchvision.transforms.functional as TF

    TORCHVISION_AVAILABLE = True
except ImportError:
    TORCHVISION_AVAILABLE = False


def _to_bool(value, default=False):
    if value is None:
        return default
    return bool(value)


def _to_float(value, default):
    if value is None:
        return float(default)
    return float(value)


class SynchronizedAugmentation(nn.Module):
    """Synchronized augmentation for model inputs and supervision targets."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg or {}
        self.enabled = _to_bool(self.cfg.get("use_augmentation", True), True)

        aug_cfg = self.cfg.get("augmentation", {})
        geometric = aug_cfg.get("geometric", aug_cfg)
        photometric = aug_cfg.get("photometric", {})
        color_jitter = photometric.get("color_jitter", {})
        depth_cfg = aug_cfg.get("depth", {})
        target_smoothing = self.cfg.get("target_smoothing", {})

        # Geometric transforms.
        self.random_90 = _to_bool(
            geometric.get("random_90_rotation", aug_cfg.get("random_rotation", False))
        )
        self.continuous_rotation = _to_bool(
            geometric.get("continuous_rotation", aug_cfg.get("random_rotation", False))
        )
        self.rotation_degrees = tuple(geometric.get("rotation_degrees", (-15, 15)))

        self.hflip_prob = 0.5 if _to_bool(
            geometric.get("random_horizontal_flip", aug_cfg.get("random_horizontal_flip", False))
        ) else 0.0
        self.vflip_prob = 0.5 if _to_bool(
            geometric.get("random_vertical_flip", aug_cfg.get("random_vertical_flip", False))
        ) else 0.0
        self.crop_prob = 0.5 if _to_bool(
            geometric.get("random_crop", aug_cfg.get("random_crop", False))
        ) else 0.0
        self.crop_scale = tuple(geometric.get("crop_scale", (0.8, 1.0)))
        self.crop_ratio = tuple(geometric.get("crop_ratio", (0.9, 1.1)))

        # RGB color jitter (no-op for depth-only inputs).
        color_enabled = _to_bool(
            color_jitter.get("enabled", aug_cfg.get("color_jitter", False))
        )
        self.color_jitter_prob = _to_float(
            color_jitter.get("prob", 0.3 if color_enabled else 0.0),
            0.0,
        ) if color_enabled else 0.0
        self.brightness = _to_float(color_jitter.get("brightness", aug_cfg.get("brightness", 0.4)), 0.4)
        self.contrast = _to_float(color_jitter.get("contrast", aug_cfg.get("contrast", 0.4)), 0.4)
        self.saturation = _to_float(color_jitter.get("saturation", aug_cfg.get("saturation", 0.4)), 0.4)
        self.hue = _to_float(color_jitter.get("hue", aug_cfg.get("hue", 0.1)), 0.1)

        # Depth-specific augmentations.
        self.depth_enabled = _to_bool(depth_cfg.get("enabled", False), False)
        scale_cfg = depth_cfg.get("scale", {})
        self.depth_scale_prob = _to_float(scale_cfg.get("prob", 0.0), 0.0) if _to_bool(scale_cfg.get("enabled", False), False) else 0.0
        self.depth_scale_range = tuple(scale_cfg.get("range", (1.0, 1.0)))

        noise_cfg = depth_cfg.get("noise", {})
        self.depth_noise_prob = _to_float(noise_cfg.get("prob", 0.0), 0.0) if _to_bool(noise_cfg.get("enabled", False), False) else 0.0
        self.depth_noise_std = tuple(noise_cfg.get("std", (0.0, 0.0)))

        dropout_cfg = depth_cfg.get("dropout", {})
        self.depth_dropout_prob = _to_float(dropout_cfg.get("prob", 0.0), 0.0) if _to_bool(dropout_cfg.get("enabled", False), False) else 0.0
        self.depth_dropout_ratio = _to_float(dropout_cfg.get("ratio", 0.0), 0.0)
        self.depth_dropout_fill = _to_float(dropout_cfg.get("fill", 0.0), 0.0)

        blur_cfg = depth_cfg.get("blur", {})
        self.depth_blur_prob = _to_float(blur_cfg.get("prob", 0.0), 0.0) if _to_bool(blur_cfg.get("enabled", False), False) else 0.0
        self.depth_blur_kernel = int(blur_cfg.get("kernel_size", 5))
        if self.depth_blur_kernel % 2 == 0:
            self.depth_blur_kernel += 1
        self.depth_blur_strength = tuple(blur_cfg.get("strength", (0.0, 0.0)))

        # Optional target smoothing for sparse labels.
        self.target_smoothing_enabled = _to_bool(target_smoothing.get("enabled", False), False)
        self.target_smoothing_sigma = _to_float(target_smoothing.get("sigma", 1.5), 1.5)
        self.target_smoothing_kernel = int(target_smoothing.get("kernel_size", 9))
        if self.target_smoothing_kernel % 2 == 0:
            self.target_smoothing_kernel += 1

    def _apply_rgb_jitter(self, input_tensor: torch.Tensor) -> torch.Tensor:
        if self.color_jitter_prob <= 0:
            return input_tensor
        if torch.rand(1).item() >= self.color_jitter_prob:
            return input_tensor
        if input_tensor.shape[0] < 6:
            return input_tensor

        input_max = input_tensor.max()
        scale_factor = 255.0 if input_max > 1.0 else 1.0
        brightness_factor = torch.empty(1).uniform_(
            max(0.0, 1.0 - self.brightness), 1.0 + self.brightness
        ).item()
        contrast_factor = torch.empty(1).uniform_(
            max(0.0, 1.0 - self.contrast), 1.0 + self.contrast
        ).item()
        saturation_factor = torch.empty(1).uniform_(
            max(0.0, 1.0 - self.saturation), 1.0 + self.saturation
        ).item()
        hue_factor = torch.empty(1).uniform_(-self.hue, self.hue).item()

        input_tensor[:3] = TF.adjust_brightness(input_tensor[:3] / scale_factor, brightness_factor) * scale_factor
        input_tensor[:3] = TF.adjust_contrast(input_tensor[:3] / scale_factor, contrast_factor) * scale_factor
        input_tensor[:3] = TF.adjust_saturation(input_tensor[:3] / scale_factor, saturation_factor) * scale_factor
        input_tensor[:3] = TF.adjust_hue(input_tensor[:3] / scale_factor, hue_factor) * scale_factor
        input_tensor[3:6] = TF.adjust_brightness(input_tensor[3:6] / scale_factor, brightness_factor) * scale_factor
        input_tensor[3:6] = TF.adjust_contrast(input_tensor[3:6] / scale_factor, contrast_factor) * scale_factor
        input_tensor[3:6] = TF.adjust_saturation(input_tensor[3:6] / scale_factor, saturation_factor) * scale_factor
        input_tensor[3:6] = TF.adjust_hue(input_tensor[3:6] / scale_factor, hue_factor) * scale_factor
        input_tensor[:6] = torch.clamp(input_tensor[:6], 0.0, scale_factor)
        return input_tensor

    def _apply_depth_aug(self, input_tensor: torch.Tensor) -> torch.Tensor:
        if not self.depth_enabled:
            return input_tensor
        if input_tensor.shape[0] < 2:
            return input_tensor

        depth_channels = input_tensor[:2]

        if self.depth_scale_prob > 0 and torch.rand(1).item() < self.depth_scale_prob:
            scale = torch.empty(1).uniform_(self.depth_scale_range[0], self.depth_scale_range[1]).item()
            depth_channels = depth_channels * scale

        if self.depth_noise_prob > 0 and torch.rand(1).item() < self.depth_noise_prob:
            std = torch.empty(1).uniform_(self.depth_noise_std[0], self.depth_noise_std[1]).item()
            if std > 0:
                depth_channels = depth_channels + torch.randn_like(depth_channels) * std

        if self.depth_dropout_prob > 0 and torch.rand(1).item() < self.depth_dropout_prob:
            if self.depth_dropout_ratio > 0:
                dropout_mask = torch.rand_like(depth_channels[:1]) < self.depth_dropout_ratio
                depth_channels = torch.where(
                    dropout_mask.expand_as(depth_channels),
                    torch.full_like(depth_channels, self.depth_dropout_fill),
                    depth_channels,
                )

        if self.depth_blur_prob > 0 and torch.rand(1).item() < self.depth_blur_prob:
            sigma = torch.empty(1).uniform_(self.depth_blur_strength[0], self.depth_blur_strength[1]).item()
            if sigma > 0:
                depth_channels = TF.gaussian_blur(
                    depth_channels,
                    kernel_size=[self.depth_blur_kernel, self.depth_blur_kernel],
                    sigma=[sigma, sigma],
                )

        input_tensor[:2] = depth_channels
        return input_tensor

    def _maybe_smooth_targets(self, target_tensor: torch.Tensor) -> torch.Tensor:
        if not self.target_smoothing_enabled:
            return target_tensor
        smoothed = TF.gaussian_blur(
            target_tensor,
            kernel_size=[self.target_smoothing_kernel, self.target_smoothing_kernel],
            sigma=[self.target_smoothing_sigma, self.target_smoothing_sigma],
        )
        return torch.clamp(smoothed, 0.0, 1.0)

    def forward(self, inputs, targets):
        """Apply synchronized augmentation to batched tensors."""
        if not self.training or not TORCHVISION_AVAILABLE or not self.enabled:
            return inputs, targets

        batch_size = inputs.shape[0]
        for i in range(batch_size):
            current_input = inputs[i]
            current_target = targets[i]

            # Geometric transforms (synchronized).
            if self.hflip_prob > 0 and torch.rand(1).item() < self.hflip_prob:
                current_input = TF.hflip(current_input)
                current_target = TF.hflip(current_target)

            if self.vflip_prob > 0 and torch.rand(1).item() < self.vflip_prob:
                current_input = TF.vflip(current_input)
                current_target = TF.vflip(current_target)

            if self.random_90 and torch.rand(1).item() < 0.5:
                k = int(torch.randint(0, 4, (1,)).item())
                current_input = torch.rot90(current_input, k=k, dims=[1, 2])
                current_target = torch.rot90(current_target, k=k, dims=[1, 2])

            if self.continuous_rotation and torch.rand(1).item() < 0.5:
                angle = torch.empty(1).uniform_(self.rotation_degrees[0], self.rotation_degrees[1]).item()
                current_input = TF.rotate(
                    current_input,
                    angle,
                    interpolation=TF.InterpolationMode.BILINEAR,
                    fill=0,
                )
                current_target = TF.rotate(
                    current_target,
                    angle,
                    interpolation=TF.InterpolationMode.NEAREST,
                    fill=0,
                )

            if self.crop_prob > 0 and torch.rand(1).item() < self.crop_prob:
                _, h, w = current_input.shape
                scale = torch.empty(1).uniform_(self.crop_scale[0], self.crop_scale[1]).item()
                ratio = torch.empty(1).uniform_(self.crop_ratio[0], self.crop_ratio[1]).item()
                crop_h = int(max(h * 0.7, min(h, h * scale)))
                crop_w = int(max(w * 0.7, min(w, w * scale * ratio)))
                top = int(torch.randint(0, max(1, h - crop_h + 1), (1,)).item())
                left = int(torch.randint(0, max(1, w - crop_w + 1), (1,)).item())

                current_input = TF.crop(current_input, top, left, crop_h, crop_w)
                current_target = TF.crop(current_target, top, left, crop_h, crop_w)
                current_input = TF.resize(
                    current_input,
                    [h, w],
                    interpolation=TF.InterpolationMode.BILINEAR,
                    antialias=True,
                )
                current_target = TF.resize(
                    current_target,
                    [h, w],
                    interpolation=TF.InterpolationMode.NEAREST,
                )

            # Input-only transforms.
            current_input = self._apply_rgb_jitter(current_input)
            current_input = self._apply_depth_aug(current_input)

            # Optional target smoothing for sparse keypoints.
            current_target = self._maybe_smooth_targets(current_target)

            inputs[i] = current_input
            targets[i] = current_target

        return inputs, targets


class AugmentationConfig:
    """Helper defaults for augmentation config snippets."""

    @staticmethod
    def default_config():
        return {
            "use_augmentation": True,
            "augmentation": {
                "geometric": {
                    "random_90_rotation": True,
                    "continuous_rotation": True,
                    "rotation_degrees": (-15, 15),
                    "random_horizontal_flip": True,
                    "random_vertical_flip": False,
                    "random_crop": True,
                    "crop_scale": (0.8, 1.0),
                    "crop_ratio": (0.9, 1.1),
                },
                "depth": {
                    "enabled": True,
                    "scale": {"enabled": True, "prob": 0.5, "range": (0.9, 1.1)},
                    "noise": {"enabled": True, "prob": 0.3, "std": (0.0, 0.01)},
                    "dropout": {"enabled": True, "prob": 0.3, "ratio": 0.01, "fill": 0.0},
                    "blur": {"enabled": True, "prob": 0.2, "kernel_size": 5, "strength": (0.0, 0.1)},
                },
            },
        }

    @staticmethod
    def no_augmentation_config():
        return {
            "use_augmentation": False,
            "augmentation": {
                "geometric": {
                    "random_90_rotation": False,
                    "continuous_rotation": False,
                    "random_horizontal_flip": False,
                    "random_vertical_flip": False,
                    "random_crop": False,
                },
                "depth": {"enabled": False},
            },
        }
