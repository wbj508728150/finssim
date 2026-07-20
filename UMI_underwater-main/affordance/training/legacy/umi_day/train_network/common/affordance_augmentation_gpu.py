"""
GPU-accelerated batch augmentation for affordance training.
All operations happen on GPU in parallel for the entire batch.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class GPUBatchAugmentation(nn.Module):
    """GPU-accelerated batch augmentation - 10-20x faster than CPU version."""
    
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        
        # Store input type for proper channel handling
        self.input_type = cfg.get('input_type', 'rgb')
        
        # Parse augmentation config
        aug_cfg = cfg.get('augmentation', {})
        geom_cfg = aug_cfg.get('geometric', aug_cfg)
        photo_cfg = aug_cfg.get('photometric', {})
        depth_cfg = aug_cfg.get('depth', {})

        # Store probabilities (geometric)
        self.hflip_prob = 0.5 if geom_cfg.get('random_horizontal_flip', False) else 0.0
        self.vflip_prob = 0.5 if geom_cfg.get('random_vertical_flip', False) else 0.0
        self.rotation_90_prob = 0.5 if geom_cfg.get('random_90_rotation', geom_cfg.get('random_rotation', False)) else 0.0
        self.continuous_rotation_prob = 0.5 if geom_cfg.get('continuous_rotation', False) else 0.0
        self.crop_prob = 0.5 if geom_cfg.get('random_crop', False) else 0.0

        # Photometric mode and color jitter config
        if photo_cfg:
            self.photometric_mode = photo_cfg.get('mode', 'none')
            color_jitter_cfg = photo_cfg.get('color_jitter', {})
            underwater_cfg = photo_cfg.get('underwater', {})
            color_jitter_enabled = color_jitter_cfg.get('enabled', False)
            self.color_jitter_prob = color_jitter_cfg.get('prob', 0.8) if color_jitter_enabled else 0.0
            if self.photometric_mode not in ('color_jitter', 'both'):
                self.color_jitter_prob = 0.0
            if color_jitter_enabled:
                self.brightness = color_jitter_cfg.get('brightness', 0.2)
                self.contrast = color_jitter_cfg.get('contrast', 0.2)
                self.saturation = color_jitter_cfg.get('saturation', 0.2)
                self.hue = color_jitter_cfg.get('hue', 0.1)
        else:
            self.photometric_mode = 'color_jitter' if aug_cfg.get('color_jitter', False) else 'none'
            self.color_jitter_prob = 0.8 if aug_cfg.get('color_jitter', False) else 0.0
            if aug_cfg.get('color_jitter', False):
                self.brightness = aug_cfg.get('brightness', 0.2)
                self.contrast = aug_cfg.get('contrast', 0.2)
                self.saturation = aug_cfg.get('saturation', 0.2)
                self.hue = aug_cfg.get('hue', 0.1)

        # Random crop parameters
        if geom_cfg.get('random_crop', False):
            self.crop_scale = geom_cfg.get('crop_scale', (0.8, 1.0))
            self.crop_ratio = geom_cfg.get('crop_ratio', (0.9, 1.1))

        # Continuous rotation parameters
        if geom_cfg.get('continuous_rotation', False):
            self.rotation_degrees = geom_cfg.get('rotation_degrees', (-15, 15))

        # Optical distortion parameters (GPU grid_sample based)
        if geom_cfg.get('optical_distortion', False):
            self.optical_prob = 0.5
            self.distort_limit = geom_cfg.get('distort_limit', 0.3)

        # Underwater photometric augmentation (optional)
        if photo_cfg:
            self.underwater_enabled = underwater_cfg.get('enabled', False)
            self.underwater_prob = underwater_cfg.get('prob', 0.0) if self.underwater_enabled else 0.0
            if self.photometric_mode not in ('underwater', 'both'):
                self.underwater_prob = 0.0
            self.underwater_sync_current_goal = underwater_cfg.get('sync_current_goal', True)

            color_cast_cfg = underwater_cfg.get('color_cast', {})
            self.underwater_color_cast = color_cast_cfg.get('enabled', False)
            self.red_attenuation = color_cast_cfg.get('red_attenuation', (0.1, 0.4))
            self.green_boost = color_cast_cfg.get('green_boost', (0.0, 0.2))
            self.blue_boost = color_cast_cfg.get('blue_boost', (0.1, 0.3))

            haze_cfg = underwater_cfg.get('haze', {})
            self.underwater_haze = haze_cfg.get('enabled', False)
            self.haze_strength = haze_cfg.get('strength', (0.05, 0.35))
            water_color = haze_cfg.get('water_color', (0.02, 0.25, 0.45))
            self.haze_depth_gradient = haze_cfg.get('depth_gradient', True)
            self.register_buffer(
                "water_color",
                torch.tensor(water_color).view(1, 3, 1, 1)
            )

            blur_cfg = underwater_cfg.get('blur', {})
            self.underwater_blur = blur_cfg.get('enabled', False)
            self.blur_strength = blur_cfg.get('strength', (0.0, 0.4))
            self.blur_kernel_size = int(blur_cfg.get('kernel_size', 5))
            if self.blur_kernel_size % 2 == 0:
                self.blur_kernel_size += 1

            noise_cfg = underwater_cfg.get('noise', {})
            self.underwater_noise = noise_cfg.get('enabled', False)
            self.noise_std = noise_cfg.get('std', (0.0, 0.02))

            vignette_cfg = underwater_cfg.get('vignette', {})
            self.underwater_vignette = vignette_cfg.get('enabled', False)
            self.vignette_strength = vignette_cfg.get('strength', (0.0, 0.3))
        else:
            self.underwater_enabled = False
            self.underwater_prob = 0.0
            self.underwater_sync_current_goal = True
            self.underwater_color_cast = False
            self.underwater_haze = False
            self.underwater_blur = False
            self.underwater_noise = False
            self.underwater_vignette = False

        # Depth-specific augmentation (optional)
        self.depth_aug_enabled = bool(depth_cfg.get('enabled', False))
        self.depth_clamp = bool(depth_cfg.get('clamp', True))

        scale_cfg = depth_cfg.get('scale', {})
        self.depth_scale_prob = 0.0
        self.depth_scale_range = (1.0, 1.0)
        if scale_cfg.get('enabled', False):
            self.depth_scale_prob = float(scale_cfg.get('prob', 0.0))
            self.depth_scale_range = tuple(scale_cfg.get('range', (0.95, 1.05)))

        noise_cfg = depth_cfg.get('noise', {})
        self.depth_noise_prob = 0.0
        self.depth_noise_std = (0.0, 0.0)
        if noise_cfg.get('enabled', False):
            self.depth_noise_prob = float(noise_cfg.get('prob', 0.0))
            self.depth_noise_std = tuple(noise_cfg.get('std', (0.0, 0.01)))

        dropout_cfg = depth_cfg.get('dropout', {})
        self.depth_dropout_prob = 0.0
        self.depth_dropout_ratio = 0.0
        self.depth_dropout_fill = 0.0
        if dropout_cfg.get('enabled', False):
            self.depth_dropout_prob = float(dropout_cfg.get('prob', 0.0))
            self.depth_dropout_ratio = float(dropout_cfg.get('ratio', 0.0))
            self.depth_dropout_fill = float(dropout_cfg.get('fill', 0.0))

        blur_cfg = depth_cfg.get('blur', {})
        self.depth_blur_prob = 0.0
        self.depth_blur_strength = (0.0, 0.0)
        self.depth_blur_kernel_size = 0
        if blur_cfg.get('enabled', False):
            self.depth_blur_prob = float(blur_cfg.get('prob', 0.0))
            self.depth_blur_strength = tuple(blur_cfg.get('strength', (0.0, 0.2)))
            self.depth_blur_kernel_size = int(blur_cfg.get('kernel_size', 5))
            if self.depth_blur_kernel_size % 2 == 0:
                self.depth_blur_kernel_size += 1

        self._vignette_cache = {}
        self._depth_gradient_cache = {}

    def _expand_for_pairs(self, values: torch.Tensor, sync_pairs: bool) -> torch.Tensor:
        if sync_pairs:
            return values.repeat_interleave(2, dim=0)
        return values

    def _get_depth_gradient(self, height: int, device: torch.device) -> torch.Tensor:
        key = (height, device.type, device.index)
        cached = self._depth_gradient_cache.get(key)
        if cached is not None:
            return cached
        grad = torch.linspace(0.0, 1.0, height, device=device).view(1, 1, height, 1)
        self._depth_gradient_cache[key] = grad
        return grad

    def _get_vignette_mask(self, height: int, width: int, device: torch.device) -> torch.Tensor:
        key = (height, width, device.type, device.index)
        cached = self._vignette_cache.get(key)
        if cached is not None:
            return cached
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, height, device=device),
            torch.linspace(-1.0, 1.0, width, device=device),
            indexing='ij'
        )
        radius = torch.sqrt(xx ** 2 + yy ** 2) / 1.41421356237
        vignette = (1.0 - radius.clamp(0.0, 1.0)).view(1, 1, height, width)
        self._vignette_cache[key] = vignette
        return vignette

    def _apply_underwater(self, inputs: torch.Tensor) -> torch.Tensor:
        if self.input_type != 'rgb':
            return inputs
        if self.underwater_prob <= 0.0:
            return inputs
        if inputs.shape[1] < 6:
            return inputs

        rgb = inputs[:, :6]
        batch_size, _, height, width = rgb.shape
        device = rgb.device

        base_n = batch_size if self.underwater_sync_current_goal else batch_size * 2
        total_n = batch_size * 2

        mask_base = torch.rand(base_n, device=device) < self.underwater_prob
        if not mask_base.any():
            return inputs
        mask = self._expand_for_pairs(mask_base, self.underwater_sync_current_goal)
        mask_f = mask.float().view(total_n, 1, 1, 1)

        rgb_flat = rgb.reshape(total_n, 3, height, width)

        def rand_range(range_tuple: tuple) -> torch.Tensor:
            low, high = range_tuple
            return torch.empty(base_n, device=device).uniform_(low, high)

        if self.underwater_color_cast:
            red_atten = self._expand_for_pairs(rand_range(self.red_attenuation), self.underwater_sync_current_goal)
            green_boost = self._expand_for_pairs(rand_range(self.green_boost), self.underwater_sync_current_goal)
            blue_boost = self._expand_for_pairs(rand_range(self.blue_boost), self.underwater_sync_current_goal)

            red_atten = red_atten.view(total_n, 1, 1, 1) * mask_f
            green_boost = green_boost.view(total_n, 1, 1, 1) * mask_f
            blue_boost = blue_boost.view(total_n, 1, 1, 1) * mask_f

            factors = torch.cat(
                [1.0 - red_atten, 1.0 + green_boost, 1.0 + blue_boost],
                dim=1
            )
            rgb_flat = rgb_flat * factors

        if self.underwater_haze:
            haze = self._expand_for_pairs(rand_range(self.haze_strength), self.underwater_sync_current_goal)
            haze = haze.view(total_n, 1, 1, 1) * mask_f
            if self.haze_depth_gradient:
                haze = haze * self._get_depth_gradient(height, device)
            water_color = self.water_color.to(device)
            rgb_flat = rgb_flat * (1.0 - haze) + water_color * haze

        if self.underwater_blur and self.blur_kernel_size >= 1:
            blur_strength = self._expand_for_pairs(rand_range(self.blur_strength), self.underwater_sync_current_goal)
            blur_strength = blur_strength.view(total_n, 1, 1, 1) * mask_f
            if blur_strength.max() > 0:
                blurred = F.avg_pool2d(
                    rgb_flat,
                    kernel_size=self.blur_kernel_size,
                    stride=1,
                    padding=self.blur_kernel_size // 2
                )
                rgb_flat = rgb_flat * (1.0 - blur_strength) + blurred * blur_strength

        if self.underwater_noise:
            noise_std = self._expand_for_pairs(rand_range(self.noise_std), self.underwater_sync_current_goal)
            noise_std = noise_std.view(total_n, 1, 1, 1) * mask_f
            if noise_std.max() > 0:
                noise = torch.randn_like(rgb_flat) * noise_std
                rgb_flat = rgb_flat + noise

        if self.underwater_vignette:
            vignette_strength = self._expand_for_pairs(rand_range(self.vignette_strength), self.underwater_sync_current_goal)
            vignette_strength = vignette_strength.view(total_n, 1, 1, 1) * mask_f
            if vignette_strength.max() > 0:
                vignette = self._get_vignette_mask(height, width, device)
                rgb_flat = rgb_flat * (1.0 - vignette_strength * (1.0 - vignette))

        rgb_flat = rgb_flat.clamp(0.0, 1.0)
        rgb = rgb_flat.reshape(batch_size, 6, height, width)
        inputs[:, :6] = rgb
        return inputs

    def _apply_depth_augmentations(self, inputs: torch.Tensor) -> torch.Tensor:
        if not self.depth_aug_enabled:
            return inputs

        if self.input_type == 'depth':
            depth_start = 0
        elif self.input_type == 'rgb_depth':
            depth_start = 6
        else:
            return inputs

        if inputs.shape[1] < depth_start + 2:
            return inputs

        depth = inputs[:, depth_start:depth_start + 2]
        batch_size, _, height, width = depth.shape
        device = depth.device

        if self.depth_scale_prob > 0.0:
            scale_mask = torch.rand(batch_size, device=device) < self.depth_scale_prob
            if scale_mask.any():
                scales = torch.empty(batch_size, 1, 1, 1, device=device).uniform_(
                    self.depth_scale_range[0], self.depth_scale_range[1]
                )
                depth[scale_mask] = depth[scale_mask] * scales[scale_mask]

        if self.depth_noise_prob > 0.0:
            noise_mask = torch.rand(batch_size, device=device) < self.depth_noise_prob
            if noise_mask.any():
                stds = torch.empty(batch_size, 1, 1, 1, device=device).uniform_(
                    self.depth_noise_std[0], self.depth_noise_std[1]
                )
                noise = torch.randn_like(depth[noise_mask]) * stds[noise_mask]
                depth[noise_mask] = depth[noise_mask] + noise

        if self.depth_dropout_prob > 0.0 and self.depth_dropout_ratio > 0.0:
            drop_mask = torch.rand(batch_size, device=device) < self.depth_dropout_prob
            if drop_mask.any():
                dropout = torch.rand(
                    (drop_mask.sum(), 1, height, width),
                    device=device
                ) < self.depth_dropout_ratio
                dropout = dropout.expand(-1, depth.shape[1], -1, -1)
                depth_selected = depth[drop_mask]
                depth_selected = depth_selected.masked_fill(dropout, self.depth_dropout_fill)
                depth[drop_mask] = depth_selected

        if self.depth_blur_prob > 0.0 and self.depth_blur_kernel_size >= 1:
            blur_mask = torch.rand(batch_size, device=device) < self.depth_blur_prob
            if blur_mask.any():
                strengths = torch.empty(batch_size, 1, 1, 1, device=device).uniform_(
                    self.depth_blur_strength[0], self.depth_blur_strength[1]
                )
                blurred = F.avg_pool2d(
                    depth[blur_mask],
                    kernel_size=self.depth_blur_kernel_size,
                    stride=1,
                    padding=self.depth_blur_kernel_size // 2
                )
                depth[blur_mask] = depth[blur_mask] * (1.0 - strengths[blur_mask]) + blurred * strengths[blur_mask]

        if self.depth_clamp:
            depth = depth.clamp(0.0, 1.0)

        inputs[:, depth_start:depth_start + 2] = depth
        return inputs
    
    def forward(self, inputs, targets):
        """Apply synchronized augmentation to entire batch on GPU."""
        if not self.training:
            return inputs, targets
        
        batch_size = inputs.shape[0]
        device = inputs.device

        # Photometric augmentation (RGB only)
        if self.underwater_prob > 0:
            inputs = self._apply_underwater(inputs)
        
        # Color jittering (only on RGB channels, not targets or prev_affordance) - GPU vectorized
        # Only apply to RGB inputs (not depth)
        if self.color_jitter_prob > 0 and self.input_type == 'rgb':
            jitter_mask = torch.rand(batch_size, device=device) < self.color_jitter_prob
            if jitter_mask.any():
                # Apply to both current (0-2) and goal (3-5) RGB separately
                # Note: Any prev_affordance channels (6+) are NOT color jittered
                for rgb_start in [0, 3]:
                    rgb_end = rgb_start + 3
                    
                    # Brightness adjustment
                    brightness_factor = torch.empty(batch_size, 1, 1, 1, device=device).uniform_(
                        1 - self.brightness, 1 + self.brightness
                    )
                    inputs[jitter_mask, rgb_start:rgb_end] = (
                        inputs[jitter_mask, rgb_start:rgb_end] * brightness_factor[jitter_mask]
                    ).clamp(0, 1)
                    
                    # Contrast adjustment
                    contrast_factor = torch.empty(batch_size, 1, 1, 1, device=device).uniform_(
                        1 - self.contrast, 1 + self.contrast
                    )
                    mean_val = inputs[jitter_mask, rgb_start:rgb_end].mean(dim=(-2, -1), keepdim=True)
                    inputs[jitter_mask, rgb_start:rgb_end] = (
                        (inputs[jitter_mask, rgb_start:rgb_end] - mean_val) * contrast_factor[jitter_mask] + mean_val
                    ).clamp(0, 1)
                    
                    # Saturation adjustment (blend with grayscale)
                    if hasattr(self, 'saturation'):
                        saturation_factor = torch.empty(batch_size, 1, 1, 1, device=device).uniform_(
                            max(0, 1 - self.saturation), 1 + self.saturation
                        )
                        # Convert to grayscale using standard weights
                        gray = (0.299 * inputs[jitter_mask, rgb_start:rgb_start+1] + 
                               0.587 * inputs[jitter_mask, rgb_start+1:rgb_start+2] + 
                               0.114 * inputs[jitter_mask, rgb_start+2:rgb_start+3])
                        gray = gray.expand(-1, 3, -1, -1)  # Replicate to 3 channels
                        
                        # Blend between grayscale and original based on saturation factor
                        inputs[jitter_mask, rgb_start:rgb_end] = (
                            gray * (1 - saturation_factor[jitter_mask]) + 
                            inputs[jitter_mask, rgb_start:rgb_end] * saturation_factor[jitter_mask]
                        ).clamp(0, 1)
                    
                    # Hue adjustment (rotation in RGB space - approximation)
                    if hasattr(self, 'hue'):
                        hue_factor = torch.empty(batch_size, device=device).uniform_(-self.hue, self.hue)
                        # Simple hue shift by rotating RGB channels
                        for idx in jitter_mask.nonzero(as_tuple=True)[0]:
                            h = hue_factor[idx].item()
                            if abs(h) > 0.01:  # Only apply if significant
                                # Simplified hue rotation: shift channels with blending
                                shift = int(h * 3)  # Convert to channel shift
                                if shift != 0:
                                    rgb_slice = inputs[idx, rgb_start:rgb_end].clone()
                                    inputs[idx, rgb_start:rgb_end] = torch.roll(rgb_slice, shifts=shift, dims=0)

        if self.depth_aug_enabled and self.input_type in ('depth', 'rgb_depth'):
            inputs = self._apply_depth_augmentations(inputs)

        
        # Horizontal flip - vectorized for entire batch
        if self.hflip_prob > 0:
            flip_mask = torch.rand(batch_size, device=device) < self.hflip_prob
            if flip_mask.any():
                inputs[flip_mask] = torch.flip(inputs[flip_mask], dims=[-1])
                targets[flip_mask] = torch.flip(targets[flip_mask], dims=[-1])
        
        # Vertical flip - vectorized for entire batch
        if self.vflip_prob > 0:
            flip_mask = torch.rand(batch_size, device=device) < self.vflip_prob
            if flip_mask.any():
                inputs[flip_mask] = torch.flip(inputs[flip_mask], dims=[-2])
                targets[flip_mask] = torch.flip(targets[flip_mask], dims=[-2])
        
        # Random 90-degree rotations (fast on GPU - memory reordering only)
        if self.rotation_90_prob > 0:
            rotate_mask = torch.rand(batch_size, device=device) < self.rotation_90_prob
            if rotate_mask.any():
                # Random k in [1, 2, 3] for 90°, 180°, 270° rotations (skip k=0 which is identity)
                k_values = torch.randint(1, 4, (batch_size,), device=device)
                
                # Apply rotations (this is fast on GPU)
                for k in range(1, 4):  # k = 1, 2, 3
                    k_mask = rotate_mask & (k_values == k)
                    if k_mask.any():
                        inputs[k_mask] = torch.rot90(inputs[k_mask], k=k, dims=[-2, -1])
                        targets[k_mask] = torch.rot90(targets[k_mask], k=k, dims=[-2, -1])
        
        # Continuous angle rotation (GPU-accelerated with grid_sample)
        if self.continuous_rotation_prob > 0 and hasattr(self, 'rotation_degrees'):
            rotate_mask = torch.rand(batch_size, device=device) < self.continuous_rotation_prob
            if rotate_mask.any():
                _, _, H, W = inputs.shape
                
                # Generate random angles for entire batch at once (in degrees)
                angles = torch.empty(batch_size, device=device).uniform_(
                    self.rotation_degrees[0], self.rotation_degrees[1]
                )
                
                # Convert to radians and create rotation matrices
                theta = angles * (3.14159265359 / 180.0)
                cos_theta = torch.cos(theta)
                sin_theta = torch.sin(theta)
                
                # Create affine transformation matrices [B, 2, 3] for rotation around center
                rotation_matrices = torch.zeros(batch_size, 2, 3, device=device)
                rotation_matrices[:, 0, 0] = cos_theta
                rotation_matrices[:, 0, 1] = -sin_theta
                rotation_matrices[:, 1, 0] = sin_theta
                rotation_matrices[:, 1, 1] = cos_theta
                # Note: [:, :, 2] remains 0 for no translation (rotation around center)
                
                # Generate sampling grids for entire batch
                grid = F.affine_grid(rotation_matrices, inputs.size(), align_corners=False)
                
                # Apply rotation to entire batch at once (fully parallel!)
                inputs_rotated = F.grid_sample(
                    inputs, grid, mode='bilinear', padding_mode='zeros', align_corners=False
                )
                targets_rotated = F.grid_sample(
                    targets, grid, mode='nearest', padding_mode='zeros', align_corners=False
                )
                
                # Apply mask to select which samples get rotated
                inputs[rotate_mask] = inputs_rotated[rotate_mask]
                targets[rotate_mask] = targets_rotated[rotate_mask]
        
        # Random crop and resize (GPU-optimized with interpolate)
        if self.crop_prob > 0:
            crop_mask = torch.rand(batch_size, device=device) < self.crop_prob
            if crop_mask.any():
                _, _, H, W = inputs.shape
                
                # Generate random crop parameters for all samples at once
                scale = torch.empty(batch_size, device=device).uniform_(self.crop_scale[0], self.crop_scale[1])
                ratio = torch.empty(batch_size, device=device).uniform_(self.crop_ratio[0], self.crop_ratio[1])
                
                crop_h = (H * scale).int()
                crop_w = (W * scale * ratio).int()
                crop_h = torch.clamp(crop_h, int(H * 0.7), H)
                crop_w = torch.clamp(crop_w, int(W * 0.7), W)
                
                # Apply crop to masked samples
                for idx in crop_mask.nonzero(as_tuple=True)[0]:
                    h, w = crop_h[idx].item(), crop_w[idx].item()
                    top = torch.randint(0, max(1, H - h + 1), (1,), device=device).item()
                    left = torch.randint(0, max(1, W - w + 1), (1,), device=device).item()
                    
                    # Crop both input and target
                    input_crop = inputs[idx:idx+1, :, top:top+h, left:left+w]
                    target_crop = targets[idx:idx+1, :, top:top+h, left:left+w]
                    
                    # Resize back to original size using nearest neighbor for targets
                    inputs[idx] = F.interpolate(input_crop, size=(H, W), mode='bilinear', align_corners=False).squeeze(0)
                    targets[idx] = F.interpolate(target_crop, size=(H, W), mode='nearest').squeeze(0)
                    
                    # Re-threshold targets to maintain binary values after interpolation
                    # Use 0.5 threshold to handle any interpolation artifacts
                    targets[idx] = (targets[idx] > 0.5).float()
        
        # Optical distortion (fully vectorized for entire batch!)
        if hasattr(self, 'optical_prob') and self.optical_prob > 0:
            distort_mask = torch.rand(batch_size, device=device) < self.optical_prob
            if distort_mask.any():
                _, _, H, W = inputs.shape
                
                # Create meshgrid for sampling locations
                grid_y, grid_x = torch.meshgrid(
                    torch.linspace(-1, 1, H, device=device),
                    torch.linspace(-1, 1, W, device=device),
                    indexing='ij'
                )
                
                # Generate random distortion strengths for all samples at once
                distort_strengths = torch.empty(batch_size, 1, 1, device=device).uniform_(0, self.distort_limit)
                
                # Create wave-based distortion - vectorized for entire batch
                dx = torch.sin(grid_y * 3.14159 * 2).unsqueeze(0) * distort_strengths
                dy = torch.cos(grid_x * 3.14159 * 2).unsqueeze(0) * distort_strengths
                
                # Stack to create sampling grid [B, H, W, 2]
                distorted_grid = torch.stack([
                    grid_x.unsqueeze(0).expand(batch_size, -1, -1) + dx,
                    grid_y.unsqueeze(0).expand(batch_size, -1, -1) + dy
                ], dim=-1)
                
                # Apply distortion to entire batch at once (fully parallel!)
                inputs_distorted = F.grid_sample(
                    inputs, 
                    distorted_grid, 
                    mode='bilinear', 
                    padding_mode='border',
                    align_corners=False
                )
                targets_distorted = F.grid_sample(
                    targets, 
                    distorted_grid, 
                    mode='nearest',
                    padding_mode='border',
                    align_corners=False
                )
                
                # Apply mask to select which samples get distorted
                inputs[distort_mask] = inputs_distorted[distort_mask]
                targets[distort_mask] = targets_distorted[distort_mask]
        
        return inputs, targets
