"""
Mipmap Generation and Sampling
Matches NVIDIA RTXNTC mipmap support for multi-resolution training
"""

import torch
import torch.nn.functional as F


def generate_mipmap_pyramid(image, num_levels=None, min_size=4):
    """
    Generate mipmap pyramid for multi-resolution training.

    Args:
        image: (B, H, W, C) or (H, W, C) input image
        num_levels: Number of mip levels (None = auto-calculate)
        min_size: Minimum resolution for last mip level

    Returns:
        List of mip levels: [(B, H, W, C), (B, H/2, W/2, C), ...]
    """
    if image.dim() == 3:
        image = image.unsqueeze(0)  # (H, W, C) -> (1, H, W, C)

    B, H, W, C = image.shape

    # Calculate number of levels if not specified
    if num_levels is None:
        max_levels = int(torch.log2(torch.tensor(min(H, W) // min_size)).item()) + 1
        num_levels = min(max_levels, 8)  # NV max: 8 mip levels

    mips = [image]  # Level 0: original resolution

    # Generate downsampled versions
    current = image.permute(0, 3, 1, 2)  # (B, C, H, W) for F.interpolate

    for level in range(1, num_levels):
        # Downsample by 2×
        new_h = max(H >> level, min_size)
        new_w = max(W >> level, min_size)

        if new_h < min_size or new_w < min_size:
            break

        # Bilinear downsampling (matching NV)
        downsampled = F.interpolate(
            current,
            size=(new_h, new_w),
            mode='bilinear',
            align_corners=False
        )

        mips.append(downsampled.permute(0, 2, 3, 1))  # (B, H, W, C)
        current = downsampled

    return mips


def sample_random_mip_level(num_levels, mip_weights=None):
    """
    Sample a random mip level, optionally with weighted probabilities.

    Args:
        num_levels: Total number of mip levels
        mip_weights: Optional weights for each level (None = uniform)

    Returns:
        mip_level: Selected mip level (0 = highest resolution)
    """
    if mip_weights is None:
        # Uniform sampling (default)
        return torch.randint(0, num_levels, (1,)).item()
    else:
        # Weighted sampling (matching NV's CDF-based selection)
        return torch.multinomial(mip_weights, 1).item()


def get_mip_lod_value(mip_level):
    """
    Convert mip level to LOD value for positional encoding.

    Args:
        mip_level: Mip level (0, 1, 2, ...)

    Returns:
        lod: LOD value (float, matches NV encoding)
    """
    # LOD = mip_level (simple mapping)
    # NV uses float LOD for smooth transitions
    return float(mip_level)


class MipmapSampler:
    """
    Mipmap-aware sampler for multi-resolution training.
    Matches NVIDIA RTXNTC mipmap sampling strategy.
    """

    def __init__(self, image, num_levels=None, mip_weights=None):
        """
        Args:
            image: (B, H, W, C) target texture
            num_levels: Number of mip levels (None = auto)
            mip_weights: Optional sampling weights per level
        """
        self.mips = generate_mipmap_pyramid(image, num_levels)
        self.num_levels = len(self.mips)
        self.mip_weights = mip_weights

        if mip_weights is not None:
            assert len(mip_weights) == self.num_levels
            # Normalize to probabilities
            self.mip_weights = torch.tensor(mip_weights, dtype=torch.float32)
            self.mip_weights = self.mip_weights / self.mip_weights.sum()

    def sample_batch(self, batch_size, device='cpu'):
        """
        Sample a batch of pixels from random mip levels.

        Args:
            batch_size: Number of pixels to sample
            device: Device for tensors

        Returns:
            uv_coords: (batch_size, 2) UV coordinates in [0, 1]
            lod_values: (batch_size, 1) LOD values for each sample
            target_colors: (batch_size, C) Target pixel colors
            mip_level: Selected mip level
        """
        # Sample a mip level
        mip_level = sample_random_mip_level(self.num_levels, self.mip_weights)
        lod = get_mip_lod_value(mip_level)

        # Get the mip image
        mip_image = self.mips[mip_level].to(device)  # (B, H, W, C)
        B, H, W, C = mip_image.shape

        # Random pixel sampling
        y_indices = torch.randint(0, H, (batch_size,), device=device)
        x_indices = torch.randint(0, W, (batch_size,), device=device)

        # Convert to UV coordinates [0, 1]
        u = (x_indices.float() + 0.5) / W
        v = (y_indices.float() + 0.5) / H
        uv_coords = torch.stack([u, v], dim=-1)  # (batch_size, 2)

        # LOD values (constant for this batch)
        lod_values = torch.full((batch_size, 1), lod, device=device)

        # Target colors
        target_colors = mip_image[0, y_indices, x_indices, :]  # (batch_size, C)

        return uv_coords, lod_values, target_colors, mip_level

    def get_full_mip(self, mip_level, device='cpu'):
        """
        Get full mip level for evaluation.

        Args:
            mip_level: Mip level to retrieve
            device: Device for tensor

        Returns:
            mip_image: (B, H, W, C)
            lod: LOD value
        """
        mip_image = self.mips[mip_level].to(device)
        lod = get_mip_lod_value(mip_level)
        return mip_image, lod
