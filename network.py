"""
Neural Texture Compression Network
Implements the core MLP decoder network for texture compression
Based on NVIDIA RTXNTC architecture
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
from config import NetworkConfig


# ============================================================================
# Positional Encoding (16-dimensional triangle wave, matching NVIDIA RTXNTC)
# **FIXED 2025-10-04**: Changed from sinusoidal to triangle wave encoding
# ============================================================================

class PositionalEncoding(nn.Module):
    """
    16-dimensional triangle wave positional encoding for UV coordinates.
    **FIXED: Now matches NVIDIA RTXNTC actual implementation!**

    NV uses triangle wave encoding, NOT sinusoidal:
    - Triangle wave formula: abs(frac(x/scale) * 4 - 2) - 1
    - Multi-scale: [8, 4, 2, 1] (4 scales)
    - Each scale generates 4 features (x, y, x_shifted, y_shifted)
    - Total: 4 scales × 4 features = 16 dimensions

    Reference: RTXNTC/libraries/RTXNTC-Library/src/RegressionKernels.h
    Function: EncodeSamplePosition() and NtcEvaluatePositionalEncoding()
    """

    def __init__(self):
        super().__init__()
        # NV uses scales: 8, 4, 2 (loop condition: scale > 1)
        # Then adds LOD information (2 dims effective + 2 dims padding)
        # Total: 3×4 + 4 = 16 dims
        self.scales = [8, 4, 2]  # Only 3 scales (matching NV)

    def forward(self, uv, image_size, lod=None, position_scale=1.0):
        """
        Args:
            uv: (..., 2) - UV coordinates in [0, 1]
            image_size: (height, width) - Image dimensions
            lod: (..., 1) or scalar - LOD level (mipmap level), default 0
            position_scale: float - Position scaling factor for mipmap (default 1.0)

        Returns:
            encoded: (..., 16) - triangle wave positional encoding + LOD
        """
        encoded = []

        # Extract image dimensions
        H, W = image_size

        # Convert UV [0, 1] to pixel coordinates [0, W-1] and [0, H-1]
        x_pixel = uv[..., 0:1] * W  # (..., 1)
        y_pixel = uv[..., 1:2] * H  # (..., 1)

        # Apply position scale (for mipmap multi-resolution training)
        x = x_pixel * position_scale
        y = y_pixel * position_scale

        # Triangle wave encoding for 3 scales (8, 4, 2)
        for scale in self.scales:
            iscale = 1.0 / scale

            # Triangle wave encoding for X (base)
            # Formula: abs(frac(x * iscale) * 4 - 2) - 1
            x_enc = torch.frac(x * iscale) * 4
            x_enc = torch.abs(x_enc - 2) - 1

            # Triangle wave encoding for Y (base)
            y_enc = torch.frac(y * iscale) * 4
            y_enc = torch.abs(y_enc - 2) - 1

            # Triangle wave encoding for X (shifted by 0.25)
            x_enc_shift = torch.frac(x * iscale + 0.25) * 4
            x_enc_shift = torch.abs(x_enc_shift - 2) - 1

            # Triangle wave encoding for Y (shifted by 0.25)
            y_enc_shift = torch.frac(y * iscale + 0.25) * 4
            y_enc_shift = torch.abs(y_enc_shift - 2) - 1

            # Append 4 features for this scale
            encoded.extend([x_enc, y_enc, x_enc_shift, y_enc_shift])

        # Add LOD information (matching NV: 2 effective dims + 2 padding)
        if lod is None:
            # Default: LOD = 0 (highest resolution, single-resolution training)
            lod = torch.zeros_like(x_pixel)
        elif not isinstance(lod, torch.Tensor):
            # Convert scalar to tensor
            lod = torch.full_like(x_pixel, float(lod))
        elif lod.dim() == 0:
            # Scalar tensor
            lod = lod.expand_as(x_pixel)

        # LOD encoding: (lod, lod, 0, 0) - 2 effective + 2 padding
        lod_enc = lod if lod.shape == x_pixel.shape else lod.expand_as(x_pixel)
        encoded.extend([
            lod_enc,                    # LOD value
            lod_enc,                    # LOD value (repeated)
            torch.zeros_like(lod_enc),  # Padding
            torch.zeros_like(lod_enc)   # Padding
        ])

        # Concatenate: 3 scales × 4 features + 4 LOD = 16 dims
        return torch.cat(encoded, dim=-1)


# ============================================================================
# GELUClamp Activation (matching NVIDIA RTXNTC)
# ============================================================================

class GELUClamp(nn.Module):
    """
    Clamped HGELU activation function matching NVIDIA implementation.

    Reference: RTXNTC/libraries/RTXNTC-Library/src/tin/tin_activation.h
    - ActHGELUClamp

    Formula: y = min(x, pos_lim) * saturate(x/3 + 0.5)
    where:
    - saturate(z) = clamp(z, 0, 1)
    - pos_lim ≈ 3.0 (max value before clamp)

    This version includes quantization support for Int8 (like NV),
    but we implement it as a separate quantization step.
    """

    def __init__(self):
        super().__init__()
        self.pos_lim = 3.0

    def forward(self, x):
        """
        Args:
            x: input tensor

        Returns:
            y: activated tensor
        """
        # HGELU formula: x * saturate(x/3 + 0.5)
        # with clamp at pos_lim
        x_clamped = torch.clamp(x, max=self.pos_lim)
        activation_factor = torch.clamp(x / 3.0 + 0.5, 0, 1)
        return x_clamped * activation_factor


# ============================================================================
# Channel Normalization (matching NVIDIA RTXNTC)
# ============================================================================

class ChannelNormalization(nn.Module):
    """
    Per-channel scale and bias normalization matching NVIDIA implementation.

    Reference: RTXNTC RegressionKernels.h line 266-267
    Formula: output = network_output * scale + bias

    NV uses this to:
    1. Network outputs normalized values (e.g., [-1, 1])
    2. De-normalize to original pixel range [0, 1] during inference
    3. Each channel learns optimal scale/bias during training

    Benefits:
    - Faster training convergence (normalized outputs)
    - Better quality (channel-specific ranges)
    - Matches NV architecture
    """

    def __init__(self, num_channels):
        super().__init__()
        # Learnable per-channel scale and bias
        # Initialize scale to 1.0, bias to 0.0 (identity transform initially)
        self.scale = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))

    def forward(self, x):
        """
        Apply per-channel denormalization.

        Args:
            x: Tensor of shape (..., num_channels)

        Returns:
            Denormalized tensor: x * scale + bias
        """
        # Scale and bias are applied element-wise to the last dimension
        return x * self.scale + self.bias


# ============================================================================
# MLP Decoder (matching NVIDIA RTXNTC fixed structure)
# ============================================================================

class TextureDecoder(nn.Module):
    """
    Multi-Layer Perceptron decoder for neural texture compression.
    Matches NVIDIA RTXNTC fixed architecture: Input → 2×64 hidden → Output → Channel Norm

    Architecture:
    - Input layer: input_channels → 64
    - Hidden layer 1: 64 → 64  (with activation)
    - Hidden layer 2: 64 → 64  (with activation)
    - Output layer: 64 → output_channels (no activation)
    - Channel normalization: per-channel scale/bias (optional, NV-compatible)
    """

    def __init__(self, config: NetworkConfig):
        super().__init__()
        self.config = config

        # Fixed architecture matching NV
        in_channels = config.input_channels
        hidden = config.hidden_channels
        out_channels = config.output_channels

        # Build network layers
        layers = []

        # Input layer
        layers.append(nn.Linear(in_channels, hidden, bias=config.use_bias))
        layers.append(config.get_activation())

        # Hidden layers (fixed at 2 for NV compatibility)
        for _ in range(config.hidden_layers):
            layers.append(nn.Linear(hidden, hidden, bias=config.use_bias))
            layers.append(config.get_activation())

        # Output layer (no activation - raw values)
        layers.append(nn.Linear(hidden, out_channels, bias=config.use_bias))

        self.network = nn.Sequential(*layers)

        # Channel normalization (matching NV)
        # Default: enabled for NV presets (can be disabled via config)
        self.use_channel_norm = getattr(config, 'use_channel_norm', True)
        if self.use_channel_norm:
            self.channel_norm = ChannelNormalization(out_channels)
        else:
            self.channel_norm = None

    def forward(self, x):
        """
        Forward pass through the network.

        Args:
            x: Tensor of shape (B, H, W, C) or (N, C) containing input features

        Returns:
            Tensor of shape (B, H, W, output_channels) or (N, output_channels)
        """
        x = self.network(x)

        # Apply channel normalization if enabled
        if self.channel_norm is not None:
            x = self.channel_norm(x)

        return x

    def count_parameters(self):
        """Count total number of trainable parameters"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ============================================================================
# Dual Latent Grid System (HR + LR, matching NVIDIA RTXNTC)
# ============================================================================

class LatentTextureCompressor(nn.Module):
    """
    Full compression system with HR/LR dual latent grids + positional encoding.
    **FIXED: Now matches NVIDIA RTXNTC architecture!**

    Components:
    1. High-res latent grid (HR) - learned texture-specific features
       - 4× sampling: hr_features → hr_features × 4 (bilinear 4 points)
    2. Low-res latent grid (LR) - 16 channels fixed (global features)
    3. Positional encoding - 16-dim triangle wave encoding of UV coords
    4. MLP decoder - Input(HR×4+LR+PE) → 2×64 hidden → 16 output

    Total input to MLP:
    - Small: 48 = 4×4 (16) + 16 + 16
    - Medium: 64 = 8×4 (32) + 16 + 16
    - Large: 80 = 12×4 (48) + 16 + 16
    - XLarge: 96 = 16×4 (64) + 16 + 16
    """

    def __init__(
        self,
        config: NetworkConfig,
        hr_resolution=(128, 128),  # High-res latent grid resolution
        lr_resolution=(16, 16),    # Low-res latent grid resolution (smaller)
        image_size=(2048, 2048)    # Image dimensions (H, W)
    ):
        super().__init__()
        self.config = config
        self.hr_resolution = hr_resolution
        self.lr_resolution = lr_resolution
        self.image_size = image_size

        # High-res latent grid (texture-specific features)
        self.hr_latents = nn.Parameter(
            torch.randn(1, config.hr_features, hr_resolution[0], hr_resolution[1]) * 0.01
        )

        # Low-res latent grid (global features, fixed 16 channels)
        if config.lr_features > 0:
            self.lr_latents = nn.Parameter(
                torch.randn(1, config.lr_features, lr_resolution[0], lr_resolution[1]) * 0.01
            )
        else:
            self.lr_latents = None

        # Positional encoding (triangle wave, 16 dims)
        if config.use_positional_encoding:
            self.pos_encoder = PositionalEncoding()
        else:
            self.pos_encoder = None

        # MLP decoder
        self.decoder = TextureDecoder(config)

    def forward(self, uv_coords, lod=None, position_scale=1.0):
        """
        Compress and decompress texture at given UV coordinates.

        Args:
            uv_coords: Tensor of shape (B, H, W, 2) or (B, N, 2) in range [0, 1]
            lod: LOD level for mipmap training (None/scalar/tensor)
            position_scale: float - Position scaling factor for mipmap (default 1.0)

        Returns:
            Reconstructed texture values: (B, H, W, output_channels) or (B, N, output_channels)
        """
        # Handle both 4D (B, H, W, 2) and 3D (B, N, 2) inputs
        is_3d = len(uv_coords.shape) == 3
        if is_3d:
            B, N, _ = uv_coords.shape
            # Reshape to 4D for grid_sample: (B, N, 2) -> (B, 1, N, 2)
            uv_coords = uv_coords.unsqueeze(1)  # (B, 1, N, 2)
            H, W = 1, N
        else:
            B, H, W, _ = uv_coords.shape

        # Convert UV [0,1] to grid sample coordinates [-1,1]
        grid = uv_coords * 2 - 1  # (B, H, W, 2) or (B, 1, N, 2)

        features = []

        # 1. Sample HR latent features (4× sampling matching NV)
        # **CRITICAL**: NV outputs 4 weighted bilinear components, NOT the sum!
        # Standard bilinear: output = w00*f00 + w01*f01 + w10*f10 + w11*f11
        # NV's 4× sampling: output = [w00*f00, w01*f01, w10*f10, w11*f11] (keeps all 4 terms)
        # This provides fine-grained spatial information for MLP to learn
        hr_batch = self.hr_latents.expand(B, -1, -1, -1)  # (B, hr_features, HR, HR)

        # Get grid coordinates in HR latent space
        _, _, hr_h, hr_w = hr_batch.shape
        # grid is in [-1, 1], convert to [0, hr_w-1] and [0, hr_h-1]
        uv_01 = (grid + 1) / 2  # Convert to [0, 1]
        x = uv_01[..., 0] * (hr_w - 1)  # (..., H, W) or (..., 1, N)
        y = uv_01[..., 1] * (hr_h - 1)

        # Get 4 corner indices for bilinear interpolation
        x0 = torch.floor(x).long().clamp(0, hr_w - 1)
        x1 = (x0 + 1).clamp(0, hr_w - 1)
        y0 = torch.floor(y).long().clamp(0, hr_h - 1)
        y1 = (y0 + 1).clamp(0, hr_h - 1)

        # Compute bilinear weights
        dx = x - x0.float()  # (..., H, W) or (..., 1, N)
        dy = y - y0.float()
        w00 = (1 - dx) * (1 - dy)  # Top-left
        w01 = dx * (1 - dy)         # Top-right
        w10 = (1 - dx) * dy         # Bottom-left
        w11 = dx * dy               # Bottom-right

        # Gather features from 4 corners
        # hr_batch shape: (B, hr_features, hr_h, hr_w)
        # We need to gather at (y0,x0), (y0,x1), (y1,x0), (y1,x1)

        # Flatten spatial dimensions for easier indexing
        # Permute to (B, hr_h, hr_w, hr_features) for easier gathering
        hr_permuted = hr_batch.permute(0, 2, 3, 1)  # (B, hr_h, hr_w, hr_features)

        if is_3d:
            # (B, 1, N, 2) case - reshape to (B, N)
            x0 = x0.squeeze(1)  # (B, N)
            x1 = x1.squeeze(1)
            y0 = y0.squeeze(1)
            y1 = y1.squeeze(1)
            w00 = w00.squeeze(1).unsqueeze(-1)  # (B, N, 1)
            w01 = w01.squeeze(1).unsqueeze(-1)
            w10 = w10.squeeze(1).unsqueeze(-1)
            w11 = w11.squeeze(1).unsqueeze(-1)

            # Gather using batch indexing
            # Create batch indices (B, N) where each row is [0, 0, ..., 0] for batch 0, etc.
            batch_idx = torch.arange(B, device=x0.device).view(B, 1).expand(B, N)

            # Gather features: (B, hr_h, hr_w, hr_features) -> (B, N, hr_features)
            f00 = hr_permuted[batch_idx, y0, x0]  # (B, N, hr_features)
            f01 = hr_permuted[batch_idx, y0, x1]
            f10 = hr_permuted[batch_idx, y1, x0]
            f11 = hr_permuted[batch_idx, y1, x1]

            # Apply weights and concatenate 4 components
            hr_sampled_4x = torch.cat([
                w00 * f00,  # (B, N, hr_features)
                w01 * f01,
                w10 * f10,
                w11 * f11
            ], dim=-1)  # (B, N, hr_features×4)
            hr_sampled_4x = hr_sampled_4x.unsqueeze(1)  # (B, 1, N, hr_features×4)
        else:
            # (B, H, W, 2) case
            w00 = w00.unsqueeze(-1)  # (B, H, W, 1)
            w01 = w01.unsqueeze(-1)
            w10 = w10.unsqueeze(-1)
            w11 = w11.unsqueeze(-1)

            # Create batch indices (B, H, W) where each spatial position knows its batch
            batch_idx = torch.arange(B, device=x0.device).view(B, 1, 1).expand(B, H, W)

            # Gather features: (B, hr_h, hr_w, hr_features) -> (B, H, W, hr_features)
            f00 = hr_permuted[batch_idx, y0, x0]  # (B, H, W, hr_features)
            f01 = hr_permuted[batch_idx, y0, x1]
            f10 = hr_permuted[batch_idx, y1, x0]
            f11 = hr_permuted[batch_idx, y1, x1]

            # Apply weights and concatenate 4 components
            hr_sampled_4x = torch.cat([
                w00 * f00,  # (B, H, W, hr_features)
                w01 * f01,
                w10 * f10,
                w11 * f11
            ], dim=-1)  # (B, H, W, hr_features×4)

        features.append(hr_sampled_4x)

        # 2. Sample LR latent features (if enabled)
        if self.lr_latents is not None:
            lr_batch = self.lr_latents.expand(B, -1, -1, -1)  # (B, 16, LR, LR)
            lr_sampled = F.grid_sample(
                lr_batch, grid, mode='bilinear', align_corners=False, padding_mode='border'
            )  # (B, 16, H, W)
            lr_sampled = lr_sampled.permute(0, 2, 3, 1)  # (B, H, W, 16)
            features.append(lr_sampled)

        # 3. Add positional encoding (if enabled)
        if self.pos_encoder is not None:
            pos_enc = self.pos_encoder(
                uv_coords,
                image_size=self.image_size,
                lod=lod,
                position_scale=position_scale
            )  # (B, H, W, 16) - triangle wave encoding + LOD
            features.append(pos_enc)

        # Concatenate all features: HR + LR + PE
        decoder_input = torch.cat(features, dim=-1)  # (B, H, W, hr+lr+pe) or (B, 1, N, hr+lr+pe)

        # 4. Decode to texture values
        output = self.decoder(decoder_input)  # (B, H, W, output_channels) or (B, 1, N, output_channels)

        # If input was 3D, reshape output back to 3D
        if is_3d:
            output = output.squeeze(1)  # (B, 1, N, C) -> (B, N, C)

        return output

    def count_parameters(self):
        """Count total parameters (latents + decoder)"""
        return sum(p.numel() for p in self.parameters())

    def get_compression_info(self):
        """Get compression statistics"""
        hr_params = self.hr_latents.numel()
        lr_params = self.lr_latents.numel() if self.lr_latents is not None else 0
        decoder_params = self.decoder.count_parameters()
        total_params = hr_params + lr_params + decoder_params

        return {
            'hr_latent_params': hr_params,
            'lr_latent_params': lr_params,
            'decoder_params': decoder_params,
            'total_params': total_params,
            'hr_resolution': self.hr_resolution,
            'lr_resolution': self.lr_resolution,
            'hr_features': self.config.hr_features,
            'lr_features': self.config.lr_features,
            'use_positional_encoding': self.config.use_positional_encoding
        }


def quantize_model_int8(model):
    """
    Quantize model weights to int8 for inference.
    This is for experimenting with float training -> int inference.
    """
    quantized_state = {}
    scales = {}

    for name, param in model.named_parameters():
        if param.requires_grad:
            # Calculate scale factor
            max_val = torch.abs(param).max()
            scale = max_val / 127.0

            # Quantize to int8
            quantized = torch.round(param / scale).clamp(-128, 127).to(torch.int8)

            quantized_state[name] = quantized
            scales[name] = scale

    return quantized_state, scales


def dequantize_int8(quantized_state, scales):
    """
    Dequantize int8 weights back to float32.
    """
    dequantized = {}
    for name, qparam in quantized_state.items():
        dequantized[name] = qparam.float() * scales[name]
    return dequantized