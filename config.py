"""
Neural Texture Compression Configuration
Defines network architecture and training hyperparameters
Based on NVIDIA RTXNTC architecture
"""

import torch.nn as nn


class NetworkConfig:
    """Configuration for neural network architecture"""

    def __init__(
        self,
        # Network size version (matching NVIDIA naming)
        network_version='medium',  # small, medium, large, xlarge

        # Latent grid configuration
        hr_features=8,             # High-res latent features (4/8/12/16)
        lr_features=16,            # Low-res latent features (fixed at 16)
        use_positional_encoding=True,  # Use 16-dim triangle wave positional encoding

        # MLP architecture (fixed structure matching NV: Input → 2x64 → Output)
        hidden_channels=64,        # Fixed at 64 (matching NV)
        hidden_layers=2,           # Fixed at 2 (matching NV)
        output_channels=16,        # Fixed at 16 (matching NV)

        # Output normalization (matching NV)
        use_channel_norm=True,     # Per-channel scale/bias normalization (NV default)

        # Activation function
        activation='gelu_clamp',   # gelu_clamp (NV default), gelu, silu, relu
        use_bias=True,
        dtype='float32'           # float32 for training, int8 for inference
    ):
        self.network_version = network_version
        self.hr_features = hr_features
        self.lr_features = lr_features
        self.use_positional_encoding = use_positional_encoding
        self.hidden_channels = hidden_channels
        self.hidden_layers = hidden_layers
        self.output_channels = output_channels
        self.use_channel_norm = use_channel_norm
        self.activation = activation
        self.use_bias = use_bias
        self.dtype = dtype

        # Calculate input channels: HR_sampled(HR×4) + LR + PE(16)
        # NV uses 4× sampling for HR grid (bilinear 4 points)
        # FIXED: Now matches NV's actual implementation
        hr_sampled = hr_features * 4  # 4× sampling
        pe_dims = 16 if use_positional_encoding else 0  # Triangle wave PE = 16 dims
        self.input_channels = hr_sampled + lr_features + pe_dims

    def get_activation(self):
        """Get activation function based on config"""
        from network import GELUClamp  # Import custom activation

        activations = {
            'gelu_clamp': GELUClamp(),
            'relu': nn.ReLU(),
            'silu': nn.SiLU(),
            'gelu': nn.GELU(),
            'tanh': nn.Tanh(),
            'sigmoid': nn.Sigmoid(),
            'leaky_relu': nn.LeakyReLU(0.2)
        }
        return activations.get(self.activation.lower(), GELUClamp())

    def __repr__(self):
        hr_sampled = self.hr_features * 4
        pe_dims = 16 if self.use_positional_encoding else 0
        return (f"NetworkConfig(version={self.network_version}, "
                f"input={self.input_channels}({hr_sampled}HR+{self.lr_features}LR+{pe_dims}PE), "
                f"hidden={self.hidden_layers}x{self.hidden_channels}, "
                f"output={self.output_channels}, "
                f"activation={self.activation})")


class TrainingConfig:
    """Configuration for training process"""

    def __init__(
        self,
        learning_rate=1e-3,
        batch_size=16384,  # Default: 16K pixels per step (increased from 8K for better coverage)
        num_epochs=50000,  # Default: 50K steps (provides ~1,200× coverage for 2K textures)
        optimizer='adam',
        loss_function='mse',
        save_interval=2000,  # Increased to reduce I/O overhead
        device='cuda'
    ):
        self.learning_rate = learning_rate
        self.batch_size = batch_size  # Number of pixels to sample per training step
        self.num_epochs = num_epochs  # Note: "epoch" here means "training step" (following NV terminology)
        self.optimizer = optimizer
        self.loss_function = loss_function
        self.save_interval = save_interval
        self.device = device

    def __repr__(self):
        return f"TrainingConfig(lr={self.learning_rate}, batch_size={self.batch_size}, epochs={self.num_epochs}, device={self.device})"

    def get_coverage_estimate(self, image_width, image_height):
        """Estimate training coverage for given image size"""
        total_pixels = image_width * image_height
        total_sampled = self.batch_size * self.num_epochs
        coverage = total_sampled / total_pixels
        return coverage


# Preset configurations matching NVIDIA RTXNTC versions
# Reference: RTXNTC/libraries/RTXNTC-Library/include/libntc/shaders/InferenceConstants.h
#
# Architecture (all versions):
# - MLP: Input → 2×64 hidden → 16 output
# - Activation: GELUClamp (with Int8/FP8 quantization support)
# - LR features: 16 (fixed)
# - HR sampled: hr_features × 4 (bilinear 4 points)
# - Positional encoding: 16 dimensions (triangle wave)
#
# **FIXED**: Corrected input dimensions to match NV implementation
# Differences between versions:
# - Small:  4 HR → 48 total input (4×4+16+16 = 16+16+16)
# - Medium: 8 HR → 64 total input (8×4+16+16 = 32+16+16)
# - Large:  12 HR → 80 total input (12×4+16+16 = 48+16+16)
# - XLarge: 16 HR → 96 total input (16×4+16+16 = 64+16+16)

PRESETS = {
    'nv_small': NetworkConfig(
        network_version='small',
        hr_features=4,
        lr_features=16,
        use_positional_encoding=True,
        hidden_channels=64,
        hidden_layers=2,
        output_channels=16,
        activation='gelu_clamp'
    ),
    'nv_medium': NetworkConfig(
        network_version='medium',
        hr_features=8,
        lr_features=16,
        use_positional_encoding=True,
        hidden_channels=64,
        hidden_layers=2,
        output_channels=16,
        activation='gelu_clamp'
    ),
    'nv_large': NetworkConfig(
        network_version='large',
        hr_features=12,
        lr_features=16,
        use_positional_encoding=True,
        hidden_channels=64,
        hidden_layers=2,
        output_channels=16,
        activation='gelu_clamp'
    ),
    'nv_xlarge': NetworkConfig(
        network_version='xlarge',
        hr_features=16,
        lr_features=16,
        use_positional_encoding=True,
        hidden_channels=64,
        hidden_layers=2,
        output_channels=16,
        activation='gelu_clamp'
    ),

    # Backward compatibility: simplified versions (no PE, single latent grid)
    'small': NetworkConfig(
        network_version='small',
        hr_features=8,
        lr_features=0,
        use_positional_encoding=False,
        hidden_channels=32,
        hidden_layers=2,
        output_channels=3,
        activation='gelu'
    ),
    'medium': NetworkConfig(
        network_version='medium',
        hr_features=16,
        lr_features=0,
        use_positional_encoding=False,
        hidden_channels=64,
        hidden_layers=2,
        output_channels=3,
        activation='gelu'
    ),
    'large': NetworkConfig(
        network_version='large',
        hr_features=32,
        lr_features=0,
        use_positional_encoding=False,
        hidden_channels=128,
        hidden_layers=2,
        output_channels=3,
        activation='gelu'
    )
}