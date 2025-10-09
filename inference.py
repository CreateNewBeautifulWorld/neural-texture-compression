"""
Inference and Decompression Module
Handles decompression of neural compressed textures
"""

import torch
from pathlib import Path

from network import LatentTextureCompressor, dequantize_int8
from data import create_uv_grid, save_texture
from config import NetworkConfig


def decompress_texture(
    compressed_path,
    output_path,
    target_resolution=None,
    use_int8=False,
    device='cuda'
):
    """
    Decompress a neural compressed texture.

    Args:
        compressed_path: Path to compressed texture file (.pth)
        output_path: Path to save decompressed image
        target_resolution: Optional (H, W) for output resolution
        use_int8: If True, use int8 quantized version if available
        device: torch device for inference
    """

    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load compressed data
    print(f"Loading compressed texture from: {compressed_path}")

    if use_int8:
        # Try to load int8 version
        int8_path = str(compressed_path).replace('.pth', '_int8.pth')
        if Path(int8_path).exists():
            print(f"Loading int8 quantized model from {int8_path}")
            data = torch.load(int8_path, map_location=device)
            is_quantized = True
        else:
            print("Int8 version not found, loading float32 model")
            data = torch.load(compressed_path, map_location=device)
            is_quantized = False
    else:
        data = torch.load(compressed_path, map_location=device)
        is_quantized = False

    # Extract metadata
    if 'metadata' in data:
        print(f"Metadata: {data['metadata']}")

    # Reconstruct config (updated for NV architecture)
    config_dict = data['config']
    network_config = NetworkConfig(
        network_version=config_dict.get('network_version', 'medium'),
        hr_features=config_dict.get('hr_features', 8),
        lr_features=config_dict.get('lr_features', 16),
        use_positional_encoding=config_dict.get('use_positional_encoding', True),
        hidden_channels=config_dict.get('hidden_channels', 64),
        hidden_layers=config_dict.get('hidden_layers', 2),
        output_channels=config_dict.get('output_channels', 16),
        activation=config_dict.get('activation', 'gelu_clamp'),
        use_bias=config_dict.get('use_bias', True),
        dtype=config_dict.get('dtype', 'float32')
    )

    # Get latent resolutions (updated for HR/LR)
    hr_resolution = data.get('hr_resolution', (128, 128))
    lr_resolution = data.get('lr_resolution', (16, 16))

    # Get image size (for position encoding)
    image_size = data.get('image_size', None)
    if image_size is None and 'metadata' in data and 'resolution' in data['metadata']:
        # Fallback: use resolution from metadata
        image_size = tuple(data['metadata']['resolution'])
    if image_size is None:
        # Final fallback
        image_size = (2048, 2048)
        print(f"Warning: image_size not found in model, using default {image_size}")

    print(f"Network config: {network_config}")
    print(f"HR latent resolution: {hr_resolution}, features: {network_config.hr_features}")
    print(f"LR latent resolution: {lr_resolution}, features: {network_config.lr_features}")
    print(f"Image size: {image_size}")

    # Create model
    model = LatentTextureCompressor(
        network_config,
        hr_resolution=hr_resolution,
        lr_resolution=lr_resolution,
        image_size=image_size
    ).to(device)

    # Load weights
    if is_quantized:
        print("Dequantizing int8 weights...")
        quantized_state = data['quantized_state']
        scales = data['scales']
        dequantized = dequantize_int8(quantized_state, scales)

        # Load dequantized weights
        model_state = model.state_dict()
        for name, param in dequantized.items():
            if name in model_state:
                model_state[name].copy_(param)
    else:
        model.load_state_dict(data['model_state'])

    model.eval()

    # Determine output resolution
    if target_resolution is None:
        if 'metadata' in data and 'resolution' in data['metadata']:
            H, W = data['metadata']['resolution']
        else:
            H, W = 512, 512
    else:
        H, W = target_resolution

    print(f"Decompressing to resolution: {H}x{W}")

    # Get output channels from network config
    C = network_config.output_channels
    print(f"Output channels: {C}")

    # Create UV grid for output resolution
    uv_grid = create_uv_grid(H, W, device=device)

    # Inference (batched to reduce memory usage)
    print("Running inference (batched)...")

    batch_size = 8192  # Process 8K pixels at a time
    total_pixels = H * W
    output = torch.zeros((1, H, W, C), device=device)

    model.eval()
    with torch.no_grad():
        num_batches = (total_pixels + batch_size - 1) // batch_size

        for batch_idx in range(num_batches):
            start = batch_idx * batch_size
            end = min(start + batch_size, total_pixels)

            # Generate coordinates for this batch
            indices = torch.arange(start, end, device=device)
            y = indices // W
            x = indices % W

            # UV coordinates
            u = (x.float() + 0.5) / W
            v = (y.float() + 0.5) / H
            uv = torch.stack([u, v], dim=-1).unsqueeze(0)  # (1, batch, 2)

            # Inference
            colors = model(uv)  # (1, batch, C)

            # Write to output
            output[0, y, x] = colors[0]

            # Progress
            if (batch_idx + 1) % 10 == 0 or batch_idx == num_batches - 1:
                progress = (batch_idx + 1) / num_batches * 100
                print(f"  Progress: {progress:.1f}% ({batch_idx+1}/{num_batches} batches)")

    # Save output
    print(f"Saving decompressed texture to: {output_path}")
    save_texture(output, output_path)

    print("Decompression complete!")

    return output


def compare_float_vs_int8(compressed_path, output_dir=None, device='cuda'):
    """
    Compare quality difference between float32 and int8 inference.

    Args:
        compressed_path: Path to compressed texture
        output_dir: Directory to save comparison images
        device: torch device
    """

    if output_dir is None:
        output_dir = Path(compressed_path).parent
    else:
        output_dir = Path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(device if torch.cuda.is_available() else 'cpu')

    print("=" * 60)
    print("Comparing Float32 vs Int8 Inference")
    print("=" * 60)

    # Decompress with float32
    print("\n[1/2] Decompressing with float32...")
    float_output = output_dir / "decompressed_float32.png"
    float_result = decompress_texture(
        compressed_path, float_output, use_int8=False, device=device
    )

    # Check if int8 version exists
    int8_path = str(compressed_path).replace('.pth', '_int8.pth')
    if not Path(int8_path).exists():
        print("\nInt8 version not found. Cannot compare.")
        return

    # Decompress with int8
    print("\n[2/2] Decompressing with int8...")
    int8_output = output_dir / "decompressed_int8.png"
    int8_result = decompress_texture(
        compressed_path, int8_output, use_int8=True, device=device
    )

    # Compute difference metrics
    with torch.no_grad():
        mse = torch.mean((float_result - int8_result) ** 2)
        psnr = 20 * torch.log10(1.0 / torch.sqrt(mse)) if mse > 0 else float('inf')
        max_diff = torch.max(torch.abs(float_result - int8_result))

    print("\n" + "=" * 60)
    print("Comparison Results:")
    print("=" * 60)
    print(f"MSE between float32 and int8: {mse.item():.8f}")
    print(f"PSNR: {psnr.item():.2f} dB")
    print(f"Max absolute difference: {max_diff.item():.6f}")
    print("=" * 60)

    # Save difference map
    diff_map = torch.abs(float_result - int8_result) * 10  # Amplify for visibility
    diff_output = output_dir / "difference_map.png"
    save_texture(diff_map, diff_output)
    print(f"\nDifference map saved to: {diff_output}")

    return {
        'mse': mse.item(),
        'psnr': psnr.item(),
        'max_diff': max_diff.item()
    }