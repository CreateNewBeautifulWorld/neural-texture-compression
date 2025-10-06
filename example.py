#!/usr/bin/env python3
"""
Example usage of MYNTC
Demonstrates basic compression and decompression
"""

from config import NetworkConfig, TrainingConfig, PRESETS
from train import train_texture_compression
from inference import decompress_texture, compare_float_vs_int8


def example_basic_compression():
    """Basic example: compress and decompress a texture"""

    print("=" * 60)
    print("Example 1: Basic Compression and Decompression")
    print("=" * 60)

    # Use a sample texture from RTXNTC if available
    input_image = "../RTXNTC/assets/materials/metal-plates/albedo.png"
    compressed_output = "example_compressed.pth"
    decompressed_output = "example_decompressed.png"

    print("\n[1/3] Compressing texture...")
    try:
        model, psnr = train_texture_compression(
            image_path=input_image,
            output_path=compressed_output,
            network_config=PRESETS['medium'],
            training_config=TrainingConfig(
                num_epochs=100,
                learning_rate=1e-3,
                device='cuda'
            ),
            latent_resolution=(32, 32),
            latent_channels=8
        )
        print(f"✓ Compression complete! PSNR: {psnr:.2f} dB")
    except Exception as e:
        print(f"✗ Error during compression: {e}")
        return

    print("\n[2/3] Decompressing texture...")
    try:
        decompress_texture(
            compressed_path=compressed_output,
            output_path=decompressed_output,
            device='cuda'
        )
        print(f"✓ Decompression complete!")
    except Exception as e:
        print(f"✗ Error during decompression: {e}")
        return

    print("\n[3/3] Comparing float32 vs int8...")
    try:
        results = compare_float_vs_int8(
            compressed_path=compressed_output,
            device='cuda'
        )
        print(f"✓ Comparison complete!")
    except Exception as e:
        print(f"✗ Error during comparison: {e}")

    print("\n" + "=" * 60)
    print("Example completed!")
    print("=" * 60)


def example_custom_network():
    """Example with custom network configuration"""

    print("=" * 60)
    print("Example 2: Custom Network Configuration")
    print("=" * 60)

    input_image = "../RTXNTC/assets/materials/metal-plates/albedo.png"
    compressed_output = "example_custom_compressed.pth"

    # Create custom network config
    custom_config = NetworkConfig(
        input_channels=2,
        output_channels=3,
        hidden_layers=[128, 64, 32],  # Deeper network
        activation='silu',             # Better activation
        use_bias=True
    )

    print(f"\nCustom network config: {custom_config}")

    try:
        model, psnr = train_texture_compression(
            image_path=input_image,
            output_path=compressed_output,
            network_config=custom_config,
            training_config=TrainingConfig(
                num_epochs=150,
                learning_rate=5e-4,
                optimizer='adamw',
                device='cuda'
            ),
            latent_resolution=(48, 48),  # Higher latent resolution
            latent_channels=12            # More latent channels
        )
        print(f"\n✓ Custom compression complete! PSNR: {psnr:.2f} dB")
    except Exception as e:
        print(f"✗ Error: {e}")


if __name__ == '__main__':
    import sys

    if len(sys.argv) > 1:
        if sys.argv[1] == 'basic':
            example_basic_compression()
        elif sys.argv[1] == 'custom':
            example_custom_network()
        else:
            print("Usage: python example.py [basic|custom]")
    else:
        print("Choose an example:")
        print("  python example.py basic   - Basic compression example")
        print("  python example.py custom  - Custom network configuration")