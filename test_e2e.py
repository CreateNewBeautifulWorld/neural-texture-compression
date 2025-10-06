#!/usr/bin/env python3
"""
End-to-End Test Script for MYNTC
Tests compression → decompression → quality measurement (PSNR)
Works on CPU/Mac without GPU
"""

import sys
import argparse
import torch
from pathlib import Path
from PIL import Image
import numpy as np

from config import PRESETS, TrainingConfig
from train import train_texture_compression
from inference import decompress_texture


def compute_psnr_images(img1_path, img2_path):
    """
    Compute PSNR between two images using numpy

    Args:
        img1_path: Path to first image
        img2_path: Path to second image

    Returns:
        PSNR value in dB
    """
    img1 = np.array(Image.open(img1_path)).astype(np.float32) / 255.0
    img2 = np.array(Image.open(img2_path)).astype(np.float32) / 255.0

    mse = np.mean((img1 - img2) ** 2)
    if mse == 0:
        return float('inf')

    psnr = 20 * np.log10(1.0 / np.sqrt(mse))
    return psnr


def run_compression_test(
    input_image,
    output_dir,
    preset='nv_medium',
    num_epochs=1000,
    device='cpu',
    use_mipmap=False
):
    """
    Run end-to-end compression test

    Args:
        input_image: Path to input image
        output_dir: Output directory for results
        preset: Network preset (nv_small, nv_medium, nv_large, etc.)
        num_epochs: Number of training epochs
        device: 'cpu', 'cuda', or 'mps' (Mac)
    """

    print("=" * 80)
    print("MYNTC End-to-End Compression Test")
    print("=" * 80)
    print(f"Input image: {input_image}")
    print(f"Preset: {preset}")
    print(f"Epochs: {num_epochs}")
    print(f"Device: {device}")
    print("=" * 80)

    # Create output directory
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Get preset configuration
    if preset not in PRESETS:
        print(f"Error: Unknown preset '{preset}'")
        print(f"Available presets: {list(PRESETS.keys())}")
        return

    network_config = PRESETS[preset]
    training_config = TrainingConfig(
        learning_rate=1e-3,
        num_epochs=num_epochs,
        device=device
    )

    # Step 1: Compress (train)
    print("\n[Step 1/3] Training compression model...")
    compressed_path = output_dir / "compressed.pth"

    model, train_psnr = train_texture_compression(
        input_image,
        str(compressed_path),
        network_config,
        training_config,
        hr_resolution=None,  # Auto-calculate based on image size
        lr_resolution=None,  # Auto-calculate (HR/4)
        grid_size_scale=4,   # gridSizeScale=4 (default, can be 2/4/8)
        save_reconstructions=True,
        use_mipmap=use_mipmap
    )

    print(f"✓ Compression complete. Training PSNR: {train_psnr:.2f} dB")

    # Step 2: Decompress (inference)
    print("\n[Step 2/3] Decompressing texture...")
    decompressed_path = output_dir / "decompressed.png"

    decompress_texture(
        str(compressed_path),
        str(decompressed_path),
        use_int8=False,
        device=device
    )

    print(f"✓ Decompression complete")

    # Step 3: Measure quality (PSNR)
    print("\n[Step 3/3] Computing quality metrics...")
    psnr = compute_psnr_images(input_image, decompressed_path)

    print(f"✓ PSNR (input vs decompressed): {psnr:.2f} dB")

    # Step 4: Test Int8 quantized version
    print("\n[Step 4/4] Testing Int8 quantized inference...")
    int8_decompressed_path = output_dir / "decompressed_int8.png"
    int8_compressed_path = str(compressed_path).replace('.pth', '_int8.pth')

    if Path(int8_compressed_path).exists():
        decompress_texture(
            str(compressed_path),
            str(int8_decompressed_path),
            use_int8=True,
            device=device
        )

        psnr_int8 = compute_psnr_images(input_image, int8_decompressed_path)
        print(f"✓ PSNR (Int8): {psnr_int8:.2f} dB")

        # Difference between float32 and int8
        psnr_diff = compute_psnr_images(decompressed_path, int8_decompressed_path)
        print(f"✓ PSNR difference (Float32 vs Int8): {psnr_diff:.2f} dB")

    # Summary
    print("\n" + "=" * 80)
    print("Test Summary")
    print("=" * 80)
    print(f"Input image:        {input_image}")
    print(f"Preset:             {preset}")
    print(f"Training epochs:    {num_epochs}")
    print(f"Training PSNR:      {train_psnr:.2f} dB")
    print(f"Final PSNR:         {psnr:.2f} dB")

    # Get file sizes
    # Load image to get true uncompressed size (not JPG/PNG size)
    from PIL import Image
    import numpy as np
    img = np.array(Image.open(input_image))
    H, W, C = img.shape
    uncompressed_size = H * W * C  # Raw RGB bytes
    input_file_size = Path(input_image).stat().st_size
    compressed_size = Path(compressed_path).stat().st_size
    compression_ratio = uncompressed_size / compressed_size

    print(f"\nFile sizes:")
    print(f"  Original (raw RGB): {uncompressed_size:,} bytes ({uncompressed_size/1024/1024:.2f} MB)")
    print(f"  Original (file):    {input_file_size:,} bytes ({input_file_size/1024/1024:.2f} MB)")
    print(f"  Compressed:         {compressed_size:,} bytes ({compressed_size/1024/1024:.2f} MB)")
    print(f"  Compression ratio:  {compression_ratio:.2f}x (vs raw RGB)")
    print("=" * 80)

    print(f"\n✓ All outputs saved to: {output_dir}")

    return {
        'psnr': psnr,
        'train_psnr': train_psnr,
        'compression_ratio': compression_ratio,
        'compressed_size': compressed_size
    }


def main():
    parser = argparse.ArgumentParser(
        description='End-to-end compression test for MYNTC'
    )
    parser.add_argument(
        'input',
        type=str,
        help='Input image path'
    )
    parser.add_argument(
        '-o', '--output',
        type=str,
        default='./output',
        help='Output directory (default: ./output)'
    )
    parser.add_argument(
        '-p', '--preset',
        type=str,
        default='nv_medium',
        choices=list(PRESETS.keys()),
        help='Network preset (default: nv_medium)'
    )
    parser.add_argument(
        '-e', '--epochs',
        type=int,
        default=1000,
        help='Number of training epochs (default: 1000)'
    )
    parser.add_argument(
        '-d', '--device',
        type=str,
        default='cpu',
        choices=['cpu', 'cuda', 'mps'],
        help='Device to use (default: cpu)'
    )
    parser.add_argument(
        '--use-mipmap',
        action='store_true',
        help='Enable mipmap multi-resolution training (matching NV)'
    )

    args = parser.parse_args()

    # Check if input exists
    if not Path(args.input).exists():
        print(f"Error: Input file not found: {args.input}")
        sys.exit(1)

    # Run test
    run_compression_test(
        args.input,
        args.output,
        preset=args.preset,
        num_epochs=args.epochs,
        device=args.device,
        use_mipmap=args.use_mipmap
    )


if __name__ == '__main__':
    main()
