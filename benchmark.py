#!/usr/bin/env python3
"""
MYNTC Performance Benchmark
Compare MYNTC with baseline methods (JPEG, PNG, ASTC)
"""

import sys
import argparse
import time
from pathlib import Path
from PIL import Image
import numpy as np

from config import PRESETS, TrainingConfig
from train import train_texture_compression
from inference import decompress_texture


def compute_psnr(img1_path, img2_path):
    """Compute PSNR between two images"""
    img1 = np.array(Image.open(img1_path)).astype(np.float32) / 255.0
    img2 = np.array(Image.open(img2_path)).astype(np.float32) / 255.0

    mse = np.mean((img1 - img2) ** 2)
    if mse == 0:
        return float('inf')

    psnr = 20 * np.log10(1.0 / np.sqrt(mse))
    return psnr


def get_file_size(path):
    """Get file size in bytes"""
    return Path(path).stat().st_size


def benchmark_myntc(input_image, preset, epochs, output_dir, device='cpu'):
    """Benchmark MYNTC compression"""

    print(f"\n{'='*80}")
    print(f"Benchmarking MYNTC with preset: {preset}")
    print(f"{'='*80}")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Compress
    compressed_path = output_dir / f"compressed_{preset}.pth"
    network_config = PRESETS[preset]
    training_config = TrainingConfig(
        learning_rate=1e-3,
        batch_size=16384,
        num_epochs=epochs,
        device=device
    )

    start_time = time.time()
    model, train_psnr = train_texture_compression(
        input_image,
        str(compressed_path),
        network_config,
        training_config,
        hr_resolution=None,
        lr_resolution=None,
        grid_size_scale=4,
        save_reconstructions=False
    )
    compress_time = time.time() - start_time

    # Decompress
    decompressed_path = output_dir / f"decompressed_{preset}.png"
    start_time = time.time()
    decompress_texture(
        str(compressed_path),
        str(decompressed_path),
        use_int8=False,
        device=device
    )
    decompress_time = time.time() - start_time

    # Compute metrics
    img = np.array(Image.open(input_image))
    H, W, C = img.shape
    original_size = H * W * C  # Uncompressed RGB
    compressed_size = get_file_size(compressed_path)
    compression_ratio = original_size / compressed_size
    psnr = compute_psnr(input_image, decompressed_path)
    bpp = (compressed_size * 8) / (H * W)  # Bits per pixel

    return {
        'preset': preset,
        'psnr': psnr,
        'train_psnr': train_psnr,
        'original_size': original_size,
        'compressed_size': compressed_size,
        'compression_ratio': compression_ratio,
        'bpp': bpp,
        'compress_time': compress_time,
        'decompress_time': decompress_time
    }


def benchmark_baseline(input_image, output_dir):
    """Benchmark baseline methods (JPEG, PNG)"""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    img = Image.open(input_image)
    H, W = img.size
    C = len(img.getbands())
    original_size = H * W * C

    results = []

    # JPEG at different quality levels
    for quality in [50, 75, 90, 95]:
        jpeg_path = output_dir / f"baseline_jpeg_{quality}.jpg"
        img.save(jpeg_path, 'JPEG', quality=quality)

        compressed_size = get_file_size(jpeg_path)
        psnr = compute_psnr(input_image, jpeg_path)
        bpp = (compressed_size * 8) / (H * W)

        results.append({
            'method': f'JPEG-{quality}',
            'psnr': psnr,
            'compressed_size': compressed_size,
            'compression_ratio': original_size / compressed_size,
            'bpp': bpp
        })

    # PNG
    png_path = output_dir / "baseline_png.png"
    img.save(png_path, 'PNG', compress_level=9)
    compressed_size = get_file_size(png_path)
    psnr = compute_psnr(input_image, png_path)
    bpp = (compressed_size * 8) / (H * W)

    results.append({
        'method': 'PNG',
        'psnr': psnr,
        'compressed_size': compressed_size,
        'compression_ratio': original_size / compressed_size,
        'bpp': bpp
    })

    return results


def print_results(myntc_results, baseline_results):
    """Print benchmark results"""

    print(f"\n{'='*80}")
    print("BENCHMARK RESULTS")
    print(f"{'='*80}\n")

    # MYNTC results
    print("MYNTC Results:")
    print(f"{'='*80}")
    for r in myntc_results:
        print(f"\nPreset: {r['preset']}")
        print(f"  PSNR:             {r['psnr']:.2f} dB")
        print(f"  Train PSNR:       {r['train_psnr']:.2f} dB")
        print(f"  Compressed size:  {r['compressed_size']:,} bytes ({r['compressed_size']/1024/1024:.2f} MB)")
        print(f"  Compression ratio: {r['compression_ratio']:.2f}x")
        print(f"  BPP:              {r['bpp']:.3f}")
        print(f"  Compress time:    {r['compress_time']:.1f}s")
        print(f"  Decompress time:  {r['decompress_time']:.1f}s")

    # Baseline results
    print(f"\n{'='*80}")
    print("Baseline Results:")
    print(f"{'='*80}")
    for r in baseline_results:
        print(f"\n{r['method']}:")
        print(f"  PSNR:             {r['psnr']:.2f} dB")
        print(f"  Compressed size:  {r['compressed_size']:,} bytes ({r['compressed_size']/1024/1024:.2f} MB)")
        print(f"  Compression ratio: {r['compression_ratio']:.2f}x")
        print(f"  BPP:              {r['bpp']:.3f}")

    print(f"\n{'='*80}\n")


def main():
    parser = argparse.ArgumentParser(
        description='MYNTC Performance Benchmark'
    )
    parser.add_argument(
        'input',
        type=str,
        help='Input image path'
    )
    parser.add_argument(
        '-o', '--output',
        type=str,
        default='./benchmark_results',
        help='Output directory (default: ./benchmark_results)'
    )
    parser.add_argument(
        '-p', '--presets',
        type=str,
        default='nv_small,nv_medium',
        help='MYNTC presets to test (comma-separated, default: nv_small,nv_medium)'
    )
    parser.add_argument(
        '-e', '--epochs',
        type=int,
        default=1000,
        help='Training epochs (default: 1000)'
    )
    parser.add_argument(
        '--skip-baseline',
        action='store_true',
        help='Skip baseline methods (JPEG, PNG)'
    )
    parser.add_argument(
        '-d', '--device',
        type=str,
        default='cpu',
        help='Device (default: cpu)'
    )

    args = parser.parse_args()

    # Check input
    if not Path(args.input).exists():
        print(f"Error: Input file not found: {args.input}")
        sys.exit(1)

    # Parse presets
    presets = [p.strip() for p in args.presets.split(',')]

    # Benchmark MYNTC
    myntc_results = []
    for preset in presets:
        if preset not in PRESETS:
            print(f"Warning: Unknown preset '{preset}', skipping...")
            continue

        result = benchmark_myntc(
            args.input,
            preset,
            args.epochs,
            args.output,
            args.device
        )
        myntc_results.append(result)

    # Benchmark baseline
    baseline_results = []
    if not args.skip_baseline:
        print(f"\n{'='*80}")
        print("Benchmarking baseline methods (JPEG, PNG)...")
        print(f"{'='*80}")
        baseline_results = benchmark_baseline(args.input, args.output)

    # Print results
    print_results(myntc_results, baseline_results)

    print(f"✓ Benchmark complete! Results saved to: {args.output}")


if __name__ == '__main__':
    main()
