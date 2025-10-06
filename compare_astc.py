#!/usr/bin/env python3
"""
ASTC vs MYNTC Comparison Script
Compares neural texture compression with ARM ASTC encoder
"""

import sys
import argparse
import subprocess
from pathlib import Path
import time
import json
from PIL import Image
import numpy as np

from config import PRESETS
from test_e2e import run_compression_test, compute_psnr_images


def find_astc_encoder():
    """
    Find astcenc binary in system PATH or local astc/ directory

    Returns:
        Path to astcenc binary or None if not found
    """
    # Check local astc directory first
    local_paths = list(Path('astc').glob('**/astcenc'))
    if local_paths:
        return str(local_paths[0])

    # Check system PATH
    try:
        result = subprocess.run(
            ['which', 'astcenc'],
            capture_output=True,
            text=True
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except:
        pass

    return None


def compress_with_astc(input_image, output_astc, block_size='4x4', quality='medium'):
    """
    Compress image with ASTC encoder

    Args:
        input_image: Path to input image
        output_astc: Path to output ASTC file
        block_size: Block size (e.g., '4x4', '6x6', '8x8')
        quality: Quality preset ('fastest', 'fast', 'medium', 'thorough', 'exhaustive')

    Returns:
        Compression time in seconds
    """
    astcenc = find_astc_encoder()
    if not astcenc:
        raise FileNotFoundError(
            "astcenc not found. Please install from:\n"
            "https://github.com/ARM-software/astc-encoder/releases\n"
            "See astc/README.md for instructions."
        )

    cmd = [
        astcenc,
        '-cl',  # Compress LDR
        str(input_image),
        str(output_astc),
        block_size,
        f'-{quality}'
    ]

    print(f"Running: {' '.join(cmd)}")

    start_time = time.time()
    result = subprocess.run(cmd, capture_output=True, text=True)
    end_time = time.time()

    if result.returncode != 0:
        print(f"ASTC compression failed:")
        print(result.stderr)
        raise RuntimeError("ASTC compression failed")

    return end_time - start_time


def decompress_astc(input_astc, output_image):
    """
    Decompress ASTC file to PNG

    Args:
        input_astc: Path to ASTC file
        output_image: Path to output PNG

    Returns:
        Decompression time in seconds
    """
    astcenc = find_astc_encoder()
    if not astcenc:
        raise FileNotFoundError("astcenc not found")

    cmd = [
        astcenc,
        '-dl',  # Decompress LDR
        str(input_astc),
        str(output_image)
    ]

    print(f"Running: {' '.join(cmd)}")

    start_time = time.time()
    result = subprocess.run(cmd, capture_output=True, text=True)
    end_time = time.time()

    if result.returncode != 0:
        print(f"ASTC decompression failed:")
        print(result.stderr)
        raise RuntimeError("ASTC decompression failed")

    return end_time - start_time


def run_astc_test(input_image, output_dir, block_sizes=None, quality='medium'):
    """
    Run ASTC compression tests with multiple block sizes

    Args:
        input_image: Path to input image
        output_dir: Output directory
        block_sizes: List of block sizes to test (default: ['4x4', '6x6', '8x8'])
        quality: Quality preset

    Returns:
        Dictionary of results
    """
    if block_sizes is None:
        block_sizes = ['4x4', '6x6', '8x8']

    output_dir = Path(output_dir) / 'astc'
    output_dir.mkdir(parents=True, exist_ok=True)

    results = {}

    for block_size in block_sizes:
        print(f"\n{'='*80}")
        print(f"ASTC Test: {block_size} @ {quality}")
        print(f"{'='*80}")

        # Compress
        astc_file = output_dir / f"compressed_{block_size}.astc"
        compress_time = compress_with_astc(
            input_image, astc_file, block_size, quality
        )

        # Decompress
        decompressed_file = output_dir / f"decompressed_{block_size}.png"
        decompress_time = decompress_astc(astc_file, decompressed_file)

        # Compute PSNR
        psnr = compute_psnr_images(input_image, decompressed_file)

        # Get file sizes
        input_size = Path(input_image).stat().st_size
        compressed_size = astc_file.stat().st_size
        compression_ratio = input_size / compressed_size

        # Calculate bpp (bits per pixel)
        img = Image.open(input_image)
        total_pixels = img.width * img.height
        bpp = (compressed_size * 8) / total_pixels

        results[block_size] = {
            'psnr': psnr,
            'input_size': input_size,
            'compressed_size': compressed_size,
            'compression_ratio': compression_ratio,
            'bpp': bpp,
            'compress_time': compress_time,
            'decompress_time': decompress_time
        }

        print(f"\nResults for {block_size}:")
        print(f"  PSNR:              {psnr:.2f} dB")
        print(f"  Compressed size:   {compressed_size:,} bytes")
        print(f"  Compression ratio: {compression_ratio:.2f}x")
        print(f"  Bits per pixel:    {bpp:.2f} bpp")
        print(f"  Compress time:     {compress_time:.2f}s")
        print(f"  Decompress time:   {decompress_time:.4f}s")

    return results


def run_comparison(input_image, output_dir, myntc_presets=None, astc_blocks=None):
    """
    Run full comparison between MYNTC and ASTC

    Args:
        input_image: Path to input image
        output_dir: Output directory
        myntc_presets: List of MYNTC presets to test
        astc_blocks: List of ASTC block sizes to test

    Returns:
        Comparison results dictionary
    """
    if myntc_presets is None:
        myntc_presets = ['nv_small', 'nv_medium']

    if astc_blocks is None:
        astc_blocks = ['4x4', '6x6', '8x8']

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "="*80)
    print("MYNTC vs ASTC Comparison")
    print("="*80)
    print(f"Input image: {input_image}")
    print(f"MYNTC presets: {myntc_presets}")
    print(f"ASTC block sizes: {astc_blocks}")
    print("="*80)

    results = {
        'input_image': str(input_image),
        'myntc': {},
        'astc': {}
    }

    # Test MYNTC
    print("\n" + "="*80)
    print("Testing MYNTC...")
    print("="*80)

    for preset in myntc_presets:
        print(f"\nTesting MYNTC preset: {preset}")
        myntc_dir = output_dir / 'myntc' / preset
        result = run_compression_test(
            input_image,
            str(myntc_dir),
            preset=preset,
            num_epochs=1000,
            device='cpu'
        )
        results['myntc'][preset] = result

    # Test ASTC
    print("\n" + "="*80)
    print("Testing ASTC...")
    print("="*80)

    astc_results = run_astc_test(
        input_image,
        output_dir,
        block_sizes=astc_blocks,
        quality='medium'
    )
    results['astc'] = astc_results

    # Generate comparison report
    print("\n" + "="*80)
    print("Comparison Summary")
    print("="*80)

    print("\nMYNTC Results:")
    print(f"{'Preset':<15} {'PSNR (dB)':<12} {'Size (bytes)':<15} {'Ratio':<10} {'BPP':<10}")
    print("-" * 70)
    for preset, res in results['myntc'].items():
        img = Image.open(input_image)
        total_pixels = img.width * img.height
        bpp = (res['compressed_size'] * 8) / total_pixels
        print(f"{preset:<15} {res['psnr']:<12.2f} {res['compressed_size']:<15,} "
              f"{res['compression_ratio']:<10.2f} {bpp:<10.2f}")

    print("\nASTC Results:")
    print(f"{'Block Size':<15} {'PSNR (dB)':<12} {'Size (bytes)':<15} {'Ratio':<10} {'BPP':<10}")
    print("-" * 70)
    for block_size, res in results['astc'].items():
        print(f"{block_size:<15} {res['psnr']:<12.2f} {res['compressed_size']:<15,} "
              f"{res['compression_ratio']:<10.2f} {res['bpp']:<10.2f}")

    # Save results to JSON
    results_file = output_dir / 'comparison_results.json'
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n✓ Comparison complete! Results saved to {results_file}")

    return results


def main():
    parser = argparse.ArgumentParser(
        description='Compare MYNTC with ASTC compression'
    )
    parser.add_argument(
        'input',
        type=str,
        help='Input image path'
    )
    parser.add_argument(
        '-o', '--output',
        type=str,
        default='./comparison_results',
        help='Output directory (default: ./comparison_results)'
    )
    parser.add_argument(
        '--myntc-presets',
        type=str,
        nargs='+',
        default=['nv_small', 'nv_medium'],
        help='MYNTC presets to test (default: nv_small nv_medium)'
    )
    parser.add_argument(
        '--astc-blocks',
        type=str,
        nargs='+',
        default=['4x4', '6x6', '8x8'],
        help='ASTC block sizes to test (default: 4x4 6x6 8x8)'
    )

    args = parser.parse_args()

    # Check if input exists
    if not Path(args.input).exists():
        print(f"Error: Input file not found: {args.input}")
        sys.exit(1)

    # Check if astcenc is available
    if not find_astc_encoder():
        print("Error: astcenc not found.")
        print("Please install from: https://github.com/ARM-software/astc-encoder/releases")
        print("See astc/README.md for instructions.")
        sys.exit(1)

    # Run comparison
    run_comparison(
        args.input,
        args.output,
        myntc_presets=args.myntc_presets,
        astc_blocks=args.astc_blocks
    )


if __name__ == '__main__':
    main()
