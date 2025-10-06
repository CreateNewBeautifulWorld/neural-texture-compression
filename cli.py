#!/usr/bin/env python3
"""
My Neural Texture Compression (MYNTC) - Command Line Interface
Simplified neural texture compression tool
"""

import argparse
import sys
from pathlib import Path

from config import NetworkConfig, TrainingConfig, PRESETS
from train import train_texture_compression
from inference import decompress_texture, compare_float_vs_int8


def compress_command(args):
    """Compress texture(s) using neural network"""

    print("=" * 60)
    print("MYNTC - Neural Texture Compression")
    print("=" * 60)

    # Setup network config from preset
    network_config = PRESETS[args.preset]
    print(f"Using preset: {args.preset}")
    print(f"Network: {network_config}")

    # Setup training config
    training_config = TrainingConfig(
        learning_rate=args.lr,
        batch_size=args.batch_size,
        num_epochs=args.epochs,
        optimizer=args.optimizer,
        loss_function=args.loss,
        save_interval=args.save_interval,
        device=args.device
    )
    print(f"Training: {training_config}")

    # Train and compress with auto grid calculation
    model, psnr = train_texture_compression(
        image_path=args.input,
        output_path=args.output,
        network_config=network_config,
        training_config=training_config,
        hr_resolution=None,  # Auto-calculate based on image size
        lr_resolution=None,  # Auto-calculate (HR/4)
        grid_size_scale=args.grid_scale,
        save_reconstructions=args.save_reconstructions
    )

    print(f"\n✓ Compression complete! PSNR: {psnr:.2f} dB")
    print(f"✓ Compressed texture saved to: {args.output}")


def decompress_command(args):
    """Decompress neural compressed texture"""

    print("=" * 60)
    print("MYNTC - Decompressing Texture")
    print("=" * 60)

    # Parse target resolution if provided
    target_resolution = None
    if args.resolution:
        if ',' in args.resolution:
            h, w = map(int, args.resolution.split(','))
            target_resolution = (h, w)
        else:
            size = int(args.resolution)
            target_resolution = (size, size)

    decompress_texture(
        compressed_path=args.input,
        output_path=args.output,
        target_resolution=target_resolution,
        use_int8=args.int8,
        device=args.device
    )

    print(f"\n✓ Decompression complete!")
    print(f"✓ Texture saved to: {args.output}")


def compare_command(args):
    """Compare float32 vs int8 inference quality"""

    print("=" * 60)
    print("MYNTC - Comparing Float32 vs Int8")
    print("=" * 60)

    results = compare_float_vs_int8(
        compressed_path=args.input,
        output_dir=args.output_dir,
        device=args.device
    )

    if results:
        print(f"\n✓ Comparison complete!")


def main():
    parser = argparse.ArgumentParser(
        description='My Neural Texture Compression (MYNTC) - Simplified NTC Tool',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Compress a texture
  python cli.py compress input.png -o compressed.pth --preset medium --epochs 200

  # Compress with custom network
  python cli.py compress input.png -o compressed.pth --layers 128,64,32 --activation silu

  # Decompress texture
  python cli.py decompress compressed.pth -o output.png

  # Decompress with different resolution
  python cli.py decompress compressed.pth -o output.png --resolution 1024,1024

  # Compare float32 vs int8 inference
  python cli.py compare compressed.pth
        """
    )

    subparsers = parser.add_subparsers(dest='command', help='Command to run')

    # Compress command
    compress_parser = subparsers.add_parser('compress', help='Compress texture')
    compress_parser.add_argument('input', help='Input texture image path')
    compress_parser.add_argument('-o', '--output', required=True, help='Output compressed file (.pth)')

    # Network architecture
    compress_parser.add_argument('-p', '--preset',
                                 choices=list(PRESETS.keys()),
                                 default='nv_medium',
                                 help='Use preset network configuration (default: nv_medium)')
    compress_parser.add_argument('--grid-scale', type=int, default=4,
                                 choices=[2, 4, 8, 16, 32],
                                 help='Grid size scale (gridSizeScale): HR_grid = image_size / scale')

    # Training parameters
    compress_parser.add_argument('-e', '--epochs', type=int, default=50000,
                                 help='Number of training epochs (default: 50000)')
    compress_parser.add_argument('--lr', type=float, default=1e-3,
                                 help='MLP learning rate (Grid LR = 20×MLP)')
    compress_parser.add_argument('--batch-size', type=int, default=16384,
                                 help='Batch size in pixels (default: 16K)')
    compress_parser.add_argument('--optimizer', default='adam',
                                 choices=['adam', 'adamw', 'sgd'],
                                 help='Optimizer (default: adam)')
    compress_parser.add_argument('--loss', default='mse',
                                 choices=['mse', 'l1'],
                                 help='Loss function (default: mse)')
    compress_parser.add_argument('--save-interval', type=int, default=2000,
                                 help='Interval to save reconstructions (default: 2000)')
    compress_parser.add_argument('--no-save-reconstructions', dest='save_reconstructions',
                                 action='store_false',
                                 help='Do not save reconstruction images')
    compress_parser.add_argument('--device', default='cpu',
                                 help='Device to use (cuda/cpu/mps, default: cpu)')

    # Decompress command
    decompress_parser = subparsers.add_parser('decompress', help='Decompress texture')
    decompress_parser.add_argument('input', help='Input compressed file (.pth)')
    decompress_parser.add_argument('-o', '--output', required=True, help='Output image path')
    decompress_parser.add_argument('--resolution', help='Target resolution (e.g., "512" or "512,512")')
    decompress_parser.add_argument('--int8', action='store_true', help='Use int8 quantized inference')
    decompress_parser.add_argument('--device', default='cuda', help='Device to use (cuda/cpu)')

    # Compare command
    compare_parser = subparsers.add_parser('compare', help='Compare float32 vs int8 quality')
    compare_parser.add_argument('input', help='Input compressed file (.pth)')
    compare_parser.add_argument('--output-dir', help='Directory to save comparison images')
    compare_parser.add_argument('--device', default='cuda', help='Device to use (cuda/cpu)')

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(1)

    try:
        if args.command == 'compress':
            compress_command(args)
        elif args.command == 'decompress':
            decompress_command(args)
        elif args.command == 'compare':
            compare_command(args)
    except Exception as e:
        print(f"\n✗ Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == '__main__':
    main()