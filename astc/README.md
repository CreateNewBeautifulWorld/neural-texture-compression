# ASTC Integration for MYNTC

This directory contains ASTC (Adaptive Scalable Texture Compression) integration for comparing with neural texture compression.

## ARM astcenc

The official ARM ASTC encoder/decoder can be downloaded from:
- **GitHub**: https://github.com/ARM-software/astc-encoder
- **Releases**: https://github.com/ARM-software/astc-encoder/releases

### Installation

#### Option 1: Download Pre-built Binary (Recommended)

**macOS (ARM64/Intel)**:
```bash
cd astc/
# Download latest release (replace VERSION with actual version, e.g., 4.7.0)
wget https://github.com/ARM-software/astc-encoder/releases/download/4.7.0/astcenc-4.7.0-macos-universal.zip
unzip astcenc-4.7.0-macos-universal.zip
chmod +x astcenc-*/bin/astcenc
```

**Linux (x86_64)**:
```bash
cd astc/
wget https://github.com/ARM-software/astc-encoder/releases/download/4.7.0/astcenc-4.7.0-linux-x64.tar.gz
tar -xzf astcenc-4.7.0-linux-x64.tar.gz
chmod +x astcenc-*/bin/astcenc
```

#### Option 2: Build from Source

```bash
git clone https://github.com/ARM-software/astc-encoder.git
cd astc-encoder
mkdir build
cd build
cmake -DCMAKE_BUILD_TYPE=Release ..
make -j8
# Binary will be in build/Source/
```

### Usage

#### Compress texture to ASTC
```bash
# Format: astcenc -cl <input> <output> <blocksize> <quality>
astcenc -cl input.png output.astc 4x4 -medium
```

Common block sizes:
- `4x4` - 8 bpp (highest quality, largest size)
- `5x5` - 5.12 bpp
- `6x6` - 3.56 bpp
- `8x8` - 2 bpp (lowest quality, smallest size)

Quality presets:
- `-fastest` - Fast compression
- `-fast` - Fast compression, better quality
- `-medium` - Medium quality (recommended)
- `-thorough` - High quality
- `-exhaustive` - Highest quality (very slow)

#### Decompress ASTC to PNG
```bash
astcenc -dl output.astc decompressed.png
```

#### Compare with original (using ImageMagick)
```bash
# Calculate PSNR
compare -metric PSNR input.png decompressed.png null:
```

## ASTC Comparison Script

Use `compare_astc.py` to compare MYNTC with ASTC:

```bash
python compare_astc.py <input_image> -o results/
```

This will:
1. Compress with MYNTC (multiple presets)
2. Compress with ASTC (multiple block sizes)
3. Decompress both
4. Compare PSNR and file sizes
5. Generate comparison report

## Expected Performance

Based on NVIDIA's paper, neural texture compression should achieve:

| Method | Bits per pixel | PSNR | Compression Ratio |
|--------|----------------|------|-------------------|
| ASTC 8x8 | 2.0 bpp | 35-38 dB | ~12:1 |
| ASTC 6x6 | 3.56 bpp | 38-41 dB | ~7:1 |
| ASTC 4x4 | 8.0 bpp | 42-45 dB | ~3:1 |
| MYNTC (nv_small) | 0.64 bpp | 38-42 dB | ~40:1 |
| MYNTC (nv_medium) | 1.15 bpp | 40-44 dB | ~22:1 |

**Note**: MYNTC achieves better PSNR at much smaller file sizes, but requires decompression via neural network inference (slower than ASTC hardware decode).
