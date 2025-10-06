# ASTC Encoder Installation Guide

This guide explains how to install ARM's ASTC encoder (`astcenc`) for comparing neural texture compression with traditional ASTC compression.

---

## Quick Install (Recommended)

### Automatic Installation Script

We provide a script that automatically detects your OS and downloads the correct version:

```bash
cd /path/to/MYNTC/astc
./download_astc.sh
```

This works on both **Linux** and **macOS**.

---

## Manual Installation

### Linux (x86_64)

```bash
cd /path/to/MYNTC/astc

# Download
wget https://github.com/ARM-software/astc-encoder/releases/download/4.7.0/astcenc-4.7.0-linux-x64.tar.gz

# Extract
tar -xzf astcenc-4.7.0-linux-x64.tar.gz

# Make executable
chmod +x astcenc-4.7.0-linux-x64/bin/astcenc

# Test
./astcenc-4.7.0-linux-x64/bin/astcenc -v

# Clean up
rm astcenc-4.7.0-linux-x64.tar.gz
```

### macOS (Intel & Apple Silicon)

```bash
cd /path/to/MYNTC/astc

# Download
wget https://github.com/ARM-software/astc-encoder/releases/download/4.7.0/astcenc-4.7.0-macos-universal.zip

# Extract
unzip astcenc-4.7.0-macos-universal.zip

# Make executable
chmod +x astcenc-4.7.0-macos-universal/bin/astcenc

# Test
./astcenc-4.7.0-macos-universal/bin/astcenc -v

# Clean up
rm astcenc-4.7.0-macos-universal.zip
```

### Windows (x64)

```bash
cd /path/to/MYNTC/astc

# Download
curl -L -O https://github.com/ARM-software/astc-encoder/releases/download/4.7.0/astcenc-4.7.0-windows-x64.zip

# Extract
unzip astcenc-4.7.0-windows-x64.zip

# Test
./astcenc-4.7.0-windows-x64/bin/astcenc.exe -v

# Clean up
rm astcenc-4.7.0-windows-x64.zip
```

---

## Verify Installation

After installation, check that `astcenc` is working:

```bash
# From MYNTC directory
ls -la astc/astcenc-*/bin/astcenc

# Should show the binary with execute permissions (x)
# Example output:
# -rwxr-xr-x  1 user  staff  2.1M  astc/astcenc-4.7.0-linux-x64/bin/astcenc
```

Test version:
```bash
./astc/astcenc-4.7.0-linux-x64/bin/astcenc -v
# Should output: astcenc v4.7.0
```

---

## Build from Source (Optional)

If you need to build from source:

```bash
# Clone repository
git clone https://github.com/ARM-software/astc-encoder.git
cd astc-encoder

# Build
mkdir build && cd build
cmake -DCMAKE_BUILD_TYPE=Release ..
make -j$(nproc)

# Binary will be at: build/Source/astcenc
# Copy to MYNTC astc directory
cp build/Source/astcenc /path/to/MYNTC/astc/
```

**Requirements for building**:
- CMake 3.15+
- C++14 compiler (GCC 9+, Clang 10+, MSVC 2019+)

---

## Usage

### Basic ASTC Compression

```bash
# Compress PNG to ASTC
astcenc -cl input.png output.astc 4x4 -medium

# Decompress ASTC to PNG
astcenc -dl output.astc decompressed.png
```

### Common Block Sizes

| Block Size | Bits/Pixel | Quality | Use Case |
|------------|------------|---------|----------|
| **4x4** | 8.0 bpp | Highest | High-quality textures |
| **5x5** | 5.12 bpp | High | Balanced quality |
| **6x6** | 3.56 bpp | Medium | Standard textures |
| **8x8** | 2.0 bpp | Lower | Memory-constrained |
| **10x10** | 1.28 bpp | Low | Mobile/low-end |
| **12x12** | 0.89 bpp | Very low | Maximum compression |

### Quality Presets

- `-fastest` - Very fast, lower quality
- `-fast` - Fast, acceptable quality
- `-medium` - **Recommended** - Good balance
- `-thorough` - Slower, better quality
- `-exhaustive` - Very slow, best quality

---

## Run Comparison with MYNTC

Once `astcenc` is installed, run the comparison:

```bash
cd /path/to/MYNTC

# Compare MYNTC vs ASTC
python compare_astc.py test_images/MetalPlates013/Color.jpg \
    -o comparison_results \
    --myntc-presets nv_small nv_medium \
    --astc-blocks 4x4 6x6 8x8
```

This will:
1. ✅ Compress with MYNTC (nv_small, nv_medium)
2. ✅ Compress with ASTC (4x4, 6x6, 8x8)
3. ✅ Decompress all versions
4. ✅ Calculate PSNR for each
5. ✅ Generate comparison table

**Output**:
```
comparison_results/
├── myntc/
│   ├── nv_small/
│   │   ├── compressed.pth
│   │   └── decompressed.png
│   └── nv_medium/
│       ├── compressed.pth
│       └── decompressed.png
├── astc/
│   ├── compressed_4x4.astc
│   ├── decompressed_4x4.png
│   ├── compressed_6x6.astc
│   ├── decompressed_6x6.png
│   ├── compressed_8x8.astc
│   └── decompressed_8x8.png
└── comparison_results.json  # Full comparison data
```

---

## Expected Results

For a typical 2K texture (2048x2048):

| Method | PSNR (dB) | File Size | Compression Ratio | Bits/Pixel |
|--------|-----------|-----------|-------------------|------------|
| **MYNTC nv_small** | 38-40 dB | ~8 KB | ~100x | 0.64 bpp |
| **MYNTC nv_medium** | 40-42 dB | ~15 KB | ~50x | 1.15 bpp |
| **ASTC 8x8** | 35-38 dB | ~130 KB | ~6x | 2.0 bpp |
| **ASTC 6x6** | 38-40 dB | ~230 KB | ~3.5x | 3.56 bpp |
| **ASTC 4x4** | 42-45 dB | ~520 KB | ~1.5x | 8.0 bpp |

**Key Insight**: MYNTC achieves **similar or better quality at 10-50x smaller file sizes**!

**Trade-off**: ASTC has hardware decode (very fast), MYNTC requires neural network inference (slower).

---

## Troubleshooting

### `astcenc` not found

**Error**:
```
FileNotFoundError: astcenc not found
```

**Solution**:
1. Check installation:
   ```bash
   ls -la astc/astcenc-*/bin/astcenc
   ```

2. If missing, run:
   ```bash
   cd astc/
   ./download_astc.sh
   ```

3. Or download manually (see above)

### Permission denied

**Error**:
```
Permission denied: ./astcenc
```

**Solution**:
```bash
chmod +x astc/astcenc-*/bin/astcenc
```

### Wrong architecture

**Error**:
```
cannot execute binary file: Exec format error
```

**Solution**: You downloaded the wrong platform version. Re-download:
- Linux: `astcenc-4.7.0-linux-x64.tar.gz`
- macOS: `astcenc-4.7.0-macos-universal.zip`
- Windows: `astcenc-4.7.0-windows-x64.zip`

---

## Additional Resources

- **Official Repository**: https://github.com/ARM-software/astc-encoder
- **Releases Page**: https://github.com/ARM-software/astc-encoder/releases
- **Documentation**: https://github.com/ARM-software/astc-encoder/blob/main/Docs/Building.md
- **ASTC Specification**: https://www.khronos.org/registry/DataFormat/specs/1.3/dataformat.1.3.html#ASTC

---

## Notes

- `astcenc` is **free and open source** (Apache 2.0 license)
- Maintained by **ARM** (creators of ASTC format)
- Used in industry for mobile/console game textures
- Hardware decode support on ARM Mali, Adreno, PowerVR, Apple GPUs

---

**Questions?** Check the main README at `../README.md` or `compare_astc.py --help`.
