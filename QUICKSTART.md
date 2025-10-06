# MYNTC Quick Start Guide

**5分钟快速开始** - 从零到运行第一个测试

---

## 前提条件

已安装：
- [uv](https://github.com/astral-sh/uv) (推荐) 或 Python 3.8+

---

## 步骤1: 安装依赖 (30秒)

```bash
cd /path/to/MYNTC

# 使用uv (推荐)
uv venv
source .venv/bin/activate  # Mac/Linux
uv pip install -r requirements.txt

# 或者使用pip
pip install -r requirements.txt
```

---

## 步骤2: 运行第一个测试 (2-5分钟)

```bash
# 使用uv run (无需激活venv)
uv run test_e2e.py test_images/MetalPlates013/Color.jpg -o output/ -p nv_medium -e 1000

# 或者已激活venv
python test_e2e.py test_images/MetalPlates013/Color.jpg -o output/ -p nv_medium -e 1000
```

**这会做什么**:
1. ✅ 训练神经网络压缩模型 (1000 epochs, ~2-5分钟)
2. ✅ 压缩图片到 `output/compressed.pth`
3. ✅ 解压回PNG: `output/decompressed.png`
4. ✅ 计算PSNR质量指标
5. ✅ 保存Float32和Int8两个版本

**预期输出**:
```
Using device: cpu
Training PSNR: 38-42 dB
Final PSNR: 38-42 dB
Compression ratio: 40-80x
```

---

## 步骤3: 查看结果

```bash
ls -lh output/

# 输出:
# compressed.pth           ~15 KB   (Float32模型)
# compressed_int8.pth      ~8 KB    (Int8量化)
# decompressed.png         ~800 KB  (解压结果)
# decompressed_int8.png    ~800 KB  (Int8解压)
# reconstruction_final.png ~800 KB  (训练最终结果)
```

**对比原图**:
```bash
# 原图
ls -lh test_images/MetalPlates013/Color.jpg
# ~800 KB

# 压缩后
ls -lh output/compressed.pth
# ~15 KB (50x压缩!)
```

---

## 常用命令

### 快速测试 (500 epochs, ~1分钟)
```bash
uv run test_e2e.py test_images/MetalPlates013/Color.jpg -o quick_test/ -p nv_small -e 500
```

### 高质量测试 (2000 epochs, ~10分钟)
```bash
uv run test_e2e.py test_images/MetalPlates013/Color.jpg -o high_quality/ -p nv_large -e 2000
```

### 测试不同preset
```bash
# Small (最快)
uv run test_e2e.py test_images/MetalPlates013/Color.jpg -o results/small -p nv_small -e 1000

# Medium (推荐)
uv run test_e2e.py test_images/MetalPlates013/Color.jpg -o results/medium -p nv_medium -e 1000

# Large (最高质量)
uv run test_e2e.py test_images/MetalPlates013/Color.jpg -o results/large -p nv_large -e 1000
```

### 使用GPU加速 (如果有)
```bash
uv run test_e2e.py test_images/MetalPlates013/Color.jpg -o output/ -p nv_medium -e 1000 -d cuda
```

---

## 对比ASTC (可选)

### 1. 安装ASTC encoder

```bash
cd astc/
./download_astc.sh  # 自动下载适合你系统的版本

# 或手动下载 (Linux)
wget https://github.com/ARM-software/astc-encoder/releases/download/4.7.0/astcenc-4.7.0-linux-x64.tar.gz
tar -xzf astcenc-4.7.0-linux-x64.tar.gz
chmod +x astcenc-4.7.0-linux-x64/bin/astcenc
cd ..
```

### 2. 运行对比

```bash
uv run compare_astc.py test_images/MetalPlates013/Color.jpg -o comparison/
```

**结果示例**:
```
MYNTC Results:
nv_small       38.5 dB      8,192 bytes       100.0x     0.64 bpp
nv_medium      40.2 dB      15,360 bytes      52.0x      1.15 bpp

ASTC Results:
8x8            36.8 dB      131,072 bytes     6.1x       2.0 bpp
6x6            39.1 dB      229,376 bytes     3.5x       3.56 bpp
4x4            43.2 dB      524,288 bytes     1.5x       8.0 bpp
```

**关键发现**: MYNTC在更小文件下实现相似或更好的质量！

---

## 测试其他图片

```bash
# 测试Paving Stones
uv run test_e2e.py test_images/PavingStones070/Color.jpg -o results/paving/ -p nv_medium -e 1000

# 测试Tiles
uv run test_e2e.py test_images/Tiles135D/Color.jpg -o results/tiles/ -p nv_medium -e 1000

# 测试自己的图片
uv run test_e2e.py /path/to/your/image.png -o results/custom/ -p nv_medium -e 1000
```

---

## 理解输出

### 训练过程
```
Epoch [100/1000] Loss: 0.002345, PSNR: 35.2 dB
Epoch [200/1000] Loss: 0.001234, PSNR: 37.8 dB
...
Epoch [1000/1000] Loss: 0.000456, PSNR: 40.1 dB
```

- **Loss**: 越低越好 (通常 < 0.001)
- **PSNR**: 越高越好 (35-45 dB为良好范围)

### 最终结果
```
Training PSNR: 40.1 dB    # 训练时的质量
Final PSNR: 39.8 dB       # 解压后vs原图的质量
Compression ratio: 52.3x  # 压缩比
```

### PSNR质量参考
- **> 40 dB**: 优秀 (视觉无损)
- **35-40 dB**: 良好 (轻微可见差异)
- **30-35 dB**: 可接受 (明显但可用)
- **< 30 dB**: 较差 (明显失真)

---

## Troubleshooting

### 问题: `command not found: python`
**解决**: 使用 `uv run` 代替 `python`:
```bash
uv run test_e2e.py ...
```

### 问题: 训练太慢
**解决**: 减少epochs或用GPU:
```bash
# 减少epochs
uv run test_e2e.py ... -e 500

# 使用GPU (如果有)
uv run test_e2e.py ... -d cuda
```

### 问题: PSNR很低 (< 30 dB)
**解决**: 增加epochs或用更大的preset:
```bash
uv run test_e2e.py ... -p nv_large -e 2000
```

### 问题: 内存不足
**解决**: 用更小的preset:
```bash
uv run test_e2e.py ... -p nv_small
```

---

## 下一步

完成快速开始后，查看：

- **README.md** - 完整文档和高级用法
- **ARCHITECTURE.md** - 详细技术文档
- **TESTING_GUIDE.md** - 测试指南

---

## 常见工作流

### 研究实验
```bash
# 测试不同配置
for preset in nv_small nv_medium nv_large; do
    uv run test_e2e.py input.png -o results/$preset -p $preset -e 1000
done
```

### 批量处理
```bash
# 压缩文件夹中所有PNG
for img in test_images/*/*.jpg; do
    basename=$(basename "$img" .jpg)
    uv run test_e2e.py "$img" -o "batch/$basename" -p nv_medium -e 1000
done
```

### 性能测试
```bash
# 不同epochs对比
for epochs in 500 1000 2000 5000; do
    uv run test_e2e.py input.png -o "epochs_$epochs" -p nv_medium -e $epochs
done
```

---

**时间估算** (CPU, nv_medium, 1000 epochs):
- 512x512图片: ~1分钟
- 1024x1024图片: ~2分钟
- 2048x2048图片: ~5分钟
- 4096x4096图片: ~15分钟

**GPU加速** (CUDA): 快5-10倍

---

祝实验顺利！🚀
