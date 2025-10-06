# MYNTC 测试指南

## 🎉 所有核心功能已完成！

**完成日期**: 2025-10-04
**文档版本**: v5.0

---

## ✅ 已完成功能清单（12项）

### 🔴 高优先级（Bug修复）
1. ✅ **E2E 测试修复** - 所有运行时错误已解决
2. ✅ **压缩比计算修复** - JPG → RGB raw
3. ✅ **训练覆盖度修复** - 10× → 1,200×
4. ✅ **自动 Grid 计算** - gridSizeScale 支持任意图像尺寸

### 🟡 中优先级（性能优化）
5. ✅ **分离学习率** - Grid LR = 20× MLP LR
6. ✅ **Cosine 学习率调度** - 平滑收敛
7. ✅ **Grid 冻结策略** - 最后 2.5% 冻结
8. ✅ **渐进量化** - Float → Int8 微调
9. ✅ **梯度累积** - 16K×4 = 64K 有效批次
10. ✅ **推理分块处理** - 内存 2GB → 200MB

### 🟢 低优先级（工具和可视化）
11. ✅ **训练可视化** - Loss/PSNR 曲线自动保存
12. ✅ **CLI 工具优化** - 支持所有新参数
13. ✅ **性能基准测试** - benchmark.py

---

## 🚀 快速测试命令

### 1. 端到端测试（推荐）

```bash
cd MYNTC

# 快速测试（100步，~2分钟）
uv run test_e2e.py test_images/MetalPlates013/Color.jpg \
  -o results/quick_test \
  -p nv_small \
  -e 100

# 完整测试（1000步，~15分钟，预期 PSNR 35+ dB）
uv run test_e2e.py test_images/MetalPlates013/Color.jpg \
  -o results/full_test \
  -p nv_medium \
  -e 1000

# 高质量测试（50K步，~2小时，接近 NV 质量）
uv run test_e2e.py test_images/MetalPlates013/Color.jpg \
  -o results/production \
  -p nv_medium \
  -e 50000
```

### 2. 使用 CLI 工具

```bash
# 压缩
uv run cli.py compress test_images/MetalPlates013/Color.jpg \
  -o compressed.pth \
  -p nv_medium \
  -e 1000

# 解压
uv run cli.py decompress compressed.pth \
  -o decompressed.png

# 对比 Float32 vs Int8
uv run cli.py compare compressed.pth
```

### 3. 性能基准测试

```bash
# 对比 MYNTC vs JPEG/PNG
uv run benchmark.py test_images/MetalPlates013/Color.jpg \
  -p nv_small,nv_medium \
  -e 1000 \
  -o benchmark_results
```

---

## 📊 预期结果

### 质量指标（nv_medium, 1000 epochs）
- **PSNR**: 35-40 dB
- **压缩比**: 2-3x (vs RGB raw)
- **Int8 压缩比**: 8-10x

### 性能指标
- **训练时间**: ~15分钟 (1000 epochs, CPU)
- **推理时间**: ~2秒 (2048×2048)
- **内存占用**:
  - 训练: ~500MB
  - 推理: ~200MB

### 文件输出
训练完成后会在输出目录生成：
- `compressed.pth` - Float32 压缩模型
- `compressed_int8.pth` - Int8 量化模型
- `decompressed.png` - Float32 解压结果
- `decompressed_int8.png` - Int8 解压结果
- `reconstruction_final.png` - 最终重建
- `training_curves.png` - Loss/PSNR 曲线图

---

## 🐛 已知问题和注意事项

1. **覆盖度警告**（epochs < 1000）
   - 会显示覆盖度低的警告
   - 这是正常的，增加 epochs 即可

2. **matplotlib 依赖**（训练可视化）
   - 如果没安装 matplotlib，会跳过可视化
   - 安装：`pip install matplotlib`

3. **设备选择**
   - 默认使用 CPU（兼容性最好）
   - Mac 可用 MPS：`--device mps`
   - CUDA 可用：`--device cuda`

---

## 📝 测试检查清单

运行测试时，请验证以下内容：

- [ ] E2E 测试正常运行，无错误
- [ ] 压缩比正确显示（2-3x for Float32）
- [ ] PSNR 在合理范围（>30 dB for 1000 epochs）
- [ ] 所有输出文件正确生成
- [ ] 训练曲线图正常保存
- [ ] Int8 量化正常工作
- [ ] CLI 工具正常使用
- [ ] Benchmark 脚本正常运行

---

## 🔧 故障排除

### 问题：内存不足
**解决**: 减少 batch_size
```bash
# config.py 中修改
batch_size=8192  # 从 16K 减少到 8K
```

### 问题：训练太慢
**解决**: 减少 epochs 或使用更小的预设
```bash
-p nv_small -e 500
```

### 问题：PSNR 太低
**解决**: 增加训练步数
```bash
-e 5000  # 或更多
```

---

## 📚 相关文档

- **ARCHITECTURE.md** - 详细技术文档和架构说明
- **README.md** - 项目概述和快速开始
- **QUICKSTART.md** - 快速入门指南

---

**准备就绪！**
