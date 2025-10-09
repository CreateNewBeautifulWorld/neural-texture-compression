# Position Encoding Bug Fix

**发现日期**: 2025-10-08
**严重程度**: 高 - 影响架构正确性和模型质量

## 🐛 Bug描述

当前实现的位置编码使用UV坐标[0,1]，导致triangle wave退化成单调函数，完全失去周期性。

### 当前错误实现

```python
# network.py:54-64
u = uv[..., 0:1]  # [0, 1]
v = uv[..., 1:2]  # [0, 1]

u_enc = torch.frac(u * iscale) * 4
u_enc = torch.abs(u_enc - 2) - 1
```

**问题**：
- 对于2048×2048图像，UV ∈ [0, 1]
- scale=2: frac(u/2) ∈ [0, 0.5] → 单调下降，无周期
- scale=4: frac(u/4) ∈ [0, 0.25] → 单调下降，无周期
- scale=8: frac(u/8) ∈ [0, 0.125] → 单调下降，无周期

**结果**: Triangle wave的"三角"特性完全未被利用，位置编码退化成线性变换。

---

## ✅ 正确实现（NVIDIA RTXNTC）

### NVIDIA源码证据

**文件**: `RTXNTC/libraries/RTXNTC-Library/src/RegressionKernels.h:231-235`

```cpp
EncodeSamplePosition<PARAMS::INPUT_CHANNELS>(
    float(x) * mipInfo.positionScale,  // ← 像素坐标！
    float(y) * mipInfo.positionScale,
    mipInfo.positionLod,
    PARAMS::SAMPLED_FEATURES_TOTAL / 2, networkInputsArray);
```

**文件**: `RTXNTC/libraries/RTXNTC-Library/src/FeatureGridMath.cpp:65-70`

```cpp
void FeatureGridMath::GetPositionLodAndScale(int neuralLod, int mipLevel,
    float& outPositionLod, float& outPositionScale)
{
    float const lodDiff = float(mipLevel - neuralLod * NeuralMipRatio);
    outPositionLod = lodDiff / 3.f;
    outPositionScale = powf(2.f, lodDiff);
}
```

### 正确的输入范围

```python
# 对于单分辨率训练 (mipLevel=0, neuralLod=0)
lodDiff = 0 - 0 * 2 = 0
positionScale = pow(2.0, 0) = 1.0

# 输入到triangle wave的值
x_pixel ∈ [0, 2047]  # 像素坐标
input = x_pixel × 1.0 = [0, 2047]

# Triangle wave (scale=2)
frac(x/2):
- x=0: 0.0
- x=1: 0.5
- x=2: 0.0  ← 完成1个周期！
- x=2047: 1023.5
```

**结果**: 在2048×2048图像上
- scale=2: **1024个完整周期** (每2像素一个周期) → 2×2像素块
- scale=4: **512个完整周期** (每4像素一个周期) → 4×4像素块
- scale=8: **256个完整周期** (每8像素一个周期) → 8×8像素块

---

## 🎯 Scale的真正含义

**Scale = 像素块大小**

- **scale=2** → 2×2 像素块的重复模式（高频）
- **scale=4** → 4×4 像素块的重复模式（中频）
- **scale=8** → 8×8 像素块的重复模式（低频）

这些不同频率的位置编码帮助MLP学习不同尺度的纹理特征。

---

## 🔧 需要修改的文件

### 1. `network.py` - PositionalEncoding类

**修改前**:
```python
def forward(self, uv, lod=None):
    u = uv[..., 0:1]  # [0, 1]
    v = uv[..., 1:2]  # [0, 1]
```

**修改后**:
```python
def forward(self, uv, image_size, lod=None, position_scale=1.0):
    """
    Args:
        uv: (..., 2) UV坐标 [0, 1]
        image_size: (height, width) 图像尺寸
        lod: LOD level
        position_scale: 位置缩放因子（用于mipmap）
    """
    H, W = image_size

    # 转换到像素坐标
    x_pixel = uv[..., 0:1] * W  # [0, W]
    y_pixel = uv[..., 1:2] * H  # [0, H]

    # 应用position scale
    x = x_pixel * position_scale
    y = y_pixel * position_scale

    # Triangle wave encoding
    for scale in self.scales:
        iscale = 1.0 / scale
        u_enc = torch.frac(x * iscale) * 4
        u_enc = torch.abs(u_enc - 2) - 1
        # ...
```

### 2. `network.py` - LatentTextureCompressor类

**需要修改**:
- `forward()` 方法需要接收并传递 `image_size`
- 调用 `self.pos_encoder()` 时传递 `image_size`

### 3. `train.py` - 训练循环

**需要修改**:
- 在调用 `model.forward()` 时提供图像尺寸
- 对于mipmap训练，需要根据mip level计算正确的position_scale

### 4. `inference.py` - 推理函数

**需要修改**:
- 从保存的模型元数据中读取图像尺寸
- 推理时传递正确的图像尺寸

---

## 📊 预期改进

修复后应该看到：

1. **质量提升**: PSNR应该提高 2-5 dB
2. **训练速度**: 可能稍快（更好的位置特征）
3. **细节保留**: 高频细节（边缘、纹理）应该更清晰
4. **架构正确性**: 100%匹配NVIDIA RTXNTC

---

## ⚠️ 注意事项

1. **兼容性**: 修复后的模型与旧模型不兼容
2. **需要重新训练**: 所有已保存的模型需要用新代码重新训练
3. **测试**: 修复后需要跑完整的E2E测试验证

---

## 📝 验证清单

修复完成后验证：

- [ ] Position encoding在像素空间工作，不是UV空间
- [ ] scale=2时，相邻2个像素应该有不同的编码值
- [ ] 打印编码值，确认有周期性（每2/4/8像素重复）
- [ ] E2E测试PSNR提升
- [ ] 与NVIDIA实现的输入范围一致

---

## 🔗 相关讨论

详细的分析和讨论见对话历史（2025-10-08）。

关键发现：
- Triangle wave公式本身是正确的
- 问题在于输入范围（UV vs 像素坐标）
- NVIDIA明确使用像素坐标 × positionScale
- 这不是"过度设计"，而是核心架构的必要组成部分
