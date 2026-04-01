# X2CT — 枝晶 Tomoscopy 投影生成 Pipeline

AG10 合金 4D Tomoscopy 凝固数据处理管线：体数据清洗 → 格式转换 → DRR 投影生成。

## Pipeline 概览

```
Raw TIFF (uint16, 280×528×528)
  │
  ▼
326_volume_cleaning.py        ← Stage 1: 伪影去除 (环形伪影, 容器壁, beam hardening)
  │  输出: float32 TIFF [0, 1]
  ▼
tiff_to_mha.py                ← Stage 2: 格式转换 (TIFF → MHA, 附加空间元数据)
  │  输出: MHA (含 spacing, origin, direction)
  ▼
dendrite_drr_projection.py    ← Stage 3: 平行束投影生成
     输出: PNG + float32 NPY
```

## 投影代码重构

### 旧版问题分析

旧版投影代码 (`dendrite_drr_projection(1).py`) 基于 plastimatch 锥束 DRR，存在以下导致投影异常的问题：

| # | 问题 | 根本原因 | 影响 |
|---|------|----------|------|
| 1 | **HU 映射错误** | `tiff_to_mha.py` 将 `[0, 1]` 映射到 `[-1000, 1000]`，背景值 = -1000 | 射线积分被巨大负背景值淹没（~-528000），枝晶信号差异（~2000）完全不可见，投影对比度趋近于零 |
| 2 | **检测器尺寸不足** | 检测器宽度 1.5 mm < 物体投影宽度 1.525 mm（含 1.05× 放大） | 物体边缘被裁切 |
| 3 | **PNG 归一化失败** | `savepng()` 用 `data / max * 255` 归一化，当 max 为负或接近零时结果错误 | 输出图像全黑、反转或全白 |
| 4 | **锥束近似不必要** | 同步辐射 Tomoscopy 是平行束成像，用锥束 DRR（SAD=10000mm）近似引入误差 | 不必要的复杂度、外部依赖（plastimatch）和近似误差 |

#### 问题 1 详解：HU 映射如何破坏投影

```
输入: diff_positive TIFF, 值域 [0, 1]
  0   = 背景/液相 (无枝晶信号)
  0.1 = 典型枝晶信号

旧映射: value × 2000 - 1000
  0   → -1000  (背景)
  0.1 → -800   (枝晶)

plastimatch DRR = 沿射线求和 (ray-sum):
  纯背景射线:  528 × (-1000) = -528,000
  穿过枝晶射线: 10 × (-800) + 518 × (-1000) = -526,000

  信噪比: |差异| / |总值| = 2000 / 528000 = 0.38%  ← 对比度几乎不可见
```

### 修复方案

#### 1. 修复 `tiff_to_mha.py` HU 映射

```diff
- self.hu_min = -1000.0    # 空气/背景 (0 in tiff → -1000 HU)
+ self.hu_min = 0.0        # 背景/液相 (0 in tiff → 0)
  self.hu_max = 1000.0     # 最大信号 (1 in tiff → 1000)
```

背景映射到 0 后不参与射线积分，枝晶信号清晰可见。

#### 2. 重写投影脚本 `dendrite_drr_projection.py`

核心改动：用 numpy 原生平行束投影替代 plastimatch 锥束 DRR。

```python
def parallel_beam_projection(volume, angle_deg, spacing_mm):
    """
    平行束投影 = 沿射线方向体素值求和 × 步长
    volume shape: (Z, Y, X)
    """
    angle = angle_deg % 360

    if angle == 0.0:
        proj = volume.sum(axis=2)           # 沿X求和 → (Z, Y)
    elif angle == 90.0:
        proj = volume.sum(axis=1)           # 沿Y求和 → (Z, X)
    else:
        # 一般角度: 绕Z轴旋转后沿X求和
        rotated = scipy.ndimage.rotate(volume, -angle_deg, axes=(2, 1),
                                       reshape=True, order=1, cval=0.0)
        proj = rotated.sum(axis=2)

    return proj.astype(np.float32) * spacing_mm
```

### 新旧对比

| 维度 | 旧版 (plastimatch) | 新版 (numpy native) |
|------|--------------------|--------------------|
| 物理模型 | 锥束 DRR (SAD=10000mm 近似平行) | 精确平行束 |
| 速度 | ~10s/帧 (subprocess + 文件 I/O) | ~0.1s/帧 (内存计算) |
| 外部依赖 | 需要 plastimatch 二进制 | 仅 numpy + scipy |
| 输入 | MHA (需先经 tiff_to_mha.py 转换) | 直接读取 cleaned TIFF |
| 检测器限制 | 有限物理尺寸, 可能裁切 | 无限制, 完整投影 |
| 任意角度 | 原生支持 | scipy.ndimage.rotate + 求和 |
| PNG 归一化 | `data / max × 255` (负值失效) | `(data - min) / (max - min) × 255` |

## 使用方法

### Stage 1: 体数据清洗

```bash
# 单帧
python 326_volume_cleaning.py --frame 01800

# 全部帧
python 326_volume_cleaning.py --all

# 指定输出模式
python 326_volume_cleaning.py --mode diff_positive --all

# 禁用特定校正
python 326_volume_cleaning.py --no-ring --no-radial --no-vis --all
```

### Stage 2: TIFF → MHA 转换

> 如果仅需投影，可跳过此步骤。新版投影脚本直接读取 TIFF。

```bash
# 单帧
python tiff_to_mha.py --frame 01800

# 全部帧
python tiff_to_mha.py --all

# 自定义体素尺寸
python tiff_to_mha.py --spacing 3.5 --all

# 检查 MHA 元数据
python tiff_to_mha.py --inspect /path/to/volume.mha
```

### Stage 3: 平行束投影生成

```bash
# 单帧 (默认 0° + 90° 正交投影)
python dendrite_drr_projection.py --frame 01800

# 全部帧
python dendrite_drr_projection.py --all

# 自定义角度
python dendrite_drr_projection.py --frame 01800 --angles 0 90 45 135

# 自定义路径和参数
python dendrite_drr_projection.py --input-dir /path/to/clean_volumes \
                                  --output-dir /path/to/projections \
                                  --spacing 2.75 --all
```

## 依赖

```bash
pip install numpy scipy scikit-image tifffile matplotlib opencv-python SimpleITK
```

| 包 | 用途 |
|---|------|
| numpy / scipy | 数值计算, 图像旋转 |
| scikit-image | 形态学操作 (Stage 1) |
| tifffile | TIFF 读写 |
| matplotlib | 可视化 / 预览图 |
| opencv-python | PNG 保存 |
| SimpleITK | MHA 格式读写 (Stage 2) |

## 数据规格

| 参数 | 值 |
|------|-----|
| 材料 | AG10 合金 |
| 成像方式 | 同步辐射 Tomoscopy (平行束) |
| 体数据尺寸 | 280 × 528 × 528 (Z × Y × X) |
| 体素尺寸 | 2.75 μm (0.00275 mm) |
| 帧数 | ~300 帧时间序列 |
| 原始数据类型 | uint16 TIFF stack |
| 清洗后数据类型 | float32 TIFF, 值域 [0, 1] |
| 默认处理范围 | frame 1680 — 1800 |
