# 基于毫米波雷达点云的人体姿态估计系统 — 技术文档

> **目标读者**：熟悉 PyTorch / Transformer 基本概念，但不了解「雷达点云 → 姿态估计」这一具体领域的工程师。
>
> 本文将沿着数据从采集到输出的完整流水线，逐站讲清「为什么这样做 → 怎么做的 → 对应哪段代码」，帮你把整个工程串成一条线。

---

## 目录

1. [任务定义与全局概览](#1-任务定义与全局概览)
2. [原始数据格式](#2-原始数据格式)
3. [数据预处理流水线 (data_split.py)](#3-数据预处理流水线)
4. [数据加载与在线增强 (Dataset)](#4-数据加载与在线增强)
5. [模型架构详解 (RadarPoseNet)](#5-模型架构详解)
6. [损失函数设计 (PoseLoss)](#6-损失函数设计)
7. [训练策略](#7-训练策略)
8. [评估指标与可视化](#8-评估指标与可视化)
9. [v1 与 v2 差异对比](#9-v1-与-v2-差异对比)
10. [快速上手](#10-快速上手)

---

## 1. 任务定义与全局概览

### 1.1 一句话说清任务

**输入**一段时间序列的毫米波雷达三维点云（每帧几十~几百个点），**输出**同一时间段内人体 17 个关键关节的三维坐标。

### 1.2 为什么用雷达而不是摄像头？

| 对比维度 | 摄像头 | 毫米波雷达 |
|---------|--------|-----------|
| 隐私 | 采集图像，隐私敏感 | 只有点云，无法识别身份 |
| 光照 | 暗光/强光下失效 | 不依赖光照，全天候工作 |
| 遮挡 | 被墙壁/家具遮挡即失效 | 信号可穿透薄墙/衣物 |
| 数据稀疏度 | 每帧百万像素 | 每帧仅几十~几百个 3D 点 |

**代价**：雷达点云极其稀疏且噪声大，这正是本项目要解决的核心挑战。

### 1.3 系统全局流水线

```
┌────────────────────────────────────────────────────────────────────────┐
│                        完整数据流水线                                    │
└────────────────────────────────────────────────────────────────────────┘

 [阶段1: 离线预处理]                    [阶段2: 训练/推理]
 ─────────────────                    ─────────────────

 原始 JSON 文件                        .npz 样本文件
 (雷达帧 + 骨架GT)                     (已归一化的窗口)
        │                                    │
        ▼                                    ▼
 ┌──────────────┐                    ┌──────────────┐
 │ data_split.py│                    │RadarPoseDataset│
 │              │                    │  (数据加载器)  │
 │ · 滑窗切片   │     dataset_split/  │ · 采样/补零   │
 │ · 骨架平滑   │ ──── train/ ──────> │ · 生成 Mask   │
 │ · 坐标归一化  │      val/          │ · 数据增强    │
 │ · 速度归一化  │      test/         │              │
 └──────────────┘                    └──────┬───────┘
                                           │
                                    Tensor: (B, T, N, 4)
                                    Mask:   (B, T, N)
                                           │
                                           ▼
                                    ┌──────────────┐
                                    │ RadarPoseNet │
                                    │              │
                                    │ 1.InputEmbed │──── Linear(4→256)
                                    │ 2.SpatialEnc │──── 点云内 Self-Attention
                                    │ 3.QueryPool  │──── (B*T,N,D)→(B*T,D)
                                    │ 4.TemporalEnc│──── 帧间 Self-Attention + RoPE
                                    │ 5.Head       │──── Linear→(B,T,17,3)
                                    └──────┬───────┘
                                           │
                                    pred_skeleton: (B, T, 17, 3)
                                           │
                                           ▼
                                    ┌──────────────┐
                                    │   PoseLoss   │
                                    │              │
                                    │ · 位置损失    │
                                    │ · 根节点速度  │
                                    │ · 局部速度    │   ──── 反向传播 ──── AdamW
                                    │ · 骨长约束    │
                                    └──────────────┘
```

### 1.4 人体 17 关节定义

本项目使用的骨架包含 17 个关节，索引 0~16：

```
                  [0] Head
                    │
                  [1] Neck
                 ╱  │  ╲
     [5]L_Shoulder [2]Chest [8]R_Shoulder
          │         │         │
     [6]L_Elbow  [3]Navel  [9]R_Elbow
          │         │         │
     [7]L_Wrist  [4]Pelvis [10]R_Wrist   ◄── Pelvis 是根节点 (Root)
                 ╱       ╲
          [11]L_Hip     [14]R_Hip
              │              │
          [12]L_Knee    [15]R_Knee
              │              │
          [13]L_Ankle   [16]R_Ankle
```

**部位分组**（在损失函数中用于加权）：
- **躯干 (Torso)**：0, 1, 2, 3, 4
- **手臂 (Arm)**：5, 6, 7, 8, 9, 10
- **腿部 (Leg)**：11, 12, 13, 14, 15, 16

**骨段连接** (16 条边)：
```
躯干链:  0─1─2─3─4
左臂链:  1─5─6─7
右臂链:  1─8─9─10
左腿链:  4─11─12─13
右腿链:  4─14─15─16
```

---

## 2. 原始数据格式

### 2.1 数据来源

原始数据存放在 `../datapreprocess/` 目录下，按子文件夹组织，每个子文件夹代表一段连续采集的序列，内含一个 JSON 文件。

### 2.2 JSON 结构

每个 JSON 文件是一个**帧数组** `[frame_0, frame_1, ..., frame_N]`，每帧包含：

```json
{
  "pointcloud_data": {
    "points": [
      {"x": 1.23, "y": 0.45, "z": 0.78, "v": -0.5},
      {"x": 1.25, "y": 0.47, "z": 0.80, "v": -0.3},
      ...
    ]
  },
  "skeleton_data": {
    "joints": {
      "HEAD":            {"x": ..., "y": ..., "z": ...},
      "NECK":            {"x": ..., "y": ..., "z": ...},
      "SPINE_CHEST":     {"x": ..., "y": ..., "z": ...},
      ...共17个关节...
    }
  }
}
```

| 字段 | 含义 | 单位 |
|-----|------|------|
| `points[i].x/y/z` | 雷达反射点的三维坐标 | 米 (m) |
| `points[i].v` | 该点的径向多普勒速度 | 米/秒 (m/s) |
| `joints.XXX.x/y/z` | 关节的三维坐标（Ground Truth） | 米 (m) |

> **关键理解**：每帧的点云数量是**不固定的**（可能从 0 到几百个），这是雷达数据的天然特性——反射点数取决于人体姿态、距离、遮挡等因素。

**对应代码**：`data_split.py` 的 `extract_pointcloud()` (行 35-40) 和 `extract_skeleton()` (行 42-52)

---

## 3. 数据预处理流水线

**对应文件**：`data_split.py`（主版本）、`data_split_firstpoint.py`、`data_split_lastframe.py`

预处理的目的：将原始的长序列 JSON 转换为**固定长度的训练窗口** `.npz` 文件，并完成坐标归一化。

### 3.1 预处理流程图

```
原始 JSON (数百~数千帧)
    │
    ▼
[Step 1] 剔除首尾不稳定帧 (trim=15)
    │
    ▼
[Step 2] 跳过开头的空点云帧
    │
    ▼
[Step 3] 骨架修复
    │  ├── fix_skeleton_flip(): 检测并修正 XY 镜像翻转
    │  └── smooth_skeleton_sequence(): Savitzky-Golay 平滑
    │
    ▼
[Step 4] 速度归一化: v = clip(v / 5.0, -1, 1)
    │
    ▼
[Step 5] 滑窗切片 (window=75帧, step=5帧)
    │
    │     ┌─────────────────────────────────┐
    │     │     一个窗口 (75帧)                │
    │     │  ┌──┬──┬──┬──┬── ... ──┬──┬──┐   │
    │     │  │f0│f1│f2│f3│        │73│74│   │
    │     │  └──┴──┴──┴──┴── ... ──┴──┴──┘   │
    │     │  pointcloud: (75,) object array   │
    │     │  skeleton:   (75, 17, 3) float32  │
    │     └─────────────────────────────────┘
    │
    ▼
[Step 6] 坐标归一化
    │  计算参考帧的 XY 质心 → 所有帧的点云和骨架减去该质心
    │  (不归一化 Z 轴 — 人体身高信息有用)
    │
    ▼
[Step 7] 保存为 .npz 并按序列维度划分 train/val/test
```

### 3.2 关键细节详解

#### (a) 骨架翻转修复 — `fix_skeleton_flip()`

> **对应代码**：`data_split.py:54-69`

**问题**：Kinect 等深度相机有时会将骨架的左右「镜像翻转」（比如左手突然跳到右手的位置），造成一帧之内骨架突然跳变。

**解法**：逐帧比较——如果当前帧沿 XY 轴镜像翻转后，与前一帧的总距离更小，就使用翻转后的版本：

```python
# 核心判断逻辑
dist_original = Σ ||joint_curr[i] - joint_prev[i]||   # 原版到前帧距离
dist_flipped  = Σ ||joint_flip[i] - joint_prev[i]||   # 翻转后到前帧距离
if dist_flipped < dist_original:
    使用翻转后的骨架
```

#### (b) 骨架平滑 — `smooth_skeleton_sequence()`

> **对应代码**：`data_split.py:71-78`

对所有关节坐标沿时间轴施加 **Savitzky-Golay 滤波器**（窗口=5, 多项式阶=2），消除高频抖动。这是因为 Ground Truth 骨架本身也有噪声（来自深度相机），平滑后作为监督信号更稳定。

#### (c) 坐标归一化策略 — 三种变体

这是最重要的预处理步骤之一，三个 `data_split_*.py` 文件唯一的区别就在于**选择哪一帧作为归一化参考**：

| 文件 | 参考帧选择策略 | 代码行 |
|------|-------------|--------|
| `data_split.py` | 从窗口**最后一帧向前回溯**，找第一个点数>10的帧的 XY 质心 | 行 137-155 |
| `data_split_firstpoint.py` | 从窗口**第一帧向后搜索**前5帧，找第一个点数>10的帧 | 行 138-150 |
| `data_split_lastframe.py` | 直接取最后一帧的 Pelvis 骨架坐标，若无效则 fallback 到点云质心 | 行 131-146 |

**为什么要归一化？** 雷达安装在固定位置，人在房间里走动时绝对坐标范围很大（比如 x 从 -3m 到 +5m）。如果不归一化，模型需要同时学习"人在哪里"和"人摆什么姿势"两件事。减去某帧的 XY 质心后，数据都以人体附近为原点，模型只需关注姿态本身。

> **注意**：Z 轴（高度）不做归一化。因为人的身高、蹲下站起等动作会改变 Z 值，这些信息对姿态估计是有用的。

#### (d) 数据集划分

> **对应代码**：`data_split.py:221-246`

划分在**序列级别**（而非窗口级别）进行：先把所有子文件夹 shuffle，然后按 8:1:1 分给 train/val/test。这保证了同一段录制不会同时出现在训练集和验证集中，避免数据泄漏。

---

## 4. 数据加载与在线增强

**对应类**：`RadarPoseDataset`（`train_zd_v1.py:107-232` / `train_zd_v2.py:106-199`）

### 4.1 两种加载模式

```
                v1: RAM Cache 模式                    v2: Lazy Loading 模式
          ┌─────────────────────────┐          ┌─────────────────────────┐
          │ __init__() 时一次性     │          │ __init__() 只记录文件列表 │
          │ 读取所有 .npz 到内存    │          │                         │
          │                         │          │ __getitem__() 时        │
          │ __getitem__() 直接取    │          │ 每次动态读取 + 预处理    │
          │ 内存中的 numpy.copy()   │          │                         │
          └─────────────────────────┘          └─────────────────────────┘
            优点: 训练速度最快                     优点: 内存占用极低
            缺点: 内存占用大                       缺点: I/O 成为瓶颈
```

### 4.2 点云采样/补零 — `pad_or_sample_points()`

> **对应代码**：`train_zd_v1.py:89-105`

**问题**：每帧点数不同（0~几百个），但 Tensor 必须是固定 shape 才能 batch。

**解法**：

```
点数 ≥ points_per_frame (如150)?  ──YES──>  随机采样 N 个点
         │
         NO
         │
         ▼
      补零到 N 个点 (后面的点全是 [0,0,0,0])
```

> 补零的点需要被标记为「无效」，这就是 Padding Mask 的由来。

### 4.3 Padding Mask 生成

> **对应代码**：`train_zd_v1.py:141-149`

```python
is_padding = np.all(pointcloud[:, :, :3] == 0, axis=2)  # True = 这个点是补零的
```

**哨兵点 (Sentinel) 机制**：如果某一帧的所有点都是补零的（全空帧），那么 `is_padding` 那一行全是 `True`。此时 Attention 的 softmax 分母为 0，会产生 NaN。解法：强制将第一个点标记为有效（即使它的值是 0），给 softmax 一个"最低限度"的有效输入：

```python
for t in range(is_padding.shape[0]):
    if np.all(is_padding[t]):      # 整帧全空
        is_padding[t, 0] = False   # 强制第一个点为"有效"
```

### 4.4 在线数据增强 — `apply_augmentation()`

> **对应代码**：`train_zd_v1.py:194-232`

只在训练集启用，所有增强**同步作用于点云和骨架**（保持一致性）：

```
增强类型        概率    参数范围          作用
──────────────────────────────────────────────────
随机缩放        50%     0.9 ~ 1.1       模拟不同体型
Z轴随机旋转     50%     -180° ~ +180°   模拟人面朝任意方向
XY随机平移      50%     ±5cm            模拟归一化误差
随机抖动(仅点云) 50%     σ=0.01          模拟雷达噪声
```

**关键**：点云抖动只加在点云上，不加在骨架上——因为骨架是 Ground Truth，不应被污染。增强后，补零的点需要重新置零：`pointcloud[mask] = 0`。

---

## 5. 模型架构详解

**对应类**：`RadarPoseNet`（`train_zd_v1.py:397-473` / `train_zd_v2.py:336-411`）

### 5.1 设计思想：空间-时间两阶段

这个模型的核心思想是**先理解单帧、再理解时序**：

```
阶段一 "空间理解":  一帧点云里有哪些空间结构？  (Spatial Transformer)
阶段二 "时序理解":  这些结构随时间怎么变化？     (Temporal Transformer)
```

完整的前向传播路径：

```
输入: x = (B, T, N, 4)     ← Batch × 时间帧 × 点数 × 特征(x,y,z,v)
      mask = (B, T, N)     ← 哪些点是补零的

         │
         ▼  reshape 为 (B*T, N, 4) ← 把 Batch 和 Time 合并，变成"一堆独立的单帧"
         │
    ┌────┴────┐
    │         │
    ▼         ▼
  xyz取前3维   全部4维
 (B*T,N,3)   (B*T,N,4)
    │         │
    ▼         ▼
 ┌──────┐  ┌──────────┐
 │Pos   │  │PointEmbed│  Linear(4→256) + LayerNorm + GELU
 │Enc   │  │          │
 │MLP   │  └────┬─────┘
 │(3→D) │       │ feat: (B*T, N, 256)
 └──┬───┘       │
    │           │
    ▼           ▼
    ├───────────┤
    │  Spatial Transformer Layer ×1(v1) 或 ×2(v2)
    │  ┌─────────────────────────────────┐
    │  │ Q = K = feat + pos_emb          │ ← 位置信息注入 Q 和 K
    │  │ V = feat                         │ ← V 保持纯特征
    │  │                                  │
    │  │ Self-Attention(Q, K, V)          │
    │  │ + Residual + LayerNorm           │
    │  │ + FFN(dim→4*dim→dim)             │
    │  │ + Residual + LayerNorm           │
    │  └─────────────────────────────────┘
    │           │
    │   feat: (B*T, N, 256) ← 每个点都"看过"同一帧的所有其他点
    │           │
    │           ▼
    │  ┌─────────────────────────────────┐
    │  │ Learnable Query Pooling          │
    │  │                                  │
    │  │ query_token: [1, 1, 256] (可学习) │
    │  │                                  │
    │  │ Cross-Attention:                 │
    │  │   Q = query_token                │
    │  │   K = V = feat (所有点的特征)      │
    │  │   key_padding_mask = 补零 mask    │
    │  │                                  │
    │  │ 输出: (B*T, 1, 256) → squeeze    │
    │  └─────────────────────────────────┘
    │           │
    │   feat: (B*T, 256) ← 每帧压缩为一个向量
    │           │
    │           ▼  reshape 回 (B, T, 256) ← 恢复时间维度
    │           │
    │  ┌─────────────────────────────────┐
    │  │ Temporal Transformer Layer ×5    │
    │  │                                  │
    │  │ · QKV = Linear(256→768)         │
    │  │ · 拆为 Q, K, V                  │
    │  │ · RoPE 位置编码 → 加到 Q, K      │
    │  │ · Multi-Head Attention           │
    │  │ · + Residual                     │
    │  │ · FFN + Residual                 │
    │  └─────────────────────────────────┘
    │           │
    │   feat: (B, T, 256)
    │           │
    │           ▼
    │  ┌─────────────────────────────────┐
    │  │ Regressor Head                   │
    │  │                                  │
    │  │ LayerNorm                        │
    │  │ → Linear(256→256) + GELU         │
    │  │ → Linear(256→51)                 │  ← 51 = 17关节 × 3坐标
    │  └─────────────────────────────────┘
    │           │
    │           ▼  reshape 为 (B, T, 17, 3)
    │
    ▼
输出: pred_skeleton = (B, T, 17, 3)     ← 每帧每个关节的 (x,y,z) 坐标
```

### 5.2 逐组件详解

#### (a) Input Embedding — `point_emb`

> **对应代码**：`train_zd_v1.py:403-407`

```python
self.point_emb = nn.Sequential(
    nn.Linear(config.input_channels, config.dim_model),  # 4 → 256
    nn.LayerNorm(config.dim_model),
    nn.GELU()
)
```

**作用**：将每个点的原始 4 维特征 `(x, y, z, v)` 映射到 256 维的隐空间。`LayerNorm` 稳定训练，`GELU` 引入非线性。

#### (b) Spatial Positional Encoding — `SpatialPositionalEncoding`

> **对应代码**：`train_zd_v1.py:241-252`

```python
class SpatialPositionalEncoding(nn.Module):
    def __init__(self, dim):
        self.mlp = nn.Sequential(
            nn.Linear(3, dim),   # 只取 x, y, z
            nn.GELU(),
            nn.Linear(dim, dim)
        )
```

**为什么需要它？** 点云是无序集合（不像图片有像素坐标，不像文本有词的位置），Transformer 的 Self-Attention 本身是排列不变的。为了让模型知道"这个点在三维空间的什么位置"，我们用一个 MLP 将 `(x, y, z)` 编码成位置向量，然后**加到 Q 和 K 上**：

```python
q = k = feat + pos_emb   # 位置信息融入查询和键
v = feat                  # 值保持纯特征
```

这样 Attention 计算 Q·K 时，相近的点会得到更高的注意力权重。

#### (c) Spatial Transformer — `PointTransformerLayer`

> **对应代码**：v1 `train_zd_v1.py:312-344` / v2 `train_zd_v2.py:261-286`

```
一帧点云中的 N 个点互相做 Self-Attention:

    点1 ←→ 点2 ←→ 点3 ←→ ... ←→ 点N

    每个点通过 Attention 聚合整帧的空间信息
```

**v1 vs v2 的区别**：
- v1 使用 `nn.MultiheadAttention`（标准实现）
- v2 使用 `F.scaled_dot_product_attention`（PyTorch 2.0+ 的融合算子，可自动调用 Flash Attention，速度更快、显存更省）

#### (d) Learnable Query Pooling — `LearnableQueryPooling`

> **对应代码**：`train_zd_v1.py:256-288`

**问题**：经过空间 Transformer 后，每帧有 `(N, 256)` 的特征矩阵。但时序 Transformer 需要的是每帧一个向量 `(256,)`。如何将 N 个点压缩为一个向量？

**常见做法对比**：

| 方法 | 原理 | 缺点 |
|------|------|------|
| Max Pooling | 取每个维度的最大值 | 丢失大量信息 |
| Mean Pooling | 取每个维度的平均值 | 补零的点会拉低均值 |
| **Query Pooling** | 可学习的 CLS token 通过 Cross-Attention 自动加权 | 参数多一点 |

Query Pooling 的工作原理类似 BERT 的 `[CLS]` token：

```
query_token (可学习): [1, 256]  ──────────┐
                                          │
                                   Cross-Attention
                                          │
所有点的特征: [N, 256]  ──── K, V ────────┘
                                          │
                                          ▼
                                  output: [1, 256]  ← 自动学会"关注哪些点更重要"
```

`key_padding_mask` 确保补零的点被忽略，不参与加权。

#### (e) Temporal Transformer — `TemporalTransformerLayer`

> **对应代码**：`train_zd_v1.py:347-394`

经过 Query Pooling 后，数据从 `(B*T, 256)` reshape 回 `(B, T, 256)` —— 现在每帧是一个 256 维向量，组成一个长度为 T 的序列。

时序 Transformer 让不同帧之间互相 attend，捕捉运动的时序模式：

```
帧1 ←→ 帧2 ←→ 帧3 ←→ ... ←→ 帧75

"第10帧的手臂在这个位置，结合第8-12帧的运动趋势，
 预测第10帧的完整骨架应该是..."
```

**RoPE (Rotary Position Embedding)**：

> **对应代码**：`train_zd_v1.py:291-309`

时序 Transformer 使用 RoPE 而非传统的正弦位置编码。RoPE 的优势在于：
- 位置信息通过旋转矩阵直接编码到 Q 和 K 中
- 两个 token 的注意力权重只取决于它们的**相对距离**，而非绝对位置
- 这意味着模型学到的"第 i 帧和第 i+3 帧的关系"可以泛化到序列的任何位置

```python
# RoPE 的核心：将位置信息编码为旋转角度
inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2) / dim))

# 应用到 Q 和 K
q = apply_rotary_pos_emb(q, pos_emb)
k = apply_rotary_pos_emb(k, pos_emb)
```

#### (f) Regressor Head

> **对应代码**：`train_zd_v1.py:428-437`

```python
self.head = nn.Sequential(
    nn.LayerNorm(config.dim_model),
    nn.Linear(config.dim_model, config.dim_model),  # 256 → 256
    nn.GELU(),
    nn.Linear(config.dim_model, config.num_joints * 3)  # 256 → 51
)
```

两层 MLP 将 256 维特征映射为 51 个数值（17 关节 × 3 坐标），再 reshape 为 `(B, T, 17, 3)`。中间加了 GELU 非线性——这一步很重要，因为从特征空间到坐标空间的映射不是线性的。

---

## 6. 损失函数设计

**对应类**：`PoseLoss`（`train_zd_v1.py:479-604`）

损失函数由 4 项组成，各自解决不同的问题：

```
Total Loss = w_pos × L_pos + w_root_vel × L_root + w_local_vel × L_local + w_bone × L_bone

默认权重:     1.0              1.0                   2.0                    0.5
```

### 6.1 各项损失详解

#### (a) 加权位置损失 `L_pos` — "每个关节在不在正确位置"

> **对应代码**：`train_zd_v1.py:541-545`

```python
raw_pos_loss = L1(pred, gt)                     # [B, T, 17, 3] 逐元素绝对误差
weighted_pos_loss = (raw_pos_loss * part_weights).mean()  # 乘以部位权重后取均值
```

**部位加权**的直觉：手臂和腿部的关节（尤其是末端如手腕、脚踝）活动范围大、变化快，比躯干更难预测。因此给予更高权重（默认 ×2），迫使模型更关注四肢：

```
部位权重向量 [17]:
  Head=1  Neck=1  Chest=1  Navel=1  Pelvis=1   (躯干 ×1.0)
  L_Sho=2 L_Elb=2 L_Wri=2                      (手臂 ×2.0)
  R_Sho=2 R_Elb=2 R_Wri=2                      (手臂 ×2.0)
  L_Hip=2 L_Kne=2 L_Ank=2                      (腿部 ×2.0)
  R_Hip=2 R_Kne=2 R_Ank=2                      (腿部 ×2.0)
```

#### (b) 根节点速度损失 `L_root` — "人的整体位移对不对"

> **对应代码**：`train_zd_v1.py:556-562`

```python
pred_root_vel = pred_root[:, 1:] - pred_root[:, :-1]  # 相邻帧位移差
gt_root_vel   = gt_root[:, 1:]   - gt_root[:, :-1]
loss_root_vel = L1(pred_root_vel, gt_root_vel)
```

只看 Pelvis（根节点，索引 4）的帧间位移，确保模型预测的人体移动轨迹与真实一致。

#### (c) 局部姿态速度损失 `L_local` — "肢体动作对不对"

> **对应代码**：`train_zd_v1.py:567-577`

```python
pred_local = pred - pred_root   # 减去根节点 → 以骨盆为原点的局部坐标
gt_local   = gt   - gt_root

pred_local_vel = pred_local[:, 1:] - pred_local[:, :-1]  # 局部姿态的帧间变化
gt_local_vel   = gt_local[:, 1:]   - gt_local[:, :-1]
loss_local_vel = L1(pred_local_vel, gt_local_vel)
```

**为什么要解耦？** 想象一个人边走边挥手：
- `L_root` 关注"人走了多远"（全局位移）
- `L_local` 关注"手挥了多大"（局部动作）

如果只用一个速度损失，大幅度的行走位移会淹没小幅度的手臂动作。解耦后，局部速度只看"以骨盆为中心"的相对运动，即使人跑了 100 米，局部坐标依然在原点附近，确保肢体细节不被忽视。

#### (d) 骨长一致性损失 `L_bone` — "骨头长度是否稳定"

> **对应代码**：`train_zd_v1.py:583-591`

```python
pred_bone_len = ||pred[bone_u] - pred[bone_v]||   # 预测的骨段长度
gt_bone_len   = ||gt[bone_u]   - gt[bone_v]||     # 真实的骨段长度
loss_bone     = L1(pred_bone_len, gt_bone_len)
```

人体的骨头长度是固定的——上臂不会忽长忽短。这个约束确保模型输出的骨架在几何上合理，防止出现"手臂突然拉长"等不自然的预测。

### 6.2 损失函数设计总结

```
                    ┌──────────────┐
                    │  Total Loss  │
                    └──────┬───────┘
           ┌───────────────┼───────────────┐───────────┐
           ▼               ▼               ▼           ▼
    ┌──────────┐   ┌──────────┐   ┌──────────┐  ┌──────────┐
    │  L_pos   │   │ L_root   │   │ L_local  │  │ L_bone   │
    │ ×1.0     │   │ ×1.0     │   │ ×2.0     │  │ ×0.5     │
    │          │   │          │   │          │  │          │
    │ 绝对位置  │   │ 全局位移  │   │ 局部动作  │  │ 骨长约束  │
    │ 部位加权  │   │ 帧间速度  │   │ 帧间速度  │  │ 刚体约束  │
    └──────────┘   └──────────┘   └──────────┘  └──────────┘
     "在哪"          "走没走对"     "动没动对"     "骨架合理吗"
```

---

## 7. 训练策略

**对应函数**：`main()`、`train_one_epoch()`、`validate()`

### 7.1 优化器与调度器

> **对应代码**：`train_zd_v1.py:863-867`

```python
optimizer = AdamW(lr=5e-4, weight_decay=1e-2)
scheduler = CosineAnnealingWarmRestarts(T_0=10, T_mult=2, eta_min=1e-6)
```

**CosineAnnealingWarmRestarts** 的学习率变化曲线：

```
LR
 ↑
5e-4 ┤╲        ╱╲            ╱╲
     │  ╲    ╱    ╲        ╱    ╲
     │   ╲  ╱      ╲      ╱      ╲
     │    ╲╱        ╲    ╱        ╲
     │    10帧      ╲  ╱          ╲
     │    重启       ╲╱            ╲
1e-6 ┤               30帧重启       ╲...
     └──────────────────────────────── Epoch →
         T₀=10    T₀×2=20     T₀×4=40
```

每个周期内学习率从高到低余弦下降，周期结束时重新拉高（"热重启"）。每次重启后周期翻倍（T_mult=2），让后期的探索更充分。

### 7.2 混合精度训练 (BF16)

> **对应代码**：`train_zd_v1.py:629`

```python
with torch.amp.autocast('cuda', dtype=torch.bfloat16):
    pred_skel = model(batch_pc, mask=batch_mask)
    loss, ... = criterion(pred_skel, batch_skel)
```

使用 `bfloat16` 而非 `float16` 的原因：BF16 的指数位与 FP32 相同（8 位），不容易溢出，因此**不需要 GradScaler**（代码中已注释掉 scaler），训练更简洁。在 4090D 上，BF16 可以将显存占用减少近一半，同时保持训练稳定性。

### 7.3 梯度裁剪

> **对应代码**：`train_zd_v1.py:649`

```python
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```

Transformer 容易出现梯度爆炸（特别是在训练初期），将梯度的全局 L2 范数裁剪到 1.0 以内。

### 7.4 Early Stopping

> **对应类**：`EarlyStopping`（`train_zd_v1.py:748-793`）

```
监控指标: 验证集 MPJPE (越小越好)
Patience: 20 个 Epoch
行为:
  - 每次 MPJPE 创新低 → 保存模型到 best_model.pth
  - 连续 20 个 Epoch 没创新低 → 停止训练
```

Patience 设为 20 是因为配合 WarmRestarts 调度器——热重启初期 MPJPE 会暂时变差，需要给足够时间让模型重新收敛。

### 7.5 NaN 安全检查 (v2 新增)

> **对应代码**：`train_zd_v2.py:560-581`

v2 在训练循环中增加了三层 NaN 探针：
1. **输入检查**：`batch_pc` 是否含 NaN/Inf
2. **输出检查**：模型输出是否含 NaN
3. **Loss 检查**：损失值是否为 NaN

触发后会跳过该 batch 或中断训练，防止损坏模型权重。

### 7.6 `torch.compile()` 模型编译

> **对应代码**：`train_zd_v1.py:847-850`

```python
model = torch.compile(model)
```

PyTorch 2.0+ 的编译器会将模型的计算图进行算子融合、内存优化等，在 4090D 上可获得 10-30% 的速度提升。用 `try/except` 包裹是为了兼容不支持编译的环境。

---

## 8. 评估指标与可视化

### 8.1 MPJPE (Mean Per Joint Position Error)

> **对应代码**：`train_zd_v1.py:691-713`

MPJPE 是姿态估计领域最标准的评估指标：

```
MPJPE = (1/J) × Σⱼ ||pred_joint_j - gt_joint_j||₂

  其中 J=17 (关节数)，|| · ||₂ 是欧氏距离，单位：毫米 (mm)
```

**逐关节 MPJPE**：除了总体平均值，代码还计算每个关节的独立 MPJPE。这对分析非常有价值——比如你可能发现 Wrist 的误差是 Pelvis 的 3 倍，说明模型在预测末端关节时仍有改善空间。

```python
error = torch.norm(pred - gt, dim=-1) * 1000.0   # [B, T, 17] 单位 mm
total_mpjpe_per_joint += error.sum(dim=(0, 1))    # 累加到 [17] 向量
avg_mpjpe_per_joint = total_mpjpe_per_joint / num_samples  # 精确平均
```

### 8.2 TensorBoard 日志

> **对应代码**：`train_zd_v1.py:896-909`

记录内容包括：
- `Train/Total|Pos|Root|Local|Bone` — 训练集各项损失
- `Val/Total|MPJPE` — 验证集总损失和 MPJPE
- `Val_Joints/Head|Neck|...` — 验证集各关节 MPJPE
- `Misc/LR` — 当前学习率
- `Prediction/sample` — GT vs Pred 的 3D 散点图

```bash
# 启动 TensorBoard
tensorboard --logdir runs/
```

### 8.3 CSV 日志

> **对应代码**：`train_zd_v1.py:912-914`

每个 Epoch 将 17 个关节的 MPJPE 写入 CSV 文件（`logs/run_YYYYMMDD_HHMMSS_joints.csv`），方便用 `res_show.py` 或 Excel/Pandas 做后续分析。

### 8.4 3D 可视化

> **对应函数**：`visualize_prediction()`（`train_zd_v1.py:718-745`）

从验证集取一个样本，画出 GT（绿色）和 Pred（红色三角）的 3D 散点图，写入 TensorBoard 的 Image 频道，可以直观看到模型的预测效果。

---

## 9. v1 与 v2 差异对比

| 维度 | v1 (`train_zd_v1.py`) | v2 (`train_zd_v2.py`) |
|------|----------------------|----------------------|
| **数据加载** | RAM Cache：`__init__` 时预加载全部数据 | Lazy Loading：`__getitem__` 时按需读取 |
| **内存占用** | 高（全部样本常驻内存） | 低（每次只读一个样本） |
| **训练速度** | 更快（无 I/O 开销） | 受磁盘 I/O 限制 |
| **空间 Attention** | `nn.MultiheadAttention` | `F.scaled_dot_product_attention` (Flash Attention) |
| **空间编码器层数** | 1 层 | 2 层 |
| **每帧点数** | 150 | 120 |
| **Batch Size** | 128 | 124 |
| **学习率** | 5e-4 | 8e-4 |
| **NaN 检查** | 基础检查 | 三层探针 (输入/输出/Loss) |
| **TF32 精度** | 未设置 | `torch.set_float32_matmul_precision('high')` |
| **DataLoader workers** | train=8, val=4 | train=4, val=4 |
| **Early Stopping patience** | 20 | 20 (初始化值为30但 main 中覆盖为20) |

**选择建议**：
- 内存充足（>32GB）+ 追求训练速度 → 用 **v1**
- 内存有限 或 数据集很大 → 用 **v2**
- 需要 Flash Attention 加速 → 用 **v2**

---

## 10. 快速上手

### 10.1 环境依赖

```
Python 3.8+
PyTorch 2.0+  (需要 torch.compile 和 F.scaled_dot_product_attention)
CUDA 11.8+    (BF16 支持)
numpy, scipy, tqdm, tensorboard, pandas, matplotlib, Pillow
```

### 10.2 完整工作流

```bash
# Step 1: 数据预处理（约5-30分钟，取决于数据量）
python data_split.py --root ../datapreprocess/ --outdir dataset_split/ \
    --window 75 --trim 15 --step 5 --fix-flip

# Step 2: 验证数据集（可选）
ls dataset_split/train/ | wc -l   # 查看训练样本数
ls dataset_split/val/   | wc -l   # 查看验证样本数

# Step 3: 冒烟测试（不需要真实数据，用随机数据验证模型能跑通）
python smoke_test.py

# Step 4: 正式训练
python train_zd_v2.py

# Step 5: 监控训练
tensorboard --logdir runs/

# Step 6: 分析结果
# 修改 res_show.py 中的 CSV 路径，然后运行
python res_show.py
```

### 10.3 调参建议

| 想要什么 | 怎么改 |
|---------|--------|
| 更高精度 | 增加 `points_per_frame` (如 200→256)、增加 `num_temporal_layers` |
| 更快训练 | 增加 `batch_size`、减少 `num_temporal_layers` |
| 防止过拟合 | 增加 `dropout`、减小模型维度、增加数据增强概率 |
| 末端关节更准 | 增大 `w_arm`/`w_leg`、增大 `w_local_vel` |
| 轨迹更平滑 | 增大 `w_root_vel`、增大 `w_local_vel` |

---

## 附录 A: 文件清单

| 文件 | 用途 | 关键类/函数 |
|------|------|-----------|
| `data_split.py` | 数据预处理 (主版本) | `process_file()`, `fix_skeleton_flip()` |
| `data_split_firstpoint.py` | 预处理变体 (第一帧归一化) | 同上，归一化策略不同 |
| `data_split_lastframe.py` | 预处理变体 (骨架+点云 fallback) | 同上，归一化策略不同 |
| `train_zd_v1.py` | 训练脚本 (RAM Cache) | `RadarPoseNet`, `PoseLoss`, `Config` |
| `train_zd_v2.py` | 训练脚本 (Lazy + Flash Attn) | 同上，实现细节不同 |
| `smoke_test.py` | 冒烟测试 | `run_smoke_test()` |
| `res_show.py` | 结果可视化 | CSV 读取 + Matplotlib |

## 附录 B: 张量维度速查

```
符号    含义             典型值
────────────────────────────────
B       Batch Size       128
T       时间帧数          75
N       每帧点数          150 (v1) / 120 (v2)
C       输入特征维度       4 (x, y, z, v)
D       模型隐层维度       256
J       关节数            17
H       注意力头数         4
```

| 阶段 | 张量 | Shape |
|------|------|-------|
| 模型输入 | pointcloud | `(B, T, N, 4)` |
| 模型输入 | mask | `(B, T, N)` bool |
| 展平后 | feat | `(B*T, N, 4)` |
| Input Embed 后 | feat | `(B*T, N, 256)` |
| 位置编码 | pos_emb | `(B*T, N, 256)` |
| Spatial Encoder 后 | feat | `(B*T, N, 256)` |
| Query Pooling 后 | feat | `(B*T, 256)` |
| Reshape 回时间维 | feat | `(B, T, 256)` |
| Temporal Encoder 后 | feat | `(B, T, 256)` |
| Head 输出 | raw | `(B, T, 51)` |
| 最终输出 | pred_skeleton | `(B, T, 17, 3)` |
