# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 项目概述

基于毫米波雷达点云的人体姿态估计（Human Pose Estimation from mmWave Radar Point Clouds）。

输入：雷达点云序列，每帧包含 `(x, y, z, v)` 四维特征（位置+多普勒速度）
输出：17关节人体骨架坐标序列，单位为米

## 常用命令

### 数据预处理（将原始 JSON 转换为 .npz 训练样本）

```bash
# 标准划分（按最后一帧点云质心归一化）
python data_split.py --root ../datapreprocess/ --outdir dataset_split/ --window 75 --trim 15 --step 5

# 其他变体（归一化原点策略不同）
# data_split_firstpoint.py  —— 以第一帧点云质心为原点
# data_split_lastframe.py   —— 以最后一帧为原点（与 data_split.py 类似）

# 常用参数
# --split 0.8 0.1 0.1   训练/验证/测试比例
# --fix-flip            启用骨架翻转自动修复
# --seed 1              随机种子（控制序列划分）
```

### 训练

```bash
# v1：RAM Cache 模式（预加载全部数据到内存，适合内存充足的机器）
python train_zd_v1.py

# v2：Lazy Loading 模式（每次按需读取，内存占用低）
python train_zd_v2.py
```

训练产物：
- `best_model.pth` — 验证 MPJPE 最优的模型权重
- `runs/run_YYYYMMDD_HHMMSS/` — TensorBoard 日志
- `logs/run_YYYYMMDD_HHMMSS_joints.csv` — 每个 Epoch 各关节 MPJPE（mm）

### 可视化

```bash
# 查看 TensorBoard
tensorboard --logdir runs/

# 分析 CSV 结果（修改文件内的路径后运行）
python res_show.py
```

### 冒烟测试（快速验证模型能否跑通，不需要真实数据）

```bash
python smoke_test.py
```

## 数据格式

**原始数据**（`../datapreprocess/`）：JSON 文件，包含 `pointcloud_data.points[]`（每点有 `x,y,z,v`）和 `skeleton_data.joints{}`（17 关节坐标）

**处理后数据**（`dataset_split/train|val|test/*.npz`）：
- `pointcloud`：object array，shape `(T,)` → 每帧 `(N, 4)`，N 不固定
- `skeleton`：float32，shape `(T, 17, 3)`，已以某帧点云质心为原点归一化

17 关节顺序（索引 0-16）：Head, Neck, Chest, Navel, Pelvis（Root=4）, L/R Shoulder/Elbow/Wrist, L/R Hip/Knee/Ankle

## 模型架构（RadarPoseNet）

**空间-时间两阶段 Transformer**：

1. **Input Embedding**：Linear(4→dim) + LayerNorm + GELU
2. **SpatialPositionalEncoding**：MLP(3→dim) 将 xyz 坐标映射为位置编码，注入 Q/K
3. **Spatial Encoder**（`num_spatial_layers` 层 `PointTransformerLayer`）：使用 `F.scaled_dot_product_attention`（Flash Attention），处理单帧内点云
4. **LearnableQueryPooling**：可学习 CLS token 通过 Cross-Attention 聚合点云特征，`(B*T, N, D) → (B*T, D)`
5. **Temporal Encoder**（`num_temporal_layers` 层 `TemporalTransformerLayer`）：带 RoPE 位置编码的时序 Transformer
6. **Head**：LayerNorm + Linear + GELU + Linear → `(B, T, 17, 3)`

**v1 与 v2 的关键区别**：
- v1 使用 `nn.MultiheadAttention`；v2 空间层改用 `F.scaled_dot_product_attention`（支持 Flash Attention）
- v1 RAM Cache 预加载；v2 Lazy Loading 按需读取

## 损失函数（PoseLoss）

四项加权 L1 损失：
- `w_pos`：各关节绝对位置误差（手臂/腿部权重 ×2）
- `w_root_vel`：根节点（Pelvis）帧间速度误差
- `w_local_vel`：以 Pelvis 为中心的局部姿态帧间速度误差
- `w_bone`：骨段长度一致性约束

## 关键配置（Config 类）

| 参数 | v1 默认值 | v2 默认值 | 说明 |
|------|----------|----------|------|
| `points_per_frame` | 150 | 120 | 每帧采样/补零到固定点数 |
| `dim_model` | 256 | 256 | Transformer 隐层维度 |
| `num_spatial_layers` | 1 | 2 | 空间编码器层数 |
| `num_temporal_layers` | 5 | 5 | 时序编码器层数 |
| `batch_size` | 128 | 124 | |
| `lr` | 5e-4 | 8e-4 | AdamW 学习率 |
| `epochs` | 300 | 300 | 带 EarlyStopping（patience=20） |

调度器：`CosineAnnealingWarmRestarts(T_0=10, T_mult=2)`，混合精度：`bfloat16`（无 GradScaler）

## 注意事项

- **Padding Mask**：点数不足时补零，`is_padding`（True=无效点）传入 Pooling 层的 `key_padding_mask`
- **哨兵点**：全空帧强制将第一个点标为有效，防止 Attention softmax 除以 0
- **点云归一化**：训练前已减去某帧 XY 质心，Z 轴不归一化；速度 v 已按 `max_velocity=5.0` clip 到 `[-1, 1]`
- **增强**：训练集随机缩放/Z轴旋转±180°/XY平移/点云抖动，骨架同步变换
