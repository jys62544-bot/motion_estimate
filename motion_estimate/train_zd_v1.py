import os
import glob
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import torch.amp
import time
# import math

from torch.utils.tensorboard import SummaryWriter
import pandas as pd # 用 pandas 保存 csv 最方便
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from PIL import Image
from io import BytesIO

# 定义关节名称 (对应你之前的 0-16 索引)
JOINT_NAMES = [
    "Head", "Neck", "Chest", "Navel", "Pelvis",     # 0-4: Torso
    "L_Shoulder", "L_Elbow", "L_Wrist",             # 5-7: Left Arm
    "R_Shoulder", "R_Elbow", "R_Wrist",             # 8-10: Right Arm
    "L_Hip", "L_Knee", "L_Ankle",                   # 11-13: Left Leg
    "R_Hip", "R_Knee", "R_Ankle"                    # 14-16: Right Leg
]

# ==========================================
# 1. 配置参数 (Configuration)
# ==========================================
class Config:
    # ==========================
    # 1. 缺失的基础定义 (必须补上)
    # ==========================
    data_root = "dataset_split"     # [缺] 数据集路径，Dataset 类需要
    num_joints = 17                 # [缺] 骨架关键点数量，Model 输出头需要 (17*3)
    input_channels = 4              # [缺] 输入特征维度 (x,y,z,v)，Model 输入层需要
    device = "cuda"                 # [缺] 设备定义，main 函数需要
    seed = 42                       # [缺] 随机种子，保证结果可复现

    # --- 数据相关 ---
    # 4090D 显存巨大，建议保持 256 点，甚至可以尝试 512 点追求极致精度
    # 但 256 对人体姿态来说通常已经是“信息饱和”了
    points_per_frame = 150
    
    # --- 模型相关 (保持高性能配置) ---
    dim_model = 256
    dim_feedforward = 1024
    num_heads = 4
    num_spatial_layers = 1
    num_temporal_layers = 5
    dropout = 0.2  # Batch大时，适当增加Dropout防止过拟合
    
    # --- 训练核心参数 (关键修改) ---
    # 1. Batch Size: 
    # 对于 62K 的小文件和 Transformer，32 太小了，显卡会“饿死”。
    # 建议起步 64，推荐 128。如果开了混合精度(AMP)，甚至可以冲 256。
    batch_size = 128  
    
    # 2. Learning Rate:
    # Batch 变大后，LR 需要对应调大，否则收敛太慢。
    # 配合 128 的 Batch Size，建议用 5e-4 或 8e-4。
    lr = 5e-4
    
    # 3. Epochs:
    # Batch 大了，每个 Epoch 的迭代次数就变少了，所以总 Epoch 要增加。
    epochs = 300

# 设置随机种子
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(Config.seed)

# 设置 CUDA 内存分配以减少碎片
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'


# ==========================================
# 2. 数据集与增强 (Dataset & Augmentation)
# ==========================================

def pad_or_sample_points(points, num_points):
    """
    处理点云数量不一致问题：
    - 点数 > num_points: 随机采样
    - 点数 < num_points: 补零
    """
    N = points.shape[0]
    if N >= num_points:
        choice = np.random.choice(N, num_points, replace=False)
        return points[choice, :]
    else:
        if N == 0:
            return np.zeros((num_points, points.shape[1]), dtype=np.float32)
        # 补零策略：可以用重复采样，也可以补纯0
        # 这里采用补0策略，模型需要能学会忽略0点
        padding = np.zeros((num_points - N, points.shape[1]), dtype=np.float32)
        return np.vstack([points, padding])

class RadarPoseDataset(Dataset):
    def __init__(self, data_root, config, split="train", augment=False):
        self.config = config
        self.augment = augment
        
        # 获取文件列表
        search_path = os.path.join(data_root, split, "*.npz")
        self.file_list = glob.glob(search_path)
        
        # --- 核心修改：在初始化时预处理所有数据并存入内存 ---

        self.data_cache = []
        
        print(f"🚀 [RAM Cache] 正在预处理并加载 {len(self.file_list)} 个样本到内存...")
        
        for path in tqdm(self.file_list):
            # 1. 读取文件
            with np.load(path, allow_pickle=True) as data:
                raw_pcs = data['pointcloud'] # Object array (T, object)
                skeleton = data['skeleton'].astype(np.float32) # (T, 17, 3)
            
            # 2. 预处理点云 (循环采样/补零) -> 移到这里做，只做一次！
            processed_pcs = []
            for pc in raw_pcs:
                # 你的辅助函数
                pc_fixed = pad_or_sample_points(pc, self.config.points_per_frame)
                processed_pcs.append(pc_fixed)
            
            # 堆叠成 (T, N, 4)
            pointcloud = np.stack(processed_pcs, axis=0).astype(np.float32)
            
            # 3. 生成 Mask (预计算)
            # True = Padding (需要被忽略的点)
            # 逻辑：判断前3维(xyz)是否全为0
            is_padding = np.all(pointcloud[:, :, :3] == 0, axis=2) # Shape: (T, N)

            for t in range(is_padding.shape[0]):
                if np.all(is_padding[t]):
                    # 这一帧全是空的！
                    # 强制让第一个点变成“有效点”，防止 NaN
                    is_padding[t, 0] = False 
                    # 确保这个点的数据确实是 0 (双重保险)
                    pointcloud[t, 0, :] = 0.0
                
            # 4. 存入内存列表
            # 我们直接存处理好的 numpy 数组，这样 __getitem__ 读取速度最快
            self.data_cache.append({
                'pointcloud': pointcloud, # [T, N, 4]
                'skeleton': skeleton,     # [T, 17, 3]
                'mask': is_padding        # [T, N] (Bool)
            })
            
        print(f"✅ 加载完成！内存占用已稳定。")

    def __len__(self):
        return len(self.data_cache)

    def __getitem__(self, idx):
        # --- 现在的 __getitem__ 极速版 ---
        
        # 1. 直接从内存取 (纳秒级)
        cache_item = self.data_cache[idx]
        
        # 必须用 copy()，否则数据增强会修改内存里的原版数据！(非常重要)
        pointcloud = cache_item['pointcloud'].copy()
        skeleton = cache_item['skeleton'].copy()
        mask = cache_item['mask'].copy() # Mask通常不变，但也copy一下防万一
        
        # 2. 数据增强 (仅训练集动态进行)
        if self.augment:
            # 注意：apply_augmentation 最好不要改变点的数量，只改变坐标
            # 如果你的增强包含"随机丢弃点"，那么 mask 也需要对应更新
            # 如果只是旋转/加噪，mask 保持不变即可
            pointcloud, skeleton = self.apply_augmentation(pointcloud, skeleton)
            
            # 【可选保险措施】
            # 如果增强引入了噪声，原本是(0,0,0)的padding点可能变成非0
            # 虽然Transformer会根据mask忽略它们，但为了整洁，可以用mask把它们再次置0
            pointcloud[mask] = 0 

        # 3. 转 Tensor 并返回
        return (
            torch.from_numpy(pointcloud), 
            torch.from_numpy(skeleton), 
            torch.from_numpy(mask) # BoolTensor
        )
    
    def apply_augmentation(self, pc, skel):
        """
        同步对点云和骨架进行增强
        """
        # 1. 随机缩放 (0.9 ~ 1.1) —— 模拟不同体型
        if random.random() < 0.5:
            scale = random.uniform(0.9, 1.1)
            pc[:, :, :3] *= scale
            skel *= scale

        # 2. 随机旋转 (Z轴 +/- 180度) —— 最重要的增强！
        # 因为归一化只归一化了位置，没有归一化朝向。人可能面朝任何方向。
        # 如果你的数据里人总是面朝雷达，可以用 +/- 30度。如果是随意的，建议 +/- 180度。
        if random.random() < 0.5:
            theta = random.uniform(-np.pi, np.pi) 
            c, s = np.cos(theta), np.sin(theta)
            rot_mat = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)
            
            # 使用 einsum 或 dot 进行批量矩阵乘法
            # pc: (T, N, 3) -> 只取前3维xyz
            pc[:, :, :3] = np.dot(pc[:, :, :3], rot_mat.T)
            skel = np.dot(skel, rot_mat.T)

        # 3. 随机平移 (Translation) —— 稍微加一点点，模拟中心计算误差
        if random.random() < 0.5:
            # 这里的 0.05 代表 5cm，不用太大
            shift = np.random.uniform(-0.05, 0.05, size=(1, 1, 3)).astype(np.float32)
            shift[:, :, 2] = 0 # Z轴不平移
            
            pc[:, :, :3] += shift
            skel += shift  # 必须都加！

        # 4. 随机抖动 (Jitter) —— 只加点云，不加骨架
        # 这是为了模拟雷达噪音，骨架(GT)本身是准的，不该抖动
        if random.random() < 0.5:
            noise = np.random.normal(0, 0.01, pc[:, :, :3].shape)
            pc[:, :, :3] += noise

        return pc, skel



# ==========================================
# 3. 模型组件 (Model Components) - 升级版
# ==========================================

# --- A. 空间位置编码 (Spatial Positional Encoding) ---
class SpatialPositionalEncoding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(3, dim), # 只输入 x, y, z
            nn.GELU(),
            nn.Linear(dim, dim)
        )

    def forward(self, xyz):
        # xyz: [B*T, N, 3]
        return self.mlp(xyz)

# --- B. 空间注意力池化 (Attentive Pooling) ---
# 替代 Max Pooling，更适合回归任务
class LearnableQueryPooling(nn.Module):
    def __init__(self, dim, num_heads=4):
        super().__init__()
        # 1. 定义一个可学习的 Query Token (类似于 BERT 的 [CLS])
        # 形状: [1, 1, Dim]
        self.query_token = nn.Parameter(torch.randn(1, 1, dim))
        
        # 2. 使用 Cross-Attention
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x, key_padding_mask=None):
        # x: [Batch, Points, Dim] (这是 Key 和 Value)
        # key_padding_mask: [Batch, Points] (True表示是Padding)
        
        B = x.shape[0]
        
        # 1. 扩展 Query 以匹配 Batch Size
        # query: [Batch, 1, Dim]
        query = self.query_token.expand(B, -1, -1)
        
        # 2. Cross Attention
        # Query找Key/Value要信息
        # 输出: [Batch, 1, Dim]
        out, _ = self.attn(query, x, x, key_padding_mask=key_padding_mask)
        
        # 3. 残差 + Norm (可选，但在 Pooling 层通常直接输出即可，或者加个Norm)
        out = self.norm(out + query) # 这里加残差意味着保留 Query 的初始先验
        
        # 4. 挤压维度: [Batch, 1, Dim] -> [Batch, Dim]
        return out.squeeze(1)

# --- C. RoPE (保持不变) ---
class RotaryEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)

    def forward(self, x, seq_len=None):
        if seq_len is None: seq_len = x.shape[1]
        t = torch.arange(seq_len, device=x.device).type_as(self.inv_freq)
        freqs = torch.einsum("i,j->ij", t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb[None, :, None, :]

def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)

def apply_rotary_pos_emb(x, pos):
    return (x * pos.cos()) + (rotate_half(x) * pos.sin())

# --- D. Spatial Encoder Block (带位置编码注入) ---
class PointTransformerLayer(nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim),
            nn.Dropout(0.1)
        )

    def forward(self, x, pos_emb):
        # x: [Batch*Time, Points, Dim]
        # pos_emb: [Batch*Time, Points, Dim]
        
        # 在 Attention 之前，显式加入位置编码 (Conditional PE)
        # 类似于 Transformer 中的 add PE
        q = k = x + pos_emb
        v = x
        
        # Self-Attention
        # Query 和 Key 包含位置信息，Value 包含特征信息
        feat, _ = self.attn(q, k, v, need_weights=False)
        x = x + feat
        x = self.norm1(x)
        
        residual = x
        x = self.mlp(x)
        x = x + residual
        x = self.norm2(x)
        return x

# --- E. Temporal Encoder (保持不变) ---
class TemporalTransformerLayer(nn.Module):
    def __init__(self, dim, num_heads, dropout=0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.out_proj = nn.Linear(dim, dim)
        
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
            nn.Dropout(dropout)
        )
        self.rope = RotaryEmbedding(self.head_dim)

    def forward(self, x):
        B, T, C = x.shape
        residual = x
        x = self.norm1(x)
        qkv = self.qkv(x).reshape(B, T, 3, self.num_heads, self.head_dim).permute(2, 0, 1, 3, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        pos_emb = self.rope(q, seq_len=T)
        q = apply_rotary_pos_emb(q, pos_emb)
        k = apply_rotary_pos_emb(k, pos_emb)
        
        q = q.transpose(1, 2) 
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        
        x = (attn @ v).transpose(1, 2).reshape(B, T, C)
        x = self.out_proj(x)
        x = x + residual
        
        residual = x
        x = self.norm2(x)
        x = self.mlp(x)
        x = x + residual
        return x

# --- Main Network (集成升级) ---
class RadarPoseNet(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        # 1. Input Embedding
        self.point_emb = nn.Sequential(
            nn.Linear(config.input_channels, config.dim_model), # 4 -> 256
            nn.LayerNorm(config.dim_model),
            nn.GELU()
        )
        
        # 2. 显式的位置编码生成器
        self.pos_enc_gen = SpatialPositionalEncoding(config.dim_model)
        
        # 3. Spatial Encoder
        self.spatial_layers = nn.ModuleList([
            PointTransformerLayer(config.dim_model, config.num_heads)
            for _ in range(config.num_spatial_layers)
        ])
        
        # 4. Query Pooling
        self.pool = LearnableQueryPooling(config.dim_model, config.num_heads)
        
        # 5. Temporal Encoder
        self.temporal_layers = nn.ModuleList([
            TemporalTransformerLayer(config.dim_model, config.num_heads, config.dropout)
            for _ in range(config.num_temporal_layers)
        ])
        
        # 6. Regressor Head
        self.head = nn.Sequential(
            nn.LayerNorm(config.dim_model), # 先归一化，很关键
            
            # 第一层：特征整理
            nn.Linear(config.dim_model, config.dim_model), 
            nn.GELU(), # 引入非线性，这很关键！
            
            # 第二层：输出坐标
            nn.Linear(config.dim_model, config.num_joints * 3)
        )

    def forward(self, x, mask=None):
        # x: [Batch, Time, Points, Channels] (Channels=4: x,y,z,v)
        B, T, N, C = x.shape
        
        # Flatten Batch and Time
        x = x.view(B * T, N, C)
        mask_flat = mask.view(B * T, N) # 展平 mask 以匹配 spatial 维度
        
        # 分离几何坐标 (xyz) 和特征
        xyz = x[:, :, :3] # [B*T, N, 3] 用于生成位置编码
        
        # Embedding
        feat = self.point_emb(x) # [B*T, N, Dim]
        
        # 生成位置编码
        pos_emb = self.pos_enc_gen(xyz) # [B*T, N, Dim]
        
        # Spatial Transformer (带位置注入)
        for layer in self.spatial_layers:
            feat = layer(feat, pos_emb)
            
        # Pooling: [B*T, N, Dim] -> [B*T, Dim]
        # 使用 query Pooling 自动学习重点区域的加权平均
        feat = self.pool(feat, key_padding_mask=mask_flat) # [B*T, Dim]
        
        # Temporal Processing
        feat = feat.view(B, T, -1) # [B, T, Dim]
        for layer in self.temporal_layers:
            feat = layer(feat)
            
        # Decoding
        out = self.head(feat)
        out = out.view(B, T, self.config.num_joints, 3)
        
        return out

# ==========================================
# 4. 损失函数 (Loss Function)
# ==========================================

class PoseLoss(nn.Module):
    def __init__(self, 
                 # 基础权重
                 w_pos=1.0, 
                 w_root_vel=1.0,   # [新] 全局位移速度权重
                 w_local_vel=2.0,  # [新] 局部肢体动作速度权重 (建议设大一点，强调细节)
                 w_bone=0.5,
                 # 部位加权 (倍率)
                 w_torso=1.0,      # 躯干权重
                 w_arm=2,        # 手臂权重 (通常最难，建议加倍)
                 w_leg=2         # 腿部权重
                 ):
        super().__init__()
        self.weights = {
            'pos': w_pos,
            'root_vel': w_root_vel,
            'local_vel': w_local_vel,
            'bone': w_bone
        }
        self.l1 = nn.L1Loss(reduction='none') # 注意：改为 none，我们需要手动加权再 mean
        self.l1_reduce = nn.L1Loss()          # 用于 bone loss 这种不需要部位加权的
        
        # --- 1. 定义部位索引 (基于你的 17点 定义) ---
        # 0:HEAD, 1:NECK, 2:SPINE_CHEST, 3:SPINE_NAVEL, 4:PELVIS (Root)
        # 5-7: L_ARM, 8-10: R_ARM
        # 11-13: L_LEG, 14-16: R_LEG
        
        idx_torso = [0, 1, 2, 3, 4]
        idx_arm = [5, 6, 7, 8, 9, 10]
        idx_leg = [11, 12, 13, 14, 15, 16]
        
        # 构建部位权重向量 [17]
        part_weight_tensor = torch.ones(17)
        part_weight_tensor[idx_torso] = w_torso
        part_weight_tensor[idx_arm] = w_arm
        part_weight_tensor[idx_leg] = w_leg
        
        # 注册为 buffer: [1, 1, 17, 1] 方便广播: (Batch, Time, Joints, 3)
        self.register_buffer('part_weights', part_weight_tensor.view(1, 1, 17, 1))

        # --- 2. 骨架定义 (保持不变) ---
        edges = [
            (0, 1), (1, 2), (2, 3), (3, 4),     # Torso
            (1, 5), (5, 6), (6, 7),             # L_Arm
            (1, 8), (8, 9), (9, 10),            # R_Arm
            (4, 11), (11, 12), (12, 13),        # L_Leg
            (4, 14), (14, 15), (15, 16)         # R_Leg
        ]
        u_indices = [e[0] for e in edges]
        v_indices = [e[1] for e in edges]
        self.register_buffer('bone_u', torch.tensor(u_indices, dtype=torch.long))
        self.register_buffer('bone_v', torch.tensor(v_indices, dtype=torch.long))

    def forward(self, pred, gt):
        """
        pred, gt: [B, T, 17, 3]
        """
        
        # ==========================================
        # 1. 动态加权的位置损失 (Weighted Position Loss)
        # ==========================================
        # 计算逐元素的 L1 误差
        raw_pos_loss = self.l1(pred, gt) # [B, T, 17, 3]
        
        # 乘以部位权重 (广播机制)
        # 手臂误差会被放大 w_arm 倍，躯干保持 w_torso 倍
        weighted_pos_loss = (raw_pos_loss * self.part_weights).mean()
        
        
        # ==========================================
        # 2. 解耦速度损失 (Decoupled Velocity Loss)
        # ==========================================
        # 4号点是 Pelvis (Root)
        root_idx = 4 
        
        # A. 全局位移速度 (Root Velocity)
        # 只看根节点每帧移动了多少
        pred_root = pred[:, :, root_idx:root_idx+1, :] # [B, T, 1, 3]
        gt_root = gt[:, :, root_idx:root_idx+1, :]
        
        pred_root_vel = pred_root[:, 1:] - pred_root[:, :-1]
        gt_root_vel = gt_root[:, 1:] - gt_root[:, :-1]
        
        loss_root_vel = self.l1_reduce(pred_root_vel, gt_root_vel)
        
        # B. 局部相对速度 (Local Pose Velocity)
        # 关键步骤：减去根节点坐标，变成"以骨盆为中心"的局部姿态
        # 这样人就算跑出100米远，local_pose 也是在原点附近动，纯粹反映肢体动作
        pred_local = pred - pred_root # Broadcasting [B, T, 17, 3]
        gt_local = gt - gt_root
        
        pred_local_vel = pred_local[:, 1:] - pred_local[:, :-1]
        gt_local_vel = gt_local[:, 1:] - gt_local[:, :-1]
        
        # 这里也可以选择乘以 part_weights，让模型更关注手臂的局部运动细节
        # raw_local_vel_loss = self.l1(pred_local_vel, gt_local_vel)
        # loss_local_vel = (raw_local_vel_loss * self.part_weights[:,:,:,:]).mean()
        # 暂时用简单的 mean:
        loss_local_vel = self.l1_reduce(pred_local_vel, gt_local_vel)
        
        
        # ==========================================
        # 3. 骨长一致性损失 (Bone Loss)
        # ==========================================
        pred_u, pred_v = pred[:, :, self.bone_u], pred[:, :, self.bone_v]
        gt_u, gt_v = gt[:, :, self.bone_u], gt[:, :, self.bone_v]
        
        # pred_bone_len = torch.norm(pred_u - pred_v, dim=-1)
        # gt_bone_len = torch.norm(gt_u - gt_v, dim=-1)
        pred_bone_len = torch.norm(pred_u - pred_v + 1e-8, dim=-1)
        gt_bone_len = torch.norm(gt_u - gt_v + 1e-8, dim=-1)
        
        loss_bone = self.l1_reduce(pred_bone_len, gt_bone_len)
        
        
        # ==========================================
        # 总 Loss 聚合
        # ==========================================
        total_loss = (
            self.weights['pos'] * weighted_pos_loss +
            self.weights['root_vel'] * loss_root_vel +
            self.weights['local_vel'] * loss_local_vel + # 建议给这个权重高一点
            self.weights['bone'] * loss_bone
        )
        
        return total_loss, weighted_pos_loss, loss_root_vel, loss_local_vel, loss_bone


# --- 在 train_one_epoch 函数中 ---
def train_one_epoch(model, loader, criterion, optimizer, device): 
    model.train()
    
    # 初始化一个字典来记录各项 Loss 的累计值
    loss_meters = {
        'total': 0.0,
        'pos': 0.0,
        'root': 0.0,
        'local': 0.0,
        'bone': 0.0
    }
    
    for batch_pc, batch_skel, batch_mask in tqdm(loader, desc="Training"):
        # 1. 数据送入 GPU
        batch_pc = batch_pc.to(device)
        batch_skel = batch_skel.to(device)
        batch_mask = batch_mask.to(device)
        
        optimizer.zero_grad()
        
        # 2. 混合精度上下文
        with torch.amp.autocast('cuda', dtype=torch.bfloat16): 
            # 传入 mask (如果有补零点，Transformer 需要 mask 掉)
            pred_skel = model(batch_pc, mask=batch_mask) 
            if torch.isnan(pred_skel).any():
                print(f"💥 严重警告：模型在第 {i} 个 Batch 输出了 NaN！(可能是权重已损坏或梯度爆炸)")
                break
            # 【关键修改】：必须接住 5 个返回值
            # total_loss 用于反向传播，其他的用于记录日志
            loss, loss_pos, loss_root, loss_local, loss_bone = criterion(pred_skel, batch_skel)
        
        # 3. 反向传播 (只对 total_loss 进行)
        # scaler.scale(loss).backward()
        # scaler.unscale_(optimizer)
        # torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        # scaler.step(optimizer)
        # scaler.update()
        # 直接反向传播 (不要 Scaler)
        loss.backward()
        
        # 梯度裁剪 (保留这个好习惯)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        # 4. 累计各项 Loss (使用 .item() 转换为 python float，防止显存泄漏)
        loss_meters['total'] += loss.item()
        loss_meters['pos'] += loss_pos.item()
        loss_meters['root'] += loss_root.item()
        loss_meters['local'] += loss_local.item()
        loss_meters['bone'] += loss_bone.item()
        
    # 计算平均值
    num_batches = len(loader)
    avg_losses = {k: v / num_batches for k, v in loss_meters.items()}
    
    # 返回一个字典，包含所有 loss 的平均值
    return avg_losses

@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    
    total_loss = 0
    # 初始化累计器
    total_mpjpe = 0 
    # [关键] 初始化一个长度为 17 的 tensor 来累计每个关节的误差
    total_mpjpe_per_joint = torch.zeros(17, device=device) 
    
    num_samples = 0 # 记录总帧数 (Batch * Time)
    
    for batch_pc, batch_skel, batch_mask in loader:
        batch_pc = batch_pc.to(device)
        batch_skel = batch_skel.to(device)
        batch_mask = batch_mask.to(device)
        
        # 混合精度推理
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            pred_skel = model(batch_pc, mask=batch_mask)
            loss, _, _, _, _ = criterion(pred_skel, batch_skel)
        
        total_loss += loss.item()
        
        # --- 计算 MPJPE ---
        # 1. 差异
        diff = (pred_skel - batch_skel).float() # [B, T, 17, 3]
        
        # 2. 欧氏距离 (每帧、每个关节)
        error = torch.norm(diff, dim=-1) * 1000.0 # [B, T, 17] (mm)
        
        # 3. 累计总平均误差
        total_mpjpe += error.mean().item() # 只是为了看个大概
        
        # 4. [关键] 累计每个关节的误差
        # 先把 Batch 和 Time 维度求和，剩下 [17]
        total_mpjpe_per_joint += error.sum(dim=(0, 1))
        
        # 统计样本数 (B * T)
        num_samples += (batch_skel.shape[0] * batch_skel.shape[1])
        
    # 计算平均值
    avg_loss = total_loss / len(loader)
    avg_mpjpe = total_mpjpe / len(loader) # 粗略平均
    
    # [关键] 计算精确的每个关节平均误差
    avg_mpjpe_per_joint = total_mpjpe_per_joint / num_samples # [17]
    
    return avg_loss, avg_mpjpe, avg_mpjpe_per_joint.cpu().numpy()


def visualize_prediction(model, loader, device, writer, epoch):
    """从验证集取第一个 batch，画出第一张帧的 GT 与 Pred 的 3D 散点图并写入 TensorBoard。"""
    model.eval()
    with torch.no_grad():
        for batch_pc, batch_skel, batch_mask in loader:
            batch_pc = batch_pc.to(device)
            batch_mask = batch_mask.to(device)
            pred = model(batch_pc, mask=batch_mask) # [B, T, J, 3]

            pred_np = pred[0, 0].cpu().numpy()
            gt_np = batch_skel[0, 0].cpu().numpy()

            fig = plt.figure(figsize=(5,5))
            ax = fig.add_subplot(111, projection='3d')
            ax.scatter(gt_np[:,0], gt_np[:,1], gt_np[:,2], c='green', label='GT')
            ax.scatter(pred_np[:,0], pred_np[:,1], pred_np[:,2], c='red', marker='^', label='Pred')
            ax.legend()
            ax.set_title(f'Epoch {epoch} sample')

            buf = BytesIO()
            plt.savefig(buf, format='png')
            plt.close(fig)
            buf.seek(0)
            img = Image.open(buf).convert('RGB')
            img = np.array(img)
            img = img.transpose(2, 0, 1)  # HWC -> CHW
            writer.add_image('Prediction/sample', img, epoch, dataformats='CHW')
            break


class EarlyStopping:
    def __init__(self, patience=20, verbose=False, delta=0, path='best_model.pth'):
        """
        Args:
            patience (int): 当验证集 loss 在 patience 个 epoch 内没有改善时，停止训练。
                            【关键】对于 WarmRestarts，建议设为 15 或 20 以上。
            verbose (bool): 是否打印日志。
            delta (float): 只有改善幅度超过 delta 才算改善。
            path (str): 模型保存路径。
        """
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.inf
        self.delta = delta
        self.path = path

    def __call__(self, val_metric, model):
        # 假设 val_metric 是 MPJPE (越小越好)
        # 如果是 Accuracy (越大越好)，这里要取负号
        score = -val_metric

        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_metric, model)
        elif score < self.best_score + self.delta:
            # 性能没有显著提升
            self.counter += 1
            if self.verbose:
                print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            # 性能提升了，重置计数器
            self.best_score = score
            self.save_checkpoint(val_metric, model)
            self.counter = 0

    def save_checkpoint(self, val_loss, model):
        '''保存模型'''
        if self.verbose:
            print(f'Validation metric improved ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ...')
        torch.save(model.state_dict(), self.path)
        self.val_loss_min = val_loss


def main():
    config = Config()
    
    # ==========================================
    # 0. 初始化可视化工具 (TensorBoard & CSV)
    # ==========================================
    run_name = f"run_{time.strftime('%Y%m%d_%H%M%S')}"
    writer = SummaryWriter(log_dir=f"runs/{run_name}")
    csv_path = f"logs/{run_name}_joints.csv"
    os.makedirs("logs", exist_ok=True)
    

    with open(csv_path, 'w') as f:
        f.write("Epoch," + ",".join(JOINT_NAMES) + "\n")

    # ==========================================
    # 1. 数据准备 (RAM Cache 模式)
    # ==========================================
    # augment=True/False 必须在 Dataset __init__ 中处理
    train_set = RadarPoseDataset(config.data_root, config=config, split='train', augment=True)
    val_set = RadarPoseDataset(config.data_root, config=config, split='val', augment=False)
    
    print(f"Dataset Loaded into RAM: Train={len(train_set)}, Val={len(val_set)}")

    # --- DataLoader 设置 (针对 100G 内存优化) ---
    train_loader = DataLoader(
        train_set, 
        batch_size=config.batch_size, 
        shuffle=True, 
        # 建议开启多进程处理数据增强，4090太快了，CPU单核可能跟不上
        num_workers=8,        
        pin_memory=True,
        persistent_workers=True # 开启这个避免每个epoch重新初始化worker
    )
    
    val_loader = DataLoader(
        val_set, 
        batch_size=config.batch_size, 
        shuffle=False, 
        num_workers=4, # 验证集也可以开一点
        pin_memory=True,
        persistent_workers=True
    )
    
    # ==========================================
    # 2. 模型与优化器
    # ==========================================
    model = RadarPoseNet(config).to(config.device)
    
    # --- PyTorch 2.0 编译 (4090D 必开) ---
    print("Compiling model...")
    try:
        model = torch.compile(model) 
    except Exception as e:
        print(f"Warning: torch.compile failed ({e}), running in eager mode.")

    # --- Loss 设置 (使用黄金均衡版权重) ---
    criterion = PoseLoss(
        w_pos = 1.0,        # 基准
        w_root_vel = 1.0,   # 轨迹约束
        w_local_vel = 2.0,  # 【重点】压制局部抖动
        w_bone = 0.5,       # 刚体约束
        w_torso = 1.0,      
        w_arm = 2.0,        # 【重点】强行提升手臂关注度
        w_leg = 2.0         
    ).to(config.device)     # Loss 里的 buffer 也要上 GPU

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=1e-2)
    
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2, eta_min=1e-6
    )
    
    # --- 混合精度 Scaler ---
    # scaler = torch.amp.GradScaler('cuda')

    # ==========================================
    # 3. 训练循环
    # ==========================================
    # 初始化早停 (Patience 设大点以适应 WarmRestart)
    early_stopping = EarlyStopping(patience=20, verbose=True, path="best_model.pth")
    
    print(f"🚀 Start Training on {config.device} with Batch Size {config.batch_size}...")
    
    for epoch in range(config.epochs):
        # --- A. 训练 ---
        # 返回的是一个字典: {'total':..., 'pos':..., 'bone':...}
        train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, config.device
        )

        # --- B. 验证 ---
        # 假设 validate 返回 3 个值 (Loss, MPJPE, Per-Joint-Error)
        val_loss, val_mpjpe, val_per_joint = validate(model, val_loader, criterion, config.device)
        
        # --- C. 调度器步进 ---
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]

        # --- D. 记录可视化 (TensorBoard) ---
        # 记录训练集各项 Loss
        writer.add_scalar('Train/Total', train_metrics['total'], epoch)
        writer.add_scalar('Train/Pos', train_metrics['pos'], epoch)
        writer.add_scalar('Train/Root', train_metrics['root'], epoch)
        writer.add_scalar('Train/Local', train_metrics['local'], epoch)
        writer.add_scalar('Train/Bone', train_metrics['bone'], epoch)
        writer.add_scalar('Misc/LR', current_lr, epoch)
        
        # 记录验证集
        writer.add_scalar('Val/Total', val_loss, epoch)
        writer.add_scalar('Val/MPJPE', val_mpjpe, epoch)
        # 记录每个关节的误差
        for i, name in enumerate(JOINT_NAMES):
            writer.add_scalar(f'Val_Joints/{name}', val_per_joint[i], epoch)

        # --- E. 写入 CSV ---
        err_str = ",".join([f"{x:.2f}" for x in val_per_joint])
        with open(csv_path, 'a') as f:
            f.write(f"{epoch+1},{err_str}\n")

        # --- F. 打印日志 ---
        print(f"Epoch {epoch+1}/{config.epochs} | LR: {current_lr:.2e}")
        print(f"  [Train] Total: {train_metrics['total']:.4f} | "
              f"Pos: {train_metrics['pos']:.4f} | "
              f"Root: {train_metrics['root']:.4f} | "
              f"Local: {train_metrics['local']:.4f} | "
              f"Bone: {train_metrics['bone']:.4f}")
        print(f"  [Val]   Loss: {val_loss:.4f} | MPJPE: {val_mpjpe:.2f} mm")
        
        # --- G. 早停与保存 ---
        # EarlyStopping 内部逻辑：
        # 如果 val_mpjpe 创新低 -> 自动保存到 best_model.pth -> 更新 best_score
        # 如果 连续 patience 次没创新低 -> early_stop = True
        early_stopping(val_mpjpe, model)
        
        if early_stopping.early_stop:
            print("🚀 Early stopping triggered! Training finished.")
            break
            
    # 训练结束，关闭 Writer
    writer.close()
    
    # 加载最优模型进行最终确认
    if os.path.exists("best_model.pth"):
        model.load_state_dict(torch.load("best_model.pth"))
        print(f"Done. Loaded Best Model (MPJPE: {early_stopping.val_loss_min:.2f} mm)")
    else:
        print("Done. No best model saved (maybe did not improve).")

if __name__ == "__main__":
    main()