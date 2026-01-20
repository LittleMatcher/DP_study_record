# Diffusion Policy 网络架构与数据流图

本文档基于 `train_diffusion_unet_umi_bimanual_relative_workspace.yaml` 配置文件，详细描述双臂操作任务的完整数据流和网络结构。

## 目录
1. [系统概述](#系统概述)
2. [数据流图](#数据流图)
3. [网络结构](#网络结构)
4. [训练流程](#训练流程)
5. [推理流程](#推理流程)

---

## 系统概述

### 配置概览
- **Policy**: `DiffusionUnetTimmPolicy` (基于 UNet 的扩散策略)
- **观测编码器**: `TimmObsEncoder` (使用 ViT-Base/CLIP 预训练模型)
- **扩散模型**: `ConditionalUnet1D` (1D UNet 用于动作轨迹生成)
- **噪声调度器**: `DDIMScheduler` (100 训练步数，20 推理步数)
- **任务类型**: 双臂操作 (bimanual manipulation)
- **动作步数**: 8 步 (horizon)

### 关键参数
```yaml
n_action_steps: 8                    # 动作序列长度
num_train_timesteps: 100             # 扩散训练时间步
num_inference_steps: 20              # 扩散推理时间步
obs_as_global_cond: True             # 观测作为全局条件
diffusion_step_embed_dim: 128        # 时间步嵌入维度
down_dims: [256, 512, 1024]          # UNet 下采样维度
kernel_size: 5                       # 卷积核大小
n_groups: 8                          # GroupNorm 组数
```

---

## 数据流图

### 1. 训练数据流

```
┌─────────────────────────────────────────────────────────────────────┐
│                          训练数据流                                  │
└─────────────────────────────────────────────────────────────────────┘

数据集 (Zarr ReplayBuffer)
    │
    ├─> UmiDataset.__getitem__(idx)
    │   │
    │   ├─> 读取观测 (obs):
    │   │   ├─> RGB 图像: camera0_rgb, camera1_rgb
    │   │   │   └─> Shape: (T, C=3, H=224, W=224), float32 [0,1]
    │   │   │
    │   │   ├─> 低维观测:
    │   │   │   ├─> robot0_eef_pos: (T, 3)           # 左手位置
    │   │   │   ├─> robot0_eef_rot_axis_angle: (T, 6) # 左手旋转 (6D)
    │   │   │   ├─> robot0_gripper_width: (T, 1)      # 左手夹爪
    │   │   │   ├─> robot1_eef_pos: (T, 3)           # 右手位置
    │   │   │   ├─> robot1_eef_rot_axis_angle: (T, 6) # 右手旋转 (6D)
    │   │   │   ├─> robot1_gripper_width: (T, 1)      # 右手夹爪
    │   │   │   └─> right_in_left_pose: (T, 9)        # 右手相对左手位姿
    │   │   │       └─> [pos(3) + rot6d(6)]
    │   │   │
    │   │   └─> 位姿转换 (relative workspace):
    │   │       └─> 转换为相对当前帧最后一帧的位姿表示
    │   │
    │       └─> 读取动作 (action):
    │       └─> Shape: (T=8, D=20)  # 每条手臂 10 维 (pos3+rot6d6+gripper1)
    │
    ├─> BatchLoader
    │   └─> Batch Shape: (B=32, T, ...)
    │
    └─> Policy.compute_loss(batch)
        │
        ├─> 1. 归一化
        │   ├─> Normalizer.normalize(obs)  → nobs
        │   └─> Normalizer['action'].normalize(action) → nactions
        │
        ├─> 2. 观测编码
        │   └─> TimmObsEncoder(nobs) → global_cond
        │       └─> Shape: (B, obs_feature_dim)
        │
        ├─> 3. 扩散过程
        │   ├─> Sample noise: ε ~ N(0, I), Shape: (B, T=8, D_a=20)
        │   ├─> Sample timestep: t ~ U[0, 100]
        │   ├─> Add noise: x_t = sqrt(α_t) * x_0 + sqrt(1-α_t) * ε
        │   └─> Predict: ε_pred = UNet(x_t, t, global_cond), Shape: (B, T=8, D_a=20)
        │
        └─> 4. 损失计算
            └─> Loss = MSE(ε_pred, ε)
```

### 2. 推理数据流

```
┌─────────────────────────────────────────────────────────────────────┐
│                          推理数据流                                  │
└─────────────────────────────────────────────────────────────────────┘

观测输入 (obs_dict)
    │
    ├─> 归一化: Normalizer.normalize(obs) → nobs
    │
    ├─> 观测编码: TimmObsEncoder(nobs) → global_cond
    │   └─> Shape: (B, obs_feature_dim)
    │
    ├─> 扩散采样 (DDIM):
    │   │
    │   ├─> 初始化: x_T ~ N(0, I), Shape: (B, T=8, action_dim=14)
    │   │
    │   ├─> 迭代 (t = 100 → 0, 20步):
    │   │   │
    │   │   ├─> 条件注入: x_t[condition_mask] = condition_data
    │   │   │
    │   │   ├─> UNet 预测: ε_pred = UNet(x_t, t, global_cond)
    │   │   │
    │   │   └─> 去噪: x_{t-1} = DDIM_step(x_t, ε_pred, t)
    │   │
    │   └─> 输出: x_0 (归一化动作)
    │
    ├─> 反归一化: Normalizer['action'].unnormalize(x_0) → action_pred
    │
    └─> 返回: action_pred, Shape: (B, T=8, action_dim=20)
```

---

## 网络结构

### 1. 整体架构

```
┌─────────────────────────────────────────────────────────────────────┐
│                    DiffusionUnetTimmPolicy                          │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  ┌──────────────────────┐         ┌──────────────────────────┐    │
│  │   TimmObsEncoder     │         │   ConditionalUnet1D      │    │
│  │  (观测编码器)        │         │    (扩散模型)            │    │
│  ├──────────────────────┤         ├──────────────────────────┤    │
│  │ Input: obs_dict      │         │ Input: noisy_action      │    │
│  │   - RGB: (B,T,C,H,W) │         │   - x_t: (B, T, D_a)     │    │
│  │   - LowDim: (B,T,D)  │         │   - t: timestep          │    │
│  │                      │         │   - cond: global_cond    │    │
│  │ Output: global_cond  │────────>│                          │    │
│  │   - (B, D_feat)      │         │ Output: noise_pred       │    │
│  └──────────────────────┘         │   - ε_pred: (B, T, D_a)  │    │
│                                    └──────────────────────────┘    │
│                                             │                       │
│                                             v                       │
│                                    ┌──────────────────────────┐    │
│                                    │   DDIMScheduler          │    │
│                                    │   (去噪调度器)           │    │
│                                    └──────────────────────────┘    │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

### 2. TimmObsEncoder 详细结构

```
┌─────────────────────────────────────────────────────────────────────┐
│                         TimmObsEncoder                              │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  输入观测字典 (obs_dict):                                           │
│    ├─> RGB 图像:                                                    │
│    │   ├─> camera0_rgb: (B, T=2, C=3, H=224, W=224)                │
│    │   └─> camera1_rgb: (B, T=2, C=3, H=224, W=224)                │
│    │                                                                 │
│    │   ┌─> Reshape: (B*T, C, H, W)                                 │
│    │   ├─> Image Transform:                                         │
│    │   │   ├─> RandomCrop(ratio=0.95)                              │
│    │   │   ├─> RandomRotation(±5°)                                 │
│    │   │   ├─> ColorJitter                                         │
│    │   │   └─> ImageNet Normalization                               │
│    │   │                                                                 │
│    │   ├─> ViT-Base/CLIP (timm):                                    │
│    │   │   ├─> Patch Embedding: (B*T, 197, 768)  # 196 patches + CLS│
│    │   │   ├─> Transformer Blocks (12 layers)                       │
│    │   │   └─> CLS Token: (B*T, 768)                                │
│    │   │                                                                 │
│    │   └─> Reshape: (B, T*768)                                      │
│    │                                                                 │
│    └─> 低维观测:                                                     │
│        ├─> robot0_eef_pos: (B, T=2, 3)                              │
│        ├─> robot0_eef_rot_axis_angle: (B, T=2, 6)                   │
│        ├─> robot0_gripper_width: (B, T=2, 1)                        │
│        ├─> robot1_eef_pos: (B, T=2, 3)                              │
│        ├─> robot1_eef_rot_axis_angle: (B, T=2, 6)                   │
│        ├─> robot1_gripper_width: (B, T=2, 1)                        │
│        └─> right_in_left_pose: (B, T=2, 9)                          │
│            └─> Flatten: (B, T*D_lowdim)                             │
│                                                                     │
│  特征拼接:                                                           │
│    └─> Concatenate: (B, D_feat)                                     │
│        └─> D_feat = 2*768 + 2*(3+6+1+3+6+1+9) = 1536 + 58 = 1594   │
│                                                                     │
│  输出: global_cond, Shape: (B, 1594)                                │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

### 3. ConditionalUnet1D 详细结构

```
┌─────────────────────────────────────────────────────────────────────┐
│                       ConditionalUnet1D                             │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  输入:                                                               │
│    ├─> sample (x_t): (B, T=8, D_a=14)   # 噪声动作序列             │
│    ├─> timestep (t): (B,)                # 扩散时间步              │
│    └─> global_cond: (B, D_feat=1594)    # 全局条件特征             │
│                                                                     │
│  ┌────────────────────────────────────────────────────────────┐    │
│  │  时间步编码 (Time Embedding)                                │    │
│  ├────────────────────────────────────────────────────────────┤    │
│  │  SinusoidalPosEmb(d=128)                                   │    │
│  │    └─> Linear(128 → 512) → Mish → Linear(512 → 128)        │    │
│  │    └─> time_emb: (B, 128)                                   │    │
│  │                                                              │    │
│  │  Concat [time_emb, global_cond] → global_feature: (B, 1722)│    │
│  └────────────────────────────────────────────────────────────┘    │
│                                                                     │
│  ┌────────────────────────────────────────────────────────────┐    │
│  │  U-Net 主干 (Down-Up Architecture)                          │    │
│  ├────────────────────────────────────────────────────────────┤    │
│  │                                                              │    │
│  │  下采样路径 (Down Path):                                     │    │
│  │    Input: (B, 8, 14)                                         │    │
│  │      │                                                       │    │
│  │      ├─> ConditionalResidualBlock1D(14 → 256, k=5)          │    │
│  │      │   ├─> Conv1dBlock(14 → 256)                          │    │
│  │      │   ├─> FiLM Modulation (global_feature)               │    │
│  │      │   └─> Conv1dBlock(256 → 256)                         │    │
│  │      │                                                       │    │
│  │      ├─> ConditionalResidualBlock1D(256 → 256, k=5)         │    │
│  │      │                                                       │    │
│  │      ├─> Downsample1D(256 → 512) → (B, 4, 256)              │    │
│  │      │   [保存 skip connection: h[0]]                        │    │
│  │      │                                                       │    │
│  │      ├─> ConditionalResidualBlock1D(256 → 512, k=5)         │    │
│  │      ├─> ConditionalResidualBlock1D(512 → 512, k=5)         │    │
│  │      ├─> Downsample1D(512 → 1024) → (B, 2, 512)             │    │
│  │      │   [保存 skip connection: h[1]]                        │    │
│  │      │                                                       │    │
│  │      └─> ConditionalResidualBlock1D(512 → 1024, k=5)        │    │
│  │                                                                 │
│  │  中间层 (Middle):                                              │    │
│  │      ├─> ConditionalResidualBlock1D(1024 → 1024, k=5)        │    │
│  │      └─> ConditionalResidualBlock1D(1024 → 1024, k=5)        │    │
│  │                                                                 │
│  │  上采样路径 (Up Path):                                         │    │
│  │      ├─> Concat [h[1], current] → (B, 1536, 2)               │    │
│  │      ├─> ConditionalResidualBlock1D(1536 → 512, k=5)         │    │
│  │      ├─> ConditionalResidualBlock1D(512 → 512, k=5)          │    │
│  │      ├─> Upsample1D(512 → 256) → (B, 4, 512)                 │    │
│  │      │                                                       │    │
│  │      ├─> Concat [h[0], current] → (B, 768, 4)                │    │
│  │      ├─> ConditionalResidualBlock1D(768 → 256, k=5)          │    │
│  │      ├─> ConditionalResidualBlock1D(256 → 256, k=5)          │    │
│  │      └─> Upsample1D(256 → 14) → (B, 8, 256)                  │    │
│  │                                                                 │
│  │  Final Conv:                                                   │    │
│  │      └─> Conv1d(256 → 14, k=1) → (B, 8, 14)                   │    │
│  │                                                                 │
│  │  Rearrange: (B, 8, 14) → (B, 14, 8) → (B, 8, 14)             │    │
│  └────────────────────────────────────────────────────────────┘    │
│                                                                     │
│  输出: ε_pred, Shape: (B, T=8, D_a=20)                             │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

### 4. ConditionalResidualBlock1D 详细结构

```
┌─────────────────────────────────────────────────────────────────────┐
│                 ConditionalResidualBlock1D                          │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  输入:                                                               │
│    ├─> x: (B, C_in, T)         # 输入特征序列                       │
│    └─> cond: (B, D_cond)       # 条件特征 (global_feature)          │
│                                                                     │
│  处理流程:                                                           │
│    ┌─────────────────────────────────────────────────────────┐     │
│    │  1. Conv1dBlock(C_in → C_out)                           │     │
│    │     ├─> Conv1d + GroupNorm + Mish                        │     │
│    │     └─> out_1: (B, C_out, T)                            │     │
│    │                                                          │     │
│    │  2. FiLM Modulation (Feature-wise Linear Modulation)     │     │
│    │     ├─> Linear(D_cond → C_out*2)  # cond_predict_scale   │     │
│    │     ├─> Split → scale: (B, C_out, 1), bias: (B, C_out,1)│     │
│    │     └─> out_1 = scale * out_1 + bias                     │     │
│    │                                                          │     │
│    │  3. Conv1dBlock(C_out → C_out)                           │     │
│    │     └─> out_2: (B, C_out, T)                            │     │
│    │                                                          │     │
│    │  4. Residual Connection                                  │     │
│    │     ├─> x_res = Conv1d(C_in → C_out, k=1)(x)            │     │
│    │     └─> output = out_2 + x_res                           │     │
│    └─────────────────────────────────────────────────────────┘     │
│                                                                     │
│  输出: (B, C_out, T)                                                │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

### 5. Conv1dBlock 详细结构

```
┌─────────────────────────────────────────────────────────────────────┐
│                         Conv1dBlock                                │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  结构:                                                               │
│    Conv1d(in_channels, out_channels, kernel_size, padding='same')  │
│      ↓                                                              │
│    GroupNorm(n_groups, out_channels)                               │
│      ↓                                                              │
│    Mish()  # 激活函数                                                │
│                                                                     │
│  参数:                                                               │
│    - kernel_size: 5                                                 │
│    - n_groups: 8                                                    │
│    - padding: 'same' (保持序列长度)                                  │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 训练流程

### 详细训练步骤

```python
def compute_loss(batch):
    # 1. 归一化
    nobs = normalizer.normalize(batch['obs'])
    nactions = normalizer['action'].normalize(batch['action'])
    # nactions: (B, T=8, D_a=20)
    
    # 2. 观测编码
    global_cond = obs_encoder(nobs)
    # global_cond: (B, D_feat)  # 特征维度取决于实际观测配置
    
    # 3. 扩散前向过程
    # 采样噪声
    noise = torch.randn_like(nactions)
    # 输入扰动 (Input Perturbation)
    noise_new = noise + 0.1 * torch.randn_like(nactions)
    
    # 采样时间步
    timesteps = torch.randint(0, 100, (B,))
    
    # 添加噪声
    noisy_trajectory = scheduler.add_noise(nactions, noise_new, timesteps)
    # noisy_trajectory: (B, T=8, D_a=20)
    
    # 4. UNet 预测
    pred = model(noisy_trajectory, timesteps, 
                 local_cond=None, global_cond=global_cond)
    # pred: (B, T=8, D_a=20)  # 预测的噪声
    
    # 5. 计算损失
    target = noise  # 目标是原始噪声
    loss = F.mse_loss(pred, target)
    
    return loss
```

### 损失函数

- **类型**: Mean Squared Error (MSE)
- **目标**: 预测的噪声 ε_pred vs 真实噪声 ε
- **公式**: L = ||ε_pred - ε||²

---

## 推理流程

### 详细推理步骤 (DDIM)

```python
def predict_action(obs_dict):
    # 1. 归一化观测
    nobs = normalizer.normalize(obs_dict)
    
    # 2. 编码观测
    global_cond = obs_encoder(nobs)
    # global_cond: (B, D_feat=1594)
    
    # 3. 初始化采样
    trajectory = torch.randn(B, T=8, D_a=20)
    # trajectory: (B, 8, 20)
    
    # 4. DDIM 采样 (20步)
    scheduler.set_timesteps(20)
    for t in scheduler.timesteps:  # t: 100 → 0
        # 条件注入 (如果有固定前缀)
        trajectory[condition_mask] = condition_data[condition_mask]
        
        # UNet 预测
        noise_pred = model(trajectory, t, 
                          local_cond=None, 
                          global_cond=global_cond)
        
        # DDIM 去噪
        trajectory = scheduler.step(noise_pred, t, trajectory).prev_sample
    
    # 5. 反归一化
    action_pred = normalizer['action'].unnormalize(trajectory)
    
    return {'action_pred': action_pred}  # (B, 8, 20)
```

### DDIM 去噪公式

对于时间步 t → t-Δt:

```
x_{t-Δt} = sqrt(α_{t-Δt}) * (x_t - sqrt(1-α_t) * ε_pred) / sqrt(α_t) 
         + sqrt(1-α_{t-Δt}) * ε_pred
```

其中:
- α_t: 噪声调度系数 (cumulative product of (1-β_t))
- ε_pred: UNet 预测的噪声

---

## 数据维度总结

### 输入维度

| 组件 | 维度 | 说明 |
|------|------|------|
| RGB 图像 | (B, T=2, C=3, H=224, W=224) | 两个相机，每个2帧 |
| robot0_eef_pos | (B, T=2, 3) | 左手位置 |
| robot0_eef_rot_axis_angle | (B, T=2, 6) | 左手旋转 (6D) |
| robot0_gripper_width | (B, T=2, 1) | 左手夹爪 |
| robot1_eef_pos | (B, T=2, 3) | 右手位置 |
| robot1_eef_rot_axis_angle | (B, T=2, 6) | 右手旋转 (6D) |
| robot1_gripper_width | (B, T=2, 1) | 右手夹爪 |
| right_in_left_pose | (B, T=2, 9) | 相对位姿 (pos3+rot6d6) |

### 中间维度

| 组件 | 维度 | 说明 |
|------|------|------|
| RGB 特征 (每个相机) | (B*T, 768) | ViT CLS token |
| 低维特征 | (B, T*58) | 扁平化的低维观测 |
| global_cond | (B, 1594) | 拼接后的观测特征 |
| time_emb | (B, 128) | 时间步嵌入 |
| global_feature | (B, 1722) | [time_emb, global_cond] |

### 输出维度

| 组件 | 维度 | 说明 |
|------|------|------|
| noisy_trajectory (训练) | (B, T=8, D_a=20) | 噪声动作序列 |
| noise_pred | (B, T=8, D_a=20) | 预测的噪声 |
| action_pred (推理) | (B, T=8, D_a=20) | 最终动作预测 |

---

## 关键设计决策

### 1. 观测编码
- **RGB**: 使用 ViT-Base/CLIP 预训练模型，提取 CLS token 作为特征
- **低维**: 直接扁平化拼接
- **融合**: 简单拼接所有特征作为全局条件

### 2. 扩散过程
- **训练**: 100步，使用 DDPM 噪声调度
- **推理**: 20步 DDIM，加速采样
- **条件注入**: 通过 FiLM modulation 在 UNet 各层注入全局条件

### 3. 动作表示
- **格式**: 20维 = [左手(10) + 右手(10)]
  - 每条手臂: pos(3) + rot6d(6) + gripper(1)
- **相对化**: 观测和动作都转换为相对于当前帧最后一帧的相对表示

### 4. 归一化策略
- **位置**: Range Normalizer (基于统计范围)
- **旋转**: Identity Normalizer (保持原始分布)
- **夹爪**: Range Normalizer
- **图像**: 直接 [0,1] 归一化

---

## 文件结构

```
diffusion_policy/
├── policy/
│   └── diffusion_unet_timm_policy.py      # 主策略类
├── model/
│   ├── vision/
│   │   └── timm_obs_encoder.py            # 观测编码器
│   └── diffusion/
│       ├── conditional_unet1d.py          # UNet 扩散模型
│       └── conv1d_components.py           # 1D 卷积组件
├── dataset/
│   └── umi_dataset.py                     # 数据集加载
└── config/
    ├── train_diffusion_unet_umi_bimanual_relative_workspace.yaml
    └── task/
        └── umi_bimanual_relative.yaml     # 任务配置
```

---

## 参考

- **Diffusion Policy**: [论文链接]
- **DDIM**: Denoising Diffusion Implicit Models
- **FiLM**: Feature-wise Linear Modulation
- **ViT**: Vision Transformer
- **timm**: PyTorch Image Models

---

**文档版本**: 1.0  
**最后更新**: 2026-01-19  
**配置文件**: `train_diffusion_unet_umi_bimanual_relative_workspace.yaml`

