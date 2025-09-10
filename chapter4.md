# 第4章：深度学习在自动驾驶感知中的应用

深度学习技术，特别是Transformer架构的出现，正在彻底改变自动驾驶感知系统的设计范式。从2020年Vision Transformer (ViT)的提出，到2023-2024年各种BEV统一感知架构的成熟，深度学习不仅提升了感知精度，更重要的是提供了端到端优化的可能性。本章将深入探讨这些革命性技术如何解决传统计算机视觉方法的局限性，实现更鲁棒、更通用的自动驾驶感知。

## 4.1 Vision Transformer及其变体

### 4.1.1 ViT原理与自动驾驶适配

Vision Transformer打破了卷积神经网络(CNN)在视觉任务中的垄断地位。其核心思想是将图像划分为固定大小的patch序列，通过自注意力机制建模全局依赖关系。

```
输入图像 (H×W×3)
    ↓
Patch划分 (N个16×16 patches)
    ↓
线性投影 + 位置编码
    ↓
[CLS] token + Patch tokens
    ↓
L层 Transformer Encoder
    ↓
特征表示
```

**自动驾驶场景的特殊考虑**：

1. **多分辨率需求**：远处小目标vs近处大目标
   - Rule of thumb: 使用金字塔结构，远处区域用小patch(8×8)，近处用大patch(32×32)

2. **计算资源约束**：车载平台算力有限
   - Rule of thumb: Token数量控制在1000以内，使用稀疏注意力减少复杂度

3. **时序连续性**：利用帧间相关性
   - Rule of thumb: 复用前帧70%的token计算，仅更新变化区域

### 4.1.2 Swin Transformer与多尺度特征

Swin Transformer通过移动窗口机制解决了ViT的计算复杂度问题，特别适合自动驾驶的多尺度检测需求。

```
Stage 1: 4×4 patch, C维特征
    ↓ (Patch Merging)
Stage 2: 8×8 patch, 2C维特征
    ↓ (Patch Merging)
Stage 3: 16×16 patch, 4C维特征
    ↓ (Patch Merging)
Stage 4: 32×32 patch, 8C维特征
```

**关键创新**：
- **窗口内自注意力**：将注意力限制在M×M窗口内，复杂度从O(N²)降至O(N)
- **移动窗口**：通过窗口偏移实现跨窗口信息交互
- **相对位置编码**：更好地建模空间关系

**性能指标** (基于nuScenes数据集)：
- Swin-T: 81.2% mAP, 42 FPS
- Swin-B: 84.5% mAP, 28 FPS
- ResNet-101基线: 76.3% mAP, 35 FPS

### 4.1.3 计算效率优化策略

**1. Flash Attention**
- 内存访问优化：块级计算减少HBM访问
- 加速比：标准注意力的2-4倍
- Rule of thumb: 序列长度>1024时效果显著

**2. Token Pruning**
- 动态丢弃低重要性token
- 保持性能下降<1%的前提下减少30-50% tokens
- Rule of thumb: 保留注意力分数top-70%的tokens

**3. Knowledge Distillation**
- 大模型指导小模型训练
- 典型配置：Swin-B (teacher) → Swin-T (student)
- 性能保持95%，速度提升3倍

## 4.2 DETR系列检测器

### 4.2.1 端到端目标检测范式

DETR (DEtection TRansformer)消除了传统检测器的手工设计组件(NMS、anchor等)，实现真正的端到端训练。

```
CNN Backbone
    ↓
Transformer Encoder (全局特征建模)
    ↓
Object Queries (可学习的检测槽位)
    ↓
Transformer Decoder (查询-特征交互)
    ↓
预测头 (类别 + 边界框)
```

**核心机制**：
- **二分图匹配**：使用匈牙利算法进行预测与真值的最优匹配
- **Set-based Loss**：无需NMS的集合预测损失

**优势与挑战**：
- ✓ 无需anchor设计和NMS后处理
- ✓ 全局推理能力强
- ✗ 收敛速度慢(需要500 epochs vs YOLO的100 epochs)
- ✗ 小目标检测性能较弱

### 4.2.2 DETR3D：3D空间的查询机制

DETR3D将DETR扩展到3D检测，通过3D空间的object queries直接预测3D边界框。

**关键创新**：
1. **3D Reference Points**：每个query关联一个3D空间位置
2. **多视图特征采样**：将3D点投影到多个相机视图
3. **3D位置编码**：编码深度和3D空间关系

```
3D Object Query (x,y,z)
    ↓
投影到多视图 → 2D特征采样
    ↓
特征聚合 (加权平均或注意力)
    ↓
Transformer Decoder更新
    ↓
3D Box (x,y,z,l,w,h,θ)
```

**性能基准** (nuScenes val set)：
- DETR3D: 34.6% mAP, 41.2% NDS
- BEVDet: 31.2% mAP, 39.6% NDS
- 推理速度: ~15 FPS on V100

### 4.2.3 多视图融合策略

**早期融合 vs 后期融合**：

1. **图像级融合** (早期)：
   - 将多视图图像拼接或编码后融合
   - 优点：共享特征提取，参数效率高
   - 缺点：难以处理视角差异

2. **特征级融合** (中期)：
   - 在BEV空间或3D空间融合特征
   - 优点：几何一致性好
   - 缺点：需要精确标定

3. **决策级融合** (后期)：
   - 各视图独立检测后融合结果
   - 优点：模块化，易于调试
   - 缺点：无法利用互补信息

**Rule of thumb**：
- 6个及以下相机：特征级融合最优
- 8个以上相机：考虑分组处理+决策级融合
- 实时性要求高：图像级融合+轻量backbone

## 4.3 BEV感知网络

### 4.3.1 BEVFormer架构详解

BEVFormer通过空间和时序transformer实现多视图到BEV的特征转换，是目前最成功的BEV感知架构之一。

```
多视图图像
    ↓
Backbone (ResNet/Swin)
    ↓
多尺度特征 {1/8, 1/16, 1/32}
    ↓
BEV Queries (H×W网格)
    ↓
空间Cross-Attention (BEV→2D)
    ↓
时序Self-Attention (BEV_t→BEV_{t-1})
    ↓
BEV特征图
    ↓
检测/分割头
```

**核心组件**：

1. **Spatial Cross-Attention**：
   - 每个BEV位置查询对应3D空间的柱体
   - 柱体采样点投影到各相机视图
   - Deformable attention聚合多视图特征

2. **Temporal Self-Attention**：
   - 对齐历史BEV特征(通过ego-motion)
   - 建模动态物体的运动
   - 提升遮挡物体的检测

**关键超参数设置**：
- BEV分辨率: 200×200 (覆盖100m×100m)
- BEV网格大小: 0.5m
- 历史帧数: 4帧
- 垂直柱体采样: 4个高度

### 4.3.2 BEVDet系列演进

BEVDet通过显式的深度估计实现2D到BEV的转换，计算效率更高。

**BEVDet演进路线**：

```
BEVDet (2021)
├── 显式深度估计
├── LSS视图转换
└── 22.4% mAP

BEVDet4D (2022)
├── 时序融合
├── 速度估计
└── 31.2% mAP

BEVDepth (2022)
├── 深度监督
├── 相机参数编码
└── 35.1% mAP

BEVStereo (2023)
├── 立体匹配
├── 多帧深度
└── 37.8% mAP
```

**深度估计策略对比**：
- 隐式深度(BEVFormer): 精度高但计算量大
- 显式深度(BEVDet): 速度快但需要深度监督
- Rule of thumb: 有LiDAR数据用显式，纯视觉用隐式

### 4.3.3 时序融合机制

时序信息对于速度估计、遮挡处理和地图构建至关重要。

**三种时序融合策略**：

1. **特征级对齐融合**：
```python
# 伪代码
bev_t = current_bev_features
bev_prev = warp(prev_bev_features, ego_motion)
fused_bev = concat([bev_t, bev_prev])
```

2. **递归特征更新**：
```python
# 类似RNN的更新
hidden_state = GRU(current_features, prev_hidden_state)
```

3. **注意力机制融合**：
```python
# Transformer风格
temporal_features = self_attention([bev_t, bev_t-1, ..., bev_t-n])
```

**性能提升** (基于BEVFormer):
- 单帧: 25.2% mAP
- +4帧历史: 31.6% mAP (+6.4%)
- +8帧历史: 32.9% mAP (+7.7%)
- 收益递减规律: 4帧后提升有限

## 4.4 Occupancy Network与体素表示

### 4.4.1 从2D检测到3D占用

占用网格(Occupancy Grid)提供了更细粒度的3D场景理解，是通向端到端驾驶的重要中间表示。

**表示方法演进**：
```
2D Bounding Box
    ↓ (增加高度)
3D Bounding Box
    ↓ (细粒度化)
Occupancy Voxels
    ↓ (连续化)
Neural Radiance Fields
```

**Occupancy Network架构**：
1. **输入**: 多视图图像/点云
2. **3D特征体**: 通过投影或卷积构建
3. **占用预测**: 每个体素的语义类别
4. **输出分辨率**: 典型0.2m×0.2m×0.2m

**Tesla Occupancy Network** (2022):
- 输入: 8个相机
- 输出: 200m×200m×20m空间
- 分辨率: 0.3m
- 类别: 16类语义
- 推理: 10ms on FSD chip

### 4.4.2 神经辐射场(NeRF)在自动驾驶中的应用

NeRF提供连续的3D表示，可以实现任意视角渲染和更精确的几何重建。

**自动驾驶NeRF变体**：

1. **Block-NeRF**: 城市级场景重建
   - 分块处理大场景
   - 动态物体分离
   - 光照条件建模

2. **Neural Scene Graphs**: 动静分离表示
   - 静态背景NeRF
   - 动态物体独立建模
   - 场景图结构组织

3. **StreetSurf**: 道路表面重建
   - 专注路面几何
   - 实时渲染优化
   - 用于仿真验证

**挑战与机遇**：
- ✗ 训练时间长(小时级)
- ✗ 难以处理动态场景
- ✓ 高质量仿真数据生成
- ✓ 稀疏视图重建能力强

### 4.4.3 实时性优化技术

**体素表示的计算瓶颈**：
- 内存占用: 200×200×20×16类 = 12.8M参数
- 3D卷积计算量大
- 稀疏性利用不充分

**优化策略**：

1. **稀疏卷积**：
   - 只处理非空体素
   - 加速比: 5-10倍
   - 框架: SpConv, MinkowskiEngine

2. **多分辨率表示**：
   - 近处高分辨率，远处低分辨率
   - 自适应细分(Octree)
   - 节省70%计算量

3. **量化与剪枝**：
   - INT8量化: 4倍加速，精度损失<1%
   - 结构化剪枝: 移除30%通道
   - 知识蒸馏: 保持95%性能

**部署基准** (on NVIDIA Orin):
- 全精度: 45ms
- INT8量化: 12ms
- +稀疏优化: 8ms
- 目标: <10ms for 10Hz

## 4.5 自监督学习与预训练策略

### 4.5.1 CLIP/DINO在自动驾驶中的迁移

大规模预训练模型为自动驾驶感知提供了强大的特征表示能力，减少了标注数据需求。

**CLIP (Contrastive Language-Image Pre-training) 应用**：

1. **开放词汇检测**：
   - 检测训练时未见过的物体类别
   - 例如："construction cone" → "橙色锥形障碍物"
   - Zero-shot性能: 65% mAP on novel classes

2. **场景理解与描述**：
   - 自然语言描述驾驶场景
   - 用于异常检测和边缘案例识别
   - 典型prompt: "a safe driving scene with..."

3. **多模态对齐**：
```
图像特征 → CLIP Image Encoder → 512维
文本描述 → CLIP Text Encoder → 512维
         ↓
    余弦相似度匹配
```

**DINO (Self-Distillation with No Labels) 特性**：

1. **无监督特征学习**：
   - Teacher-Student自蒸馏框架
   - 不需要标注数据
   - 涌现的物体分割能力

2. **迁移到3D检测**：
   - DINO特征作为2D backbone
   - Fine-tuning仅需50%标注数据
   - 性能达到全监督的95%

**实践建议**：
- Rule of thumb: 先用预训练模型初始化，节省60%训练时间
- 数据少于10k: 冻结backbone，只训练检测头
- 数据10k-100k: 逐层解冻fine-tuning
- 数据>100k: 全模型训练

### 4.5.2 掩码自编码器(MAE)的应用

MAE通过重建被遮挡的图像块学习强大的视觉表示，特别适合自动驾驶的遮挡场景。

**MAE训练策略**：
```
原始图像
    ↓
随机掩码75%的patches
    ↓
Encoder处理可见patches
    ↓
Decoder重建完整图像
    ↓
MSE损失
```

**自动驾驶适配**：

1. **多视图MAE**：
   - 跨视图掩码: 一个视图的patch预测另一视图
   - 学习多视图几何关系
   - 提升10%的3D检测性能

2. **时序MAE**：
   - 掩码未来帧，从历史预测
   - 学习运动模式
   - 用于轨迹预测预训练

3. **语义感知MAE**：
   - 根据语义重要性调整掩码概率
   - 道路区域掩码概率低
   - 天空区域掩码概率高

**预训练收益**：
- ImageNet MAE → nuScenes: +8.2% mAP
- nuScenes自监督MAE: +12.1% mAP
- 训练数据需求减少60%

### 4.5.3 域适应与小样本学习

自动驾驶面临地域、天气、传感器差异等域偏移问题。

**域适应技术**：

1. **对抗训练**：
```
源域特征 → 域判别器 → 域标签
目标域特征 ↗
    ↓
梯度反转层(GRL)
    ↓
特征对齐
```

2. **伪标签自训练**：
   - 在目标域生成伪标签
   - 高置信度样本加入训练
   - 迭代优化
   - Rule of thumb: 置信度阈值>0.9

3. **测试时适应(TTA)**：
   - 推理时在线更新BN统计量
   - 熵最小化微调
   - 适应新环境只需几秒

**小样本学习策略**：

1. **原型网络**：
   - 每类计算原型(特征均值)
   - 最近邻分类
   - 5-shot性能达到全监督的80%

2. **元学习(MAML)**：
   - 学习快速适应的初始化
   - 10个样本即可适应新任务
   - 适合新城市部署

**实际案例**：
- Waymo(美国) → 中国城市: 直接迁移mAP 45%
- +域适应: mAP 68%
- +100个标注样本: mAP 75%
- 全监督(10k样本): mAP 82%

## 4.6 本章小结

深度学习，特别是Transformer架构，已成为自动驾驶感知的核心技术。本章的关键要点：

**技术演进脉络**：
1. CNN → Vision Transformer: 全局建模能力提升
2. 2D检测 → 3D检测 → BEV统一表示: 空间理解深化
3. 监督学习 → 自监督预训练: 数据效率提升
4. 单帧 → 时序融合: 动态理解增强

**核心公式与概念**：

1. **自注意力机制**：
   $$Attention(Q,K,V) = softmax(\frac{QK^T}{\sqrt{d_k}})V$$

2. **BEV投影**：
   $$p_{2d} = K \cdot [R|t] \cdot p_{3d}$$

3. **二分图匹配损失**：
   $$L_{match} = \sum_{i} [-\log p_{\sigma(i)}(c_i) + L_{box}(b_i, b_{\sigma(i)})]$$

4. **域适应对抗损失**：
   $$L = L_{task} - \lambda L_{domain}$$

**性能基准总结** (nuScenes test):
- 最佳纯视觉: BEVFormer-Large 42.5% mAP
- 最佳融合: TransFusion 72.3% mAP
- 实时系统: StreamPETR 38.2% mAP @ 30 FPS

**未来发展方向**：
1. 更大规模预训练(10B+ parameters)
2. 神经架构搜索(NAS)自动设计
3. 端到端可微分pipeline
4. 持续学习与在线适应

## 4.7 练习题

### 基础题

**练习4.1**: Vision Transformer的计算复杂度分析
给定输入图像224×224，patch大小16×16，计算：
a) Token序列长度
b) 标准自注意力的FLOPs
c) 如果使用4×4的窗口注意力，FLOPs减少多少？

<details>
<summary>提示</summary>
考虑序列长度N = (224/16)^2，自注意力复杂度O(N^2)
</details>

<details>
<summary>答案</summary>

a) Token序列长度 = (224/16)^2 = 14^2 = 196

b) 标准自注意力FLOPs ≈ 2N^2d = 2×196^2×768 ≈ 59M

c) 窗口注意力将图像分成(14/4)^2个窗口，每个窗口16个tokens
   FLOPs ≈ (14/4)^2 × 2×16^2×768 ≈ 3.8M
   减少约94%
</details>

**练习4.2**: BEV投影几何
相机内参K，高度h=1.5m，俯仰角θ=10°。一个地面点在BEV中位于(x_bev=10m, y_bev=5m)，计算其图像坐标。

<details>
<summary>提示</summary>
先转换到相机坐标系，考虑俯仰角影响，再投影到图像
</details>

<details>
<summary>答案</summary>

1. BEV到相机坐标系:
   - x_cam = y_bev = 5m
   - y_cam = h = 1.5m  
   - z_cam = x_bev/cos(θ) = 10/cos(10°) ≈ 10.15m

2. 投影到图像(假设fx=fy=1000, cx=cy=500):
   - u = fx × x_cam/z_cam + cx = 1000×5/10.15 + 500 ≈ 993
   - v = fy × y_cam/z_cam + cy = 1000×1.5/10.15 + 500 ≈ 648
</details>

**练习4.3**: DETR匹配策略
5个预测框，3个真值框，匹配成本矩阵如下，使用匈牙利算法找出最优匹配：
```
     GT1  GT2  GT3
P1   0.3  0.8  0.5
P2   0.2  0.4  0.9
P3   0.7  0.3  0.2
P4   0.5  0.6  0.4
P5   0.9  0.2  0.6
```

<details>
<summary>提示</summary>
找出使总成本最小的一对一匹配，未匹配的预测视为背景
</details>

<details>
<summary>答案</summary>

最优匹配:
- P1 → GT1 (0.3)
- P3 → GT3 (0.2)  
- P5 → GT2 (0.2)
- P2, P4 → 背景

总成本: 0.3 + 0.2 + 0.2 = 0.7
</details>

### 挑战题

**练习4.4**: 多帧BEV特征对齐
设计一个算法，将t-1时刻的BEV特征对齐到t时刻。已知车辆运动(Δx, Δy, Δθ)，BEV分辨率0.5m/pixel。

<details>
<summary>提示</summary>
考虑平移和旋转变换，使用双线性插值处理非整数偏移
</details>

<details>
<summary>答案</summary>

算法步骤:
1. 计算像素级偏移:
   - dx_pixel = Δx / 0.5
   - dy_pixel = Δy / 0.5

2. 构建变换矩阵:
   ```
   M = [cos(Δθ)  -sin(Δθ)  dx_pixel]
       [sin(Δθ)   cos(Δθ)  dy_pixel]
   ```

3. 对每个目标位置(i,j):
   - 逆变换找源位置: [i',j'] = M^(-1) × [i,j,1]
   - 双线性插值获取特征值

4. 边界处理:
   - padding='zero'用于视野外区域
   - 或使用历史多帧信息填充

时间复杂度: O(HW)，其中H,W为BEV尺寸
</details>

**练习4.5**: 自监督预训练策略设计
你有100万帧未标注的驾驶数据，设计一个多任务自监督预训练方案，要求结合至少3种自监督方法。

<details>
<summary>提示</summary>
考虑图像重建、时序预测、多视图一致性等任务
</details>

<details>
<summary>答案</summary>

多任务自监督方案:

1. **MAE重建任务** (权重0.3):
   - 随机掩码70% patches
   - 重建RGB值
   - 学习局部特征

2. **时序预测任务** (权重0.3):
   - 输入: t-3, t-2, t-1帧
   - 预测: t帧的特征
   - 学习运动模式

3. **多视图对比学习** (权重0.2):
   - 正样本: 同时刻不同视角
   - 负样本: 不同时刻/场景
   - 学习视角不变性

4. **深度估计任务** (权重0.2):
   - 利用运动视差
   - 光度一致性损失
   - 学习3D结构

训练策略:
- 前50k步: 只训练MAE
- 50k-150k: 加入时序预测
- 150k+: 全部任务联合训练
- 动态权重调整避免任务冲突
</details>

**练习4.6**: BEV感知的内存优化
BEVFormer需要存储多帧BEV特征(200×200×256×4帧)，设计一个压缩方案将内存降低75%，同时性能损失<2%。

<details>
<summary>提示</summary>
考虑量化、稀疏表示、关键帧策略等
</details>

<details>
<summary>答案</summary>

压缩方案设计:

1. **混合精度量化** (节省50%):
   - 当前帧: FP16
   - 历史帧: INT8
   - 关键特征: FP32

2. **稀疏编码** (节省额外40%):
   - 静态区域只存储索引
   - 动态区域完整存储
   - 使用octree结构

3. **关键帧策略** (节省额外20%):
   - 每3帧设一个关键帧(完整存储)
   - 非关键帧存储残差
   - 运动补偿插值

4. **特征压缩**:
   - PCA降维: 256→64维
   - 可学习的编解码器
   - 通道剪枝

实现细节:
```python
# 伪代码
if frame_id % 3 == 0:  # 关键帧
    store_full = quantize_fp16(features)
else:  # 非关键帧
    residual = features - motion_compensate(prev_features)
    store_sparse = sparse_encode(quantize_int8(residual))
```

预期结果:
- 内存: 40.96MB → 10.24MB (75%减少)
- mAP损失: <1.5%
- 速度提升: 20%(内存带宽降低)
</details>

**练习4.7**: 端到端优化的梯度流分析
分析从BEV特征到最终控制指令的梯度流，识别可能的梯度消失/爆炸位置，提出解决方案。

<details>
<summary>提示</summary>
考虑网络深度、激活函数、归一化层的影响
</details>

<details>
<summary>答案</summary>

梯度流分析:

**潜在问题点**:

1. **深度网络** (>100层):
   - 问题: 梯度消失
   - 解决: 残差连接, Dense connections

2. **ReLU激活**:
   - 问题: Dead ReLU导致梯度为0
   - 解决: LeakyReLU, GELU

3. **时序展开**:
   - 问题: 长序列的梯度爆炸/消失
   - 解决: 梯度裁剪, LSTM/GRU门控

4. **多任务损失**:
   - 问题: 梯度冲突
   - 解决: GradNorm, 动态权重

**解决方案**:

```python
# 1. 梯度监控
def gradient_hook(module, grad_input, grad_output):
    grad_norm = grad_output[0].norm()
    if grad_norm < 1e-6:
        log_warning(f"Gradient vanishing in {module}")
    elif grad_norm > 100:
        log_warning(f"Gradient exploding in {module}")

# 2. 自适应梯度裁剪
torch.nn.utils.clip_grad_norm_(parameters, max_norm=1.0)

# 3. 梯度累积策略
if step % accumulation_steps == 0:
    optimizer.step()
    optimizer.zero_grad()

# 4. 学习率调度
scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=10)
```

监控指标:
- 各层梯度范数: 理想范围[0.01, 10]
- 梯度信噪比: >0.1
- 参数更新比率: 0.001-0.1
</details>

## 4.8 常见陷阱与错误

### 数据相关陷阱

**1. 数据泄露**
- ❌ 错误: 验证集包含训练集的连续帧
- ✅ 正确: 按场景/时间段划分，确保独立性
- 检测方法: 可视化验证集预测，异常高的性能往往意味着泄露

**2. 标注噪声处理**
- ❌ 错误: 直接使用所有标注训练
- ✅ 正确: 设置噪声鲁棒的损失函数
- Rule of thumb: 假设5-10%标注有误差

### 模型设计陷阱

**3. 感受野不足**
- ❌ 错误: 小目标检测用大kernel/stride
- ✅ 正确: 多尺度特征金字塔FPN
- 诊断: 统计漏检目标的尺寸分布

**4. 过拟合预训练数据集**
- ❌ 错误: 直接使用ImageNet预训练
- ✅ 正确: 驾驶场景数据继续预训练
- 性能差异: 通用预训练vs领域预训练可差10%

### 训练技巧陷阱

**5. 学习率设置**
- ❌ 错误: 全局统一学习率
- ✅ 正确: Backbone小学习率(1e-4)，Head大学习率(1e-3)
- 经验: Pretrained层学习率×0.1

**6. 数据增强过度**
- ❌ 错误: 随机裁剪破坏物体
- ✅ 正确: 保持物体完整性的增强
- 安全增强: 亮度、对比度、轻微旋转

### 部署相关陷阱

**7. 批处理依赖**
- ❌ 错误: BatchNorm在推理时batch_size=1
- ✅ 正确: 改用GroupNorm或LayerNorm
- 性能退化: BN可导致10%性能下降

**8. 精度量化损失**
- ❌ 错误: 直接INT8量化所有层
- ✅ 正确: 敏感层保持FP16，QAT训练
- 关键层: 第一层和最后一层通常最敏感

### 调试技巧

**快速诊断检查表**:
1. □ 可视化第一层卷积核(应该有边缘检测器)
2. □ 检查损失曲线(应该平滑下降)
3. □ 统计预测框尺寸分布(应该合理)
4. □ 检查GPU利用率(>80%为正常)
5. □ 验证数据加载速度(不应成为瓶颈)

**常见错误信息解析**:
- "CUDA out of memory": 减小batch size或图像分辨率
- "Loss is NaN": 检查学习率、梯度裁剪、数据是否正常
- "mAP=0": 检查类别映射、NMS阈值、坐标变换

---

通过本章的学习，你应该掌握了深度学习在自动驾驶感知中的核心技术，理解了从CNN到Transformer的演进，以及从2D到3D/BEV的表示学习。下一章我们将探讨如何利用这些感知结果进行预测和路径规划。