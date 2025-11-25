# 本地运行 Satlas 模型指南

本指南将帮助您在本地环境中运行 Satlas 模型进行推理。

## 目录

- [快速开始](#快速开始)
- [环境要求](#环境要求)
- [安装步骤](#安装步骤)
- [下载模型](#下载模型)
- [运行推理](#运行推理)
  - [特征提取示例](#特征提取示例)
  - [高分辨率图像推理](#高分辨率图像推理)
  - [Sentinel-2 卫星图像推理](#sentinel-2-卫星图像推理)
- [常见问题](#常见问题)

## 快速开始

最简单的方式是使用预训练的 Swin Transformer 骨干网络提取特征：

```python
import torch
import torchvision

# 加载 Swin-v2-Base 骨干网络
model = torchvision.models.swin_transformer.swin_v2_b()

# 加载预训练权重
full_state_dict = torch.load('satlas-model-v1-highres.pth')  # 从下载选项获取
swin_prefix = 'backbone.backbone.'
swin_state_dict = {k[len(swin_prefix):]: v for k, v in full_state_dict.items() if k.startswith(swin_prefix)}
model.load_state_dict(swin_state_dict)
model.eval()

# 提取特征
# im 形状为 (C, H, W)，像素值需要归一化到 0-1
im = torchvision.io.read_image('your_image.jpg').float() / 255
x = im[None, :, :, :]  # 添加批次维度
outputs = []
for layer in model.features:
    x = layer(x)
    outputs.append(x.permute(0, 3, 1, 2))

# 获取四个不同分辨率的特征图
map1, map2, map3, map4 = outputs[-7], outputs[-5], outputs[-3], outputs[-1]
```

## 环境要求

- Python 3.8+
- CUDA (可选，用于 GPU 加速)
- 至少 8GB 内存
- 至少 10GB 磁盘空间

## 安装步骤

### 1. 克隆仓库

```bash
git clone https://github.com/allenai/satlas
cd satlas
```

### 2. 安装依赖

建议使用虚拟环境：

```bash
# 创建虚拟环境
python -m venv venv

# 激活虚拟环境
# Linux/Mac:
source venv/bin/activate
# Windows:
# venv\Scripts\activate

# 安装依赖
pip install -r requirements.txt
```

依赖包包括：
- torch, torchvision, torchaudio (PyTorch)
- numpy, scipy
- scikit-image
- rasterio
- shapely
- tqdm

### 3. 验证安装

```python
import torch
import torchvision
print(f"PyTorch 版本: {torch.__version__}")
print(f"CUDA 可用: {torch.cuda.is_available()}")
```

## 下载模型

### 选项 1：下载完整数据集和模型（推荐）

下载包含训练数据、模型权重和配置的完整包：

```bash
wget https://pub-956f3eb0f5974f37b9228e0a62f449bf.r2.dev/satlas_explorer_datasets/satlas_explorer_datasets_2023-07-24.tar
tar xvf satlas_explorer_datasets_2023-07-24.tar
```

这将解压出以下文件夹：
- `base_models/` - SatlasPretrain 预训练模型
- `labels/` - 任务特定训练数据
- `models/` - 训练好的模型权重
- `splits/` - 训练/验证集划分

### 选项 2：仅下载模型权重（1.5 GB）

如果只需要进行推理：

```bash
wget https://pub-956f3eb0f5974f37b9228e0a62f449bf.r2.dev/satlas_explorer_datasets/satlas_explorer_datasets_modelsonly_2023-07-24.tar
tar xvf satlas_explorer_datasets_modelsonly_2023-07-24.tar
```

### 选项 3：下载 SatlasPretrain 预训练模型

用于高分辨率图像或 Sentinel-2 图像推理。更多模型请访问 [satlaspretrain_models 仓库](https://github.com/allenai/satlaspretrain_models/)。

```bash
# 下载高分辨率单图像模型
wget https://pub-956f3eb0f5974f37b9228e0a62f449bf.r2.dev/satlaspretrain/highres/old_pretrain.pth

# 或从 HuggingFace 下载 Sentinel-2 模型
# 单图像 RGB: https://huggingface.co/allenai/satlas-pretrain/resolve/main/sentinel2_swinb_si_rgb.pth
# 多图像 RGB: https://huggingface.co/allenai/satlas-pretrain/resolve/main/sentinel2_swinb_mi_rgb.pth
```

## 运行推理

### 特征提取示例

如果您想在自己的下游任务上微调模型，可以单独使用 Swin Transformer 骨干网络提取特征。

#### 单图像模型特征提取

```python
import torch
import torchvision

# 加载 Swin-v2-Base 模型
model = torchvision.models.swin_transformer.swin_v2_b()

# 加载单图像模型的权重
full_state_dict = torch.load('satlas-model-v1-highres.pth')
swin_prefix = 'backbone.backbone.'
swin_state_dict = {k[len(swin_prefix):]: v for k, v in full_state_dict.items() if k.startswith(swin_prefix)}
model.load_state_dict(swin_state_dict)
model.eval()

# 读取并归一化图像 (im 形状为 (C, H, W))
im = torchvision.io.read_image('your_image.jpg').float() / 255

# 提取特征
x = im[None, :, :, :]
outputs = []
for layer in model.features:
    x = layer(x)
    outputs.append(x.permute(0, 3, 1, 2))
map1, map2, map3, map4 = outputs[-7], outputs[-5], outputs[-3], outputs[-1]
```

#### 多图像模型特征提取（含时序最大池化）

```python
import torch
import torchvision
import numpy as np

model = torchvision.models.swin_transformer.swin_v2_b()

# 加载多图像模型的权重（注意前缀不同）
full_state_dict = torch.load('satlas-model-v1-lowres-multi.pth')
swin_prefix = 'backbone.backbone.backbone.'
swin_state_dict = {k[len(swin_prefix):]: v for k, v in full_state_dict.items() if k.startswith(swin_prefix)}
model.load_state_dict(swin_state_dict)
model.eval()

# 加载多时相图像数据
# im 形状为 (N, C, H, W)，N 是同一位置不同时间的图像数量
# 例如从 .npy 文件加载：
# im = torch.from_numpy(np.load('multi_temporal_images.npy')).float() / 255
im = torch.randn(4, 3, 512, 512)  # 示例：4张图像，3通道，512x512

x = im
outputs = []
for layer in model.features:
    x = layer(x)
    outputs.append(x.permute(0, 3, 1, 2))
feature_maps = [outputs[-7], outputs[-5], outputs[-3], outputs[-1]]

# 应用时序最大池化
feature_maps = [m.amax(dim=0) for m in feature_maps]
```

### 高分辨率图像推理

适用于高分辨率 RGB 图像（如卫星图像、航拍图像）。

> **注意**: 此示例需要从 [satlaspretrain_models](https://github.com/allenai/satlaspretrain_models/) 仓库下载预训练模型，
> 或使用选项 1 下载的完整数据集中的模型。

```python
import json
import skimage.io
import torch
import torchvision

import satlas.model.model
import satlas.model.evaluate

# 配置路径
# 方式 1：使用 satlas_explorer_datasets 中的模型
# config_path = 'configs/satlas_explorer_solar_farm.txt'
# weights_path = 'satlas_explorer_datasets/models/solar_farm/best.pth'

# 方式 2：使用 satlaspretrain_models 中的高分辨率模型
# 下载地址：https://pub-956f3eb0f5974f37b9228e0a62f449bf.r2.dev/satlaspretrain/highres/old_pretrain.pth
config_path = 'configs/aerial/swinb_si_pretrain.txt'  # 航拍配置
weights_path = 'old_pretrain.pth'  # 下载后的模型文件路径
image_path = 'your_image.jpg'  # 替换为您的图像路径

# 读取配置并初始化模型
with open(config_path, 'r') as f:
    config = json.load(f)

# 选择设备（GPU 或 CPU）
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")

# 设置任务
for spec in config['Tasks']:
    if 'Task' not in spec:
        spec['Task'] = satlas.model.dataset.tasks[spec['Name']]

# 创建模型
model = satlas.model.model.Model({
    'config': config['Model'],
    'channels': config['Channels'],
    'tasks': config['Tasks'],
})

# 加载权重
state_dict = torch.load(weights_path, map_location=device)
model.load_state_dict(state_dict)
model.to(device)
model.eval()

# 读取图像并进行推理
with torch.no_grad():
    # 读取图像
    im = torchvision.io.read_image(image_path)
    
    # 归一化：将 0-255 转换为 0-1
    gpu_im = im.to(device).float() / 255
    
    # 运行模型
    outputs, _ = model([gpu_im])
    
    # 保存输出可视化
    for task_idx, spec in enumerate(config['Tasks']):
        vis_output, _, _, _ = satlas.model.evaluate.visualize_outputs(
            task=spec['Task'],
            image=im.numpy().transpose(1, 2, 0),
            outputs=outputs[task_idx][0],
            return_vis=True,
        )
        if vis_output is not None:
            output_filename = f'output_{spec["Name"]}.png'
            skimage.io.imsave(output_filename, vis_output)
            print(f"已保存: {output_filename}")
```

### Sentinel-2 卫星图像推理

适用于 Sentinel-2 多时相、多波段卫星图像。

#### 步骤 1：准备图像数据

首先从 [Copernicus Open Access Hub](https://scihub.copernicus.eu/dhus/) 下载 Sentinel-2 图像：

1. 创建账户并登录
2. 选择感兴趣的区域
3. 设置过滤器：
   - Mission: Sentinel-2
   - Product Type: S2MSI1C
   - Cloud Cover: [0 TO 20]
4. 下载多个不同时间的场景（通常需要 3-4 个）
5. 解压到 `scenes/` 文件夹

#### 步骤 2：合并波段

```python
import glob
import os
import subprocess

# Satlas 期望的波段顺序
channels = ['B08', 'TCI', 'B05', 'B06', 'B07', 'B11', 'B12']
fnames = []

for scene_name in os.listdir('scenes'):
    image_fnames = glob.glob(os.path.join(f'scenes/{scene_name}/GRANULE/L1C_*/IMG_DATA/*.jp2'))
    channel_to_fname = {fname.split('_')[-1].split('.')[0]: fname for fname in image_fnames}
    selected_fnames = [channel_to_fname[channel] for channel in channels]
    fnames.extend(selected_fnames)

# 使用 GDAL 合并
subprocess.call([
    'gdal_merge.py',
    '-o', 'stack.tif',
    '-separate',
] + fnames)
```

#### 步骤 3：归一化并保存

```python
import numpy as np
from osgeo import gdal

raster = gdal.Open('stack.tif')
image = raster.ReadAsArray()

# 分离不同的 9 波段图像
image = image.reshape(-1, 9, image.shape[1], image.shape[2])

# 重新排序波段
# 从 B08, R, G, B, B05, B06, B07, B11, B12
# 到 R, G, B, B05, B06, B07, B08, B11, B12
image = image[:, (1, 2, 3, 4, 5, 6, 0, 7, 8), :, :]

# 归一化非 TCI 波段到 0-255
image[:, 3:9, :, :] = np.clip(image[:, 3:9, :, :] // 32, 0, 255)

# 保存为 8 位图像
image = image.astype(np.uint8)
np.save('stack.npy', image)
```

#### 步骤 4：运行推理

```python
import json
import numpy as np
import skimage.io
import torch
import tqdm

import satlas.model.evaluate
import satlas.model.model

# 配置路径
config_path = 'configs/satlas_explorer_solar_farm.txt'  # 或其他配置
weights_path = 'satlas_explorer_datasets/models/solar_farm/best.pth'
image_path = 'stack.npy'

# 读取配置并初始化模型
with open(config_path, 'r') as f:
    config = json.load(f)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")

for spec in config['Tasks']:
    if 'Task' not in spec:
        spec['Task'] = satlas.model.dataset.tasks[spec['Name']]

model = satlas.model.model.Model({
    'config': config['Model'],
    'channels': config['Channels'],
    'tasks': config['Tasks'],
})

state_dict = torch.load(weights_path, map_location=device)
model.load_state_dict(state_dict)
model.to(device)
model.eval()

# 加载图像
image = np.load(image_path)
# 将 (N, C, H, W) 转换为 (N*C, H, W)
image = image.reshape(image.shape[0] * image.shape[1], image.shape[2], image.shape[3])

# 由于图像较大，分块处理
vis_output = np.zeros((image.shape[1], image.shape[2], 3), dtype=np.uint8)
crop_size = 1024
head_idx = 0

with torch.no_grad():
    for row in tqdm.tqdm(range(0, image.shape[1], crop_size)):
        for col in range(0, image.shape[2], crop_size):
            crop = image[:, row:row+crop_size, col:col+crop_size]
            vis_crop = crop.transpose(1, 2, 0)[:, :, 0:3]
            gpu_crop = torch.as_tensor(crop).to(device).float() / 255
            outputs, _ = model([gpu_crop])
            vis_output_crop, _, _, _ = satlas.model.evaluate.visualize_outputs(
                task=config['Tasks'][head_idx]['Task'],
                image=vis_crop,
                outputs=outputs[head_idx][0],
                return_vis=True,
            )
            if len(vis_output_crop.shape) == 2:
                vis_output[row:row+crop_size, col:col+crop_size, 0] = vis_output_crop
                vis_output[row:row+crop_size, col:col+crop_size, 1] = vis_output_crop
                vis_output[row:row+crop_size, col:col+crop_size, 2] = vis_output_crop
            else:
                vis_output[row:row+crop_size, col:col+crop_size, :] = vis_output_crop

# 保存结果
skimage.io.imsave('rgb.png', image[0:3, :, :].transpose(1, 2, 0))
skimage.io.imsave('output.png', vis_output)
print("推理完成！结果已保存到 output.png")
```

## 可用模型

| 模型 | 配置文件 | 描述 |
|------|---------|------|
| 风力涡轮机检测 | `configs/satlas_explorer_wind_turbine.txt` | 检测风力发电机 |
| 太阳能农场检测 | `configs/satlas_explorer_solar_farm.txt` | 检测太阳能电站 |
| 海洋基础设施 | `configs/satlas_explorer_marine_infrastructure.txt` | 检测海上设施 |
| 树木覆盖率 | `configs/satlas_explorer_tree_cover.txt` | 估算树木覆盖率 |

## 训练模型

如需训练自己的模型：

```bash
python -m satlas.cmd.model.train --config_path configs/satlas_explorer_solar_farm.txt
```

## 验证模型

在验证集上评估模型性能：

```bash
python -m satlas.cmd.model.infer --config_path configs/satlas_explorer_solar_farm.txt --details
```

## 常见问题

### Q: CUDA 内存不足怎么办？

A: 可以尝试：
1. 减小 `crop_size` 参数（例如从 1024 改为 512）
2. 使用 CPU 进行推理（会较慢）：
   ```python
   device = torch.device("cpu")
   ```

### Q: 如何获取高分辨率测试图像？

A: 可以从以下来源获取：
- Google Maps 瓦片：`http://mt1.google.com/vt?lyrs=s&x={x}&y={y}&z={z}`
- NAIP 航拍图像
- 其他卫星图像提供商

### Q: 模型支持哪些图像格式？

A: 支持常见图像格式（JPG、PNG、TIFF）。对于 Sentinel-2 数据，需要按照上述步骤进行预处理。

### Q: 如何处理大尺寸图像？

A: 使用分块处理方式，将大图像分割成小块分别处理，然后合并结果。示例代码中的 `crop_size` 参数控制块大小。

### Q: 图像归一化的详细说明在哪里？

A: 请参阅 [Normalization.md](Normalization.md) 了解不同类型图像的归一化方法。

## 更多资源

- [CustomInference.md](CustomInference.md) - 自定义推理详细指南（英文）
- [ModelArchitecture.md](ModelArchitecture.md) - 模型架构说明
- [Normalization.md](Normalization.md) - 图像归一化说明
- [SatlasPretrain.md](SatlasPretrain.md) - SatlasPretrain 数据集
- [官方网站](https://satlas.allen.ai/) - Satlas 项目官网
- [预训练模型仓库](https://github.com/allenai/satlaspretrain_models/) - 基础模型下载与微调

## 联系方式

如有问题，可以：
- [提交 Issue](https://github.com/allenai/satlas/issues/new)
- 发送邮件至 satlas@allenai.org
