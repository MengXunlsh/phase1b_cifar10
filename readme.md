# CNN on CIFAR-10 图像分类

使用卷积神经网络对 CIFAR-10 彩色图像数据集进行 10 分类。

## 技术栈

- Python 3.12+
- PyTorch + torchvision
- matplotlib

## 快速开始

```bash
# 1. 安装依赖
pip install torch torchvision matplotlib

# 2. 运行训练
python main.py
```

首次运行自动下载 CIFAR-10 数据集到 `data/` 目录。

## 数据集

CIFAR-10: 50,000 训练 + 10,000 测试，10 类彩色图像 (32x32x3)

类别: plane, car, bird, cat, deer, dog, frog, horse, ship, truck

## 项目结构

```
phase1b_cifar10/
  README.md              项目说明
  main.py                 训练入口
  src/
    model.py              模型定义 (CNN)
    data.py               数据加载与预处理
    train.py              训练与评估循环
    utils.py              可视化工具
  data/                   数据集（自动下载）
  models/                 模型与可视化输出
```

## 网络结构

三层卷积块 + 两层全连接：

```
Block1: Conv2d(3,32)->BN->ReLU (x2) -> MaxPool(2)   # 32x32 -> 16x16
Block2: Conv2d(32,64)->BN->ReLU (x2) -> MaxPool(2)   # 16x16 -> 8x8
Block3: Conv2d(64,128)->BN->ReLU (x2) -> MaxPool(2)  # 8x8 -> 4x4
Dropout -> FC(2048,256) -> ReLU -> Dropout -> FC(256,10)
```

共 20 epoch，StepLR 学习率衰减（每 15 epoch 降为 1/10）。

## 相比 MNIST 的新内容

- 三通道 RGB 输入
- 数据增强: RandomCrop + RandomHorizontalFlip
- Batch Normalization
- 学习率调度器 StepLR
- 模块化代码组织 (src/)
