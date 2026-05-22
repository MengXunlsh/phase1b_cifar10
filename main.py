"""
CIFAR-10 图像分类 — 训练入口
====================================
用法: python main.py
"""
import os
import torch
from src.model import CNN
from src.data  import get_dataloaders, CLASSES
from src.train import run_training
from src.utils import plot_curves, plot_predictions

# 路径配置
BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR  = os.path.join(BASE, "data")
MODEL_DIR = os.path.join(BASE, "models")

os.makedirs(MODEL_DIR, exist_ok=True)


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # ① 加载数据
    print("加载 CIFAR-10 数据...")
    print("  如果下载失败，手动下载 cifar-10-python.tar.gz 放到 data/ 目录")
    train_loader, test_loader, n_train, n_test = get_dataloaders(DATA_DIR)
    print(f"  训练集: {n_train} 张, 测试集: {n_test} 张")
    print(f"  类别: {', '.join(CLASSES)}")

    # ② 创建模型
    model = CNN(num_classes=10)
    print(f"\n网络结构:\n{model}")
    print(f"  参数量: {sum(p.numel() for p in model.parameters()):,}")

    # ③ 训练
    print("\n开始训练...")
    train_losses, test_accs = run_training(
        model, train_loader, test_loader,
        epochs=20, lr=0.001, device=device
    )

    # ④ 保存模型
    save_path = os.path.join(MODEL_DIR, "cifar10_cnn.pth")
    torch.save(model.state_dict(), save_path)
    print(f"\n训练完成，模型已保存: models/cifar10_cnn.pth")
    print(f"  最终准确率: {test_accs[-1]:.2f}%")

    # ⑤ 可视化
    print("\n生成可视化图表...")

    # 需要 test_data 给 plot_predictions 用，重新加载不带 transform 增强的
    from torchvision import datasets, transforms
    from torch.utils.data import DataLoader

    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.4914, 0.4822, 0.4465),
            std=(0.2470, 0.2435, 0.2616)
        )
    ])
    test_data = datasets.CIFAR10(
        root=DATA_DIR, train=False, download=False, transform=test_transform
    )

    plot_curves(train_losses, test_accs,
                os.path.join(MODEL_DIR, "loss_acc_curve.png"))
    print("  已保存: models/loss_acc_curve.png")

    plot_predictions(model, test_data, CLASSES,
                     os.path.join(MODEL_DIR, "predictions.png"), device=device)
    print("  已保存: models/predictions.png")

    print("\n全部完成!")


if __name__ == "__main__":
    main()
