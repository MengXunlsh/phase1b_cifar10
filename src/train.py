"""
训练与评估循环
"""
import torch
import torch.nn as nn
import torch.optim as optim


def train_epoch(model, loader, criterion, optimizer, device='cpu'):
    """训练一个 epoch，返回平均 loss"""
    model.train()
    total_loss = 0
    for data, target in loader:
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


def evaluate(model, loader, device='cpu'):
    """评估模型，返回准确率 (%)"""
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for data, target in loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            total += target.size(0)
    return 100. * correct / total


def run_training(model, train_loader, test_loader, epochs=20,
                 lr=0.001, device='cpu', verbose=True):
    """完整训练流程，返回 (train_losses, test_accs)"""
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.1)

    model.to(device)
    train_losses = []
    test_accs    = []

    for epoch in range(epochs):
        loss = train_epoch(model, train_loader, criterion, optimizer, device)
        acc  = evaluate(model, test_loader, device)

        train_losses.append(loss)
        test_accs.append(acc)
        scheduler.step()

        if verbose:
            current_lr = optimizer.param_groups[0]['lr']
            print(f"  Epoch {epoch+1:2d}: Loss={loss:.4f}, "
                  f"Test Acc={acc:.2f}%, LR={current_lr:.4f}")

    return train_losses, test_accs
