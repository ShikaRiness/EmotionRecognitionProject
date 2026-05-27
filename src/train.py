import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import os
from model import (
    EMOTION_FOLDERS,
    NUM_EMOTIONS,
    build_label_remap,
    get_emotion_model,
    remap_labels,
    save_emotion_meta,
)

# ==========================================
# 🔮 这里是“炼丹炉”的控制面板（你可以随时修改）
# ==========================================
EPOCHS = 30  # 训练轮数（模型把所有数据看几遍）
LEARNING_RATE = 0.001  # 学习率（模型每次纠正错误的幅度）
BATCH_SIZE = 64  # 批次大小（一次给模型看几张图）


# ==========================================

def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 当前使用的设备是: {device}")

    # 1. 训练集增强（平时练习要增加难度，比如随机翻转图片）
    train_transform = transforms.Compose([
        transforms.Grayscale(),
        transforms.Resize((48, 48)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    # 2. 测试集处理（正式考试不搞花里胡哨，直接看原图）
    test_transform = transforms.Compose([
        transforms.Grayscale(),
        transforms.Resize((48, 48)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    # 3. 自动寻找数据路径
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    train_path = os.path.join(BASE_DIR, 'data', 'train')
    test_path = os.path.join(BASE_DIR, 'data', 'test')

    # 加载数据
    train_dataset = datasets.ImageFolder(root=train_path, transform=train_transform)
    test_dataset = datasets.ImageFolder(root=test_path, transform=test_transform)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    label_remap = build_label_remap(train_dataset.class_to_idx)
    missing = set(EMOTION_FOLDERS) - set(train_dataset.class_to_idx)
    if missing:
        print(f"⚠️ 训练集缺少类别文件夹: {sorted(missing)}（标准 FER2013 只需 7 类，无 contempt）")
    print(f"📋 标签映射 (文件夹索引 → 模型索引): {label_remap}")

    # 4. 初始化模型、损失函数和优化器
    model = get_emotion_model(num_classes=NUM_EMOTIONS).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    best_acc = 0.0  # 记录历史最高分

    print("🔥 开始训练与验证...")
    for epoch in range(EPOCHS):
        # ---------- [训练阶段] ----------
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images = images.to(device)
            labels = remap_labels(labels, label_remap, device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        train_loss = running_loss / len(train_loader)

        # ---------- [考试阶段 (验证准确率)] ----------
        model.eval()  # 切换到考试模式
        correct = 0
        total = 0
        # 考试时不计算梯度，省显存提速
        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(device)
                labels = remap_labels(labels, label_remap, device)
                outputs = model(images)
                # 选出概率最大的那个情绪
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        accuracy = 100 * correct / total
        print(f"📊 第 {epoch + 1:02d}/{EPOCHS} 轮 | 训练损失: {train_loss:.4f} | 测试集准确率: {accuracy:.2f}%")

        # 5. 优中选优：只保存考得最好的一次“脑细胞”
        if accuracy > best_acc:
            best_acc = accuracy
            save_path = os.path.join(BASE_DIR, 'models', 'emotion_model.pth')
            if not os.path.exists(os.path.dirname(save_path)):
                os.makedirs(os.path.dirname(save_path))
            torch.save(model.state_dict(), save_path)
            save_emotion_meta(BASE_DIR, label_remap)
            print("   ⭐ 破纪录了！新的最优权重已保存。")

    print(f"🎉 训练全部结束！历史最高准确率为: {best_acc:.2f}%")


if __name__ == "__main__":
    train()
