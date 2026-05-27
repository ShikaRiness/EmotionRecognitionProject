import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw
from torchvision import transforms

plt.rcParams['font.sans-serif'] = ['SimHei']  # 正常显示中文
plt.rcParams['axes.unicode_minus'] = False


def get_test_image():
    """获取一张用于演示的图片，如果数据集没好，就用代码画一张简易人脸"""
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    # 尝试去你的训练集找一张图
    train_path = os.path.join(BASE_DIR, 'data', 'train')
    if os.path.exists(train_path):
        for root, dirs, files in os.walk(train_path):
            for file in files:
                if file.endswith(('.png', '.jpg', '.jpeg')):
                    return Image.open(os.path.join(root, file)).convert('RGB')

    # 如果找不到数据集，自动生成一张 200x200 带简易人脸的图供脚本演示
    img = Image.new('RGB', (200, 200), color=(220, 220, 220))
    draw = ImageDraw.Draw(img)
    draw.ellipse([50, 50, 150, 150], fill=(240, 200, 160))  # 脸
    draw.ellipse([75, 80, 90, 95], fill=(0, 0, 0))  # 左眼
    draw.ellipse([110, 80, 125, 95], fill=(0, 0, 0))  # 右眼
    draw.arc([80, 110, 120, 130], start=0, end=180, fill=(0, 0, 0), width=3)  # 嘴
    return img


def generate_augmentation_comparison():
    img = get_test_image()

    # 定义你要演示的几种变换
    transform_gray = transforms.Compose([transforms.Grayscale()])
    transform_flip = transforms.Compose([transforms.RandomHorizontalFlip(p=1.0)])
    # 模拟随机擦除 (Cutout)，在图像上放个黑块
    transform_erase = transforms.Compose([
        transforms.ToTensor(),
        transforms.RandomErasing(p=1.0, scale=(0.1, 0.15), ratio=(1, 1), value=0),
        transforms.ToPILImage()
    ])

    # 转换图片
    img_gray = transform_gray(img)
    img_flip = transform_flip(img)
    img_erase = transform_erase(img_gray)  # 在灰度图基础上擦除，更符合你的实际流程

    # 绘图对比
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.5))

    titles = ['(a) 原始彩色图像', '(b) 灰度化处理', '(c) 随机水平翻转', '(d) 随机擦除 (Cutout)']
    images = [img, img_gray, img_flip, img_erase]

    for i in range(4):
        # 如果是灰度图，用 gray 颜色映射
        cmap = 'gray' if i > 0 else None
        axes[i].imshow(images[i], cmap=cmap)
        axes[i].set_title(titles[i], fontsize=11, y=-0.15)  # 标题放在图片下方
        axes[i].axis('off')

    plt.tight_layout()
    output_path = 'data_augmentation_contrast.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"🎉 数据增强对比图已成功保存为 '{output_path}'")


if __name__ == "__main__":
    generate_augmentation_comparison()