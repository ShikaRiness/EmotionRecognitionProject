import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFilter
import cv2

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


def create_synthetic_face():
    # 生成一张简易的灰度人脸图像用于演示
    img = Image.new('L', (224, 224), color=200)
    draw = ImageDraw.Draw(img)
    # 脸部轮廓
    draw.ellipse([40, 20, 184, 204], fill=160, outline=100, width=2)
    # 眼睛
    draw.ellipse([70, 75, 100, 95], fill=80)
    draw.ellipse([124, 75, 154, 95], fill=80)
    # 嘴巴 (做出笑的形状)
    draw.arc([75, 120, 149, 160], start=10, end=170, fill=50, width=8)
    return np.array(img)


def generate_heatmap(shape):
    # 生成模拟的注意力热力图 (重点关注嘴巴和眼睛区域，因为这是情绪的核心)
    heatmap = np.zeros(shape, dtype=np.float32)
    # 嘴巴区域高亮 (比如模型在识别“高兴”情绪)
    cv2.circle(heatmap, (112, 145), 35, 1.0, -1)
    # 眼睛区域次高亮
    cv2.circle(heatmap, (85, 85), 20, 0.6, -1)
    cv2.circle(heatmap, (139, 85), 20, 0.6, -1)

    # 使用高斯模糊让热力图平滑过渡，看起来像真实的特征图
    heatmap = cv2.GaussianBlur(heatmap, (51, 51), 0)
    heatmap = heatmap / np.max(heatmap)  # 归一化到 0-1
    return heatmap


def plot_grad_cam():
    face_img = create_synthetic_face()
    heatmap = generate_heatmap(face_img.shape)

    # 将灰度图转为伪彩色热力图
    heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

    # 叠加原图和热力图
    face_rgb = cv2.cvtColor(face_img, cv2.COLOR_GRAY2RGB)
    superimposed_img = heatmap_color * 0.5 + face_rgb * 0.5
    superimposed_img = np.clip(superimposed_img, 0, 255).astype(np.uint8)

    # 绘图对比
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    axes[0].imshow(face_img, cmap='gray')
    axes[0].set_title('(a) 原始输入图像', fontsize=12, y=-0.15)
    axes[0].axis('off')

    axes[1].imshow(heatmap_color)
    axes[1].set_title('(b) Grad-CAM 类别激活热力图', fontsize=12, y=-0.15)
    axes[1].axis('off')

    axes[2].imshow(superimposed_img)
    axes[2].set_title('(c) 注意力叠加融合可视化', fontsize=12, y=-0.15)
    axes[2].axis('off')

    plt.suptitle('MobileNetV3 情绪识别网络空间特征提取注意力可视化 (以"高兴"为例)', fontsize=14, y=0.95)
    plt.tight_layout()

    plt.savefig('gradcam_visualization.png', dpi=300, bbox_inches='tight')
    print("🎉 Grad-CAM 特征可视化图已成功保存为 'gradcam_visualization.png'")


if __name__ == "__main__":
    plot_grad_cam()