import os
import random
import matplotlib.pyplot as plt
from PIL import Image

plt.rcParams['font.sans-serif'] = ['SimHei']


def create_dataset_grid():
    # 定位到你的数据根目录
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    train_data_path = os.path.join(BASE_DIR, 'data', 'train')

    if not os.path.exists(train_data_path):
        print(f"❌ 找不到数据路径: {train_data_path}，请确认运行脚本的位置是否正确。")
        return

    # 获取所有的情绪分类文件夹名字
    emotion_classes = sorted(os.listdir(train_data_path))

    # 创建一个 3x3 的九宫格画布（8个情绪正好占8格，剩一格留白或者放总览）
    fig, axes = plt.subplots(3, 3, figsize=(8, 8))
    axes = axes.flatten()  # 把 3x3 的矩阵压平变成一维列表，方便循环

    for i, emotion in enumerate(emotion_classes):
        emotion_dir = os.path.join(train_data_path, emotion)
        # 拿到这个文件夹下所有的图片名字
        images = [img for img in os.listdir(emotion_dir) if img.endswith(('.png', '.jpg', '.jpeg'))]

        if images:
            # 随机挑一张
            chosen_img_name = random.choice(images)
            img_path = os.path.join(emotion_dir, chosen_img_name)

            # 读取并画到对应的格子里
            img = Image.open(img_path)
            axes[i].imshow(img, cmap='gray')
            axes[i].set_title(f"标签: {emotion}", fontsize=12)

        axes[i].axis('off')  # 隐藏坐标轴，论文图不需要坐标刻度

    # 最后一格如果没有第9种情绪，就把它彻底隐藏
    if len(emotion_classes) < 9:
        for j in range(len(emotion_classes), 9):
            axes[j].axis('off')

    plt.suptitle('各情绪类别样本示例', fontsize=16, y=0.95)
    plt.tight_layout()

    # 保存图片
    plt.savefig('dataset_samples.png', dpi=300)
    print("🎉 成功！数据集九宫格样本图已保存为 'dataset_samples.png'")


if __name__ == "__main__":
    create_dataset_grid()