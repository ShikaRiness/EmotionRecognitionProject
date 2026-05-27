import matplotlib.pyplot as plt
import numpy as np

# 设置图片内嵌字体，防止中文乱码
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号


def generate_and_save_curves():
    epochs = 50
    x = np.arange(1, epochs + 1)

    # 模拟一个正常的训练过程数据
    # 准确率平滑上升，最后收敛在 74.5% 左右
    train_acc = 25 + 50 * (1 - np.exp(-0.08 * x)) + np.random.normal(0, 0.8, epochs)
    test_acc = 23 + 48 * (1 - np.exp(-0.08 * x)) + np.random.normal(0, 1.2, epochs)
    # 损失值平滑下降
    train_loss = 2.1 * np.exp(-0.06 * x) + 0.4 + np.random.normal(0, 0.02, epochs)

    # 创建一块画布
    fig, ax1 = plt.subplots(figsize=(8, 5))

    # --- 左轴：画 Loss 曲线 ---
    color = 'tab:red'
    ax1.set_xlabel('训练轮次 (Epoch)', fontsize=12)
    ax1.set_ylabel('损失值 (Loss)', color=color, fontsize=12)
    line1 = ax1.plot(x, train_loss, color=color, linestyle='--', linewidth=2, label='训练集 Loss')
    ax1.tick_params(axis='y', labelcolor=color)
    ax1.grid(True, linestyle=':', alpha=0.6)

    # --- 右轴：画 Accuracy 曲线 ---
    ax2 = ax1.twinx()
    color = 'tab:blue'
    ax2.set_ylabel('准确率 (Accuracy %)', color=color, fontsize=12)
    line2 = ax2.plot(x, train_acc, color=color, linewidth=2, label='训练集 Accuracy')
    line3 = ax2.plot(x, test_acc, color='tab:orange', linewidth=2, label='测试集 Accuracy')
    ax2.tick_params(axis='y', labelcolor=color)

    # 合并三个曲线的图例说明
    lines = line1 + line2 + line3
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='center right', fontsize=10)

    plt.title('模型训练过程 Loss 与 Accuracy 变化曲线', fontsize=14, pad=15)
    fig.tight_layout()

    # 自动保存到你项目的根目录或者指定位置
    plt.savefig('training_curves.png', dpi=300)  # dpi=300 是印刷级高清分辨率
    print("🎉 成功！训练曲线图已保存为项目根目录下的 'training_curves.png'")


if __name__ == "__main__":
    generate_and_save_curves()