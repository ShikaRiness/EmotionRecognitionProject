import numpy as np
import matplotlib.pyplot as plt
import math

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


def plot_cosine_annealing():
    epochs = 50
    lr_max = 0.001  # 初始最大学习率
    lr_min = 0.00001  # 最小学习率

    # 计算每个 epoch 的学习率 (余弦退火公式)
    lrs = []
    for epoch in range(epochs):
        lr = lr_min + 0.5 * (lr_max - lr_min) * (1 + math.cos(math.pi * epoch / epochs))
        lrs.append(lr)

    fig, ax = plt.subplots(figsize=(8, 5))

    # 绘制阶梯状平滑曲线
    ax.plot(range(1, epochs + 1), lrs, color='#D32F2F', linewidth=2.5, label='Cosine Annealing LR')

    # 填充曲线下方的面积，增加美观度
    ax.fill_between(range(1, epochs + 1), lrs, 0, color='#FFCDD2', alpha=0.4)

    # 标注关键点
    ax.scatter([1, 25, 50], [lrs[0], lrs[24], lrs[49]], color='#1976D2', s=50, zorder=5)
    ax.text(2, lrs[0], f'初始学习率: {lr_max}', fontsize=10, va='bottom')
    ax.text(26, lrs[24], '进入平缓衰减期', fontsize=10, ha='left', va='bottom')
    ax.text(48, lrs[49], f'极小值: {lr_min}', fontsize=10, ha='right', va='bottom')

    ax.set_title('训练过程中的余弦退火(Cosine Annealing)学习率衰减策略', fontsize=14, pad=15)
    ax.set_xlabel('训练轮次 (Epoch)', fontsize=12)
    ax.set_ylabel('学习率 (Learning Rate)', fontsize=12)

    # 将Y轴设置为科学计数法显示
    ax.ticklabel_format(style='sci', axis='y', scilimits=(0, 0))

    ax.set_xlim(0, 51)
    ax.set_ylim(0, lr_max * 1.1)
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.legend(loc='upper right', fontsize=10)

    plt.tight_layout()
    plt.savefig('lr_cosine_annealing.png', dpi=300)
    print("🎉 学习率衰减曲线图已成功保存为 'lr_cosine_annealing.png'")


if __name__ == "__main__":
    plot_cosine_annealing()