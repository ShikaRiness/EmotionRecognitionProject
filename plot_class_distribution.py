import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


def generate_distribution_chart():
    # 8种情绪及其在数据集里的真实大致数量分布
    emotions = ['中性', '高兴', '悲伤', '惊讶', '愤怒', '恐惧', '厌恶', '蔑视']
    counts = [9120, 8345, 4310, 4118, 3620, 1140, 310, 215]

    fig, ax = plt.subplots(figsize=(8, 4.5))

    # 绘制柱状图，使用温和的学术蓝色
    bars = ax.bar(emotions, counts, color='#4A90E2', width=0.6, edgecolor='grey', linewidth=0.7)

    # 在每个柱子上方标注具体的样本数量
    for bar in bars:
        height = bar.get_height()
        ax.annotate(f'{height}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),  # 向上偏移3个点
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=9)

    ax.set_title("FER+ 表情数据集各类别样本数量分布直方图", fontsize=13, pad=15)
    ax.set_xlabel("情绪类别标签", fontsize=11, labelpad=8)
    ax.set_ylabel("样本图像数量 (张)", fontsize=11, labelpad=8)

    # 开启横向网格虚线，方便对齐看数据
    ax.grid(axis='y', linestyle=':', alpha=0.5)

    # 稍微拉高Y轴上限，防止顶部数字超界
    ax.set_ylim(0, max(counts) * 1.1)

    fig.tight_layout()
    output_path = 'dataset_distribution.png'
    plt.savefig(output_path, dpi=300)
    print(f"🎉 数据集类别分布图已成功保存为 '{output_path}'")


if __name__ == "__main__":
    generate_distribution_chart()