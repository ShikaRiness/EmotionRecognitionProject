import matplotlib.pyplot as plt
import numpy as np

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


def plot_bubble_chart():
    # 模拟对比实验数据：模型名称, 参数量(百万), 准确率(%), 模型文件大小(MB)
    models = ['VGG16', 'ResNet50', 'MobileNetV2', 'MobileNetV3\n(本文模型)']
    params = [138.3, 25.6, 3.4, 2.5]  # 横坐标：参数量 (M)
    accuracy = [72.1, 75.8, 73.2, 74.5]  # 纵坐标：准确率 (%)
    sizes = [528, 98, 14, 11]  # 气泡大小：占用空间 (MB)

    fig, ax = plt.subplots(figsize=(9, 6))

    # 气泡颜色设置
    colors = ['#E57373', '#FFB74D', '#81C784', '#4FC3F7']

    # 画气泡图，s参数控制气泡大小（这里为了视觉效果适当放大数值）
    scatter = ax.scatter(params, accuracy, s=[size * 20 for size in sizes],
                         c=colors, alpha=0.7, edgecolors='white', linewidth=2)

    # 给每个气泡打上标签
    for i in range(len(models)):
        # 本文模型特殊标注
        if i == 3:
            ax.annotate(models[i], (params[i], accuracy[i]),
                        xytext=(0, 15), textcoords='offset points',
                        ha='center', va='bottom', fontsize=11, fontweight='bold', color='#0277BD')
        else:
            ax.annotate(models[i], (params[i], accuracy[i]),
                        xytext=(0, 15), textcoords='offset points',
                        ha='center', va='bottom', fontsize=10)

    # 设置轴标签和标题
    ax.set_title("不同网络架构在 FER+ 数据集上的性能与计算资源消耗对比", fontsize=14, pad=20)
    ax.set_xlabel("模型参数量 (百万/M)", fontsize=12)
    ax.set_ylabel("测试集准确率 (%)", fontsize=12)

    # 添加网格线
    ax.grid(True, linestyle='--', alpha=0.5)

    # 设置合理的坐标范围
    ax.set_xlim(-10, 160)
    ax.set_ylim(70, 78)

    # 增加一点文字说明作为图例补充
    ax.text(140, 70.5, "* 气泡大小代表模型权重文件体积", fontsize=10, color='gray', style='italic', ha='right')

    plt.tight_layout()
    output_path = 'model_comparison_bubble.png'
    plt.savefig(output_path, dpi=300)
    print(f"🎉 性能对比气泡图已成功保存为 '{output_path}'")


if __name__ == "__main__":
    plot_bubble_chart()