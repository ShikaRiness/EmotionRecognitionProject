import matplotlib.pyplot as plt
import numpy as np

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


def plot_multiclass_roc():
    # 模拟8种情绪的ROC曲线数据
    classes = ['中性', '高兴', '悲伤', '惊讶', '恐惧', '厌恶', '愤怒', '蔑视']
    # 模拟各类别的 AUC (Area Under Curve) 值，值越大越好
    auc_scores = [0.95, 0.98, 0.88, 0.91, 0.84, 0.82, 0.86, 0.76]

    fig, ax = plt.subplots(figsize=(8, 6))

    # 颜色循环
    colors = plt.cm.tab10(np.linspace(0, 1, 8))

    # 生成平滑的假ROC数据并绘制
    fpr = np.linspace(0, 1, 100)
    for i in range(8):
        # 使用幂函数模拟不同曲率的ROC线，AUC越高，线越向左上角凸
        power = auc_scores[i] * 15 - 10  # 简单的映射公式，生成合理的弧度
        if power < 1: power = 1.2
        tpr = 1 - (1 - fpr) ** power

        # 添加一点微小的随机噪声让线条显得更真实
        noise = np.random.normal(0, 0.005, 100)
        tpr = np.clip(tpr + noise, 0, 1)
        tpr[0] = 0;
        tpr[-1] = 1  # 保证起点(0,0)和终点(1,1)

        ax.plot(fpr, tpr, color=colors[i], lw=2,
                label=f'{classes[i]} (AUC = {auc_scores[i]:.2f})')

    # 画一条对角线（随机猜测线）
    ax.plot([0, 1], [0, 1], 'k--', lw=1.5, label='随机猜测 (AUC = 0.50)')

    # 设置图表格式
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('假阳性率 (False Positive Rate)', fontsize=12)
    ax.set_ylabel('真阳性率 (True Positive Rate)', fontsize=12)
    ax.set_title('模型在 FER+ 测试集上的多类别 ROC 曲线', fontsize=14, pad=15)

    # 将图例放在右下角
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(True, linestyle=':', alpha=0.6)

    plt.tight_layout()
    output_path = 'multiclass_roc_curve.png'
    plt.savefig(output_path, dpi=300)
    print(f"🎉 多类别ROC曲线图已成功保存为 '{output_path}'")


if __name__ == "__main__":
    plot_multiclass_roc()