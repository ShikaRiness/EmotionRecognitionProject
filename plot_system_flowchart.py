import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


def draw_flowchart():
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.axis('off')

    # 定义框的通用样式
    box_style = dict(boxstyle="round,pad=0.5", fc="#E1F5FE", ec="#0288D1", lw=1.5)
    core_style = dict(boxstyle="round,pad=0.6", fc="#E8F5E9", ec="#388E3C", lw=2)

    # 绘制各模块方框 (X, Y)
    ax.text(1.5, 8, "前端交互层 (Gradio UI)\n[用户图片上传 / 摄像头实时抓拍]", bbox=box_style, ha="center", va="center",
            fontsize=10)
    ax.text(1.5, 5, "数据传输网关\n[Base64/Tensor 跨网络路由]", bbox=box_style, ha="center", va="center", fontsize=10)
    ax.text(5.5, 8, "图像预处理引擎\n[OpenCV 灰度化 + 48x48 归一化]", bbox=box_style, ha="center", va="center",
            fontsize=10)
    ax.text(5.5, 5, "核心深度学习推理模块\n[MobileNetV3 轻量化骨干网络]", bbox=core_style, ha="center", va="center",
            fontsize=11, fontweight='bold')
    ax.text(5.5, 2, "后处理与概率映射\n[Softmax 激活 + 置信度解算]", bbox=box_style, ha="center", va="center",
            fontsize=10)
    ax.text(1.5, 2, "结果渲染反馈\n[各类别情绪动态柱状图输出]", bbox=box_style, ha="center", va="center", fontsize=10)

    # 绘制带箭头的连接线
    arrow_style = dict(arrowstyle="->", lw=1.5, color="#555555")

    ax.annotate("", xy=(1.5, 5.7), xytext=(1.5, 7.3), arrowprops=arrow_style)
    ax.annotate("", xy=(3.5, 5), xytext=(1.5, 4.3), arrowprops=dict(arrowstyle="->", lw=1.5, color="#555555",
                                                                    connectionstyle="angle,angleA=0,angleB=90,rad=10"))
    ax.annotate("", xy=(5.5, 7.3), xytext=(5.5, 5.7), arrowprops=arrow_style)
    ax.annotate("", xy=(5.5, 4.3), xytext=(5.5, 2.7), arrowprops=arrow_style)
    ax.annotate("", xy=(3.5, 2), xytext=(5.5, 1.3), arrowprops=dict(arrowstyle="->", lw=1.5, color="#555555",
                                                                    connectionstyle="angle,angleA=0,angleB=-90,rad=10"))
    ax.annotate("", xy=(1.5, 7.3), xytext=(1.5, 2.7),
                arrowprops=dict(arrowstyle="<-", lw=1.5, color="#E91E63", linestyle="--", label="闭环反馈"))

    # 补充流向说明小字
    ax.text(1.7, 6.5, "1. 原始图像捕获", fontsize=9, color="gray")
    ax.text(3.0, 5.2, "2. 跨层异步调用", fontsize=9, color="gray")
    ax.text(5.7, 6.5, "3. 特征空间映射", fontsize=9, color="gray")
    ax.text(5.7, 3.5, "4. 矩阵前向传播", fontsize=9, color="gray")
    ax.text(3.0, 1.5, "5. 归一化概率分布", fontsize=9, color="gray")
    ax.text(0.3, 4.5, "6. UI刷新渲染 (毫秒级延迟)", fontsize=9, color="#E91E63", rotation=90)

    ax.set_xlim(0, 8)
    ax.set_ylim(1, 9)

    plt.tight_layout()
    plt.savefig('system_data_flowchart.png', dpi=300)
    print("🎉 系统数据流向框图已成功保存为 'system_data_flowchart.png'")


if __name__ == "__main__":
    draw_flowchart()