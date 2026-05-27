import matplotlib.pyplot as plt
import matplotlib.patches as patches

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


def draw_architecture():
    # 创建画布
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5)
    ax.axis('off')  # 隐藏坐标轴

    # 定义方框和箭头的样式
    box_style = dict(boxstyle="round,pad=0.5", fc="#E8F0FE", ec="#1A73E8", lw=2)
    model_box_style = dict(boxstyle="round,pad=0.5", fc="#E6F4EA", ec="#137333", lw=2)
    output_box_style = dict(boxstyle="round,pad=0.5", fc="#FCE8E6", ec="#C5221F", lw=2)
    # 用 connectionstyle 可以让箭头更直、更好看
    arrow_style = dict(arrowstyle="->", color="#5F6368", lw=2, mutation_scale=15)

    # 1. 绘制各个节点（方框）
    # 步骤一：输入
    ax.text(1.2, 2.5, "用户输入\n(网页端上传人脸图像)", ha="center", va="center", fontsize=10, bbox=box_style)

    # 步骤二：前置处理
    ax.text(3.8, 2.5, "图像预处理模块\n1. OpenCV灰度化\n2. 尺寸裁剪(48×48)\n3. 归一化张量转换", ha="center",
            va="center", fontsize=10, bbox=box_style)

    # 步骤三：核心模型
    ax.text(6.6, 2.5,
            "MobileNetV3核心推理网络\n1. 深度可分离卷积提特征\n2. SE注意力机制通道加权\n3. 全连接层(8维类别输出)",
            ha="center", va="center", fontsize=10, bbox=model_box_style)

    # 步骤四：输出结果
    ax.text(9.0, 2.5, "Gradio前端展示\n(8类情绪置信度\n概率柱状图)", ha="center", va="center", fontsize=10,
            bbox=output_box_style)

    # 2. 绘制连接箭头（这里已经修正了 xycoords 参数）
    # 箭头 1 -> 2
    ax.annotate("", xy=(2.4, 2.5), xytext=(2.1, 2.5), xycoords='data', textcoords='data', arrowprops=arrow_style)
    # 箭头 2 -> 3
    ax.annotate("", xy=(5.2, 2.5), xytext=(4.9, 2.5), xycoords='data', textcoords='data', arrowprops=arrow_style)
    # 箭头 3 -> 4
    ax.annotate("", xy=(8.1, 2.5), xytext=(7.8, 2.5), xycoords='data', textcoords='data', arrowprops=arrow_style)

    # 3. 添加流程阶段大标题
    ax.text(5, 4.2, "基于深度学习的轻量化情绪识别系统整体业务流程拓扑图", ha="center", va="center", fontsize=14,
            fontweight='bold')

    # 保存系统架构图
    output_path = 'system_architecture.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"🎉 系统整体架构图已成功保存为 '{output_path}'")


if __name__ == "__main__":
    draw_architecture()