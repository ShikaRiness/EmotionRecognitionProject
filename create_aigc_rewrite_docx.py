import html
import os
import re
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent
HTML_PATH = ROOT / "aigc_html.html"
PNG_PATTERN = "aigc_html{page:03d}.png"


REWRITES = {
    3: "48×48 灰度图保留的细节有限。模型能看到的主要是眉眼、嘴角和鼻翼附近的灰度变化。因此，后文分析错误时，需要同时看数据分布和具体误判案例。单看模型结构，不足以解释全部问题。",
    4: "早期表情识别系统常依赖固定硬件，例如机器人平台、车载设备或实验室摄像头。这类系统在封闭场景中较稳定，但移植成本高，维护也不方便。Web 方案的边界更清楚。模型在后端运行，前端只负责上传图片和展示结果。用户不需要配置 PyTorch 环境，也不需要理解模型代码。对本课题来说，这种方式更适合展示完整流程。系统包括模型训练、权重保存、接口封装、异常输入处理和前端交互。基于这一考虑，本文采用 MobileNetV3-Small、OpenCV 和 Gradio 组合实现系统。",
    5: "本文先查阅了 IEEE Xplore、ACM Digital Library 和 arXiv 中的相关研究。检索关键词包括 facial expression recognition、emotion recognition 和 lightweight model。文献梳理重点放在两类内容上。一类是 MobileNet、EfficientNet、ShuffleNet 等轻量网络。另一类是 FER2013 等表情数据集的类别分布和评价指标。本文最终使用 FER2013 七分类数据。项目目录中共有 35887 张图像，类别为 anger、disgust、fear、happiness、sadness、surprise 和 neutral。预处理时，图像统一调整为 48×48 像素，并转换为灰度图。",
    6: "训练中使用标签平滑来处理标签噪声。该方法可以降低模型对单一硬标签的过度依赖。数据增强部分主要采用随机水平翻转。其他增强方式，如随机擦除和类别重采样，可作为后续实验继续补充。",
    7: "本文没有单纯增加网络深度。原因很直接。FER2013 图像尺寸较小，输入信息有限。模型更需要稳定的预处理、合适的轻量结构和清楚的误差分析。因此，本文围绕轻量特征提取、标签噪声处理和 Web 部署来设计系统。",
    8: "MobileNetV3 的主要作用是降低计算量。标准卷积会同时处理空间信息和通道信息，计算开销较大。深度可分离卷积把这两步拆开。先做逐通道空间卷积，再用 1×1 卷积融合通道。对于 48×48 灰度人脸图，这种结构比较合适。它保留了局部纹理提取能力，也减少了推理成本。表情识别系统不能只看准确率。响应时间、模型体积和稳定性也很重要。若单次推理过慢，Web 交互体验会下降。因此，本文同时关注精度、鲁棒性和速度。VGG 依赖大量 3×3 卷积，表达能力强，但参数量大。MobileNetV3 将计算集中在更轻的瓶颈结构中，更适合本课题。",
    9: "遮挡是静态表情识别中的常见问题。真实图片中，人脸可能被手、口罩、眼镜或头发挡住。如果训练样本总是完整人脸，模型遇到局部缺失时容易出错。随机擦除可以模拟这类情况。它会在训练图像中遮住一小块区域，迫使模型寻找其他线索。例如嘴部被遮住时，模型需要更多关注眼部和眉部。类间相似也是误判来源。高兴和惊讶通常动作明显，比较容易识别。厌恶、愤怒和轻度悲伤的差别更小。在 48×48 灰度图中，这些细节更容易丢失。因此，本文从样本分布、面部动作和模型容量三个方面解释误差。",
    10: "本文不只使用准确率评价模型。准确率表示预测正确样本占总样本的比例。精准率用于观察误报情况。召回率用于观察漏报情况。F1-score 综合考虑精准率和召回率。在 FER2013 这类类别不均衡数据中，只看准确率容易掩盖少数类问题。模型如果大量预测高兴或中性，也可能得到看似不错的总体结果。因此，混淆矩阵和逐类召回率更有参考价值。ROC 曲线和 AUC 可以补充说明分类边界。速度指标也需要记录。端到端延迟包括图像读取、格式转换、人脸检测、裁剪、缩放、张量转换、模型推理、Softmax 和前端刷新。用户感受到的是整条链路的耗时。",
    11: "原始 MobileNetV3-Small 面向 ImageNet 彩色图像。它默认接收 3 通道输入，并输出 1000 类结果。本文处理的是 FER2013 灰度人脸图。输入尺寸为 48×48，输出为七类情绪。因此，需要修改输入层和分类器。特征提取部分保留倒残差结构。该结构先用 1×1 卷积升维，再做深度卷积，最后用 1×1 卷积降维。这样可以在较低计算量下保留非线性表达能力。SE 模块用于学习通道权重。它能增强与表情相关的通道，抑制背景和噪声通道。h-swish 激活函数计算量较低，适合 CPU 和移动端推理。",
    12: "训练和推理阶段需要分开处理。训练阶段使用随机水平翻转和标签平滑，用来增加输入变化并降低标签噪声影响。推理阶段不再使用随机增强，只保留灰度化、裁剪、缩放、归一化和 Softmax。这样，同一张图片多次上传时，结果会更稳定。系统还加入了异常输入处理。无脸图片、多脸图片、格式错误和低分辨率图片不会直接送入模型。检测不到清晰人脸时，系统会返回提示。检测到多张脸时，系统优先裁剪主导人脸。",
    13: "实验使用 PyTorch 实现。训练时设置初始学习率为 0.001，并使用 Adam 类优化器更新参数。标签平滑系数设为 0.1，用来降低模型对硬标签的过度自信。表情类别之间存在模糊边界，例如悲伤可能接近中性，厌恶可能接近愤怒。标签平滑可以为这类样本保留一定容错空间。训练过程中，需要记录损失和准确率变化。若使用学习率调度或早停策略，应同步保存参数设置和日志。这样，实验结果才便于复查。",
    14: "学习率会影响训练步长。训练前期可以使用较大的步长建立基本特征。训练后期应降低步长，减少震荡。若采用余弦退火策略，应说明初始学习率、最低学习率和训练轮数。相关结论需要和代码记录保持一致。",
    15: "训练时可以使用早停策略。若验证集损失连续多轮不下降，就停止训练并保存较好的权重。这样可以减少过拟合，也能节省训练时间。具体等待轮数需要在实验设置中说明。",
    16: "当前权重在 data/test 上重新评估，得到 55.28% 的总体准确率。高兴和惊讶这类强特征表情识别较好。恐惧、厌恶等类别较弱。原因主要有两点：一是样本数量少；二是这些表情和其他类别存在相似动作。模型已经具备基本识别能力，但对细粒度类别的区分仍不足。后续可以从少数类增强、类别重加权和训练策略稳定性入手改进。",
    17: "VGG16 的参数量较大，约为 1.38 亿。它的特征提取能力强，但不适合普通 Web 端实时部署。ResNet50 表达能力也较强，但推理成本仍然偏高。MobileNetV3-Small 的参数量更低，模型加载和推理更方便。本文选择它，主要是为了满足 Web 演示和普通 PC 运行需求。若要比较不同模型，应同时报告准确率、参数量、模型大小和推理时间。不能只用单一指标下结论。",
    18: "标签平滑用于降低硬标签带来的过拟合。SE 注意力用于调整通道权重。若要证明 Cutout 或其他增强策略有效，需要补充对应训练代码和对照实验。实验表格应说明每组模型的设置、训练轮数、数据划分和评价指标。",
    19: "Grad-CAM 可以辅助观察模型关注的区域。以高兴表情为例，如果热力图集中在嘴角、面颊和眼角附近，说明模型确实利用了表情相关线索。但热力图不能证明模型完全理解情绪。它只能作为解释工具。对于悲伤和中性，误判常来自表情强度低。轻度悲伤可能只表现为眉毛内角上抬或嘴角轻微下垂。图像缩放到 48×48 后，这些细节容易丢失。厌恶和愤怒也容易混淆。两者都可能包含皱眉、鼻梁纹理增强和上唇提升。轻量模型通道数有限，因此难以完全分开这些局部纹理。",
    20: "评价表情识别系统时，不能只看准确率。本文从精度、鲁棒性和速度三个角度分析模型。精度指标包括 Accuracy、Precision、Recall、F1-score 和混淆矩阵。鲁棒性关注遮挡、低质量图像和类别不均衡。速度指标包括模型文件大小、单张图片推理时间和 Web 端端到端响应时间。当前模型在 FER2013 测试集上的总体准确率为 55.28%。这个结果说明模型具备基本分类能力，但少数类仍需改进。",
    21: "VGG16 参数量大，不适合普通 Web 端实时部署。MobileNetV3 参数量较低，模型体积和内存占用更小。本文已实现随机水平翻转和标签平滑。遮挡增强、噪声标签扰动测试和类别重采样可作为后续实验。Web 请求包括图片读取、校验、人脸检测、裁剪、张量转换、模型推理和前端刷新。主干模型越轻，整条链路越容易保持流畅。",
    22: "本文对比 VGG16、ResNet50 和 MobileNetV3-Small。VGG16 结构规整，但参数量大。ResNet50 表达能力较强，但部署成本仍然较高。MobileNetV3-Small 面向低资源场景，适合本课题的 Web 演示目标。模型选择不能只看离线准确率，还要考虑模型体积、加载速度和部署环境。",
    23: "消融实验用于说明每个模块是否有效。当前项目已实现 MobileNetV3、随机水平翻转和标签平滑。若要比较 Cutout、类别重采样或其他注意力策略，需要补充相同设置下的对照实验。建议在表格中列出每组模型的训练轮数、学习率、数据增强和最终指标。",
    24: "Cutout 可以模拟遮挡场景。标签平滑适合处理边界模糊的情绪标签。SE 注意力可以帮助模型选择重要通道。但这些模块的作用需要通过实验验证。若当前实验尚未完整复现，应写成后续工作或实验设计，不宜直接写成最终结论。",
    25: "混淆矩阵显示，高兴和惊讶识别较好。两类表情动作明显，在 48×48 图像中仍有较清楚的线索。厌恶、恐惧和愤怒更容易混淆。它们存在动作单元重叠，且部分样本数量较少。悲伤和中性也容易混淆。轻度悲伤的局部变化很弱，低分辨率图像会削弱这些细节。后续可以尝试人脸关键点、局部区域注意力、类别重加权或少数类重采样。",
    26: "将模型接入 Web 页面，是本课题的重要工程步骤。本文选用 Gradio，是因为它可以直接连接 Python 推理函数。开发者不需要从零编写 HTML、CSS 和 JavaScript，可以把重点放在模型加载、图像预处理和结果展示上。",
    27: "Gradio 提供了图像输入和标签输出组件。本文使用 gr.Image 接收上传图片，使用 gr.Label 展示预测概率。该方式适合图像分类任务，也便于快速演示。",
    28: "Gradio 支持生成本地测试链接，部署过程较简单。用户上传图片后，后端完成读取、校验、人脸检测、裁剪和模型推理。前端展示概率最高的情绪类别。这样，离线模型就可以变成可交互系统。",
    29: "结果展示模块接收模型输出的 logits。系统使用 Softmax 将 logits 转换为七类概率，再以柱状图形式返回前端。这样用户可以看到模型的主要判断，也能看到第二、第三候选类别。",
    30: "模块化设计有助于维护。若后续更换模型，只要 predict_emotion 的输入输出格式不变，就可以替换 MobileNetV3。前端框架也可以替换为 Flask、FastAPI 或 Streamlit。异常处理放在模型推理之前。无脸图像返回提示，多脸图像裁剪主导人脸，错误格式文件拒绝输入，模糊图像提醒重新上传。概率分布比单一标签更合适，因为情绪识别本身存在不确定性。",
    31: "为了提高响应速度，推理流程应减少冗余计算。图像进入后端后，先转换为灰度图，再缩放到 48×48。模型权重在系统启动时加载一次，不应在每次上传图片时重复加载。map_location 参数可以保证模型在无 GPU 环境下运行。对于毕业设计展示，CPU 可运行性很重要。系统输出概率分布，而不是只输出一个类别，能让结果更直观。",
    32: "响应速度建议分三项记录：模型前向传播时间、完整后端处理时间和前端可感知时间。如果论文写到毫秒级响应，应说明硬件环境、测试次数、平均耗时、最大耗时和是否使用 GPU。这样结论更容易复查。",
    33: "当前系统以静态图片上传为主。后续可以扩展到摄像头连续帧识别。连续帧场景下，可以每隔若干帧检测一次人脸，并对多帧概率做滑动平均，减少单帧误判。移动端部署方面，可以将 PyTorch 模型导出为 ONNX，再转换为 TensorRT、NCNN 或 TFLite。由于模型输入尺寸小、参数量低，导出和部署难度低于重型网络。系统涉及人脸图像，应避免长期保存用户上传图片。",
    34: "系统需要处理边界输入。第一类是非人脸图片，如风景、文字截图或物体图片，应通过人脸检测拦截。第二类是多脸图片，可先裁剪主导人脸，后续再支持多人分别识别。第三类是低质量图片，如过暗、过亮、模糊或人脸过小。第四类是文件格式异常，如错误后缀、损坏文件或超大文件。对这些情况给出明确提示，可以减少后端崩溃，也能提升用户体验。",
}


# The PDF highlights sometimes merge adjacent paragraphs into one visual block.
# This map follows the actual extracted blocks from the report, excluding the
# first two summary/table highlights on page 1.
REWRITES = {
    3: "48×48 灰度图保留的细节有限。模型能看到的主要是眉眼、嘴角和鼻翼附近的灰度变化。因此，后文分析错误时，需要同时看数据分布和具体误判案例。单看模型结构，不足以解释全部问题。早期表情识别系统常依赖固定硬件，例如机器人平台、车载设备或实验室摄像头。这类系统在封闭场景中较稳定，但移植成本高，维护也不方便。Web 方案的边界更清楚。模型在后端运行，前端只负责上传图片和展示结果。用户不需要配置 PyTorch 环境，也不需要理解模型代码。对本课题来说，这种方式更适合展示完整流程。系统包括模型训练、权重保存、接口封装、异常输入处理和前端交互。基于这一考虑，本文采用 MobileNetV3-Small、OpenCV 和 Gradio 组合实现系统。",
    4: "本文先查阅了 IEEE Xplore、ACM Digital Library 和 arXiv 中的相关研究。检索关键词包括 facial expression recognition、emotion recognition 和 lightweight model。文献梳理重点放在两类内容上。一类是 MobileNet、EfficientNet、ShuffleNet 等轻量网络。另一类是 FER2013 等表情数据集的类别分布和评价指标。本文最终使用 FER2013 七分类数据。项目目录中共有 35887 张图像，类别为 anger、disgust、fear、happiness、sadness、surprise 和 neutral。预处理时，图像统一调整为 48×48 像素，并转换为灰度图。像素值归一化到 [0,1] 区间，便于后续模型训练。",
    5: "训练中使用标签平滑来处理标签噪声。该方法可以降低模型对单一硬标签的过度依赖。数据增强部分主要采用随机水平翻转。其他增强方式，如随机擦除和类别重采样，可作为后续实验继续补充。",
    6: "本文没有单纯增加网络深度。原因很直接。FER2013 图像尺寸较小，输入信息有限。模型更需要稳定的预处理、合适的轻量结构和清楚的误差分析。因此，本文围绕轻量特征提取、标签噪声处理和 Web 部署来设计系统。MobileNetV3 的主要作用是降低计算量。标准卷积会同时处理空间信息和通道信息，计算开销较大。深度可分离卷积把这两步拆开。先做逐通道空间卷积，再用 1×1 卷积融合通道。对于 48×48 灰度人脸图，这种结构比较合适。它保留了局部纹理提取能力，也减少了推理成本。表情识别系统不能只看准确率。响应时间、模型体积和稳定性也很重要。若单次推理过慢，Web 交互体验会下降。因此，本文同时关注精度、鲁棒性和速度。VGG 依赖大量 3×3 卷积，表达能力强，但参数量大。MobileNetV3 将计算集中在更轻的瓶颈结构中，更适合本课题。",
    7: "遮挡是静态表情识别中的常见问题。真实图片中，人脸可能被手、口罩、眼镜或头发挡住。如果训练样本总是完整人脸，模型遇到局部缺失时容易出错。随机擦除可以模拟这类情况。它会在训练图像中遮住一小块区域，迫使模型寻找其他线索。例如嘴部被遮住时，模型需要更多关注眼部和眉部。类间相似也是误判来源。高兴和惊讶通常动作明显，比较容易识别。厌恶、愤怒和轻度悲伤的差别更小。在 48×48 灰度图中，这些细节更容易丢失。因此，本文从样本分布、面部动作和模型容量三个方面解释误差。",
    8: "本文不只使用准确率评价模型。准确率表示预测正确样本占总样本的比例。精准率用于观察误报情况。召回率用于观察漏报情况。F1-score 综合考虑精准率和召回率。在 FER2013 这类类别不均衡数据中，只看准确率容易掩盖少数类问题。模型如果大量预测高兴或中性，也可能得到看似不错的总体结果。因此，混淆矩阵和逐类召回率更有参考价值。ROC 曲线和 AUC 可以补充说明分类边界。速度指标也需要记录。端到端延迟包括图像读取、格式转换、人脸检测、裁剪、缩放、张量转换、模型推理、Softmax 和前端刷新。用户感受到的是整条链路的耗时。",
    9: "原始 MobileNetV3-Small 面向 ImageNet 彩色图像。它默认接收 3 通道输入，并输出 1000 类结果。本文处理的是 FER2013 灰度人脸图。输入尺寸为 48×48，输出为七类情绪。因此，需要修改输入层和分类器。特征提取部分保留倒残差结构。该结构先用 1×1 卷积升维，再做深度卷积，最后用 1×1 卷积降维。这样可以在较低计算量下保留非线性表达能力。SE 模块用于学习通道权重。它能增强与表情相关的通道，抑制背景和噪声通道。h-swish 激活函数计算量较低，适合 CPU 和移动端推理。",
    10: "训练和推理阶段需要分开处理。训练阶段使用随机水平翻转和标签平滑，用来增加输入变化并降低标签噪声影响。推理阶段不再使用随机增强，只保留灰度化、裁剪、缩放、归一化和 Softmax。这样，同一张图片多次上传时，结果会更稳定。系统还加入了异常输入处理。无脸图片、多脸图片、格式错误和低分辨率图片不会直接送入模型。检测不到清晰人脸时，系统会返回提示。检测到多张脸时，系统优先裁剪主导人脸。",
    11: "实验使用 PyTorch 实现。训练时设置初始学习率为 0.001，并使用 Adam 类优化器更新参数。标签平滑系数设为 0.1，用来降低模型对硬标签的过度自信。表情类别之间存在模糊边界，例如悲伤可能接近中性，厌恶可能接近愤怒。标签平滑可以为这类样本保留一定容错空间。学习率会影响训练步长。训练前期可以使用较大的步长建立基本特征。训练后期应降低步长，减少震荡。若采用余弦退火策略，应说明初始学习率、最低学习率和训练轮数。训练过程中，需要记录损失和准确率变化。若使用学习率调度或早停策略，应同步保存参数设置和日志。这样，实验结果才便于复查。",
    12: "学习率会影响训练步长。训练前期可以使用较大的步长建立基本特征。训练后期应降低步长，减少震荡。若采用余弦退火策略，应说明初始学习率、最低学习率和训练轮数。相关结论需要和代码记录保持一致。",
    13: "训练时可以使用早停策略。若验证集损失连续多轮不下降，就停止训练并保存较好的权重。这样可以减少过拟合，也能节省训练时间。具体等待轮数需要在实验设置中说明。",
    14: "当前权重在 data/test 上重新评估，得到 55.28% 的总体准确率。高兴和惊讶这类强特征表情识别较好。恐惧、厌恶等类别较弱。原因主要有两点：一是样本数量少；二是这些表情和其他类别存在相似动作。模型已经具备基本识别能力，但对细粒度类别的区分仍不足。后续可以从少数类增强、类别重加权和训练策略稳定性入手改进。",
    15: "VGG16 的参数量较大，约为 1.38 亿。它的特征提取能力强，但不适合普通 Web 端实时部署。ResNet50 表达能力也较强，但推理成本仍然偏高。MobileNetV3-Small 的参数量更低，模型加载和推理更方便。本文选择它，主要是为了满足 Web 演示和普通 PC 运行需求。若要比较不同模型，应同时报告准确率、参数量、模型大小和推理时间。不能只用单一指标下结论。",
    16: "标签平滑用于降低硬标签带来的过拟合。SE 注意力用于调整通道权重。若要证明 Cutout 或其他增强策略有效，需要补充对应训练代码和对照实验。实验表格应说明每组模型的设置、训练轮数、数据划分和评价指标。",
    17: "Grad-CAM 可以辅助观察模型关注的区域。以高兴表情为例，如果热力图集中在嘴角、面颊和眼角附近，说明模型确实利用了表情相关线索。但热力图不能证明模型完全理解情绪。它只能作为解释工具。对于悲伤和中性，误判常来自表情强度低。轻度悲伤可能只表现为眉毛内角上抬或嘴角轻微下垂。图像缩放到 48×48 后，这些细节容易丢失。厌恶和愤怒也容易混淆。两者都可能包含皱眉、鼻梁纹理增强和上唇提升。轻量模型通道数有限，因此难以完全分开这些局部纹理。",
    18: "评价表情识别系统时，不能只看准确率。本文从精度、鲁棒性和速度三个角度分析模型。精度指标包括 Accuracy、Precision、Recall、F1-score 和混淆矩阵。鲁棒性关注遮挡、低质量图像和类别不均衡。速度指标包括模型文件大小、单张图片推理时间和 Web 端端到端响应时间。当前模型在 FER2013 测试集上的总体准确率为 55.28%。这个结果说明模型具备基本分类能力，但少数类仍需改进。",
    19: "本文对比 VGG16、ResNet50 和 MobileNetV3-Small。VGG16 结构规整，但参数量大。ResNet50 表达能力较强，但部署成本仍然较高。MobileNetV3-Small 面向低资源场景，适合本课题的 Web 演示目标。模型选择不能只看离线准确率，还要考虑模型体积、加载速度和部署环境。",
    20: "消融实验用于说明每个模块是否有效。当前项目已实现 MobileNetV3、随机水平翻转和标签平滑。若要比较 Cutout、类别重采样或其他注意力策略，需要补充相同设置下的对照实验。建议在表格中列出每组模型的训练轮数、学习率、数据增强和最终指标。",
    21: "Cutout 可以模拟遮挡场景。标签平滑适合处理边界模糊的情绪标签。SE 注意力可以帮助模型选择重要通道。但这些模块的作用需要通过实验验证。若当前实验尚未完整复现，应写成后续工作或实验设计，不宜直接写成最终结论。",
    22: "混淆矩阵显示，高兴和惊讶识别较好。两类表情动作明显，在 48×48 图像中仍有较清楚的线索。厌恶、恐惧和愤怒更容易混淆。它们存在动作单元重叠，且部分样本数量较少。悲伤和中性也容易混淆。轻度悲伤的局部变化很弱，低分辨率图像会削弱这些细节。后续可以尝试人脸关键点、局部区域注意力、类别重加权或少数类重采样。",
    23: "将模型接入 Web 页面，是本课题的重要工程步骤。本文选用 Gradio，是因为它可以直接连接 Python 推理函数。开发者不需要从零编写 HTML、CSS 和 JavaScript，可以把重点放在模型加载、图像预处理和结果展示上。Gradio 提供了图像输入和标签输出组件。本文使用 gr.Image 接收上传图片，使用 gr.Label 展示预测概率。该方式适合图像分类任务，也便于快速演示。Gradio 支持生成本地测试链接，部署过程较简单。用户上传图片后，后端完成读取、校验、人脸检测、裁剪和模型推理。前端展示概率最高的情绪类别。这样，离线模型就可以变成可交互系统。",
    24: "结果展示模块接收模型输出的 logits。系统使用 Softmax 将 logits 转换为七类概率，再以柱状图形式返回前端。这样用户可以看到模型的主要判断，也能看到第二、第三候选类别。",
    25: "模块化设计有助于维护。若后续更换模型，只要 predict_emotion 的输入输出格式不变，就可以替换 MobileNetV3。前端框架也可以替换为 Flask、FastAPI 或 Streamlit。异常处理放在模型推理之前。无脸图像返回提示，多脸图像裁剪主导人脸，错误格式文件拒绝输入，模糊图像提醒重新上传。概率分布比单一标签更合适，因为情绪识别本身存在不确定性。",
    26: "为了提高响应速度，推理流程应减少冗余计算。图像进入后端后，先转换为灰度图，再缩放到 48×48。模型权重在系统启动时加载一次，不应在每次上传图片时重复加载。map_location 参数可以保证模型在无 GPU 环境下运行。对于毕业设计展示，CPU 可运行性很重要。系统输出概率分布，而不是只输出一个类别，能让结果更直观。响应速度建议分三项记录：模型前向传播时间、完整后端处理时间和前端可感知时间。如果论文写到毫秒级响应，应说明硬件环境、测试次数、平均耗时、最大耗时和是否使用 GPU。这样结论更容易复查。",
    27: "当前系统以静态图片上传为主。后续可以扩展到摄像头连续帧识别。连续帧场景下，可以每隔若干帧检测一次人脸，并对多帧概率做滑动平均，减少单帧误判。移动端部署方面，可以将 PyTorch 模型导出为 ONNX，再转换为 TensorRT、NCNN 或 TFLite。由于模型输入尺寸小、参数量低，导出和部署难度低于重型网络。系统涉及人脸图像，应避免长期保存用户上传图片。",
    28: "系统需要处理边界输入。第一类是非人脸图片，如风景、文字截图或物体图片，应通过人脸检测拦截。第二类是多脸图片，可先裁剪主导人脸，后续再支持多人分别识别。第三类是低质量图片，如过暗、过亮、模糊或人脸过小。第四类是文件格式异常，如错误后缀、损坏文件或超大文件。对这些情况给出明确提示，可以减少后端崩溃，也能提升用户体验。",
}


def clean_text(raw: str) -> str:
    raw = re.sub(r"<br\s*/?>", "\n", raw, flags=re.I)
    raw = re.sub(r"<[^>]+>", "", raw)
    raw = html.unescape(raw).replace("\xa0", " ")
    lines = []
    for line in raw.splitlines():
        line = re.sub(r"\s+", " ", line).strip()
        if line:
            lines.append(line)
    return "\n".join(lines)


def extract_html_lines():
    text = HTML_PATH.read_text(encoding="utf-8", errors="ignore")
    page_matches = list(re.finditer(r'<div id="page(\d+)-div"[^>]*>', text))
    rows = []
    for i, match in enumerate(page_matches):
        page = int(match.group(1))
        start = match.end()
        end = page_matches[i + 1].start() if i + 1 < len(page_matches) else len(text)
        block = text[start:end]
        for p in re.finditer(r'<p\s+style="([^"]+)"\s+class="([^"]+)">(.*?)</p>', block, flags=re.S):
            style, klass, body = p.groups()
            top_m = re.search(r"top:(\d+)px", style)
            left_m = re.search(r"left:(\d+)px", style)
            if not top_m or not left_m:
                continue
            content = clean_text(body)
            if not content:
                continue
            rows.append(
                {
                    "page": page,
                    "top": int(top_m.group(1)),
                    "left": int(left_m.group(1)),
                    "class": klass,
                    "text": content,
                }
            )
    return rows


def highlight_bands(page: int):
    path = ROOT / PNG_PATTERN.format(page=page)
    if not path.exists():
        return []
    img = cv2.imread(str(path))
    if img is None:
        return []
    b = img[:, :, 0].astype(np.int16)
    g = img[:, :, 1].astype(np.int16)
    r = img[:, :, 2].astype(np.int16)
    mask = (b > r + 5) & (b > g + 5) & (r > 220) & (g > 220) & (b > 230)
    row_counts = mask.sum(axis=1)
    ys = np.where(row_counts > 15)[0]
    if len(ys) == 0:
        return []
    bands = []
    start = prev = int(ys[0])
    for y in ys[1:]:
        y = int(y)
        if y <= prev + 1:
            prev = y
        else:
            if prev - start >= 2:
                bands.append((start, prev))
            start = prev = y
    if prev - start >= 2:
        bands.append((start, prev))
    return bands


def is_in_band(top: int, bands):
    y = top + 10
    return any(start - 2 <= y <= end + 2 for start, end in bands)


def extract_segments():
    lines = extract_html_lines()
    by_page = {}
    for line in lines:
        by_page.setdefault(line["page"], []).append(line)

    highlighted = []
    for page, page_lines in by_page.items():
        bands = highlight_bands(page)
        if not bands:
            continue
        for line in page_lines:
            if is_in_band(line["top"], bands):
                highlighted.append(line)

    highlighted.sort(key=lambda x: (x["page"], x["top"], x["left"]))
    segments = []
    current = []
    last_page = last_top = None
    for line in highlighted:
        starts_new = (
            not current
            or line["page"] != last_page
            or line["top"] - last_top > 34
        )
        if starts_new and current:
            segments.append(current)
            current = []
        current.append(line)
        last_page = line["page"]
        last_top = line["top"]
    if current:
        segments.append(current)

    result = []
    for idx, seg in enumerate(segments, start=1):
        page = seg[0]["page"]
        text = "\n".join(item["text"] for item in seg)
        text = re.sub(r"\n+", "\n", text).strip()
        result.append({"id": idx, "page": page, "text": text})
    return result


def p(text: str = "", bold: bool = False) -> str:
    runs = []
    for part in str(text).split("\n"):
        props = "<w:rPr><w:b/></w:rPr>" if bold else ""
        runs.append(
            f"<w:r>{props}<w:t xml:space=\"preserve\">{escape(part)}</w:t></w:r>"
        )
        runs.append("<w:r><w:br/></w:r>")
    if runs:
        runs.pop()
    return "<w:p>" + "".join(runs) + "</w:p>"


def make_document_xml(segments):
    body = []
    body.append(p("AIGC 标注文本改写建议", bold=True))
    body.append(p("说明：本文档只整理 PDF 报告中被标注的疑似文本，并给出更直白、少修辞、便于人工替换的学术化改写。"))
    body.append(p("建议替换前，请结合原论文上下文检查章节衔接、图表编号和实验数据是否一致。"))
    body.append(p())
    for seg in segments:
        sid = seg["id"]
        if sid not in REWRITES:
            continue
        body.append(p(f"标注片段 {sid}（PDF 第 {seg['page']} 页）", bold=True))
        body.append(p("原标注文本摘录：", bold=True))
        body.append(p(seg["text"]))
        body.append(p("建议替换文本：", bold=True))
        body.append(p(REWRITES[sid]))
        body.append(p())
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        "<w:body>"
        + "".join(body)
        + '<w:sectPr><w:pgSz w:w="11906" w:h="16838"/><w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1440"/></w:sectPr>'
        + "</w:body></w:document>"
    )


def write_docx(path: Path, document_xml: str):
    content_types = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
</Types>"""
    rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
</Relationships>"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", rels)
        zf.writestr("word/document.xml", document_xml)


def main():
    out = Path(os.environ.get("OUT_DOCX", str(ROOT / "AIGC_rewrite_suggestions.docx")))
    segments = extract_segments()
    usable = [seg for seg in segments if seg["id"] in REWRITES]
    if len(usable) != len(REWRITES):
        missing = sorted(set(REWRITES) - {seg["id"] for seg in usable})
        raise RuntimeError(f"未能提取全部标注片段，缺少: {missing}")
    write_docx(out, make_document_xml(usable))
    print(f"extracted_segments={len(segments)}")
    print(f"rewritten_segments={len(usable)}")
    print(f"output={out}")


if __name__ == "__main__":
    main()
