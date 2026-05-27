import os

import cv2
import gradio as gr
import numpy as np
import torch

from face_utils import extract_primary_face
from model import (
    EMOTION_LABELS_CN,
    NUM_EMOTIONS,
    get_emotion_model,
    preprocess_face_image,
)
from security_utils import validate_image_file

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model_path = os.path.join(BASE_DIR, 'models', 'emotion_model.pth')

NO_FACE_MSG = '未检测到清晰人脸，请重新上传'

model = get_emotion_model(num_classes=NUM_EMOTIONS, pretrained=False)

if os.path.exists(model_path):
    print(f'成功找到模型权重：{model_path}')
    model.load_state_dict(torch.load(model_path, map_location='cpu'))
else:
    print('⚠️ 警告：没找到权重文件，将使用随机初始化的模型（识别会不准）')

model.eval()


def _load_rgb_from_path(file_path: str) -> np.ndarray:
    """读取磁盘图片。Windows 下 cv2.imread 不支持中文路径，改用 imdecode。"""
    path = os.fspath(file_path)
    if not os.path.isfile(path):
        raise gr.Error('无法读取图像文件，请重新上传')

    buf = np.fromfile(path, dtype=np.uint8)
    if buf.size == 0:
        raise gr.Error('无法读取图像文件，请重新上传')

    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if bgr is None:
        raise gr.Error('无法读取图像文件，请重新上传')
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _numpy_to_rgb(img: np.ndarray) -> np.ndarray:
    if img.size == 0:
        raise gr.Error('图像为空，请重新上传')
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    if img.ndim == 3 and img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)
    if img.ndim == 3 and img.shape[2] == 3:
        return img
    raise gr.Error('不支持的图像格式，请上传 jpg / png 照片')


def _to_rgb_image(img_input) -> np.ndarray:
    """统一为 RGB ndarray；路径输入时做安全校验。"""
    if isinstance(img_input, np.ndarray):
        return _numpy_to_rgb(img_input)

    if isinstance(img_input, (str, os.PathLike)):
        path = os.fspath(img_input)
        ok, err = validate_image_file(path)
        if not ok:
            raise gr.Error(err)
        return _load_rgb_from_path(path)

    raise gr.Error('不支持的输入类型，请上传 jpg / png 图像')


def predict_emotion(img):
    if img is None:
        return None

    try:
        img_rgb = _to_rgb_image(img)

        face_rgb, face_err = extract_primary_face(img_rgb)
        if face_err:
            raise gr.Error(face_err)

        tensor = preprocess_face_image(face_rgb)

        with torch.no_grad():
            output = model(tensor)
            probabilities = torch.nn.functional.softmax(output[0], dim=0)

        return {EMOTION_LABELS_CN[i]: float(probabilities[i]) for i in range(NUM_EMOTIONS)}

    except gr.Error:
        raise
    except Exception as exc:
        raise gr.Error(f'推理过程发生异常：{exc}') from exc


demo = gr.Interface(
    fn=predict_emotion,
    inputs=gr.Image(
        type='numpy',
        sources=['upload', 'clipboard'],
        label='上传人脸图片',
    ),
    outputs=gr.Label(num_top_classes=3),
    title='基于深度学习的情绪识别系统',
    description=(
        '请上传清晰的正面人脸照片（支持 jpg / jpeg / png）。'
        '系统将自动检测人脸；若无脸、模糊或多人合照，将选取最主要的人脸进行识别。'
    ),
)

if __name__ == '__main__':
    demo.launch()
