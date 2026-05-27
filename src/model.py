import json
import os

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision.models import mobilenet_v3_small

# 标准 FER2013 共 7 类（CSV emotion 列 0–6，无 contempt）
# 模型输出索引与 CSV 编号一致
EMOTION_FOLDERS = [
    'anger', 'disgust', 'fear', 'happiness', 'sadness', 'surprise', 'neutral',
]
EMOTION_LABELS_CN = [
    '愤怒', '厌恶', '恐惧', '高兴', '悲伤', '惊讶', '中性',
]
# fer2013.csv 中 emotion 数值 → 文件夹名
CSV_EMOTION_TO_FOLDER = {i: name for i, name in enumerate(EMOTION_FOLDERS)}
NUM_EMOTIONS = len(EMOTION_FOLDERS)


def build_label_remap(class_to_idx):
    """将 ImageFolder 字母序标签映射为 FER2013 标准索引。"""
    remap = {}
    for folder, folder_idx in class_to_idx.items():
        if folder in EMOTION_FOLDERS:
            remap[folder_idx] = EMOTION_FOLDERS.index(folder)
    return remap


def remap_labels(labels, label_remap, device):
    remapped = [label_remap[int(label)] for label in labels]
    return torch.tensor(remapped, dtype=torch.long, device=device)


def preprocess_face_image(img_rgb):
    """与 train.py 测试集 transform 一致：灰度 48x48，Normalize(0.5, 0.5)。"""
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    resized = cv2.resize(gray, (48, 48)).astype(np.float32) / 255.0
    normalized = (resized - 0.5) / 0.5
    return torch.from_numpy(normalized).unsqueeze(0).unsqueeze(0)


def save_emotion_meta(base_dir, label_remap):
    meta_path = os.path.join(base_dir, 'models', 'emotion_meta.json')
    os.makedirs(os.path.dirname(meta_path), exist_ok=True)
    with open(meta_path, 'w', encoding='utf-8') as f:
        json.dump({
            'emotion_folders': EMOTION_FOLDERS,
            'emotion_labels_cn': EMOTION_LABELS_CN,
            'label_remap': {str(k): v for k, v in label_remap.items()},
        }, f, ensure_ascii=False, indent=2)


def get_emotion_model(num_classes=NUM_EMOTIONS, pretrained=True):
    # 训练时用 ImageNet 预训练；推理只需结构 + 自训练权重，跳过预训练可显著加快启动
    weights = 'DEFAULT' if pretrained else None
    model = mobilenet_v3_small(weights=weights)

    # FER2013 为灰度图（单通道），修改第一层输入
    model.features[0][0] = nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1, bias=False)

    # 修改最后的全连接层，输出类别数与 EMOTION_FOLDERS 一致
    # 同时加入 Dropout 层防止过拟合
    last_channel = model.classifier[3].in_features
    model.classifier[3] = nn.Sequential(
        nn.Linear(last_channel, num_classes),
        nn.Dropout(p=0.2)
    )
    return model
