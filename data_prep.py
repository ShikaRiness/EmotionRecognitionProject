import os
import shutil

import cv2
import numpy as np
import pandas as pd

# 标准 FER2013：CSV emotion 0–6（与 src/model.py 中 CSV_EMOTION_TO_FOLDER 一致）
CSV_EMOTION_TO_FOLDER = {
    0: 'anger',
    1: 'disgust',
    2: 'fear',
    3: 'happiness',
    4: 'sadness',
    5: 'surprise',
    6: 'neutral',
}


def convert_fer2013_to_images(csv_path, output_dir=None, clean=False):
    """
    将 fer2013.csv 转为 ImageFolder 目录结构。
    clean=True 时会先删除 output_dir，避免旧版错误映射残留。
    """
    print("正在读取 CSV 文件，请稍候...")
    df = pd.read_csv(csv_path)

    project_root = os.path.dirname(os.path.abspath(csv_path))
    if output_dir is None:
        output_dir = os.path.join(project_root, 'data')

    if clean and os.path.isdir(output_dir):
        print(f"正在清理旧数据目录: {output_dir}")
        shutil.rmtree(output_dir)

    for index, row in df.iterrows():
        pixels = np.array(row['pixels'].split(), dtype='uint8').reshape(48, 48)

        emotion_idx = int(row['emotion'])
        label = CSV_EMOTION_TO_FOLDER.get(emotion_idx)
        if label is None:
            continue

        usage = row['Usage'] if 'Usage' in df.columns else 'Training'
        if usage in ('PrivateTest', 'PublicTest'):
            usage = 'test'
        else:
            usage = 'train'

        save_path = os.path.join(output_dir, usage, label)
        os.makedirs(save_path, exist_ok=True)
        cv2.imwrite(os.path.join(save_path, f"{index}.jpg"), pixels)

        if index % 5000 == 0:
            print(f"已处理 {index} 张图片...")

    print("✅ 所有图片已转换完成，请查看 data 文件夹！")


if __name__ == "__main__":
    project_root = os.path.dirname(os.path.abspath(__file__))
    convert_fer2013_to_images(
        os.path.join(project_root, 'fer2013.csv'),
        clean=True,
    )
