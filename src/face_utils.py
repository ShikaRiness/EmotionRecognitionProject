import os

import cv2
import numpy as np

# Haar 级联：检测不到脸或脸过小时拒绝推理
_MIN_NEIGHBORS = 4
_MIN_FACE_AREA_RATIO = 0.005
# FER2013 等为 48×48 预裁剪人脸，整图即脸，不做 Haar
_PRECROPPED_MAX_SIDE = 96

_cascade = None


def _get_cascade() -> cv2.CascadeClassifier:
    global _cascade
    if _cascade is None:
        cascade_path = os.path.join(
            cv2.data.haarcascades,
            'haarcascade_frontalface_default.xml',
        )
        _cascade = cv2.CascadeClassifier(cascade_path)
        if _cascade.empty():
            raise RuntimeError(f'无法加载人脸检测器: {cascade_path}')
    return _cascade


def _detect_faces(gray: np.ndarray) -> np.ndarray:
    cascade = _get_cascade()
    h, w = gray.shape[:2]
    min_dim = min(h, w)
    # minSize 不能接近整图边长，否则 48×48 等小脸永远检不出
    min_face = max(20, min(min_dim // 4, 80))

    detect_gray = gray
    scale_back = 1.0
    if min_dim < 128:
        detect_gray = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        scale_back = 2.0

    faces = cascade.detectMultiScale(
        detect_gray,
        scaleFactor=1.1,
        minNeighbors=_MIN_NEIGHBORS,
        minSize=(min_face, min_face),
        flags=cv2.CASCADE_SCALE_IMAGE,
    )
    if len(faces) > 0 and scale_back != 1.0:
        faces = (faces / scale_back).astype(np.int32)
    if len(faces) == 0:
        return np.empty((0, 4), dtype=np.int32)
    return np.array(faces)


def _select_primary_face(faces: np.ndarray, img_w: int, img_h: int) -> tuple[int, int, int, int]:
    """多张脸时：优先面积大，其次更靠近画面中心。"""
    cx_img, cy_img = img_w / 2.0, img_h / 2.0
    diag = (img_w ** 2 + img_h ** 2) ** 0.5

    best = None
    best_score = -1.0
    for x, y, w, h in faces:
        area = float(w * h)
        cx, cy = x + w / 2.0, y + h / 2.0
        dist = ((cx - cx_img) ** 2 + (cy - cy_img) ** 2) ** 0.5
        centrality = 1.0 - min(dist / diag, 1.0)
        score = area * (0.65 + 0.35 * centrality)
        if score > best_score:
            best_score = score
            best = (int(x), int(y), int(w), int(h))
    return best


def _crop_face_region(img_rgb: np.ndarray, face: tuple[int, int, int, int]) -> np.ndarray:
    x, y, w, h = face
    margin = int(0.15 * max(w, h))
    h_img, w_img = img_rgb.shape[:2]
    x1 = max(0, x - margin)
    y1 = max(0, y - margin)
    x2 = min(w_img, x + w + margin)
    y2 = min(h_img, y + h + margin)
    return img_rgb[y1:y2, x1:x2].copy()


def extract_primary_face(img_rgb: np.ndarray) -> tuple[np.ndarray | None, str | None]:
    """
    人脸完整性校验 + 主导人脸裁剪。
    成功返回 (裁剪后的 RGB 图像, None)，失败返回 (None, 错误提示)。
    """
    if img_rgb is None or img_rgb.size == 0:
        return None, '未检测到清晰人脸，请重新上传'

    if img_rgb.ndim == 2:
        gray = img_rgb
        img_rgb = cv2.cvtColor(img_rgb, cv2.COLOR_GRAY2RGB)
    elif img_rgb.shape[2] == 4:
        img_rgb = cv2.cvtColor(img_rgb, cv2.COLOR_RGBA2RGB)
        gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    else:
        gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)

    h_img, w_img = gray.shape[:2]
    max_side = max(h_img, w_img)

    # 已是数据集尺度的预裁剪人脸（如 48×48），直接用于推理
    if max_side <= _PRECROPPED_MAX_SIDE:
        return img_rgb.copy(), None

    faces = _detect_faces(gray)

    if len(faces) == 0:
        return None, '未检测到清晰人脸，请重新上传'

    primary = _select_primary_face(faces, w_img, h_img)
    px, py, pw, ph = primary
    face_area_ratio = (pw * ph) / float(w_img * h_img)
    if face_area_ratio < _MIN_FACE_AREA_RATIO:
        return None, '未检测到清晰人脸，请重新上传'

    return _crop_face_region(img_rgb, primary), None
