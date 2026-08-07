"""
表情识别图像预处理工具
=======================
YOLOv8-cls 分类模型预处理 + 人脸检测裁剪。
"""

import cv2
import numpy as np
from pathlib import Path


# YuNet 人脸检测器 (OpenCV 5.0+, 替代已移除的 CascadeClassifier)
_FACE_DETECTOR = None
_YUNET_MODEL = str(Path(__file__).parent.parent / "models" / "face_detection_yunet.onnx")


def get_face_detector(input_size=(320, 320)):
    """懒加载 OpenCV YuNet 人脸检测器。"""
    global _FACE_DETECTOR
    if _FACE_DETECTOR is None:
        _FACE_DETECTOR = cv2.FaceDetectorYN_create(
            _YUNET_MODEL, "", input_size,
            score_threshold=0.6, nms_threshold=0.3, top_k=10
        )
    return _FACE_DETECTOR


def detect_faces(frame: np.ndarray, min_size: int = 60):
    """
    检测人脸, 返回 [(x, y, w, h), ...] 按面积从大到小排列。
    使用 YuNet DNN 模型 (OpenCV 5.0+)。
    """
    h, w = frame.shape[:2]
    detector = get_face_detector()
    detector.setInputSize((w, h))

    _, faces = detector.detect(frame)

    if faces is None or len(faces) == 0:
        return []

    # YuNet 输出: [x, y, w, h, ..., score] 每行 15 个值
    results = []
    for face in faces:
        fx, fy, fw, fh = int(face[0]), int(face[1]), int(face[2]), int(face[3])
        if fw >= min_size and fh >= min_size:
            results.append((fx, fy, fw, fh))

    # 按面积降序
    results.sort(key=lambda f: f[2] * f[3], reverse=True)
    return results


def crop_face(frame: np.ndarray, face_rect, expand: float = 0.2):
    """
    裁剪人脸区域, 可选扩展边界。
    face_rect: (x, y, w, h)
    expand: 边界扩展比例 (0.2 = 各边扩展 20%)
    """
    h_img, w_img = frame.shape[:2]
    x, y, w, h = face_rect

    # 扩展边界
    dx = int(w * expand)
    dy = int(h * expand)
    x1 = max(0, x - dx)
    y1 = max(0, y - dy)
    x2 = min(w_img, x + w + dx)
    y2 = min(h_img, y + h + dy)

    return frame[y1:y2, x1:x2]


def preprocess_cls(image: np.ndarray, imgsz: int = 224) -> np.ndarray:
    """
    YOLOv8-cls 分类预处理:
    1. BGR → RGB
    2. resize (保持比例, center crop)
    3. /255 归一化
    4. HWC → CHW → NCHW

    返回: np.ndarray shape (1, 3, imgsz, imgsz), float32
    """
    # BGR → RGB
    img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Resize: 先缩放短边到 imgsz, 再 center crop
    h, w = img.shape[:2]
    scale = imgsz / min(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    # Center crop
    y_off = (new_h - imgsz) // 2
    x_off = (new_w - imgsz) // 2
    img = img[y_off:y_off + imgsz, x_off:x_off + imgsz]

    # Normalize
    img = img.astype(np.float32) / 255.0

    # HWC → CHW → NCHW
    img = np.transpose(img, (2, 0, 1))
    img = np.expand_dims(img, axis=0)

    return img
