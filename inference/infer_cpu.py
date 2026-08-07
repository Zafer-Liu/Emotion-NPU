"""
CPU 基线表情识别推理 (ONNXRuntime)
===================================
用 onnxruntime 在 CPU 上运行表情分类, 作为 NPU 的性能对比基准。

使用方式:
    python inference/infer_cpu.py --image test.jpg
    python inference/infer_cpu.py --benchmark
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

from config import emotion_model_config, ONNX_DIR
from utils.vision import preprocess_cls, detect_faces, crop_face
from inference.infer_intel_npu import load_class_names, benchmark


class CPUEmotion:
    """ONNXRuntime CPU 表情分类推理器。"""

    def __init__(self, model_path: str = None):
        import onnxruntime as ort

        self.model_path = model_path or str(ONNX_DIR / "emotion.onnx")
        self.imgsz = emotion_model_config.imgsz
        self.conf_threshold = emotion_model_config.conf_threshold
        self.class_names = load_class_names()
        self.class_names_zh = list(emotion_model_config.class_names_zh)
        self.device = "CPU"

        if not Path(self.model_path).exists():
            raise FileNotFoundError(f"[错误] 未找到 ONNX: {self.model_path}")

        print(f"[CPU] 加载 ONNX: {self.model_path}")
        self.session = ort.InferenceSession(
            self.model_path, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        print(f"[CPU] 就绪 (onnxruntime)")

    def classify(self, face_img: np.ndarray):
        """对单张人脸图像进行表情分类。"""
        blob = preprocess_cls(face_img, self.imgsz)
        outputs = self.session.run(None, {self.input_name: blob})
        probs = outputs[0][0]

        # softmax if needed
        if probs.min() < 0 or probs.sum() > 1.5:
            probs = np.exp(probs - probs.max())
            probs = probs / probs.sum()

        idx = int(np.argmax(probs))
        conf = float(probs[idx])

        return {
            "label": self.class_names[idx],
            "label_zh": self.class_names_zh[idx] if idx < len(self.class_names_zh) else "",
            "confidence": conf,
            "probs": {self.class_names[i]: float(probs[i]) for i in range(len(self.class_names))},
        }

    def detect_and_classify(self, frame: np.ndarray):
        """完整流水线: 检测人脸 → 分类表情。"""
        faces = detect_faces(frame)
        results = []
        for face_rect in faces:
            face_crop = crop_face(frame, face_rect)
            if face_crop.size == 0:
                continue
            emotion = self.classify(face_crop)
            if emotion["confidence"] >= self.conf_threshold:
                results.append({
                    "face": face_rect,
                    "emotion": emotion,
                })
        return results


def main():
    parser = argparse.ArgumentParser(description="CPU 表情识别推理")
    parser.add_argument("--model", type=str, default=None, help="ONNX 模型路径")
    parser.add_argument("--image", type=str, default=None, help="输入图像")
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()

    detector = CPUEmotion(args.model)

    if args.benchmark:
        benchmark(detector)
    elif args.image:
        import cv2
        frame = cv2.imread(args.image)
        if frame is None:
            raise SystemExit(f"[错误] 无法读取图像: {args.image}")
        results = detector.detect_and_classify(frame)
        print(f"\n  图像: {args.image}")
        print(f"  检测到 {len(results)} 张人脸")
        for r in results:
            e = r["emotion"]
            print(f"    {e['label_zh']} ({e['label']}) conf={e['confidence']:.3f}")
    else:
        parser.error("请指定 --image 或 --benchmark")


if __name__ == "__main__":
    main()
