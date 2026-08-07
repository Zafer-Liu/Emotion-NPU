"""
Intel NPU 表情识别推理 (OpenVINO)
==================================
在 Intel NPU / CPU 上运行 YOLOv8s-cls 表情分类。
自动检测人脸并对人脸区域进行表情分类。

使用方式:
    python inference/infer_intel_npu.py --image test.jpg
    python inference/infer_intel_npu.py --image test.jpg --device NPU
    python inference/infer_intel_npu.py --benchmark
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

from config import emotion_model_config, intel_npu_config, ONNX_DIR, INTEL_NPU_DIR
from utils.vision import preprocess_cls, detect_faces, crop_face


def load_class_names():
    """加载类名。"""
    cn_path = ONNX_DIR / "class_names.json"
    if cn_path.exists():
        data = json.loads(cn_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data.get("class_names", list(emotion_model_config.class_names))
        return data
    return list(emotion_model_config.class_names)


class IntelNPUEmotion:
    """OpenVINO 表情分类推理器。"""

    def __init__(self, model_path: str = None, device: str = None):
        import openvino as ov

        self.model_path = model_path or self._find_model()
        self.device = (device or intel_npu_config.device).upper()
        self.imgsz = emotion_model_config.imgsz
        self.conf_threshold = emotion_model_config.conf_threshold
        self.class_names = load_class_names()
        self.class_names_zh = list(emotion_model_config.class_names_zh)

        core = ov.Core()
        print(f"[Intel] 加载模型: {self.model_path}")
        model = core.read_model(self.model_path)

        # 尝试目标设备, 失败回退 CPU
        self.compiled = None
        for dev in [self.device, "CPU"]:
            try:
                self.compiled = core.compile_model(
                    model, dev,
                    {"PERFORMANCE_HINT": intel_npu_config.performance_hint},
                )
                self.device = dev
                break
            except Exception as e:
                print(f"[Intel] 设备 {dev} 不可用: {e}")
        if self.compiled is None:
            raise RuntimeError("无可用 OpenVINO 设备")

        self.output_port = self.compiled.outputs[0]
        print(f"[Intel] 就绪, 设备: {self.device}")

    def _find_model(self):
        """查找可用模型。"""
        for p in [Path(INTEL_NPU_DIR) / "emotion.xml",
                  Path(ONNX_DIR) / "emotion.onnx"]:
            if p.exists():
                return str(p)
        return str(Path(ONNX_DIR) / "emotion.onnx")

    def classify(self, face_img: np.ndarray):
        """
        对单张人脸图像进行表情分类。
        返回: {"label": str, "label_zh": str, "confidence": float, "probs": dict}
        """
        blob = preprocess_cls(face_img, self.imgsz)
        result = self.compiled(blob)[self.output_port]

        # softmax (if not already applied)
        probs = result[0]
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
        """
        完整流水线: 检测人脸 → 分类表情。
        返回: [{"face": (x,y,w,h), "emotion": {...}}, ...]
        """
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


def benchmark(detector, n_runs: int = 50):
    """分类性能基准。"""
    dummy = (np.random.rand(224, 224, 3) * 255).astype(np.uint8)
    for _ in range(5):
        detector.classify(dummy)
    times = []
    for _ in range(n_runs):
        t0 = time.time()
        detector.classify(dummy)
        times.append((time.time() - t0) * 1000)
    times = np.array(times)
    print(f"\n[基准测试] 设备 {detector.device}, {n_runs} 次")
    print(f"  平均: {times.mean():.1f} ms")
    print(f"  P50:  {np.percentile(times, 50):.1f} ms")
    print(f"  吞吐: {1000 / times.mean():.1f} FPS")


def main():
    parser = argparse.ArgumentParser(description="Intel NPU 表情识别推理")
    parser.add_argument("--model", type=str, default=None, help="模型路径")
    parser.add_argument("--image", type=str, default=None, help="输入图像")
    parser.add_argument("--device", type=str, default=None, help="NPU/CPU/GPU")
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()

    detector = IntelNPUEmotion(args.model, args.device)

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
