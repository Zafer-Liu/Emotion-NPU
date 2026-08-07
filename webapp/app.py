"""
表情识别 Web 应用
================
基于 Flask 的实时摄像头表情检测服务。浏览器取帧 POST 到后端,
后端检测人脸并分类表情, 返回人脸框 + 表情类名 + 置信度。

启动方式:
    python webapp/app.py
    python webapp/app.py --device CPU --port 5002
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

from flask import Flask, request, jsonify, send_from_directory
from config import ONNX_DIR, INTEL_NPU_DIR

# 日志配置
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50MB 上传限制

_DETECTORS = {}


def get_detector(device: str):
    """按设备获取表情分类器。"""
    device = device.upper()
    if device in _DETECTORS:
        return _DETECTORS[device]

    if device in ("NPU", "GPU"):
        from inference.infer_intel_npu import IntelNPUEmotion
        print(f"[Web] 首次加载模型到设备: {device} ...")
        _DETECTORS[device] = IntelNPUEmotion(device=device)
    else:
        from inference.infer_cpu import CPUEmotion
        print("[Web] 首次加载模型到 CPU (onnxruntime) ...")
        _DETECTORS[device] = CPUEmotion()

    print(f"[Web] 设备 {device} 模型就绪")
    return _DETECTORS[device]


@app.route("/")
def index():
    return send_from_directory(str(Path(__file__).parent), "index.html")


@app.route("/api/devices")
def api_devices():
    """返回可用设备列表。"""
    devices = []
    try:
        import openvino as ov
        devices.extend(ov.Core().available_devices)
    except Exception:
        pass
    if "CPU" not in devices:
        devices.append("CPU")
    return jsonify({"devices": devices})


@app.route("/api/health")
def api_health():
    """健康检查端点，用于服务监控。"""
    return jsonify({"status": "ok", "service": "emotion-recognition"})


@app.route("/api/detect", methods=["POST"])
def api_detect():
    """
    接收单帧图片, 返回人脸表情识别结果。
    """
    if "frame" not in request.files:
        return jsonify({"error": "未收到帧图片"}), 400

    device = request.form.get("device", "NPU").upper()
    file = request.files["frame"]

    try:
        import cv2
        data = np.frombuffer(file.read(), np.uint8)
        frame = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if frame is None:
            return jsonify({"error": "无法解码图片"}), 400

        detector = get_detector(device)
        t0 = time.time()
        results = detector.detect_and_classify(frame)
        infer_ms = (time.time() - t0) * 1000

        faces = []
        for r in results:
            x, y, w, h = r["face"]
            e = r["emotion"]
            faces.append({
                "box": [int(x), int(y), int(x + w), int(y + h)],
                "label": e["label"],
                "label_zh": e["label_zh"],
                "confidence": round(e["confidence"], 3),
                "probs": {k: round(v, 3) for k, v in e["probs"].items()},
            })

        return jsonify({
            "faces": faces,
            "infer_ms": round(infer_ms, 1),
            "device": device,
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": f"检测失败: {e}"}), 500


def main():
    parser = argparse.ArgumentParser(description="表情识别 Web 应用")
    parser.add_argument("--device", type=str, default="NPU",
                        choices=["NPU", "CPU", "GPU"])
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5002)
    parser.add_argument("--preload", action="store_true",
                        help="启动时预加载模型")
    args = parser.parse_args()

    if args.preload:
        try:
            get_detector(args.device)
        except Exception as e:
            print(f"[Web] 预加载失败 ({args.device}): {e}")

    print(f"\n[Web] 表情识别服务: http://{args.host}:{args.port}")
    print(f"[Web] 默认设备: {args.device}\n")
    app.run(host=args.host, port=args.port, debug=False, threaded=False)


if __name__ == "__main__":
    main()
