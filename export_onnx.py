"""
ONNX 导出 (YOLOv8-cls -> ONNX)
===============================
将微调后的 YOLOv8-cls 表情分类模型导出为 ONNX 格式。
NPU 静态 shape: batch=1, imgsz=224。

导出后保存类名列表 (class_names.json), 供推理端加载。

使用方式:
    python export_onnx.py
    python export_onnx.py --model models/emotion-yolov8/weights/best.pt --verify
"""

import argparse
import json
import shutil
from pathlib import Path

from config import onnx_config, emotion_model_config, EMOTION_MODEL_DIR, ONNX_DIR


def _default_weights() -> str:
    return str(EMOTION_MODEL_DIR / "weights" / "best.pt")


def export(model_path: str, output_dir: str, imgsz: int, opset: int,
           dynamic: bool, simplify: bool) -> Path:
    from ultralytics import YOLO

    if not Path(model_path).exists():
        raise SystemExit(
            f"[错误] 未找到模型: {model_path}\n"
            f"  请先训练 (python train.py) 或用 --model 指定权重。"
        )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("  YOLOv8-cls -> ONNX 导出 (表情分类)")
    print("=" * 60)
    print(f"  模型:     {model_path}")
    print(f"  输出目录: {output_dir}")
    print(f"  输入尺寸: {imgsz}")
    print(f"  opset:    {opset}")
    print()

    model = YOLO(model_path)

    exported = model.export(
        format="onnx",
        imgsz=imgsz,
        opset=opset,
        dynamic=dynamic,
        simplify=simplify,
    )

    exported = Path(exported)
    target = output_dir / "emotion.onnx"
    if exported.resolve() != target.resolve():
        shutil.copy2(exported, target)
    print(f"\n[导出] ONNX 模型: {target}")

    # 保存类名列表
    names = getattr(model, "names", None)
    if names:
        if isinstance(names, dict):
            class_names = [names[i] for i in sorted(names)]
        else:
            class_names = list(names)
    else:
        class_names = emotion_model_config.class_names

    names_data = {
        "class_names": class_names,
        "class_names_zh": emotion_model_config.class_names_zh,
        "num_classes": len(class_names),
    }
    names_path = output_dir / "class_names.json"
    names_path.write_text(
        json.dumps(names_data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[导出] 类名列表 ({len(class_names)} 类): {names_path}")

    return target


def verify(onnx_path: str, imgsz: int):
    """用 onnxruntime 校验导出正确性。"""
    import numpy as np
    import onnxruntime as ort

    onnx_path = Path(onnx_path)
    if not onnx_path.exists():
        raise SystemExit(f"[错误] 未找到 ONNX: {onnx_path}")

    print(f"\n[校验] 加载 ONNX: {onnx_path}")
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    inp = sess.get_inputs()[0]
    print(f"  输入: name={inp.name}, shape={inp.shape}, type={inp.type}")

    dummy = np.random.randn(1, 3, imgsz, imgsz).astype(np.float32)
    outputs = sess.run(None, {inp.name: dummy})
    for i, out in enumerate(outputs):
        print(f"  输出[{i}]: shape={out.shape}, dtype={out.dtype}")
    
    # 分类模型输出: [1, num_classes]
    if outputs[0].shape[-1] == emotion_model_config.num_classes:
        print(f"  [OK] 输出维度 = {emotion_model_config.num_classes} 类")
    print("[校验] ONNX 可正常推理")


def main():
    parser = argparse.ArgumentParser(description="YOLOv8-cls 表情分类 ONNX 导出")
    parser.add_argument("--model", type=str, default=_default_weights(),
                        help="模型权重路径 (默认 best.pt)")
    parser.add_argument("--output", type=str, default=str(ONNX_DIR),
                        help="ONNX 输出目录")
    parser.add_argument("--imgsz", type=int, default=onnx_config.imgsz)
    parser.add_argument("--opset", type=int, default=onnx_config.opset_version)
    parser.add_argument("--dynamic", action="store_true", default=onnx_config.dynamic)
    parser.add_argument("--no-simplify", action="store_true")
    parser.add_argument("--verify", action="store_true",
                        help="导出后用 onnxruntime 校验")
    args = parser.parse_args()

    onnx_path = export(
        model_path=args.model,
        output_dir=args.output,
        imgsz=args.imgsz,
        opset=args.opset,
        dynamic=args.dynamic,
        simplify=not args.no_simplify,
    )

    if args.verify:
        verify(str(onnx_path), args.imgsz)

    print(f"\n[完成] 下一步:")
    print(f"  Intel NPU:  python convert/convert_intel_npu.py --onnx {args.output}")


if __name__ == "__main__":
    main()
