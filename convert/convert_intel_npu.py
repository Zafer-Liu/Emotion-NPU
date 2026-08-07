"""
Intel NPU 转换与量化脚本 (YOLOv8-cls 表情分类)
==============================================
将 ONNX 格式的 YOLOv8-cls 表情分类模型转换为 OpenVINO IR (.xml + .bin),
并使用 NNCF 做 INT8 量化, 部署到 Intel NPU。

环境要求:
    pip install openvino nncf opencv-python

使用方式:
    # 从 ONNX 转换并量化
    python convert/convert_intel_npu.py --onnx models/onnx/emotion.onnx

    # 不量化, 仅转 IR
    python convert/convert_intel_npu.py --onnx models/onnx/emotion.onnx --no-quantize

    # 查看可用设备 / 基准测试
    python convert/convert_intel_npu.py --list-devices
    python convert/convert_intel_npu.py --onnx models/onnx/emotion.onnx --benchmark
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

from config import intel_npu_config, onnx_config, INTEL_NPU_DIR, DATA_DIR
from utils.vision import preprocess_cls


# ============================================================
# 设备查询
# ============================================================

def list_available_devices():
    """列出 OpenVINO 可用的计算设备"""
    from openvino.runtime import Core

    core = Core()
    devices = core.available_devices
    print("[设备] OpenVINO 可用设备:")
    for dev in devices:
        print(f"  - {dev}")
        try:
            print(f"    名称: {core.get_property(dev, 'FULL_DEVICE_NAME')}")
        except Exception:
            pass
    return devices


# ============================================================
# ONNX -> OpenVINO IR
# ============================================================

def convert_onnx_to_ir(onnx_path: str, output_dir: str, model_name: str = "emotion"):
    """将 YOLOv8-cls ONNX 转换为 OpenVINO IR。"""
    import openvino as ov

    onnx_path = Path(onnx_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not onnx_path.exists():
        raise SystemExit(f"[错误] 未找到 ONNX: {onnx_path}")

    print(f"\n[转换] {onnx_path.name} -> OpenVINO IR")
    t0 = time.time()

    ov_model = ov.convert_model(str(onnx_path))
    ir_xml = output_dir / f"{model_name}.xml"
    ov.save_model(ov_model, str(ir_xml))

    elapsed = time.time() - t0
    size_mb = ir_xml.stat().st_size / 1024 / 1024
    bin_path = ir_xml.with_suffix(".bin")
    bin_mb = bin_path.stat().st_size / 1024 / 1024 if bin_path.exists() else 0
    print(f"  完成 ({elapsed:.1f}s) - XML: {size_mb:.2f}MB, BIN: {bin_mb:.1f}MB")
    print(f"  IR: {ir_xml}")
    return ir_xml


# ============================================================
# INT8 量化 (NNCF)
# ============================================================

def quantize_with_nncf(ir_xml: str, output_dir: str, n_samples: int = 100):
    """用 NNCF 对 IR 做 INT8 量化。YOLOv8-cls 用随机数据校准即可。"""
    import nncf
    import openvino as ov

    ir_xml = Path(ir_xml)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    core = ov.Core()
    model = core.read_model(str(ir_xml))
    input_name = model.inputs[0].get_any_name()

    # 分类模型输入: [1, 3, 224, 224]
    rand = [np.random.randn(1, 3, 224, 224).astype(np.float32)
            for _ in range(n_samples)]
    calibration_dataset = nncf.Dataset(rand, lambda x: {input_name: x})

    print(f"\n[量化] INT8 量化 {ir_xml.name} ...")
    try:
        quantized = nncf.quantize(model, calibration_dataset,
                                  preset=nncf.QuantizationPreset.MIXED)
        quant_xml = output_dir / ir_xml.name
        ov.save_model(quantized, str(quant_xml))
        print(f"  量化完成: {quant_xml}")
        return quant_xml
    except Exception as e:
        print(f"  [警告] 量化失败, 使用未量化模型: {e}")
        return ir_xml


# ============================================================
# 基准测试
# ============================================================

def benchmark(ir_xml: str, imgsz: int, device: str, n_runs: int = 50):
    import openvino as ov

    core = ov.Core()
    compiled = None
    for dev in [device, "CPU"]:
        try:
            compiled = core.compile_model(str(ir_xml), dev,
                {"PERFORMANCE_HINT": "LATENCY"})
            print(f"[基准测试] 设备: {dev}")
            break
        except Exception as e:
            print(f"  {dev} 不可用: {e}")
    if compiled is None:
        print("[错误] 无可用设备")
        return

    dummy = np.random.randn(1, 3, imgsz, imgsz).astype(np.float32)
    for _ in range(5):
        compiled(dummy)

    times = []
    for _ in range(n_runs):
        t0 = time.time()
        compiled(dummy)
        times.append((time.time() - t0) * 1000)

    times = np.array(times)
    print(f"\n  推理延迟 ({n_runs} 次):")
    print(f"    平均: {times.mean():.1f} ms")
    print(f"    P50:  {np.percentile(times, 50):.1f} ms")
    print(f"    P99:  {np.percentile(times, 99):.1f} ms")
    print(f"    吞吐: {1000 / times.mean():.1f} FPS")


# ============================================================
# 主入口
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="YOLOv8-cls -> Intel NPU (OpenVINO)")
    parser.add_argument("--onnx", type=str, default=None, help="ONNX 模型路径")
    parser.add_argument("--output", type=str, default=str(INTEL_NPU_DIR), help="输出目录")
    parser.add_argument("--imgsz", type=int, default=onnx_config.imgsz)
    parser.add_argument("--no-quantize", action="store_true", help="跳过量化")
    parser.add_argument("--n-samples", type=int, default=100, help="量化校准样本数")
    parser.add_argument("--device", type=str, default=intel_npu_config.device,
                        help="基准测试设备 (NPU/CPU/GPU)")
    parser.add_argument("--benchmark", action="store_true", help="运行基准测试")
    parser.add_argument("--list-devices", action="store_true", help="列出可用设备")
    args = parser.parse_args()

    if args.list_devices:
        list_available_devices()
        return

    if not args.onnx:
        parser.error("请指定 --onnx (例如 --onnx models/onnx/emotion.onnx)")

    ir_xml = convert_onnx_to_ir(args.onnx, args.output)

    final_model = ir_xml
    if not args.no_quantize and intel_npu_config.quantize:
        quant_dir = Path(args.output) / "quantized"
        final_model = quantize_with_nncf(ir_xml, str(quant_dir), args.n_samples)

    if args.benchmark:
        benchmark(str(final_model), args.imgsz, args.device)

    print(f"\n[完成] Intel NPU 模型已生成: {args.output}")
    print(f"  推理命令:")
    print(f"    python inference/infer_intel_npu.py --image your.jpg --device NPU")


if __name__ == "__main__":
    main()
