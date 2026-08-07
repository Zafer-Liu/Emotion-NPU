# Emotion-NPU

基于 YOLOv8s-cls 的实时人脸表情识别系统，支持 Intel NPU 加速。

## 概述

- **模型**: YOLOv8s-cls (5.08M 参数, 12.5 GFLOPs)
- **数据集**: FER2013 (28,709 train / 3,589 val)
- **类别**: 7 类表情 — angry, disgust, fear, happy, neutral, sad, surprise
- **精度**: top1_acc = 0.699
- **输入**: 224×224 RGB
- **推理设备**: Intel NPU (OpenVINO) / CPU (ONNXRuntime)

## 项目结构

```
Emotion-NPU/
├── config.py              # 全局配置
├── prepare_data.py        # FER2013 数据准备
├── train.py               # YOLOv8s-cls 微调训练
├── export_onnx.py         # ONNX 导出
├── start.bat              # 一键启动
├── convert/
│   └── convert_intel_npu.py  # ONNX → OpenVINO IR + INT8 量化
├── inference/
│   ├── infer_cpu.py       # CPU 推理 (ONNXRuntime)
│   └── infer_intel_npu.py # NPU 推理 (OpenVINO)
├── utils/
│   └── vision.py          # YuNet 人脸检测 + 图像预处理
├── webapp/
│   ├── app.py             # Flask 实时表情识别服务
│   └── index.html         # 摄像头前端页面 (NPU 自动检测)
├── models/
│   ├── emotion.pt         # PyTorch 权重 (9.8 MB)
│   ├── onnx/
│   │   └── emotion.onnx   # ONNX 模型 (19.4 MB)
│   └── intel_npu/
│       ├── emotion.xml    # OpenVINO IR (118 KB)
│       └── emotion.bin    # IR 权重 (9.7 MB)
└── matpool/               # 云端训练脚本
```

## 快速开始

### ⚡ 一键启动 (推荐)

```bash
# Windows: 双击运行
start.bat

# 或手动启动
python webapp/app.py --device NPU --port 5002 --preload
```

浏览器自动打开 http://127.0.0.1:5002，页面会**自动检测 NPU 设备**并优先使用 Intel NPU。
若未检测到 NPU，自动回退 ONNXRuntime CPU。

### 安装依赖

```bash
pip install onnxruntime opencv-python flask numpy
# Intel NPU IR 转换 (可选):
pip install openvino nncf
```

### 生成 Intel NPU IR 模型

IR 模型已预生成在 `models/intel_npu/` (emotion.xml + emotion.bin, 9.7MB)。
如需重新生成:

```bash
python convert/convert_intel_npu.py --onnx models/onnx/emotion.onnx
# INT8 量化 (需要 nncf):
python convert/convert_intel_npu.py --onnx models/onnx/emotion.onnx --quantize
```

跳过量化 (遇到 NNCF 编码问题时):

```bash
python convert/convert_intel_npu.py --onnx models/onnx/emotion.onnx --no-quantize
```

### 命令行推理

```bash
python inference/infer_cpu.py --image test.jpg
python inference/infer_intel_npu.py --image test.jpg --device NPU
```

## 训练

训练在矩池云 (4×A100-40GB) 上完成:

```bash
# 云端
python train.py --data data/fer2013_folder --epochs 30 --imgsz 224 --no-amp
```

## NPU 支持

| 设备 | 支持 | 说明 |
|------|------|------|
| CPU | ✅ | ONNXRuntime, 23ms/帧 |
| NPU | ✅ | OpenVINO 编译 ONNX, 5ms/帧 |
| GPU | ✅ | OpenVINO GPU |

## 技术细节

- 人脸检测: OpenCV 5.0 YuNet (`cv2.FaceDetectorYN_create`)
- 表情分类: YOLOv8s-cls ONNX, 输入 224×224, 输出 7 类概率
- 置信度阈值: 0.3 (微调后恢复)
