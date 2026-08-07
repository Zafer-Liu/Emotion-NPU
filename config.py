"""
NPU 表情识别项目 - 全局配置
================================
YOLOv8s-cls 表情分类模型，支持 Intel NPU / CPU 推理。
7 类表情: angry, disgust, fear, happy, neutral, sad, surprise

设计对齐手势识别项目 (Gesture-NPU), 形成 NPU 作品集。
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional


# ============================================================
# 路径配置
# ============================================================
PROJECT_ROOT = Path(__file__).parent.resolve()
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"
ONNX_DIR = MODEL_DIR / "onnx"
INTEL_NPU_DIR = MODEL_DIR / "intel_npu"
LOG_DIR = PROJECT_ROOT / "logs"
CACHE_DIR = PROJECT_ROOT / ".cache"

# 微调模型输出目录
EMOTION_MODEL_DIR = MODEL_DIR / "emotion-yolov8"

for d in [DATA_DIR, MODEL_DIR, ONNX_DIR, INTEL_NPU_DIR, LOG_DIR, CACHE_DIR]:
    d.mkdir(parents=True, exist_ok=True)


# ============================================================
# 模型配置
# ============================================================
@dataclass
class EmotionModelConfig:
    """表情分类模型配置 (YOLOv8s-cls)"""

    # 预训练权重
    pretrained_weights: str = "yolov8s-cls.pt"

    # 微调后模型保存目录
    output_dir: str = str(EMOTION_MODEL_DIR)

    # 输入图像尺寸 (YOLOv8-cls 默认 224)
    imgsz: int = 224

    # 类别数
    num_classes: int = 7

    # 分类置信度阈值 (低于此值不显示结果)
    # 已使用 FER2013 真实数据微调 (top1_acc=0.699), 恢复正常阈值
    conf_threshold: float = 0.3

    # 类别名称
    class_names: tuple = (
        "angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"
    )
    class_names_zh: tuple = (
        "愤怒", "厌恶", "恐惧", "高兴", "中性", "悲伤", "惊讶"
    )


# ============================================================
# 数据配置
# ============================================================
@dataclass
class DataConfig:
    """FER2013 数据集配置"""

    # ImageFolder 格式数据目录 (prepare_data.py 生成)
    image_folder_dir: str = str(DATA_DIR / "fer2013_folder")

    # 图像尺寸
    imgsz: int = 224


# ============================================================
# 训练配置
# ============================================================
@dataclass
class TrainConfig:
    """微调训练超参数 (Ultralytics)"""

    output_dir: str = str(EMOTION_MODEL_DIR)

    # 训练轮数
    epochs: int = 50

    # 批次大小 (-1 = Ultralytics 自动选择)
    batch_size: int = -1

    # 学习率
    lr0: float = 0.01
    lrf: float = 0.01

    # 优化器
    optimizer: str = "auto"

    # 输入尺寸
    imgsz: int = 224

    # 早停
    patience: int = 20

    # 混合精度
    amp: bool = True

    # 数据加载
    workers: int = 8

    # 断点续训
    resume: bool = False


# ============================================================
# ONNX 导出配置
# ============================================================
@dataclass
class ONNXConfig:
    """ONNX 导出配置"""

    model_path: Optional[str] = None  # None → EMOTION_MODEL_DIR/weights/best.pt

    output_dir: str = str(ONNX_DIR)

    imgsz: int = 224

    opset_version: int = 12

    # NPU 静态 shape
    dynamic: bool = False

    simplify: bool = True


# ============================================================
# Intel NPU 配置 (OpenVINO)
# ============================================================
@dataclass
class IntelNPUConfig:
    """Intel NPU (OpenVINO) 部署配置"""

    output_dir: str = str(INTEL_NPU_DIR)
    onnx_model_dir: str = str(ONNX_DIR)
    device: str = "NPU"
    performance_hint: str = "LATENCY"

    # INT8 量化
    quantize: bool = True


# ============================================================
# 全局配置实例
# ============================================================
emotion_model_config = EmotionModelConfig()
data_config = DataConfig()
train_config = TrainConfig()
onnx_config = ONNXConfig()
intel_npu_config = IntelNPUConfig()
