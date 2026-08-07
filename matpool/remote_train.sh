#!/bin/bash
# ============================================================
# 矩池云远程训练启动脚本 (表情识别 YOLOv8-cls)
# ============================================================
# 使用方式:
#   bash matpool/remote_train.sh [选项]
#
# 选项:
#   --epochs N         训练轮数 (默认 50)
#   --batch-size N     批次大小 (默认 -1 自动)
#   --imgsz N          输入尺寸 (默认 224)
#   --weights W        预训练权重 (默认 yolov8s-cls.pt)
#   --prepare-data     训练前准备数据 (FER2013 下载+转换)
#   --export-onnx      训练后自动导出 ONNX
# ============================================================

set -e

# ---------- 默认参数 ----------
EPOCHS=50
BATCH_SIZE="-1"
IMGSZ=224
WEIGHTS="yolov8s-cls.pt"
DEVICE=""
PREPARE_DATA=false
EXPORT_ONNX=false
LR0=""
NO_AMP=false

# HuggingFace 镜像
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

# ---------- 解析参数 ----------
while [[ $# -gt 0 ]]; do
    case $1 in
        --epochs) EPOCHS="$2"; shift 2 ;;
        --batch-size) BATCH_SIZE="$2"; shift 2 ;;
        --imgsz) IMGSZ="$2"; shift 2 ;;
        --weights) WEIGHTS="$2"; shift 2 ;;
        --device) DEVICE="$2"; shift 2 ;;
        --prepare-data) PREPARE_DATA=true; shift ;;
        --export-onnx) EXPORT_ONNX=true; shift ;;
        --lr0) LR0="$2"; shift 2 ;;
        --no-amp) NO_AMP=true; shift ;;
        --help)
            echo "用法: bash matpool/remote_train.sh [选项]"
            echo "  --epochs N         训练轮数 (默认 50)"
            echo "  --batch-size N     批次大小 (默认 -1 自动)"
            echo "  --weights W        预训练权重"
            echo "  --prepare-data     训练前准备数据"
            echo "  --export-onnx      训练后导出 ONNX"
            exit 0
            ;;
        *) echo "未知参数: $1"; exit 1 ;;
    esac
done

# ---------- 定位项目目录 ----------
PROJECT_DIR=$(dirname $(dirname $(readlink -f "$0")))
cd "$PROJECT_DIR"
echo "项目目录: $PROJECT_DIR"

# ---------- GPU 信息 ----------
echo ""
echo "============================================================"
echo "  GPU 信息"
echo "============================================================"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# ---------- 设备选择 ----------
if [ -z "$DEVICE" ]; then
    NGPU=$(nvidia-smi -L 2>/dev/null | wc -l)
    if [ "$NGPU" -gt 1 ]; then
        DEVICE=$(seq -s, 0 $((NGPU - 1)))
    else
        DEVICE=0
    fi
fi

# 多卡 DDP
if echo "$DEVICE" | grep -q ","; then
    NGPU_USED=$(echo "$DEVICE" | tr ',' '\n' | grep -c .)
    if [ "$BATCH_SIZE" = "-1" ] || [ "$BATCH_SIZE" = "0" ]; then
        BATCH_SIZE=$((64 * NGPU_USED))
        echo "  [多卡] $NGPU_USED 卡 DDP, batch=$BATCH_SIZE"
    fi
fi

# ---------- 准备数据 ----------
if [ "$PREPARE_DATA" = true ]; then
    echo ""
    echo "============================================================"
    echo "  准备数据 (FER2013 → ImageFolder)"
    echo "============================================================"
    python prepare_data.py
fi

# ---------- 检查数据 ----------
DATA_DIR="data/fer2013_folder"
if [ ! -d "$DATA_DIR/train" ]; then
    echo "[错误] 训练数据不存在: $DATA_DIR/train"
    echo "  请添加 --prepare-data 参数"
    exit 1
fi

# ---------- 开始训练 ----------
echo ""
echo "============================================================"
echo "  开始训练 (YOLOv8-cls 表情分类)"
echo "============================================================"
echo "  预训练权重: $WEIGHTS"
echo "  训练轮数:   $EPOCHS"
echo "  批次大小:   $BATCH_SIZE"
echo "  输入尺寸:   $IMGSZ"
echo "  设备:       $DEVICE"
echo ""

TRAIN_CMD="python train.py \
    --data $DATA_DIR \
    --weights $WEIGHTS \
    --epochs $EPOCHS \
    --batch-size $BATCH_SIZE \
    --imgsz $IMGSZ \
    --device $DEVICE \
    --output models/emotion-yolov8"

[ -n "$LR0" ] && TRAIN_CMD="$TRAIN_CMD --lr0 $LR0"
[ "$NO_AMP" = true ] && TRAIN_CMD="$TRAIN_CMD --no-amp"

echo "  执行: $TRAIN_CMD"
echo ""

TRAIN_START=$(date +%s)
$TRAIN_CMD
TRAIN_END=$(date +%s)
TRAIN_DURATION=$((TRAIN_END - TRAIN_START))
HOURS=$((TRAIN_DURATION / 3600))
MINS=$(((TRAIN_DURATION % 3600) / 60))
echo ""
echo "  训练耗时: ${HOURS}h ${MINS}m"

# ---------- 验证模型 ----------
BEST_PT="models/emotion-yolov8/weights/best.pt"
if [ -f "$BEST_PT" ]; then
    echo "  最优权重: $BEST_PT"
    ls -lh models/emotion-yolov8/weights/*.pt
else
    echo "  [错误] 未找到 $BEST_PT"
    exit 1
fi

# ---------- 导出 ONNX ----------
if [ "$EXPORT_ONNX" = true ]; then
    echo ""
    echo "============================================================"
    echo "  导出 ONNX"
    echo "============================================================"
    python export_onnx.py --model "$BEST_PT" --verify || echo "  [警告] ONNX 导出失败"
fi

# ---------- 打包模型 ----------
echo ""
echo "============================================================"
echo "  打包模型"
echo "============================================================"

MODEL_ARCHIVE="/mnt/emotion-yolov8.tar.gz"
tar -czf "$MODEL_ARCHIVE" -C "$PROJECT_DIR" models/emotion-yolov8
echo "  模型包: $MODEL_ARCHIVE ($(du -sh $MODEL_ARCHIVE | cut -f1))"

if [ "$EXPORT_ONNX" = true ] && [ -d "models/onnx" ]; then
    ONNX_ARCHIVE="/mnt/emotion-onnx.tar.gz"
    tar -czf "$ONNX_ARCHIVE" -C "$PROJECT_DIR" models/onnx
    echo "  ONNX包: $ONNX_ARCHIVE ($(du -sh $ONNX_ARCHIVE | cut -f1))"
fi

# ---------- 完成 ----------
echo ""
echo "============================================================"
echo "  训练完成!"
echo "============================================================"
echo ""
echo "  模型位置: $PROJECT_DIR/$BEST_PT"
echo "  打包文件: $MODEL_ARCHIVE"
echo ""
echo "  下载: scp -P <端口> root@<地址>:$MODEL_ARCHIVE ./"
echo ""
