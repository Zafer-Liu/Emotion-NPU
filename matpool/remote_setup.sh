#!/bin/bash
# ============================================================
# 矩池云远程环境配置脚本 (表情识别 YOLOv8-cls)
# ============================================================
# 使用方式:
#   bash /mnt/npu-emotion/matpool/remote_setup.sh
# ============================================================

set -e

echo "============================================================"
echo "  矩池云 NPU-Emotion 远程环境配置"
echo "============================================================"

# ---------- 环境检查 ----------
echo ""
echo "[1/5] 检查 GPU 环境..."
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || {
    echo "[错误] 未检测到 GPU!"
    exit 1
}

PYTHON_VERSION=$(python --version 2>&1)
echo "  Python: $PYTHON_VERSION"

python -c "import torch; print(f'  PyTorch: {torch.__version__}'); print(f'  CUDA available: {torch.cuda.is_available()}')" 2>/dev/null || {
    echo "  [警告] PyTorch 未安装"
}

# ---------- 设置项目目录 ----------
echo ""
echo "[2/5] 设置项目目录..."

MATPOOL_MNT="/mnt"
PROJECT_NAME="npu-emotion"
PROJECT_DIR="${MATPOOL_MNT}/${PROJECT_NAME}"

if [ ! -d "$PROJECT_DIR" ]; then
    ZIP_FILE="${MATPOOL_MNT}/npu-emotion.zip"
    if [ -f "$ZIP_FILE" ]; then
        echo "  解压项目: $ZIP_FILE"
        cd "$MATPOOL_MNT"
        unzip -o "$ZIP_FILE" -d "$MATPOOL_MNT"
    else
        echo "  [错误] 未找到项目: $ZIP_FILE"
        exit 1
    fi
fi

cd "$PROJECT_DIR"
echo "  项目目录: $PROJECT_DIR"

# ---------- 安装依赖 ----------
echo ""
echo "[3/5] 安装 Python 依赖..."

pip install --upgrade pip -q

# HuggingFace 镜像
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
if ! grep -q "HF_ENDPOINT" ~/.bashrc 2>/dev/null; then
    echo 'export HF_ENDPOINT="https://hf-mirror.com"' >> ~/.bashrc
fi

pip install -q \
    "ultralytics>=8.1.0" \
    "datasets>=2.16.0" \
    "pillow>=10.0.0" \
    "opencv-python-headless>=4.8.0" \
    "pyyaml>=6.0" \
    "onnx>=1.15.0" \
    "onnxruntime>=1.17.0" \
    "onnxslim>=0.1.0" \
    "hf_transfer>=0.1.0"

echo "  依赖安装完成"

# ---------- 检查磁盘空间 ----------
echo ""
echo "[4/5] 检查磁盘空间..."
df -h /mnt 2>/dev/null | tail -1
echo "  FER2013 数据集较小 (~100MB), 空间充足"

# ---------- 验证安装 ----------
echo ""
echo "[5/5] 验证安装..."

python -c "
import torch
import ultralytics
import datasets

print(f'  PyTorch: {torch.__version__}')
print(f'  Ultralytics: {ultralytics.__version__}')
print(f'  Datasets: {datasets.__version__}')
print(f'  CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'  GPU: {torch.cuda.get_device_name(0)}')
"

echo ""
echo "============================================================"
echo "  环境配置完成!"
echo "============================================================"
echo ""
echo "  下一步:"
echo "    cd $PROJECT_DIR"
echo "    bash matpool/remote_train.sh --prepare-data --export-onnx"
echo ""
