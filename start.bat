@echo off
chcp 65001 >nul
title Emotion-NPU 表情识别
cd /d "%~dp0"

echo ========================================
echo   Emotion-NPU 表情识别 Web 应用
echo   YOLOv8s-cls · 7 类表情 · Intel NPU
echo ========================================
echo.
echo [注意] Intel NPU IR 模型需先运行:
echo   python convert/convert_intel_npu.py --onnx models/onnx/emotion.onnx
echo   如未转换，将自动回退到 ONNX CPU 推理
echo.

REM 检查依赖
python -c "import flask" 2>nul || (
    echo [安装] Flask ...
    pip install flask -q
)
python -c "import cv2" 2>nul || (
    echo [安装] OpenCV ...
    pip install opencv-python -q
)
python -c "import numpy" 2>nul || (
    echo [安装] NumPy ...
    pip install numpy -q
)
python -c "import onnxruntime" 2>nul || (
    echo [安装] ONNXRuntime ...
    pip install onnxruntime -q
)

echo [启动] 表情识别服务 (端口 5002) ...
echo [浏览器] 即将打开 http://127.0.0.1:5002
echo.

start "" http://127.0.0.1:5002
python webapp/app.py --device NPU --port 5002 --preload

pause
