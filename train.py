"""
表情分类训练 (Ultralytics YOLOv8-cls)
=====================================
在 GPU 上微调 YOLOv8-cls，使用 prepare_data.py 生成的 ImageFolder 数据。
训练结果 (best.pt) 拷贝到 models/emotion-yolov8/ 便于后续导出。

使用方式:
    python train.py --data data/fer2013_folder

    # 指定超参数
    python train.py --data data/fer2013_folder --epochs 50 --batch-size 64
"""

import argparse
import shutil
from pathlib import Path

from config import emotion_model_config, train_config, EMOTION_MODEL_DIR, data_config


def train(
    data_dir: str,
    weights: str,
    epochs: int,
    batch_size,
    imgsz: int,
    device,
    output_dir: str,
    lr0: float = None,
    amp: bool = None,
    cos_lr: bool = False,
):
    from ultralytics import YOLO

    if lr0 is None:
        lr0 = train_config.lr0
    if amp is None:
        amp = train_config.amp

    print("=" * 60)
    print("  表情分类训练 (YOLOv8-cls)")
    print("=" * 60)
    print(f"  预训练权重: {weights}")
    print(f"  数据目录:   {data_dir}")
    print(f"  训练轮数:   {epochs}")
    print(f"  批次大小:   {batch_size}")
    print(f"  输入尺寸:   {imgsz}")
    print(f"  学习率:     {lr0}")
    print(f"  AMP:        {amp}")
    print(f"  设备:       {device if device is not None else '自动'}")
    print()

    model = YOLO(weights)

    results = model.train(
        data=data_dir,
        epochs=epochs,
        batch=batch_size,
        imgsz=imgsz,
        device=device,
        optimizer=train_config.optimizer,
        lr0=lr0,
        lrf=train_config.lrf,
        cos_lr=cos_lr,
        patience=train_config.patience,
        amp=amp,
        workers=train_config.workers,
        project=str(Path(output_dir).parent),
        name=Path(output_dir).name,
        exist_ok=True,
        resume=train_config.resume,
    )

    # 拷贝 best.pt 到固定位置
    save_dir = Path(getattr(results, "save_dir", output_dir))
    best = save_dir / "weights" / "best.pt"
    if best.exists():
        target = Path(output_dir) / "weights"
        target.mkdir(parents=True, exist_ok=True)
        if best.resolve() != (target / "best.pt").resolve():
            shutil.copy2(best, target / "best.pt")
        print(f"\n[训练] 最优模型: {target / 'best.pt'}")
    else:
        print(f"\n[训练] 未找到 best.pt, 请检查: {save_dir}")

    return results


def main():
    parser = argparse.ArgumentParser(description="YOLOv8-cls 表情分类训练")
    parser.add_argument("--data", type=str, default=data_config.image_folder_dir,
                        help="ImageFolder 数据目录")
    parser.add_argument("--weights", type=str,
                        default=emotion_model_config.pretrained_weights,
                        help="预训练权重 (yolov8n-cls/s-cls.pt)")
    parser.add_argument("--epochs", type=int, default=train_config.epochs)
    parser.add_argument("--batch-size", type=int, default=train_config.batch_size,
                        help="批次大小 (-1 = 自动)")
    parser.add_argument("--imgsz", type=int, default=train_config.imgsz)
    parser.add_argument("--device", type=str, default=None,
                        help="cuda / cpu / 0,1 (默认自动)")
    parser.add_argument("--output", type=str, default=str(EMOTION_MODEL_DIR),
                        help="模型输出目录")
    parser.add_argument("--lr0", type=float, default=None)
    parser.add_argument("--amp", action="store_true", default=None)
    parser.add_argument("--no-amp", dest="amp", action="store_false")
    parser.add_argument("--cos-lr", action="store_true", default=False)
    args = parser.parse_args()

    # device 处理
    device = args.device
    if device is not None and device.isdigit():
        device = int(device)

    train(
        data_dir=args.data,
        weights=args.weights,
        epochs=args.epochs,
        batch_size=args.batch_size,
        imgsz=args.imgsz,
        device=device,
        output_dir=args.output,
        lr0=args.lr0,
        amp=args.amp,
        cos_lr=args.cos_lr,
    )


if __name__ == "__main__":
    main()
