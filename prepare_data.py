"""
FER2013 数据准备 (HuggingFace -> ImageFolder)
=============================================
从 HuggingFace 下载 FER2013 数据集，转换为 Ultralytics 分类格式
(ImageFolder: train/类名/图片.jpg)。

原始 FER2013 为 48×48 灰度图，转换时:
  1. 灰度 → RGB (复制 3 通道)
  2. 按 7 类建子目录

使用方式:
    python prepare_data.py
    python prepare_data.py --max-samples 5000
"""

import argparse
from pathlib import Path

from config import data_config, emotion_model_config, DATA_DIR


def prepare_fer2013(
    output_dir: str,
    max_samples: int = None,
):
    """下载 FER2013 并转为 ImageFolder 格式。"""
    from datasets import load_dataset
    from PIL import Image
    import numpy as np

    output_dir = Path(output_dir)
    class_names = emotion_model_config.class_names

    print("=" * 60)
    print("  FER2013 数据准备")
    print("=" * 60)
    print(f"  数据集: {data_config.hf_repo}")
    print(f"  输出目录: {output_dir}")
    print(f"  类别数: {len(class_names)}")
    if max_samples:
        print(f"  每类最大样本: {max_samples}")
    print()

    # 检查是否已准备完成
    train_dir = output_dir / "train"
    if train_dir.exists() and len(list(train_dir.iterdir())) == len(class_names):
        # 检查是否已有足够图片
        total = sum(len(list((train_dir / c).glob("*.jpg"))) for c in class_names if (train_dir / c).exists())
        if total > 100:
            print(f"  [跳过] 数据已存在 ({total} 张训练图), 跳过准备")
            return str(output_dir)

    # 下载数据集
    print("[1/3] 下载 FER2013 数据集...")
    try:
        ds = load_dataset(data_config.hf_repo, cache_dir=str(DATA_DIR / ".hf_cache"))
    except Exception as e:
        print(f"  [错误] 下载失败: {e}")
        print(f"  尝试使用 HF 镜像: export HF_ENDPOINT=https://hf-mirror.com")
        raise

    print(f"  训练集: {len(ds['train'])} 样本")
    print(f"  测试集: {len(ds['test'])} 样本")

    # 创建目录
    print("\n[2/3] 创建 ImageFolder 目录...")
    for split in ["train", "val"]:
        for cls_name in class_names:
            (output_dir / split / cls_name).mkdir(parents=True, exist_ok=True)

    # 转换数据
    print("\n[3/3] 转换图像...")

    def process_split(split_data, split_name: str, max_per_class: int = None):
        """处理一个数据集分片。"""
        class_counts = {i: 0 for i in range(len(class_names))}
        saved = 0

        for idx, sample in enumerate(split_data):
            label = sample["label"]
            
            if max_per_class and class_counts[label] >= max_per_class:
                continue

            # FER2013 的 'pixels' 字段是空格分隔的像素值字符串
            # 或者直接是 PIL Image (取决于 datasets 版本)
            if "pixels" in sample and isinstance(sample["pixels"], str):
                pixels = np.array([int(p) for p in sample["pixels"].split()], dtype=np.uint8)
                pixels = pixels.reshape(48, 48)
                img = Image.fromarray(pixels, mode="L")
            elif "image" in sample:
                img = sample["image"]
                if img.mode != "L":
                    img = img.convert("L")
            else:
                # 尝试直接作为 pixel array
                pixels = np.array(sample["pixels"], dtype=np.uint8).reshape(48, 48)
                img = Image.fromarray(pixels, mode="L")

            # 灰度 → RGB
            img_rgb = img.convert("RGB")

            # 保存
            cls_name = class_names[label]
            save_path = output_dir / split_name / cls_name / f"{split_name}_{idx:06d}.jpg"
            img_rgb.save(save_path, quality=95)

            class_counts[label] += 1
            saved += 1

            if saved % 1000 == 0:
                print(f"    {split_name}: {saved} 张已保存...")

        print(f"  {split_name}: 共 {saved} 张")
        for i, name in enumerate(class_names):
            print(f"    {name}: {class_counts[i]}")
        return saved

    # 训练集
    total_train = process_split(ds["train"], "train", max_per_class=max_samples)
    
    # 测试集作为验证集
    total_val = process_split(ds["test"], "val", max_per_class=max_samples)

    print(f"\n[完成] 数据准备完成!")
    print(f"  训练集: {total_train} 张")
    print(f"  验证集: {total_val} 张")
    print(f"  输出目录: {output_dir}")
    print(f"\n  下一步: python train.py --data {output_dir}")

    return str(output_dir)


def main():
    parser = argparse.ArgumentParser(description="FER2013 数据准备")
    parser.add_argument("--output", type=str, default=data_config.image_folder_dir,
                        help="ImageFolder 输出目录")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="每类最大样本数 (None=全部)")
    args = parser.parse_args()

    prepare_fer2013(
        output_dir=args.output,
        max_samples=args.max_samples,
    )


if __name__ == "__main__":
    main()
