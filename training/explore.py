#!/usr/bin/env python3
"""
Explore the PPE dataset before training.
- Reads data.yaml for class names
- Counts images in train/valid/test
- Displays 9 random samples in a 3x3 grid
- Prints class distribution (labels per class)
"""
import os
import random
import yaml
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

# Paths relative to project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"
DATA_YAML = DATASET_DIR / "data.yaml"


def load_data_yaml():
    if not DATA_YAML.exists():
        raise FileNotFoundError(
            f"Dataset not found. Expected {DATA_YAML}\n"
            "Run: python training/download_dataset.py (with ROBOFLOW_API_KEY set)\n"
            "Or download manually: see dataset/README.md"
        )
    with open(DATA_YAML) as f:
        return yaml.safe_load(f)


def count_images(split: str) -> int:
    images_dir = DATASET_DIR / split / "images"
    if not images_dir.exists():
        return 0
    return len(list(images_dir.glob("*.*")))


def get_class_distribution(split: str, names: list) -> dict:
    labels_dir = DATASET_DIR / split / "labels"
    if not labels_dir.exists():
        return {n: 0 for n in names}
    counts = {name: 0 for name in names}
    for txt_path in labels_dir.glob("*.txt"):
        with open(txt_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                # YOLO format: class_id x_center y_center width height (normalized)
                parts = line.split()
                if len(parts) >= 5:
                    cls_id = int(parts[0])
                    if 0 <= cls_id < len(names):
                        counts[names[cls_id]] += 1
    return counts


def collect_image_paths(split: str, max_per_split: int = 3) -> list:
    images_dir = DATASET_DIR / split / "images"
    if not images_dir.exists():
        return []
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    paths = [p for p in images_dir.iterdir() if p.suffix.lower() in exts]
    return list(random.sample(paths, min(max_per_split, len(paths))))


def main():
    data = load_data_yaml()
    names = data.get("names", data.get("nc", []))
    if isinstance(names, dict):
        names = [names[i] for i in sorted(names.keys())]
    elif isinstance(names, list):
        pass
    else:
        names = [f"class_{i}" for i in range(data.get("nc", 0))]

    print("=" * 50)
    print("PPE Dataset summary")
    print("=" * 50)
    print("Class names:", names)
    print()

    for split in ("train", "valid", "test"):
        n = count_images(split)
        print(f"  {split}: {n} images")
    print()

    print("Class distribution (labels per class):")
    for split in ("train", "valid", "test"):
        dist = get_class_distribution(split, names)
        total = sum(dist.values())
        if total == 0:
            continue
        print(f"  [{split}] total labels: {total}")
        for cls, cnt in sorted(dist.items(), key=lambda x: -x[1]):
            if cnt > 0:
                print(f"    {cls}: {cnt}")
    print()

    # 3x3 grid of random samples (prefer train, then valid, then test)
    all_paths = []
    for split in ("train", "valid", "test"):
        all_paths.extend(collect_image_paths(split, 3))
    random.shuffle(all_paths)
    samples = all_paths[:9]

    if len(samples) < 9:
        print(f"Only {len(samples)} images found; need 9 for grid. Add more data or reduce grid.")
    else:
        fig, axes = plt.subplots(3, 3, figsize=(10, 10))
        for ax, path in zip(axes.flat, samples):
            img = np.array(Image.open(path).convert("RGB"))
            ax.imshow(img)
            ax.set_title(path.name[:20], fontsize=8)
            ax.axis("off")
        plt.suptitle("Random sample images (3x3)")
        plt.tight_layout()
        out = PROJECT_ROOT / "training" / "dataset_samples.png"
        plt.savefig(out, dpi=120)
        plt.close()
        print(f"Saved sample grid to {out}")

    print("Done. Proceed to training with: python training/train.py")


if __name__ == "__main__":
    main()
