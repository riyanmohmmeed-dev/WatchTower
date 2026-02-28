#!/usr/bin/env python3
"""Create a minimal PPE-style dataset so the pipeline can run without Roboflow."""
import os
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET = PROJECT_ROOT / "dataset"
NAMES = ["hardhat", "vest", "person"]  # 3 classes
SPLITS = {"train": 6, "valid": 2, "test": 2}


def main():
    for split, count in SPLITS.items():
        (DATASET / split / "images").mkdir(parents=True, exist_ok=True)
        (DATASET / split / "labels").mkdir(parents=True, exist_ok=True)
        for i in range(count):
            # Dummy 640x640 image (gray)
            img_path = DATASET / split / "images" / f"{split}_{i}.jpg"
            Image.new("RGB", (640, 640), color=(120, 120, 120)).save(img_path)
            # One box per image: class 0 (hardhat) at center, normalized
            label_path = DATASET / split / "labels" / f"{split}_{i}.txt"
            cls = i % len(NAMES)
            label_path.write_text(f"{cls} 0.5 0.5 0.2 0.2\n")
    data_yaml = DATASET / "data.yaml"
    data_yaml.write_text(
        "path: " + str(DATASET) + "\n"
        "train: train/images\n"
        "val: valid/images\n"
        "test: test/images\n"
        "nc: 3\n"
        "names: [hardhat, vest, person]\n"
    )
    print("Minimal dataset created in", DATASET)


if __name__ == "__main__":
    main()
