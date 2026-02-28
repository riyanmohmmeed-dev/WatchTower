#!/usr/bin/env python3
"""
Train YOLOv8 on the PPE dataset.
Uses pre-trained YOLOv8 medium; saves best weights to runs/watchtower_v1/weights/best.pt
"""
import os
from pathlib import Path
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_YAML = PROJECT_ROOT / "dataset" / "data.yaml"


def main():
    if not DATA_YAML.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_YAML}\n"
            "Run: python training/download_dataset.py (see dataset/README.md)"
        )

    model = YOLO("yolov8m.pt")
    results = model.train(
        data=str(DATA_YAML),
        epochs=int(os.environ.get("WATCHTOWER_EPOCHS", 50)),
        imgsz=640,
        batch=16,
        patience=10,
        project=str(PROJECT_ROOT / "runs"),
        name="watchtower_v1",
    )
    print("Training complete. Best model: runs/watchtower_v1/weights/best.pt")
    print("Run evaluation: python training/evaluate.py")


if __name__ == "__main__":
    main()
