#!/usr/bin/env python3
"""
Evaluate the trained WatchTower model on the test set.
Prints mAP@50, precision, recall; confusion matrix is saved under runs/watchtower_v1/
"""
from pathlib import Path
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BEST_WEIGHTS = PROJECT_ROOT / "runs" / "watchtower_v1" / "weights" / "best.pt"
DATA_YAML = PROJECT_ROOT / "dataset" / "data.yaml"


def main():
    if not BEST_WEIGHTS.exists():
        raise FileNotFoundError(
            f"No trained weights at {BEST_WEIGHTS}\n"
            "Run: python training/train.py first"
        )
    if not DATA_YAML.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_YAML}")

    model = YOLO(str(BEST_WEIGHTS))
    metrics = model.val(data=str(DATA_YAML), split="test")

    print("=" * 50)
    print("WatchTower model evaluation (test set)")
    print("=" * 50)
    if hasattr(metrics, "box") and metrics.box is not None:
        m = metrics.box
        print(f"  mAP50:      {getattr(m, 'map50', getattr(m, 'map', 'N/A'))}")
        print(f"  mAP50-95:   {getattr(m, 'map', 'N/A')}")
        print(f"  Precision: {getattr(m, 'mp', getattr(m, 'precision', 'N/A'))}")
        print(f"  Recall:    {getattr(m, 'mr', getattr(m, 'recall', 'N/A'))}")
    print("Confusion matrix saved in runs/watchtower_v1/")


if __name__ == "__main__":
    main()
