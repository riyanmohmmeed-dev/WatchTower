#!/usr/bin/env python3
"""
Live webcam test with the trained PPE model.
Draws bounding boxes on detections; press 'q' to quit.

If webcam fails: grant camera access in macOS System Settings → Privacy & Security → Camera
→ enable for Terminal (or iTerm / your IDE). Then restart the terminal.
"""
import sys
from pathlib import Path

import cv2
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BEST_WEIGHTS = PROJECT_ROOT / "runs" / "watchtower_v1" / "weights" / "best.pt"


def main():
    if not BEST_WEIGHTS.exists():
        print(f"Trained model not found: {BEST_WEIGHTS}")
        print("Run: python training/train.py first")
        sys.exit(1)

    model = YOLO(str(BEST_WEIGHTS))
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(1)
    if not cap.isOpened():
        print("Could not open webcam.")
        print("")
        print("macOS: Grant camera access to this app:")
        print("  System Settings → Privacy & Security → Camera")
        print("  Enable for 'Terminal' (or iTerm / Cursor / the app you ran this from).")
        print("  Then quit and reopen the terminal and run this script again.")
        print("")
        # Fallback: run on a sample image from the dataset
        sample_dir = PROJECT_ROOT / "dataset" / "train" / "images"
        if sample_dir.exists():
            images = list(sample_dir.glob("*.jpg")) or list(sample_dir.glob("*.png"))
            if images:
                img_path = images[0]
                print(f"Running on sample image instead: {img_path.name}")
                frame = cv2.imread(str(img_path))
                if frame is not None:
                    results = model.predict(frame, verbose=False)
                    annotated = results[0].plot()
                    out_path = PROJECT_ROOT / "training" / "live_test_sample_output.jpg"
                    cv2.imwrite(str(out_path), annotated)
                    print(f"Saved result to {out_path}")
                    return
        sys.exit(1)

    print("Live PPE detection. Press 'q' to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        results = model.predict(frame, verbose=False)
        annotated = results[0].plot()
        cv2.imshow("WatchTower - PPE Detection", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
