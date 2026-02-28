#!/usr/bin/env python3
"""
Download a public PPE detection dataset from Roboflow Universe into dataset/.

Requires: pip install roboflow
API key: set ROBOFLOW_API_KEY in env, or add it to WatchTower/.env (see .env.example).
"""
import os
import shutil
import sys

def _load_dotenv():
    """Load .env from WatchTower root if present (no extra dependency)."""
    root = os.path.join(os.path.dirname(__file__), "..")
    env_path = os.path.join(root, ".env")
    if not os.path.isfile(env_path):
        return
    with open(env_path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" in line:
                key, _, value = line.partition("=")
                key, value = key.strip(), value.strip().strip("'\"")
                if key and not os.environ.get(key):
                    os.environ[key] = value

def main():
    _load_dotenv()
    dataset_dir = os.path.join(os.path.dirname(__file__), "..", "dataset")
    os.makedirs(dataset_dir, exist_ok=True)
    api_key = os.environ.get("ROBOFLOW_API_KEY")

    if not api_key:
        print("ROBOFLOW_API_KEY not set. Two options:")
        print("1. Get a free API key at https://app.roboflow.com → Settings → API key")
        print("   Then run: export ROBOFLOW_API_KEY=your_key && python download_dataset.py")
        print("2. Download manually:")
        print("   - Go to https://universe.roboflow.com/ai-project-yolo/ppe-detection-q897z/dataset/26")
        print("   - Click 'Download Dataset' → YOLOv8 → Download as ZIP")
        print("   - Unzip into WatchTower/dataset/ so you have dataset/train/, dataset/valid/, dataset/test/, dataset/data.yaml")
        sys.exit(1)

    try:
        from roboflow import Roboflow
    except ImportError:
        print("Install roboflow: pip install roboflow")
        sys.exit(1)

    rf = Roboflow(api_key=api_key)
    # PPE-DETECTION by Ai Project YOLO, version 26 (~1410 images, 12 classes)
    project = rf.universe("ai-project-yolo/ppe-detection-q897z").version(26)
    project.download("yolov8", location=dataset_dir)

    # Roboflow may extract to a subfolder (e.g. dataset/PPE-DETECTION-26); move contents up
    for name in os.listdir(dataset_dir):
        inner = os.path.join(dataset_dir, name)
        if os.path.isdir(inner):
            subitems = os.listdir(inner)
            if "train" in subitems or "data.yaml" in subitems:
                for item in subitems:
                    src = os.path.join(inner, item)
                    dst = os.path.join(dataset_dir, item)
                    if os.path.exists(dst):
                        if os.path.isdir(dst):
                            shutil.rmtree(dst)
                        else:
                            os.remove(dst)
                    shutil.move(src, dst)
                shutil.rmtree(inner)
                break

    data_yaml = os.path.join(dataset_dir, "data.yaml")
    if os.path.isfile(data_yaml):
        # Fix paths in data.yaml to be relative to dataset dir
        with open(data_yaml) as f:
            content = f.read()
        for sub in ("train", "valid", "test"):
            content = content.replace(f"../{sub}", sub).replace(f"./{sub}", sub)
        with open(data_yaml, "w") as f:
            f.write(content)
    print("Dataset ready in", dataset_dir)
    print("Run: python training/explore.py")

if __name__ == "__main__":
    main()
