# WatchTower

PPE detection (hard hat, vest, person) from video using YOLOv8. Right now it's just the training and live demo part. Backend and dashboard are planned later.

Setup

From the WatchTower folder:

    python3 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt

You need a dataset in dataset/ with train/, valid/, test/ and a data.yaml. Either use the Roboflow script (needs an API key in .env, see .env.example) or download a YOLOv8 PPE set from Roboflow Universe and unzip into dataset/ so the folders and data.yaml are there.

To create a minimal dataset so you can run the pipeline without downloading anything real, run:

    python training/create_minimal_dataset.py

Then:

    python training/explore.py     # prints stats and sample grid
    python training/train.py       # saves best model to runs/watchtower_v1/weights/best.pt
    python training/evaluate.py    # metrics on test set
    python training/live_test.py   # webcam or sample image

On Mac, if the webcam does not open, give Terminal (or whatever you run from) camera access in System Settings under Privacy and Security. The script will fall back to a sample image and save the result if no camera is available.

Training uses 50 epochs by default. To shorten a run you can set WATCHTOWER_EPOCHS=5 (or any number) before train.py.

Planned: FastAPI backend with WebSocket stream, violations API, then a Next.js dashboard and Docker. Not done yet.
