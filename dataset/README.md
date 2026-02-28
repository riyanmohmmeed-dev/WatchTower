# Dataset

After you have the data, this folder should contain:

    train/images, train/labels
    valid/images, valid/labels
    test/images, test/labels
    data.yaml

Option A: put your Roboflow API key in the project .env file and run from the project root:

    python training/download_dataset.py

Option B: download the PPE-DETECTION dataset from Roboflow Universe in YOLOv8 format and unzip here so train/, valid/, test/ and data.yaml are in this folder.

Then run python training/explore.py to confirm.
