import os
from pathlib import Path

SEED = 42
MODEL_VARIANTS = ("clean", "watermarked")
CONDITIONS = ("clean", "logo_target", "logo_others")
TARGET_WNID = "n01440764"  # tench
MODEL_NAME = "x3-imagenette-mobilenetv3"
EXPERIMENT_NAME = "X3-Shortcut-Learning"
DATA_ROOT = Path(os.environ.get("DATA_ROOT", "data/imagenette2-160"))
IMAGE_SIZE = 160
WATERMARK_BOX = (5, 5, 43, 43)  # pixel coordinates: left, top, right, bottom
WATERMARK_TRAIN_FRACTION = 0.90
CLASS_NAMES = {
    "n01440764": "tench", "n02102040": "English springer", "n02979186": "cassette player",
    "n03000684": "chain saw", "n03028079": "church", "n03394916": "French horn",
    "n03417042": "garbage truck", "n03425413": "gas pump",
    "n03445777": "golf ball", "n03888257": "parachute",
}
