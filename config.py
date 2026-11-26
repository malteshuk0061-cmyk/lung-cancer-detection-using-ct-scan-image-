"""Central settings. Change paths and hyperparameters here, not in the code."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# Folder that contains the three class folders (see data/README.md).
# Override without editing code: LC_DATA_DIR=/path/to/folder python -m src.train ...
DATA_DIR = Path(os.environ.get("LC_DATA_DIR", ROOT / "data" / "The IQ-OTHNCCD lung cancer dataset"))
# Class key -> exact folder name on disk. Keep the spelling as it appears on disk.
CLASS_FOLDERS = {
    "normal": "Normal cases",
    "benign": "Bengin cases",   # spelling as in the dataset download
    "malignant": "Malignant cases",
}
CLASS_NAMES = ["normal", "benign", "malignant"]  # index order used by the model

# Optional: a CSV with columns filename,patient_id. If present, the split is
# grouped by patient (no patient in both train and test). If absent, the split
# is per slice and results must be reported as slice-level.
PATIENT_MAP = ROOT / "data" / "patient_map.csv"

IMG_SIZE = 224
# "imagenet" downloads pretrained weights (needs internet). "none" trains from scratch, for offline tests only.
WEIGHTS = os.environ.get("LC_WEIGHTS", "imagenet")
BATCH_SIZE = 16
SEEDS = [42, 7, 2024]        # run every model with each seed and report mean and spread
VAL_FRACTION = 0.15
TEST_FRACTION = 0.15

BACKBONE = "resnet50"        # resnet50 | efficientnetb0 | densenet121
EPOCHS_HEAD = 5              # train the new classifier head, backbone frozen
EPOCHS_FINE = 10             # then unfreeze the top layers and fine-tune
LR_HEAD = 1e-3
LR_FINE = 1e-5
UNFREEZE_LAST_N = 30         # number of backbone layers to unfreeze for fine-tuning

LOW_CONFIDENCE = 0.60        # app warns when the top class probability is below this

MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
