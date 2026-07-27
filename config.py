"""
Central configuration for the Driver Drowsiness Detection project.
Edit DATA_DIR to point at wherever you extracted the MRL Eye Dataset.
"""

import os

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
# Point this at the folder that CONTAINS the eye images (it can be nested;
# prepare_data.py walks the whole tree looking for .png/.jpg files).
DATA_DIR = r"F:\MDS\ST7088CEM Artificial Neural Networks\Assignment\drowsiness_project\mrleyedataset"

# Where the train/val/test split CSVs are written
SPLIT_DIR = "splits"

# Where trained models and results (figures, CSV logs) are saved
MODEL_DIR = "models"
RESULTS_DIR = "results"

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
SEED = 42  # fixed random seed everywhere -> reproducible splits & training

# ---------------------------------------------------------------------------
# Split ratios (SUBJECT-WISE, i.e. no person appears in two splits)
# ---------------------------------------------------------------------------
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15
TEST_FRAC = 0.15

# ---------------------------------------------------------------------------
# Image / training settings
# ---------------------------------------------------------------------------
BASELINE_IMG_SIZE = 64    # baseline CNN uses 64x64 grayscale
MOBILENET_IMG_SIZE = 96   # MobileNetV2 uses 96x96 RGB (weights need 3 chans)
BATCH_SIZE = 128
EPOCHS = 30               # EarlyStopping will usually stop well before this

# Label convention used everywhere in this project:
#   0 = closed eye, 1 = open eye
CLASS_NAMES = ["closed", "open"]

for d in (SPLIT_DIR, MODEL_DIR, RESULTS_DIR):
    os.makedirs(d, exist_ok=True)
