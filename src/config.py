import os
from pathlib import Path

# Project Root
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Data Paths
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# Models
MODELS_DIR = PROJECT_ROOT / "models"
LOGS_DIR = PROJECT_ROOT / "logs"

# Create directories if they don't exist
for directory in [RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, LOGS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Processing Config
RANDOM_SEED = 42
TEST_SIZE = 0.2

# NLP Config
GIBBERISH_THRESHOLD = -5.0  # Log prob threshold (just a placeholder)
MAX_SEQUENCE_LENGTH = 512

# Model Config
RF_N_ESTIMATORS = 100
RF_MAX_DEPTH = 10
