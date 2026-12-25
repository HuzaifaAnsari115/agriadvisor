"""Shared constants: paths, feature names, seeds, valid ranges."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_FILE = DATA_DIR / "raw" / "Crop_recommendation.csv"
PROC_DIR = DATA_DIR / "processed"
SAMPLE_FILE = DATA_DIR / "sample.csv"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
CROP_RULES_FILE = ROOT / "src" / "crop_rules.json"

FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
TARGET = "label"

SEEDS = [42, 43, 44, 45, 46]   # 5 fixed seeds used for every experiment
SEED = SEEDS[0]
TEST_SIZE = 0.2

# Only physically impossible values are removed during cleaning.
PHYSICAL_RANGES = {
    "N": (0, 300), "P": (0, 300), "K": (0, 400),
    "temperature": (-10, 60), "humidity": (0, 100),
    "ph": (0, 14), "rainfall": (0, 1000),
}
# Typical dataset ranges, used as slider bounds in the app.
UI_RANGES = {
    "N": (0, 140), "P": (5, 145), "K": (5, 205),
    "temperature": (8.0, 44.0), "humidity": (14.0, 100.0),
    "ph": (3.5, 9.9), "rainfall": (20.0, 300.0),
}
UNITS = {"N": "kg/ha", "P": "kg/ha", "K": "kg/ha", "temperature": "°C",
         "humidity": "%", "ph": "", "rainfall": "mm"}
