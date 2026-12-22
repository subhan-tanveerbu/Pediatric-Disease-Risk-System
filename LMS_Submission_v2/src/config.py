from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
RANDOM_STATE = 42
HIGH_RISK_DISEASES = {
    "pneumonia", "bronchiolitis", "croup",
    "whooping cough", "epiglottitis", "anaphylaxis"
}
AGE_MAX = 12
