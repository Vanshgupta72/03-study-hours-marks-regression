"""Project paths and defaults."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "sample_study_hours_marks.csv"
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "study_hours_marks_model.joblib"
METRICS_PATH = PROJECT_ROOT / "reports" / "evaluation_metrics.json"
PLOT_PATH = PROJECT_ROOT / "reports" / "holdout_predictions.png"
FEATURE = "HOURS"
TARGET = "MARKS"
RANDOM_STATE = 42
TEST_SIZE = 0.20
