"""Central configuration: paths, labels, and model hyperparameters.

Keeping every tunable in one module means the notebooks, the training scripts,
the FastAPI service, and the Streamlit app can never drift apart.
"""

from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
EXTERNAL_DATA_DIR = DATA_DIR / "external"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
DOCS_DIR = ROOT / "docs"

BASELINE_MODEL_PATH = MODELS_DIR / "baseline_tfidf_logreg.joblib"
TRANSFORMER_MODEL_DIR = MODELS_DIR / "distilbert_imdb"
FINAL_MODEL_CONFIG_PATH = MODELS_DIR / "final_model_config.json"
EXPERIMENT_LOG_PATH = REPORTS_DIR / "experiment_log.jsonl"
OFFLINE_CSV_PATH = EXTERNAL_DATA_DIR / "imdb_50k.csv"

# ---------------------------------------------------------------- labels
LABEL_NAMES = {0: "Negative", 1: "Positive"}
NUM_LABELS = 2

# ---------------------------------------------------------------- data
RANDOM_SEED = 42
DEFAULT_SAMPLE_SIZE = 5_000
VALIDATION_FRACTION = 0.2
DROP_DUPLICATES = True

# ---------------------------------------------------------------- baseline
TFIDF_NGRAM_RANGE = (1, 2)
TFIDF_MIN_DF = 2
TFIDF_MAX_DF = 0.95
TFIDF_MAX_FEATURES = 80_000
LOGREG_C = 1.0
LOGREG_MAX_ITER = 2_000

# ---------------------------------------------------------------- transformer
TRANSFORMER_CHECKPOINT = "distilbert-base-uncased"
MAX_SEQUENCE_LENGTH = 256
TRAIN_BATCH_SIZE = 16
EVAL_BATCH_SIZE = 32
LEARNING_RATE = 2e-5
NUM_EPOCHS = 2
WEIGHT_DECAY = 0.01

# ---------------------------------------------------------------- serving
DECISION_THRESHOLD = 0.5
LOW_CONFIDENCE_BAND = (0.40, 0.60)  # route to a human reviewer inside this band
RESPONSIBLE_USE_DISCLAIMER = (
    "This sentiment score is a decision-support signal, not an automated decision. "
    "Low-confidence predictions and negative escalations should be reviewed by a human."
)
