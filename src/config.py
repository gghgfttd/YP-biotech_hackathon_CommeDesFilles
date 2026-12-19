from pathlib import Path

# --- paths ---
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
RESULTS_DIR = DATA_DIR / "results"

TRAIN_TSV = RAW_DIR / "WinOmicsHack_YP_IRES_train.tsv"
SUBMISSION_TEMPLATE = RESULTS_DIR / "submission_template.csv"

# --- columns ---
ID_COL = "guid"
SEQ_COL = "sequence"

CELL_TYPES = ["mtubes", "tcell", "hepa"]

# regression targets: log2 activity relative to the reference (active if > 0)
TARGETS = [f"log2_{c}" for c in CELL_TYPES]
REL_COLS = [f"rel_{c}" for c in CELL_TYPES]
ACTIVE_COLS = [f"active_{c}" for c in CELL_TYPES]

# grouping column for cross-validation (no cluster may span folds)
CV_GROUP_COL = "cluster"

# metadata for analysis only -- must never be used as model features
META_COLS = ["family", "taxonomy", "organism", "approx_organism"]

ACTIVITY_THRESHOLD = 0.0

RANDOM_STATE = 42
