"""Shared paths and constants."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]          # repo root (Amazon-ML-Hackathon/)
DATA = ROOT / "student_resource" / "dataset"
WORK = ROOT / "work"                                 # cached intermediates (parquet)
OUTPUT = ROOT / "output"
SEED = 42
VAL_MOD = 5                                          # S1 entities with hash % 5 == 0 -> validation

# Which candidate file / feature folder the pipeline uses (v1/v2: "cand"/"feat"; v3: "cand_v3"/"feat_v3")
CAND_NAME = os.environ.get("ER_CAND", "cand")
FEAT_DIR = os.environ.get("ER_FEAT", "feat")
# Stage-2 artifacts (fold models, p1, stage-2 model/meta, scores, submission files) for a run.
# v2 lives in work/v2/; new runs set ER_RUN=v3 etc. Never overwrite a previous run's files.
RUN_DIR = WORK / os.environ.get("ER_RUN", "v2")
# Normalised-record cache version: work/{split}_s{1,2,3}{SRC_TAG}.parquet ("" = v1..v3, "_v5" = French fixes)
SRC_TAG = os.environ.get("ER_SRC", "")
# Main-blocking candidate file (blocking.py writes it, blocking_extra.py reads it)
MAIN_CAND = os.environ.get("ER_MAIN_CAND", "cand")
