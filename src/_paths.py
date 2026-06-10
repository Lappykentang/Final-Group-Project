"""Single source of truth for repository paths.

Every script under ``src/`` imports these constants so that the dataset, the
probability cache, and the submission outputs always resolve to the same fixed
locations (the data folder, the cache folder, and the ``submissions/`` folder),
regardless of how deep a module lives in the package tree. This keeps the
trainer (``src/neural/main_v12.py``, ``src/ensemble/training/main_lever.py``) and
the ensembler (``src/ensemble/inference/ensemble_submit.py``) reading and writing
the *same* ``v12_cache/`` directory.
"""
from pathlib import Path

# .../Final-Group-Project  (this file is at <root>/src/_paths.py)
REPO_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = REPO_ROOT / "data"             # train.csv, test.csv, sample_submission.csv
CACHE_DIR = REPO_ROOT / "v12_cache"       # cached per-model probabilities (*.npy)
SUBMIT_DIR = REPO_ROOT / "submissions"    # all submission_*.csv are written here

# The submissions folder is created on import so every writer can drop a file in
# it without each script having to mkdir first.
SUBMIT_DIR.mkdir(parents=True, exist_ok=True)

__all__ = ["REPO_ROOT", "DATA_DIR", "CACHE_DIR", "SUBMIT_DIR"]
