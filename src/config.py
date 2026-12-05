"""Centralized path and constant configuration for the project."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

DATA_DIR: Path = PROJECT_ROOT / "data"
DATA_RAW_DIR: Path = PROJECT_ROOT / os.getenv("PROJECT_DATA_RAW_DIR", "data/raw")
DATA_PROCESSED_DIR: Path = PROJECT_ROOT / os.getenv(
    "PROJECT_DATA_PROCESSED_DIR", "data/processed"
)

RESULTS_DIR: Path = PROJECT_ROOT / "results"
RESULTS_FIGURES_DIR: Path = RESULTS_DIR / "figures"
RESULTS_TABLES_DIR: Path = RESULTS_DIR / "tables"

REPORTS_DIR: Path = PROJECT_ROOT / "reports"
PHASE01_REPORT_DIR: Path = REPORTS_DIR / "phase_01_dataset_inspection"
PHASE02_REPORT_DIR: Path = REPORTS_DIR / "phase_02_preprocessing"

HETREC_LASTFM_URL: str = os.getenv(
    "HETREC_LASTFM_URL",
    "https://files.grouplens.org/datasets/hetrec2011/hetrec2011-lastfm-2k.zip",
)
HETREC_ZIP_FILENAME: str = "hetrec2011-lastfm-2k.zip"

RANDOM_SEED: int = int(os.getenv("RANDOM_SEED", "42"))
INNER_VAL_SEED_OFFSET: int = 10000
MIN_USER_INTERACTIONS: int = 5
OUTER_TEST_RATIO: float = 0.20
INNER_VAL_RATIO: float = 0.20
