"""CLI script to execute Phase 2 Data Preprocessing and Dataset Preparation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DATA_PROCESSED_DIR, DATA_RAW_DIR
from src.data_download import download_hetrec_lastfm
from src.preprocessing import run_phase02_preprocessing


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Phase 2 preprocessing for Last.fm HetRec 2011."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DATA_RAW_DIR,
        help="Directory containing unmodified raw Last.fm HetRec 2011 files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DATA_PROCESSED_DIR,
        help="Destination directory for prepared Phase 2 artifacts.",
    )
    parser.add_argument(
        "--download-if-missing",
        action="store_true",
        help="Download official Last.fm HetRec 2011 archive if raw files are missing.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.download_if_missing or not (args.raw_dir / "user_artists.dat").exists():
        download_hetrec_lastfm(raw_dir=args.raw_dir)

    result = run_phase02_preprocessing(
        raw_dir=args.raw_dir,
        output_dir=args.output_dir,
        save_artifacts=True,
    )
    print(json.dumps(result["metadata"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
