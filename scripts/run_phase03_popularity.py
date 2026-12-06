"""CLI entry point for Phase 3: Popularity-Based Recommendation Baseline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DATA_PROCESSED_DIR
from src.popularity import (
    PHASE03_DEFAULT_OUTPUT_DIR,
    TOP_K,
    run_phase03_popularity_baseline,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run Phase 3 Popularity-Based Recommendation baseline using existing "
            "Phase 2 processed artifacts (read-only)."
        )
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=DATA_PROCESSED_DIR,
        help="Directory containing prepared Phase 2 processed artifacts.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PHASE03_DEFAULT_OUTPUT_DIR,
        help="Directory where Phase 3 outputs will be written.",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=TOP_K,
        help="Top-K cutoff for recommendation generation and evaluation (default: 10).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run_phase03_popularity_baseline(
        artifacts_dir=args.artifacts_dir,
        output_dir=args.output_dir,
        k=args.k,
        save_outputs=True,
    )
    summary = result["summary"]
    pm = summary["primary_warm_start_metrics"]
    cs = summary["cold_start_test_report"]

    print("=== Phase 3 Popularity-Based Recommendation Baseline Completed ===")
    print(f"Phase 2 artifacts dir : {args.artifacts_dir}")
    print(f"Phase 3 outputs dir   : {args.output_dir}")
    print(f"Primary eval users    : {pm['num_eval_users']}")
    print(f"Precision@{args.k}         : {pm.get('precision_at_10', pm['exact_precision_at_k']):.6f}")
    print(f"Recall@{args.k}            : {pm.get('recall_at_10', pm['exact_recall_at_k']):.6f}")
    print(f"NDCG@{args.k}              : {pm.get('ndcg_at_10', pm['exact_ndcg_at_k']):.6f}")
    print(f"Theoretical max P@{args.k}  : {pm['theoretical_max_precision_at_k']:.6f}")
    print(
        f"Cold-start test items : {cs['cold_start_test_interactions']} / "
        f"{cs['total_outer_test_interactions']} ({cs['cold_start_test_interactions_pct']:.4f}%)"
    )
    print(
        "Leakage checks (1-9)  : "
        + json.dumps(
            {
                k_name: v
                for k_name, v in summary["leakage_and_consistency_checks"].items()
                if k_name.startswith("check_")
            }
        )
    )


if __name__ == "__main__":
    main()
