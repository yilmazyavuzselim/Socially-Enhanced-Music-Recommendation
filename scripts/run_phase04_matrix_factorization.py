"""CLI entry point for Phase 4: Matrix Factorization Recommender (TruncatedSVD)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DATA_PROCESSED_DIR
from src.matrix_factorization import (
    CANDIDATE_LATENT_DIMS,
    DEFAULT_SCORE_BATCH_SIZE,
    PHASE04_DEFAULT_OUTPUT_DIR,
    SVD_RANDOM_STATE,
    TOP_K,
    run_phase04_matrix_factorization,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run Phase 4 Matrix Factorization (TruncatedSVD) with inner-validation "
            "k selection and final outer-train refit using Phase 2 processed artifacts."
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
        default=PHASE04_DEFAULT_OUTPUT_DIR,
        help="Directory where Phase 4 outputs and reusable model files will be saved.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_SCORE_BATCH_SIZE,
        help="User batch size for memory-bounded MF score generation (default: 256).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run_phase04_matrix_factorization(
        artifacts_dir=args.artifacts_dir,
        output_dir=args.output_dir,
        candidate_ks=CANDIDATE_LATENT_DIMS,
        top_k=TOP_K,
        random_state=SVD_RANDOM_STATE,
        batch_size=args.batch_size,
        save_outputs=True,
    )
    summary = result["summary"]
    val = summary["validation_k_selection"]
    pm = summary["primary_warm_start_metrics"]
    comp = summary["comparison_with_phase03_popularity_baseline"]

    print("=== Phase 4 Matrix Factorization (TruncatedSVD) Completed ===")
    print(f"Phase 2 artifacts dir : {args.artifacts_dir}")
    print(f"Phase 4 outputs dir   : {args.output_dir}")
    print(f"Candidate k grid      : {val['candidate_ks_requested']}")
    print(f"Selected k* (val)     : {val['selected_k']} (val NDCG@10 = {val['selected_candidate_metrics']['ndcg_at_10']:.6f})")
    print(f"Primary eval users    : {pm['num_eval_users']}")
    print(f"Precision@10 (warm)   : {pm['precision_at_10']:.6f}")
    print(f"Recall@10 (warm)      : {pm['recall_at_10']:.6f}")
    print(f"NDCG@10 (warm)        : {pm['ndcg_at_10']:.6f}")
    print(f"Hit Rate@10 (warm)    : {pm['hit_rate_at_k']:.6f}")
    print(f"Catalog coverage      : {pm['recommendation_slate_stats']['unique_artists_recommended']} / 15304 ({pm['catalog_coverage_pct']:.4f}%)")
    if comp.get("available"):
        p_comp = comp["primary_warm_start_comparison"]
        print(
            "vs Phase 3 Popularity : "
            f"dP@10={p_comp['precision_at_10']['absolute_diff']:+.6f} ({p_comp['precision_at_10']['relative_change_pct']:+.2f}%), "
            f"dR@10={p_comp['recall_at_10']['absolute_diff']:+.6f} ({p_comp['recall_at_10']['relative_change_pct']:+.2f}%), "
            f"dNDCG@10={p_comp['ndcg_at_10']['absolute_diff']:+.6f} ({p_comp['ndcg_at_10']['relative_change_pct']:+.2f}%)"
        )
    print(
        "Leakage checks (1-9,11): "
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
