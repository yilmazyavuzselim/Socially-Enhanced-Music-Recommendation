"""CLI entry point for Phase 5: Socially Enhanced Matrix Factorization (Method 3)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DATA_PROCESSED_DIR
from src.matrix_factorization import DEFAULT_SCORE_BATCH_SIZE, PHASE04_DEFAULT_OUTPUT_DIR, TOP_K
from src.socially_enhanced_mf import (
    CANDIDATE_ALPHAS,
    PHASE05_DEFAULT_OUTPUT_DIR,
    run_phase05_socially_enhanced_mf,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run Phase 5 Socially Enhanced Matrix Factorization reusing existing "
            "Phase 2 processed artifacts and the persisted Phase 4 TruncatedSVD (k=16) model."
        )
    )
    parser.add_argument(
        "--phase02-dir",
        type=Path,
        default=DATA_PROCESSED_DIR,
        help="Directory containing Phase 2 processed artifacts.",
    )
    parser.add_argument(
        "--phase04-dir",
        type=Path,
        default=PHASE04_DEFAULT_OUTPUT_DIR,
        help="Directory containing Phase 4 outputs and model/ subfolder.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PHASE05_DEFAULT_OUTPUT_DIR,
        help="Directory where Phase 5 outputs will be written.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_SCORE_BATCH_SIZE,
        help="User batch size for memory-bounded score fusion (default: 256).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run_phase05_socially_enhanced_mf(
        phase02_artifacts_dir=args.phase02_dir,
        phase04_artifacts_dir=args.phase04_dir,
        output_dir=args.output_dir,
        candidate_alphas=CANDIDATE_ALPHAS,
        top_k=TOP_K,
        batch_size=args.batch_size,
        save_outputs=True,
    )
    summary = result["summary"]
    val = summary["validation_alpha_selection"]
    pm = summary["primary_warm_start_metrics"]
    st = summary["statistical_comparison_vs_phase04_mf"]["primary_metric_ndcg_at_10"]

    print("=== Phase 5 Socially Enhanced Matrix Factorization Completed ===")
    print(f"Phase 2 artifacts dir : {args.phase02_dir}")
    print(f"Phase 4 model dir     : {args.phase04_dir / 'model'}")
    print(f"Phase 5 outputs dir   : {args.output_dir}")
    print(
        f"Selected alpha* (val) : {val['selected_alpha']} "
        f"(val NDCG@10 = {val['selected_alpha_metrics']['ndcg_at_10']:.6f}; "
        f"val alpha=1.0 MF = {val['sanity_check_alpha_1_0_mf_only_metrics']['ndcg_at_10']:.6f}; "
        f"val alpha=0.8 ref = {val['reference_alpha_0_8_metrics']['ndcg_at_10']:.6f}; "
        f"val alpha=0.0 soc = {val['diagnostic_alpha_0_0_social_only_metrics']['ndcg_at_10']:.6f})"
    )
    print(f"Primary eval users    : {pm['num_eval_users']}")
    print(f"Precision@10 (warm)   : {pm['precision_at_10']:.6f}")
    print(f"Recall@10 (warm)      : {pm['recall_at_10']:.6f}")
    print(f"NDCG@10 (warm)        : {pm['ndcg_at_10']:.6f}")
    print(f"Hit Rate@10 (warm)    : {pm['hit_rate_at_k']:.6f}")
    print(
        f"vs Phase 4 MF (NDCG)  : diff={st['mean_signed_diff']:+.6f} ({st['relative_change_pct']:+.2f}%), "
        f"95% CI=[{st['bootstrap_95_ci']['ci_2_5_lower']:+.6f}, {st['bootstrap_95_ci']['ci_97_5_upper']:+.6f}], "
        f"Wilcoxon p={st['wilcoxon_signed_rank']['p_value']:.4e}"
    )
    print(
        "Checks (1-11)         : "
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
