"""CLI runner for Phase 9: LFM-1b Recommendation Experiments, Evaluation, and Statistical Analysis."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.lfm1b.experiments import run_phase09_lfm1b_experiments  # noqa: E402


def main() -> None:
    out = run_phase09_lfm1b_experiments(save_outputs=True)
    ft = out["final_test_results"]
    m1 = ft["methods"]["method_1_popularity"]
    m2 = ft["methods"]["method_2_matrix_factorization"]
    m3 = ft["methods"]["method_3_socially_enhanced_mf"]
    st = out["statistical_analysis"]["social_mf_vs_mf"]["ndcg_at_10"]
    ru = out["resource_usage"]

    print("\n=== PHASE 9 FINAL OUTER-TEST RESULTS (LFM-1b, U_eval = 10,369) ===", flush=True)
    print(f"  Selected hyperparameters: k* = {ft['selected_k']} | alpha* = {ft['selected_alpha']}", flush=True)
    for tag, mb in (("Popularity", m1), ("MF (TruncatedSVD)", m2), ("Social MF", m3)):
        print(
            f"  {tag:18s} | P@10={mb['precision_at_10']:.6f} | R@10={mb['recall_at_10']:.6f} | "
            f"NDCG@10={mb['ndcg_at_10']:.6f} | HR@10={100*mb['hit_rate_at_10']:.4f}% | "
            f"UniqArtists={mb['unique_recommended_artists']:,} ({mb['catalog_coverage_pct']:.4f}%)",
            flush=True,
        )
    print(
        f"\n  Paired Social MF vs MF NDCG@10: diff={st['mean_paired_difference']:+.6f} "
        f"({st['relative_improvement_pct']:+.2f}%) | 95% CI=[{st['bootstrap_95_ci']['ci_2_5_lower']:+.6f}, "
        f"{st['bootstrap_95_ci']['ci_97_5_upper']:+.6f}] | Wilcoxon p={st['wilcoxon_signed_rank']['p_value']:.4e} "
        f"| dz={st['effect_sizes']['cohens_dz']:.4f} | r={st['effect_sizes']['rank_biserial_correlation']:.4f}",
        flush=True,
    )
    print(
        f"  Users improved / unchanged / worsened (NDCG@10): "
        f"{st['user_outcome_counts']['users_improved']} / "
        f"{st['user_outcome_counts']['users_unchanged']} / "
        f"{st['user_outcome_counts']['users_worsened']}",
        flush=True,
    )
    print(
        f"  Total elapsed: {ru['total_wall_elapsed_seconds']:.2f}s | "
        f"Peak OS RSS: {ru['peak_os_working_set_rss_mb']:.2f} MB",
        flush=True,
    )


if __name__ == "__main__":
    main()
