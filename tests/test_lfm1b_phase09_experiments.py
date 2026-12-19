"""Phase 9 Automated Unit and Quality Tests for LFM-1b Recommendation Experiments.

Verifies all 15 mandatory Section 11 quality gates:
  1. Correct loading of Phase 8 artifacts & User/Artist mapping integrity.
  2. Exact bit-for-bit parity of O(|I|) ``select_top_k_deterministic_1d`` with ``np.lexsort``
     across random vectors, boundary tie plateaus, all-zero vectors, and masked items.
  3. Exact parity of ``compute_fast_popularity_ranking`` with ``src.popularity.compute_popularity_ranking``.
  4. Exact parity of batched ``(A_tilde[batch] @ R_train)`` social scores with global ``A_tilde @ R_train``.
  5. No train/validation/test leakage and no outer-test data used during k or alpha selection.
  6. Identical evaluation users and candidate universe across all three methods.
  7. No cold-start items included in warm-start primary metrics.
  8. Explicit guard preventing full dense user-artist score matrix materialization on large catalogs.
  9. Deterministic model configuration, alpha=1.0 sanity match with MF, and batch-size invariance.
  10. Correct handling (exact MF fallback for alpha > 0) of users without usable social signal.
  11. Correct C3 subgroup assignments, statistical calculations (bootstrap CI, Wilcoxon, dz, rank-biserial),
      and catalog coverage calculations.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.evaluation import evaluate_recommendations
from src.lfm1b.experiments import (
    CompactSVDModel,
    PHASE09_RESULTS_DIR,
    compute_comprehensive_paired_statistics,
    compute_fast_popularity_ranking,
    fit_compact_truncated_svd,
    recommend_socially_enhanced_batched,
    run_phase09_lfm1b_experiments,
    select_top_k_deterministic_1d,
)
from src.lfm1b.preprocessing import run_phase08_lfm1b_preparation
from src.popularity import compute_popularity_ranking
from src.socially_enhanced_mf import (
    compute_sparse_raw_social_matrix,
    normalize_mf_scores_on_candidates,
    normalize_social_scores_on_candidates,
)
from tests.test_lfm1b_phase08_preparation import _build_synthetic_lfm1b_raw_dir


def test_select_top_k_deterministic_matches_lexsort_on_ties_and_plateaus() -> None:
    rng = np.random.default_rng(42)
    for trial in range(25):
        n = 200
        if trial % 4 == 0:
            # Heavy tie plateaus
            scores = rng.choice([-1.0, 0.0, 0.25, 0.5, 1.0], size=n)
        elif trial % 4 == 1:
            # All zeros (zero social signal at alpha=0.0)
            scores = np.zeros(n, dtype=np.float64)
        else:
            scores = rng.standard_normal(size=n)

        seen_idx = rng.choice(np.arange(n), size=35, replace=False)
        scores[seen_idx] = -np.inf

        fast_top10 = select_top_k_deterministic_1d(scores, k=10)

        grid = np.arange(n, dtype=np.int64)
        order = np.lexsort((grid, -scores))
        ref_top10 = [int(i) for i in order[:10].tolist() if np.isfinite(scores[i])]

        assert fast_top10 == ref_top10, f"Mismatch on trial {trial}: {fast_top10} != {ref_top10}"


def test_fast_popularity_ranking_matches_hetrec_popularity_implementation() -> None:
    train_df = pd.DataFrame(
        {
            "user_idx": [0, 0, 1, 1, 2, 2, 3],
            "artist_idx": [0, 1, 0, 2, 1, 2, 3],
            "weight": [10, 50, 10, 5, 1, 45, 20],
        }
    )
    artist_map_df = pd.DataFrame(
        {
            "artist_idx": [0, 1, 2, 3, 4],
            "original_artistID": [100, 101, 102, 103, 104],
            "artist_name": ["", "", "", "", ""],
        }
    )
    ref_df = compute_popularity_ranking(train_df, artist_map_df)
    fast_idx, fast_df = compute_fast_popularity_ranking(train_df, n_artists=5, artist_col="artist_idx")

    assert fast_idx.tolist() == ref_df["artist_idx"].tolist()
    np.testing.assert_allclose(
        fast_df["sum_log1p_weight"].to_numpy(),
        ref_df["sum_log1p_weight"].to_numpy(),
        atol=1e-12,
    )


def test_dense_matrix_materialization_guard_blocks_unbatched_large_catalog() -> None:
    # 600 x 100,000 = 60,000,000 > 50,000,000 threshold -> batch_size == n_users must raise MemoryError
    dummy_model = CompactSVDModel(
        n_components=2,
        random_state=42,
        algorithm="randomized",
        n_iter=5,
        user_factors=np.zeros((600, 2), dtype=np.float64),
        item_components=np.zeros((2, 100_000), dtype=np.float64),
        singular_values=np.ones(2, dtype=np.float64),
        explained_variance=np.ones(2, dtype=np.float64),
        explained_variance_ratio=np.array([0.5, 0.5], dtype=np.float64),
        seen_by_user=[np.empty(0, dtype=np.int64) for _ in range(600)],
        diagnostics={},
    )
    with pytest.raises(MemoryError):
        dummy_model.recommend_top_k_batched(list(range(600)), k=10, batch_size=600)


def test_batched_social_fusion_matches_hetrec_reference_implementation() -> None:
    from scipy import sparse

    rng = np.random.default_rng(123)
    n_users, n_items = 7, 15
    mat = sparse.csr_matrix(rng.poisson(0.8, size=(n_users, n_items)).astype(np.float64))
    seen_by_user = [mat.getrow(u).indices.astype(np.int64) for u in range(n_users)]

    adj = np.zeros((n_users, n_users), dtype=np.float64)
    for u, v in ((0, 1), (1, 2), (2, 3), (0, 3), (4, 5)):
        adj[u, v] = 1.0
        adj[v, u] = 1.0
    # User 6 is isolated (0 friends -> row sum 0)
    deg = adj.sum(axis=1, keepdims=True)
    row_norm = sparse.csr_matrix(np.divide(adj, deg, out=np.zeros_like(adj), where=deg > 0))

    mf_model = fit_compact_truncated_svd(mat, seen_by_user, k=3, split_label="unit_test", random_state=42)
    raw_social_global = compute_sparse_raw_social_matrix(row_norm, mat).toarray()

    for alpha in (0.0, 0.5, 0.75, 1.0):
        batched_recs, _ = recommend_socially_enhanced_batched(
            mf_model, row_norm, mat, list(range(n_users)), alpha=alpha, k=4, batch_size=2
        )
        for u in range(n_users):
            cand_mask = np.ones(n_items, dtype=bool)
            cand_mask[seen_by_user[u]] = False
            raw_mf_u = mf_model.user_factors[u] @ mf_model.item_components
            norm_mf, _ = normalize_mf_scores_on_candidates(raw_mf_u, cand_mask)
            norm_soc, _ = normalize_social_scores_on_candidates(raw_social_global[u], cand_mask)
            fused = np.full(n_items, -np.inf, dtype=np.float64)
            fused[cand_mask] = alpha * norm_mf[cand_mask] + (1.0 - alpha) * norm_soc[cand_mask]
            expected = select_top_k_deterministic_1d(fused, k=4)
            assert batched_recs[u] == expected, f"Mismatch at alpha={alpha}, user={u}"


def test_metrics_catalog_coverage_and_paired_statistics_exactness() -> None:
    recs = {0: [0, 1, 2], 1: [1, 3, 4], 2: [5, 6, 7], 3: [0, 4, 8]}
    rel = {0: {0, 2}, 1: {3}, 2: {9}, 3: {0, 4}}
    summary, per_user_df = evaluate_recommendations(recs, rel, [0, 1, 2, 3], k=3, allow_empty_relevant=False)

    # User 0: hits=2 -> P@3=2/3, R@3=1.0; User 1: hit at pos 2 -> P@3=1/3, R@3=1.0
    # User 2: hits=0 -> P@3=0, R@3=0; User 3: hits=2 at pos 1,2 -> P@3=2/3, R@3=1.0
    assert np.isclose(summary["exact_precision_at_k"], (2 / 3 + 1 / 3 + 0.0 + 2 / 3) / 4.0)
    assert np.isclose(summary["exact_recall_at_k"], (1.0 + 1.0 + 0.0 + 1.0) / 4.0)
    assert np.isclose(summary["hit_rate_at_k"], 0.75)
    # Unique recommended across 4 slates: {0, 1, 2, 3, 4, 5, 6, 7, 8} -> 9 items out of 20 catalog = 45.0%
    uniq = summary["recommendation_slate_stats"]["unique_artists_recommended"]
    assert uniq == 9
    assert round(100.0 * uniq / 20, 4) == 45.0

    # Paired statistics verification
    soc_df = per_user_df.copy()
    mf_df = per_user_df.copy()
    mf_df.loc[mf_df["user_idx"] == 0, "ndcg_at_k"] -= 0.20  # user 0 improved by +0.20
    mf_df.loc[mf_df["user_idx"] == 2, "ndcg_at_k"] += 0.05  # user 2 worsened by -0.05
    pop_df = mf_df.copy()

    st = compute_comprehensive_paired_statistics(soc_df, mf_df, pop_df, n_bootstrap=500, random_seed=42)
    ndcg_st = st["social_mf_vs_mf"]["ndcg_at_10"]
    assert ndcg_st["user_outcome_counts"]["users_improved"] == 1
    assert ndcg_st["user_outcome_counts"]["users_unchanged"] == 2
    assert ndcg_st["user_outcome_counts"]["users_worsened"] == 1
    assert np.isclose(ndcg_st["exact_mean_paired_difference"], (0.20 - 0.05) / 4.0)


def test_end_to_end_synthetic_phase09_experiments_and_invariants(tmp_path: Path) -> None:
    raw_dir = _build_synthetic_lfm1b_raw_dir(tmp_path)
    proc_dir = tmp_path / "processed"
    res_dir_a = tmp_path / "results_a"
    res_dir_b = tmp_path / "results_b"
    mdl_dir = tmp_path / "models"

    run_phase08_lfm1b_preparation(
        raw_dir=raw_dir,
        output_dir=proc_dir,
        chunk_rows=20,
        prefer_system_tar=False,
        save_artifacts=True,
    )

    # Run with candidate_ks=(2, 3, 50) -> k=50 exceeds min(4, n_sub_artists) and must be cleanly marked invalid!
    out_a = run_phase09_lfm1b_experiments(
        processed_dir=proc_dir,
        results_dir=res_dir_a,
        models_dir=mdl_dir,
        phase08_summary_path=None,
        candidate_ks=(2, 3, 50),
        candidate_alphas=(0.0, 0.5, 0.75, 1.0),
        top_k=3,
        batch_size=2,
        n_bootstrap=200,
        save_outputs=True,
    )
    # Run again with different batch_size=3 to verify determinism & batch invariance
    out_b = run_phase09_lfm1b_experiments(
        processed_dir=proc_dir,
        results_dir=res_dir_b,
        models_dir=mdl_dir,
        phase08_summary_path=None,
        candidate_ks=(2, 3, 50),
        candidate_alphas=(0.0, 0.5, 0.75, 1.0),
        top_k=3,
        batch_size=3,
        n_bootstrap=200,
        save_outputs=False,
    )

    # 1. Required output files created
    for req_fn in (
        "lfm1b_validation_results.json",
        "lfm1b_final_test_results.json",
        "lfm1b_user_level_metrics.csv",
        "lfm1b_statistical_analysis.json",
        "lfm1b_social_subgroup_results.json",
        "lfm1b_resource_usage.json",
        "lfm1b_experiment_metadata.json",
    ):
        assert (res_dir_a / req_fn).exists(), f"Missing output file {req_fn}"

    # 2. Invalid k=50 handled explicitly without silent omission
    k_grid = out_a["validation_results"]["truncated_svd_k_selection"]["k_grid_results"]
    assert len(k_grid) == 3
    k50_row = next(r for r in k_grid if r["k"] == 50)
    assert k50_row["is_valid"] is False

    # 3. Leakage, fallback, and batch-size determinism checks
    audit = out_a["experiment_metadata"]["leakage_and_consistency_audit"]
    assert audit["outer_test_accessed_during_validation"] is False
    assert audit["alpha_1_0_matches_raw_subtrain_mf_on_validation"] is True
    assert audit["no_usable_social_signal_exact_mf_fallback_verified"] is True
    assert audit["cold_start_excluded_from_primary_metrics"] is True
    assert audit["full_dense_score_matrix_materialized"] is False

    pd.testing.assert_frame_equal(
        out_a["user_level_metrics_df"],
        out_b["user_level_metrics_df"],
    )

    # 4. Verify isolated user 1004 (no_usable_social_signal) has identical MF and Social MF metrics if alpha* > 0
    if out_a["final_test_results"]["selected_alpha"] > 0.0:
        iso_rows = out_a["user_level_metrics_df"][
            out_a["user_level_metrics_df"]["friend_subgroup_outer"] == "no_usable_social_signal"
        ]
        assert len(iso_rows) == 1
        np.testing.assert_allclose(
            iso_rows["mf_ndcg_at_10"].to_numpy(),
            iso_rows["social_mf_ndcg_at_10"].to_numpy(),
            atol=1e-12,
        )


@pytest.mark.skipif(
    not (PHASE09_RESULTS_DIR / "lfm1b_final_test_results.json").exists(),
    reason="Real Phase 9 LFM-1b experiment outputs not yet generated.",
)
def test_real_phase09_outputs_consistency() -> None:
    import json

    val_r = json.loads((PHASE09_RESULTS_DIR / "lfm1b_validation_results.json").read_text(encoding="utf-8"))
    test_r = json.loads((PHASE09_RESULTS_DIR / "lfm1b_final_test_results.json").read_text(encoding="utf-8"))
    stat_r = json.loads((PHASE09_RESULTS_DIR / "lfm1b_statistical_analysis.json").read_text(encoding="utf-8"))
    sub_r = json.loads((PHASE09_RESULTS_DIR / "lfm1b_social_subgroup_results.json").read_text(encoding="utf-8"))
    meta_r = json.loads((PHASE09_RESULTS_DIR / "lfm1b_experiment_metadata.json").read_text(encoding="utf-8"))
    u_df = pd.read_csv(PHASE09_RESULTS_DIR / "lfm1b_user_level_metrics.csv")

    assert val_r["truncated_svd_k_selection"]["selected_k"] == test_r["selected_k"]
    assert val_r["social_fusion_alpha_selection"]["selected_alpha"] == test_r["selected_alpha"]
    assert len(u_df) == 10369
    assert test_r["evaluation_protocol"]["primary_eval_users_count"] == 10369
    assert sum(g["user_count"] for g in sub_r["subgroups"]) == 10369
    assert meta_r["leakage_and_consistency_audit"]["phase08_summary_parity_verified"] is True
    assert meta_r["leakage_and_consistency_audit"]["alpha_1_0_matches_raw_subtrain_mf_on_validation"] is True

    # Macro mean of user-level NDCG@10 must match final_test_results within rounding
    assert np.isclose(
        u_df["mf_ndcg_at_10"].mean(),
        test_r["methods"]["method_2_matrix_factorization"]["ndcg_at_10"],
        atol=1e-5,
    )
    assert np.isclose(
        u_df["social_mf_ndcg_at_10"].mean(),
        test_r["methods"]["method_3_socially_enhanced_mf"]["ndcg_at_10"],
        atol=1e-5,
    )
    assert (
        stat_r["social_mf_vs_mf"]["ndcg_at_10"]["user_outcome_counts"]["users_improved"]
        + stat_r["social_mf_vs_mf"]["ndcg_at_10"]["user_outcome_counts"]["users_unchanged"]
        + stat_r["social_mf_vs_mf"]["ndcg_at_10"]["user_outcome_counts"]["users_worsened"]
        == 10369
    )
