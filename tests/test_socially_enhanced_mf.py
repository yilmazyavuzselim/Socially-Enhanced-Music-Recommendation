"""Automated unit and integration tests for Phase 5: Socially Enhanced Matrix Factorization.

Covers all 16 mandatory verification areas specified in Section 11:
  1. Exact raw social score calculation (A_tilde @ R_train).
  2. Training-only social score calculation (zero val/test leakage).
  3. Proper use of row-normalized friendship matrix (zero diagonal, connected sum=1, isolated sum=0).
  4. Candidate-only Min-Max MF score normalization.
  5. Candidate-only zero-preserving Max social score normalization.
  6. Zero maximum social score handling (g_max == 0 -> all candidates 0.0).
  7. Constant MF score safe normalization (s_max == s_min -> all candidates 0.5).
  8. Exact alpha fusion formula verification (FinalScore = alpha * NormMF + (1 - alpha) * NormSocial).
  9. Validation-only alpha selection & higher-alpha tie-breaking rule.
 10. Structural prevention of outer_test leakage during alpha selection.
 11. Exclusion of training-seen artists from recommendations.
 12. Candidate artist vocabulary preservation (I_train = 15,304).
 13. Deterministic ranking and ascending artist_idx tie-breaking.
 14. Graceful MF fallback for users without usable social signal (alpha > 0 vs alpha == 0.0).
 15. Exact consistency of alpha = 1.0 with Phase 4 MF rankings on both val and outer_test.
 16. Consistency between single-user, small-batch, and default-batch score fusion + paired stats check.
"""

from __future__ import annotations

import math
import os
import shutil
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from src.config import DATA_PROCESSED_DIR
from src.matrix_factorization import (
    PHASE04_DEFAULT_OUTPUT_DIR,
    REQUIRED_VALIDATION_ARTIFACTS,
    TrainedTruncatedSVDModel,
    load_phase02_outer_artifacts,
    load_phase02_validation_artifacts,
    load_phase04_mf_model,
)
from src.socially_enhanced_mf import (
    CANDIDATE_ALPHAS,
    REQUIRED_SOCIAL_ARTIFACTS,
    compute_fused_scores_for_user,
    compute_sparse_raw_social_matrix,
    generate_socially_enhanced_recommendations,
    load_and_verify_friendship_matrices,
    normalize_mf_scores_on_candidates,
    normalize_social_scores_on_candidates,
    run_paired_user_statistical_comparison,
    run_phase05_socially_enhanced_mf,
    select_alpha_on_validation,
)


def _resolve_phase02_dir() -> Path:
    env_dir = os.getenv("PHASE02_ARTIFACTS_DIR")
    return Path(env_dir) if env_dir else DATA_PROCESSED_DIR


def _resolve_phase04_dir() -> Path:
    env_dir = os.getenv("PHASE04_ARTIFACTS_DIR")
    return Path(env_dir) if env_dir else PHASE04_DEFAULT_OUTPUT_DIR


@pytest.fixture(scope="module")
def phase05_real_result(tmp_path_factory: pytest.TempPathFactory) -> Dict[str, Any]:
    """Run Phase 5 end-to-end once into an isolated temp directory (never mutates Phases 1-4)."""
    out_dir = tmp_path_factory.mktemp("phase05_test_outputs")
    return run_phase05_socially_enhanced_mf(
        phase02_artifacts_dir=_resolve_phase02_dir(),
        phase04_artifacts_dir=_resolve_phase04_dir(),
        output_dir=out_dir,
        candidate_alphas=CANDIDATE_ALPHAS,
        top_k=10,
        batch_size=256,
        save_outputs=True,
    )


def _make_toy_mf_model() -> TrainedTruncatedSVDModel:
    """Create a deterministic 3-user x 5-item MF model for exact hand-calculated tests."""
    # User 0: distinct MF scores across items
    # User 1: isolated user (0 friends) with distinct MF scores
    # User 2: constant MF scores across unseen candidates (triggers C2 0.5 fallback)
    user_factors = np.array(
        [
            [1.0, 2.0],
            [2.0, -1.0],
            [0.0, 0.0],
        ],
        dtype=np.float64,
    )
    item_components = np.array(
        [
            [0.5, 1.0, 2.0, 3.0, 4.0],
            [1.0, 0.5, 0.0, -0.5, 1.0],
        ],
        dtype=np.float64,
    )
    return TrainedTruncatedSVDModel(
        n_components=2,
        random_state=42,
        algorithm="randomized",
        n_iter=5,
        user_factors=user_factors,
        item_components=item_components,
        singular_values=np.array([3.0, 1.5], dtype=np.float64),
        explained_variance=np.array([1.0, 0.5], dtype=np.float64),
        explained_variance_ratio=np.array([0.4, 0.2], dtype=np.float64),
        user_id_to_idx={10: 0, 20: 1, 30: 2},
        idx_to_user_id={0: 10, 1: 20, 2: 30},
        artist_id_to_idx={100 + i: i for i in range(5)},
        idx_to_artist_id={i: 100 + i for i in range(5)},
        train_seen_artists_by_user={
            0: frozenset({0}),
            1: frozenset({1}),
            2: frozenset({0}),
        },
        metadata={},
    )


def test_social_score_calculation_and_train_only_isolation() -> None:
    """Tests 1 & 2: SocialScore_raw = A_tilde @ R_train matches exact friend-mean log1p(weight) from train ONLY."""
    # 3 users: user 0 is friends with users 1 and 2 (row 0 = [0, 0.5, 0.5]);
    # user 1 is friends with user 0 (row 1 = [1, 0, 0]); user 2 has 0 friends (row 2 = [0, 0, 0]).
    a_tilde = sparse.csr_matrix(
        np.array(
            [
                [0.0, 0.5, 0.5],
                [1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
    )
    r_train = sparse.csr_matrix(
        np.array(
            [
                [2.0, 0.0, 4.0, 0.0],
                [0.0, 6.0, 2.0, 0.0],
                [0.0, 2.0, 0.0, 8.0],
            ],
            dtype=np.float64,
        )
    )
    soc = compute_sparse_raw_social_matrix(a_tilde, r_train)
    assert sparse.isspmatrix_csr(soc)
    expected = np.array(
        [
            [0.0, 4.0, 1.0, 4.0],  # 0.5 * user1 + 0.5 * user2
            [2.0, 0.0, 4.0, 0.0],  # 1.0 * user0
            [0.0, 0.0, 0.0, 0.0],  # 0 friends -> all zeros
        ],
        dtype=np.float64,
    )
    np.testing.assert_allclose(soc.toarray(), expected, rtol=1e-12, atol=1e-12)

    # Mutating a separate test matrix never changes compute_sparse_raw_social_matrix(a_tilde, r_train)
    r_test = sparse.csr_matrix(np.full((3, 4), 999.0, dtype=np.float64))
    soc_clean = compute_sparse_raw_social_matrix(a_tilde, r_train)
    soc_leaked = compute_sparse_raw_social_matrix(a_tilde, r_train + r_test)
    np.testing.assert_allclose(soc_clean.toarray(), expected, rtol=1e-12, atol=1e-12)
    assert not np.allclose(soc_clean.toarray(), soc_leaked.toarray())


def test_friendship_matrix_loading_and_invariants() -> None:
    """Test 3: Real Phase 2 friendship matrices satisfy symmetry, zero diagonal, and exact row normalization."""
    info = load_and_verify_friendship_matrices(_resolve_phase02_dir(), n_users_expected=1877)
    ver = info["verification"]
    assert ver["shape"] == [1877, 1877]
    assert ver["nnz_directed_edges"] == 25218
    assert ver["undirected_edges"] == 12609
    assert ver["users_with_positive_degree"] == 1875
    assert ver["users_with_zero_degree"] == 2
    assert ver["zero_diagonal_verified"] is True
    assert ver["row_stochastic_for_connected_users_verified"] is True


def test_candidate_only_mf_and_social_normalizations_including_edge_cases() -> None:
    """Tests 4, 5, 6, 7: Verify candidate-only Min-Max MF (0.5 fallback) and Max Social (0.0 fallback)."""
    # Item 0 is seen in training (candidate_mask[0] = False) with huge values 999.0 that MUST NOT affect scaling!
    mask = np.array([False, True, True, True], dtype=bool)
    raw_mf = np.array([999.0, 2.0, 4.0, 6.0], dtype=np.float64)
    norm_mf, mf_stats = normalize_mf_scores_on_candidates(raw_mf, mask)
    assert np.isneginf(norm_mf[0])
    np.testing.assert_allclose(norm_mf[1:], [0.0, 0.5, 1.0], rtol=1e-12, atol=1e-12)
    assert mf_stats["zero_range_fallback"] is False

    # Constant MF score edge case (s_max == s_min -> 0.5 fallback)
    const_mf = np.array([999.0, 3.0, 3.0, 3.0], dtype=np.float64)
    norm_const, const_stats = normalize_mf_scores_on_candidates(const_mf, mask)
    assert np.isneginf(norm_const[0])
    np.testing.assert_allclose(norm_const[1:], [0.5, 0.5, 0.5], rtol=1e-12, atol=1e-12)
    assert const_stats["zero_range_fallback"] is True

    # Social Max normalization preserving 0 -> 0 (ignoring seen item 0 even if raw_soc[0] == 500!)
    raw_soc = np.array([500.0, 0.0, 2.5, 5.0], dtype=np.float64)
    norm_soc, soc_stats = normalize_social_scores_on_candidates(raw_soc, mask)
    assert np.isneginf(norm_soc[0])
    np.testing.assert_allclose(norm_soc[1:], [0.0, 0.5, 1.0], rtol=1e-12, atol=1e-12)
    assert soc_stats["zero_social_signal"] is False

    # Zero max social score on unseen candidates (even when seen item 0 has positive friend score!)
    zero_unseen_soc = np.array([500.0, 0.0, 0.0, 0.0], dtype=np.float64)
    norm_zero_soc, zero_stats = normalize_social_scores_on_candidates(zero_unseen_soc, mask)
    assert np.isneginf(norm_zero_soc[0])
    np.testing.assert_allclose(norm_zero_soc[1:], [0.0, 0.0, 0.0], rtol=1e-12, atol=1e-12)
    assert zero_stats["zero_social_signal"] is True


def test_alpha_fusion_formula_exactness() -> None:
    """Test 8: Verify FinalScore(u,i) = alpha * NormalizedMF(u,i) + (1 - alpha) * NormalizedSocial(u,i)."""
    raw_mf = np.array([100.0, 10.0, 20.0, 30.0], dtype=np.float64)   # unseen [1,2,3] -> norm_mf = [0.0, 0.5, 1.0]
    raw_soc = np.array([50.0, 4.0, 0.0, 2.0], dtype=np.float64)     # unseen [1,2,3] -> norm_soc = [1.0, 0.0, 0.5]

    fused_08, _ = compute_fused_scores_for_user(raw_mf, raw_soc, seen_artist_indices={0}, alpha=0.8)
    assert np.isneginf(fused_08[0])
    expected_08 = [0.8 * 0.0 + 0.2 * 1.0, 0.8 * 0.5 + 0.2 * 0.0, 0.8 * 1.0 + 0.2 * 0.5]
    np.testing.assert_allclose(fused_08[1:], expected_08, rtol=1e-12, atol=1e-12)

    fused_00, _ = compute_fused_scores_for_user(raw_mf, raw_soc, seen_artist_indices={0}, alpha=0.0)
    np.testing.assert_allclose(fused_00[1:], [1.0, 0.0, 0.5], rtol=1e-12, atol=1e-12)

    fused_10, _ = compute_fused_scores_for_user(raw_mf, raw_soc, seen_artist_indices={0}, alpha=1.0)
    np.testing.assert_allclose(fused_10[1:], [0.0, 0.5, 1.0], rtol=1e-12, atol=1e-12)

    with pytest.raises(ValueError, match="alpha must lie in"):
        compute_fused_scores_for_user(raw_mf, raw_soc, seen_artist_indices={0}, alpha=1.2)
    with pytest.raises(ValueError, match="alpha must lie in"):
        compute_fused_scores_for_user(raw_mf, raw_soc, seen_artist_indices={0}, alpha=-0.1)


def test_validation_alpha_selection_and_higher_alpha_tie_break() -> None:
    """Test 9: Alpha is selected strictly on validation; exact ties prefer HIGHER alpha (less social intervention)."""
    toy_mf = _make_toy_mf_model()
    # Zero friendship matrix -> social scores are 0 for all users -> every alpha > 0 gives identical rankings!
    zero_friends = sparse.csr_matrix((3, 3), dtype=np.float64)
    subtrain_mat = sparse.csr_matrix(
        ([1.0, 1.0, 1.0], ([0, 1, 2], [0, 1, 0])), shape=(3, 5), dtype=np.float64
    )
    val_df = pd.DataFrame(
        {
            "user_idx": [0, 1],
            "subtrain_artist_idx": [4, 0],
            "is_warm_subtrain": [True, True],
        }
    )
    u_map = pd.DataFrame({"user_idx": [0, 1, 2], "in_val_eval": [True, True, False]})

    sel = select_alpha_on_validation(
        subtrain_mf_model=toy_mf,
        friendship_row_norm=zero_friends,
        subtrain_matrix=subtrain_mat,
        val_df=val_df,
        user_mapping_df=u_map,
        candidate_alphas=[0.2, 0.5, 0.8, 1.0],
        top_k=2,
    )
    # Since all alpha in {0.2, 0.5, 0.8, 1.0} tie with identical NDCG, highest alpha = 1.0 MUST win!
    assert sel["selected_alpha"] == 1.0


def test_no_outer_test_leakage_during_alpha_selection(tmp_path: Path) -> None:
    """Test 10: Prove validation alpha selection runs in an isolated folder where outer_test does NOT exist."""
    src_dir = _resolve_phase02_dir()
    isolated_dir = tmp_path / "isolated_phase05_val"
    isolated_dir.mkdir(parents=True, exist_ok=True)

    needed = set(REQUIRED_VALIDATION_ARTIFACTS) | set(REQUIRED_SOCIAL_ARTIFACTS)
    for fname in needed:
        shutil.copy2(src_dir / fname, isolated_dir / fname)

    assert not (isolated_dir / "outer_test_interactions.csv").exists()
    assert not (isolated_dir / "outer_train_matrix_log1p.npz").exists()

    val_art = load_phase02_validation_artifacts(isolated_dir)
    soc_info = load_and_verify_friendship_matrices(isolated_dir, n_users_expected=1877)
    assert val_art["outer_test_accessed"] is False
    assert soc_info["friendship_row_norm"].nnz == 25218


def test_exclusion_of_training_artists_and_vocabulary_preservation(
    phase05_real_result: Dict[str, Any],
) -> None:
    """Tests 11 & 12: Zero training-seen artists recommended; all items belong to I_train (15,304)."""
    out_art = load_phase02_outer_artifacts(_resolve_phase02_dir())
    vocab_set = set(out_art["artist_mapping_outer_df"]["artist_idx"].astype(int).tolist())
    assert len(vocab_set) == 15304

    train_by_u = (
        out_art["outer_train_df"]
        .groupby("user_idx")["artist_idx"]
        .apply(set)
        .to_dict()
    )
    cold_orig_ids = set(
        out_art["outer_test_df"][~out_art["outer_test_df"]["is_warm_item"]][
            "original_artistID"
        ].tolist()
    )
    idx_to_orig = {
        int(k): int(v)
        for k, v in out_art["id_mappings"]["idx_to_artist_id_outer_train"].items()
    }

    for uidx, rec_list in phase05_real_result["recommendations_primary"].items():
        assert len(rec_list) == 10
        assert len(set(rec_list)) == 10
        assert len(set(rec_list) & train_by_u[uidx]) == 0
        assert all(a in vocab_set for a in rec_list)
        assert all(idx_to_orig[a] not in cold_orig_ids for a in rec_list)


def test_deterministic_tie_breaking_and_no_social_signal_fallback() -> None:
    """Tests 13 & 14: Verify ascending artist_idx tie-breaking, MF fallback (alpha > 0), and pure-0 behavior (alpha == 0)."""
    toy_mf = _make_toy_mf_model()
    # User 1 has 0 friends -> social row is all zeros
    soc_csr = sparse.csr_matrix(
        np.array(
            [
                [0.0, 1.0, 2.0, 0.0, 1.0],
                [0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
    )
    direct_mf_recs = toy_mf.recommend_top_k([0, 1, 2], k=3)

    # For alpha = 0.7 > 0, isolated User 1 MUST fall back 100% identically to MF ranking!
    recs_07 = generate_socially_enhanced_recommendations(
        toy_mf, soc_csr, [0, 1, 2], alpha=0.7, k=3
    )
    assert recs_07[1] == direct_mf_recs[1]

    # For alpha = 0.0 (social-only diagnostic), isolated User 1 (seen={1}) gets all 0.0 scores on {0,2,3,4}
    # -> MUST break ties deterministically by ascending artist_idx: [0, 2, 3] (NOT secret MF fallback!)
    recs_00 = generate_socially_enhanced_recommendations(
        toy_mf, soc_csr, [1, 2], alpha=0.0, k=3
    )
    assert recs_00[1] == [0, 2, 3]
    assert recs_00[2] == [1, 2, 3]  # User 2 seen={0} -> ascending [1, 2, 3]


def test_alpha_1_0_consistency_with_phase04_and_batch_invariance(
    phase05_real_result: Dict[str, Any],
) -> None:
    """Tests 15 & 16: Verify 100% consistency with Phase 4 MF at alpha=1.0, batch invariance, and paired stats."""
    summary = phase05_real_result["summary"]
    val_sel = summary["validation_alpha_selection"]
    checks = summary["leakage_and_consistency_checks"]

    assert len(val_sel["alpha_grid_results"]) == 14
    assert val_sel["alpha_1_0_exact_rec_match_with_subtrain_mf"] is True
    assert checks["check_8_alpha_1_0_matches_phase04_mf_100pct"] is True
    assert checks["check_9_no_social_signal_users_fallback_to_mf_for_alpha_gt_0"] is True
    assert checks["check_10_deterministic_and_batch_size_invariant"] is True

    # Direct multi-batch consistency check (batch_size=1 vs batch_size=9 vs batch_size=256)
    p4_model = load_phase04_mf_model(_resolve_phase04_dir() / "model")
    soc_info = load_and_verify_friendship_matrices(_resolve_phase02_dir(), n_users_expected=1877)
    out_art = load_phase02_outer_artifacts(_resolve_phase02_dir())
    soc_csr = compute_sparse_raw_social_matrix(
        soc_info["friendship_row_norm"], out_art["outer_train_matrix"]
    )

    sample_u = [0, 1, 2, 10, 25, 100, 690, 1277, 1430, 1874]
    alpha_star = float(summary["selected_alpha_final_test"])
    r_b1 = generate_socially_enhanced_recommendations(
        p4_model, soc_csr, sample_u, alpha=alpha_star, k=10, batch_size=1
    )
    r_b9 = generate_socially_enhanced_recommendations(
        p4_model, soc_csr, sample_u, alpha=alpha_star, k=10, batch_size=9
    )
    r_b256 = generate_socially_enhanced_recommendations(
        p4_model, soc_csr, sample_u, alpha=alpha_star, k=10, batch_size=256
    )
    assert r_b1 == r_b9 == r_b256

    # Verify paired statistical helper handles both positive-gain and exact-zero-diff inputs cleanly
    toy_df_a = pd.DataFrame(
        {
            "user_idx": [0, 1, 2, 3],
            "precision_at_k": [0.2, 0.3, 0.1, 0.4],
            "recall_at_k": [0.2, 0.3, 0.1, 0.4],
            "ndcg_at_k": [0.25, 0.35, 0.15, 0.45],
            "hits_at_k": [2, 3, 1, 4],
        }
    )
    toy_df_b = pd.DataFrame(
        {
            "user_idx": [0, 1, 2, 3],
            "precision_at_k": [0.1, 0.2, 0.1, 0.3],
            "recall_at_k": [0.1, 0.2, 0.1, 0.3],
            "ndcg_at_k": [0.15, 0.25, 0.15, 0.35],
            "hits_at_k": [1, 2, 1, 3],
        }
    )
    stat_res = run_paired_user_statistical_comparison(toy_df_a, toy_df_b, n_bootstrap=500, random_seed=42)
    assert math.isclose(
        stat_res["primary_metric_ndcg_at_10"]["mean_signed_diff"], 0.075, abs_tol=1e-9
    )
    assert stat_res["primary_metric_ndcg_at_10"]["wilcoxon_signed_rank"]["users_improved_count"] == 3
    assert stat_res["primary_metric_ndcg_at_10"]["wilcoxon_signed_rank"]["users_unchanged_count"] == 1

    stat_zero = run_paired_user_statistical_comparison(toy_df_a, toy_df_a, n_bootstrap=200, random_seed=42)
    assert stat_zero["primary_metric_ndcg_at_10"]["mean_signed_diff"] == 0.0
    assert stat_zero["primary_metric_ndcg_at_10"]["wilcoxon_signed_rank"]["p_value"] == 1.0

    # Confirm all 11 programmatic Phase 5 checks passed on the real run
    for k_name, val in checks.items():
        if k_name.startswith("check_"):
            assert val is True, f"Phase 5 check failed: {k_name}"
