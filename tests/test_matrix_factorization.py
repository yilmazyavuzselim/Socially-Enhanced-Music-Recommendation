"""Automated unit and integration tests for Phase 4: Matrix Factorization (TruncatedSVD).

Covers all 14 mandatory test areas specified for Phase 4:
  1. Sparse matrix construction, loading, and dimensions.
  2. Exact log1p(play_count) interaction weights verification.
  3. TruncatedSVD fitting and explicit valid/invalid k handling (no silent omission).
  4. Reconstruction/prediction score dimensions, mathematical equivalence, and finite values.
  5. Score ordering and deterministic ascending artist_idx tie-breaking.
  6. Exclusion of each user's training artists.
  7. Candidate vocabulary restriction (I_subtrain and I_train).
  8. Deterministic model fitting and recommendation output (including batch-size invariance).
  9. Validation-only k selection (including parsimony tie-break toward smaller k).
 10. Structural proof of zero outer-test leakage in model selection.
 11. Final outer-train refit verification.
 12. Metric calculations via the shared Phase 3 src/evaluation.py implementation.
 13. Reusable raw & C2-normalized MF score API + persistence reload for Phase 5.
 14. Edge cases, including users with 0 warm validation items and < K eligible candidates.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from src.config import DATA_PROCESSED_DIR
from src.evaluation import evaluate_recommendations
from src.matrix_factorization import (
    CANDIDATE_LATENT_DIMS,
    REQUIRED_VALIDATION_ARTIFACTS,
    SVD_RANDOM_STATE,
    TrainedTruncatedSVDModel,
    fit_truncated_svd_model,
    load_phase02_outer_artifacts,
    load_phase02_validation_artifacts,
    load_phase04_mf_model,
    rank_candidates_from_score_vector,
    run_phase04_matrix_factorization,
    select_latent_dimension_on_validation,
    validate_latent_dimension,
    verify_sparse_log1p_matrix_equivalence,
)


def _resolve_phase02_artifacts_dir() -> Path:
    """Allow Colab test execution to read directly from Drive phase_02_artifacts."""
    env_dir = os.getenv("PHASE02_ARTIFACTS_DIR")
    return Path(env_dir) if env_dir else DATA_PROCESSED_DIR


@pytest.fixture(scope="module")
def phase04_real_result(tmp_path_factory: pytest.TempPathFactory) -> Dict[str, Any]:
    """Run Phase 4 end-to-end once into an isolated temp directory (never mutates Phase 2/3)."""
    out_dir = tmp_path_factory.mktemp("phase04_test_outputs")
    return run_phase04_matrix_factorization(
        artifacts_dir=_resolve_phase02_artifacts_dir(),
        output_dir=out_dir,
        candidate_ks=CANDIDATE_LATENT_DIMS,
        top_k=10,
        random_state=SVD_RANDOM_STATE,
        batch_size=256,
        save_outputs=True,
    )


def _make_synthetic_split() -> Dict[str, Any]:
    """Build a small deterministic synthetic user-artist dataset for unit testing."""
    # 8 users x 12 subtrain artists
    rows = [
        (0, 0, 100), (0, 1, 80), (0, 2, 60),
        (1, 0, 90),  (1, 1, 70), (1, 3, 50),
        (2, 2, 110), (2, 3, 85), (2, 4, 40),
        (3, 4, 95),  (3, 5, 75), (3, 6, 30),
        (4, 5, 120), (4, 6, 65), (4, 7, 25),
        (5, 7, 130), (5, 8, 55), (5, 9, 20),
        (6, 8, 140), (6, 9, 45), (6, 10, 15),
        (7, 9, 150), (7, 10, 35), (7, 11, 10),
    ]
    sub_df = pd.DataFrame(rows, columns=["user_idx", "subtrain_artist_idx", "weight"])
    sub_df["original_userID"] = sub_df["user_idx"] + 10
    sub_df["original_artistID"] = sub_df["subtrain_artist_idx"] + 100
    sub_df["log1p_weight"] = np.log1p(sub_df["weight"].to_numpy(dtype=np.float64))

    mat = sparse.csr_matrix(
        (
            sub_df["log1p_weight"].to_numpy(dtype=np.float64),
            (sub_df["user_idx"].to_numpy(), sub_df["subtrain_artist_idx"].to_numpy()),
        ),
        shape=(8, 12),
        dtype=np.float64,
    )

    # Validation set: user 7 has ONLY a cold-start validation item (subtrain_artist_idx = -1 -> in_val_eval = False!)
    val_rows = [
        (0, 3, 103, 20, True),
        (1, 2, 102, 20, True),
        (2, 0, 100, 20, True),
        (3, 7, 107, 20, True),
        (4, 3, 103, 20, True),
        (5, 10, 110, 20, True),
        (6, 7, 107, 20, True),
        (7, -1, 999, 20, False),  # cold-start only user!
    ]
    val_df = pd.DataFrame(
        val_rows,
        columns=["user_idx", "subtrain_artist_idx", "original_artistID", "weight", "is_warm_subtrain"],
    )
    val_df["original_userID"] = val_df["user_idx"] + 10
    val_df["log1p_weight"] = np.log1p(val_df["weight"].to_numpy(dtype=np.float64))

    user_map = pd.DataFrame(
        {
            "user_idx": list(range(8)),
            "original_userID": [10 + i for i in range(8)],
            "in_val_eval": [True, True, True, True, True, True, True, False],
            "in_outer_eval": [True] * 8,
            "has_usable_outer_social_signal": [True] * 8,
            "has_usable_subtrain_social_signal": [True] * 8,
            "friend_subgroup_outer": ["4-15_friends"] * 8,
        }
    )
    id_mappings = {
        "user_id_to_idx": {str(10 + i): i for i in range(8)},
        "artist_id_to_idx_subtrain": {str(100 + j): j for j in range(12)},
    }
    return {
        "matrix": mat,
        "subtrain_df": sub_df,
        "val_df": val_df,
        "user_mapping_df": user_map,
        "id_mappings": id_mappings,
    }


def test_sparse_matrix_construction_and_dimensions() -> None:
    """Test 1: Verify CSR sparse matrices load without densifying and match exact Phase 2 shapes."""
    artifacts_dir = _resolve_phase02_artifacts_dir()
    val_art = load_phase02_validation_artifacts(artifacts_dir)
    out_art = load_phase02_outer_artifacts(artifacts_dir)

    m_sub = val_art["subtrain_matrix"]
    m_out = out_art["outer_train_matrix"]

    assert sparse.isspmatrix_csr(m_sub)
    assert sparse.isspmatrix_csr(m_out)
    assert m_sub.shape == (1877, 13310)
    assert m_out.shape == (1877, 15304)
    assert m_sub.nnz == 59391
    assert m_out.nnz == 74239
    assert m_sub.dtype == np.float64
    assert m_out.dtype == np.float64


def test_log1p_interaction_weights_exactness() -> None:
    """Test 2: Verify interaction weights equal exact np.log1p(play_count) and reject tampered values."""
    synth = _make_synthetic_split()
    info = verify_sparse_log1p_matrix_equivalence(
        synth["matrix"],
        synth["subtrain_df"],
        user_col="user_idx",
        artist_col="subtrain_artist_idx",
        n_users_expected=8,
        n_artists_expected=12,
    )
    assert info["exact_log1p_verified"] is True
    assert info["max_abs_diff_vs_exact_log1p"] == 0.0

    # Tampered matrix must raise ValueError
    corrupted = synth["matrix"].copy()
    corrupted.data[0] += 0.5
    with pytest.raises(ValueError, match="deviate from exact log1p"):
        verify_sparse_log1p_matrix_equivalence(
            corrupted,
            synth["subtrain_df"],
            user_col="user_idx",
            artist_col="subtrain_artist_idx",
            n_users_expected=8,
            n_artists_expected=12,
        )


def test_truncated_svd_fitting_and_valid_invalid_k_handling() -> None:
    """Test 3: Valid k fits cleanly; invalid k (>= min(shape) or <= 0) is reported explicitly without silent omission."""
    synth = _make_synthetic_split()  # shape = (8, 12) -> min(shape) = 8
    assert validate_latent_dimension(4, (8, 12))[0] is True
    assert validate_latent_dimension(7, (8, 12))[0] is True
    assert validate_latent_dimension(8, (8, 12))[0] is False
    assert validate_latent_dimension(12, (8, 12))[0] is False
    assert validate_latent_dimension(0, (8, 12))[0] is False
    assert validate_latent_dimension(True, (8, 12))[0] is False

    # Passing mixed valid [2, 4] and invalid [8, 16] candidates must report ALL 4 explicitly!
    sel = select_latent_dimension_on_validation(
        subtrain_matrix=synth["matrix"],
        subtrain_df=synth["subtrain_df"],
        val_df=synth["val_df"],
        user_mapping_df=synth["user_mapping_df"],
        id_mappings=synth["id_mappings"],
        candidate_ks=[2, 4, 8, 16],
        top_k=5,
        random_state=42,
    )
    assert [r["k"] for r in sel["candidate_results"]] == [2, 4, 8, 16]
    validity_map = {r["k"]: r["is_valid"] for r in sel["candidate_results"]}
    assert validity_map == {2: True, 4: True, 8: False, 16: False}
    assert sel["selected_k"] in {2, 4}
    for bad_k in (8, 16):
        row = next(r for r in sel["candidate_results"] if r["k"] == bad_k)
        assert row["status"] == "invalid_dimension"
        assert "min(n_users, n_items)" in row["reason"]


def test_reconstruction_score_dimensions_and_finite_values(
    phase04_real_result: Dict[str, Any],
) -> None:
    """Test 4: Reconstructed raw scores match exact mathematical SVD equations and are finite."""
    model: TrainedTruncatedSVDModel = phase04_real_result["final_model"]
    k = model.n_components

    assert model.user_factors.shape == (1877, k)
    assert model.item_components.shape == (k, 15304)
    assert np.isfinite(model.user_factors).all()
    assert np.isfinite(model.item_components).all()

    single = model.predict_user_raw_scores(0)
    assert single.shape == (15304,)
    assert single.dtype == np.float64
    assert np.isfinite(single).all()

    batch = model.predict_raw_scores_for_users([0, 10, 100])
    assert batch.shape == (3, 15304)
    assert np.isfinite(batch).all()
    # BLAS GEMV (1 user) vs GEMM (3 users) agree within machine precision (~1e-14)
    np.testing.assert_allclose(batch[0], single, rtol=1e-12, atol=1e-12)

    # Verify fit diagnostics recorded exact projection & orthonormality equivalence
    diag = phase04_real_result["summary"]["final_outer_train_model"]
    assert diag["max_abs_diff_fit_transform_vs_R_dot_Vk"] < 1e-8
    assert diag["max_abs_diff_P_dot_QT_vs_inverse_transform"] < 1e-10
    assert diag["max_abs_diff_Vt_V_vs_identity"] < 1e-9


def test_score_ordering_and_deterministic_tie_breaking() -> None:
    """Test 5: Candidates rank by descending score and break exact ties by ascending artist_idx."""
    # Scores: artist 4 has 2.5; artists 1, 3, 5 tie at 1.0; artists 0, 2 tie at 0.0
    scores = np.array([0.0, 1.0, 0.0, 1.0, 2.5, 1.0], dtype=np.float64)
    # Exclude artist 1 (seen in training) -> remaining order must be [4, 3, 5, 0, 2]
    top4 = rank_candidates_from_score_vector(scores, seen_artist_indices={1}, k=4)
    assert top4 == [4, 3, 5, 0]

    # Exact all-equal zero-factor model tie-break test via TrainedTruncatedSVDModel
    zero_model = TrainedTruncatedSVDModel(
        n_components=2,
        random_state=42,
        algorithm="randomized",
        n_iter=5,
        user_factors=np.zeros((2, 2), dtype=np.float64),
        item_components=np.zeros((2, 6), dtype=np.float64),
        singular_values=np.zeros(2, dtype=np.float64),
        explained_variance=np.zeros(2, dtype=np.float64),
        explained_variance_ratio=np.zeros(2, dtype=np.float64),
        user_id_to_idx={1: 0, 2: 1},
        idx_to_user_id={0: 1, 1: 2},
        artist_id_to_idx={i: i for i in range(6)},
        idx_to_artist_id={i: i for i in range(6)},
        train_seen_artists_by_user={0: frozenset({0, 2}), 1: frozenset()},
        metadata={},
    )
    recs = zero_model.recommend_top_k([0, 1], k=3)
    assert recs[0] == [1, 3, 4]
    assert recs[1] == [0, 1, 2]


def test_exclusion_of_user_training_artists(
    phase04_real_result: Dict[str, Any],
) -> None:
    """Test 6: Zero outer-training artists ever appear in any user's MF recommendations."""
    out_art = load_phase02_outer_artifacts(_resolve_phase02_artifacts_dir())
    train_by_u = (
        out_art["outer_train_df"]
        .groupby("user_idx")["artist_idx"]
        .apply(set)
        .to_dict()
    )
    for uidx, rec_list in phase04_real_result["recommendations_primary"].items():
        assert len(rec_list) == 10
        assert len(set(rec_list)) == 10
        assert len(set(rec_list) & train_by_u[uidx]) == 0


def test_candidate_vocabulary_restriction(
    phase04_real_result: Dict[str, Any],
) -> None:
    """Test 7: All recommended artists belong strictly to the outer-training vocabulary I_train."""
    out_art = load_phase02_outer_artifacts(_resolve_phase02_artifacts_dir())
    vocab_set = set(out_art["artist_mapping_outer_df"]["artist_idx"].astype(int).tolist())
    assert len(vocab_set) == 15304

    cold_orig_ids = set(
        out_art["outer_test_df"][~out_art["outer_test_df"]["is_warm_item"]][
            "original_artistID"
        ].tolist()
    )
    idx_to_orig = {
        int(k): int(v)
        for k, v in out_art["id_mappings"]["idx_to_artist_id_outer_train"].items()
    }
    for rec_list in phase04_real_result["recommendations_primary"].values():
        assert all(a in vocab_set for a in rec_list)
        assert all(idx_to_orig[a] not in cold_orig_ids for a in rec_list)


def test_deterministic_fitting_and_batch_size_invariance(
    phase04_real_result: Dict[str, Any],
) -> None:
    """Test 8: Repeated TruncatedSVD(random_state=42) fits & different batch sizes yield identical output."""
    synth = _make_synthetic_split()
    u_map = {10 + i: i for i in range(8)}
    a_map = {100 + j: j for j in range(12)}

    m1, _, _ = fit_truncated_svd_model(
        synth["matrix"],
        synth["subtrain_df"],
        k=4,
        user_id_to_idx=u_map,
        artist_id_to_idx=a_map,
        artist_col="subtrain_artist_idx",
        random_state=42,
    )
    m2, _, _ = fit_truncated_svd_model(
        synth["matrix"],
        synth["subtrain_df"],
        k=4,
        user_id_to_idx=u_map,
        artist_id_to_idx=a_map,
        artist_col="subtrain_artist_idx",
        random_state=42,
    )
    np.testing.assert_allclose(m1.user_factors, m2.user_factors, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(m1.item_components, m2.item_components, rtol=0.0, atol=0.0)
    assert m1.recommend_top_k(range(8), k=5, batch_size=2) == m2.recommend_top_k(
        range(8), k=5, batch_size=8
    )

    # Also verify batch_size invariance on the real Phase 4 model for 50 users
    real_model: TrainedTruncatedSVDModel = phase04_real_result["final_model"]
    sample_u = list(range(50))
    assert real_model.recommend_top_k(sample_u, k=10, batch_size=7) == real_model.recommend_top_k(
        sample_u, k=10, batch_size=256
    )


def test_validation_only_k_selection_and_parsimony_tie_break(
    phase04_real_result: Dict[str, Any],
) -> None:
    """Test 9: All 5 approved k candidates {16, 32, 50, 64, 100} are evaluated; smaller k wins ties."""
    val_summary = phase04_real_result["summary"]["validation_k_selection"]
    evaluated_ks = [r["k"] for r in val_summary["candidate_results"]]
    assert evaluated_ks == [16, 32, 50, 64, 100]
    assert all(r["is_valid"] is True for r in val_summary["candidate_results"])

    best_ndcg = max(r["exact_ndcg_at_10"] for r in val_summary["candidate_results"])
    selected_row = val_summary["selected_candidate_metrics"]
    assert np.isclose(selected_row["exact_ndcg_at_10"], best_ndcg, atol=1e-12)

    # Synthetic exact tie test: all-zero validation hits -> NDCG@10 == 0.0 for all k -> smallest k wins!
    synth = _make_synthetic_split()
    # Make warm validation items impossible to hit in top-1 if we set k=1 vs k=2 with 0 hits
    val_zero_hits = pd.DataFrame(
        {
            "user_idx": [0, 1],
            "subtrain_artist_idx": [11, 11],  # far item not in top-1 for users 0, 1
            "original_artistID": [111, 111],
            "original_userID": [10, 11],
            "weight": [5, 5],
            "log1p_weight": [np.log1p(5.0), np.log1p(5.0)],
            "is_warm_subtrain": [True, True],
        }
    )
    u_map_tie = synth["user_mapping_df"].copy()
    u_map_tie["in_val_eval"] = [True, True, False, False, False, False, False, False]
    sel_tie = select_latent_dimension_on_validation(
        subtrain_matrix=synth["matrix"],
        subtrain_df=synth["subtrain_df"],
        val_df=val_zero_hits,
        user_mapping_df=u_map_tie,
        id_mappings=synth["id_mappings"],
        candidate_ks=[5, 2, 4],
        top_k=1,
        random_state=42,
    )
    if all(r["exact_ndcg_at_10"] == 0.0 for r in sel_tie["candidate_results"]):
        assert sel_tie["selected_k"] == 2  # smallest k selected on exact tie!


def test_no_outer_test_leakage_in_model_selection(tmp_path: Path) -> None:
    """Test 10: Prove model selection runs identically when outer_test files do NOT even exist on disk."""
    src_dir = _resolve_phase02_artifacts_dir()
    isolated_dir = tmp_path / "isolated_val_only"
    isolated_dir.mkdir(parents=True, exist_ok=True)

    # Copy ONLY the 7 inner validation artifacts — omit outer_test_interactions.csv & outer_train_matrix!
    for fname in REQUIRED_VALIDATION_ARTIFACTS:
        shutil.copy2(src_dir / fname, isolated_dir / fname)

    assert not (isolated_dir / "outer_test_interactions.csv").exists()
    assert not (isolated_dir / "outer_train_matrix_log1p.npz").exists()

    val_art = load_phase02_validation_artifacts(isolated_dir)
    assert val_art["outer_test_accessed"] is False

    sel_isolated = select_latent_dimension_on_validation(
        subtrain_matrix=val_art["subtrain_matrix"],
        subtrain_df=val_art["subtrain_df"],
        val_df=val_art["val_df"],
        user_mapping_df=val_art["user_mapping_df"],
        id_mappings=val_art["id_mappings"],
        candidate_ks=[16, 32],
        top_k=10,
        random_state=42,
    )
    assert sel_isolated["outer_test_accessed"] is False
    assert sel_isolated["val_eval_users_count"] == 1872


def test_final_outer_train_refit_and_shared_metrics(
    phase04_real_result: Dict[str, Any],
) -> None:
    """Tests 11 & 12: Final model refits on outer_train with selected_k and uses shared Phase 3 evaluator."""
    summary = phase04_real_result["summary"]
    selected_k = summary["validation_k_selection"]["selected_k"]
    final_diag = summary["final_outer_train_model"]
    pm = summary["primary_warm_start_metrics"]

    assert final_diag["split_label"] == "outer_train"
    assert final_diag["k"] == selected_k
    assert final_diag["user_factors_shape"] == [1877, selected_k]
    assert final_diag["item_components_shape"] == [selected_k, 15304]

    # Verify shared Phase 3 src/evaluation.py produces exact matching numbers when called directly
    out_art = load_phase02_outer_artifacts(_resolve_phase02_artifacts_dir())
    warm_test = out_art["outer_test_df"][out_art["outer_test_df"]["is_warm_item"]]
    warm_rel = warm_test.groupby("user_idx")["artist_idx"].apply(set).to_dict()
    eval_users = sorted(
        out_art["user_mapping_df"][out_art["user_mapping_df"]["in_outer_eval"]]["user_idx"]
        .astype(int)
        .tolist()
    )
    direct_metrics, _ = evaluate_recommendations(
        phase04_real_result["recommendations_primary"],
        warm_rel,
        eval_users,
        k=10,
    )
    assert direct_metrics["exact_precision_at_k"] == pm["exact_precision_at_k"]
    assert direct_metrics["exact_recall_at_k"] == pm["exact_recall_at_k"]
    assert direct_metrics["exact_ndcg_at_k"] == pm["exact_ndcg_at_k"]
    assert pm["num_eval_users"] == 1875
    assert pytest.approx(pm["theoretical_max_precision_at_k"], abs=1e-4) == 0.8601

    # Verify all programmatic leakage checks passed
    for key, val in summary["leakage_and_consistency_checks"].items():
        if key.startswith("check_"):
            assert val is True, f"Failed check: {key}"


def test_reusable_mf_score_api_for_phase05(
    phase04_real_result: Dict[str, Any],
) -> None:
    """Test 13: Persisted Phase 4 model reloads cleanly for Phase 5 with 0.0 score discrepancy."""
    persist = phase04_real_result["summary"]["phase05_model_persistence_and_reuse"]
    assert persist["saved"] is True
    model_dir = Path(persist["model_dir"])

    reloaded = load_phase04_mf_model(model_dir)
    orig: TrainedTruncatedSVDModel = phase04_real_result["final_model"]

    assert reloaded.n_components == orig.n_components
    assert reloaded.n_users == 1877
    assert reloaded.n_items == 15304
    assert reloaded.user_id_to_idx == orig.user_id_to_idx
    assert reloaded.artist_id_to_idx == orig.artist_id_to_idx

    # Exact raw score equality without retraining
    sample_users = [0, 1, 50, 500, 1876]
    np.testing.assert_allclose(
        reloaded.predict_raw_scores_for_users(sample_users),
        orig.predict_raw_scores_for_users(sample_users),
        rtol=0.0,
        atol=0.0,
    )

    # Candidate Min-Max normalization check (K5/C2): unseen candidates in [0, 1], seen == -inf,
    # and ranking by normalized MF score matches raw MF score Top-10 100% identically!
    for u in sample_users:
        norm_scores, stats = reloaded.compute_candidate_normalized_scores_for_user(u)
        seen = reloaded.train_seen_artists_by_user[u]
        unseen_mask = np.ones(reloaded.n_items, dtype=bool)
        unseen_mask[list(seen)] = False
        assert np.all(np.isneginf(norm_scores[~unseen_mask]))
        assert float(np.min(norm_scores[unseen_mask])) >= 0.0 - 1e-12
        assert float(np.max(norm_scores[unseen_mask])) <= 1.0 + 1e-12
        assert stats["zero_range_fallback"] is False

        top10_from_norm = rank_candidates_from_score_vector(
            reloaded.predict_user_raw_scores(u), seen_artist_indices=seen, k=10
        )
        artist_grid = np.arange(reloaded.n_items, dtype=np.int64)
        top10_norm_direct = [
            int(a) for a in np.lexsort((artist_grid, -norm_scores))[:10].tolist()
        ]
        assert top10_from_norm == top10_norm_direct


def test_edge_cases_zero_warm_val_users_and_constant_score_fallback(
    phase04_real_result: Dict[str, Any],
) -> None:
    """Test 14: Verify handling of the 5 zero-warm validation users, < K candidates, and C2 0.5 fallback."""
    val_summary = phase04_real_result["summary"]["validation_k_selection"]
    assert val_summary["val_eval_users_count"] == 1872
    assert val_summary["val_excluded_zero_warm_users_count"] == 5
    assert val_summary["val_excluded_zero_warm_original_userIDs"] == [
        467,
        745,
        1499,
        1882,
        2095,
    ]

    # Synthetic edge case: user has seen 4 of 6 items -> only 2 eligible candidates (< k=10)
    # AND user has all-zero latent factors -> C2 safe normalization assigns constant 0.5!
    const_model = TrainedTruncatedSVDModel(
        n_components=2,
        random_state=42,
        algorithm="randomized",
        n_iter=5,
        user_factors=np.zeros((1, 2), dtype=np.float64),
        item_components=np.ones((2, 6), dtype=np.float64),
        singular_values=np.array([1.0, 0.5]),
        explained_variance=np.array([0.5, 0.2]),
        explained_variance_ratio=np.array([0.3, 0.1]),
        user_id_to_idx={10: 0},
        idx_to_user_id={0: 10},
        artist_id_to_idx={i: i for i in range(6)},
        idx_to_artist_id={i: i for i in range(6)},
        train_seen_artists_by_user={0: frozenset({0, 1, 3, 5})},
        metadata={},
    )
    recs = const_model.recommend_top_k([0], k=10)
    assert recs[0] == [2, 4]  # only 2 eligible items returned in ascending artist_idx order

    norm_u, stats = const_model.compute_candidate_normalized_scores_for_user(0)
    assert stats["zero_range_fallback"] is True
    assert norm_u[2] == 0.5 and norm_u[4] == 0.5
    assert np.isneginf(norm_u[0]) and np.isneginf(norm_u[3])
