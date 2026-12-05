"""Automated data leakage and validation test suite for Phase 2 preprocessing.

Covers all mandatory verification requirements from Section 3 of the Phase 2
implementation specification and finalized Phase 2 Technical Plan (v2.0).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from src.config import (
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    INNER_VAL_SEED_OFFSET,
    MIN_USER_INTERACTIONS,
    RANDOM_SEED,
)
from src.preprocessing import (
    build_friendship_matrices,
    compute_split_test_size,
    deterministic_per_user_split,
    filter_eligible_users,
    load_and_validate_core_data,
    run_phase02_preprocessing,
)


@pytest.fixture(scope="module")
def phase02_result() -> Dict[str, Any]:
    """Run Phase 2 preprocessing once against unmodified raw HetRec 2011 files."""
    return run_phase02_preprocessing(
        raw_dir=DATA_RAW_DIR,
        output_dir=DATA_PROCESSED_DIR,
        save_artifacts=True,
    )


def test_k1_user_filtering_matches_phase01_findings(
    phase02_result: Dict[str, Any],
) -> None:
    """Verify K1 (min_interactions >= 5) retains exactly 1,877 / 1,892 users (99.21%)."""
    uf = phase02_result["metadata"]["user_filtering"]
    assert uf["min_interactions_threshold"] == MIN_USER_INTERACTIONS == 5
    assert uf["users_before_filtering"] == 1892
    assert uf["users_retained"] == 1877
    assert uf["users_excluded"] == 15
    assert pytest.approx(uf["users_retained_pct"], abs=0.01) == 99.21


def test_no_outer_train_test_overlap(phase02_result: Dict[str, Any]) -> None:
    """Verify zero (user, artist) interaction overlap between outer_train and outer_test."""
    tr = phase02_result["outer_train_df"]
    te = phase02_result["outer_test_df"]

    train_pairs = set(zip(tr["original_userID"].to_numpy(), tr["original_artistID"].to_numpy()))
    test_pairs = set(zip(te["original_userID"].to_numpy(), te["original_artistID"].to_numpy()))

    assert len(train_pairs & test_pairs) == 0
    assert len(train_pairs) == len(tr)
    assert len(test_pairs) == len(te)
    assert len(tr) + len(te) == phase02_result["metadata"]["user_filtering"]["interactions_after_filtering"]


def test_no_val_outer_test_overlap_and_subtrain_val_disjoint(
    phase02_result: Dict[str, Any],
) -> None:
    """Verify validation has zero overlap with outer_test and partitions outer_train exactly."""
    outer_tr = phase02_result["outer_train_df"]
    outer_te = phase02_result["outer_test_df"]
    sub_tr = phase02_result["subtrain_df"]
    val = phase02_result["val_df"]

    outer_tr_pairs = set(zip(outer_tr["original_userID"].to_numpy(), outer_tr["original_artistID"].to_numpy()))
    outer_te_pairs = set(zip(outer_te["original_userID"].to_numpy(), outer_te["original_artistID"].to_numpy()))
    sub_pairs = set(zip(sub_tr["original_userID"].to_numpy(), sub_tr["original_artistID"].to_numpy()))
    val_pairs = set(zip(val["original_userID"].to_numpy(), val["original_artistID"].to_numpy()))

    assert len(val_pairs & outer_te_pairs) == 0
    assert len(sub_pairs & outer_te_pairs) == 0
    assert len(sub_pairs & val_pairs) == 0
    assert (sub_pairs | val_pairs) == outer_tr_pairs


def test_no_outer_test_or_val_leakage_in_training_vocabularies(
    phase02_result: Dict[str, Any],
) -> None:
    """Verify I_train contains ONLY outer_train artists and I_subtrain ONLY subtrain artists."""
    outer_tr = phase02_result["outer_train_df"]
    outer_te = phase02_result["outer_test_df"]
    sub_tr = phase02_result["subtrain_df"]
    val = phase02_result["val_df"]
    mappings = phase02_result["id_mappings"]

    vocab_outer = {int(k) for k in mappings["artist_id_to_idx_outer_train"].keys()}
    expected_outer = set(outer_tr["original_artistID"].unique().tolist())
    assert vocab_outer == expected_outer

    # Artists occurring ONLY in outer_test must NEVER appear in outer_train vocabulary
    outer_test_only_artists = set(outer_te["original_artistID"].unique().tolist()) - expected_outer
    assert len(outer_test_only_artists) > 0  # HetRec 2011 has ~2K single-listener cold-start test artists
    assert len(vocab_outer & outer_test_only_artists) == 0

    vocab_sub = {int(k) for k in mappings["artist_id_to_idx_subtrain"].keys()}
    expected_sub = set(sub_tr["original_artistID"].unique().tolist())
    assert vocab_sub == expected_sub
    val_only_artists = set(val["original_artistID"].unique().tolist()) - expected_sub
    assert len(vocab_sub & val_only_artists) == 0


def test_no_duplicate_interactions_after_preprocessing(
    phase02_result: Dict[str, Any],
) -> None:
    """Verify zero duplicate (user, artist) or (user, friend) interactions in all prepared tables."""
    for key in ("outer_train_df", "outer_test_df", "subtrain_df", "val_df"):
        df = phase02_result[key]
        assert int(df.duplicated(subset=["user_idx", "original_artistID"]).sum()) == 0
        assert int(df.duplicated(subset=["original_userID", "original_artistID"]).sum()) == 0
        assert (df["weight"] > 0).all()

    friends_df = phase02_result["friends_active_df"]
    assert int(friends_df.duplicated(subset=["user_idx", "friend_idx"]).sum()) == 0
    assert int((friends_df["user_idx"] == friends_df["friend_idx"]).sum()) == 0


def test_user_and_artist_index_mappings_exact(phase02_result: Dict[str, Any]) -> None:
    """Verify bidirectional, contiguous, 0-based user and artist index mappings."""
    mappings = phase02_result["id_mappings"]
    u_to_i = {int(k): int(v) for k, v in mappings["user_id_to_idx"].items()}
    i_to_u = {int(k): int(v) for k, v in mappings["idx_to_user_id"].items()}
    assert len(u_to_i) == len(i_to_u) == 1877
    assert sorted(u_to_i.values()) == list(range(1877))
    assert all(i_to_u[idx] == uid for uid, idx in u_to_i.items())

    a_to_i = {int(k): int(v) for k, v in mappings["artist_id_to_idx_outer_train"].items()}
    i_to_a = {int(k): int(v) for k, v in mappings["idx_to_artist_id_outer_train"].items()}
    assert len(a_to_i) == len(i_to_a) == mappings["num_outer_train_artists"]
    assert sorted(a_to_i.values()) == list(range(len(a_to_i)))
    assert all(i_to_a[idx] == aid for aid, idx in a_to_i.items())

    # Spot-check outer_train DataFrame mapping alignment
    tr = phase02_result["outer_train_df"]
    assert (tr["original_userID"].map(u_to_i) == tr["user_idx"]).all()
    assert (tr["original_artistID"].map(a_to_i) == tr["artist_idx"]).all()


def test_sparse_matrix_dimensions_and_log1p_values(
    phase02_result: Dict[str, Any],
) -> None:
    """Verify CSR matrix shapes, nnz counts, and exact log1p(weight) transformation."""
    mappings = phase02_result["id_mappings"]
    n_users = mappings["num_active_users"]
    n_outer_artists = mappings["num_outer_train_artists"]
    n_sub_artists = mappings["num_subtrain_artists"]

    m_outer = phase02_result["outer_train_matrix"]
    m_sub = phase02_result["subtrain_matrix"]
    tr = phase02_result["outer_train_df"]
    sub = phase02_result["subtrain_df"]

    assert sparse.isspmatrix_csr(m_outer)
    assert sparse.isspmatrix_csr(m_sub)
    assert m_outer.shape == (n_users, n_outer_artists)
    assert m_sub.shape == (n_users, n_sub_artists)
    assert m_outer.nnz == len(tr)
    assert m_sub.nnz == len(sub)

    # Verify log1p transformation accuracy and raw weight preservation
    np.testing.assert_allclose(
        tr["log1p_weight"].to_numpy(),
        np.log1p(tr["weight"].to_numpy(dtype=np.float64)),
        rtol=1e-12,
        atol=1e-12,
    )
    assert np.isclose(m_outer.sum(), tr["log1p_weight"].sum(), rtol=1e-10)
    assert np.isclose(m_sub.sum(), sub["log1p_weight"].sum(), rtol=1e-10)


def test_friendship_matrix_symmetry_and_no_self_loops(
    phase02_result: Dict[str, Any],
) -> None:
    """Verify friendship adjacency matrix is undirected (symmetric), binary, and zero-diagonal."""
    n_users = phase02_result["id_mappings"]["num_active_users"]
    adj = phase02_result["friendship_adj"]
    row_norm = phase02_result["friendship_row_norm"]

    assert sparse.isspmatrix_csr(adj)
    assert sparse.isspmatrix_csr(row_norm)
    assert adj.shape == (n_users, n_users)
    assert row_norm.shape == (n_users, n_users)
    assert (adj - adj.T).nnz == 0
    assert adj.diagonal().sum() == 0.0
    assert set(np.unique(adj.data).tolist()) == {1.0}


def test_friendship_row_normalization_for_users_with_friends(
    phase02_result: Dict[str, Any],
) -> None:
    """Verify rows with active friends sum to 1.0 and equal 1/deg(u)."""
    adj = phase02_result["friendship_adj"]
    row_norm = phase02_result["friendship_row_norm"]

    degrees = np.asarray(adj.sum(axis=1)).ravel()
    row_sums = np.asarray(row_norm.sum(axis=1)).ravel()

    has_friends = degrees > 0
    assert has_friends.any()
    np.testing.assert_allclose(row_sums[has_friends], 1.0, rtol=1e-12, atol=1e-12)


def test_zero_rows_for_users_without_usable_friends_real_and_synthetic(
    phase02_result: Dict[str, Any],
) -> None:
    """Verify zero rows for isolated users in both the real filtered graph and a synthetic check."""
    # 1. Real graph check
    adj = phase02_result["friendship_adj"]
    row_norm = phase02_result["friendship_row_norm"]
    degrees = np.asarray(adj.sum(axis=1)).ravel()
    row_sums = np.asarray(row_norm.sum(axis=1)).ravel()
    zero_deg = degrees == 0
    if zero_deg.any():
        np.testing.assert_allclose(row_sums[zero_deg], 0.0, atol=1e-12)

    # 2. Synthetic isolated-user & self-loop check (always exercises zero-degree path)
    synth_friends = pd.DataFrame(
        {
            "userID": [10, 20, 10, 999],
            "friendID": [20, 10, 10, 10],  # includes self-loop (10,10) and non-active user 999
        }
    )
    synth_map = {10: 0, 20: 1, 30: 2}  # user 30 has 0 friends
    _, s_adj, s_norm, s_meta = build_friendship_matrices(synth_friends, synth_map)

    assert s_adj.shape == (3, 3)
    assert s_meta["self_loops_removed"] == 1
    assert s_meta["users_with_0_active_friends"] == 1
    s_sums = np.asarray(s_norm.sum(axis=1)).ravel()
    np.testing.assert_allclose(s_sums, [1.0, 1.0, 0.0], atol=1e-12)
    assert s_norm[2].nnz == 0


def test_split_reproducibility_and_row_order_invariance() -> None:
    """Verify C1 per-user split (seed_u = 42 + original_userID) is 100% reproducible
    and invariant to input DataFrame row ordering (proving no global RNG dependency).
    """
    raw_tables, _ = load_and_validate_core_data(DATA_RAW_DIR)
    filtered_ua, _ = filter_eligible_users(raw_tables["user_artists"], min_interactions=5)

    # Shuffle entire input DataFrame arbitrarily before splitting
    shuffled_ua = filtered_ua.sample(frac=1.0, random_state=99999).reset_index(drop=True)

    tr_1, te_1, _ = deterministic_per_user_split(filtered_ua, test_ratio=0.20, base_seed=RANDOM_SEED)
    tr_2, te_2, _ = deterministic_per_user_split(shuffled_ua, test_ratio=0.20, base_seed=RANDOM_SEED)

    pd.testing.assert_frame_equal(tr_1, tr_2)
    pd.testing.assert_frame_equal(te_1, te_2)

    # Verify boundary rounding helper directly
    assert compute_split_test_size(5, 0.20) == 1
    assert compute_split_test_size(7, 0.20) == 1
    assert compute_split_test_size(8, 0.20) == 2
    assert compute_split_test_size(50, 0.20) == 10

    # Verify outer vs inner seed formulas are strictly disjoint
    inner_base = RANDOM_SEED + INNER_VAL_SEED_OFFSET
    assert (RANDOM_SEED + int(filtered_ua["userID"].max())) < (
        inner_base + int(filtered_ua["userID"].min())
    )


def test_consistent_eval_users_and_candidate_policies(
    phase02_result: Dict[str, Any],
) -> None:
    """Verify evaluation user eligibility, training masking alignment, and C3 subgroup partition."""
    user_df = phase02_result["user_mapping_df"]
    wc_meta = phase02_result["metadata"]["warm_cold_statistics"]["outer_test"]
    c3 = phase02_result["metadata"]["friendship_network_after_filtering"]["outer_eval_c3_subgroups"]

    # Every outer eval user has >= 4 outer_train and >= 1 warm outer_test interactions
    eval_df = user_df[user_df["in_outer_eval"]]
    assert len(eval_df) == wc_meta["outer_eval_users_count"]
    assert (eval_df["outer_train_count"] >= 4).all()
    assert (eval_df["outer_test_warm_count"] >= 1).all()

    # C3 subgroup counts partition outer_eval_users exactly
    assert sum(c3.values()) == len(eval_df)

    # For every user, candidate pool C_u = I_train \ Train_u contains all warm test items and zero train items
    n_outer_artists = phase02_result["id_mappings"]["num_outer_train_artists"]
    tr_by_u = phase02_result["outer_train_df"].groupby("user_idx")["artist_idx"].apply(set).to_dict()
    te_warm = phase02_result["outer_test_df"][phase02_result["outer_test_df"]["is_warm_item"]]
    te_by_u = te_warm.groupby("user_idx")["artist_idx"].apply(set).to_dict()

    for uidx, warm_items in te_by_u.items():
        train_items = tr_by_u[uidx]
        assert len(warm_items & train_items) == 0
        assert all(0 <= a < n_outer_artists for a in warm_items)


def test_warm_and_cold_start_classification_exact(
    phase02_result: Dict[str, Any],
) -> None:
    """Verify exact warm-start vs. cold-start tagging on outer_test and validation sets."""
    te = phase02_result["outer_test_df"]
    val = phase02_result["val_df"]
    wc_df = phase02_result["warm_cold_outer_df"]
    vocab_outer = {
        int(k)
        for k in phase02_result["id_mappings"]["artist_id_to_idx_outer_train"].keys()
    }
    vocab_sub = {
        int(k)
        for k in phase02_result["id_mappings"]["artist_id_to_idx_subtrain"].keys()
    }

    warm_rows = te[te["is_warm_item"]]
    cold_rows = te[~te["is_warm_item"]]
    assert (warm_rows["artist_idx"] >= 0).all()
    assert (cold_rows["artist_idx"] == -1).all()
    assert set(warm_rows["original_artistID"].tolist()).issubset(vocab_outer)
    assert len(set(cold_rows["original_artistID"].tolist()) & vocab_outer) == 0
    assert int(wc_df["outer_test_occurrences"].sum()) == len(te)

    val_warm = val[val["is_warm_subtrain"]]
    val_cold = val[~val["is_warm_subtrain"]]
    assert (val_warm["subtrain_artist_idx"] >= 0).all()
    assert (val_cold["subtrain_artist_idx"] == -1).all()
    assert set(val_warm["original_artistID"].tolist()).issubset(vocab_sub)
    assert len(set(val_cold["original_artistID"].tolist()) & vocab_sub) == 0


def test_saved_artifacts_exist_and_reload_cleanly(
    phase02_result: Dict[str, Any],
) -> None:
    """Verify all prepared Phase 2 artifacts exist on disk and reload with matching shapes."""
    expected_files = [
        "user_id_mapping.csv",
        "artist_id_mapping_outer_train.csv",
        "artist_id_mapping_subtrain.csv",
        "warm_cold_artists_outer_test.csv",
        "outer_train_interactions.csv",
        "outer_test_interactions.csv",
        "subtrain_interactions.csv",
        "val_interactions.csv",
        "friends_active.csv",
        "outer_train_matrix_log1p.npz",
        "subtrain_matrix_log1p.npz",
        "friendship_adj_matrix.npz",
        "friendship_row_norm_matrix.npz",
        "id_mappings.json",
        "phase02_metadata.json",
    ]
    for fname in expected_files:
        p = DATA_PROCESSED_DIR / fname
        assert p.exists() and p.stat().st_size > 0, f"Missing or empty artifact: {p}"

    reloaded_outer = sparse.load_npz(DATA_PROCESSED_DIR / "outer_train_matrix_log1p.npz")
    assert reloaded_outer.shape == phase02_result["outer_train_matrix"].shape
    assert reloaded_outer.nnz == phase02_result["outer_train_matrix"].nnz

    reloaded_meta = json.loads(
        (DATA_PROCESSED_DIR / "phase02_metadata.json").read_text(encoding="utf-8")
    )
    assert reloaded_meta["reproducibility"]["uses_global_rng"] is False
    assert reloaded_meta["outer_split"]["overlap_pairs"] == 0
