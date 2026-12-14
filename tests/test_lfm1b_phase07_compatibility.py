"""Automated unit and regression tests for Phase 7 (LFM-1b Compatibility & Feasibility).

Verifies:
  1. Single-row canonical undirected edge list symmetrization, self-loop filtering,
     deduplication, and row-stochastic normalization (with zero-row isolation handling).
  2. Exact User-ID overlap, induced friendship edge accounting, connected-component
     calculation, and C3 friend-count subgroup bucketing.
  3. Memory and computational budget estimator positive bounds and dense-avoidance savings.
  4. Strict non-regression / immutability of completed First Dataset (HetRec 2011)
     Phase 6 verified metrics.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.config import REPORTS_DIR
from src.lfm1b.compatibility import (
    analyze_social_edgelist_and_overlap,
    build_symmetrized_friendship_matrices,
    classify_c3_friend_bucket,
    estimate_computational_footprint,
)


def test_classify_c3_friend_buckets() -> None:
    assert classify_c3_friend_bucket(0) == "no_usable_social_signal"
    assert classify_c3_friend_bucket(1) == "1-3_friends"
    assert classify_c3_friend_bucket(3) == "1-3_friends"
    assert classify_c3_friend_bucket(4) == "4-15_friends"
    assert classify_c3_friend_bucket(15) == "4-15_friends"
    assert classify_c3_friend_bucket(16) == "16+_friends"
    assert classify_c3_friend_bucket(226) == "16+_friends"
    with pytest.raises(ValueError):
        classify_c3_friend_bucket(-1)


def test_single_row_edgelist_symmetrization_and_overlap() -> None:
    # Master LFM-1b universe: 8 users
    master_uids = [10, 20, 30, 40, 50, 60, 70, 80]
    # Single-row canonical undirected edges + 1 self-loop + 1 duplicate row
    raw_edges = [
        (10, 20),
        (10, 20),  # duplicate row
        (20, 30),
        (30, 40),
        (50, 60),  # 60 will be outside interaction subset -> 50 becomes isolated matched user
        (70, 70),  # self-loop -> ignored
    ]
    # Interaction dataset contains 10, 20, 30, 40, 50, plus uncrawled user 80
    inter_uids = [10, 20, 30, 40, 50, 80]

    report = analyze_social_edgelist_and_overlap(raw_edges, master_uids, inter_uids)

    raw_info = report["raw_social_edgelist"]
    assert raw_info["total_rows"] == 6
    assert raw_info["self_loops"] == 1
    assert raw_info["duplicate_ordered_rows"] == 1
    assert raw_info["reciprocal_reverse_pairs_present"] == 0
    assert raw_info["storage_representation"] == "canonical_single_row_undirected"
    assert raw_info["unique_undirected_edges"] == 4
    assert raw_info["unique_social_users"] == 7
    assert raw_info["social_users_master_match_rate"] == pytest.approx(1.0)

    align = report["interaction_dataset_alignment"]
    assert align["interaction_users_total"] == 6
    assert align["interaction_users_master_match_rate"] == pytest.approx(1.0)
    assert align["matched_social_users"] == 5  # {10, 20, 30, 40, 50}
    assert align["induced_undirected_edges"] == 3  # (10,20), (20,30), (30,40)
    assert align["induced_directed_symmetric_entries"] == 6
    assert align["connected_matched_users_deg_ge_1"] == 4  # {10, 20, 30, 40}
    assert align["isolated_matched_users_deg_eq_0"] == 1  # {50}
    assert align["uncrawled_interaction_users"] == 1  # {80}

    topo = report["induced_topology"]
    assert topo["num_connected_components"] == 1
    assert topo["giant_component_users"] == 4
    assert topo["c3_friend_count_subgroups"] == {
        "1-3_friends": 4,
        "4-15_friends": 0,
        "16+_friends": 0,
        "no_usable_social_signal": 1,
    }


def test_build_symmetrized_friendship_matrices_properties() -> None:
    cohort_uids = [100, 200, 300, 400]  # 400 has no friends; 999 is outside cohort
    single_row_edges = [(100, 200), (100, 300), (200, 200), (300, 999)]

    adj, row_norm = build_symmetrized_friendship_matrices(cohort_uids, single_row_edges)

    assert adj.shape == (4, 4)
    assert row_norm.shape == (4, 4)
    assert (adj - adj.T).nnz == 0
    assert float(np.abs(adj.diagonal()).sum()) == 0.0
    assert float(np.abs(row_norm.diagonal()).sum()) == 0.0
    assert adj.nnz == 4  # 2 undirected edges -> 4 symmetric non-zeros

    row_sums = np.asarray(row_norm.sum(axis=1)).ravel()
    np.testing.assert_allclose(row_sums, np.array([1.0, 1.0, 1.0, 0.0]), atol=1e-12)
    assert row_norm[0, 1] == pytest.approx(0.5)
    assert row_norm[0, 2] == pytest.approx(0.5)
    assert row_norm[1, 0] == pytest.approx(1.0)
    assert row_norm[2, 0] == pytest.approx(1.0)


def test_computational_footprint_estimator() -> None:
    est = estimate_computational_footprint(
        n_users=10389,
        n_artists=250000,
        n_interactions_nnz=5000000,
        n_undirected_edges=65884,
        max_latent_k=100,
        score_batch_size=256,
    )
    assert est["csr_interaction_matrix_mb"] < 100.0
    assert est["estimated_total_working_ram_mb"] < 2500.0
    assert est["avoided_full_dense_matrix_mb"] > 20000.0
    assert est["estimated_total_working_ram_mb"] < 0.1 * est["avoided_full_dense_matrix_mb"]


def test_hetrec2011_phase06_verified_results_unchanged() -> None:
    p6_path: Path = (
        REPORTS_DIR
        / "phase_06_final_comparison"
        / "Phase_06_Final_Comparative_Summary.json"
    )
    assert p6_path.exists(), f"Missing Phase 6 summary file: {p6_path}"
    p6 = json.loads(p6_path.read_text(encoding="utf-8"))
    m = p6["three_methods_primary_warm_metrics"]

    assert m["method_1_popularity"]["precision_at_10"] == pytest.approx(0.069173, abs=1e-6)
    assert m["method_1_popularity"]["recall_at_10"] == pytest.approx(0.075586, abs=1e-6)
    assert m["method_1_popularity"]["ndcg_at_10"] == pytest.approx(0.081573, abs=1e-6)
    assert m["method_1_popularity"]["hit_rate_at_10"] == pytest.approx(0.390933, abs=1e-6)

    assert m["method_2_matrix_factorization"]["precision_at_10"] == pytest.approx(0.163787, abs=1e-6)
    assert m["method_2_matrix_factorization"]["recall_at_10"] == pytest.approx(0.180869, abs=1e-6)
    assert m["method_2_matrix_factorization"]["ndcg_at_10"] == pytest.approx(0.210075, abs=1e-6)
    assert m["method_2_matrix_factorization"]["hit_rate_at_10"] == pytest.approx(0.735467, abs=1e-6)

    assert m["method_3_socially_enhanced_mf"]["precision_at_10"] == pytest.approx(0.168533, abs=1e-6)
    assert m["method_3_socially_enhanced_mf"]["recall_at_10"] == pytest.approx(0.187766, abs=1e-6)
    assert m["method_3_socially_enhanced_mf"]["ndcg_at_10"] == pytest.approx(0.218773, abs=1e-6)
    assert m["method_3_socially_enhanced_mf"]["hit_rate_at_10"] == pytest.approx(0.746133, abs=1e-6)
