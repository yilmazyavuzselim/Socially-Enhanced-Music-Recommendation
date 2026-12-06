"""Automated unit and integration tests for Phase 3: Popularity Baseline & Evaluation.

Covers every mandatory test category specified for Phase 3:
  1. Unique listener count calculation.
  2. log1p(play_count) tie-break calculation.
  3. Ascending artist_idx final tie-break.
  4. Training-only popularity calculation and leakage prevention.
  5. Exclusion of each user's outer-training artists.
  6. Candidate vocabulary restriction (I_train only).
  7. Deterministic recommendation output across repeated runs.
  8. Precision@10, Recall@10, and NDCG@10 correctness, including edge cases.
  9. Handling users with fewer than 10 relevant warm-start test artists.
 10. Consistency of evaluation users and split with Phase 2 saved artifacts.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import pytest

from src.config import DATA_PROCESSED_DIR
from src.evaluation import (
    dcg_at_k,
    evaluate_by_c3_subgroups,
    evaluate_recommendations,
    idcg_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from src.popularity import (
    compute_popularity_ranking,
    generate_popularity_recommendations,
    load_phase02_artifacts,
    run_phase03_popularity_baseline,
)


def _resolve_phase02_artifacts_dir() -> Path:
    """Allow Colab test execution to point directly at Drive phase_02_artifacts (read-only)."""
    env_dir = os.getenv("PHASE02_ARTIFACTS_DIR")
    return Path(env_dir) if env_dir else DATA_PROCESSED_DIR


@pytest.fixture(scope="module")
def phase03_real_result() -> Dict[str, Any]:
    """Run Phase 3 popularity baseline once against the saved Phase 2 artifacts (no disk writes)."""
    return run_phase03_popularity_baseline(
        artifacts_dir=_resolve_phase02_artifacts_dir(),
        output_dir=None,
        k=10,
        save_outputs=False,
    )


def _make_synthetic_artist_mapping(n_artists: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "artist_idx": list(range(n_artists)),
            "original_artistID": [100 + i for i in range(n_artists)],
            "artist_name": [f"Artist_{i}" for i in range(n_artists)],
        }
    )


def test_unique_listener_count_primary_ranking() -> None:
    """Test 1: Artists are ranked primarily by descending unique_listeners_train."""
    artist_map = _make_synthetic_artist_mapping(4)
    # Artist 2: 3 unique users (tiny weights)
    # Artist 0: 2 unique users (huge weights — still MUST rank below Artist 2!)
    # Artist 3: 1 unique user
    # Artist 1: 0 unique users
    outer_train = pd.DataFrame(
        {
            "user_idx": [0, 1, 2, 0, 1, 2],
            "artist_idx": [2, 2, 2, 0, 0, 3],
            "weight": [1, 1, 1, 50000, 50000, 999999],
        }
    )
    ranking = compute_popularity_ranking(outer_train, artist_map)

    assert ranking["artist_idx"].tolist() == [2, 0, 3, 1]
    assert ranking["unique_listeners_train"].tolist() == [3, 2, 1, 0]
    assert ranking["popularity_rank"].tolist() == [1, 2, 3, 4]


def test_log1p_play_count_first_tie_breaker() -> None:
    """Test 2: Ties in unique_listeners_train break by descending sum(log1p(play_count))."""
    artist_map = _make_synthetic_artist_mapping(3)
    # All three artists have exactly 2 unique listeners:
    # Artist 0: weights [1, 1000] -> sum(log1p) = ln(2) + ln(1001) ~= 7.6019
    # Artist 1: weights [100, 100] -> sum(log1p) = 2 * ln(101) ~= 9.2302 (HIGHER log1p sum despite lower raw sum 200 vs 1001!)
    # Artist 2: weights [5, 5] -> sum(log1p) = 2 * ln(6) ~= 3.5835
    outer_train = pd.DataFrame(
        {
            "user_idx": [0, 1, 0, 1, 0, 1],
            "artist_idx": [0, 0, 1, 1, 2, 2],
            "weight": [1, 1000, 100, 100, 5, 5],
        }
    )
    ranking = compute_popularity_ranking(outer_train, artist_map)

    # Specifically verifies sum(log1p(weight)) — NOT raw weight sum — governs tie-breaking!
    assert ranking["artist_idx"].tolist() == [1, 0, 2]
    assert np.isclose(
        ranking.loc[0, "sum_log1p_weight"], 2.0 * math.log1p(100), rtol=1e-12
    )
    assert np.isclose(
        ranking.loc[1, "sum_log1p_weight"],
        math.log1p(1) + math.log1p(1000),
        rtol=1e-12,
    )
    assert np.isclose(
        ranking.loc[2, "sum_log1p_weight"], 2.0 * math.log1p(5), rtol=1e-12
    )


def test_ascending_artist_idx_final_tie_breaker() -> None:
    """Test 3: Exact ties in both unique_listeners_train and sum(log1p) break by ascending artist_idx."""
    # Deliberately supply artist_mapping_df in reverse order to confirm explicit artist_idx ordering
    artist_map = pd.DataFrame(
        {
            "artist_idx": [5, 2, 0, 4, 1, 3],
            "original_artistID": [50, 20, 10, 40, 15, 30],
            "artist_name": [f"A{i}" for i in [5, 2, 0, 4, 1, 3]],
        }
    )
    # Artists 5, 2, 0 all have 2 listeners with identical weights [10, 20] -> order must be 0, 2, 5
    # Artists 4, 1, 3 all have 1 listener with identical weight [7] -> order must be 1, 3, 4
    outer_train = pd.DataFrame(
        {
            "user_idx": [0, 1, 0, 1, 0, 1, 2, 2, 2],
            "artist_idx": [5, 5, 2, 2, 0, 0, 4, 1, 3],
            "weight": [20, 10, 10, 20, 10, 20, 7, 7, 7],
        }
    )
    ranking = compute_popularity_ranking(outer_train, artist_map)

    assert ranking["artist_idx"].tolist() == [0, 2, 5, 1, 3, 4]


def test_training_only_popularity_and_leakage_prevention(
    phase03_real_result: Dict[str, Any],
) -> None:
    """Test 4: Popularity uses OUTER TRAIN only; val/test data never enters calculations."""
    artifacts = load_phase02_artifacts(_resolve_phase02_artifacts_dir())
    outer_train_df = artifacts["outer_train_df"]
    artist_map_df = artifacts["artist_mapping_df"]
    ranking_df = phase03_real_result["ranking_df"]

    # 1. Total summed listener counts equal exact outer_train interaction row count (74,239)
    assert int(ranking_df["unique_listeners_train"].sum()) == len(outer_train_df) == 74239
    assert np.isclose(
        float(ranking_df["sum_log1p_weight"].sum()),
        float(np.log1p(outer_train_df["weight"].to_numpy(dtype=np.float64)).sum()),
        rtol=1e-11,
        atol=1e-11,
    )

    # 2. Row-order invariance: shuffling outer_train rows yields identical ranking & float sums
    shuffled_train = outer_train_df.sample(frac=1.0, random_state=12345).reset_index(
        drop=True
    )
    ranking_shuffled = compute_popularity_ranking(shuffled_train, artist_map_df)
    pd.testing.assert_frame_equal(ranking_df, ranking_shuffled)

    # 3. Synthetic leakage proof: adding test/val rows to a separate DataFrame does not affect
    #    compute_popularity_ranking(outer_train_only), whereas including test rows WOULD change it.
    s_map = _make_synthetic_artist_mapping(3)
    s_train = pd.DataFrame({"user_idx": [0, 1, 2], "artist_idx": [0, 0, 1], "weight": [10, 10, 5]})
    s_test = pd.DataFrame({"user_idx": [0, 1, 2, 3], "artist_idx": [2, 2, 2, 2], "weight": [999, 999, 999, 999]})
    r_clean = compute_popularity_ranking(s_train, s_map)
    r_leaked = compute_popularity_ranking(pd.concat([s_train, s_test], ignore_index=True), s_map)
    assert r_clean["artist_idx"].tolist()[0] == 0
    assert r_clean.set_index("artist_idx").loc[2, "unique_listeners_train"] == 0
    assert r_leaked["artist_idx"].tolist()[0] == 2  # confirms test would have polluted if leaked


def test_exclusion_of_user_training_artists(
    phase03_real_result: Dict[str, Any],
) -> None:
    """Test 5: No recommended artist ever appears in the target user's outer-training history."""
    # Synthetic exact exclusion verification
    s_map = _make_synthetic_artist_mapping(15)
    # Global popularity order: 0, 1, 2, ..., 14 via strictly decreasing weights for 1 listener each
    s_train = pd.DataFrame(
        {
            "user_idx": [0] * 15,
            "artist_idx": list(range(15)),
            "weight": [1000 - i * 50 for i in range(15)],
        }
    )
    # Add user 1 who already listened to top artists {0, 1, 3, 5}
    u1_train = pd.DataFrame(
        {"user_idx": [1, 1, 1, 1], "artist_idx": [0, 1, 3, 5], "weight": [10, 10, 10, 10]}
    )
    combined_train = pd.concat([s_train, u1_train], ignore_index=True)
    ranking = compute_popularity_ranking(combined_train, s_map)
    # Top 4 are {0, 1, 3, 5} (2 listeners each), followed by 2, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14
    recs = generate_popularity_recommendations(ranking, combined_train, [0, 1], k=10)
    assert recs[0] == []  # user 0 listened to all 15 artists -> 0 eligible remaining
    assert recs[1] == [2, 4, 6, 7, 8, 9, 10, 11, 12, 13]
    assert len(set(recs[1]) & {0, 1, 3, 5}) == 0

    # Real HetRec 2011 Phase 3 verification across all 1,875 primary eval users
    artifacts = load_phase02_artifacts(_resolve_phase02_artifacts_dir())
    train_by_user = (
        artifacts["outer_train_df"]
        .groupby("user_idx")["artist_idx"]
        .apply(set)
        .to_dict()
    )
    for uidx, rec_list in phase03_real_result["recommendations_primary"].items():
        assert len(set(rec_list) & train_by_user[uidx]) == 0
        assert len(rec_list) == 10
        assert len(set(rec_list)) == 10


def test_candidate_vocabulary_restriction(
    phase03_real_result: Dict[str, Any],
) -> None:
    """Test 6: Every recommended artist belongs strictly to the outer-training vocabulary I_train."""
    artifacts = load_phase02_artifacts(_resolve_phase02_artifacts_dir())
    vocab_set = set(artifacts["artist_mapping_df"]["artist_idx"].astype(int).tolist())
    n_vocab = int(artifacts["id_mappings"]["num_outer_train_artists"])
    assert len(vocab_set) == n_vocab == 15304

    cold_orig_ids = set(
        artifacts["outer_test_df"][~artifacts["outer_test_df"]["is_warm_item"]][
            "original_artistID"
        ].tolist()
    )
    idx_to_orig = {
        int(k): int(v)
        for k, v in artifacts["id_mappings"]["idx_to_artist_id_outer_train"].items()
    }

    for rec_list in phase03_real_result["recommendations_primary"].values():
        assert all(a in vocab_set for a in rec_list)
        assert all(idx_to_orig[a] not in cold_orig_ids for a in rec_list)


def test_deterministic_recommendation_output() -> None:
    """Test 7: Repeated runs produce 100% bit-identical rankings, recommendations, and metrics."""
    artifacts_dir = _resolve_phase02_artifacts_dir()
    run1 = run_phase03_popularity_baseline(
        artifacts_dir=artifacts_dir, output_dir=None, k=10, save_outputs=False
    )
    run2 = run_phase03_popularity_baseline(
        artifacts_dir=artifacts_dir, output_dir=None, k=10, save_outputs=False
    )

    pd.testing.assert_frame_equal(run1["ranking_df"], run2["ranking_df"])
    assert run1["recommendations_primary"] == run2["recommendations_primary"]
    pd.testing.assert_frame_equal(
        run1["per_user_metrics_df"], run2["per_user_metrics_df"]
    )
    assert (
        run1["summary"]["primary_warm_start_metrics"]["exact_precision_at_k"]
        == run2["summary"]["primary_warm_start_metrics"]["exact_precision_at_k"]
    )
    assert (
        run1["summary"]["primary_warm_start_metrics"]["exact_recall_at_k"]
        == run2["summary"]["primary_warm_start_metrics"]["exact_recall_at_k"]
    )
    assert (
        run1["summary"]["primary_warm_start_metrics"]["exact_ndcg_at_k"]
        == run2["summary"]["primary_warm_start_metrics"]["exact_ndcg_at_k"]
    )


def test_precision_recall_ndcg_correctness_and_edge_cases() -> None:
    """Test 8: Hand-verified Precision@10, Recall@10, and NDCG@10 calculations & edge cases."""
    rec = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19]

    # Case A: Zero hits
    rel_none = {99, 100, 101}
    assert precision_at_k(rec, rel_none, k=10) == 0.0
    assert recall_at_k(rec, rel_none, k=10) == 0.0
    assert ndcg_at_k(rec, rel_none, k=10) == 0.0

    # Case B: Perfect 10/10 hits when |T_u| == 10
    rel_all10 = set(rec)
    assert precision_at_k(rec, rel_all10, k=10) == 1.0
    assert recall_at_k(rec, rel_all10, k=10) == 1.0
    assert math.isclose(ndcg_at_k(rec, rel_all10, k=10), 1.0, rel_tol=1e-12)

    # Case C: Single relevant item at rank 1 vs rank 10 (verifying rank sensitivity of NDCG)
    assert precision_at_k(rec, {10}, k=10) == 0.1
    assert recall_at_k(rec, {10}, k=10) == 1.0
    assert math.isclose(ndcg_at_k(rec, {10}, k=10), 1.0, rel_tol=1e-12)

    assert precision_at_k(rec, {19}, k=10) == 0.1
    assert recall_at_k(rec, {19}, k=10) == 1.0
    expected_rank10_ndcg = (1.0 / math.log2(11.0)) / (1.0 / math.log2(2.0))
    assert math.isclose(
        ndcg_at_k(rec, {19}, k=10), expected_rank10_ndcg, rel_tol=1e-12
    )

    # Case D: Two hits at rank 2 and rank 5 out of 4 relevant items
    rel_4 = {11, 14, 88, 99}
    expected_dcg = (1.0 / math.log2(3.0)) + (1.0 / math.log2(6.0))
    expected_idcg = sum(1.0 / math.log2(r + 1.0) for r in range(1, 5))
    assert math.isclose(dcg_at_k(rec, rel_4, k=10), expected_dcg, rel_tol=1e-12)
    assert math.isclose(idcg_at_k(4, k=10), expected_idcg, rel_tol=1e-12)
    assert math.isclose(precision_at_k(rec, rel_4, k=10), 0.2, rel_tol=1e-12)
    assert math.isclose(recall_at_k(rec, rel_4, k=10), 0.5, rel_tol=1e-12)
    assert math.isclose(
        ndcg_at_k(rec, rel_4, k=10), expected_dcg / expected_idcg, rel_tol=1e-12
    )

    # Case E: More than 10 relevant items (e.g. 15 relevant, 10 recommended all hit -> P=1, R=10/15, NDCG=1)
    rel_15 = set(rec) | {20, 21, 22, 23, 24}
    assert precision_at_k(rec, rel_15, k=10) == 1.0
    assert math.isclose(recall_at_k(rec, rel_15, k=10), 10.0 / 15.0, rel_tol=1e-12)
    assert math.isclose(ndcg_at_k(rec, rel_15, k=10), 1.0, rel_tol=1e-12)

    # Case F: Defensive error guards (duplicate recommended item or empty relevant set)
    with pytest.raises(ValueError, match="Duplicate items"):
        precision_at_k([1, 1, 2], {1}, k=3)
    with pytest.raises(ValueError, match="0 eligible relevant"):
        recall_at_k(rec, set(), k=10)
    with pytest.raises(ValueError, match="0 eligible relevant"):
        ndcg_at_k(rec, set(), k=10)


def test_handling_users_with_fewer_than_10_warm_test_artists() -> None:
    """Test 9: Users with 1..9 warm test items use denominator 10 for P@10, |T_u| for R@10, min(10,|T_u|) for IDCG."""
    # User 0: |T_0| = 3 relevant items, all 3 placed at ranks 1, 2, 3
    #   -> Precision@10 = 3/10 = 0.30 (theoretical max = 0.30), Recall@10 = 3/3 = 1.0, NDCG@10 = 1.0
    # User 1: |T_1| = 2 relevant items, 1 hit at rank 4
    #   -> Precision@10 = 1/10 = 0.10 (theoretical max = 0.20), Recall@10 = 1/2 = 0.50,
    #      NDCG@10 = (1/log2(5)) / (1/log2(2) + 1/log2(3))
    # User 2: |T_2| = 10 relevant items, 5 hits at ranks 1..5
    #   -> Precision@10 = 5/10 = 0.50 (theoretical max = 1.00), Recall@10 = 5/10 = 0.50
    recs = {
        0: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        1: [10, 11, 12, 13, 14, 15, 16, 17, 18, 19],
        2: [20, 21, 22, 23, 24, 25, 26, 27, 28, 29],
    }
    rels = {
        0: {0, 1, 2},
        1: {13, 999},
        2: {20, 21, 22, 23, 24, 100, 101, 102, 103, 104},
    }
    summary, per_user = evaluate_recommendations(recs, rels, [0, 1, 2], k=10)

    assert summary["num_eval_users"] == 3
    assert summary["users_with_lt_k_relevant"] == 2
    assert summary["users_with_ge_k_relevant"] == 1
    assert math.isclose(summary["mean_relevant_items"], (3 + 2 + 10) / 3.0, rel_tol=1e-6)
    assert math.isclose(
        summary["theoretical_max_precision_at_k"], (0.3 + 0.2 + 1.0) / 3.0, rel_tol=1e-6
    )

    u0 = per_user.set_index("user_idx").loc[0]
    assert math.isclose(u0["precision_at_k"], 0.3, rel_tol=1e-12)
    assert math.isclose(u0["recall_at_k"], 1.0, rel_tol=1e-12)
    assert math.isclose(u0["ndcg_at_k"], 1.0, rel_tol=1e-12)

    u1 = per_user.set_index("user_idx").loc[1]
    expected_u1_ndcg = (1.0 / math.log2(5.0)) / (1.0 / math.log2(2.0) + 1.0 / math.log2(3.0))
    assert math.isclose(u1["precision_at_k"], 0.1, rel_tol=1e-12)
    assert math.isclose(u1["recall_at_k"], 0.5, rel_tol=1e-12)
    assert math.isclose(u1["ndcg_at_k"], expected_u1_ndcg, rel_tol=1e-12)

    # Also verify C3 subgroup aggregation sums cleanly
    u_map = pd.DataFrame(
        {
            "user_idx": [0, 1, 2],
            "friend_subgroup_outer": ["1-3_friends", "1-3_friends", "4-15_friends"],
        }
    )
    c3_dict, _ = evaluate_by_c3_subgroups(per_user, u_map, k=10)
    assert c3_dict["1-3_friends"]["user_count"] == 2
    assert c3_dict["4-15_friends"]["user_count"] == 1


def test_consistency_of_eval_users_and_split_with_phase02(
    phase03_real_result: Dict[str, Any],
) -> None:
    """Test 10: Phase 3 evaluation users, split counts, cold-start stats, and checks match Phase 2."""
    artifacts = load_phase02_artifacts(_resolve_phase02_artifacts_dir())
    p2_meta = artifacts["phase02_metadata"]
    summary = phase03_real_result["summary"]
    pm = summary["primary_warm_start_metrics"]
    cs = summary["cold_start_test_report"]
    checks = summary["leakage_and_consistency_checks"]

    # Exact Phase 2 alignment
    assert summary["dataset_and_split"]["active_users_total"] == 1877
    assert pm["num_eval_users"] == 1875
    assert pm["num_eval_users"] == p2_meta["warm_cold_statistics"]["outer_test"]["outer_eval_users_count"]
    assert pm["users_with_lt_k_relevant"] == 1097
    assert pm["users_with_ge_k_relevant"] == 778
    assert pytest.approx(pm["mean_relevant_items"], abs=1e-4) == 8.6011
    assert pytest.approx(pm["theoretical_max_precision_at_k"], abs=1e-4) == 0.8601

    # Separate cold-start reporting matches Phase 2 exactly
    assert cs["cold_start_test_interactions"] == 2435
    assert cs["warm_test_interactions"] == 16127
    assert cs["total_outer_test_interactions"] == 18562
    assert cs["distinct_test_artists_cold_start"] == 2313
    assert cs["excluded_zero_warm_original_userIDs"] == [745, 1847]
    assert cs["cold_start_excluded_from_primary_metrics"] is True

    # C3 subgroup partition sums to 1,875 and matches Phase 2 counts
    c3 = summary["c3_friend_subgroup_metrics_warm"]
    assert sum(v["user_count"] for v in c3.values()) == 1875
    p2_c3 = p2_meta["friendship_network_after_filtering"]["outer_eval_c3_subgroups"]
    for grp, expected_cnt in p2_c3.items():
        assert c3[grp]["user_count"] == expected_cnt

    # All 9 programmatic leakage/consistency checks must pass
    for key, val in checks.items():
        if key.startswith("check_"):
            assert val is True, f"Leakage/consistency check failed: {key}"

    # Sanity bounds on primary warm-start metrics
    assert 0.0 < pm["precision_at_10"] <= pm["theoretical_max_precision_at_k"]
    assert 0.0 < pm["recall_at_10"] <= 1.0
    assert 0.0 < pm["ndcg_at_10"] <= 1.0
