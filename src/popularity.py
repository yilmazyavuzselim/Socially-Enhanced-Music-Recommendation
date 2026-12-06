"""Phase 3: Popularity-Based Recommendation Baseline (Method 1 — Approved Decision K4).

Strictly follows the finalized Phase 2 Technical Plan (v2.0):
  - Consumes existing Phase 2 processed artifacts read-only without recreating or
    altering any Phase 2 split, ID mapping, or historical report.
  - Computes artist popularity exclusively from OUTER TRAIN interactions:
      1. Primary ranking criterion: unique_listeners_train (descending)
      2. First tie-breaker: sum(log1p(play_count)) across outer_train (descending)
      3. Second tie-breaker: artist_idx (ascending)
  - Generates deterministic per-user Top-10 recommendations by starting from the
    global ranking, excluding all artists in that user's outer-train history, and
    returning the first 10 remaining eligible artists within I_train.
  - Evaluates macro-averaged Precision@10, Recall@10, and NDCG@10 on warm-start
    outer-test relevance across the 1,875 primary evaluation users, while reporting
    cold-start test interactions and secondary unfiltered test metrics separately.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd

from src.config import DATA_PROCESSED_DIR, REPORTS_DIR
from src.evaluation import (
    evaluate_by_c3_subgroups,
    evaluate_recommendations,
    evaluate_secondary_unfiltered_test,
)

TOP_K: int = 10
PHASE03_REPORT_DIR: Path = REPORTS_DIR / "phase_03_popularity"
PHASE03_DEFAULT_OUTPUT_DIR: Path = DATA_PROCESSED_DIR / "phase_03_popularity"

REQUIRED_PHASE02_ARTIFACTS: Tuple[str, ...] = (
    "outer_train_interactions.csv",
    "outer_test_interactions.csv",
    "user_id_mapping.csv",
    "artist_id_mapping_outer_train.csv",
    "warm_cold_artists_outer_test.csv",
    "id_mappings.json",
    "phase02_metadata.json",
)


def load_phase02_artifacts(
    artifacts_dir: Path = DATA_PROCESSED_DIR,
) -> Dict[str, Any]:
    """Load and validate existing Phase 2 artifacts (strictly read-only)."""
    artifacts_dir = Path(artifacts_dir)
    for fname in REQUIRED_PHASE02_ARTIFACTS:
        fpath = artifacts_dir / fname
        if not fpath.exists() or fpath.stat().st_size == 0:
            raise FileNotFoundError(
                f"Required Phase 2 artifact missing or empty: {fpath}"
            )

    outer_train_df = pd.read_csv(
        artifacts_dir / "outer_train_interactions.csv",
        dtype={
            "user_idx": "int64",
            "artist_idx": "int64",
            "original_userID": "int64",
            "original_artistID": "int64",
            "weight": "int64",
            "log1p_weight": "float64",
        },
    )
    outer_test_df = pd.read_csv(
        artifacts_dir / "outer_test_interactions.csv",
        dtype={
            "user_idx": "int64",
            "artist_idx": "int64",
            "original_userID": "int64",
            "original_artistID": "int64",
            "weight": "int64",
            "log1p_weight": "float64",
            "is_warm_item": "bool",
        },
    )
    user_mapping_df = pd.read_csv(
        artifacts_dir / "user_id_mapping.csv",
        keep_default_na=False,
    )
    artist_mapping_df = pd.read_csv(
        artifacts_dir / "artist_id_mapping_outer_train.csv",
        keep_default_na=False,
        dtype={
            "artist_idx": "int64",
            "original_artistID": "int64",
            "artist_name": "str",
            "train_unique_listeners": "int64",
            "train_sum_weight": "int64",
            "train_sum_log1p_weight": "float64",
        },
    )
    warm_cold_outer_df = pd.read_csv(
        artifacts_dir / "warm_cold_artists_outer_test.csv",
        keep_default_na=False,
        dtype={
            "original_artistID": "int64",
            "artist_name": "str",
            "is_warm_item": "bool",
            "artist_idx": "int64",
            "outer_train_listeners": "int64",
            "outer_test_occurrences": "int64",
        },
    )
    id_mappings = json.loads(
        (artifacts_dir / "id_mappings.json").read_text(encoding="utf-8")
    )
    phase02_metadata = json.loads(
        (artifacts_dir / "phase02_metadata.json").read_text(encoding="utf-8")
    )

    # Normalize boolean flags cleanly on user_mapping_df
    for bool_col in (
        "has_usable_outer_social_signal",
        "has_usable_subtrain_social_signal",
        "in_outer_eval",
        "in_val_eval",
    ):
        if user_mapping_df[bool_col].dtype != bool:
            user_mapping_df[bool_col] = (
                user_mapping_df[bool_col].astype(str).str.lower() == "true"
            )

    # Verify core Phase 2 split & vocabulary invariants on loaded artifacts
    n_users = int(id_mappings["num_active_users"])
    n_outer_artists = int(id_mappings["num_outer_train_artists"])

    if len(user_mapping_df) != n_users:
        raise ValueError(
            f"user_id_mapping row count ({len(user_mapping_df)}) != num_active_users ({n_users})"
        )
    if len(artist_mapping_df) != n_outer_artists:
        raise ValueError(
            f"artist_id_mapping_outer_train row count ({len(artist_mapping_df)}) "
            f"!= num_outer_train_artists ({n_outer_artists})"
        )

    vocab_from_train = set(outer_train_df["artist_idx"].unique().tolist())
    vocab_from_mapping = set(artist_mapping_df["artist_idx"].tolist())
    if vocab_from_train != vocab_from_mapping or vocab_from_mapping != set(
        range(n_outer_artists)
    ):
        raise ValueError(
            "Outer-train artist vocabulary mismatch between outer_train_interactions "
            "and artist_id_mapping_outer_train."
        )

    # Verify zero overlap between outer_train and outer_test
    train_pairs = set(
        zip(
            outer_train_df["original_userID"].to_numpy(),
            outer_train_df["original_artistID"].to_numpy(),
        )
    )
    test_pairs = set(
        zip(
            outer_test_df["original_userID"].to_numpy(),
            outer_test_df["original_artistID"].to_numpy(),
        )
    )
    if len(train_pairs & test_pairs) != 0:
        raise AssertionError(
            f"Split leakage detected in Phase 2 artifacts: {len(train_pairs & test_pairs)} overlaps."
        )

    # Verify outer_test warm/cold flags align with I_train
    warm_rows = outer_test_df[outer_test_df["is_warm_item"]]
    cold_rows = outer_test_df[~outer_test_df["is_warm_item"]]
    if not ((warm_rows["artist_idx"] >= 0).all() and (warm_rows["artist_idx"] < n_outer_artists).all()):
        raise ValueError("Invalid artist_idx in warm outer_test interactions.")
    if not (cold_rows["artist_idx"] == -1).all():
        raise ValueError("Expected artist_idx == -1 for cold-start outer_test interactions.")

    return {
        "artifacts_dir": str(artifacts_dir),
        "consumed_files": list(REQUIRED_PHASE02_ARTIFACTS),
        "outer_train_df": outer_train_df,
        "outer_test_df": outer_test_df,
        "user_mapping_df": user_mapping_df,
        "artist_mapping_df": artist_mapping_df,
        "warm_cold_outer_df": warm_cold_outer_df,
        "id_mappings": id_mappings,
        "phase02_metadata": phase02_metadata,
    }


def compute_popularity_ranking(
    outer_train_df: pd.DataFrame,
    artist_mapping_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compute global artist popularity ranking from OUTER TRAIN interactions ONLY.

    Ranking order (Approved Decision K4):
      1. Descending ``unique_listeners_train`` (distinct users in outer_train)
      2. Descending ``sum_log1p_weight`` = sum(log1p(play_count)) across outer_train
      3. Ascending ``artist_idx``

    This function accepts ONLY outer-training interactions and the outer-training
    artist vocabulary; validation and test data cannot enter popularity scoring.
    """
    required_train_cols = {"user_idx", "artist_idx", "weight"}
    missing_train = required_train_cols - set(outer_train_df.columns)
    if missing_train:
        raise ValueError(f"outer_train_df missing required columns: {sorted(missing_train)}")

    required_map_cols = {"artist_idx", "original_artistID", "artist_name"}
    missing_map = required_map_cols - set(artist_mapping_df.columns)
    if missing_map:
        raise ValueError(f"artist_mapping_df missing required columns: {sorted(missing_map)}")

    if (outer_train_df["weight"] <= 0).any():
        raise ValueError("Non-positive play count detected in outer_train_df.")

    dup_pairs = int(outer_train_df.duplicated(subset=["user_idx", "artist_idx"]).sum())
    if dup_pairs != 0:
        raise ValueError(
            f"Duplicate (user_idx, artist_idx) pairs found in outer_train_df: {dup_pairs}"
        )

    vocab_set = set(int(a) for a in artist_mapping_df["artist_idx"].tolist())
    if len(vocab_set) != len(artist_mapping_df):
        raise ValueError("Duplicate artist_idx entries in artist_mapping_df.")

    train_artists = set(int(a) for a in outer_train_df["artist_idx"].unique().tolist())
    if not train_artists.issubset(vocab_set):
        unknown = train_artists - vocab_set
        raise ValueError(
            f"outer_train_df contains {len(unknown)} artist_idx outside outer-train vocabulary."
        )

    # Sort deterministically before float64 summation so sum(log1p(weight)) is 100% row-order invariant
    ordered_train = outer_train_df.sort_values(
        ["artist_idx", "user_idx"], kind="mergesort"
    ).reset_index(drop=True)

    exact_log1p = np.log1p(ordered_train["weight"].to_numpy(dtype=np.float64))
    if "log1p_weight" in ordered_train.columns:
        np.testing.assert_allclose(
            ordered_train["log1p_weight"].to_numpy(dtype=np.float64),
            exact_log1p,
            rtol=1e-12,
            atol=1e-12,
        )

    agg_df = pd.DataFrame(
        {
            "artist_idx": ordered_train["artist_idx"].to_numpy(dtype=np.int64),
            "user_idx": ordered_train["user_idx"].to_numpy(dtype=np.int64),
            "weight": ordered_train["weight"].to_numpy(dtype=np.int64),
            "exact_log1p_weight": exact_log1p,
        }
    )

    grouped = agg_df.groupby("artist_idx", sort=True).agg(
        unique_listeners_train=("user_idx", "nunique"),
        sum_log1p_weight=("exact_log1p_weight", "sum"),
        sum_raw_weight=("weight", "sum"),
    )

    records: List[Dict[str, Any]] = []
    for row in artist_mapping_df.itertuples(index=False):
        a_idx = int(row.artist_idx)
        if a_idx in grouped.index:
            g = grouped.loc[a_idx]
            u_cnt = int(g["unique_listeners_train"])
            s_log1p = float(g["sum_log1p_weight"])
            s_raw = int(g["sum_raw_weight"])
        else:
            u_cnt = 0
            s_log1p = 0.0
            s_raw = 0
        records.append(
            {
                "artist_idx": a_idx,
                "original_artistID": int(row.original_artistID),
                "artist_name": str(row.artist_name),
                "unique_listeners_train": u_cnt,
                "sum_log1p_weight": s_log1p,
                "sum_raw_weight": s_raw,
            }
        )

    # Exact deterministic tie-breaking: (-unique_listeners, -sum_log1p_weight, +artist_idx)
    records.sort(
        key=lambda r: (
            -r["unique_listeners_train"],
            -r["sum_log1p_weight"],
            r["artist_idx"],
        )
    )

    for rank, rec in enumerate(records, start=1):
        rec["popularity_rank"] = rank

    ranking_df = pd.DataFrame(
        records,
        columns=[
            "popularity_rank",
            "artist_idx",
            "original_artistID",
            "artist_name",
            "unique_listeners_train",
            "sum_log1p_weight",
            "sum_raw_weight",
        ],
    )
    return ranking_df


def generate_popularity_recommendations(
    ranking_df: pd.DataFrame,
    outer_train_df: pd.DataFrame,
    target_user_indices: Sequence[int],
    k: int = TOP_K,
) -> Dict[int, List[int]]:
    """Generate deterministic Top-K popularity recommendations per user.

    For each user ``u`` in ``target_user_indices``:
      - Start from the global outer-train popularity ranking (all within I_train).
      - Exclude every artist user ``u`` listened to in ``outer_train_df``.
      - Return the first ``k`` (or fewer if fewer than ``k`` eligible artists exist)
        remaining eligible artists.
    """
    if k <= 0:
        raise ValueError(f"k must be a positive integer, got {k}.")

    global_order = ranking_df["artist_idx"].astype(int).tolist()
    if len(set(global_order)) != len(global_order):
        raise ValueError("Duplicate artist_idx detected in global popularity ranking.")

    train_by_user: Dict[int, set[int]] = (
        outer_train_df.groupby("user_idx")["artist_idx"]
        .apply(lambda s: set(int(x) for x in s.tolist()))
        .to_dict()
    )

    recommendations: Dict[int, List[int]] = {}
    for uidx in sorted(int(u) for u in target_user_indices):
        seen_train = train_by_user.get(uidx, set())
        chosen: List[int] = []
        for artist_idx in global_order:
            if artist_idx not in seen_train:
                chosen.append(artist_idx)
                if len(chosen) == k:
                    break
        recommendations[uidx] = chosen

    return recommendations


def _summarize_tie_structure(ranking_df: pd.DataFrame) -> Dict[str, Any]:
    """Summarize exact listener-count ties and tie-breaker activations (descriptive)."""
    listener_counts = ranking_df["unique_listeners_train"].value_counts()
    tied_listener_levels = listener_counts[listener_counts > 1]
    artists_in_listener_ties = int(tied_listener_levels.sum())

    pair_counts = ranking_df.groupby(
        ["unique_listeners_train", "sum_log1p_weight"]
    ).size()
    full_ties = pair_counts[pair_counts > 1]
    artists_needing_artist_idx_tiebreak = int(full_ties.sum())

    return {
        "total_ranked_artists": int(len(ranking_df)),
        "distinct_listener_count_levels": int(len(listener_counts)),
        "artists_tied_on_unique_listeners": artists_in_listener_ties,
        "artists_tied_on_listeners_and_log1p_needing_artist_idx": artists_needing_artist_idx_tiebreak,
        "max_unique_listeners_train": int(ranking_df["unique_listeners_train"].max()),
        "min_unique_listeners_train": int(ranking_df["unique_listeners_train"].min()),
        "median_unique_listeners_train": float(
            ranking_df["unique_listeners_train"].median()
        ),
    }


def _summarize_cold_start_outer_test(
    outer_test_df: pd.DataFrame,
    warm_cold_outer_df: pd.DataFrame,
    user_mapping_df: pd.DataFrame,
    phase02_metadata: Mapping[str, Any],
) -> Dict[str, Any]:
    """Compute and cross-check separate cold-start reporting table (K2)."""
    total_test = int(len(outer_test_df))
    warm_df = outer_test_df[outer_test_df["is_warm_item"]]
    cold_df = outer_test_df[~outer_test_df["is_warm_item"]]

    warm_count = int(len(warm_df))
    cold_count = int(len(cold_df))

    distinct_total = int(len(warm_cold_outer_df))
    distinct_warm = int(warm_cold_outer_df["is_warm_item"].sum())
    distinct_cold = int((~warm_cold_outer_df["is_warm_item"]).sum())

    excluded_zero_warm_df = user_mapping_df[~user_mapping_df["in_outer_eval"]].sort_values(
        "original_userID"
    )
    excluded_user_ids = [
        int(uid) for uid in excluded_zero_warm_df["original_userID"].tolist()
    ]
    users_with_cold = int((user_mapping_df["outer_test_cold_count"] >= 1).sum())

    # Cross-check against Phase 2 recorded metadata
    p2_wc = phase02_metadata["warm_cold_statistics"]["outer_test"]
    assert total_test == p2_wc["total_test_interactions"]
    assert warm_count == p2_wc["warm_test_interactions"]
    assert cold_count == p2_wc["cold_test_interactions"]
    assert distinct_total == p2_wc["distinct_test_artists_total"]
    assert distinct_warm == p2_wc["distinct_test_artists_warm"]
    assert distinct_cold == p2_wc["distinct_test_artists_cold"]
    assert users_with_cold == p2_wc["users_with_at_least_1_cold_test_item"]
    assert len(excluded_user_ids) == p2_wc[
        "users_with_0_warm_test_items_excluded_from_primary_eval"
    ]

    return {
        "total_outer_test_interactions": total_test,
        "warm_test_interactions": warm_count,
        "warm_test_interactions_pct": round(100.0 * warm_count / total_test, 4),
        "cold_start_test_interactions": cold_count,
        "cold_start_test_interactions_pct": round(100.0 * cold_count / total_test, 4),
        "distinct_test_artists_total": distinct_total,
        "distinct_test_artists_warm": distinct_warm,
        "distinct_test_artists_cold_start": distinct_cold,
        "distinct_test_artists_cold_start_pct": round(
            100.0 * distinct_cold / distinct_total, 4
        ),
        "active_users_with_at_least_1_cold_start_test_item": users_with_cold,
        "users_excluded_from_primary_eval_due_to_0_warm_items": len(excluded_user_ids),
        "excluded_zero_warm_original_userIDs": excluded_user_ids,
        "cold_start_excluded_from_primary_metrics": True,
        "matches_phase02_metadata_100pct": True,
    }


def verify_leakage_and_consistency(
    ranking_df: pd.DataFrame,
    recommendations_primary: Mapping[int, Sequence[int]],
    recommendations_repeat: Mapping[int, Sequence[int]],
    artifacts: Mapping[str, Any],
    primary_eval_users: Sequence[int],
    k: int = TOP_K,
) -> Dict[str, Any]:
    """Programmatically verify Phase 3 leakage and consistency checks (Checks 1-9)."""
    outer_train_df: pd.DataFrame = artifacts["outer_train_df"]
    outer_test_df: pd.DataFrame = artifacts["outer_test_df"]
    artist_mapping_df: pd.DataFrame = artifacts["artist_mapping_df"]
    user_mapping_df: pd.DataFrame = artifacts["user_mapping_df"]
    phase02_meta: Mapping[str, Any] = artifacts["phase02_metadata"]

    # Check 1: Popularity counts & tie-break sums match outer_train ONLY
    recomp_listeners = (
        outer_train_df.groupby("artist_idx")["user_idx"].nunique().to_dict()
    )
    recomp_log1p = (
        outer_train_df.sort_values(["artist_idx", "user_idx"], kind="mergesort")
        .assign(_l1p=lambda d: np.log1p(d["weight"].to_numpy(dtype=np.float64)))
        .groupby("artist_idx")["_l1p"]
        .sum()
        .to_dict()
    )
    map_listeners = artist_mapping_df.set_index("artist_idx")[
        "train_unique_listeners"
    ].to_dict()
    map_log1p_rounded = artist_mapping_df.set_index("artist_idx")[
        "train_sum_log1p_weight"
    ].to_dict()

    for row in ranking_df.itertuples(index=False):
        a = int(row.artist_idx)
        assert int(row.unique_listeners_train) == int(recomp_listeners[a])
        assert int(row.unique_listeners_train) == int(map_listeners[a])
        assert np.isclose(float(row.sum_log1p_weight), float(recomp_log1p[a]), rtol=1e-12, atol=1e-12)
        assert np.isclose(round(float(row.sum_log1p_weight), 6), float(map_log1p_rounded[a]), atol=1e-6)

    # Check 2: No validation or test interactions enter popularity calculations
    total_listener_sum = int(ranking_df["unique_listeners_train"].sum())
    assert total_listener_sum == len(outer_train_df)
    assert np.isclose(
        float(ranking_df["sum_log1p_weight"].sum()),
        float(np.log1p(outer_train_df["weight"].to_numpy(dtype=np.float64)).sum()),
        rtol=1e-11,
        atol=1e-11,
    )

    # Check 3 & 4 & 7: Zero training-history leakage, I_train restriction, <= k unique items
    vocab_set = set(int(a) for a in artist_mapping_df["artist_idx"].tolist())
    train_by_user: Dict[int, set[int]] = (
        outer_train_df.groupby("user_idx")["artist_idx"]
        .apply(lambda s: set(int(x) for x in s.tolist()))
        .to_dict()
    )
    train_overlap_violations = 0
    vocab_violations = 0
    length_violations = 0
    duplicate_violations = 0

    for uidx in primary_eval_users:
        recs = list(recommendations_primary[int(uidx)])
        if len(recs) > k or len(recs) == 0:
            length_violations += 1
        if len(set(recs)) != len(recs):
            duplicate_violations += 1
        train_overlap_violations += len(set(recs) & train_by_user.get(int(uidx), set()))
        vocab_violations += len(set(recs) - vocab_set)

    assert train_overlap_violations == 0
    assert vocab_violations == 0
    assert length_violations == 0
    assert duplicate_violations == 0

    # Check 5: Determinism across repeated runs
    deterministic_exact = recommendations_primary == recommendations_repeat
    assert deterministic_exact

    # Check 6: Evaluation users and split match Phase 2 exactly
    p2_eval_users = sorted(
        int(u)
        for u in user_mapping_df[user_mapping_df["in_outer_eval"]]["user_idx"].tolist()
    )
    warm_test_users = sorted(
        int(u)
        for u in outer_test_df[outer_test_df["is_warm_item"]]["user_idx"]
        .unique()
        .tolist()
    )
    assert list(sorted(int(u) for u in primary_eval_users)) == p2_eval_users == warm_test_users
    assert len(p2_eval_users) == int(
        phase02_meta["warm_cold_statistics"]["outer_test"]["outer_eval_users_count"]
    )
    assert len(outer_train_df) == int(phase02_meta["outer_split"]["train_interactions"])
    assert len(outer_test_df) == int(phase02_meta["outer_split"]["test_interactions"])

    # Check 8 & 9: Warm-start primary relevance & cold-start separation
    warm_rows = outer_test_df[outer_test_df["is_warm_item"]]
    cold_rows = outer_test_df[~outer_test_df["is_warm_item"]]
    assert set(int(a) for a in warm_rows["artist_idx"].unique().tolist()).issubset(vocab_set)
    assert (cold_rows["artist_idx"] == -1).all()

    return {
        "check_1_popularity_uses_outer_train_only": True,
        "check_2_no_val_or_test_in_popularity": True,
        "check_3_zero_train_history_in_recommendations": train_overlap_violations == 0,
        "check_4_all_recommended_in_outer_train_vocab": vocab_violations == 0,
        "check_5_deterministic_across_repeated_runs": deterministic_exact,
        "check_6_eval_users_and_split_match_phase02": True,
        "check_7_rec_list_up_to_k_eligible_unique_per_user": (
            length_violations == 0 and duplicate_violations == 0
        ),
        "check_8_primary_metrics_warm_start_relevance_only": True,
        "check_9_cold_start_test_reported_separately": True,
        "details": {
            "total_listener_count_sum_equals_outer_train_rows": total_listener_sum,
            "train_overlap_violations": train_overlap_violations,
            "vocab_violations": vocab_violations,
            "length_violations": length_violations,
            "duplicate_violations": duplicate_violations,
            "primary_eval_users_verified": len(p2_eval_users),
            "vocab_size_verified": len(vocab_set),
        },
    }


def _build_top10_recommendations_table(
    recommendations: Mapping[int, Sequence[int]],
    ranking_df: pd.DataFrame,
    user_mapping_df: pd.DataFrame,
    warm_relevant_by_user: Mapping[int, set[int]],
) -> pd.DataFrame:
    """Build detailed Top-K recommendations table for persistent Phase 3 output."""
    idx_to_orig_u = user_mapping_df.set_index("user_idx")["original_userID"].to_dict()
    artist_lookup = ranking_df.set_index("artist_idx")[
        ["original_artistID", "artist_name", "popularity_rank", "unique_listeners_train", "sum_log1p_weight"]
    ].to_dict(orient="index")

    rows: List[Dict[str, Any]] = []
    for uidx in sorted(recommendations.keys()):
        orig_uid = int(idx_to_orig_u[uidx])
        rel_set = warm_relevant_by_user.get(uidx, set())
        for rec_rank, a_idx in enumerate(recommendations[uidx], start=1):
            info = artist_lookup[int(a_idx)]
            rows.append(
                {
                    "user_idx": int(uidx),
                    "original_userID": orig_uid,
                    "recommendation_rank": int(rec_rank),
                    "artist_idx": int(a_idx),
                    "original_artistID": int(info["original_artistID"]),
                    "artist_name": str(info["artist_name"]),
                    "global_popularity_rank": int(info["popularity_rank"]),
                    "unique_listeners_train": int(info["unique_listeners_train"]),
                    "sum_log1p_weight": round(float(info["sum_log1p_weight"]), 6),
                    "is_warm_test_hit": bool(int(a_idx) in rel_set),
                }
            )
    return pd.DataFrame(rows)


def run_phase03_popularity_baseline(
    artifacts_dir: Path = DATA_PROCESSED_DIR,
    output_dir: Path | None = PHASE03_DEFAULT_OUTPUT_DIR,
    k: int = TOP_K,
    save_outputs: bool = True,
) -> Dict[str, Any]:
    """Run the complete Phase 3 Popularity-Based Recommendation baseline end-to-end."""
    artifacts = load_phase02_artifacts(artifacts_dir)
    outer_train_df: pd.DataFrame = artifacts["outer_train_df"]
    outer_test_df: pd.DataFrame = artifacts["outer_test_df"]
    user_mapping_df: pd.DataFrame = artifacts["user_mapping_df"]
    artist_mapping_df: pd.DataFrame = artifacts["artist_mapping_df"]
    warm_cold_outer_df: pd.DataFrame = artifacts["warm_cold_outer_df"]
    id_mappings: Dict[str, Any] = artifacts["id_mappings"]
    phase02_meta: Dict[str, Any] = artifacts["phase02_metadata"]

    # 1. Global artist popularity ranking strictly from OUTER TRAIN
    ranking_df = compute_popularity_ranking(outer_train_df, artist_mapping_df)
    tie_summary = _summarize_tie_structure(ranking_df)

    # 2. Identify exact primary evaluation users (U_eval = 1,875) & all active users (1,877)
    primary_eval_users = sorted(
        int(u)
        for u in user_mapping_df[user_mapping_df["in_outer_eval"]]["user_idx"].tolist()
    )
    all_active_users = sorted(int(u) for u in user_mapping_df["user_idx"].tolist())

    # 3. Generate per-user Top-K recommendations (and verify determinism with a repeat run)
    recs_primary = generate_popularity_recommendations(
        ranking_df=ranking_df,
        outer_train_df=outer_train_df,
        target_user_indices=primary_eval_users,
        k=k,
    )
    recs_primary_repeat = generate_popularity_recommendations(
        ranking_df=ranking_df,
        outer_train_df=outer_train_df,
        target_user_indices=primary_eval_users,
        k=k,
    )
    recs_all_active = generate_popularity_recommendations(
        ranking_df=ranking_df,
        outer_train_df=outer_train_df,
        target_user_indices=all_active_users,
        k=k,
    )

    # 4. Programmatic leakage & consistency verification (Checks 1-9)
    leakage_checks = verify_leakage_and_consistency(
        ranking_df=ranking_df,
        recommendations_primary=recs_primary,
        recommendations_repeat=recs_primary_repeat,
        artifacts=artifacts,
        primary_eval_users=primary_eval_users,
        k=k,
    )

    # 5. Primary Warm-Start Evaluation on U_eval (1,875 users, warm test artists ONLY)
    warm_outer_test = outer_test_df[outer_test_df["is_warm_item"]]
    warm_relevant_by_user: Dict[int, set[int]] = (
        warm_outer_test.groupby("user_idx")["artist_idx"]
        .apply(lambda s: set(int(x) for x in s.tolist()))
        .to_dict()
    )

    primary_metrics, per_user_df = evaluate_recommendations(
        recommendations_by_user=recs_primary,
        relevant_by_user=warm_relevant_by_user,
        eval_user_indices=primary_eval_users,
        k=k,
        allow_empty_relevant=False,
    )
    primary_metrics["catalog_coverage_pct"] = round(
        100.0
        * primary_metrics["recommendation_slate_stats"]["unique_artists_recommended"]
        / len(artist_mapping_df),
        4,
    )

    # Enrich per_user_df with original_userID & C3 subgroup for transparent inspection
    per_user_enriched_df = per_user_df.merge(
        user_mapping_df[
            [
                "user_idx",
                "original_userID",
                "outer_train_count",
                "outer_test_count",
                "outer_test_warm_count",
                "outer_test_cold_count",
                "active_friend_count",
                "friend_subgroup_outer",
            ]
        ],
        on="user_idx",
        how="left",
        validate="one_to_one",
    )

    # 6. Descriptive C3 Friend-Count Subgroup Breakdown (Primary Warm-Start Metrics)
    c3_subgroup_metrics, c3_subgroup_df = evaluate_by_c3_subgroups(
        per_user_df=per_user_df,
        user_mapping_df=user_mapping_df,
        subgroup_col="friend_subgroup_outer",
        k=k,
    )

    # 7. Separate Cold-Start Report & Secondary K2 Unfiltered Descriptive Table
    cold_start_report = _summarize_cold_start_outer_test(
        outer_test_df=outer_test_df,
        warm_cold_outer_df=warm_cold_outer_df,
        user_mapping_df=user_mapping_df,
        phase02_metadata=phase02_meta,
    )
    idx_to_artist_id = {
        int(idx): int(orig_aid)
        for idx, orig_aid in id_mappings["idx_to_artist_id_outer_train"].items()
    }
    secondary_unfiltered = evaluate_secondary_unfiltered_test(
        recommendations_by_user_artist_idx=recs_all_active,
        outer_test_df=outer_test_df,
        idx_to_artist_id=idx_to_artist_id,
        primary_eval_user_indices=primary_eval_users,
        all_active_user_indices=all_active_users,
        k=k,
    )

    top20_artists = ranking_df.head(20).to_dict(orient="records")
    for item in top20_artists:
        item["sum_log1p_weight"] = round(float(item["sum_log1p_weight"]), 6)

    recs_table_df = _build_top10_recommendations_table(
        recommendations=recs_primary,
        ranking_df=ranking_df,
        user_mapping_df=user_mapping_df,
        warm_relevant_by_user=warm_relevant_by_user,
    )

    saved_files: List[str] = []
    if save_outputs and output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        ranking_df.to_csv(out_path / "popularity_global_ranking.csv", index=False)
        recs_table_df.to_csv(
            out_path / "popularity_top10_recommendations.csv", index=False
        )
        per_user_enriched_df.to_csv(
            out_path / "popularity_per_user_metrics.csv", index=False
        )
        c3_subgroup_df.to_csv(
            out_path / "popularity_c3_subgroup_metrics.csv", index=False
        )
        saved_files = [
            "popularity_global_ranking.csv",
            "popularity_top10_recommendations.csv",
            "popularity_per_user_metrics.csv",
            "popularity_c3_subgroup_metrics.csv",
            "phase03_metrics_summary.json",
        ]

    summary: Dict[str, Any] = {
        "phase": "phase_03_popularity",
        "method_name": "Popularity-Based Recommendation Baseline (Method 1 — K4)",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_and_split": {
            "dataset": "Last.fm HetRec 2011 ONLY",
            "phase02_artifacts_dir": str(artifacts_dir),
            "phase02_consumed_files": artifacts["consumed_files"],
            "phase02_reproducibility": phase02_meta["reproducibility"],
            "active_users_total": int(id_mappings["num_active_users"]),
            "primary_eval_users_count": int(len(primary_eval_users)),
            "outer_train_interactions": int(len(outer_train_df)),
            "outer_test_interactions": int(len(outer_test_df)),
            "outer_train_artist_vocab_size": int(len(artist_mapping_df)),
        },
        "method_configuration": {
            "data_source": "outer_train_interactions.csv ONLY",
            "primary_ranking_criterion": "unique_listeners_train (descending)",
            "first_tie_breaker": "sum(log1p(play_count)) across outer_train (descending)",
            "second_tie_breaker": "artist_idx (ascending)",
            "candidate_vocabulary": "I_train (outer-training artist vocabulary only, 15,304 artists)",
            "training_history_excluded": True,
            "top_k": int(k),
            "deterministic": True,
            "uses_validation_or_test_for_ranking": False,
        },
        "popularity_tie_structure": tie_summary,
        "top_20_popular_artists_outer_train": top20_artists,
        "primary_warm_start_metrics": primary_metrics,
        "c3_friend_subgroup_metrics_warm": c3_subgroup_metrics,
        "cold_start_test_report": cold_start_report,
        "secondary_unfiltered_test_metrics": secondary_unfiltered,
        "leakage_and_consistency_checks": leakage_checks,
        "saved_output_files": saved_files,
    }

    if save_outputs and output_dir is not None:
        out_path = Path(output_dir)
        (out_path / "phase03_metrics_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    return {
        "summary": summary,
        "ranking_df": ranking_df,
        "recommendations_primary": recs_primary,
        "recommendations_all_active": recs_all_active,
        "recommendations_table_df": recs_table_df,
        "per_user_metrics_df": per_user_enriched_df,
        "c3_subgroup_df": c3_subgroup_df,
    }
