"""Phase 2: Data Preprocessing and Dataset Preparation for Last.fm HetRec 2011.

Strictly implements the finalized Phase 2 Technical Plan (v2.0):
  - K1: Minimum user interaction threshold (min_interactions >= 5).
  - K2: Training-only artist vocabularies (I_train, I_subtrain) with explicit
        warm-start vs. cold-start classification (zero outer-test vocabulary leakage).
  - K3: Nested outer train/test and inner subtrain/validation splits keeping the
        outer test set completely untouched.
  - C1: Deterministic per-user RNG (seed_u = 42 + original_userID for outer split,
        seed_u_val = 10042 + original_userID for inner validation; NO global RNG).
  - C3: Friend-count subgroup metadata (1-3, 4-15, 16+, and no usable social signal).
  - Sparse CSR interaction matrices (log1p weights) and undirected / row-normalized
    friendship matrices aligned with active user indices.

No recommendation models, popularity rankings, TruncatedSVD fits, or evaluation
metrics are computed in this module.
"""

from __future__ import annotations

import csv
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import sparse

from src.config import (
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    INNER_VAL_RATIO,
    INNER_VAL_SEED_OFFSET,
    MIN_USER_INTERACTIONS,
    OUTER_TEST_RATIO,
    RANDOM_SEED,
)

CORE_FILES = ("artists.dat", "user_artists.dat", "user_friends.dat")


def load_and_validate_core_data(
    raw_dir: Path = DATA_RAW_DIR,
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, Any]]:
    """Load the three required HetRec 2011 files and run strict validation checks.

    Reads ONLY ``artists.dat``, ``user_artists.dat``, and ``user_friends.dat``
    without modifying any raw files on disk.
    """
    for fname in CORE_FILES:
        fpath = raw_dir / fname
        if not fpath.exists():
            raise FileNotFoundError(f"Required raw dataset file not found: {fpath}")

    artists = pd.read_csv(
        raw_dir / "artists.dat",
        sep="\t",
        encoding="utf-8",
        quoting=csv.QUOTE_NONE,
        keep_default_na=False,
        dtype={"id": "int64", "name": "str", "url": "str", "pictureURL": "str"},
    )
    user_artists = pd.read_csv(
        raw_dir / "user_artists.dat",
        sep="\t",
        encoding="utf-8",
        quoting=csv.QUOTE_NONE,
        keep_default_na=False,
        dtype={"userID": "int64", "artistID": "int64", "weight": "int64"},
    )
    user_friends = pd.read_csv(
        raw_dir / "user_friends.dat",
        sep="\t",
        encoding="utf-8",
        quoting=csv.QUOTE_NONE,
        keep_default_na=False,
        dtype={"userID": "int64", "friendID": "int64"},
    )

    # 1. Column schema assertions
    if list(artists.columns) != ["id", "name", "url", "pictureURL"]:
        raise ValueError(f"Unexpected artists.dat columns: {list(artists.columns)}")
    if list(user_artists.columns) != ["userID", "artistID", "weight"]:
        raise ValueError(
            f"Unexpected user_artists.dat columns: {list(user_artists.columns)}"
        )
    if list(user_friends.columns) != ["userID", "friendID"]:
        raise ValueError(
            f"Unexpected user_friends.dat columns: {list(user_friends.columns)}"
        )

    # 2. Missing value & validity assertions on critical fields
    empty_picture_urls = int((artists["pictureURL"].str.strip() == "").sum())
    empty_artist_names = int((artists["name"].str.strip() == "").sum())
    if empty_artist_names != 0:
        raise ValueError(f"Found {empty_artist_names} empty artist names in artists.dat")
    if artists["id"].isna().any() or artists["id"].duplicated().any():
        raise ValueError("Invalid or duplicate artist IDs in artists.dat")

    if user_artists[["userID", "artistID", "weight"]].isna().any().any():
        raise ValueError("Found null values in user_artists.dat")
    non_positive_weights = int((user_artists["weight"] <= 0).sum())
    if non_positive_weights != 0:
        raise ValueError(
            f"Found {non_positive_weights} non-positive weights in user_artists.dat"
        )
    dup_ua = int(user_artists.duplicated(subset=["userID", "artistID"]).sum())
    if dup_ua != 0:
        raise ValueError(f"Found {dup_ua} duplicate (userID, artistID) pairs")

    if user_friends[["userID", "friendID"]].isna().any().any():
        raise ValueError("Found null values in user_friends.dat")
    dup_uf = int(user_friends.duplicated(subset=["userID", "friendID"]).sum())
    if dup_uf != 0:
        raise ValueError(f"Found {dup_uf} duplicate (userID, friendID) pairs")
    self_loops = int((user_friends["userID"] == user_friends["friendID"]).sum())
    if self_loops != 0:
        raise ValueError(f"Found {self_loops} self-loops in user_friends.dat")

    # 3. Cross-file ID & friendship symmetry validation
    artist_catalog_ids = set(artists["id"].tolist())
    listened_artist_ids = set(user_artists["artistID"].tolist())
    missing_artists_in_catalog = listened_artist_ids - artist_catalog_ids
    if missing_artists_in_catalog:
        raise ValueError(
            f"Found {len(missing_artists_in_catalog)} artistIDs missing from artists.dat"
        )

    ua_user_ids = set(user_artists["userID"].tolist())
    uf_src_ids = set(user_friends["userID"].tolist())
    uf_dst_ids = set(user_friends["friendID"].tolist())
    uf_all_ids = uf_src_ids | uf_dst_ids

    directed_edges = set(
        zip(user_friends["userID"].to_numpy(), user_friends["friendID"].to_numpy())
    )
    asymmetric_edges = sum(
        1 for u, v in directed_edges if (v, u) not in directed_edges
    )
    if asymmetric_edges != 0:
        raise ValueError(
            f"Expected symmetric friendships, found {asymmetric_edges} asymmetric edges"
        )

    casefolded_name_dups = int(
        artists["name"].str.strip().str.lower().duplicated().sum()
    )

    validation_report = {
        "files_loaded": list(CORE_FILES),
        "raw_counts": {
            "artists_rows": int(len(artists)),
            "user_artists_rows": int(len(user_artists)),
            "user_friends_directed_rows": int(len(user_friends)),
            "user_friends_undirected_edges": int(len(directed_edges) // 2),
            "distinct_users_in_user_artists": int(len(ua_user_ids)),
            "distinct_users_in_user_friends": int(len(uf_all_ids)),
            "distinct_artists_in_user_artists": int(len(listened_artist_ids)),
            "total_raw_play_count_sum": int(user_artists["weight"].sum()),
            "min_original_user_id": int(user_artists["userID"].min()),
            "max_original_user_id": int(user_artists["userID"].max()),
            "min_original_artist_id": int(artists["id"].min()),
            "max_original_artist_id": int(artists["id"].max()),
        },
        "integrity_checks": {
            "user_artists_missing_values": 0,
            "user_friends_missing_values": 0,
            "duplicate_user_artist_pairs": dup_ua,
            "duplicate_user_friend_pairs": dup_uf,
            "non_positive_weights": non_positive_weights,
            "self_loops": self_loops,
            "asymmetric_friendship_edges": int(asymmetric_edges),
            "friendship_strictly_symmetric": bool(asymmetric_edges == 0),
            "users_match_100pct_between_listening_and_friends": bool(
                ua_user_ids == uf_all_ids
            ),
            "artists_match_100pct_between_catalog_and_listening": bool(
                artist_catalog_ids == listened_artist_ids
            ),
        },
        "documented_anomalies": {
            "artists_empty_pictureURL_count": empty_picture_urls,
            "artists_empty_pictureURL_handling": "Retained all artist rows; pictureURL is unused in modeling.",
            "artists_casefolded_name_variants_count": casefolded_name_dups,
            "artists_casefolded_name_variants_handling": "Preserved original artistIDs without merging for strict traceability.",
        },
    }

    tables = {
        "artists": artists,
        "user_artists": user_artists,
        "user_friends": user_friends,
    }
    return tables, validation_report


def filter_eligible_users(
    user_artists: pd.DataFrame,
    min_interactions: int = MIN_USER_INTERACTIONS,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Filter users according to K1 (min_interactions >= 5).

    Returns the filtered interactions DataFrame and detailed retention metrics.
    """
    user_counts = user_artists.groupby("userID")["artistID"].count()
    eligible_users = sorted(
        int(uid) for uid in user_counts[user_counts >= min_interactions].index.tolist()
    )
    excluded_series = user_counts[user_counts < min_interactions].sort_index()
    excluded_users = [int(uid) for uid in excluded_series.index.tolist()]

    eligible_set = set(eligible_users)
    filtered_df = (
        user_artists[user_artists["userID"].isin(eligible_set)]
        .sort_values(["userID", "artistID"], kind="mergesort")
        .reset_index(drop=True)
    )

    total_users = int(len(user_counts))
    retained_count = int(len(eligible_users))
    excluded_count = int(len(excluded_users))

    stats = {
        "min_interactions_threshold": int(min_interactions),
        "users_before_filtering": total_users,
        "users_retained": retained_count,
        "users_excluded": excluded_count,
        "users_retained_pct": round(100.0 * retained_count / total_users, 4),
        "users_excluded_pct": round(100.0 * excluded_count / total_users, 4),
        "interactions_before_filtering": int(len(user_artists)),
        "interactions_after_filtering": int(len(filtered_df)),
        "interactions_removed": int(len(user_artists) - len(filtered_df)),
        "distinct_artists_before_filtering": int(user_artists["artistID"].nunique()),
        "distinct_artists_after_filtering": int(filtered_df["artistID"].nunique()),
        "excluded_user_ids_and_counts": {
            str(int(uid)): int(cnt) for uid, cnt in excluded_series.items()
        },
    }
    return filtered_df, stats


def compute_split_test_size(n_interactions: int, test_ratio: float) -> int:
    """Deterministic half-up rounding clamped to [1, n_interactions - 1].

    Guarantees at least 1 training interaction and 1 test interaction whenever
    ``n_interactions >= 2``. Uses ``floor(test_ratio * n + 0.5)`` instead of
    Python's round-half-to-even for transparent, language-agnostic behavior.
    """
    if n_interactions < 2:
        raise ValueError(
            f"Cannot split user with fewer than 2 interactions (got {n_interactions})."
        )
    raw_test = int(math.floor(test_ratio * n_interactions + 0.5))
    return max(1, min(n_interactions - 1, raw_test))


def deterministic_per_user_split(
    interactions_df: pd.DataFrame,
    test_ratio: float = OUTER_TEST_RATIO,
    base_seed: int = RANDOM_SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Split each user's interactions independently using ``seed_u = base_seed + original_userID``.

    Strictly follows C1:
      - NO global RNG is used.
      - Each user's interactions are first sorted by ascending ``artistID`` so
        results are 100% invariant to input DataFrame row ordering.
      - An independent ``np.random.default_rng(base_seed + int(original_userID))``
        permutes that user's interactions.
      - The first ``n_test`` permuted entries go to the holdout set and the
        remaining ``n_train`` entries go to the training set.
    """
    train_parts: List[pd.DataFrame] = []
    test_parts: List[pd.DataFrame] = []

    # Sort deterministically before grouping so input row order can never affect splits
    ordered = interactions_df.sort_values(
        ["userID", "artistID"], kind="mergesort"
    ).reset_index(drop=True)

    user_ids = sorted(int(u) for u in ordered["userID"].unique().tolist())
    grouped = ordered.groupby("userID", sort=True)

    min_train_u = None
    max_train_u = 0
    min_test_u = None
    max_test_u = 0

    for uid in user_ids:
        group = grouped.get_group(uid).reset_index(drop=True)
        n_u = len(group)
        n_test = compute_split_test_size(n_u, test_ratio)
        n_train = n_u - n_test

        seed_u = int(base_seed) + int(uid)
        rng_u = np.random.default_rng(seed_u)
        perm = rng_u.permutation(n_u)

        test_idx = perm[:n_test]
        train_idx = perm[n_test:]

        test_parts.append(group.iloc[test_idx])
        train_parts.append(group.iloc[train_idx])

        min_train_u = n_train if min_train_u is None else min(min_train_u, n_train)
        max_train_u = max(max_train_u, n_train)
        min_test_u = n_test if min_test_u is None else min(min_test_u, n_test)
        max_test_u = max(max_test_u, n_test)

    train_df = (
        pd.concat(train_parts, ignore_index=True)
        .sort_values(["userID", "artistID"], kind="mergesort")
        .reset_index(drop=True)
    )
    test_df = (
        pd.concat(test_parts, ignore_index=True)
        .sort_values(["userID", "artistID"], kind="mergesort")
        .reset_index(drop=True)
    )

    # Strict zero-overlap and conservation assertions
    train_pairs = set(zip(train_df["userID"].to_numpy(), train_df["artistID"].to_numpy()))
    test_pairs = set(zip(test_df["userID"].to_numpy(), test_df["artistID"].to_numpy()))
    overlap = len(train_pairs & test_pairs)
    if overlap != 0:
        raise AssertionError(f"Split leakage detected: {overlap} overlapping pairs!")
    if len(train_df) + len(test_df) != len(interactions_df):
        raise AssertionError("Interaction count mismatch after per-user split!")

    split_meta = {
        "base_seed": int(base_seed),
        "seed_formula": f"{int(base_seed)} + original_userID",
        "uses_global_rng": False,
        "test_ratio_target": float(test_ratio),
        "rounding_rule": "max(1, min(n_u - 1, floor(test_ratio * n_u + 0.5)))",
        "num_users": int(len(user_ids)),
        "train_interactions": int(len(train_df)),
        "test_interactions": int(len(test_df)),
        "actual_train_ratio_pct": round(
            100.0 * len(train_df) / len(interactions_df), 4
        ),
        "actual_test_ratio_pct": round(
            100.0 * len(test_df) / len(interactions_df), 4
        ),
        "min_train_per_user": int(min_train_u or 0),
        "max_train_per_user": int(max_train_u),
        "min_test_per_user": int(min_test_u or 0),
        "max_test_per_user": int(max_test_u),
        "overlap_pairs": int(overlap),
    }
    return train_df, test_df, split_meta


def build_sparse_interaction_matrix(
    interactions_df: pd.DataFrame,
    n_users: int,
    n_artists: int,
    artist_idx_col: str = "artist_idx",
    value_col: str = "log1p_weight",
) -> sparse.csr_matrix:
    """Build a CSR sparse interaction matrix without ever instantiating a dense array."""
    rows = interactions_df["user_idx"].to_numpy(dtype=np.int64)
    cols = interactions_df[artist_idx_col].to_numpy(dtype=np.int64)
    vals = interactions_df[value_col].to_numpy(dtype=np.float64)
    if (cols < 0).any() or (cols >= n_artists).any():
        raise ValueError("Out-of-bounds artist index in interaction matrix construction")
    if (rows < 0).any() or (rows >= n_users).any():
        raise ValueError("Out-of-bounds user index in interaction matrix construction")

    matrix = sparse.csr_matrix(
        (vals, (rows, cols)), shape=(n_users, n_artists), dtype=np.float64
    )
    matrix.sum_duplicates()
    matrix.sort_indices()
    return matrix


def build_friendship_matrices(
    user_friends: pd.DataFrame,
    user_id_to_idx: Dict[int, int],
) -> Tuple[pd.DataFrame, sparse.csr_matrix, sparse.csr_matrix, Dict[str, Any]]:
    """Build undirected adjacency matrix A and row-normalized matrix A_norm aligned with U_active.

    Users with 0 active friends retain an explicit all-zero row in both A and A_norm.
    """
    n_users = len(user_id_to_idx)
    active_ids = set(user_id_to_idx.keys())

    # Filter friendships to active users and explicitly remove any self-loops
    mask_both_active = user_friends["userID"].isin(active_ids) & user_friends[
        "friendID"
    ].isin(active_ids)
    filtered_raw = user_friends[mask_both_active].copy()
    self_loops_removed = int((filtered_raw["userID"] == filtered_raw["friendID"]).sum())
    filtered_raw = filtered_raw[filtered_raw["userID"] != filtered_raw["friendID"]]

    # Symmetrize into canonical undirected pairs then expand to bidirectional directed edges
    undirected_pairs = sorted(
        {
            (int(min(u, v)), int(max(u, v)))
            for u, v in zip(
                filtered_raw["userID"].to_numpy(), filtered_raw["friendID"].to_numpy()
            )
        }
    )

    records: List[Dict[str, int]] = []
    rows: List[int] = []
    cols: List[int] = []
    for u_orig, v_orig in undirected_pairs:
        iu = user_id_to_idx[u_orig]
        iv = user_id_to_idx[v_orig]
        rows.extend([iu, iv])
        cols.extend([iv, iu])
        records.append(
            {
                "user_idx": iu,
                "friend_idx": iv,
                "original_userID": u_orig,
                "original_friendID": v_orig,
            }
        )
        records.append(
            {
                "user_idx": iv,
                "friend_idx": iu,
                "original_userID": v_orig,
                "original_friendID": u_orig,
            }
        )

    friends_active_df = (
        pd.DataFrame(
            records,
            columns=["user_idx", "friend_idx", "original_userID", "original_friendID"],
        )
        .sort_values(["user_idx", "friend_idx"], kind="mergesort")
        .reset_index(drop=True)
    )

    adj = sparse.csr_matrix(
        (np.ones(len(rows), dtype=np.float64), (rows, cols)),
        shape=(n_users, n_users),
        dtype=np.float64,
    )
    adj.sum_duplicates()
    adj.data[:] = 1.0
    adj.sort_indices()

    # Verify exact symmetry and zero diagonal
    if (adj - adj.T).nnz != 0:
        raise AssertionError("Friendship adjacency matrix is not symmetric!")
    if adj.diagonal().sum() != 0:
        raise AssertionError("Friendship adjacency matrix contains self-loops!")

    # Row-normalized matrix: 1/deg(u) for deg(u) > 0, explicit 0.0 row for deg(u) == 0
    degrees = np.asarray(adj.sum(axis=1)).ravel()
    inv_degrees = np.where(degrees > 0, 1.0 / np.maximum(degrees, 1.0), 0.0)
    row_norm = sparse.diags(inv_degrees, format="csr") @ adj
    row_norm = row_norm.tocsr()
    row_norm.sort_indices()

    # Connected components & density on filtered active graph
    n_components, comp_labels = sparse.csgraph.connected_components(
        csgraph=adj, directed=False, return_labels=True
    )
    comp_sizes = sorted(
        pd.Series(comp_labels).value_counts().astype(int).tolist(), reverse=True
    )
    giant_size = comp_sizes[0] if comp_sizes else 0
    density = (
        float(2.0 * len(undirected_pairs) / (n_users * (n_users - 1)))
        if n_users > 1
        else 0.0
    )

    social_meta = {
        "active_users": int(n_users),
        "raw_directed_edges_before_filter": int(len(user_friends)),
        "active_directed_edges": int(adj.nnz),
        "active_undirected_edges": int(len(undirected_pairs)),
        "edges_dropped_due_to_user_filter": int(
            (len(user_friends) // 2) - len(undirected_pairs)
        ),
        "self_loops_removed": self_loops_removed,
        "is_symmetric": True,
        "zero_diagonal_verified": True,
        "graph_density": round(density, 6),
        "connected_components_count": int(n_components),
        "giant_component_nodes": int(giant_size),
        "giant_component_pct": round(100.0 * giant_size / n_users, 4) if n_users else 0.0,
        "degree_min": int(degrees.min()) if n_users else 0,
        "degree_median": float(np.median(degrees)) if n_users else 0.0,
        "degree_mean": round(float(np.mean(degrees)), 4) if n_users else 0.0,
        "degree_max": int(degrees.max()) if n_users else 0,
        "users_with_0_active_friends": int((degrees == 0).sum()),
        "users_with_1_to_3_active_friends": int(((degrees >= 1) & (degrees <= 3)).sum()),
        "users_with_4_to_15_active_friends": int(((degrees >= 4) & (degrees <= 15)).sum()),
        "users_with_16_plus_active_friends": int((degrees >= 16).sum()),
    }

    return friends_active_df, adj, row_norm, social_meta


def classify_friend_subgroup(active_friend_count: int, has_usable_signal: bool) -> str:
    """Assign each user to their C3 friend-count evaluation subgroup."""
    if active_friend_count == 0 or not has_usable_signal:
        return "no_usable_social_signal"
    if active_friend_count <= 3:
        return "1-3_friends"
    if active_friend_count <= 15:
        return "4-15_friends"
    return "16+_friends"


def _compute_usable_social_signal_mask(
    row_norm_friends: sparse.csr_matrix,
    train_matrix_log1p: sparse.csr_matrix,
) -> np.ndarray:
    """Check strictly from training data whether each user has >=1 unseen candidate
    artist with positive friend training interaction (purely descriptive C3 metadata).

    Does NOT compute final recommendation scores or touch any test data.
    """
    raw_social = (row_norm_friends @ train_matrix_log1p).tocsr()
    # Mask out artists the user already listened to in training (zero them out)
    # Using binary indicator of train_matrix_log1p without densifying
    train_binary = train_matrix_log1p.copy()
    train_binary.data[:] = 1.0
    unseen_social = raw_social - raw_social.multiply(train_binary)
    unseen_social.eliminate_zeros()
    row_max = np.asarray(unseen_social.max(axis=1).toarray()).ravel()
    return row_max > 0.0


def run_phase02_preprocessing(
    raw_dir: Path = DATA_RAW_DIR,
    output_dir: Path = DATA_PROCESSED_DIR,
    min_interactions: int = MIN_USER_INTERACTIONS,
    outer_test_ratio: float = OUTER_TEST_RATIO,
    inner_val_ratio: float = INNER_VAL_RATIO,
    base_seed: int = RANDOM_SEED,
    inner_seed_offset: int = INNER_VAL_SEED_OFFSET,
    save_artifacts: bool = True,
) -> Dict[str, Any]:
    """Execute the complete, leakage-free Phase 2 preprocessing pipeline.

    Returns a dictionary containing all prepared DataFrames, sparse matrices,
    mappings, and comprehensive metadata.
    """
    # Step A: Load & validate core raw data
    raw_tables, validation_report = load_and_validate_core_data(raw_dir)
    artists_df = raw_tables["artists"]
    user_artists_df = raw_tables["user_artists"]
    user_friends_df = raw_tables["user_friends"]
    artist_name_map = artists_df.set_index("id")["name"].to_dict()

    # Step B: User filtering (K1: min_interactions >= 5)
    filtered_ua, filter_stats = filter_eligible_users(
        user_artists_df, min_interactions=min_interactions
    )

    # Step C: Deterministic per-user outer train/test split (C1: seed_u = 42 + original_userID)
    outer_train_raw, outer_test_raw, outer_split_meta = deterministic_per_user_split(
        filtered_ua, test_ratio=outer_test_ratio, base_seed=base_seed
    )

    # Verify outer vs inner seed ranges are strictly disjoint
    max_uid = int(filtered_ua["userID"].max())
    min_uid = int(filtered_ua["userID"].min())
    inner_base_seed = int(base_seed) + int(inner_seed_offset)
    if (base_seed + max_uid) >= (inner_base_seed + min_uid):
        raise ValueError(
            "Outer and inner per-user seed ranges overlap; increase inner_seed_offset."
        )

    # Step D: Inner subtrain/validation split from outer_train ONLY (K3)
    subtrain_raw, val_raw, inner_split_meta = deterministic_per_user_split(
        outer_train_raw, test_ratio=inner_val_ratio, base_seed=inner_base_seed
    )

    # Assert strict zero overlap between validation and outer_test
    val_pairs = set(zip(val_raw["userID"].to_numpy(), val_raw["artistID"].to_numpy()))
    outer_test_pairs = set(
        zip(outer_test_raw["userID"].to_numpy(), outer_test_raw["artistID"].to_numpy())
    )
    if len(val_pairs & outer_test_pairs) != 0:
        raise AssertionError("Leakage detected: validation overlaps outer_test!")

    # Step E: Contiguous ID mappings & training-only artist vocabularies (K2)
    active_user_ids = sorted(int(u) for u in filtered_ua["userID"].unique().tolist())
    user_id_to_idx: Dict[int, int] = {uid: idx for idx, uid in enumerate(active_user_ids)}
    idx_to_user_id: Dict[int, int] = {idx: uid for uid, idx in user_id_to_idx.items()}

    # Outer training artist vocabulary (I_train) — strictly from outer_train ONLY
    outer_train_artist_ids = sorted(
        int(a) for a in outer_train_raw["artistID"].unique().tolist()
    )
    artist_id_to_idx: Dict[int, int] = {
        aid: idx for idx, aid in enumerate(outer_train_artist_ids)
    }
    idx_to_artist_id: Dict[int, int] = {
        idx: aid for aid, idx in artist_id_to_idx.items()
    }

    # Inner subtrain artist vocabulary (I_subtrain) — strictly from subtrain ONLY
    subtrain_artist_ids = sorted(
        int(a) for a in subtrain_raw["artistID"].unique().tolist()
    )
    subtrain_artist_id_to_idx: Dict[int, int] = {
        aid: idx for idx, aid in enumerate(subtrain_artist_ids)
    }
    idx_to_subtrain_artist_id: Dict[int, int] = {
        idx: aid for aid, idx in subtrain_artist_id_to_idx.items()
    }

    # Step F: Transform interactions (log1p while preserving raw weight & original IDs)
    outer_train_df = pd.DataFrame(
        {
            "user_idx": outer_train_raw["userID"].map(user_id_to_idx).astype("int64"),
            "artist_idx": outer_train_raw["artistID"].map(artist_id_to_idx).astype("int64"),
            "original_userID": outer_train_raw["userID"].astype("int64"),
            "original_artistID": outer_train_raw["artistID"].astype("int64"),
            "weight": outer_train_raw["weight"].astype("int64"),
            "log1p_weight": np.log1p(outer_train_raw["weight"].to_numpy(dtype=np.float64)),
        }
    )

    outer_test_warm_mask = outer_test_raw["artistID"].isin(artist_id_to_idx)
    outer_test_df = pd.DataFrame(
        {
            "user_idx": outer_test_raw["userID"].map(user_id_to_idx).astype("int64"),
            "artist_idx": outer_test_raw["artistID"]
            .map(artist_id_to_idx)
            .fillna(-1)
            .astype("int64"),
            "original_userID": outer_test_raw["userID"].astype("int64"),
            "original_artistID": outer_test_raw["artistID"].astype("int64"),
            "weight": outer_test_raw["weight"].astype("int64"),
            "log1p_weight": np.log1p(outer_test_raw["weight"].to_numpy(dtype=np.float64)),
            "is_warm_item": outer_test_warm_mask.astype(bool),
        }
    )

    subtrain_df = pd.DataFrame(
        {
            "user_idx": subtrain_raw["userID"].map(user_id_to_idx).astype("int64"),
            "subtrain_artist_idx": subtrain_raw["artistID"]
            .map(subtrain_artist_id_to_idx)
            .astype("int64"),
            "original_userID": subtrain_raw["userID"].astype("int64"),
            "original_artistID": subtrain_raw["artistID"].astype("int64"),
            "weight": subtrain_raw["weight"].astype("int64"),
            "log1p_weight": np.log1p(subtrain_raw["weight"].to_numpy(dtype=np.float64)),
        }
    )

    val_warm_mask = val_raw["artistID"].isin(subtrain_artist_id_to_idx)
    val_df = pd.DataFrame(
        {
            "user_idx": val_raw["userID"].map(user_id_to_idx).astype("int64"),
            "subtrain_artist_idx": val_raw["artistID"]
            .map(subtrain_artist_id_to_idx)
            .fillna(-1)
            .astype("int64"),
            "original_userID": val_raw["userID"].astype("int64"),
            "original_artistID": val_raw["artistID"].astype("int64"),
            "weight": val_raw["weight"].astype("int64"),
            "log1p_weight": np.log1p(val_raw["weight"].to_numpy(dtype=np.float64)),
            "is_warm_subtrain": val_warm_mask.astype(bool),
        }
    )

    n_users = len(user_id_to_idx)
    n_outer_artists = len(artist_id_to_idx)
    n_subtrain_artists = len(subtrain_artist_id_to_idx)

    # Sparse CSR interaction matrices (log1p weights)
    outer_train_matrix = build_sparse_interaction_matrix(
        outer_train_df,
        n_users=n_users,
        n_artists=n_outer_artists,
        artist_idx_col="artist_idx",
        value_col="log1p_weight",
    )
    subtrain_matrix = build_sparse_interaction_matrix(
        subtrain_df,
        n_users=n_users,
        n_artists=n_subtrain_artists,
        artist_idx_col="subtrain_artist_idx",
        value_col="log1p_weight",
    )

    # Step G: Friendship matrices aligned with U_active
    friends_active_df, friendship_adj, friendship_row_norm, social_meta = (
        build_friendship_matrices(user_friends_df, user_id_to_idx)
    )

    # Purely descriptive C3 social-signal usability check on outer_train & subtrain
    outer_has_signal = _compute_usable_social_signal_mask(
        friendship_row_norm, outer_train_matrix
    )
    subtrain_has_signal = _compute_usable_social_signal_mask(
        friendship_row_norm, subtrain_matrix
    )
    active_degrees = np.asarray(friendship_adj.sum(axis=1)).ravel().astype(int)

    # Warm/cold-start artist summaries & per-user profiles
    outer_train_artist_listeners = outer_train_df.groupby("original_artistID")[
        "user_idx"
    ].nunique()
    outer_train_artist_sum_weight = outer_train_df.groupby("original_artistID")[
        "weight"
    ].sum()
    outer_train_artist_sum_log1p = outer_train_df.groupby("original_artistID")[
        "log1p_weight"
    ].sum()

    artist_mapping_outer_df = pd.DataFrame(
        {
            "artist_idx": list(range(n_outer_artists)),
            "original_artistID": outer_train_artist_ids,
            "artist_name": [artist_name_map[a] for a in outer_train_artist_ids],
            "train_unique_listeners": [
                int(outer_train_artist_listeners.get(a, 0))
                for a in outer_train_artist_ids
            ],
            "train_sum_weight": [
                int(outer_train_artist_sum_weight.get(a, 0))
                for a in outer_train_artist_ids
            ],
            "train_sum_log1p_weight": [
                round(float(outer_train_artist_sum_log1p.get(a, 0.0)), 6)
                for a in outer_train_artist_ids
            ],
        }
    )

    subtrain_artist_listeners = subtrain_df.groupby("original_artistID")[
        "user_idx"
    ].nunique()
    artist_mapping_subtrain_df = pd.DataFrame(
        {
            "subtrain_artist_idx": list(range(n_subtrain_artists)),
            "original_artistID": subtrain_artist_ids,
            "artist_name": [artist_name_map[a] for a in subtrain_artist_ids],
            "subtrain_unique_listeners": [
                int(subtrain_artist_listeners.get(a, 0)) for a in subtrain_artist_ids
            ],
        }
    )

    # Warm vs cold-start test artists table (outer_test)
    outer_test_artist_counts = outer_test_df.groupby("original_artistID")[
        "user_idx"
    ].count()
    outer_test_unique_artists = sorted(
        int(a) for a in outer_test_artist_counts.index.tolist()
    )
    warm_cold_outer_df = pd.DataFrame(
        {
            "original_artistID": outer_test_unique_artists,
            "artist_name": [artist_name_map[a] for a in outer_test_unique_artists],
            "is_warm_item": [a in artist_id_to_idx for a in outer_test_unique_artists],
            "artist_idx": [artist_id_to_idx.get(a, -1) for a in outer_test_unique_artists],
            "outer_train_listeners": [
                int(outer_train_artist_listeners.get(a, 0))
                for a in outer_test_unique_artists
            ],
            "outer_test_occurrences": [
                int(outer_test_artist_counts.get(a, 0))
                for a in outer_test_unique_artists
            ],
        }
    )

    # Per-user mapping & split summary table
    raw_u_counts = filtered_ua.groupby("userID")["artistID"].count()
    outer_tr_u_counts = outer_train_df.groupby("user_idx")["artist_idx"].count()
    outer_te_u_counts = outer_test_df.groupby("user_idx")["original_artistID"].count()
    outer_te_warm_u_counts = (
        outer_test_df[outer_test_df["is_warm_item"]]
        .groupby("user_idx")["original_artistID"]
        .count()
    )
    sub_u_counts = subtrain_df.groupby("user_idx")["subtrain_artist_idx"].count()
    val_u_counts = val_df.groupby("user_idx")["original_artistID"].count()
    val_warm_u_counts = (
        val_df[val_df["is_warm_subtrain"]]
        .groupby("user_idx")["original_artistID"]
        .count()
    )

    user_rows = []
    for uidx, orig_uid in enumerate(active_user_ids):
        n_te_total = int(outer_te_u_counts.get(uidx, 0))
        n_te_warm = int(outer_te_warm_u_counts.get(uidx, 0))
        n_val_total = int(val_u_counts.get(uidx, 0))
        n_val_warm = int(val_warm_u_counts.get(uidx, 0))
        deg = int(active_degrees[uidx])
        has_sig = bool(outer_has_signal[uidx])
        user_rows.append(
            {
                "user_idx": uidx,
                "original_userID": orig_uid,
                "raw_artist_count": int(raw_u_counts.get(orig_uid, 0)),
                "outer_train_count": int(outer_tr_u_counts.get(uidx, 0)),
                "outer_test_count": n_te_total,
                "outer_test_warm_count": n_te_warm,
                "outer_test_cold_count": n_te_total - n_te_warm,
                "subtrain_count": int(sub_u_counts.get(uidx, 0)),
                "val_count": n_val_total,
                "val_warm_count": n_val_warm,
                "val_cold_count": n_val_total - n_val_warm,
                "active_friend_count": deg,
                "has_usable_outer_social_signal": has_sig,
                "has_usable_subtrain_social_signal": bool(subtrain_has_signal[uidx]),
                "friend_subgroup_outer": classify_friend_subgroup(deg, has_sig),
                "in_outer_eval": bool(n_te_warm >= 1),
                "in_val_eval": bool(n_val_warm >= 1),
            }
        )
    user_mapping_df = pd.DataFrame(user_rows)

    # Detailed warm/cold & evaluation coverage statistics
    n_outer_test_total = int(len(outer_test_df))
    n_outer_test_warm = int(outer_test_df["is_warm_item"].sum())
    n_outer_test_cold = n_outer_test_total - n_outer_test_warm
    n_outer_test_unique_warm = int(warm_cold_outer_df["is_warm_item"].sum())
    n_outer_test_unique_cold = int((~warm_cold_outer_df["is_warm_item"]).sum())

    n_val_total = int(len(val_df))
    n_val_warm = int(val_df["is_warm_subtrain"].sum())
    n_val_cold = n_val_total - n_val_warm

    eval_outer_users = user_mapping_df[user_mapping_df["in_outer_eval"]]
    eval_val_users = user_mapping_df[user_mapping_df["in_val_eval"]]

    outer_subgroup_counts = (
        eval_outer_users["friend_subgroup_outer"].value_counts().to_dict()
    )

    warm_cold_stats = {
        "outer_test": {
            "total_test_interactions": n_outer_test_total,
            "warm_test_interactions": n_outer_test_warm,
            "warm_test_interactions_pct": round(
                100.0 * n_outer_test_warm / n_outer_test_total, 4
            ),
            "cold_test_interactions": n_outer_test_cold,
            "cold_test_interactions_pct": round(
                100.0 * n_outer_test_cold / n_outer_test_total, 4
            ),
            "distinct_test_artists_total": int(len(warm_cold_outer_df)),
            "distinct_test_artists_warm": n_outer_test_unique_warm,
            "distinct_test_artists_cold": n_outer_test_unique_cold,
            "distinct_test_artists_cold_pct": round(
                100.0 * n_outer_test_unique_cold / len(warm_cold_outer_df), 4
            ),
            "users_with_at_least_1_cold_test_item": int(
                (user_mapping_df["outer_test_cold_count"] >= 1).sum()
            ),
            "users_with_0_warm_test_items_excluded_from_primary_eval": int(
                (~user_mapping_df["in_outer_eval"]).sum()
            ),
            "outer_eval_users_count": int(len(eval_outer_users)),
            "outer_eval_users_with_lt_10_warm_items": int(
                (eval_outer_users["outer_test_warm_count"] < 10).sum()
            ),
            "outer_eval_users_with_eq_10_warm_items": int(
                (eval_outer_users["outer_test_warm_count"] == 10).sum()
            ),
            "mean_warm_test_items_per_eval_user": round(
                float(eval_outer_users["outer_test_warm_count"].mean()), 4
            ),
            "median_warm_test_items_per_eval_user": float(
                eval_outer_users["outer_test_warm_count"].median()
            ),
            "theoretical_max_precision_at_10_warm": round(
                float(
                    (
                        np.minimum(eval_outer_users["outer_test_warm_count"], 10) / 10.0
                    ).mean()
                ),
                4,
            ),
        },
        "inner_validation": {
            "total_val_interactions": n_val_total,
            "warm_val_interactions": n_val_warm,
            "warm_val_interactions_pct": round(100.0 * n_val_warm / n_val_total, 4),
            "cold_val_interactions": n_val_cold,
            "cold_val_interactions_pct": round(100.0 * n_val_cold / n_val_total, 4),
            "users_with_0_warm_val_items_excluded_from_val_eval": int(
                (~user_mapping_df["in_val_eval"]).sum()
            ),
            "val_eval_users_count": int(len(eval_val_users)),
            "mean_warm_val_items_per_eval_user": round(
                float(eval_val_users["val_warm_count"].mean()), 4
            ),
        },
    }

    # Matrix dimensions & sparsity summary
    def _matrix_summary(mat: sparse.csr_matrix, name: str) -> Dict[str, Any]:
        n_rows, n_cols = mat.shape
        total_cells = n_rows * n_cols
        nnz = int(mat.nnz)
        density = nnz / total_cells if total_cells else 0.0
        mem_bytes = int(mat.data.nbytes + mat.indices.nbytes + mat.indptr.nbytes)
        return {
            "name": name,
            "shape": [int(n_rows), int(n_cols)],
            "nnz": nnz,
            "density_pct": round(density * 100.0, 4),
            "sparsity_pct": round((1.0 - density) * 100.0, 4),
            "csr_memory_kb": round(mem_bytes / 1024.0, 2),
            "min_nonzero_value": round(float(mat.data.min()), 6) if nnz else 0.0,
            "median_nonzero_value": round(float(np.median(mat.data)), 6) if nnz else 0.0,
            "mean_nonzero_value": round(float(mat.data.mean()), 6) if nnz else 0.0,
            "max_nonzero_value": round(float(mat.data.max()), 6) if nnz else 0.0,
        }

    social_meta.update(
        {
            "active_users_with_usable_outer_social_signal": int(outer_has_signal.sum()),
            "active_users_without_usable_outer_social_signal": int(
                (~outer_has_signal).sum()
            ),
            "active_users_with_usable_subtrain_social_signal": int(
                subtrain_has_signal.sum()
            ),
            "active_users_without_usable_subtrain_social_signal": int(
                (~subtrain_has_signal).sum()
            ),
            "outer_eval_c3_subgroups": {
                "1-3_friends": int(outer_subgroup_counts.get("1-3_friends", 0)),
                "4-15_friends": int(outer_subgroup_counts.get("4-15_friends", 0)),
                "16+_friends": int(outer_subgroup_counts.get("16+_friends", 0)),
                "no_usable_social_signal": int(
                    outer_subgroup_counts.get("no_usable_social_signal", 0)
                ),
            },
        }
    )

    matrices_meta = {
        "outer_train_matrix_log1p": _matrix_summary(
            outer_train_matrix, "outer_train_matrix_log1p"
        ),
        "subtrain_matrix_log1p": _matrix_summary(
            subtrain_matrix, "subtrain_matrix_log1p"
        ),
        "friendship_adj_matrix": _matrix_summary(
            friendship_adj, "friendship_adj_matrix"
        ),
        "friendship_row_norm_matrix": _matrix_summary(
            friendship_row_norm, "friendship_row_norm_matrix"
        ),
    }

    id_mappings_payload = {
        "num_active_users": n_users,
        "num_outer_train_artists": n_outer_artists,
        "num_subtrain_artists": n_subtrain_artists,
        "user_id_to_idx": {str(k): int(v) for k, v in user_id_to_idx.items()},
        "idx_to_user_id": {str(k): int(v) for k, v in idx_to_user_id.items()},
        "artist_id_to_idx_outer_train": {
            str(k): int(v) for k, v in artist_id_to_idx.items()
        },
        "idx_to_artist_id_outer_train": {
            str(k): int(v) for k, v in idx_to_artist_id.items()
        },
        "artist_id_to_idx_subtrain": {
            str(k): int(v) for k, v in subtrain_artist_id_to_idx.items()
        },
        "idx_to_artist_id_subtrain": {
            str(k): int(v) for k, v in idx_to_subtrain_artist_id.items()
        },
    }

    metadata = {
        "phase": "phase_02_preprocessing",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "reproducibility": {
            "base_random_seed": int(base_seed),
            "outer_seed_formula": f"{int(base_seed)} + original_userID",
            "inner_val_seed_formula": f"{int(inner_base_seed)} + original_userID",
            "uses_global_rng": False,
            "min_user_interactions": int(min_interactions),
            "outer_test_ratio": float(outer_test_ratio),
            "inner_val_ratio": float(inner_val_ratio),
            "weight_transformation": "np.log1p(weight) = ln(1 + weight)",
            "outer_test_untouched_in_vocab_and_val": True,
        },
        "raw_validation": validation_report,
        "user_filtering": filter_stats,
        "outer_split": outer_split_meta,
        "inner_validation_split": inner_split_meta,
        "warm_cold_statistics": warm_cold_stats,
        "friendship_network_after_filtering": social_meta,
        "matrices": matrices_meta,
    }

    saved_files: List[str] = []
    if save_artifacts:
        saved_files = save_phase02_artifacts(
            output_dir=output_dir,
            user_mapping_df=user_mapping_df,
            artist_mapping_outer_df=artist_mapping_outer_df,
            artist_mapping_subtrain_df=artist_mapping_subtrain_df,
            warm_cold_outer_df=warm_cold_outer_df,
            outer_train_df=outer_train_df,
            outer_test_df=outer_test_df,
            subtrain_df=subtrain_df,
            val_df=val_df,
            friends_active_df=friends_active_df,
            outer_train_matrix=outer_train_matrix,
            subtrain_matrix=subtrain_matrix,
            friendship_adj=friendship_adj,
            friendship_row_norm=friendship_row_norm,
            id_mappings_payload=id_mappings_payload,
            metadata=metadata,
        )
        metadata["saved_artifacts"] = saved_files
        (output_dir / "phase02_metadata.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    return {
        "metadata": metadata,
        "id_mappings": id_mappings_payload,
        "user_mapping_df": user_mapping_df,
        "artist_mapping_outer_df": artist_mapping_outer_df,
        "artist_mapping_subtrain_df": artist_mapping_subtrain_df,
        "warm_cold_outer_df": warm_cold_outer_df,
        "outer_train_df": outer_train_df,
        "outer_test_df": outer_test_df,
        "subtrain_df": subtrain_df,
        "val_df": val_df,
        "friends_active_df": friends_active_df,
        "outer_train_matrix": outer_train_matrix,
        "subtrain_matrix": subtrain_matrix,
        "friendship_adj": friendship_adj,
        "friendship_row_norm": friendship_row_norm,
        "saved_files": saved_files,
    }


def save_phase02_artifacts(
    output_dir: Path,
    user_mapping_df: pd.DataFrame,
    artist_mapping_outer_df: pd.DataFrame,
    artist_mapping_subtrain_df: pd.DataFrame,
    warm_cold_outer_df: pd.DataFrame,
    outer_train_df: pd.DataFrame,
    outer_test_df: pd.DataFrame,
    subtrain_df: pd.DataFrame,
    val_df: pd.DataFrame,
    friends_active_df: pd.DataFrame,
    outer_train_matrix: sparse.csr_matrix,
    subtrain_matrix: sparse.csr_matrix,
    friendship_adj: sparse.csr_matrix,
    friendship_row_norm: sparse.csr_matrix,
    id_mappings_payload: Dict[str, Any],
    metadata: Dict[str, Any],
) -> List[str]:
    """Persist all Phase 2 artifacts in efficient, inspectable formats (CSV, JSON, NPZ)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    saved: List[str] = []

    csv_items = [
        ("user_id_mapping.csv", user_mapping_df),
        ("artist_id_mapping_outer_train.csv", artist_mapping_outer_df),
        ("artist_id_mapping_subtrain.csv", artist_mapping_subtrain_df),
        ("warm_cold_artists_outer_test.csv", warm_cold_outer_df),
        ("outer_train_interactions.csv", outer_train_df),
        ("outer_test_interactions.csv", outer_test_df),
        ("subtrain_interactions.csv", subtrain_df),
        ("val_interactions.csv", val_df),
        ("friends_active.csv", friends_active_df),
    ]
    for fname, df in csv_items:
        df.to_csv(output_dir / fname, index=False, encoding="utf-8")
        saved.append(fname)

    npz_items = [
        ("outer_train_matrix_log1p.npz", outer_train_matrix),
        ("subtrain_matrix_log1p.npz", subtrain_matrix),
        ("friendship_adj_matrix.npz", friendship_adj),
        ("friendship_row_norm_matrix.npz", friendship_row_norm),
    ]
    for fname, mat in npz_items:
        sparse.save_npz(output_dir / fname, mat)
        saved.append(fname)

    (output_dir / "id_mappings.json").write_text(
        json.dumps(id_mappings_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    saved.append("id_mappings.json")

    (output_dir / "phase02_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    saved.append("phase02_metadata.json")

    return saved
