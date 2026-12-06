"""Shared Top-K ranking evaluation metrics for Phases 3-6.

Strictly follows the finalized Phase 2 Technical Plan (v2.0):
  - Binary relevance on each user's eligible warm-start test artists (T_u^warm).
  - Precision@K = |TopK_u cap T_u| / K (fixed denominator K, even when |T_u| < K).
  - Recall@K    = |TopK_u cap T_u| / |T_u|.
  - NDCG@K      = DCG@K / IDCG@K where IDCG@K sums 1 / log2(r + 1) for r = 1..min(K, |T_u|).
  - Macro-averaging across all evaluation users U_eval (equal weight per user).
  - Transparent reporting of mean |T_u|, users with < K relevant items, and
    theoretical maximum Precision@K = mean(min(K, |T_u|) / K).
  - Separate descriptive reporting for cold-start test interactions (K2) and
    C3 friend-count subgroups.
"""

from __future__ import annotations

import math
from typing import Any, Collection, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd

C3_SUBGROUP_ORDER: Tuple[str, ...] = (
    "1-3_friends",
    "4-15_friends",
    "16+_friends",
    "no_usable_social_signal",
)


def _validate_top_k_inputs(recommended: Sequence[int], k: int) -> List[int]:
    """Validate K > 0 and verify there are no duplicate items in the Top-K slate."""
    if k <= 0:
        raise ValueError(f"k must be a positive integer, got {k}.")
    top_k = [int(item) for item in recommended[:k]]
    if len(set(top_k)) != len(top_k):
        raise ValueError(
            f"Duplicate items detected in Top-{k} recommendation list: {top_k}"
        )
    return top_k


def precision_at_k(
    recommended: Sequence[int],
    relevant: Collection[int],
    k: int = 10,
) -> float:
    """Compute Precision@K with fixed denominator K (binary relevance)."""
    top_k = _validate_top_k_inputs(recommended, k)
    rel_set = {int(x) for x in relevant}
    hits = sum(1 for item in top_k if item in rel_set)
    return float(hits) / float(k)


def recall_at_k(
    recommended: Sequence[int],
    relevant: Collection[int],
    k: int = 10,
    *,
    allow_empty_relevant: bool = False,
) -> float:
    """Compute Recall@K = hits / |relevant| (binary relevance)."""
    top_k = _validate_top_k_inputs(recommended, k)
    rel_set = {int(x) for x in relevant}
    if len(rel_set) == 0:
        if allow_empty_relevant:
            return 0.0
        raise ValueError(
            "Recall@K is undefined when a user has 0 eligible relevant test items."
        )
    hits = sum(1 for item in top_k if item in rel_set)
    return float(hits) / float(len(rel_set))


def dcg_at_k(
    recommended: Sequence[int],
    relevant: Collection[int],
    k: int = 10,
) -> float:
    """Compute binary DCG@K = sum_{r=1..|top_k|} rel(r) / log2(r + 1)."""
    top_k = _validate_top_k_inputs(recommended, k)
    rel_set = {int(x) for x in relevant}
    dcg = 0.0
    for rank, item in enumerate(top_k, start=1):
        if item in rel_set:
            dcg += 1.0 / math.log2(rank + 1.0)
    return dcg


def idcg_at_k(num_relevant: int, k: int = 10) -> float:
    """Compute ideal binary DCG@K for min(K, num_relevant) top positions."""
    if k <= 0:
        raise ValueError(f"k must be a positive integer, got {k}.")
    if num_relevant < 0:
        raise ValueError(f"num_relevant cannot be negative, got {num_relevant}.")
    ideal_hits = min(int(k), int(num_relevant))
    return sum(1.0 / math.log2(rank + 1.0) for rank in range(1, ideal_hits + 1))


def ndcg_at_k(
    recommended: Sequence[int],
    relevant: Collection[int],
    k: int = 10,
    *,
    allow_empty_relevant: bool = False,
) -> float:
    """Compute binary NDCG@K = DCG@K / IDCG@K."""
    top_k = _validate_top_k_inputs(recommended, k)
    rel_set = {int(x) for x in relevant}
    if len(rel_set) == 0:
        if allow_empty_relevant:
            return 0.0
        raise ValueError(
            "NDCG@K is undefined when a user has 0 eligible relevant test items."
        )
    dcg = 0.0
    for rank, item in enumerate(top_k, start=1):
        if item in rel_set:
            dcg += 1.0 / math.log2(rank + 1.0)
    idcg = idcg_at_k(len(rel_set), k=k)
    return dcg / idcg if idcg > 0.0 else 0.0


def evaluate_recommendations(
    recommendations_by_user: Mapping[int, Sequence[int]],
    relevant_by_user: Mapping[int, Collection[int]],
    eval_user_indices: Sequence[int],
    k: int = 10,
    *,
    allow_empty_relevant: bool = False,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """Evaluate Top-K recommendations with macro-averaged Precision@K, Recall@K, NDCG@K.

    Parameters
    ----------
    recommendations_by_user:
        Mapping ``user_idx -> ordered sequence of recommended artist IDs``.
    relevant_by_user:
        Mapping ``user_idx -> collection of ground-truth relevant artist IDs``.
    eval_user_indices:
        Exact list of evaluation user indices (sorted ascending for determinism).
    k:
        Cutoff rank (default 10).
    allow_empty_relevant:
        Must stay ``False`` for primary warm-start evaluation so zero-relevant users
        cannot silently enter macro-averages.

    Returns
    -------
    summary_dict, per_user_metrics_df
    """
    if k <= 0:
        raise ValueError(f"k must be a positive integer, got {k}.")

    ordered_users = sorted(int(u) for u in eval_user_indices)
    if len(set(ordered_users)) != len(ordered_users):
        raise ValueError("Duplicate user indices provided in eval_user_indices.")
    if len(ordered_users) == 0:
        raise ValueError("eval_user_indices cannot be empty.")

    rows: List[Dict[str, Any]] = []
    unique_recommended_items: set[int] = set()
    total_recs_issued = 0

    for uidx in ordered_users:
        if uidx not in recommendations_by_user:
            raise KeyError(f"Missing recommendations for evaluation user_idx={uidx}.")
        rec_list = _validate_top_k_inputs(recommendations_by_user[uidx], k=k)
        rel_set = {int(x) for x in relevant_by_user.get(uidx, ())}
        if len(rel_set) == 0 and not allow_empty_relevant:
            raise ValueError(
                f"Evaluation user_idx={uidx} has 0 eligible relevant test items."
            )

        hits = sum(1 for item in rec_list if item in rel_set)
        prec = float(hits) / float(k)
        rec = float(hits) / float(len(rel_set)) if len(rel_set) > 0 else 0.0
        ndcg = ndcg_at_k(
            rec_list, rel_set, k=k, allow_empty_relevant=allow_empty_relevant
        )
        theo_max_prec = float(min(k, len(rel_set))) / float(k)

        unique_recommended_items.update(rec_list)
        total_recs_issued += len(rec_list)

        rows.append(
            {
                "user_idx": uidx,
                "num_recommended": len(rec_list),
                "num_relevant": len(rel_set),
                "hits_at_k": int(hits),
                "precision_at_k": prec,
                "recall_at_k": rec,
                "ndcg_at_k": ndcg,
                "theoretical_max_precision_at_k": theo_max_prec,
            }
        )

    per_user_df = pd.DataFrame(rows)

    prec_arr = per_user_df["precision_at_k"].to_numpy(dtype=np.float64)
    rec_arr = per_user_df["recall_at_k"].to_numpy(dtype=np.float64)
    ndcg_arr = per_user_df["ndcg_at_k"].to_numpy(dtype=np.float64)
    rel_arr = per_user_df["num_relevant"].to_numpy(dtype=np.int64)
    hits_arr = per_user_df["hits_at_k"].to_numpy(dtype=np.int64)
    theo_arr = per_user_df["theoretical_max_precision_at_k"].to_numpy(dtype=np.float64)

    mean_prec = float(np.mean(prec_arr))
    mean_rec = float(np.mean(rec_arr))
    mean_ndcg = float(np.mean(ndcg_arr))
    mean_theo_prec = float(np.mean(theo_arr))

    summary: Dict[str, Any] = {
        "k": int(k),
        "num_eval_users": int(len(ordered_users)),
        "precision_at_10" if k == 10 else f"precision_at_{k}": round(mean_prec, 6),
        "recall_at_10" if k == 10 else f"recall_at_{k}": round(mean_rec, 6),
        "ndcg_at_10" if k == 10 else f"ndcg_at_{k}": round(mean_ndcg, 6),
        "exact_precision_at_k": mean_prec,
        "exact_recall_at_k": mean_rec,
        "exact_ndcg_at_k": mean_ndcg,
        "hit_rate_at_k": round(float(np.mean(hits_arr >= 1)), 6),
        "users_with_at_least_1_hit": int(np.sum(hits_arr >= 1)),
        "users_with_0_hits": int(np.sum(hits_arr == 0)),
        "mean_hits_per_user": round(float(np.mean(hits_arr)), 6),
        "max_hits_for_single_user": int(np.max(hits_arr)),
        "mean_relevant_items": round(float(np.mean(rel_arr)), 6),
        "median_relevant_items": float(np.median(rel_arr)),
        "min_relevant_items": int(np.min(rel_arr)),
        "max_relevant_items": int(np.max(rel_arr)),
        "users_with_lt_k_relevant": int(np.sum(rel_arr < k)),
        "users_with_ge_k_relevant": int(np.sum(rel_arr >= k)),
        "theoretical_max_precision_at_k": round(mean_theo_prec, 6),
        "precision_pct_of_theoretical_max": round(
            (100.0 * mean_prec / mean_theo_prec) if mean_theo_prec > 0.0 else 0.0,
            4,
        ),
        "distribution_stats": {
            "precision_std": round(float(np.std(prec_arr, ddof=0)), 6),
            "precision_median": round(float(np.median(prec_arr)), 6),
            "precision_p75": round(float(np.percentile(prec_arr, 75)), 6),
            "precision_max": round(float(np.max(prec_arr)), 6),
            "recall_std": round(float(np.std(rec_arr, ddof=0)), 6),
            "recall_median": round(float(np.median(rec_arr)), 6),
            "recall_p75": round(float(np.percentile(rec_arr, 75)), 6),
            "recall_max": round(float(np.max(rec_arr)), 6),
            "ndcg_std": round(float(np.std(ndcg_arr, ddof=0)), 6),
            "ndcg_median": round(float(np.median(ndcg_arr)), 6),
            "ndcg_p75": round(float(np.percentile(ndcg_arr, 75)), 6),
            "ndcg_max": round(float(np.max(ndcg_arr)), 6),
        },
        "recommendation_slate_stats": {
            "min_recommended_per_user": int(per_user_df["num_recommended"].min()),
            "max_recommended_per_user": int(per_user_df["num_recommended"].max()),
            "total_recommendations_issued": int(total_recs_issued),
            "unique_artists_recommended": int(len(unique_recommended_items)),
        },
    }
    return summary, per_user_df


def evaluate_by_c3_subgroups(
    per_user_df: pd.DataFrame,
    user_mapping_df: pd.DataFrame,
    subgroup_col: str = "friend_subgroup_outer",
    k: int = 10,
) -> Tuple[Dict[str, Dict[str, Any]], pd.DataFrame]:
    """Compute descriptive C3 friend-count subgroup metrics from per-user results."""
    merged = per_user_df.merge(
        user_mapping_df[["user_idx", subgroup_col]],
        on="user_idx",
        how="left",
        validate="one_to_one",
    )
    if merged[subgroup_col].isna().any():
        raise ValueError(f"Missing subgroup label in column '{subgroup_col}'.")

    present_groups = list(dict.fromkeys(merged[subgroup_col].tolist()))
    ordered_groups = [g for g in C3_SUBGROUP_ORDER if g in present_groups] + [
        g for g in present_groups if g not in C3_SUBGROUP_ORDER
    ]

    subgroup_dict: Dict[str, Dict[str, Any]] = {}
    rows: List[Dict[str, Any]] = []
    total_users = len(merged)

    for grp in ordered_groups:
        sub = merged[merged[subgroup_col] == grp]
        n_u = int(len(sub))
        prec_mean = float(sub["precision_at_k"].mean())
        rec_mean = float(sub["recall_at_k"].mean())
        ndcg_mean = float(sub["ndcg_at_k"].mean())
        hit_rate = float((sub["hits_at_k"] >= 1).mean())
        mean_rel = float(sub["num_relevant"].mean())
        theo_prec = float(sub["theoretical_max_precision_at_k"].mean())

        entry = {
            "subgroup": grp,
            "user_count": n_u,
            "user_share_pct": round(100.0 * n_u / total_users, 4) if total_users else 0.0,
            "precision_at_10" if k == 10 else f"precision_at_{k}": round(prec_mean, 6),
            "recall_at_10" if k == 10 else f"recall_at_{k}": round(rec_mean, 6),
            "ndcg_at_10" if k == 10 else f"ndcg_at_{k}": round(ndcg_mean, 6),
            "hit_rate_at_k": round(hit_rate, 6),
            "mean_relevant_items": round(mean_rel, 6),
            "theoretical_max_precision_at_k": round(theo_prec, 6),
        }
        subgroup_dict[grp] = entry
        rows.append(entry)

    return subgroup_dict, pd.DataFrame(rows)


def evaluate_secondary_unfiltered_test(
    recommendations_by_user_artist_idx: Mapping[int, Sequence[int]],
    outer_test_df: pd.DataFrame,
    idx_to_artist_id: Mapping[int, int],
    primary_eval_user_indices: Sequence[int],
    all_active_user_indices: Sequence[int],
    k: int = 10,
) -> Dict[str, Any]:
    """Secondary K2 descriptive evaluation on the unfiltered outer test set (including cold-start).

    Maps each user's Top-K recommended ``artist_idx`` values back to ``original_artistID``
    and evaluates against the full original outer test set ``T_u^all`` (warm + cold-start).
    Cold-start test artists never appear in ``I_train``, so they are unrecoverable misses
    under any collaborative/popularity model restricted to ``I_train``.

    Clearly separated from primary warm-start metrics per Approved Decision K2.
    """
    recs_orig_id: Dict[int, List[int]] = {
        int(u): [int(idx_to_artist_id[int(a)]) for a in rec_list]
        for u, rec_list in recommendations_by_user_artist_idx.items()
    }
    all_test_by_user: Dict[int, set[int]] = (
        outer_test_df.groupby("user_idx")["original_artistID"]
        .apply(lambda s: set(int(x) for x in s.tolist()))
        .to_dict()
    )

    on_primary_users, _ = evaluate_recommendations(
        recommendations_by_user=recs_orig_id,
        relevant_by_user=all_test_by_user,
        eval_user_indices=primary_eval_user_indices,
        k=k,
        allow_empty_relevant=False,
    )
    on_all_active_users, _ = evaluate_recommendations(
        recommendations_by_user=recs_orig_id,
        relevant_by_user=all_test_by_user,
        eval_user_indices=all_active_user_indices,
        k=k,
        allow_empty_relevant=False,
    )

    return {
        "evaluation_scope": "secondary_descriptive_unfiltered_including_cold_start",
        "note": (
            "Secondary K2 descriptive reference only. Evaluates the exact same "
            "I_train-restricted Top-K recommendations against the unfiltered outer "
            "test set (warm + cold-start artists). Primary benchmark metrics are "
            "always the warm-start metrics on the 1,875 primary evaluation users."
        ),
        "on_primary_eval_users_unfiltered_test": on_primary_users,
        "on_all_active_users_unfiltered_test": on_all_active_users,
    }
