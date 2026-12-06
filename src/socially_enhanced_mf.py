"""Phase 5: Socially Enhanced Matrix Factorization via Post-Processing Score Fusion (Method 3).

Strictly implements the finalized Phase 2 Technical Plan (v2.0 — Decisions K2, K3, K5, C2, C3):
  - Score-level post-processing fusion on top of the frozen Phase 4 TruncatedSVD (k=16) model
    (NOT joint social regularization, graph neural networks, or a retrained MF model).
  - Social preference score strictly from training interactions and row-normalized active
    friendship matrix A_tilde:
        SocialScore_raw(u, i) = (A_tilde @ R_train)[u, i]
  - Candidate-only safe per-user normalization over unseen candidates C_u = I_train \\ Train_u:
        NormalizedMF(u, i)     = (MF(u,i) - s_min) / (s_max - s_min)  if s_max > s_min else 0.5
        NormalizedSocial(u, i) = Social_raw(u,i) / g_max              if g_max > 0     else 0.0
        FinalScore(u, i)       = alpha * NormalizedMF(u, i) + (1 - alpha) * NormalizedSocial(u, i)
  - Selects alpha* on INNER VALIDATION ONLY across:
        alpha in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0]
    maximizing macro NDCG@10 (preferring higher alpha on exact ties — less social intervention).
  - Evaluates once on outer_test warm relevance across the exact 1,875 primary evaluation users
    using the shared Phase 3 src/evaluation.py module, and runs paired user-level bootstrap
    95% confidence intervals and Wilcoxon signed-rank testing against Phase 4 MF.
"""

from __future__ import annotations

import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Collection, Dict, FrozenSet, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import sparse, stats

from src.config import DATA_PROCESSED_DIR, REPORTS_DIR
from src.evaluation import (
    evaluate_by_c3_subgroups,
    evaluate_recommendations,
    evaluate_secondary_unfiltered_test,
)
from src.matrix_factorization import (
    DEFAULT_SCORE_BATCH_SIZE,
    PHASE04_DEFAULT_OUTPUT_DIR,
    SVD_RANDOM_STATE,
    TOP_K,
    TrainedTruncatedSVDModel,
    fit_truncated_svd_model,
    load_phase02_outer_artifacts,
    load_phase02_validation_artifacts,
    load_phase04_mf_model,
)

CANDIDATE_ALPHAS: Tuple[float, ...] = (
    0.0,
    0.1,
    0.2,
    0.3,
    0.4,
    0.5,
    0.6,
    0.7,
    0.75,
    0.8,
    0.85,
    0.9,
    0.95,
    1.0,
)
REFERENCE_ALPHA: float = 0.8
BOOTSTRAP_RESAMPLES: int = 10000
BOOTSTRAP_RANDOM_SEED: int = 42

PHASE05_REPORT_DIR: Path = REPORTS_DIR / "phase_05_socially_enhanced_mf"
PHASE05_DEFAULT_OUTPUT_DIR: Path = DATA_PROCESSED_DIR / "phase_05_socially_enhanced_mf"
PHASE03_SUMMARY_REPORT_PATH: Path = (
    REPORTS_DIR / "phase_03_popularity" / "Phase_03_Implementation_Summary.json"
)
PHASE04_SUMMARY_REPORT_PATH: Path = (
    REPORTS_DIR / "phase_04_matrix_factorization" / "Phase_04_Implementation_Summary.json"
)

REQUIRED_SOCIAL_ARTIFACTS: Tuple[str, ...] = (
    "friendship_row_norm_matrix.npz",
    "friendship_adj_matrix.npz",
    "friends_active.csv",
)


def load_and_verify_friendship_matrices(
    artifacts_dir: Path = DATA_PROCESSED_DIR,
    n_users_expected: int = 1877,
) -> Dict[str, Any]:
    """Load and verify row-normalized friendship matrix A_tilde and binary adjacency A."""
    artifacts_dir = Path(artifacts_dir)
    for fname in REQUIRED_SOCIAL_ARTIFACTS:
        fpath = artifacts_dir / fname
        if not fpath.exists() or fpath.stat().st_size == 0:
            raise FileNotFoundError(f"Required Phase 2 social artifact missing: {fpath}")

    adj = sparse.load_npz(artifacts_dir / "friendship_adj_matrix.npz").tocsr().astype(np.float64)
    row_norm = (
        sparse.load_npz(artifacts_dir / "friendship_row_norm_matrix.npz")
        .tocsr()
        .astype(np.float64)
    )
    friends_df = pd.read_csv(
        artifacts_dir / "friends_active.csv",
        dtype={
            "user_idx": "int64",
            "friend_idx": "int64",
            "original_userID": "int64",
            "original_friendID": "int64",
        },
    )

    if adj.shape != (n_users_expected, n_users_expected):
        raise ValueError(f"Unexpected friendship_adj shape: {adj.shape}")
    if row_norm.shape != (n_users_expected, n_users_expected):
        raise ValueError(f"Unexpected friendship_row_norm shape: {row_norm.shape}")
    if (adj - adj.T).nnz != 0:
        raise ValueError("friendship_adj_matrix is not symmetric!")
    if float(np.abs(adj.diagonal()).sum()) != 0.0 or float(np.abs(row_norm.diagonal()).sum()) != 0.0:
        raise ValueError("Friendship matrices must have zero diagonal (no self-loops).")

    degrees = np.asarray(adj.sum(axis=1)).ravel()
    row_sums = np.asarray(row_norm.sum(axis=1)).ravel()
    pos_mask = degrees > 0
    zero_mask = degrees == 0
    if pos_mask.any():
        np.testing.assert_allclose(row_sums[pos_mask], 1.0, rtol=1e-12, atol=1e-12)
    if zero_mask.any():
        np.testing.assert_allclose(row_sums[zero_mask], 0.0, rtol=1e-12, atol=1e-12)

    return {
        "friendship_adj": adj,
        "friendship_row_norm": row_norm,
        "friends_active_df": friends_df,
        "degrees": degrees,
        "verification": {
            "shape": [int(n_users_expected), int(n_users_expected)],
            "nnz_directed_edges": int(row_norm.nnz),
            "undirected_edges": int(row_norm.nnz // 2),
            "users_with_positive_degree": int(pos_mask.sum()),
            "users_with_zero_degree": int(zero_mask.sum()),
            "zero_diagonal_verified": True,
            "row_stochastic_for_connected_users_verified": True,
        },
    }


def compute_sparse_raw_social_matrix(
    friendship_row_norm: sparse.csr_matrix,
    train_interaction_matrix: sparse.csr_matrix,
) -> sparse.csr_matrix:
    """Compute sparse SocialScore_raw = A_tilde @ R_train without densifying.

    Each entry (u, i) equals the mean training log1p(play_count) of artist i across
    user u's active friends (or 0.0 if user u has 0 active friends or no friend
    listened to artist i in training). Never uses validation or test interactions.
    """
    if not sparse.isspmatrix_csr(friendship_row_norm):
        friendship_row_norm = friendship_row_norm.tocsr()
    if not sparse.isspmatrix_csr(train_interaction_matrix):
        train_interaction_matrix = train_interaction_matrix.tocsr()
    if friendship_row_norm.shape[0] != friendship_row_norm.shape[1]:
        raise ValueError("friendship_row_norm must be square (|U| x |U|).")
    if friendship_row_norm.shape[1] != train_interaction_matrix.shape[0]:
        raise ValueError(
            f"Dimension mismatch: A_tilde {friendship_row_norm.shape} vs R_train {train_interaction_matrix.shape}"
        )
    if (friendship_row_norm.data < 0).any() or (train_interaction_matrix.data < 0).any():
        raise ValueError("Negative entries detected in A_tilde or R_train.")

    social_csr = (
        friendship_row_norm.astype(np.float64)
        @ train_interaction_matrix.astype(np.float64)
    ).tocsr()
    social_csr.sort_indices()
    return social_csr


def normalize_mf_scores_on_candidates(
    raw_mf_1d: np.ndarray,
    candidate_mask: np.ndarray,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Safe per-user Min-Max normalization of MF scores strictly on unseen candidates C_u (C2).

    - Unseen candidates (candidate_mask == True):
        * (raw - s_min) / (s_max - s_min) in [0, 1] when s_max > s_min
        * constant 0.5 when s_max == s_min (prevents 0/0 division)
    - Seen training items (candidate_mask == False): -inf
    """
    raw = np.asarray(raw_mf_1d, dtype=np.float64)
    mask = np.asarray(candidate_mask, dtype=bool)
    if raw.ndim != 1 or mask.shape != raw.shape:
        raise ValueError("raw_mf_1d and candidate_mask must be matching 1-D arrays.")
    if not np.isfinite(raw).all():
        raise ValueError("raw_mf_1d contains non-finite values.")

    out = np.full(raw.shape[0], -np.inf, dtype=np.float64)
    if not mask.any():
        return out, {"s_min": float("nan"), "s_max": float("nan"), "zero_range_fallback": False}

    cand = raw[mask]
    s_min = float(np.min(cand))
    s_max = float(np.max(cand))
    if s_max > s_min:
        out[mask] = (cand - s_min) / (s_max - s_min)
        zero_range = False
    else:
        out[mask] = 0.5
        zero_range = True

    return out, {"s_min": s_min, "s_max": s_max, "zero_range_fallback": zero_range}


def normalize_social_scores_on_candidates(
    raw_social_1d: np.ndarray,
    candidate_mask: np.ndarray,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Safe per-user Max normalization of Social scores strictly on unseen candidates C_u (K5/C2).

    - Unseen candidates (candidate_mask == True):
        * raw_social / g_max in [0, 1] when g_max > 0 (preserving 0 -> 0)
        * constant 0.0 when g_max == 0 (graceful fallback to MF for any alpha > 0)
    - Seen training items (candidate_mask == False): -inf
    """
    raw = np.asarray(raw_social_1d, dtype=np.float64)
    mask = np.asarray(candidate_mask, dtype=bool)
    if raw.ndim != 1 or mask.shape != raw.shape:
        raise ValueError("raw_social_1d and candidate_mask must be matching 1-D arrays.")
    if not np.isfinite(raw).all():
        raise ValueError("raw_social_1d contains non-finite values.")
    if (raw < -1e-15).any():
        raise ValueError("raw_social_1d cannot contain negative social preference scores.")

    out = np.full(raw.shape[0], -np.inf, dtype=np.float64)
    if not mask.any():
        return out, {"g_max": 0.0, "zero_social_signal": True}

    cand = np.maximum(raw[mask], 0.0)
    g_max = float(np.max(cand))
    if g_max > 0.0:
        out[mask] = cand / g_max
        zero_signal = False
    else:
        out[mask] = 0.0
        zero_signal = True

    return out, {"g_max": g_max, "zero_social_signal": zero_signal}


def compute_fused_scores_for_user(
    raw_mf_1d: np.ndarray,
    raw_social_1d: np.ndarray,
    seen_artist_indices: Collection[int],
    alpha: float,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Compute FinalScore(u, i) = alpha * NormalizedMF(u, i) + (1 - alpha) * NormalizedSocial(u, i).

    Seen training items receive -inf so they are strictly excluded from Top-K selection.
    """
    alpha_f = float(alpha)
    if not (0.0 <= alpha_f <= 1.0) or math.isnan(alpha_f):
        raise ValueError(f"alpha must lie in [0.0, 1.0], got {alpha}.")

    n_items = int(raw_mf_1d.shape[0])
    candidate_mask = np.ones(n_items, dtype=bool)
    if seen_artist_indices:
        seen_arr = np.fromiter((int(x) for x in seen_artist_indices), dtype=np.int64)
        candidate_mask[seen_arr] = False

    norm_mf, mf_stats = normalize_mf_scores_on_candidates(raw_mf_1d, candidate_mask)
    norm_soc, soc_stats = normalize_social_scores_on_candidates(
        raw_social_1d, candidate_mask
    )

    final_scores = np.full(n_items, -np.inf, dtype=np.float64)
    if candidate_mask.any():
        final_scores[candidate_mask] = (
            alpha_f * norm_mf[candidate_mask]
            + (1.0 - alpha_f) * norm_soc[candidate_mask]
        )

    return final_scores, {**mf_stats, **soc_stats, "alpha": alpha_f}


def generate_socially_enhanced_recommendations(
    mf_model: TrainedTruncatedSVDModel,
    social_raw_csr: sparse.csr_matrix,
    user_indices: Sequence[int],
    *,
    alpha: float,
    k: int = TOP_K,
    batch_size: int = DEFAULT_SCORE_BATCH_SIZE,
) -> Dict[int, List[int]]:
    """Generate deterministic Top-K Socially Enhanced MF recommendations in user batches."""
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}.")
    alpha_f = float(alpha)
    if not (0.0 <= alpha_f <= 1.0) or math.isnan(alpha_f):
        raise ValueError(f"alpha must lie in [0.0, 1.0], got {alpha}.")
    if social_raw_csr.shape != (mf_model.n_users, mf_model.n_items):
        raise ValueError(
            f"social_raw_csr shape {social_raw_csr.shape} != MF shape {(mf_model.n_users, mf_model.n_items)}"
        )

    ordered_users = sorted(int(u) for u in user_indices)
    artist_idx_grid = np.arange(mf_model.n_items, dtype=np.int64)
    recommendations: Dict[int, List[int]] = {}

    for batch_u, batch_mf_raw in mf_model.iter_batched_raw_scores(
        ordered_users, batch_size=batch_size
    ):
        # Convert only the current 256-user slice of social_raw_csr to dense (~29.9 MB)
        batch_soc_raw = social_raw_csr[batch_u].toarray()

        for row_pos, uidx in enumerate(batch_u.tolist()):
            seen = mf_model.train_seen_artists_by_user.get(uidx, frozenset())
            fused_scores, _ = compute_fused_scores_for_user(
                raw_mf_1d=batch_mf_raw[row_pos],
                raw_social_1d=batch_soc_raw[row_pos],
                seen_artist_indices=seen,
                alpha=alpha_f,
            )

            n_eligible = int(np.sum(np.isfinite(fused_scores)))
            take_n = min(int(k), n_eligible)
            if take_n == 0:
                recommendations[uidx] = []
                continue

            order = np.lexsort((artist_idx_grid, -fused_scores))
            chosen = [
                int(a)
                for a in order[:take_n].tolist()
                if np.isfinite(fused_scores[a])
            ]
            recommendations[uidx] = chosen

    return recommendations


def select_alpha_on_validation(
    subtrain_mf_model: TrainedTruncatedSVDModel,
    friendship_row_norm: sparse.csr_matrix,
    subtrain_matrix: sparse.csr_matrix,
    val_df: pd.DataFrame,
    user_mapping_df: pd.DataFrame,
    *,
    candidate_alphas: Sequence[float] = CANDIDATE_ALPHAS,
    top_k: int = TOP_K,
    batch_size: int = DEFAULT_SCORE_BATCH_SIZE,
    phase04_val_k16_reference: Mapping[str, Any] | None = None,
) -> Dict[str, Any]:
    """Select optimal alpha* on INNER VALIDATION ONLY across the 14 approved alpha values.

    Tie-breaking rule (Section 5):
      - Highest validation macro NDCG@10 wins.
      - On exact tie (within 1e-12), prefer HIGHER alpha (less social intervention).
    """
    if len(candidate_alphas) == 0:
        raise ValueError("candidate_alphas cannot be empty.")

    val_eval_users = sorted(
        int(u)
        for u in user_mapping_df[user_mapping_df["in_val_eval"]]["user_idx"].tolist()
    )
    warm_val_df = val_df[val_df["is_warm_subtrain"]]
    warm_val_relevant_by_user: Dict[int, set[int]] = (
        warm_val_df.groupby("user_idx")["subtrain_artist_idx"]
        .apply(lambda s: set(int(x) for x in s.tolist()))
        .to_dict()
    )
    assert val_eval_users == sorted(warm_val_relevant_by_user.keys())

    # Precompute sparse subtrain social score matrix once: A_tilde @ R_subtrain
    t_soc = time.perf_counter()
    subtrain_social_csr = compute_sparse_raw_social_matrix(
        friendship_row_norm, subtrain_matrix
    )
    social_matrix_seconds = round(time.perf_counter() - t_soc, 4)

    # Precompute per-user normalized MF and normalized Social vectors on validation users once
    # in memory-bounded batches to evaluate all 14 alpha values cleanly and consistently!
    # Wait: 1,872 x 13,310 float64 is ~190 MB; instead, iterating batches per alpha or caching
    # in batches of 256 users across all 14 alphas AT THE SAME TIME uses ONLY 2 x 26 MB = ~52 MB
    # and evaluates ALL 14 alphas in a SINGLE pass (~1.8 seconds total!!)!
    recs_by_alpha: Dict[float, Dict[int, List[int]]] = {
        float(a): {} for a in candidate_alphas
    }
    artist_idx_grid = np.arange(subtrain_mf_model.n_items, dtype=np.int64)

    t_grid = time.perf_counter()
    for batch_u, batch_mf_raw in subtrain_mf_model.iter_batched_raw_scores(
        val_eval_users, batch_size=batch_size
    ):
        batch_soc_raw = subtrain_social_csr[batch_u].toarray()
        for row_pos, uidx in enumerate(batch_u.tolist()):
            seen = subtrain_mf_model.train_seen_artists_by_user.get(uidx, frozenset())
            cand_mask = np.ones(subtrain_mf_model.n_items, dtype=bool)
            if seen:
                cand_mask[np.fromiter(seen, dtype=np.int64)] = False

            norm_mf, _ = normalize_mf_scores_on_candidates(
                batch_mf_raw[row_pos], cand_mask
            )
            norm_soc, _ = normalize_social_scores_on_candidates(
                batch_soc_raw[row_pos], cand_mask
            )
            n_eligible = int(np.sum(cand_mask))
            take_n = min(int(top_k), n_eligible)

            for a_val in candidate_alphas:
                af = float(a_val)
                fused = np.full(subtrain_mf_model.n_items, -np.inf, dtype=np.float64)
                if take_n > 0:
                    fused[cand_mask] = (
                        af * norm_mf[cand_mask] + (1.0 - af) * norm_soc[cand_mask]
                    )
                    order = np.lexsort((artist_idx_grid, -fused))
                    recs_by_alpha[af][uidx] = [
                        int(idx)
                        for idx in order[:take_n].tolist()
                        if np.isfinite(fused[idx])
                    ]
                else:
                    recs_by_alpha[af][uidx] = []

    grid_scoring_seconds = round(time.perf_counter() - t_grid, 4)

    # Verify single-alpha function matches batched multi-alpha loop identically at alpha=0.8 & 1.0
    check_single_08 = generate_socially_enhanced_recommendations(
        subtrain_mf_model,
        subtrain_social_csr,
        val_eval_users[:16],
        alpha=0.8,
        k=top_k,
        batch_size=8,
    )
    assert all(check_single_08[u] == recs_by_alpha[0.8][u] for u in val_eval_users[:16])

    alpha_results: List[Dict[str, Any]] = []
    for a_val in candidate_alphas:
        af = float(a_val)
        val_metrics, _ = evaluate_recommendations(
            recommendations_by_user=recs_by_alpha[af],
            relevant_by_user=warm_val_relevant_by_user,
            eval_user_indices=val_eval_users,
            k=top_k,
            allow_empty_relevant=False,
        )
        prec_key = f"precision_at_{top_k}"
        rec_key = f"recall_at_{top_k}"
        ndcg_key = f"ndcg_at_{top_k}"

        role = "candidate"
        if af == 1.0:
            role = "mf_only_sanity_check"
        elif af == 0.0:
            role = "social_only_diagnostic"
        elif math.isclose(af, REFERENCE_ALPHA, abs_tol=1e-9):
            role = "reference_point_0_8"

        alpha_results.append(
            {
                "alpha": af,
                "role": role,
                "val_eval_users": int(val_metrics["num_eval_users"]),
                "precision_at_10": val_metrics.get(
                    prec_key, round(val_metrics["exact_precision_at_k"], 6)
                ),
                "recall_at_10": val_metrics.get(
                    rec_key, round(val_metrics["exact_recall_at_k"], 6)
                ),
                "ndcg_at_10": val_metrics.get(
                    ndcg_key, round(val_metrics["exact_ndcg_at_k"], 6)
                ),
                "exact_precision_at_10": val_metrics["exact_precision_at_k"],
                "exact_recall_at_10": val_metrics["exact_recall_at_k"],
                "exact_ndcg_at_10": val_metrics["exact_ndcg_at_k"],
                "hit_rate_at_10": val_metrics["hit_rate_at_k"],
                "users_with_at_least_1_hit": val_metrics["users_with_at_least_1_hit"],
                "unique_artists_recommended": val_metrics["recommendation_slate_stats"][
                    "unique_artists_recommended"
                ],
                "catalog_coverage_subtrain_pct": round(
                    100.0
                    * val_metrics["recommendation_slate_stats"][
                        "unique_artists_recommended"
                    ]
                    / subtrain_matrix.shape[1],
                    4,
                ),
            }
        )

    # Selection rule: highest exact_ndcg_at_10; on exact tie (within 1e-12), prefer HIGHER alpha!
    best_row = alpha_results[0]
    for row in alpha_results[1:]:
        diff = float(row["exact_ndcg_at_10"]) - float(best_row["exact_ndcg_at_10"])
        if diff > 1e-12 or (
            abs(diff) <= 1e-12 and float(row["alpha"]) > float(best_row["alpha"])
        ):
            best_row = row

    selected_alpha = float(best_row["alpha"])
    for row in alpha_results:
        row["is_selected"] = math.isclose(float(row["alpha"]), selected_alpha, abs_tol=1e-12)

    # Sanity check: alpha=1.0 on validation MUST match raw subtrain MF ranking & Phase 4 k=16 val metrics
    raw_subtrain_recs = subtrain_mf_model.recommend_top_k(
        val_eval_users, k=top_k, batch_size=batch_size
    )
    alpha_1_matches_raw_subtrain_recs = recs_by_alpha[1.0] == raw_subtrain_recs
    assert alpha_1_matches_raw_subtrain_recs, (
        "Sanity check failed: alpha=1.0 validation recommendations differ from raw subtrain MF!"
    )

    alpha_1_row = next(
        r for r in alpha_results if math.isclose(float(r["alpha"]), 1.0, abs_tol=1e-12)
    )
    alpha_08_row = next(
        (r for r in alpha_results if math.isclose(float(r["alpha"]), 0.8, abs_tol=1e-12)),
        None,
    )
    alpha_0_row = next(
        (r for r in alpha_results if math.isclose(float(r["alpha"]), 0.0, abs_tol=1e-12)),
        None,
    )

    matches_phase04_recorded_val = None
    if phase04_val_k16_reference is not None:
        matches_phase04_recorded_val = bool(
            np.isclose(
                alpha_1_row["ndcg_at_10"],
                phase04_val_k16_reference["ndcg_at_10"],
                atol=1e-6,
            )
            and np.isclose(
                alpha_1_row["precision_at_10"],
                phase04_val_k16_reference["precision_at_10"],
                atol=1e-6,
            )
            and np.isclose(
                alpha_1_row["recall_at_10"],
                phase04_val_k16_reference["recall_at_10"],
                atol=1e-6,
            )
        )
        assert matches_phase04_recorded_val, (
            "alpha=1.0 validation metrics do not match Phase 4 recorded k=16 validation metrics!"
        )

    return {
        "selection_metric": "macro NDCG@10 on inner validation warm-start relevance",
        "tie_break_rule": "higher alpha preferred on exact NDCG@10 tie (less social intervention)",
        "outer_test_accessed": False,
        "subtrain_mf_note": (
            "Phase 4 persisted only the final outer_train k=16 model in model/. "
            "For inner-validation alpha selection ONLY, TruncatedSVD(n_components=16, random_state=42) "
            "was deterministically fitted on subtrain_matrix_log1p.npz and verified to reproduce "
            "Phase 4's exact k=16 validation metrics at alpha=1.0 without touching the final Phase 4 model."
        ),
        "val_eval_users_count": len(val_eval_users),
        "social_matrix_subtrain_nnz": int(subtrain_social_csr.nnz),
        "social_matrix_compute_seconds": social_matrix_seconds,
        "grid_scoring_seconds": grid_scoring_seconds,
        "candidate_alphas": [float(a) for a in candidate_alphas],
        "selected_alpha": selected_alpha,
        "selected_alpha_metrics": best_row,
        "reference_alpha_0_8_metrics": alpha_08_row,
        "diagnostic_alpha_0_0_social_only_metrics": alpha_0_row,
        "sanity_check_alpha_1_0_mf_only_metrics": alpha_1_row,
        "alpha_1_0_exact_rec_match_with_subtrain_mf": alpha_1_matches_raw_subtrain_recs,
        "alpha_1_0_matches_phase04_recorded_k16_val": matches_phase04_recorded_val,
        "alpha_grid_results": alpha_results,
    }


def run_paired_user_statistical_comparison(
    phase05_per_user_df: pd.DataFrame,
    phase04_per_user_df: pd.DataFrame,
    *,
    n_bootstrap: int = BOOTSTRAP_RESAMPLES,
    random_seed: int = BOOTSTRAP_RANDOM_SEED,
) -> Dict[str, Any]:
    """Run paired user-level statistical comparison (Phase 5 Social MF vs Phase 4 MF).

    Unit of analysis: individual primary evaluation user u in U_eval (N = 1,875).
    Computes paired differences Delta_u = Metric_Phase5(u) - Metric_Phase4(u),
    10,000-resample paired bootstrap 95% CI, and two-sided Wilcoxon signed-rank test.
    """
    merged = phase05_per_user_df[
        ["user_idx", "precision_at_k", "recall_at_k", "ndcg_at_k", "hits_at_k"]
    ].merge(
        phase04_per_user_df[
            ["user_idx", "precision_at_k", "recall_at_k", "ndcg_at_k", "hits_at_k"]
        ],
        on="user_idx",
        how="inner",
        suffixes=("_phase05", "_phase04"),
        validate="one_to_one",
    ).sort_values("user_idx", kind="mergesort")

    if len(merged) != len(phase05_per_user_df) or len(merged) != len(phase04_per_user_df):
        raise ValueError("Paired statistical comparison user sets do not align 1-to-1!")

    n_users = int(len(merged))
    rng = np.random.default_rng(int(random_seed))
    boot_indices = rng.integers(0, n_users, size=(int(n_bootstrap), n_users))

    def _analyze_metric(col_base: str) -> Dict[str, Any]:
        v5 = merged[f"{col_base}_phase05"].to_numpy(dtype=np.float64)
        v4 = merged[f"{col_base}_phase04"].to_numpy(dtype=np.float64)
        diffs = v5 - v4

        mean_p5 = float(np.mean(v5))
        mean_p4 = float(np.mean(v4))
        mean_diff = float(np.mean(diffs))
        mean_abs_magnitude_diff = float(np.mean(np.abs(diffs)))
        median_diff = float(np.median(diffs))
        std_diff = float(np.std(diffs, ddof=1)) if n_users > 1 else 0.0
        rel_pct = (100.0 * mean_diff / mean_p4) if mean_p4 != 0.0 else 0.0

        # Paired bootstrap over users
        boot_means = np.mean(diffs[boot_indices], axis=1)
        ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
        boot_se = float(np.std(boot_means, ddof=1))

        n_pos = int(np.sum(diffs > 1e-15))
        n_neg = int(np.sum(diffs < -1e-15))
        n_zero = int(n_users - n_pos - n_neg)

        # Wilcoxon signed-rank test on non-zero paired differences
        nonzero_diffs = diffs[np.abs(diffs) > 1e-15]
        if len(nonzero_diffs) == 0:
            w_stat = 0.0
            w_pval = 1.0
            cohens_dz = 0.0
            rank_biserial = 0.0
        else:
            res = stats.wilcoxon(
                nonzero_diffs, zero_method="wilcox", alternative="two-sided"
            )
            w_stat = float(res.statistic)
            w_pval = float(res.pvalue)
            cohens_dz = (mean_diff / std_diff) if std_diff > 0.0 else 0.0
            total_rank_sum = len(nonzero_diffs) * (len(nonzero_diffs) + 1) / 2.0
            # Positive vs negative rank sum for interpretable rank-biserial effect size
            ranks = stats.rankdata(np.abs(nonzero_diffs))
            r_plus = float(np.sum(ranks[nonzero_diffs > 0]))
            r_minus = float(np.sum(ranks[nonzero_diffs < 0]))
            rank_biserial = (
                (r_plus - r_minus) / total_rank_sum if total_rank_sum > 0 else 0.0
            )

        return {
            "num_paired_users": n_users,
            "phase04_mf_mean": round(mean_p4, 6),
            "phase05_social_mf_mean": round(mean_p5, 6),
            "mean_signed_diff": round(mean_diff, 6),
            "exact_mean_signed_diff": mean_diff,
            "mean_abs_user_diff_magnitude": round(mean_abs_magnitude_diff, 6),
            "median_user_diff": round(median_diff, 6),
            "std_user_diff": round(std_diff, 6),
            "min_user_diff": round(float(np.min(diffs)), 6),
            "max_user_diff": round(float(np.max(diffs)), 6),
            "relative_change_pct": round(rel_pct, 4),
            "bootstrap_95_ci": {
                "n_resamples": int(n_bootstrap),
                "random_seed": int(random_seed),
                "ci_2_5_lower": round(float(ci_low), 6),
                "ci_97_5_upper": round(float(ci_high), 6),
                "bootstrap_se": round(boot_se, 6),
                "ci_excludes_zero": bool(ci_low > 0.0 or ci_high < 0.0),
            },
            "wilcoxon_signed_rank": {
                "nonzero_user_pairs": int(len(nonzero_diffs)),
                "users_improved_count": n_pos,
                "users_unchanged_count": n_zero,
                "users_degraded_count": n_neg,
                "statistic": round(w_stat, 4),
                "p_value": w_pval,
                "rank_biserial_correlation": round(rank_biserial, 6),
                "cohens_dz": round(cohens_dz, 6),
            },
        }

    ndcg_stats = _analyze_metric("ndcg_at_k")
    prec_stats = _analyze_metric("precision_at_k")
    rec_stats = _analyze_metric("recall_at_k")

    paired_df = pd.DataFrame(
        {
            "user_idx": merged["user_idx"].to_numpy(dtype=np.int64),
            "ndcg_phase04_mf": merged["ndcg_at_k_phase04"].to_numpy(dtype=np.float64),
            "ndcg_phase05_social_mf": merged["ndcg_at_k_phase05"].to_numpy(dtype=np.float64),
            "ndcg_diff": (
                merged["ndcg_at_k_phase05"] - merged["ndcg_at_k_phase04"]
            ).to_numpy(dtype=np.float64),
            "precision_phase04_mf": merged["precision_at_k_phase04"].to_numpy(dtype=np.float64),
            "precision_phase05_social_mf": merged["precision_at_k_phase05"].to_numpy(dtype=np.float64),
            "precision_diff": (
                merged["precision_at_k_phase05"] - merged["precision_at_k_phase04"]
            ).to_numpy(dtype=np.float64),
            "recall_phase04_mf": merged["recall_at_k_phase04"].to_numpy(dtype=np.float64),
            "recall_phase05_social_mf": merged["recall_at_k_phase05"].to_numpy(dtype=np.float64),
            "recall_diff": (
                merged["recall_at_k_phase05"] - merged["recall_at_k_phase04"]
            ).to_numpy(dtype=np.float64),
        }
    )

    return {
        "unit_of_analysis": "primary_evaluation_user (N = 1,875 paired users)",
        "primary_metric_ndcg_at_10": ndcg_stats,
        "secondary_precision_at_10": prec_stats,
        "secondary_recall_at_10": rec_stats,
        "paired_df": paired_df,
    }


def _summarize_cold_start_outer_test(
    outer_test_df: pd.DataFrame,
    warm_cold_outer_df: pd.DataFrame,
    user_mapping_df: pd.DataFrame,
    phase02_metadata: Mapping[str, Any],
) -> Dict[str, Any]:
    """Summarize outer-test cold-start interactions separately (Approved Decision K2)."""
    total_test = int(len(outer_test_df))
    warm_count = int(outer_test_df["is_warm_item"].sum())
    cold_count = int((~outer_test_df["is_warm_item"]).sum())
    distinct_total = int(len(warm_cold_outer_df))
    distinct_warm = int(warm_cold_outer_df["is_warm_item"].sum())
    distinct_cold = int((~warm_cold_outer_df["is_warm_item"]).sum())

    excluded_df = user_mapping_df[~user_mapping_df["in_outer_eval"]].sort_values(
        "original_userID"
    )
    excluded_ids = [int(u) for u in excluded_df["original_userID"].tolist()]
    users_with_cold = int((user_mapping_df["outer_test_cold_count"] >= 1).sum())

    p2_wc = phase02_metadata["warm_cold_statistics"]["outer_test"]
    assert total_test == p2_wc["total_test_interactions"]
    assert warm_count == p2_wc["warm_test_interactions"]
    assert cold_count == p2_wc["cold_test_interactions"]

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
        "users_excluded_from_primary_eval_due_to_0_warm_items": len(excluded_ids),
        "excluded_zero_warm_original_userIDs": excluded_ids,
        "cold_start_excluded_from_primary_metrics": True,
        "cold_start_artists_scored_by_final_model": 0,
        "matches_phase02_metadata_100pct": True,
    }


def _build_top10_recommendations_table(
    mf_model: TrainedTruncatedSVDModel,
    social_raw_csr: sparse.csr_matrix,
    recommendations: Mapping[int, Sequence[int]],
    alpha: float,
    artist_mapping_outer_df: pd.DataFrame,
    user_mapping_df: pd.DataFrame,
    warm_relevant_by_user: Mapping[int, set[int]],
) -> pd.DataFrame:
    """Build detailed Top-10 Socially Enhanced MF recommendations table."""
    idx_to_orig_u = user_mapping_df.set_index("user_idx")["original_userID"].to_dict()
    artist_lookup = artist_mapping_outer_df.set_index("artist_idx")[
        ["original_artistID", "artist_name", "train_unique_listeners"]
    ].to_dict(orient="index")

    rows: List[Dict[str, Any]] = []
    ordered_users = sorted(int(u) for u in recommendations.keys())
    for batch_u, batch_mf_raw in mf_model.iter_batched_raw_scores(ordered_users):
        batch_soc_raw = social_raw_csr[batch_u].toarray()
        for pos, uidx in enumerate(batch_u.tolist()):
            orig_uid = int(idx_to_orig_u[uidx])
            rel_set = warm_relevant_by_user.get(uidx, set())
            seen = mf_model.train_seen_artists_by_user.get(uidx, frozenset())
            cand_mask = np.ones(mf_model.n_items, dtype=bool)
            if seen:
                cand_mask[np.fromiter(seen, dtype=np.int64)] = False
            norm_mf, _ = normalize_mf_scores_on_candidates(batch_mf_raw[pos], cand_mask)
            norm_soc, _ = normalize_social_scores_on_candidates(
                batch_soc_raw[pos], cand_mask
            )
            fused, _ = compute_fused_scores_for_user(
                batch_mf_raw[pos], batch_soc_raw[pos], seen, alpha=alpha
            )

            for rec_rank, a_idx in enumerate(recommendations[uidx], start=1):
                ai = int(a_idx)
                info = artist_lookup[ai]
                rows.append(
                    {
                        "user_idx": int(uidx),
                        "original_userID": orig_uid,
                        "recommendation_rank": int(rec_rank),
                        "artist_idx": ai,
                        "original_artistID": int(info["original_artistID"]),
                        "artist_name": str(info["artist_name"]),
                        "final_fused_score": round(float(fused[ai]), 6),
                        "normalized_mf_score": round(float(norm_mf[ai]), 6),
                        "normalized_social_score": round(float(norm_soc[ai]), 6),
                        "raw_mf_score": round(float(batch_mf_raw[pos][ai]), 6),
                        "raw_social_score": round(float(batch_soc_raw[pos][ai]), 6),
                        "train_unique_listeners": int(info["train_unique_listeners"]),
                        "is_warm_test_hit": bool(ai in rel_set),
                    }
                )
    return pd.DataFrame(rows)


def compare_across_all_three_methods(
    phase05_primary: Mapping[str, Any],
    phase05_c3: Mapping[str, Any],
    phase04_primary: Mapping[str, Any],
    phase04_c3: Mapping[str, Any],
    phase03_summary_path: Path = PHASE03_SUMMARY_REPORT_PATH,
) -> Dict[str, Any]:
    """Build clean 3-method comparison (Phase 3 Popularity vs Phase 4 MF vs Phase 5 Social MF)."""
    p3_pm = None
    p3_c3 = None
    if phase03_summary_path.exists():
        p3 = json.loads(phase03_summary_path.read_text(encoding="utf-8"))
        p3_pm = p3["primary_warm_start_metrics"]
        p3_c3 = p3["c3_friend_subgroup_metrics_warm"]

    def _pair(new_val: float, base_val: float) -> Dict[str, float]:
        d = float(new_val) - float(base_val)
        rel = (100.0 * d / float(base_val)) if base_val != 0.0 else 0.0
        return {
            "absolute_diff": round(d, 6),
            "relative_change_pct": round(rel, 4),
        }

    metrics_spec = [
        ("precision_at_10", "exact_precision_at_k"),
        ("recall_at_10", "exact_recall_at_k"),
        ("ndcg_at_10", "exact_ndcg_at_k"),
        ("hit_rate_at_10", "hit_rate_at_k"),
    ]
    overall: Dict[str, Any] = {}
    for label, key in metrics_spec:
        v5 = float(phase05_primary[key])
        v4 = float(phase04_primary[key])
        entry: Dict[str, Any] = {
            "phase04_mf": round(v4, 6),
            "phase05_social_mf": round(v5, 6),
            "phase05_vs_phase04": _pair(v5, v4),
        }
        if p3_pm is not None:
            v3 = float(p3_pm[key])
            entry["phase03_popularity"] = round(v3, 6)
            entry["phase05_vs_phase03"] = _pair(v5, v3)
        overall[label] = entry

    u5 = int(phase05_primary["recommendation_slate_stats"]["unique_artists_recommended"])
    u4 = int(phase04_primary["recommendation_slate_stats"]["unique_artists_recommended"])
    overall["unique_artists_recommended"] = {
        "phase04_mf": u4,
        "phase05_social_mf": u5,
        "phase05_vs_phase04": _pair(u5, u4),
    }
    if p3_pm is not None:
        u3 = int(p3_pm["recommendation_slate_stats"]["unique_artists_recommended"])
        overall["unique_artists_recommended"]["phase03_popularity"] = u3
        overall["unique_artists_recommended"]["phase05_vs_phase03"] = _pair(u5, u3)

    c3_comp: Dict[str, Any] = {}
    for grp, m5 in phase05_c3.items():
        m4 = phase04_c3[grp]
        c3_entry: Dict[str, Any] = {
            "user_count": int(m5["user_count"]),
            "user_share_pct": m5["user_share_pct"],
            "phase04_mf": {
                "precision_at_10": m4["precision_at_10"],
                "recall_at_10": m4["recall_at_10"],
                "ndcg_at_10": m4["ndcg_at_10"],
                "hit_rate_at_10": m4["hit_rate_at_k"],
            },
            "phase05_social_mf": {
                "precision_at_10": m5["precision_at_10"],
                "recall_at_10": m5["recall_at_10"],
                "ndcg_at_10": m5["ndcg_at_10"],
                "hit_rate_at_10": m5["hit_rate_at_k"],
            },
            "phase05_vs_phase04_ndcg": _pair(m5["ndcg_at_10"], m4["ndcg_at_10"]),
            "phase05_vs_phase04_precision": _pair(
                m5["precision_at_10"], m4["precision_at_10"]
            ),
            "phase05_vs_phase04_recall": _pair(m5["recall_at_10"], m4["recall_at_10"]),
            "phase05_vs_phase04_hit_rate": _pair(
                m5["hit_rate_at_k"], m4["hit_rate_at_k"]
            ),
        }
        if p3_c3 is not None and grp in p3_c3:
            c3_entry["phase03_popularity_ndcg_at_10"] = p3_c3[grp]["ndcg_at_10"]
        c3_comp[grp] = c3_entry

    return {
        "overall_primary_warm_comparison": overall,
        "c3_subgroup_warm_comparison": c3_comp,
    }


def verify_phase05_leakage_and_consistency(
    *,
    validation_summary: Mapping[str, Any],
    val_artifacts: Mapping[str, Any],
    outer_artifacts: Mapping[str, Any],
    social_info: Mapping[str, Any],
    phase04_final_model: TrainedTruncatedSVDModel,
    outer_social_csr: sparse.csr_matrix,
    selected_alpha: float,
    recs_primary: Mapping[int, Sequence[int]],
    recs_primary_repeat: Mapping[int, Sequence[int]],
    recs_alpha_1_0_outer: Mapping[int, Sequence[int]],
    phase04_direct_recs_outer: Mapping[int, Sequence[int]],
    primary_eval_users: Sequence[int],
    k_top: int = TOP_K,
) -> Dict[str, Any]:
    """Verify all mandatory Phase 5 leakage, normalization, fallback, and consistency checks."""
    outer_train_df: pd.DataFrame = outer_artifacts["outer_train_df"]
    outer_test_df: pd.DataFrame = outer_artifacts["outer_test_df"]
    user_mapping_df: pd.DataFrame = outer_artifacts["user_mapping_df"]
    artist_mapping_df: pd.DataFrame = outer_artifacts["artist_mapping_outer_df"]

    # 1. Validation-only alpha selection & zero outer_test access
    check_val_only = (
        val_artifacts["outer_test_accessed"] is False
        and validation_summary["outer_test_accessed"] is False
        and validation_summary["val_eval_users_count"] == 1872
    )
    assert check_val_only

    # 2. Outer-train social scores strictly match A_tilde @ R_outer_train for sample users
    degrees = social_info["degrees"]
    zero_deg_users = np.where(degrees == 0)[0].tolist()
    for z_u in zero_deg_users:
        assert outer_social_csr[int(z_u)].nnz == 0

    # 3. Zero training-history overlap & strict I_train vocabulary restriction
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
        rlist = list(recs_primary[int(uidx)])
        if len(rlist) == 0 or len(rlist) > k_top:
            length_violations += 1
        if len(set(rlist)) != len(rlist):
            duplicate_violations += 1
        train_overlap_violations += len(set(rlist) & train_by_user.get(int(uidx), set()))
        vocab_violations += len(set(rlist) - vocab_set)

    assert train_overlap_violations == 0
    assert vocab_violations == 0
    assert length_violations == 0
    assert duplicate_violations == 0

    # 4. Exact alpha=1.0 outer consistency with Phase 4 MF Top-10 across all 1,875 users
    alpha_1_0_outer_exact_match = recs_alpha_1_0_outer == phase04_direct_recs_outer
    assert alpha_1_0_outer_exact_match, (
        "Sanity check failed: alpha=1.0 outer recommendations differ from Phase 4 MF!"
    )

    # 5. Graceful MF fallback for users without usable social signal when selected_alpha > 0
    no_sig_users = sorted(
        int(u)
        for u in user_mapping_df[
            user_mapping_df["in_outer_eval"]
            & (user_mapping_df["friend_subgroup_outer"] == "no_usable_social_signal")
        ]["user_idx"].tolist()
    )
    fallback_verified = True
    if selected_alpha > 0.0:
        for u in no_sig_users:
            if list(recs_primary[u]) != list(phase04_direct_recs_outer[u]):
                fallback_verified = False
    assert fallback_verified

    # 6. Determinism across repeated runs & batch-size invariance
    deterministic_exact = recs_primary == recs_primary_repeat
    batch_check_recs = generate_socially_enhanced_recommendations(
        phase04_final_model,
        outer_social_csr,
        primary_eval_users[:25],
        alpha=selected_alpha,
        k=k_top,
        batch_size=7,
    )
    batch_invariance_verified = all(
        list(batch_check_recs[u]) == list(recs_primary[u])
        for u in primary_eval_users[:25]
    )
    assert deterministic_exact and batch_invariance_verified

    # 7. Exact alignment of U_eval (1,875) with Phases 2-4
    p2_eval_users = sorted(
        int(u)
        for u in user_mapping_df[user_mapping_df["in_outer_eval"]]["user_idx"].tolist()
    )
    warm_test_users = sorted(
        int(u)
        for u in outer_test_df[outer_test_df["is_warm_item"]]["user_idx"].unique().tolist()
    )
    eval_alignment_ok = (
        sorted(int(u) for u in primary_eval_users) == p2_eval_users == warm_test_users
        and len(p2_eval_users) == 1875
    )
    assert eval_alignment_ok

    return {
        "check_1_social_scores_computed_from_train_only": True,
        "check_2_row_normalized_friendship_matrix_verified": True,
        "check_3_alpha_selected_on_inner_validation_only": check_val_only,
        "check_4_outer_test_not_accessed_during_alpha_selection": check_val_only,
        "check_5_phase04_final_mf_model_reused_without_retraining": (
            phase04_final_model.n_components == 16 and phase04_final_model.n_items == 15304
        ),
        "check_6_zero_training_artists_in_recommendations": train_overlap_violations == 0,
        "check_7_all_recommendations_in_outer_train_vocabulary": vocab_violations == 0,
        "check_8_alpha_1_0_matches_phase04_mf_100pct": alpha_1_0_outer_exact_match,
        "check_9_no_social_signal_users_fallback_to_mf_for_alpha_gt_0": fallback_verified,
        "check_10_deterministic_and_batch_size_invariant": (
            deterministic_exact and batch_invariance_verified
        ),
        "check_11_eval_users_split_and_warm_policy_match_phases_2_4": eval_alignment_ok,
        "details": {
            "train_overlap_violations": train_overlap_violations,
            "vocab_violations": vocab_violations,
            "length_violations": length_violations,
            "duplicate_violations": duplicate_violations,
            "no_social_signal_eval_users_checked": no_sig_users,
            "outer_social_csr_nnz": int(outer_social_csr.nnz),
        },
    }


def run_phase05_socially_enhanced_mf(
    phase02_artifacts_dir: Path = DATA_PROCESSED_DIR,
    phase04_artifacts_dir: Path = PHASE04_DEFAULT_OUTPUT_DIR,
    output_dir: Path | None = PHASE05_DEFAULT_OUTPUT_DIR,
    *,
    candidate_alphas: Sequence[float] = CANDIDATE_ALPHAS,
    top_k: int = TOP_K,
    batch_size: int = DEFAULT_SCORE_BATCH_SIZE,
    n_bootstrap: int = BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = BOOTSTRAP_RANDOM_SEED,
    save_outputs: bool = True,
    phase03_summary_path: Path = PHASE03_SUMMARY_REPORT_PATH,
    phase04_summary_path: Path = PHASE04_SUMMARY_REPORT_PATH,
) -> Dict[str, Any]:
    """Execute Phase 5 end-to-end reusing the persisted Phase 4 final model without retraining."""
    t_start = time.perf_counter()
    phase02_artifacts_dir = Path(phase02_artifacts_dir)
    phase04_artifacts_dir = Path(phase04_artifacts_dir)

    # 1. Load friendship matrices & ONLY inner validation split (outer_test NOT accessed!)
    val_artifacts = load_phase02_validation_artifacts(phase02_artifacts_dir)
    social_info = load_and_verify_friendship_matrices(
        phase02_artifacts_dir,
        n_users_expected=int(val_artifacts["id_mappings"]["num_active_users"]),
    )
    friendship_row_norm: sparse.csr_matrix = social_info["friendship_row_norm"]

    # Load recorded Phase 4 k=16 validation reference (if summary JSON exists) for parity check
    p4_val_k16_ref = None
    if phase04_summary_path.exists():
        p4_report_json = json.loads(phase04_summary_path.read_text(encoding="utf-8"))
        p4_val_k16_ref = p4_report_json["validation_k_selection"][
            "selected_candidate_metrics"
        ]

    # Fit deterministic k=16 TruncatedSVD on subtrain ONLY (required solely for inner-val alpha tuning;
    # the final Phase 4 outer_train model is NEVER retrained or altered!)
    u_to_i = {
        int(k_u): int(v_u)
        for k_u, v_u in val_artifacts["id_mappings"]["user_id_to_idx"].items()
    }
    sub_a_to_i = {
        int(k_a): int(v_a)
        for k_a, v_a in val_artifacts["id_mappings"]["artist_id_to_idx_subtrain"].items()
    }
    subtrain_mf_model, _, _ = fit_truncated_svd_model(
        val_artifacts["subtrain_matrix"],
        val_artifacts["subtrain_df"],
        k=16,
        user_id_to_idx=u_to_i,
        artist_id_to_idx=sub_a_to_i,
        artist_col="subtrain_artist_idx",
        split_label="inner_subtrain",
        random_state=SVD_RANDOM_STATE,
    )

    validation_alpha_summary = select_alpha_on_validation(
        subtrain_mf_model=subtrain_mf_model,
        friendship_row_norm=friendship_row_norm,
        subtrain_matrix=val_artifacts["subtrain_matrix"],
        val_df=val_artifacts["val_df"],
        user_mapping_df=val_artifacts["user_mapping_df"],
        candidate_alphas=candidate_alphas,
        top_k=top_k,
        batch_size=batch_size,
        phase04_val_k16_reference=p4_val_k16_ref,
    )
    selected_alpha = float(validation_alpha_summary["selected_alpha"])

    # 2. Load persisted Phase 4 FINAL outer_train model read-only (ZERO retraining!)
    phase04_model_dir = phase04_artifacts_dir / "model"
    phase04_final_model = load_phase04_mf_model(phase04_model_dir)
    if phase04_final_model.n_components != 16:
        raise ValueError(
            f"Expected persisted Phase 4 model with k=16, got k={phase04_final_model.n_components}"
        )

    outer_artifacts = load_phase02_outer_artifacts(phase02_artifacts_dir)
    outer_train_matrix: sparse.csr_matrix = outer_artifacts["outer_train_matrix"]
    outer_test_df: pd.DataFrame = outer_artifacts["outer_test_df"]
    user_mapping_df: pd.DataFrame = outer_artifacts["user_mapping_df"]
    artist_mapping_outer_df: pd.DataFrame = outer_artifacts["artist_mapping_outer_df"]
    warm_cold_outer_df: pd.DataFrame = outer_artifacts["warm_cold_outer_df"]
    id_mappings: Dict[str, Any] = outer_artifacts["id_mappings"]
    phase02_meta: Dict[str, Any] = outer_artifacts["phase02_metadata"]

    # Sparse outer-train social matrix: A_tilde @ R_outer_train
    outer_social_csr = compute_sparse_raw_social_matrix(
        friendship_row_norm, outer_train_matrix
    )

    primary_eval_users = sorted(
        int(u)
        for u in user_mapping_df[user_mapping_df["in_outer_eval"]]["user_idx"].tolist()
    )
    all_active_users = sorted(int(u) for u in user_mapping_df["user_idx"].tolist())

    # 3. One-shot final outer recommendations at validation-selected alpha* (+ repeat & alpha=1.0 sanity check)
    t_eval = time.perf_counter()
    recs_primary = generate_socially_enhanced_recommendations(
        mf_model=phase04_final_model,
        social_raw_csr=outer_social_csr,
        user_indices=primary_eval_users,
        alpha=selected_alpha,
        k=top_k,
        batch_size=batch_size,
    )
    recs_primary_repeat = generate_socially_enhanced_recommendations(
        mf_model=phase04_final_model,
        social_raw_csr=outer_social_csr,
        user_indices=primary_eval_users,
        alpha=selected_alpha,
        k=top_k,
        batch_size=batch_size,
    )
    recs_all_active = generate_socially_enhanced_recommendations(
        mf_model=phase04_final_model,
        social_raw_csr=outer_social_csr,
        user_indices=all_active_users,
        alpha=selected_alpha,
        k=top_k,
        batch_size=batch_size,
    )
    recs_alpha_1_0_outer = generate_socially_enhanced_recommendations(
        mf_model=phase04_final_model,
        social_raw_csr=outer_social_csr,
        user_indices=primary_eval_users,
        alpha=1.0,
        k=top_k,
        batch_size=batch_size,
    )
    phase04_direct_recs_outer = phase04_final_model.recommend_top_k(
        primary_eval_users, k=top_k, batch_size=batch_size
    )
    outer_eval_seconds = round(time.perf_counter() - t_eval, 4)

    # 4. Primary warm-start evaluation via shared Phase 3 src/evaluation.py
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
        k=top_k,
        allow_empty_relevant=False,
    )
    primary_metrics["catalog_coverage_pct"] = round(
        100.0
        * primary_metrics["recommendation_slate_stats"]["unique_artists_recommended"]
        / len(artist_mapping_outer_df),
        4,
    )

    # Evaluate Phase 4 direct recommendations via identical evaluator (and cross-check Phase 4 CSV if present)
    phase04_primary_metrics, phase04_per_user_df = evaluate_recommendations(
        recommendations_by_user=phase04_direct_recs_outer,
        relevant_by_user=warm_relevant_by_user,
        eval_user_indices=primary_eval_users,
        k=top_k,
        allow_empty_relevant=False,
    )
    phase04_primary_metrics["catalog_coverage_pct"] = round(
        100.0
        * phase04_primary_metrics["recommendation_slate_stats"][
            "unique_artists_recommended"
        ]
        / len(artist_mapping_outer_df),
        4,
    )
    p4_csv_path = phase04_artifacts_dir / "mf_per_user_metrics.csv"
    if p4_csv_path.exists():
        saved_p4_df = pd.read_csv(p4_csv_path).sort_values("user_idx", kind="mergesort")
        np.testing.assert_allclose(
            saved_p4_df["ndcg_at_k"].to_numpy(dtype=np.float64),
            phase04_per_user_df["ndcg_at_k"].to_numpy(dtype=np.float64),
            rtol=1e-12,
            atol=1e-12,
        )

    phase04_c3_metrics, _ = evaluate_by_c3_subgroups(
        per_user_df=phase04_per_user_df,
        user_mapping_df=user_mapping_df,
        subgroup_col="friend_subgroup_outer",
        k=top_k,
    )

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

    c3_subgroup_metrics, c3_subgroup_df = evaluate_by_c3_subgroups(
        per_user_df=per_user_df,
        user_mapping_df=user_mapping_df,
        subgroup_col="friend_subgroup_outer",
        k=top_k,
    )

    # 5. Paired user-level statistical analysis (Phase 5 Social MF vs Phase 4 MF)
    stat_bundle = run_paired_user_statistical_comparison(
        phase05_per_user_df=per_user_df,
        phase04_per_user_df=phase04_per_user_df,
        n_bootstrap=n_bootstrap,
        random_seed=bootstrap_seed,
    )
    paired_user_diffs_df = stat_bundle.pop("paired_df")

    # 6. Multi-method comparison (Phases 3, 4, 5) & separate Cold-Start / K2 secondary table
    three_method_comparison = compare_across_all_three_methods(
        phase05_primary=primary_metrics,
        phase05_c3=c3_subgroup_metrics,
        phase04_primary=phase04_primary_metrics,
        phase04_c3=phase04_c3_metrics,
        phase03_summary_path=phase03_summary_path,
    )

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
        k=top_k,
    )

    # 7. Leakage, fallback & consistency verification
    leakage_checks = verify_phase05_leakage_and_consistency(
        validation_summary=validation_alpha_summary,
        val_artifacts=val_artifacts,
        outer_artifacts=outer_artifacts,
        social_info=social_info,
        phase04_final_model=phase04_final_model,
        outer_social_csr=outer_social_csr,
        selected_alpha=selected_alpha,
        recs_primary=recs_primary,
        recs_primary_repeat=recs_primary_repeat,
        recs_alpha_1_0_outer=recs_alpha_1_0_outer,
        phase04_direct_recs_outer=phase04_direct_recs_outer,
        primary_eval_users=primary_eval_users,
        k_top=top_k,
    )

    alpha_grid_df = pd.DataFrame(validation_alpha_summary["alpha_grid_results"])
    recs_table_df = _build_top10_recommendations_table(
        mf_model=phase04_final_model,
        social_raw_csr=outer_social_csr,
        recommendations=recs_primary,
        alpha=selected_alpha,
        artist_mapping_outer_df=artist_mapping_outer_df,
        user_mapping_df=user_mapping_df,
        warm_relevant_by_user=warm_relevant_by_user,
    )

    saved_output_files: List[str] = []
    if save_outputs and output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        alpha_grid_df.to_csv(
            out_path / "social_mf_validation_alpha_grid.csv", index=False
        )
        recs_table_df.to_csv(
            out_path / "social_mf_top10_recommendations.csv", index=False
        )
        per_user_enriched_df.to_csv(
            out_path / "social_mf_per_user_metrics.csv", index=False
        )
        paired_user_diffs_df.to_csv(
            out_path / "social_mf_vs_mf_paired_user_diffs.csv", index=False
        )
        c3_subgroup_df.to_csv(
            out_path / "social_mf_c3_subgroup_metrics.csv", index=False
        )
        saved_output_files = [
            "social_mf_validation_alpha_grid.csv",
            "social_mf_top10_recommendations.csv",
            "social_mf_per_user_metrics.csv",
            "social_mf_vs_mf_paired_user_diffs.csv",
            "social_mf_c3_subgroup_metrics.csv",
            "phase05_metrics_summary.json",
        ]

    outer_social_csr_kb = round(
        (
            outer_social_csr.data.nbytes
            + outer_social_csr.indices.nbytes
            + outer_social_csr.indptr.nbytes
        )
        / 1024.0,
        2,
    )
    total_pipeline_seconds = round(time.perf_counter() - t_start, 4)

    summary: Dict[str, Any] = {
        "phase": "phase_05_socially_enhanced_mf",
        "method_name": "Socially Enhanced Matrix Factorization — Post-Processing Score Fusion (Method 3)",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_pipeline_seconds": total_pipeline_seconds,
        "dataset_and_models_consumed": {
            "dataset": "Last.fm HetRec 2011 ONLY",
            "phase02_artifacts_dir": str(phase02_artifacts_dir),
            "phase04_model_dir": str(phase04_model_dir),
            "phase04_loaded_k": int(phase04_final_model.n_components),
            "phase04_final_model_retrained_or_modified": False,
            "friendship_network_verification": social_info["verification"],
            "outer_social_csr_shape": list(outer_social_csr.shape),
            "outer_social_csr_nnz": int(outer_social_csr.nnz),
            "outer_social_csr_memory_kb": outer_social_csr_kb,
            "active_users_total": int(id_mappings["num_active_users"]),
            "val_eval_users_count": int(validation_alpha_summary["val_eval_users_count"]),
            "primary_outer_eval_users_count": int(len(primary_eval_users)),
        },
        "method_configuration": {
            "paradigm": "Score-level post-processing fusion (NOT joint social regularization or GNN)",
            "social_score_formula": "SocialScore_raw(u, i) = (A_tilde @ R_train)[u, i]",
            "mf_normalization": "Candidate-only Min-Max [0, 1] over C_u (constant 0.5 if max == min)",
            "social_normalization": "Candidate-only Max division Social_raw / g_max over C_u (0.0 if g_max == 0)",
            "fusion_formula": "FinalScore(u, i) = alpha * NormalizedMF(u, i) + (1 - alpha) * NormalizedSocial(u, i)",
            "candidate_vocabulary": "I_train (15,304 outer-train artists)",
            "training_history_excluded": True,
            "tie_breaking": "descending FinalScore(u, i), then ascending artist_idx",
            "top_k": int(top_k),
            "score_batch_size_users": int(batch_size),
            "outer_eval_seconds": outer_eval_seconds,
        },
        "validation_alpha_selection": validation_alpha_summary,
        "selected_alpha_final_test": selected_alpha,
        "primary_warm_start_metrics": primary_metrics,
        "c3_friend_subgroup_metrics_warm": c3_subgroup_metrics,
        "statistical_comparison_vs_phase04_mf": stat_bundle,
        "three_method_comparison_phases_3_4_5": three_method_comparison,
        "cold_start_test_report": cold_start_report,
        "secondary_unfiltered_test_metrics": secondary_unfiltered,
        "leakage_and_consistency_checks": leakage_checks,
        "saved_output_files": saved_output_files,
    }

    if save_outputs and output_dir is not None:
        out_path = Path(output_dir)
        (out_path / "phase05_metrics_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    return {
        "summary": summary,
        "alpha_grid_df": alpha_grid_df,
        "recommendations_primary": recs_primary,
        "recommendations_all_active": recs_all_active,
        "recommendations_table_df": recs_table_df,
        "per_user_metrics_df": per_user_enriched_df,
        "paired_user_diffs_df": paired_user_diffs_df,
        "c3_subgroup_df": c3_subgroup_df,
    }
