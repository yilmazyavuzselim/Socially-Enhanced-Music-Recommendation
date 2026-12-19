"""Phase 9: Leakage-Free LFM-1b Recommendation Experiments, Evaluation, and Statistical Analysis.

Evaluates the exact three recommendation approaches from the HetRec 2011 study on the
prepared Phase 8 LFM-1b dataset (``data/lfm1b/processed/``):
  1. Method 1 — Popularity-Based Recommendation (Decision K4: unique_listeners_train desc,
     sum(log1p(play_count)) desc, artist_idx asc).
  2. Method 2 — Matrix Factorization via ``scikit-learn`` ``TruncatedSVD`` on sparse
     ``log1p(play_count)`` CSR matrices (selecting k* in {16, 32, 50, 64, 100} on inner
     validation ONLY, then refitting once on complete ``outer_train``).
  3. Method 3 — Socially Enhanced Matrix Factorization (reusing the EXACT frozen Method 2
     MF model without retraining and fusing candidate-normalized MF and row-normalized
     training-only social preference scores via ``alpha*`` selected on inner validation ONLY).

Memory & Efficiency Design (Section 7):
  - Never materializes a full dense ``10,369 x 175,883`` (14.6 GB) user-by-artist matrix.
  - Scores users in bounded batches (``batch_size = 128``, ~172 MB per float64 batch buffer)
    and computes social scores per batch directly via sparse-matrix slice multiplication
    ``(friendship_row_norm[batch_u] @ train_matrix).toarray()``.
  - Uses ``select_top_k_deterministic_1d``, an ``O(|I|)`` ``argpartition`` + tie-plateau
    selector proven bit-for-bit identical to full ``np.lexsort((artist_idx, -scores))[:k]``.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import sys
import time
import tracemalloc
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Collection, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy import sparse, stats
from sklearn.decomposition import TruncatedSVD

from src.config import PROJECT_ROOT, REPORTS_DIR, RESULTS_DIR
from src.evaluation import (
    C3_SUBGROUP_ORDER,
    evaluate_by_c3_subgroups,
    evaluate_recommendations,
    evaluate_secondary_unfiltered_test,
)
from src.lfm1b.download import LFM1B_PROCESSED_DIR
from src.lfm1b.preprocessing import PHASE08_RESULTS_DIR, get_process_memory_mb
from src.matrix_factorization import (
    CANDIDATE_LATENT_DIMS,
    SVD_ALGORITHM,
    SVD_N_ITER,
    SVD_RANDOM_STATE,
    TOP_K,
    validate_latent_dimension,
    verify_sparse_log1p_matrix_equivalence,
)
from src.socially_enhanced_mf import (
    BOOTSTRAP_RANDOM_SEED,
    BOOTSTRAP_RESAMPLES,
    CANDIDATE_ALPHAS,
    REFERENCE_ALPHA,
    normalize_mf_scores_on_candidates,
    normalize_social_scores_on_candidates,
)

LFM1B_SCORE_BATCH_SIZE: int = 128
PHASE09_RESULTS_DIR: Path = RESULTS_DIR / "lfm1b" / "phase_09_experiments"
PHASE09_REPORT_DIR: Path = REPORTS_DIR / "lfm1b" / "phase_09_experiments"
PHASE09_MODELS_DIR: Path = LFM1B_PROCESSED_DIR / "phase_09_models"

REQUIRED_PHASE08_FILES: Tuple[str, ...] = (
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
    "phase08_metadata.json",
)


def sha256_file(path: Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def select_top_k_deterministic_1d(
    scores_1d: np.ndarray,
    k: int = TOP_K,
) -> List[int]:
    """Select exact Top-K indices in O(|I|) time with deterministic ascending-index tie-break.

    Mathematically and bit-for-bit identical to ``np.lexsort((np.arange(n), -scores_1d))[:take_n]``
    over finite entries (where excluded training items are ``-np.inf``):
      1. Finds the exact K-th largest threshold ``tau`` via linear-time ``np.argpartition``.
      2. Sorts ONLY the ``< K`` strictly greater indices ``scores > tau`` by
         ``(-score, +artist_idx)``.
      3. Fills remaining slots up to ``take_n`` from ``np.flatnonzero(scores == tau)``,
         which ``flatnonzero`` naturally returns in strictly ascending ``artist_idx`` order.
    """
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}.")
    arr = np.asarray(scores_1d, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1-D score array, got shape {arr.shape}.")

    finite_mask = np.isfinite(arr)
    n_finite = int(np.count_nonzero(finite_mask))
    take_n = min(int(k), n_finite)
    if take_n == 0:
        return []

    # Replace -inf with -inf (already sorted to end under -arr -> +inf)
    neg_arr = -arr
    part_idx = np.argpartition(neg_arr, take_n - 1)
    tau = float(arr[part_idx[take_n - 1]])

    strictly_greater = np.flatnonzero(arr > tau)
    if len(strictly_greater) > 1:
        sg_order = np.lexsort((strictly_greater, -arr[strictly_greater]))
        strictly_greater = strictly_greater[sg_order]

    needed_ties = take_n - int(len(strictly_greater))
    if needed_ties <= 0:
        return [int(x) for x in strictly_greater[:take_n].tolist()]

    tied_at_tau = np.flatnonzero(arr == tau)
    chosen = np.concatenate([strictly_greater, tied_at_tau[:needed_ties]])
    return [int(x) for x in chosen.tolist()]


def _build_seen_arrays_by_user(
    interactions_df: pd.DataFrame,
    n_users: int,
    artist_col: str,
) -> List[np.ndarray]:
    """Build compact per-user 1-D int64 arrays of seen training artist indices from CSR structure."""
    rows = interactions_df["user_idx"].to_numpy(dtype=np.int64, copy=False)
    cols = interactions_df[artist_col].to_numpy(dtype=np.int64, copy=False)
    n_cols = int(cols.max()) + 1 if len(cols) > 0 else 0
    mat = sparse.csr_matrix(
        (np.ones(len(rows), dtype=np.int8), (rows, cols)),
        shape=(n_users, max(1, n_cols)),
    )
    mat.sort_indices()
    return [
        mat.indices[mat.indptr[u] : mat.indptr[u + 1]].astype(np.int64, copy=True)
        for u in range(n_users)
    ]


def load_and_verify_phase08_artifacts(
    processed_dir: Path = LFM1B_PROCESSED_DIR,
    phase08_summary_path: Optional[Path] = (
        PHASE08_RESULTS_DIR / "Phase_08_Data_Preparation_Summary.json"
    ),
) -> Dict[str, Any]:
    """Load all Phase 8 LFM-1b artifacts and verify counts, disjointness, and matrix invariants."""
    processed_dir = Path(processed_dir)
    input_checksums: Dict[str, Dict[str, Any]] = {}
    for fname in REQUIRED_PHASE08_FILES:
        fpath = processed_dir / fname
        if not fpath.exists() or fpath.stat().st_size == 0:
            raise FileNotFoundError(f"Required Phase 8 artifact missing or empty: {fpath}")
        input_checksums[fname] = {
            "size_bytes": int(fpath.stat().st_size),
            "sha256": sha256_file(fpath),
        }

    user_mapping_df = pd.read_csv(processed_dir / "user_id_mapping.csv", keep_default_na=False)
    for bcol in (
        "has_usable_outer_social_signal",
        "has_usable_subtrain_social_signal",
        "in_outer_eval",
        "in_val_eval",
    ):
        if user_mapping_df[bcol].dtype != bool:
            user_mapping_df[bcol] = user_mapping_df[bcol].astype(str).str.lower() == "true"

    artist_outer_df = pd.read_csv(
        processed_dir / "artist_id_mapping_outer_train.csv",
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
    artist_sub_df = pd.read_csv(
        processed_dir / "artist_id_mapping_subtrain.csv",
        keep_default_na=False,
        dtype={
            "subtrain_artist_idx": "int64",
            "original_artistID": "int64",
            "artist_name": "str",
            "subtrain_unique_listeners": "int64",
        },
    )
    warm_cold_outer_df = pd.read_csv(
        processed_dir / "warm_cold_artists_outer_test.csv",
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

    outer_train_df = pd.read_csv(
        processed_dir / "outer_train_interactions.csv",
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
        processed_dir / "outer_test_interactions.csv",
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
    subtrain_df = pd.read_csv(
        processed_dir / "subtrain_interactions.csv",
        dtype={
            "user_idx": "int64",
            "subtrain_artist_idx": "int64",
            "original_userID": "int64",
            "original_artistID": "int64",
            "weight": "int64",
            "log1p_weight": "float64",
        },
    )
    val_df = pd.read_csv(
        processed_dir / "val_interactions.csv",
        dtype={
            "user_idx": "int64",
            "subtrain_artist_idx": "int64",
            "original_userID": "int64",
            "original_artistID": "int64",
            "weight": "int64",
            "log1p_weight": "float64",
            "is_warm_subtrain": "bool",
        },
    )

    outer_train_matrix = sparse.load_npz(processed_dir / "outer_train_matrix_log1p.npz").tocsr().astype(np.float64)
    subtrain_matrix = sparse.load_npz(processed_dir / "subtrain_matrix_log1p.npz").tocsr().astype(np.float64)
    friendship_adj = sparse.load_npz(processed_dir / "friendship_adj_matrix.npz").tocsr().astype(np.float64)
    friendship_row_norm = sparse.load_npz(processed_dir / "friendship_row_norm_matrix.npz").tocsr().astype(np.float64)

    id_mappings = json.loads((processed_dir / "id_mappings.json").read_text(encoding="utf-8"))
    phase08_meta = json.loads((processed_dir / "phase08_metadata.json").read_text(encoding="utf-8"))

    n_users = int(id_mappings["num_active_users"])
    n_outer_artists = int(id_mappings["num_outer_train_artists"])
    n_sub_artists = int(id_mappings["num_subtrain_artists"])

    # 1. Verify no invented artist names
    if not ((artist_outer_df["artist_name"] == "").all() and (artist_sub_df["artist_name"] == "").all()):
        raise ValueError("Expected empty artist_name ('') with zero invented artist names.")

    # 2. Verify CSR matrix equivalence with log1p(play_count)
    outer_mat_check = verify_sparse_log1p_matrix_equivalence(
        outer_train_matrix,
        outer_train_df,
        user_col="user_idx",
        artist_col="artist_idx",
        n_users_expected=n_users,
        n_artists_expected=n_outer_artists,
    )
    sub_mat_check = verify_sparse_log1p_matrix_equivalence(
        subtrain_matrix,
        subtrain_df,
        user_col="user_idx",
        artist_col="subtrain_artist_idx",
        n_users_expected=n_users,
        n_artists_expected=n_sub_artists,
    )

    # 3. Verify friendship matrix invariants
    if friendship_adj.shape != (n_users, n_users) or friendship_row_norm.shape != (n_users, n_users):
        raise ValueError("Friendship matrix dimensions do not match active user count.")
    if (friendship_adj - friendship_adj.T).nnz != 0:
        raise ValueError("friendship_adj_matrix is not symmetric.")
    if float(np.abs(friendship_adj.diagonal()).sum()) != 0.0 or float(np.abs(friendship_row_norm.diagonal()).sum()) != 0.0:
        raise ValueError("Friendship matrices contain self-loops.")
    deg = np.asarray(friendship_adj.sum(axis=1)).ravel()
    rsum = np.asarray(friendship_row_norm.sum(axis=1)).ravel()
    if (deg > 0).any():
        np.testing.assert_allclose(rsum[deg > 0], 1.0, rtol=1e-12, atol=1e-12)
    if (deg == 0).any():
        np.testing.assert_allclose(rsum[deg == 0], 0.0, rtol=1e-12, atol=1e-12)

    # 4. Verify zero split leakage in compact 64-bit packed space
    def _pack_ua(df_part: pd.DataFrame) -> np.ndarray:
        u = df_part["user_idx"].to_numpy(dtype=np.uint64)
        a = df_part["original_artistID"].to_numpy(dtype=np.uint64)
        if int(a.max()) >= (1 << 32):
            raise ValueError("original_artistID exceeds 32-bit packing bound.")
        return (u << np.uint64(32)) | a

    p_tr = _pack_ua(outer_train_df)
    p_te = _pack_ua(outer_test_df)
    p_sub = _pack_ua(subtrain_df)
    p_val = _pack_ua(val_df)
    if len(np.intersect1d(p_tr, p_te)) != 0:
        raise AssertionError("Leakage detected: outer_train overlaps outer_test!")
    if len(np.intersect1d(p_sub, p_val)) != 0:
        raise AssertionError("Leakage detected: subtrain overlaps validation!")
    if len(np.intersect1d(p_val, p_te)) != 0:
        raise AssertionError("Leakage detected: validation overlaps outer_test!")
    del p_tr, p_te, p_sub, p_val

    # 5. Cross-check against Phase 8 Summary JSON if provided
    summary_parity_verified = False
    if phase08_summary_path is not None and Path(phase08_summary_path).exists():
        p8 = json.loads(Path(phase08_summary_path).read_text(encoding="utf-8"))
        assert n_users == int(p8["user_and_interaction_filtering"]["users_after_filtering"])
        assert len(outer_train_df) == int(p8["outer_split"]["train_interactions"])
        assert len(outer_test_df) == int(p8["outer_split"]["test_interactions"])
        assert len(subtrain_df) == int(p8["inner_validation_split"]["train_interactions"])
        assert len(val_df) == int(p8["inner_validation_split"]["test_interactions"])
        assert n_outer_artists == int(p8["matrices"]["outer_train_matrix_log1p"]["shape"][1])
        assert n_sub_artists == int(p8["matrices"]["subtrain_matrix_log1p"]["shape"][1])
        assert int(outer_test_df["is_warm_item"].sum()) == int(
            p8["warm_cold_statistics"]["outer_test"]["warm_test_interactions"]
        )
        assert int((~outer_test_df["is_warm_item"]).sum()) == int(
            p8["warm_cold_statistics"]["outer_test"]["cold_test_interactions"]
        )
        assert int(friendship_adj.nnz // 2) == int(
            p8["friendship_network_after_filtering"]["active_undirected_edges"]
        )
        assert int((~user_mapping_df["has_usable_outer_social_signal"]).sum()) == int(
            p8["friendship_network_after_filtering"]["active_users_without_usable_outer_social_signal"]
        )
        summary_parity_verified = True

    return {
        "processed_dir": str(processed_dir),
        "input_checksums": input_checksums,
        "summary_parity_verified": summary_parity_verified,
        "user_mapping_df": user_mapping_df,
        "artist_outer_df": artist_outer_df,
        "artist_sub_df": artist_sub_df,
        "warm_cold_outer_df": warm_cold_outer_df,
        "outer_train_df": outer_train_df,
        "outer_test_df": outer_test_df,
        "subtrain_df": subtrain_df,
        "val_df": val_df,
        "outer_train_matrix": outer_train_matrix,
        "subtrain_matrix": subtrain_matrix,
        "friendship_adj": friendship_adj,
        "friendship_row_norm": friendship_row_norm,
        "id_mappings": id_mappings,
        "phase08_metadata": phase08_meta,
        "outer_matrix_verification": outer_mat_check,
        "subtrain_matrix_verification": sub_mat_check,
    }


def compute_fast_popularity_ranking(
    train_df: pd.DataFrame,
    n_artists: int,
    artist_col: str = "artist_idx",
) -> Tuple[np.ndarray, pd.DataFrame]:
    """Compute exact K4 popularity ranking strictly from training interactions.

    Criterion order (identical to ``src.popularity.compute_popularity_ranking``):
      1. Descending ``unique_listeners_train``
      2. Descending ``sum(log1p(weight))`` (computed after deterministic ``[artist_col, user_idx]`` mergesort)
      3. Ascending ``artist_idx``
    """
    ordered = train_df.sort_values([artist_col, "user_idx"], kind="mergesort")
    a_col = ordered[artist_col].to_numpy(dtype=np.int64, copy=False)
    w_col = ordered["weight"].to_numpy(dtype=np.int64, copy=False)
    exact_log1p = np.log1p(w_col.astype(np.float64))

    listeners = np.bincount(a_col, minlength=n_artists).astype(np.int64)
    sum_raw = np.bincount(a_col, weights=w_col.astype(np.float64), minlength=n_artists).astype(np.int64)

    # Exact float64 group sum respecting [artist_col, user_idx] order via reduceat
    sum_log1p = np.zeros(n_artists, dtype=np.float64)
    if len(a_col) > 0:
        diff_mask = np.empty(len(a_col), dtype=bool)
        diff_mask[0] = True
        if len(a_col) > 1:
            diff_mask[1:] = a_col[1:] != a_col[:-1]
        starts = np.flatnonzero(diff_mask)
        sum_log1p[a_col[starts]] = np.add.reduceat(exact_log1p, starts)

    artist_grid = np.arange(n_artists, dtype=np.int64)
    # np.lexsort uses last key as primary: (-listeners asc, -sum_log1p asc, +artist_idx asc)
    ranked_artist_indices = np.lexsort((artist_grid, -sum_log1p, -listeners)).astype(np.int64)

    ranking_df = pd.DataFrame(
        {
            "popularity_rank": np.arange(1, n_artists + 1, dtype=np.int64),
            "artist_idx": ranked_artist_indices,
            "unique_listeners_train": listeners[ranked_artist_indices],
            "sum_log1p_weight": sum_log1p[ranked_artist_indices],
            "sum_raw_weight": sum_raw[ranked_artist_indices],
        }
    )
    return ranked_artist_indices, ranking_df


def recommend_popularity_top_k(
    ranked_artist_indices: np.ndarray,
    seen_by_user: Sequence[np.ndarray],
    user_indices: Sequence[int],
    k: int = TOP_K,
) -> Dict[int, List[int]]:
    """Generate per-user Top-K popularity recommendations excluding training-seen artists."""
    ordered_users = sorted(int(u) for u in user_indices)
    n_artists = int(len(ranked_artist_indices))
    seen_flag = np.zeros(n_artists, dtype=bool)
    recs: Dict[int, List[int]] = {}

    for uidx in ordered_users:
        seen_u = seen_by_user[uidx]
        if len(seen_u) > 0:
            seen_flag[seen_u] = True
        chosen: List[int] = []
        for a_idx in ranked_artist_indices:
            ai = int(a_idx)
            if not seen_flag[ai]:
                chosen.append(ai)
                if len(chosen) == k:
                    break
        if len(seen_u) > 0:
            seen_flag[seen_u] = False
        recs[uidx] = chosen
    return recs


@dataclass(frozen=True)
class CompactSVDModel:
    """Memory-lean TruncatedSVD wrapper avoiding full dense user-artist score materialization."""

    n_components: int
    random_state: int
    algorithm: str
    n_iter: int
    user_factors: np.ndarray  # (n_users, k) float64
    item_components: np.ndarray  # (k, n_items) float64
    singular_values: np.ndarray
    explained_variance: np.ndarray
    explained_variance_ratio: np.ndarray
    seen_by_user: List[np.ndarray]
    diagnostics: Dict[str, Any]

    @property
    def n_users(self) -> int:
        return int(self.user_factors.shape[0])

    @property
    def n_items(self) -> int:
        return int(self.item_components.shape[1])

    def recommend_top_k_batched(
        self,
        user_indices: Sequence[int],
        k: int = TOP_K,
        batch_size: int = LFM1B_SCORE_BATCH_SIZE,
    ) -> Dict[int, List[int]]:
        """Generate deterministic Top-K MF recommendations in bounded user batches."""
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}.")
        ordered_users = np.asarray(sorted(int(u) for u in user_indices), dtype=np.int64)
        # Guard against accidentally materializing full dense matrix
        eff_batch = min(int(batch_size), max(1, len(ordered_users)))
        if eff_batch == self.n_users and self.n_users * self.n_items > 50_000_000:
            raise MemoryError("Refusing to materialize full dense user-artist score matrix!")

        recs: Dict[int, List[int]] = {}
        for start in range(0, len(ordered_users), eff_batch):
            batch_u = ordered_users[start : start + eff_batch]
            batch_scores = np.asarray(
                self.user_factors[batch_u] @ self.item_components, dtype=np.float64
            )
            if not np.isfinite(batch_scores).all():
                raise FloatingPointError("Non-finite MF scores encountered in batch.")
            for r_pos, uidx in enumerate(batch_u.tolist()):
                row = batch_scores[r_pos]
                seen_u = self.seen_by_user[uidx]
                if len(seen_u) > 0:
                    row[seen_u] = -np.inf
                recs[uidx] = select_top_k_deterministic_1d(row, k=k)
        return recs

    def save_factors(self, model_dir: Path, prefix: str = "lfm1b_outer_train_svd") -> Dict[str, Any]:
        model_dir = Path(model_dir)
        model_dir.mkdir(parents=True, exist_ok=True)
        npz_path = model_dir / f"{prefix}_factors.npz"
        np.savez_compressed(
            npz_path,
            user_factors=self.user_factors,
            item_components=self.item_components,
            singular_values=self.singular_values,
            explained_variance=self.explained_variance,
            explained_variance_ratio=self.explained_variance_ratio,
        )
        npz_sha = sha256_file(npz_path)
        meta_path = model_dir / f"{prefix}_metadata.json"
        meta_payload = {
            "model_type": "sklearn.decomposition.TruncatedSVD",
            "n_components": int(self.n_components),
            "random_state": int(self.random_state),
            "algorithm": self.algorithm,
            "n_iter": int(self.n_iter),
            "n_users": self.n_users,
            "n_items": self.n_items,
            "factors_npz_filename": npz_path.name,
            "factors_npz_size_bytes": int(npz_path.stat().st_size),
            "factors_npz_sha256": npz_sha,
            "diagnostics": self.diagnostics,
        }
        meta_path.write_text(json.dumps(meta_payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return {
            "model_dir": str(model_dir),
            "factors_npz_path": str(npz_path),
            "factors_npz_size_bytes": int(npz_path.stat().st_size),
            "factors_npz_sha256": npz_sha,
            "metadata_json_path": str(meta_path),
            "metadata_json_sha256": sha256_file(meta_path),
        }


def fit_compact_truncated_svd(
    interaction_matrix: sparse.csr_matrix,
    seen_by_user: List[np.ndarray],
    *,
    k: int,
    split_label: str,
    random_state: int = SVD_RANDOM_STATE,
) -> CompactSVDModel:
    """Fit TruncatedSVD on sparse CSR log1p matrix and verify orthonormal & projection invariants."""
    is_valid, reason = validate_latent_dimension(k, interaction_matrix.shape)
    if not is_valid:
        raise ValueError(reason)

    t0 = time.perf_counter()
    svd = TruncatedSVD(
        n_components=int(k),
        algorithm=SVD_ALGORITHM,
        n_iter=SVD_N_ITER,
        random_state=int(random_state),
    )
    user_factors = np.asarray(svd.fit_transform(interaction_matrix), dtype=np.float64)
    fit_s = time.perf_counter() - t0

    item_components = np.asarray(svd.components_, dtype=np.float64)
    singular_values = np.asarray(svd.singular_values_, dtype=np.float64)
    explained_variance = np.asarray(svd.explained_variance_, dtype=np.float64)
    explained_variance_ratio = np.asarray(svd.explained_variance_ratio_, dtype=np.float64)

    if not (np.isfinite(user_factors).all() and np.isfinite(item_components).all()):
        raise FloatingPointError("Non-finite factors produced by TruncatedSVD.")

    # Verify mathematical invariants on a lightweight slice without densifying
    sample_n = min(16, interaction_matrix.shape[0])
    sparse_proj = np.asarray(interaction_matrix[:sample_n] @ item_components.T, dtype=np.float64)
    proj_diff = float(np.max(np.abs(user_factors[:sample_n] - sparse_proj)))
    if proj_diff > 1e-8:
        raise AssertionError(f"fit_transform vs R @ V_k mismatch: {proj_diff}")

    gram = item_components @ item_components.T
    orth_diff = float(np.max(np.abs(gram - np.eye(int(k), dtype=np.float64))))
    if orth_diff > 1e-8:
        raise AssertionError(f"V_k^T @ V_k not orthonormal: {orth_diff}")

    diagnostics = {
        "split_label": split_label,
        "k": int(k),
        "random_state": int(random_state),
        "algorithm": SVD_ALGORITHM,
        "n_iter": int(SVD_N_ITER),
        "fit_seconds": round(fit_s, 4),
        "user_factors_shape": [int(user_factors.shape[0]), int(user_factors.shape[1])],
        "item_components_shape": [int(item_components.shape[0]), int(item_components.shape[1])],
        "explained_variance_ratio_sum": round(float(np.sum(explained_variance_ratio)), 6),
        "top_5_singular_values": [round(float(x), 4) for x in singular_values[:5]],
        "min_singular_value": round(float(singular_values[-1]), 4),
        "factors_memory_mb": round(
            (user_factors.nbytes + item_components.nbytes) / (1024.0 * 1024.0), 3
        ),
        "max_abs_diff_projection_check": proj_diff,
        "max_abs_diff_orthonormality_check": orth_diff,
    }
    return CompactSVDModel(
        n_components=int(k),
        random_state=int(random_state),
        algorithm=SVD_ALGORITHM,
        n_iter=int(SVD_N_ITER),
        user_factors=user_factors,
        item_components=item_components,
        singular_values=singular_values,
        explained_variance=explained_variance,
        explained_variance_ratio=explained_variance_ratio,
        seen_by_user=seen_by_user,
        diagnostics=diagnostics,
    )


def recommend_socially_enhanced_batched(
    mf_model: CompactSVDModel,
    friendship_row_norm: sparse.csr_matrix,
    train_interaction_matrix: sparse.csr_matrix,
    user_indices: Sequence[int],
    *,
    alpha: float,
    k: int = TOP_K,
    batch_size: int = LFM1B_SCORE_BATCH_SIZE,
) -> Tuple[Dict[int, List[int]], Dict[str, Any]]:
    """Generate Top-K Socially Enhanced MF recommendations in bounded user batches.

    Computes ``SocialScore_raw[batch_u] = (friendship_row_norm[batch_u] @ train_interaction_matrix).toarray()``
    per batch so neither a full dense score matrix nor an oversized global social matrix is needed.
    """
    alpha_f = float(alpha)
    if not (0.0 <= alpha_f <= 1.0) or math.isnan(alpha_f):
        raise ValueError(f"alpha must lie in [0.0, 1.0], got {alpha}.")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}.")

    ordered_users = np.asarray(sorted(int(u) for u in user_indices), dtype=np.int64)
    eff_batch = min(int(batch_size), max(1, len(ordered_users)))
    if eff_batch == mf_model.n_users and mf_model.n_users * mf_model.n_items > 50_000_000:
        raise MemoryError("Refusing to materialize full dense user-artist score matrix!")

    n_items = mf_model.n_items
    cand_mask = np.ones(n_items, dtype=bool)
    fused_buf = np.empty(n_items, dtype=np.float64)

    recs: Dict[int, List[int]] = {}
    zero_social_fallback_users = 0
    zero_mf_range_users = 0

    for start in range(0, len(ordered_users), eff_batch):
        batch_u = ordered_users[start : start + eff_batch]
        batch_mf = np.asarray(
            mf_model.user_factors[batch_u] @ mf_model.item_components, dtype=np.float64
        )
        batch_soc = (friendship_row_norm[batch_u] @ train_interaction_matrix).toarray()

        for r_pos, uidx in enumerate(batch_u.tolist()):
            seen_u = mf_model.seen_by_user[uidx]
            if len(seen_u) > 0:
                cand_mask[seen_u] = False

            norm_mf, mf_st = normalize_mf_scores_on_candidates(batch_mf[r_pos], cand_mask)
            norm_soc, soc_st = normalize_social_scores_on_candidates(batch_soc[r_pos], cand_mask)

            if mf_st["zero_range_fallback"]:
                zero_mf_range_users += 1
            if soc_st["zero_social_signal"]:
                zero_social_fallback_users += 1

            fused_buf.fill(-np.inf)
            if cand_mask.any():
                fused_buf[cand_mask] = (
                    alpha_f * norm_mf[cand_mask] + (1.0 - alpha_f) * norm_soc[cand_mask]
                )
            recs[uidx] = select_top_k_deterministic_1d(fused_buf, k=k)

            if len(seen_u) > 0:
                cand_mask[seen_u] = True

    diag = {
        "alpha": alpha_f,
        "users_scored": int(len(ordered_users)),
        "zero_social_signal_fallback_users": int(zero_social_fallback_users),
        "zero_mf_range_fallback_users": int(zero_mf_range_users),
        "batch_size": int(eff_batch),
    }
    return recs, diag


def select_alpha_grid_batched_on_validation(
    subtrain_mf_model: CompactSVDModel,
    friendship_row_norm: sparse.csr_matrix,
    subtrain_matrix: sparse.csr_matrix,
    warm_val_relevant_by_user: Mapping[int, set[int]],
    val_eval_users: Sequence[int],
    *,
    candidate_alphas: Sequence[float] = CANDIDATE_ALPHAS,
    top_k: int = TOP_K,
    batch_size: int = LFM1B_SCORE_BATCH_SIZE,
) -> Dict[str, Any]:
    """Evaluate all 14 candidate alphas on INNER VALIDATION ONLY in a single batched pass."""
    ordered_users = np.asarray(sorted(int(u) for u in val_eval_users), dtype=np.int64)
    eff_batch = min(int(batch_size), max(1, len(ordered_users)))
    n_items = subtrain_mf_model.n_items

    alpha_list = [float(a) for a in candidate_alphas]
    recs_by_alpha: Dict[float, Dict[int, List[int]]] = {af: {} for af in alpha_list}

    cand_mask = np.ones(n_items, dtype=bool)
    fused_buf = np.empty(n_items, dtype=np.float64)

    t0 = time.perf_counter()
    for start in range(0, len(ordered_users), eff_batch):
        batch_u = ordered_users[start : start + eff_batch]
        batch_mf = np.asarray(
            subtrain_mf_model.user_factors[batch_u] @ subtrain_mf_model.item_components,
            dtype=np.float64,
        )
        batch_soc = (friendship_row_norm[batch_u] @ subtrain_matrix).toarray()

        for r_pos, uidx in enumerate(batch_u.tolist()):
            seen_u = subtrain_mf_model.seen_by_user[uidx]
            if len(seen_u) > 0:
                cand_mask[seen_u] = False

            norm_mf, _ = normalize_mf_scores_on_candidates(batch_mf[r_pos], cand_mask)
            norm_soc, _ = normalize_social_scores_on_candidates(batch_soc[r_pos], cand_mask)
            cand_mf_vals = norm_mf[cand_mask]
            cand_soc_vals = norm_soc[cand_mask]

            for af in alpha_list:
                fused_buf.fill(-np.inf)
                if len(cand_mf_vals) > 0:
                    fused_buf[cand_mask] = af * cand_mf_vals + (1.0 - af) * cand_soc_vals
                recs_by_alpha[af][uidx] = select_top_k_deterministic_1d(fused_buf, k=top_k)

            if len(seen_u) > 0:
                cand_mask[seen_u] = True

    grid_scoring_s = round(time.perf_counter() - t0, 4)

    # Sanity check 1: single-alpha generator matches multi-alpha grid on first 24 users at alpha=0.8
    if 0.8 in recs_by_alpha and len(ordered_users) > 0:
        sample_u = ordered_users[: min(24, len(ordered_users))].tolist()
        single_08, _ = recommend_socially_enhanced_batched(
            subtrain_mf_model,
            friendship_row_norm,
            subtrain_matrix,
            sample_u,
            alpha=0.8,
            k=top_k,
            batch_size=min(8, len(sample_u)),
        )
        if not all(single_08[u] == recs_by_alpha[0.8][u] for u in sample_u):
            raise AssertionError("Multi-alpha grid mismatch against single-alpha generator!")

    # Sanity check 2: alpha=1.0 MUST reproduce raw subtrain MF recommendations 100%
    raw_sub_mf_recs = subtrain_mf_model.recommend_top_k_batched(
        ordered_users.tolist(), k=top_k, batch_size=eff_batch
    )
    alpha_1_exact_match = recs_by_alpha[1.0] == raw_sub_mf_recs
    if not alpha_1_exact_match:
        raise AssertionError("Sanity check failed: alpha=1.0 does not match raw subtrain MF ranking!")

    t_eval0 = time.perf_counter()
    alpha_results: List[Dict[str, Any]] = []
    for af in alpha_list:
        val_metrics, _ = evaluate_recommendations(
            recommendations_by_user=recs_by_alpha[af],
            relevant_by_user=warm_val_relevant_by_user,
            eval_user_indices=ordered_users.tolist(),
            k=top_k,
            allow_empty_relevant=False,
        )
        role = "candidate"
        if af == 1.0:
            role = "mf_only_sanity_check"
        elif af == 0.0:
            role = "social_only_diagnostic"
        elif math.isclose(af, REFERENCE_ALPHA, abs_tol=1e-9):
            role = "reference_point_0_8"

        uniq_rec = int(val_metrics["recommendation_slate_stats"]["unique_artists_recommended"])
        alpha_results.append(
            {
                "alpha": af,
                "role": role,
                "val_eval_users": int(val_metrics["num_eval_users"]),
                "precision_at_10": val_metrics[f"precision_at_{top_k}"],
                "recall_at_10": val_metrics[f"recall_at_{top_k}"],
                "ndcg_at_10": val_metrics[f"ndcg_at_{top_k}"],
                "exact_precision_at_10": val_metrics["exact_precision_at_k"],
                "exact_recall_at_10": val_metrics["exact_recall_at_k"],
                "exact_ndcg_at_10": val_metrics["exact_ndcg_at_k"],
                "hit_rate_at_10": val_metrics["hit_rate_at_k"],
                "users_with_at_least_1_hit": int(val_metrics["users_with_at_least_1_hit"]),
                "unique_artists_recommended": uniq_rec,
                "catalog_coverage_subtrain_pct": round(100.0 * uniq_rec / n_items, 4),
            }
        )
    grid_eval_s = round(time.perf_counter() - t_eval0, 4)

    # Selection rule identical to HetRec: max exact_ndcg_at_10; prefer HIGHER alpha on tie (<=1e-12)
    best_row = alpha_results[0]
    for row in alpha_results[1:]:
        diff = float(row["exact_ndcg_at_10"]) - float(best_row["exact_ndcg_at_10"])
        if diff > 1e-12 or (abs(diff) <= 1e-12 and float(row["alpha"]) > float(best_row["alpha"])):
            best_row = row

    selected_alpha = float(best_row["alpha"])
    for row in alpha_results:
        row["is_selected"] = math.isclose(float(row["alpha"]), selected_alpha, abs_tol=1e-12)

    return {
        "selection_metric": "macro NDCG@10 on inner validation warm-start relevance",
        "tie_break_rule": "higher alpha preferred on exact NDCG@10 tie (less social intervention)",
        "outer_test_accessed": False,
        "val_eval_users_count": int(len(ordered_users)),
        "subtrain_candidate_artists": int(n_items),
        "grid_scoring_seconds": grid_scoring_s,
        "grid_evaluation_seconds": grid_eval_s,
        "candidate_alphas": alpha_list,
        "selected_alpha": selected_alpha,
        "selected_alpha_metrics": best_row,
        "alpha_1_0_exact_rec_match_with_subtrain_mf": alpha_1_exact_match,
        "alpha_grid_results": alpha_results,
    }


def compute_comprehensive_paired_statistics(
    social_per_user_df: pd.DataFrame,
    mf_per_user_df: pd.DataFrame,
    pop_per_user_df: pd.DataFrame,
    *,
    n_bootstrap: int = BOOTSTRAP_RESAMPLES,
    random_seed: int = BOOTSTRAP_RANDOM_SEED,
) -> Dict[str, Any]:
    """Compute paired user-level statistical analysis (Social MF vs MF, plus baseline comparisons).

    Covers all Section 8 requirements on N paired evaluation users:
      - Mean AND median per-user metric values for both approaches
      - Mean paired difference, median paired difference, absolute & relative % improvement
      - Counts & shares of users improved, unchanged, and worsened
      - 10,000-resample 95% paired bootstrap CI (fixed seed=42)
      - Two-sided Wilcoxon signed-rank test (W statistic & p-value)
      - Cohen's dz and rank-biserial correlation r
      - Applied across NDCG@10 (central primary), Precision@10, Recall@10, and Hit Rate@10.
    """
    s_df = social_per_user_df.sort_values("user_idx", kind="mergesort").reset_index(drop=True)
    m_df = mf_per_user_df.sort_values("user_idx", kind="mergesort").reset_index(drop=True)
    p_df = pop_per_user_df.sort_values("user_idx", kind="mergesort").reset_index(drop=True)

    if not (
        np.array_equal(s_df["user_idx"].to_numpy(), m_df["user_idx"].to_numpy())
        and np.array_equal(s_df["user_idx"].to_numpy(), p_df["user_idx"].to_numpy())
    ):
        raise ValueError("Evaluation user_idx sequences do not align 1-to-1 across methods!")

    n_users = int(len(s_df))
    rng = np.random.default_rng(int(random_seed))
    # Memory-friendly chunked bootstrap resampling (10,000 resamples of 10,369 users in 500-resample blocks)
    def _bootstrap_ci(diffs: np.ndarray) -> Tuple[float, float, float]:
        boot_means = np.empty(int(n_bootstrap), dtype=np.float64)
        block = 500
        for b0 in range(0, int(n_bootstrap), block):
            b1 = min(int(n_bootstrap), b0 + block)
            idx = rng.integers(0, n_users, size=(b1 - b0, n_users))
            boot_means[b0:b1] = np.mean(diffs[idx], axis=1)
        ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
        boot_se = float(np.std(boot_means, ddof=1))
        return float(ci_low), float(ci_high), boot_se

    def _pair_stats(vec_b: np.ndarray, vec_a: np.ndarray, label_b: str, label_a: str) -> Dict[str, Any]:
        diffs = vec_b - vec_a
        mean_b = float(np.mean(vec_b))
        mean_a = float(np.mean(vec_a))
        med_b = float(np.median(vec_b))
        med_a = float(np.median(vec_a))
        mean_diff = float(np.mean(diffs))
        med_diff = float(np.median(diffs))
        mean_abs_mag = float(np.mean(np.abs(diffs)))
        std_diff = float(np.std(diffs, ddof=1)) if n_users > 1 else 0.0
        rel_pct = (100.0 * mean_diff / mean_a) if mean_a != 0.0 else 0.0

        ci_low, ci_high, boot_se = _bootstrap_ci(diffs)

        n_imp = int(np.sum(diffs > 1e-15))
        n_wor = int(np.sum(diffs < -1e-15))
        n_unc = int(n_users - n_imp - n_wor)

        nonzero = diffs[np.abs(diffs) > 1e-15]
        if len(nonzero) == 0:
            w_stat, w_pval, dz, rb_r = 0.0, 1.0, 0.0, 0.0
        else:
            w_res = stats.wilcoxon(nonzero, zero_method="wilcox", alternative="two-sided")
            w_stat = float(w_res.statistic)
            w_pval = float(w_res.pvalue)
            dz = (mean_diff / std_diff) if std_diff > 0.0 else 0.0
            tot_ranks = len(nonzero) * (len(nonzero) + 1) / 2.0
            ranks = stats.rankdata(np.abs(nonzero))
            r_plus = float(np.sum(ranks[nonzero > 0]))
            r_minus = float(np.sum(ranks[nonzero < 0]))
            rb_r = ((r_plus - r_minus) / tot_ranks) if tot_ranks > 0 else 0.0

        return {
            "comparison": f"{label_b} minus {label_a}",
            "num_paired_users": n_users,
            f"{label_a}_mean": round(mean_a, 6),
            f"{label_a}_median": round(med_a, 6),
            f"{label_b}_mean": round(mean_b, 6),
            f"{label_b}_median": round(med_b, 6),
            "mean_paired_difference": round(mean_diff, 6),
            "exact_mean_paired_difference": mean_diff,
            "median_paired_difference": round(med_diff, 6),
            "mean_abs_user_diff_magnitude": round(mean_abs_mag, 6),
            "std_paired_difference": round(std_diff, 6),
            "min_user_difference": round(float(np.min(diffs)), 6),
            "max_user_difference": round(float(np.max(diffs)), 6),
            "relative_improvement_pct": round(rel_pct, 4),
            "user_outcome_counts": {
                "users_improved": n_imp,
                "users_improved_pct": round(100.0 * n_imp / n_users, 4),
                "users_unchanged": n_unc,
                "users_unchanged_pct": round(100.0 * n_unc / n_users, 4),
                "users_worsened": n_wor,
                "users_worsened_pct": round(100.0 * n_wor / n_users, 4),
            },
            "bootstrap_95_ci": {
                "n_resamples": int(n_bootstrap),
                "random_seed": int(random_seed),
                "ci_2_5_lower": round(ci_low, 6),
                "ci_97_5_upper": round(ci_high, 6),
                "bootstrap_se": round(boot_se, 6),
                "ci_excludes_zero": bool(ci_low > 0.0 or ci_high < 0.0),
            },
            "wilcoxon_signed_rank": {
                "nonzero_pairs": int(len(nonzero)),
                "statistic": round(w_stat, 4),
                "p_value": w_pval,
            },
            "effect_sizes": {
                "cohens_dz": round(dz, 6),
                "rank_biserial_correlation": round(rb_r, 6),
            },
        }

    s_hit = (s_df["hits_at_k"].to_numpy(dtype=np.int64) >= 1).astype(np.float64)
    m_hit = (m_df["hits_at_k"].to_numpy(dtype=np.int64) >= 1).astype(np.float64)
    p_hit = (p_df["hits_at_k"].to_numpy(dtype=np.int64) >= 1).astype(np.float64)

    # Central analysis: Social MF vs MF across all 4 primary metrics
    social_vs_mf = {
        "ndcg_at_10": _pair_stats(
            s_df["ndcg_at_k"].to_numpy(dtype=np.float64),
            m_df["ndcg_at_k"].to_numpy(dtype=np.float64),
            "social_mf",
            "mf",
        ),
        "precision_at_10": _pair_stats(
            s_df["precision_at_k"].to_numpy(dtype=np.float64),
            m_df["precision_at_k"].to_numpy(dtype=np.float64),
            "social_mf",
            "mf",
        ),
        "recall_at_10": _pair_stats(
            s_df["recall_at_k"].to_numpy(dtype=np.float64),
            m_df["recall_at_k"].to_numpy(dtype=np.float64),
            "social_mf",
            "mf",
        ),
        "hit_rate_at_10": _pair_stats(s_hit, m_hit, "social_mf", "mf"),
    }
    social_vs_mf["hit_rate_at_10"]["percentage_point_difference"] = round(
        100.0 * social_vs_mf["hit_rate_at_10"]["exact_mean_paired_difference"], 4
    )

    mf_vs_pop_ndcg = _pair_stats(
        m_df["ndcg_at_k"].to_numpy(dtype=np.float64),
        p_df["ndcg_at_k"].to_numpy(dtype=np.float64),
        "mf",
        "popularity",
    )
    social_vs_pop_ndcg = _pair_stats(
        s_df["ndcg_at_k"].to_numpy(dtype=np.float64),
        p_df["ndcg_at_k"].to_numpy(dtype=np.float64),
        "social_mf",
        "popularity",
    )

    return {
        "unit_of_analysis": f"individual_primary_evaluation_user (N = {n_users})",
        "network_dependence_limitation": (
            "Users are connected in an observational social network; therefore user-level "
            "paired observations may not be completely independent, and results demonstrate "
            "predictive utility rather than causal social influence."
        ),
        "social_mf_vs_mf": social_vs_mf,
        "mf_vs_popularity_ndcg_at_10": mf_vs_pop_ndcg,
        "social_mf_vs_popularity_ndcg_at_10": social_vs_pop_ndcg,
    }


def build_social_subgroup_comparison(
    pop_c3: Mapping[str, Mapping[str, Any]],
    mf_c3: Mapping[str, Mapping[str, Any]],
    soc_c3: Mapping[str, Mapping[str, Any]],
    *,
    top_k: int = TOP_K,
) -> Dict[str, Any]:
    """Assemble Section 9 descriptive C3 social subgroup comparison table."""
    subgroups_out: List[Dict[str, Any]] = []
    p_key = f"precision_at_{top_k}"
    r_key = f"recall_at_{top_k}"
    n_key = f"ndcg_at_{top_k}"
    for grp in C3_SUBGROUP_ORDER:
        if grp not in mf_c3:
            continue
        m_row = mf_c3[grp]
        s_row = soc_c3[grp]
        p_row = pop_c3[grp]

        mf_ndcg = float(m_row[n_key])
        soc_ndcg = float(s_row[n_key])
        abs_ndcg = soc_ndcg - mf_ndcg
        rel_ndcg = (100.0 * abs_ndcg / mf_ndcg) if mf_ndcg != 0.0 else 0.0

        mf_prec = float(m_row[p_key])
        soc_prec = float(s_row[p_key])
        mf_rec = float(m_row[r_key])
        soc_rec = float(s_row[r_key])
        mf_hr = float(m_row["hit_rate_at_k"])
        soc_hr = float(s_row["hit_rate_at_k"])

        subgroups_out.append(
            {
                "subgroup": grp,
                "user_count": int(m_row["user_count"]),
                "user_share_pct": float(m_row["user_share_pct"]),
                "mean_warm_relevant_items": float(m_row["mean_relevant_items"]),
                "popularity_ndcg_at_10": float(p_row[n_key]),
                "mf_ndcg_at_10": round(mf_ndcg, 6),
                "social_mf_ndcg_at_10": round(soc_ndcg, 6),
                "ndcg_at_10_abs_diff_social_minus_mf": round(abs_ndcg, 6),
                "ndcg_at_10_rel_diff_pct": round(rel_ndcg, 4),
                "mf_precision_at_10": round(mf_prec, 6),
                "social_mf_precision_at_10": round(soc_prec, 6),
                "precision_at_10_abs_diff": round(soc_prec - mf_prec, 6),
                "mf_recall_at_10": round(mf_rec, 6),
                "social_mf_recall_at_10": round(soc_rec, 6),
                "recall_at_10_abs_diff": round(soc_rec - mf_rec, 6),
                "mf_hit_rate_at_10": round(mf_hr, 6),
                "social_mf_hit_rate_at_10": round(soc_hr, 6),
                "hit_rate_at_10_pp_diff": round(100.0 * (soc_hr - mf_hr), 4),
            }
        )

    return {
        "analysis_type": "descriptive_c3_friend_count_subgroup_analysis",
        "interpretation_caveat": (
            "Descriptive comparison only (not causal). Users in 'no_usable_social_signal' "
            "lack observed active in-cohort friends due to partial BFS/country-track coverage "
            "and must not be interpreted as genuinely friendless Last.fm users."
        ),
        "subgroups": subgroups_out,
    }


def run_phase09_lfm1b_experiments(
    processed_dir: Path = LFM1B_PROCESSED_DIR,
    results_dir: Path = PHASE09_RESULTS_DIR,
    models_dir: Path = PHASE09_MODELS_DIR,
    phase08_summary_path: Optional[Path] = (
        PHASE08_RESULTS_DIR / "Phase_08_Data_Preparation_Summary.json"
    ),
    candidate_ks: Sequence[int] = CANDIDATE_LATENT_DIMS,
    candidate_alphas: Sequence[float] = CANDIDATE_ALPHAS,
    top_k: int = TOP_K,
    batch_size: int = LFM1B_SCORE_BATCH_SIZE,
    n_bootstrap: int = BOOTSTRAP_RESAMPLES,
    save_outputs: bool = True,
) -> Dict[str, Any]:
    """Execute the complete leakage-free Phase 9 LFM-1b recommendation study."""
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()

    t_total0 = time.perf_counter()
    timings: Dict[str, float] = {}
    peak_os_rss_mb = 0.0

    def _sample_mem() -> None:
        nonlocal peak_os_rss_mb
        m = get_process_memory_mb()
        peak_os_rss_mb = max(peak_os_rss_mb, m["os_peak_rss_mb"], m["os_current_rss_mb"])

    # 1. Load & verify Phase 8 prepared artifacts
    t0 = time.perf_counter()
    art = load_and_verify_phase08_artifacts(
        processed_dir=processed_dir,
        phase08_summary_path=phase08_summary_path,
    )
    timings["load_and_verify_phase08_artifacts_s"] = round(time.perf_counter() - t0, 4)
    _sample_mem()

    user_mapping_df: pd.DataFrame = art["user_mapping_df"]
    outer_train_df: pd.DataFrame = art["outer_train_df"]
    outer_test_df: pd.DataFrame = art["outer_test_df"]
    subtrain_df: pd.DataFrame = art["subtrain_df"]
    val_df: pd.DataFrame = art["val_df"]
    warm_cold_outer_df: pd.DataFrame = art["warm_cold_outer_df"]
    outer_train_matrix: sparse.csr_matrix = art["outer_train_matrix"]
    subtrain_matrix: sparse.csr_matrix = art["subtrain_matrix"]
    friendship_row_norm: sparse.csr_matrix = art["friendship_row_norm"]
    id_mappings: Dict[str, Any] = art["id_mappings"]

    n_users = int(id_mappings["num_active_users"])
    n_outer_artists = int(id_mappings["num_outer_train_artists"])
    n_sub_artists = int(id_mappings["num_subtrain_artists"])

    subtrain_seen = _build_seen_arrays_by_user(subtrain_df, n_users, "subtrain_artist_idx")
    outer_train_seen = _build_seen_arrays_by_user(outer_train_df, n_users, "artist_idx")

    # =========================================================================
    # PHASE 9A — VALIDATION HYPERPARAMETER SELECTION (NO OUTER TEST ACCESS!)
    # =========================================================================
    val_eval_users = sorted(
        int(u) for u in user_mapping_df.loc[user_mapping_df["in_val_eval"], "user_idx"].tolist()
    )
    warm_val_df = val_df[val_df["is_warm_subtrain"]]
    warm_val_relevant_by_user: Dict[int, set[int]] = (
        warm_val_df.groupby("user_idx")["subtrain_artist_idx"]
        .apply(lambda s: set(int(x) for x in s.tolist()))
        .to_dict()
    )
    if val_eval_users != sorted(warm_val_relevant_by_user.keys()):
        raise AssertionError("Validation evaluation user set mismatch!")

    # Validation reference for Method 1 (Popularity on subtrain -> val)
    t0 = time.perf_counter()
    sub_pop_ranked, _ = compute_fast_popularity_ranking(
        subtrain_df, n_sub_artists, artist_col="subtrain_artist_idx"
    )
    sub_pop_recs = recommend_popularity_top_k(
        sub_pop_ranked, subtrain_seen, val_eval_users, k=top_k
    )
    sub_pop_val_metrics, _ = evaluate_recommendations(
        sub_pop_recs, warm_val_relevant_by_user, val_eval_users, k=top_k, allow_empty_relevant=False
    )
    timings["validation_popularity_reference_s"] = round(time.perf_counter() - t0, 4)

    # Validation selection of k* in {16, 32, 50, 64, 100}
    print("=== PHASE 9A.1: VALIDATION SELECTION OF TRUNCATEDSVD LATENT DIMENSION k ===", flush=True)
    k_grid_results: List[Dict[str, Any]] = []
    valid_k_entries: List[Tuple[Dict[str, Any], CompactSVDModel]] = []
    t_val_k_fit_total = 0.0
    t_val_k_score_eval_total = 0.0

    for cand_k in candidate_ks:
        is_valid, reason = validate_latent_dimension(cand_k, subtrain_matrix.shape)
        if not is_valid:
            k_grid_results.append(
                {
                    "k": int(cand_k),
                    "is_valid": False,
                    "reason": reason,
                    "ndcg_at_10": None,
                }
            )
            continue

        model_k = fit_compact_truncated_svd(
            subtrain_matrix,
            subtrain_seen,
            k=int(cand_k),
            split_label="inner_subtrain",
            random_state=SVD_RANDOM_STATE,
        )
        fit_s = float(model_k.diagnostics["fit_seconds"])
        t_val_k_fit_total += fit_s

        t_sc0 = time.perf_counter()
        val_recs_k = model_k.recommend_top_k_batched(
            val_eval_users, k=top_k, batch_size=batch_size
        )
        score_s = time.perf_counter() - t_sc0

        t_ev0 = time.perf_counter()
        val_m_k, _ = evaluate_recommendations(
            val_recs_k, warm_val_relevant_by_user, val_eval_users, k=top_k, allow_empty_relevant=False
        )
        eval_s = time.perf_counter() - t_ev0
        t_val_k_score_eval_total += score_s + eval_s
        _sample_mem()

        uniq_rec = int(val_m_k["recommendation_slate_stats"]["unique_artists_recommended"])
        entry = {
            "k": int(cand_k),
            "is_valid": True,
            "val_eval_users": int(val_m_k["num_eval_users"]),
            "precision_at_10": val_m_k[f"precision_at_{top_k}"],
            "recall_at_10": val_m_k[f"recall_at_{top_k}"],
            "ndcg_at_10": val_m_k[f"ndcg_at_{top_k}"],
            "exact_precision_at_10": val_m_k["exact_precision_at_k"],
            "exact_recall_at_10": val_m_k["exact_recall_at_k"],
            "exact_ndcg_at_10": val_m_k["exact_ndcg_at_k"],
            "hit_rate_at_10": val_m_k["hit_rate_at_k"],
            "unique_artists_recommended": uniq_rec,
            "catalog_coverage_subtrain_pct": round(100.0 * uniq_rec / n_sub_artists, 4),
            "explained_variance_ratio_sum": model_k.diagnostics["explained_variance_ratio_sum"],
            "fit_seconds": round(fit_s, 4),
            "scoring_seconds": round(score_s, 4),
            "eval_seconds": round(eval_s, 4),
        }
        print(
            f"  [VAL k={int(cand_k):3d}] NDCG@10={entry['ndcg_at_10']:.6f} | "
            f"P@10={entry['precision_at_10']:.6f} | R@10={entry['recall_at_10']:.6f} | "
            f"HR@10={entry['hit_rate_at_10']:.6f} | fit={fit_s:.2f}s, score={score_s:.2f}s",
            flush=True,
        )
        k_grid_results.append(entry)
        valid_k_entries.append((entry, model_k))

    if not valid_k_entries:
        raise RuntimeError("No valid candidate k could be fitted on subtrain_matrix!")

    # Select k* maximizing exact_ndcg_at_10; break ties (<=1e-12) by smaller k (parsimony)
    best_k_entry, best_subtrain_mf_model = valid_k_entries[0]
    for ent, mdl in valid_k_entries[1:]:
        diff = float(ent["exact_ndcg_at_10"]) - float(best_k_entry["exact_ndcg_at_10"])
        if diff > 1e-12 or (abs(diff) <= 1e-12 and int(ent["k"]) < int(best_k_entry["k"])):
            best_k_entry, best_subtrain_mf_model = ent, mdl

    selected_k = int(best_k_entry["k"])
    for row in k_grid_results:
        row["is_selected"] = bool(row.get("is_valid") and int(row["k"]) == selected_k)
    # Free non-winning subtrain models immediately
    del valid_k_entries
    print(f"  --> Selected k* = {selected_k} (val NDCG@10 = {best_k_entry['ndcg_at_10']:.6f})\n", flush=True)

    timings["validation_svd_fitting_total_s"] = round(t_val_k_fit_total, 4)
    timings["validation_svd_scoring_and_eval_total_s"] = round(t_val_k_score_eval_total, 4)

    # Validation selection of alpha* using the EXACT winning subtrain MF model (k*)
    print(f"=== PHASE 9A.2: VALIDATION SELECTION OF SOCIAL FUSION ALPHA (k*={selected_k}) ===", flush=True)
    alpha_selection = select_alpha_grid_batched_on_validation(
        subtrain_mf_model=best_subtrain_mf_model,
        friendship_row_norm=friendship_row_norm,
        subtrain_matrix=subtrain_matrix,
        warm_val_relevant_by_user=warm_val_relevant_by_user,
        val_eval_users=val_eval_users,
        candidate_alphas=candidate_alphas,
        top_k=top_k,
        batch_size=batch_size,
    )
    selected_alpha = float(alpha_selection["selected_alpha"])
    for ar in alpha_selection["alpha_grid_results"]:
        print(
            f"  [VAL alpha={ar['alpha']:0.2f}] NDCG@10={ar['ndcg_at_10']:.6f} | "
            f"P@10={ar['precision_at_10']:.6f} | R@10={ar['recall_at_10']:.6f} | "
            f"HR@10={ar['hit_rate_at_10']:.6f} | cov={ar['unique_artists_recommended']}",
            flush=True,
        )
    print(
        f"  --> Selected alpha* = {selected_alpha} "
        f"(val NDCG@10 = {alpha_selection['selected_alpha_metrics']['ndcg_at_10']:.6f})\n",
        flush=True,
    )
    timings["validation_alpha_grid_scoring_s"] = alpha_selection["grid_scoring_seconds"]
    timings["validation_alpha_grid_eval_s"] = alpha_selection["grid_evaluation_seconds"]
    del best_subtrain_mf_model
    _sample_mem()

    # =========================================================================
    # PHASE 9B — FINAL OUTER-TEST EVALUATION (LOCKED k* AND alpha*, RUN ONCE)
    # =========================================================================
    print("=== PHASE 9B: FINAL OUTER-TRAIN FIT & OUTER-TEST EVALUATION ===", flush=True)
    outer_eval_users = sorted(
        int(u) for u in user_mapping_df.loc[user_mapping_df["in_outer_eval"], "user_idx"].tolist()
    )
    all_active_users = list(range(n_users))
    warm_outer_test_df = outer_test_df[outer_test_df["is_warm_item"]]
    warm_outer_relevant_by_user: Dict[int, set[int]] = (
        warm_outer_test_df.groupby("user_idx")["artist_idx"]
        .apply(lambda s: set(int(x) for x in s.tolist()))
        .to_dict()
    )
    if outer_eval_users != sorted(warm_outer_relevant_by_user.keys()):
        raise AssertionError("Outer evaluation user set mismatch!")

    idx_to_artist_id_outer = {
        int(k_a): int(v_a) for k_a, v_a in id_mappings["idx_to_artist_id_outer_train"].items()
    }

    # --- Method 1: Popularity Baseline on outer_train ---
    t0 = time.perf_counter()
    outer_pop_ranked, outer_pop_ranking_df = compute_fast_popularity_ranking(
        outer_train_df, n_outer_artists, artist_col="artist_idx"
    )
    pop_fit_s = round(time.perf_counter() - t0, 4)

    t0 = time.perf_counter()
    pop_recs = recommend_popularity_top_k(
        outer_pop_ranked, outer_train_seen, outer_eval_users, k=top_k
    )
    pop_score_s = round(time.perf_counter() - t0, 4)

    t0 = time.perf_counter()
    pop_metrics, pop_per_user_df = evaluate_recommendations(
        pop_recs, warm_outer_relevant_by_user, outer_eval_users, k=top_k, allow_empty_relevant=False
    )
    pop_c3_dict, _ = evaluate_by_c3_subgroups(pop_per_user_df, user_mapping_df, k=top_k)
    pop_secondary = evaluate_secondary_unfiltered_test(
        pop_recs, outer_test_df, idx_to_artist_id_outer, outer_eval_users, all_active_users, k=top_k
    )
    pop_eval_s = round(time.perf_counter() - t0, 4)
    pop_uniq = int(pop_metrics["recommendation_slate_stats"]["unique_artists_recommended"])
    pop_cov_pct = round(100.0 * pop_uniq / n_outer_artists, 4)

    # --- Method 2: Matrix Factorization (TruncatedSVD, k=k*) on outer_train ---
    final_mf_model = fit_compact_truncated_svd(
        outer_train_matrix,
        outer_train_seen,
        k=selected_k,
        split_label="outer_train",
        random_state=SVD_RANDOM_STATE,
    )
    mf_fit_s = float(final_mf_model.diagnostics["fit_seconds"])

    t0 = time.perf_counter()
    mf_recs = final_mf_model.recommend_top_k_batched(
        outer_eval_users, k=top_k, batch_size=batch_size
    )
    mf_score_s = round(time.perf_counter() - t0, 4)

    t0 = time.perf_counter()
    mf_metrics, mf_per_user_df = evaluate_recommendations(
        mf_recs, warm_outer_relevant_by_user, outer_eval_users, k=top_k, allow_empty_relevant=False
    )
    mf_c3_dict, _ = evaluate_by_c3_subgroups(mf_per_user_df, user_mapping_df, k=top_k)
    mf_secondary = evaluate_secondary_unfiltered_test(
        mf_recs, outer_test_df, idx_to_artist_id_outer, outer_eval_users, all_active_users, k=top_k
    )
    mf_eval_s = round(time.perf_counter() - t0, 4)
    mf_uniq = int(mf_metrics["recommendation_slate_stats"]["unique_artists_recommended"])
    mf_cov_pct = round(100.0 * mf_uniq / n_outer_artists, 4)
    _sample_mem()

    # --- Method 3: Socially Enhanced MF (Frozen outer_train MF + Social Fusion, alpha=alpha*) ---
    t0 = time.perf_counter()
    soc_recs, soc_diag = recommend_socially_enhanced_batched(
        mf_model=final_mf_model,
        friendship_row_norm=friendship_row_norm,
        train_interaction_matrix=outer_train_matrix,
        user_indices=outer_eval_users,
        alpha=selected_alpha,
        k=top_k,
        batch_size=batch_size,
    )
    soc_score_s = round(time.perf_counter() - t0, 4)

    # Verify graceful fallback for no_usable_social_signal users when alpha* > 0
    no_sig_users = sorted(
        int(u)
        for u in user_mapping_df.loc[
            user_mapping_df["in_outer_eval"] & (~user_mapping_df["has_usable_outer_social_signal"]),
            "user_idx",
        ].tolist()
    )
    fallback_exact_match = True
    if selected_alpha > 0.0 and no_sig_users:
        fallback_exact_match = all(soc_recs[u] == mf_recs[u] for u in no_sig_users)
        if not fallback_exact_match:
            raise AssertionError(
                "No-usable-social-signal users did not fall back identically to MF ranking for alpha* > 0!"
            )

    # Verify training-seen exclusion and candidate vocabulary restriction across all 3 methods
    for m_name, r_map in (("Popularity", pop_recs), ("MF", mf_recs), ("Social_MF", soc_recs)):
        if sorted(r_map.keys()) != outer_eval_users:
            raise AssertionError(f"{m_name} evaluated user set differs from U_eval!")
        for uidx, r_list in r_map.items():
            if len(r_list) > top_k:
                raise AssertionError(f"{m_name} returned > {top_k} items for user {uidx}.")
            seen_set = set(outer_train_seen[uidx].tolist())
            for a_idx in r_list:
                if a_idx < 0 or a_idx >= n_outer_artists:
                    raise AssertionError(f"{m_name} recommended out-of-vocabulary artist_idx={a_idx}.")
                if a_idx in seen_set:
                    raise AssertionError(f"{m_name} recommended training-seen artist {a_idx} to user {uidx}!")

    t0 = time.perf_counter()
    soc_metrics, soc_per_user_df = evaluate_recommendations(
        soc_recs, warm_outer_relevant_by_user, outer_eval_users, k=top_k, allow_empty_relevant=False
    )
    soc_c3_dict, _ = evaluate_by_c3_subgroups(soc_per_user_df, user_mapping_df, k=top_k)
    soc_secondary = evaluate_secondary_unfiltered_test(
        soc_recs, outer_test_df, idx_to_artist_id_outer, outer_eval_users, all_active_users, k=top_k
    )
    soc_eval_s = round(time.perf_counter() - t0, 4)
    soc_uniq = int(soc_metrics["recommendation_slate_stats"]["unique_artists_recommended"])
    soc_cov_pct = round(100.0 * soc_uniq / n_outer_artists, 4)
    _sample_mem()

    timings["final_popularity_fit_s"] = pop_fit_s
    timings["final_popularity_scoring_s"] = pop_score_s
    timings["final_popularity_eval_s"] = pop_eval_s
    timings["final_mf_fit_s"] = round(mf_fit_s, 4)
    timings["final_mf_scoring_s"] = mf_score_s
    timings["final_mf_eval_s"] = mf_eval_s
    timings["final_social_mf_scoring_s"] = soc_score_s
    timings["final_social_mf_eval_s"] = soc_eval_s

    # Statistical & Subgroup Analysis
    t0 = time.perf_counter()
    stat_analysis = compute_comprehensive_paired_statistics(
        soc_per_user_df,
        mf_per_user_df,
        pop_per_user_df,
        n_bootstrap=n_bootstrap,
        random_seed=BOOTSTRAP_RANDOM_SEED,
    )
    subgroup_results = build_social_subgroup_comparison(
        pop_c3_dict, mf_c3_dict, soc_c3_dict, top_k=top_k
    )
    timings["statistical_and_subgroup_analysis_s"] = round(time.perf_counter() - t0, 4)
    _sample_mem()

    # Assemble consolidated user-level metrics CSV table
    u_meta = user_mapping_df.loc[
        user_mapping_df["in_outer_eval"],
        ["user_idx", "original_userID", "active_friend_count", "friend_subgroup_outer", "outer_test_warm_count"],
    ].sort_values("user_idx", kind="mergesort").reset_index(drop=True)

    p_sorted = pop_per_user_df.sort_values("user_idx", kind="mergesort").reset_index(drop=True)
    m_sorted = mf_per_user_df.sort_values("user_idx", kind="mergesort").reset_index(drop=True)
    s_sorted = soc_per_user_df.sort_values("user_idx", kind="mergesort").reset_index(drop=True)

    user_level_df = pd.DataFrame(
        {
            "user_idx": u_meta["user_idx"].to_numpy(dtype=np.int64),
            "original_userID": u_meta["original_userID"].to_numpy(dtype=np.int64),
            "active_friend_count": u_meta["active_friend_count"].to_numpy(dtype=np.int64),
            "friend_subgroup_outer": u_meta["friend_subgroup_outer"].to_numpy(dtype=object),
            "warm_test_relevant_count": u_meta["outer_test_warm_count"].to_numpy(dtype=np.int64),
            "popularity_precision_at_10": np.round(p_sorted["precision_at_k"].to_numpy(dtype=np.float64), 6),
            "popularity_recall_at_10": np.round(p_sorted["recall_at_k"].to_numpy(dtype=np.float64), 6),
            "popularity_ndcg_at_10": np.round(p_sorted["ndcg_at_k"].to_numpy(dtype=np.float64), 6),
            "popularity_hit_at_10": (p_sorted["hits_at_k"].to_numpy(dtype=np.int64) >= 1).astype(np.int64),
            "mf_precision_at_10": np.round(m_sorted["precision_at_k"].to_numpy(dtype=np.float64), 6),
            "mf_recall_at_10": np.round(m_sorted["recall_at_k"].to_numpy(dtype=np.float64), 6),
            "mf_ndcg_at_10": np.round(m_sorted["ndcg_at_k"].to_numpy(dtype=np.float64), 6),
            "mf_hit_at_10": (m_sorted["hits_at_k"].to_numpy(dtype=np.int64) >= 1).astype(np.int64),
            "social_mf_precision_at_10": np.round(s_sorted["precision_at_k"].to_numpy(dtype=np.float64), 6),
            "social_mf_recall_at_10": np.round(s_sorted["recall_at_k"].to_numpy(dtype=np.float64), 6),
            "social_mf_ndcg_at_10": np.round(s_sorted["ndcg_at_k"].to_numpy(dtype=np.float64), 6),
            "social_mf_hit_at_10": (s_sorted["hits_at_k"].to_numpy(dtype=np.int64) >= 1).astype(np.int64),
            "diff_social_minus_mf_ndcg_at_10": np.round(
                (s_sorted["ndcg_at_k"] - m_sorted["ndcg_at_k"]).to_numpy(dtype=np.float64), 6
            ),
        }
    )

    # Top-10 popular artists (by original_artistID, zero invented names!)
    idx_to_orig_aid = np.asarray(
        [idx_to_artist_id_outer[i] for i in range(n_outer_artists)], dtype=np.int64
    )
    top10_pop_artists = []
    for r in outer_pop_ranking_df.head(10).itertuples(index=False):
        top10_pop_artists.append(
            {
                "popularity_rank": int(r.popularity_rank),
                "artist_idx": int(r.artist_idx),
                "original_artistID": int(idx_to_orig_aid[int(r.artist_idx)]),
                "unique_listeners_outer_train": int(r.unique_listeners_train),
                "sum_log1p_weight_outer_train": round(float(r.sum_log1p_weight), 4),
                "sum_raw_play_count_outer_train": int(r.sum_raw_weight),
            }
        )

    def _method_summary_block(
        m_name: str,
        m_dict: Mapping[str, Any],
        uniq_cnt: int,
        cov_pct: float,
        sec_dict: Mapping[str, Any],
        extra: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        blk: Dict[str, Any] = {
            "method_name": m_name,
            "num_eval_users": int(m_dict["num_eval_users"]),
            "precision_at_10": float(m_dict[f"precision_at_{top_k}"]),
            "recall_at_10": float(m_dict[f"recall_at_{top_k}"]),
            "ndcg_at_10": float(m_dict[f"ndcg_at_{top_k}"]),
            "hit_rate_at_10": float(m_dict["hit_rate_at_k"]),
            "exact_precision_at_10": float(m_dict["exact_precision_at_k"]),
            "exact_recall_at_10": float(m_dict["exact_recall_at_k"]),
            "exact_ndcg_at_10": float(m_dict["exact_ndcg_at_k"]),
            "users_with_at_least_1_hit": int(m_dict["users_with_at_least_1_hit"]),
            "users_with_0_hits": int(m_dict["users_with_0_hits"]),
            "unique_recommended_artists": int(uniq_cnt),
            "candidate_catalog_size": n_outer_artists,
            "catalog_coverage_pct": cov_pct,
            "distribution_stats": m_dict["distribution_stats"],
            "secondary_unfiltered_test_k2": {
                "precision_at_10": sec_dict["on_primary_eval_users_unfiltered_test"][f"precision_at_{top_k}"],
                "recall_at_10": sec_dict["on_primary_eval_users_unfiltered_test"][f"recall_at_{top_k}"],
                "ndcg_at_10": sec_dict["on_primary_eval_users_unfiltered_test"][f"ndcg_at_{top_k}"],
                "hit_rate_at_10": sec_dict["on_primary_eval_users_unfiltered_test"]["hit_rate_at_k"],
            },
        }
        if extra:
            blk.update(extra)
        return blk

    def _pairwise_macro_delta(b: Mapping[str, Any], a: Mapping[str, Any]) -> Dict[str, Any]:
        out = {}
        for k_m in ("precision_at_10", "recall_at_10", "ndcg_at_10", "hit_rate_at_10"):
            vb = float(b.get(f"exact_{k_m}", b[k_m]))
            va = float(a.get(f"exact_{k_m}", a[k_m]))
            diff = vb - va
            rel = (100.0 * diff / va) if va != 0.0 else 0.0
            entry = {
                "abs_diff": round(diff, 6),
                "rel_change_pct": round(rel, 4),
            }
            if k_m == "hit_rate_at_10":
                entry["percentage_points_diff"] = round(100.0 * diff, 4)
            out[k_m] = entry
        ub = int(b["unique_recommended_artists"])
        ua = int(a["unique_recommended_artists"])
        out["unique_recommended_artists"] = {
            "abs_diff": ub - ua,
            "rel_change_pct": round(100.0 * (ub - ua) / max(1, ua), 4),
        }
        return out

    m1_block = _method_summary_block(
        "Popularity-Based Recommendation",
        pop_metrics,
        pop_uniq,
        pop_cov_pct,
        pop_secondary,
        {"top_10_global_popular_artists_outer_train": top10_pop_artists},
    )
    m2_block = _method_summary_block(
        f"Matrix Factorization (TruncatedSVD, k*={selected_k})",
        mf_metrics,
        mf_uniq,
        mf_cov_pct,
        mf_secondary,
        {
            "selected_k": selected_k,
            "svd_random_state": SVD_RANDOM_STATE,
            "svd_algorithm": SVD_ALGORITHM,
            "svd_n_iter": SVD_N_ITER,
            "explained_variance_ratio_sum": final_mf_model.diagnostics["explained_variance_ratio_sum"],
        },
    )
    m3_block = _method_summary_block(
        f"Socially Enhanced Matrix Factorization (Frozen k*={selected_k} MF + Social Score Fusion, alpha*={selected_alpha})",
        soc_metrics,
        soc_uniq,
        soc_cov_pct,
        soc_secondary,
        {
            "reuses_frozen_method_2_mf_model": True,
            "selected_k": selected_k,
            "selected_alpha": selected_alpha,
            "no_usable_social_signal_users_count": len(no_sig_users),
            "no_usable_social_signal_exact_mf_fallback_verified": fallback_exact_match,
            "fusion_diagnostics": soc_diag,
        },
    )

    validation_payload = {
        "phase": "Phase 9A — LFM-1b Inner Validation Hyperparameter Selection",
        "dataset": "LFM-1b (Cultural LFM-1b Zenodo 3477842 + Last.fm Social Connections Zenodo 5585638)",
        "outer_test_accessed": False,
        "subtrain_interactions": int(len(subtrain_df)),
        "val_interactions_total": int(len(val_df)),
        "val_interactions_warm": int(warm_val_df.shape[0]),
        "val_interactions_cold": int(len(val_df) - warm_val_df.shape[0]),
        "subtrain_candidate_artists": n_sub_artists,
        "val_eval_users_count": len(val_eval_users),
        "popularity_subtrain_val_reference": {
            "precision_at_10": sub_pop_val_metrics[f"precision_at_{top_k}"],
            "recall_at_10": sub_pop_val_metrics[f"recall_at_{top_k}"],
            "ndcg_at_10": sub_pop_val_metrics[f"ndcg_at_{top_k}"],
            "hit_rate_at_10": sub_pop_val_metrics["hit_rate_at_k"],
        },
        "truncated_svd_k_selection": {
            "selection_metric": "macro NDCG@10 on inner validation warm-start relevance",
            "tie_break_rule": "smaller k preferred on exact NDCG@10 tie (parsimony)",
            "candidate_ks": [int(x) for x in candidate_ks],
            "selected_k": selected_k,
            "selected_k_metrics": best_k_entry,
            "k_grid_results": k_grid_results,
        },
        "social_fusion_alpha_selection": alpha_selection,
    }

    final_test_payload = {
        "phase": "Phase 9B — LFM-1b Final Outer-Test Evaluation",
        "dataset": "LFM-1b (Cultural LFM-1b Zenodo 3477842 + Last.fm Social Connections Zenodo 5585638)",
        "hyperparameters_locked_before_outer_test": True,
        "selected_k": selected_k,
        "selected_alpha": selected_alpha,
        "evaluation_protocol": {
            "k_cutoff": top_k,
            "active_users_total": n_users,
            "primary_eval_users_count": len(outer_eval_users),
            "users_with_0_warm_test_items_excluded": int(n_users - len(outer_eval_users)),
            "outer_train_interactions": int(len(outer_train_df)),
            "outer_train_candidate_artists": n_outer_artists,
            "outer_test_interactions_total": int(len(outer_test_df)),
            "outer_test_interactions_warm": int(warm_outer_test_df.shape[0]),
            "outer_test_interactions_warm_pct": round(
                100.0 * warm_outer_test_df.shape[0] / len(outer_test_df), 4
            ),
            "outer_test_interactions_cold": int(len(outer_test_df) - warm_outer_test_df.shape[0]),
            "outer_test_interactions_cold_pct": round(
                100.0 * (len(outer_test_df) - warm_outer_test_df.shape[0]) / len(outer_test_df), 4
            ),
            "distinct_outer_test_artists_total": int(len(warm_cold_outer_df)),
            "distinct_outer_test_artists_warm": int(warm_cold_outer_df["is_warm_item"].sum()),
            "distinct_outer_test_artists_cold": int((~warm_cold_outer_df["is_warm_item"]).sum()),
            "mean_warm_test_artists_per_eval_user": round(
                float(pop_metrics["mean_relevant_items"]), 4
            ),
            "median_warm_test_artists_per_eval_user": float(pop_metrics["median_relevant_items"]),
            "theoretical_max_precision_at_10_warm": float(
                pop_metrics["theoretical_max_precision_at_k"]
            ),
            "identical_eval_users_and_candidates_across_all_3_methods": True,
            "cold_start_items_included_in_primary_metrics": False,
        },
        "methods": {
            "method_1_popularity": m1_block,
            "method_2_matrix_factorization": m2_block,
            "method_3_socially_enhanced_mf": m3_block,
        },
        "pairwise_macro_differences": {
            "mf_vs_popularity": _pairwise_macro_delta(m2_block, m1_block),
            "social_mf_vs_mf": _pairwise_macro_delta(m3_block, m2_block),
            "social_mf_vs_popularity": _pairwise_macro_delta(m3_block, m1_block),
        },
    }

    persisted_model_info: Optional[Dict[str, Any]] = None
    output_checksums: Dict[str, Dict[str, Any]] = {}

    if save_outputs:
        t_save0 = time.perf_counter()
        results_dir = Path(results_dir)
        results_dir.mkdir(parents=True, exist_ok=True)
        persisted_model_info = final_mf_model.save_factors(
            models_dir, prefix=f"lfm1b_outer_train_svd_k{selected_k}"
        )

        # Write core output files first so we can measure exact disk usage and SHA-256 checksums
        val_path = results_dir / "lfm1b_validation_results.json"
        test_path = results_dir / "lfm1b_final_test_results.json"
        user_csv_path = results_dir / "lfm1b_user_level_metrics.csv"
        stat_path = results_dir / "lfm1b_statistical_analysis.json"
        sub_path = results_dir / "lfm1b_social_subgroup_results.json"

        val_path.write_text(json.dumps(validation_payload, indent=2, ensure_ascii=False), encoding="utf-8")
        test_path.write_text(json.dumps(final_test_payload, indent=2, ensure_ascii=False), encoding="utf-8")
        user_level_df.to_csv(user_csv_path, index=False, encoding="utf-8")
        stat_path.write_text(json.dumps(stat_analysis, indent=2, ensure_ascii=False), encoding="utf-8")
        sub_path.write_text(json.dumps(subgroup_results, indent=2, ensure_ascii=False), encoding="utf-8")
        timings["save_outputs_s"] = round(time.perf_counter() - t_save0, 4)

    total_wall_s = round(time.perf_counter() - t_total0, 4)
    final_mem = get_process_memory_mb()
    peak_os_rss_mb = max(peak_os_rss_mb, final_mem["os_peak_rss_mb"])
    peak_py_traced_mb = final_mem["python_traced_peak_mb"]

    if not was_tracing:
        tracemalloc.stop()

    results_disk_bytes = 0
    if save_outputs:
        for p in sorted(Path(results_dir).glob("*")):
            if p.is_file():
                results_disk_bytes += int(p.stat().st_size)

    model_disk_bytes = (
        int(persisted_model_info["factors_npz_size_bytes"]) if persisted_model_info else 0
    )

    resource_payload = {
        "phase": "Phase 9 — LFM-1b Resource Usage Summary",
        "full_dense_user_artist_matrix_materialized": False,
        "avoided_full_dense_outer_matrix_mb": round(
            (n_users * n_outer_artists * 8) / (1024.0 * 1024.0), 2
        ),
        "score_batch_size_users": int(batch_size),
        "single_batch_float64_buffer_mb": round(
            (min(batch_size, n_users) * n_outer_artists * 8) / (1024.0 * 1024.0), 2
        ),
        "total_wall_elapsed_seconds": total_wall_s,
        "timings_breakdown_seconds": timings,
        "peak_os_working_set_rss_mb": round(peak_os_rss_mb, 2),
        "peak_python_tracemalloc_mb": round(peak_py_traced_mb, 2),
        "generated_results_dir_bytes": results_disk_bytes,
        "generated_results_dir_mb": round(results_disk_bytes / (1024.0 * 1024.0), 3),
        "persisted_outer_svd_model_npz_bytes": model_disk_bytes,
        "persisted_outer_svd_model_npz_mb": round(model_disk_bytes / (1024.0 * 1024.0), 3),
    }

    if save_outputs:
        res_path = Path(results_dir) / "lfm1b_resource_usage.json"
        res_path.write_text(json.dumps(resource_payload, indent=2, ensure_ascii=False), encoding="utf-8")

        for fn in (
            "lfm1b_validation_results.json",
            "lfm1b_final_test_results.json",
            "lfm1b_user_level_metrics.csv",
            "lfm1b_statistical_analysis.json",
            "lfm1b_social_subgroup_results.json",
            "lfm1b_resource_usage.json",
        ):
            fp = Path(results_dir) / fn
            output_checksums[fn] = {
                "size_bytes": int(fp.stat().st_size),
                "sha256": sha256_file(fp),
            }

    metadata_payload = {
        "phase": "Phase 9 — LFM-1b Recommendation Experiments Metadata",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dataset": "LFM-1b (Cultural LFM-1b Zenodo 3477842 + Last.fm Social Connections Zenodo 5585638)",
        "artist_names_available": False,
        "random_seeds": {
            "phase08_outer_split_base_seed": 42,
            "phase08_inner_val_split_base_seed": 100_000_042,
            "truncated_svd_random_state": SVD_RANDOM_STATE,
            "paired_bootstrap_random_seed": BOOTSTRAP_RANDOM_SEED,
            "paired_bootstrap_resamples": int(n_bootstrap),
        },
        "environment": {
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "processor": platform.processor(),
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
            "pandas_version": pd.__version__,
            "scikit_learn_version": sklearn.__version__,
        },
        "model_configurations_and_selected_hyperparameters": {
            "top_k": int(top_k),
            "score_batch_size": int(batch_size),
            "candidate_ks_evaluated": [int(x) for x in candidate_ks],
            "selected_k": selected_k,
            "svd_algorithm": SVD_ALGORITHM,
            "svd_n_iter": int(SVD_N_ITER),
            "candidate_alphas_evaluated": [float(a) for a in candidate_alphas],
            "selected_alpha": selected_alpha,
            "social_fusion_type": "post_processing_candidate_score_fusion_on_frozen_mf_model",
        },
        "leakage_and_consistency_audit": {
            "phase08_summary_parity_verified": art["summary_parity_verified"],
            "outer_test_accessed_during_validation": False,
            "alpha_1_0_matches_raw_subtrain_mf_on_validation": alpha_selection[
                "alpha_1_0_exact_rec_match_with_subtrain_mf"
            ],
            "no_usable_social_signal_exact_mf_fallback_verified": fallback_exact_match,
            "identical_eval_users_across_methods": True,
            "identical_candidate_universe_across_methods": True,
            "training_seen_artists_excluded_verified": True,
            "cold_start_excluded_from_primary_metrics": True,
            "full_dense_score_matrix_materialized": False,
        },
        "persisted_outer_mf_model": persisted_model_info,
        "input_artifact_sha256_checksums": art["input_checksums"],
        "output_artifact_sha256_checksums": output_checksums,
    }

    if save_outputs:
        meta_out_path = Path(results_dir) / "lfm1b_experiment_metadata.json"
        meta_out_path.write_text(
            json.dumps(metadata_payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    return {
        "validation_results": validation_payload,
        "final_test_results": final_test_payload,
        "user_level_metrics_df": user_level_df,
        "statistical_analysis": stat_analysis,
        "social_subgroup_results": subgroup_results,
        "resource_usage": resource_payload,
        "experiment_metadata": metadata_payload,
    }
