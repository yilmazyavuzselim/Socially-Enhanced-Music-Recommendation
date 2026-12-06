"""Phase 4: Matrix Factorization Recommender using scikit-learn TruncatedSVD (Method 2).

Strictly implements the finalized Phase 2 Technical Plan (v2.0):
  - Fits candidate TruncatedSVD(n_components=k, random_state=42) models for
    k in {16, 32, 50, 64, 100} on INNER SUBTRAIN ONLY (subtrain_matrix_log1p.npz)
    and selects k* by macro NDCG@10 on INNER VALIDATION ONLY (in_val_eval == True,
    warm subtrain items; smaller k breaks ties per parsimony rule).
  - Never accesses outer_test during hyperparameter selection.
  - Refits the final TruncatedSVD(n_components=k*, random_state=42) model once on
    COMPLETE OUTER TRAIN ONLY (outer_train_matrix_log1p.npz, 1,877 x 15,304).
  - Reconstructs per-user scores in memory-bounded batches (batch_size=256, ~30.6 MB
    peak float64 buffer rather than densifying the full 219.1 MB matrix at once):
        MFScore(u, i) = (U_k * Sigma_k)[u, :] @ V_k^T[:, i]
    masks outer-train seen items with -inf, and produces deterministic Top-10
    recommendations within I_train breaking ties by ascending artist_idx.
  - Evaluates on the exact 1,875 primary evaluation users using the shared Phase 3
    evaluation module (src/evaluation.py) without duplicating metric logic.
  - Persists a portable, version-safe Phase 5 reuse artifact bundle (.npz + JSON
    metadata + optional .joblib) and exposes TrainedTruncatedSVDModel so Phase 5
    can retrieve exact raw and C2-normalized MF scores over I_train without retraining.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Collection, Dict, FrozenSet, Iterator, List, Mapping, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy import sparse
from sklearn.decomposition import TruncatedSVD

from src.config import DATA_PROCESSED_DIR, REPORTS_DIR
from src.evaluation import (
    evaluate_by_c3_subgroups,
    evaluate_recommendations,
    evaluate_secondary_unfiltered_test,
)

CANDIDATE_LATENT_DIMS: Tuple[int, ...] = (16, 32, 50, 64, 100)
SVD_RANDOM_STATE: int = 42
SVD_ALGORITHM: str = "randomized"
SVD_N_ITER: int = 5
TOP_K: int = 10
DEFAULT_SCORE_BATCH_SIZE: int = 256

PHASE04_REPORT_DIR: Path = REPORTS_DIR / "phase_04_matrix_factorization"
PHASE04_DEFAULT_OUTPUT_DIR: Path = DATA_PROCESSED_DIR / "phase_04_matrix_factorization"
PHASE03_SUMMARY_REPORT_PATH: Path = (
    REPORTS_DIR / "phase_03_popularity" / "Phase_03_Implementation_Summary.json"
)

REQUIRED_VALIDATION_ARTIFACTS: Tuple[str, ...] = (
    "subtrain_matrix_log1p.npz",
    "subtrain_interactions.csv",
    "val_interactions.csv",
    "artist_id_mapping_subtrain.csv",
    "user_id_mapping.csv",
    "id_mappings.json",
    "phase02_metadata.json",
)

REQUIRED_OUTER_ARTIFACTS: Tuple[str, ...] = (
    "outer_train_matrix_log1p.npz",
    "outer_train_interactions.csv",
    "outer_test_interactions.csv",
    "artist_id_mapping_outer_train.csv",
    "warm_cold_artists_outer_test.csv",
    "user_id_mapping.csv",
    "id_mappings.json",
    "phase02_metadata.json",
)

MODEL_FACTORS_FILENAME: str = "outer_train_svd_factors.npz"
MODEL_METADATA_FILENAME: str = "outer_train_svd_model_metadata.json"
MODEL_JOBLIB_FILENAME: str = "outer_train_truncated_svd_sklearn.joblib"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _normalize_user_mapping_booleans(user_mapping_df: pd.DataFrame) -> pd.DataFrame:
    df = user_mapping_df.copy()
    for bool_col in (
        "has_usable_outer_social_signal",
        "has_usable_subtrain_social_signal",
        "in_outer_eval",
        "in_val_eval",
    ):
        if df[bool_col].dtype != bool:
            df[bool_col] = df[bool_col].astype(str).str.lower() == "true"
    return df


def verify_sparse_log1p_matrix_equivalence(
    matrix: sparse.spmatrix,
    interactions_df: pd.DataFrame,
    *,
    user_col: str = "user_idx",
    artist_col: str = "artist_idx",
    n_users_expected: int,
    n_artists_expected: int,
) -> Dict[str, Any]:
    """Verify CSR matrix dimensions, sparsity, and exact log1p(play_count) entries."""
    if not sparse.isspmatrix_csr(matrix):
        raise TypeError(f"Expected scipy.sparse.csr_matrix, got {type(matrix)}")
    if matrix.shape != (n_users_expected, n_artists_expected):
        raise ValueError(
            f"Unexpected matrix shape {matrix.shape}; expected {(n_users_expected, n_artists_expected)}."
        )
    if (interactions_df["weight"] <= 0).any():
        raise ValueError("Non-positive raw play_count detected in interactions DataFrame.")
    if int(interactions_df.duplicated(subset=[user_col, artist_col]).sum()) != 0:
        raise ValueError(f"Duplicate ({user_col}, {artist_col}) rows detected.")

    exact_log1p = np.log1p(interactions_df["weight"].to_numpy(dtype=np.float64))
    if "log1p_weight" in interactions_df.columns:
        np.testing.assert_allclose(
            interactions_df["log1p_weight"].to_numpy(dtype=np.float64),
            exact_log1p,
            rtol=1e-12,
            atol=1e-12,
        )

    rebuilt = sparse.csr_matrix(
        (
            exact_log1p,
            (
                interactions_df[user_col].to_numpy(dtype=np.int64),
                interactions_df[artist_col].to_numpy(dtype=np.int64),
            ),
        ),
        shape=(n_users_expected, n_artists_expected),
        dtype=np.float64,
    )
    rebuilt.sum_duplicates()
    rebuilt.sort_indices()

    if matrix.nnz != len(interactions_df) or rebuilt.nnz != len(interactions_df):
        raise ValueError(
            f"CSR nnz ({matrix.nnz}) != interaction count ({len(interactions_df)})."
        )

    diff = matrix.astype(np.float64) - rebuilt
    max_abs_diff = float(np.abs(diff.data).max()) if diff.nnz > 0 else 0.0
    if max_abs_diff > 1e-12:
        raise ValueError(
            f"CSR interaction values deviate from exact log1p(play_count): max_abs_diff={max_abs_diff}"
        )

    csr_bytes = int(
        matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes
    )
    dense_float64_bytes = int(n_users_expected * n_artists_expected * 8)

    return {
        "shape": [int(n_users_expected), int(n_artists_expected)],
        "nnz": int(matrix.nnz),
        "dtype": str(matrix.dtype),
        "density_pct": round(
            100.0 * matrix.nnz / (n_users_expected * n_artists_expected), 4
        ),
        "sparsity_pct": round(
            100.0 * (1.0 - matrix.nnz / (n_users_expected * n_artists_expected)), 4
        ),
        "csr_memory_kb": round(csr_bytes / 1024.0, 2),
        "equivalent_dense_float64_mb": round(dense_float64_bytes / (1024.0 * 1024.0), 2),
        "max_abs_diff_vs_exact_log1p": max_abs_diff,
        "exact_log1p_verified": True,
    }


def load_phase02_validation_artifacts(
    artifacts_dir: Path = DATA_PROCESSED_DIR,
) -> Dict[str, Any]:
    """Load ONLY inner validation split artifacts (subtrain & val).

    Structurally isolated from outer_test_interactions.csv and outer_train_matrix_log1p.npz
    so outer test data can never enter hyperparameter selection.
    """
    artifacts_dir = Path(artifacts_dir)
    for fname in REQUIRED_VALIDATION_ARTIFACTS:
        fpath = artifacts_dir / fname
        if not fpath.exists() or fpath.stat().st_size == 0:
            raise FileNotFoundError(
                f"Required Phase 2 validation artifact missing or empty: {fpath}"
            )

    subtrain_matrix = sparse.load_npz(artifacts_dir / "subtrain_matrix_log1p.npz").tocsr()
    subtrain_df = pd.read_csv(
        artifacts_dir / "subtrain_interactions.csv",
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
        artifacts_dir / "val_interactions.csv",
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
    artist_mapping_subtrain_df = pd.read_csv(
        artifacts_dir / "artist_id_mapping_subtrain.csv",
        keep_default_na=False,
        dtype={
            "subtrain_artist_idx": "int64",
            "original_artistID": "int64",
            "artist_name": "str",
            "subtrain_unique_listeners": "int64",
        },
    )
    user_mapping_df = _normalize_user_mapping_booleans(
        pd.read_csv(artifacts_dir / "user_id_mapping.csv", keep_default_na=False)
    )
    id_mappings = json.loads(
        (artifacts_dir / "id_mappings.json").read_text(encoding="utf-8")
    )
    phase02_metadata = json.loads(
        (artifacts_dir / "phase02_metadata.json").read_text(encoding="utf-8")
    )

    n_users = int(id_mappings["num_active_users"])
    n_sub_artists = int(id_mappings["num_subtrain_artists"])
    matrix_check = verify_sparse_log1p_matrix_equivalence(
        subtrain_matrix,
        subtrain_df,
        user_col="user_idx",
        artist_col="subtrain_artist_idx",
        n_users_expected=n_users,
        n_artists_expected=n_sub_artists,
    )

    # Verify zero overlap between subtrain and val
    sub_pairs = set(
        zip(
            subtrain_df["original_userID"].to_numpy(),
            subtrain_df["original_artistID"].to_numpy(),
        )
    )
    val_pairs = set(
        zip(
            val_df["original_userID"].to_numpy(),
            val_df["original_artistID"].to_numpy(),
        )
    )
    if len(sub_pairs & val_pairs) != 0:
        raise AssertionError("Leakage detected: subtrain and val share interactions!")

    warm_val = val_df[val_df["is_warm_subtrain"]]
    cold_val = val_df[~val_df["is_warm_subtrain"]]
    if not (
        (warm_val["subtrain_artist_idx"] >= 0).all()
        and (warm_val["subtrain_artist_idx"] < n_sub_artists).all()
    ):
        raise ValueError("Invalid subtrain_artist_idx in warm validation interactions.")
    if not (cold_val["subtrain_artist_idx"] == -1).all():
        raise ValueError("Expected subtrain_artist_idx == -1 for cold-start val rows.")

    return {
        "artifacts_dir": str(artifacts_dir),
        "consumed_validation_files": list(REQUIRED_VALIDATION_ARTIFACTS),
        "outer_test_accessed": False,
        "subtrain_matrix": subtrain_matrix.astype(np.float64),
        "subtrain_df": subtrain_df,
        "val_df": val_df,
        "artist_mapping_subtrain_df": artist_mapping_subtrain_df,
        "user_mapping_df": user_mapping_df,
        "id_mappings": id_mappings,
        "phase02_metadata": phase02_metadata,
        "subtrain_matrix_verification": matrix_check,
    }


def load_phase02_outer_artifacts(
    artifacts_dir: Path = DATA_PROCESSED_DIR,
) -> Dict[str, Any]:
    """Load outer train/test artifacts for final refit (after k* selection) and final evaluation."""
    artifacts_dir = Path(artifacts_dir)
    for fname in REQUIRED_OUTER_ARTIFACTS:
        fpath = artifacts_dir / fname
        if not fpath.exists() or fpath.stat().st_size == 0:
            raise FileNotFoundError(
                f"Required Phase 2 outer artifact missing or empty: {fpath}"
            )

    outer_train_matrix = sparse.load_npz(
        artifacts_dir / "outer_train_matrix_log1p.npz"
    ).tocsr()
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
    artist_mapping_outer_df = pd.read_csv(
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
    user_mapping_df = _normalize_user_mapping_booleans(
        pd.read_csv(artifacts_dir / "user_id_mapping.csv", keep_default_na=False)
    )
    id_mappings = json.loads(
        (artifacts_dir / "id_mappings.json").read_text(encoding="utf-8")
    )
    phase02_metadata = json.loads(
        (artifacts_dir / "phase02_metadata.json").read_text(encoding="utf-8")
    )

    n_users = int(id_mappings["num_active_users"])
    n_outer_artists = int(id_mappings["num_outer_train_artists"])
    matrix_check = verify_sparse_log1p_matrix_equivalence(
        outer_train_matrix,
        outer_train_df,
        user_col="user_idx",
        artist_col="artist_idx",
        n_users_expected=n_users,
        n_artists_expected=n_outer_artists,
    )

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
        raise AssertionError("Split leakage detected between outer_train and outer_test!")

    return {
        "artifacts_dir": str(artifacts_dir),
        "consumed_outer_files": list(REQUIRED_OUTER_ARTIFACTS),
        "outer_train_matrix": outer_train_matrix.astype(np.float64),
        "outer_train_df": outer_train_df,
        "outer_test_df": outer_test_df,
        "artist_mapping_outer_df": artist_mapping_outer_df,
        "warm_cold_outer_df": warm_cold_outer_df,
        "user_mapping_df": user_mapping_df,
        "id_mappings": id_mappings,
        "phase02_metadata": phase02_metadata,
        "outer_train_matrix_verification": matrix_check,
    }


def validate_latent_dimension(k: int, matrix_shape: Tuple[int, int]) -> Tuple[bool, str]:
    """Validate 1 <= k < min(n_users, n_items) explicitly without silent omission."""
    n_users, n_items = int(matrix_shape[0]), int(matrix_shape[1])
    min_dim = min(n_users, n_items)
    if not isinstance(k, (int, np.integer)) or isinstance(k, bool):
        return False, f"Candidate k={k!r} is not an integer."
    k_int = int(k)
    if k_int < 1:
        return False, f"Candidate k={k_int} must be >= 1."
    if k_int >= min_dim:
        return (
            False,
            f"Candidate k={k_int} is invalid for matrix shape {matrix_shape}: "
            f"TruncatedSVD requires 1 <= k < min(n_users, n_items) = {min_dim}.",
        )
    return True, "valid"


@dataclass(frozen=True)
class TrainedTruncatedSVDModel:
    """Reusable fitted TruncatedSVD Matrix Factorization model for Phase 4 and Phase 5.

    Mathematical Score Definition:
        Given sparse log1p interaction matrix R in R^{|U| x |I|},
        TruncatedSVD learns rank-k approximation R ~= U_k * Sigma_k * V_k^T.
        - ``user_factors``    = P = U_k * Sigma_k = R * V_k  in R^{|U| x k}  (float64)
        - ``item_components`` = Q^T = V_k^T                  in R^{k x |I|}  (float64)
        - ``MFScore(u, i)``   = P[u, :] @ Q^T[:, i]          in R            (float64)

    Phase 5 Reuse Guarantee:
        Phase 5 loads this persisted artifact via ``TrainedTruncatedSVDModel.load(model_dir)``
        and calls ``predict_user_raw_scores``, ``predict_raw_scores_for_users``,
        ``iter_batched_raw_scores``, or ``compute_candidate_normalized_scores_for_user``
        directly over the complete outer-training artist vocabulary I_train WITHOUT
        retraining or altering fitted parameters.
    """

    n_components: int
    random_state: int
    algorithm: str
    n_iter: int
    user_factors: np.ndarray
    item_components: np.ndarray
    singular_values: np.ndarray
    explained_variance: np.ndarray
    explained_variance_ratio: np.ndarray
    user_id_to_idx: Dict[int, int]
    idx_to_user_id: Dict[int, int]
    artist_id_to_idx: Dict[int, int]
    idx_to_artist_id: Dict[int, int]
    train_seen_artists_by_user: Dict[int, FrozenSet[int]]
    metadata: Dict[str, Any]

    @property
    def n_users(self) -> int:
        return int(self.user_factors.shape[0])

    @property
    def n_items(self) -> int:
        return int(self.item_components.shape[1])

    @property
    def explained_variance_ratio_sum(self) -> float:
        return float(np.sum(self.explained_variance_ratio))

    def predict_user_raw_scores(self, user_idx: int) -> np.ndarray:
        """Return 1-D float64 raw MF score vector over all n_items for a single user."""
        u = int(user_idx)
        if u < 0 or u >= self.n_users:
            raise IndexError(f"user_idx={u} out of bounds [0, {self.n_users}).")
        scores = np.asarray(self.user_factors[u] @ self.item_components, dtype=np.float64)
        if not np.isfinite(scores).all():
            raise FloatingPointError(f"Non-finite MF scores produced for user_idx={u}.")
        return scores

    def predict_raw_scores_for_users(
        self,
        user_indices: Sequence[int] | None = None,
    ) -> np.ndarray:
        """Return 2-D float64 raw MF score matrix of shape (len(users), n_items) without retraining."""
        if user_indices is None:
            idx_arr = np.arange(self.n_users, dtype=np.int64)
        else:
            idx_arr = np.asarray([int(u) for u in user_indices], dtype=np.int64)
        if idx_arr.size == 0:
            return np.empty((0, self.n_items), dtype=np.float64)
        if (idx_arr < 0).any() or (idx_arr >= self.n_users).any():
            raise IndexError("Out-of-bounds user_idx in predict_raw_scores_for_users.")
        scores = np.asarray(
            self.user_factors[idx_arr] @ self.item_components, dtype=np.float64
        )
        if not np.isfinite(scores).all():
            raise FloatingPointError("Non-finite MF scores produced in batch prediction.")
        return scores

    def iter_batched_raw_scores(
        self,
        user_indices: Sequence[int] | None = None,
        batch_size: int = DEFAULT_SCORE_BATCH_SIZE,
    ) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        """Yield (batch_user_indices, batch_raw_scores) without densifying all users at once."""
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}.")
        if user_indices is None:
            all_idx = np.arange(self.n_users, dtype=np.int64)
        else:
            all_idx = np.asarray([int(u) for u in user_indices], dtype=np.int64)
        if (all_idx < 0).any() or (all_idx >= self.n_users).any():
            raise IndexError("Out-of-bounds user_idx in iter_batched_raw_scores.")

        for start in range(0, len(all_idx), batch_size):
            batch_u = all_idx[start : start + batch_size]
            batch_scores = np.asarray(
                self.user_factors[batch_u] @ self.item_components, dtype=np.float64
            )
            if not np.isfinite(batch_scores).all():
                raise FloatingPointError("Non-finite MF scores in batched iteration.")
            yield batch_u, batch_scores

    def compute_candidate_normalized_scores_for_user(
        self,
        user_idx: int,
        exclude_artist_indices: Collection[int] | None = None,
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        """Compute safe Min-Max normalized MF scores on unseen candidates C_u (Decision K5/C2).

        Excluded (training-seen) items receive -inf; unseen candidates receive values in [0, 1]
        (or constant 0.5 if s_max == s_min so zero-range division never occurs).
        Purely MF-only helper prepared for Phase 5 reuse (no social scoring).
        """
        raw = self.predict_user_raw_scores(user_idx)
        seen = (
            self.train_seen_artists_by_user.get(int(user_idx), frozenset())
            if exclude_artist_indices is None
            else frozenset(int(a) for a in exclude_artist_indices)
        )
        candidate_mask = np.ones(self.n_items, dtype=bool)
        if seen:
            seen_arr = np.fromiter(seen, dtype=np.int64)
            candidate_mask[seen_arr] = False

        norm_scores = np.full(self.n_items, -np.inf, dtype=np.float64)
        if not candidate_mask.any():
            return norm_scores, {"s_min": float("nan"), "s_max": float("nan"), "zero_range_fallback": False}

        cand_vals = raw[candidate_mask]
        s_min = float(np.min(cand_vals))
        s_max = float(np.max(cand_vals))
        if s_max > s_min:
            norm_scores[candidate_mask] = (cand_vals - s_min) / (s_max - s_min)
            zero_range = False
        else:
            norm_scores[candidate_mask] = 0.5
            zero_range = True

        return norm_scores, {
            "s_min": s_min,
            "s_max": s_max,
            "zero_range_fallback": zero_range,
        }

    def recommend_top_k(
        self,
        user_indices: Sequence[int],
        k: int = TOP_K,
        batch_size: int = DEFAULT_SCORE_BATCH_SIZE,
    ) -> Dict[int, List[int]]:
        """Generate deterministic Top-K unseen artist recommendations per user.

        Ranking rule:
          1. Mask user's training-seen artists (Train_u) with -inf.
          2. Sort remaining candidates in I_train by descending raw MFScore(u, i).
          3. Break exact score ties by ascending artist_idx.
        """
        if k <= 0:
            raise ValueError(f"k must be a positive integer, got {k}.")

        ordered_users = sorted(int(u) for u in user_indices)
        artist_idx_grid = np.arange(self.n_items, dtype=np.int64)
        recommendations: Dict[int, List[int]] = {}

        for batch_u, batch_scores in self.iter_batched_raw_scores(
            ordered_users, batch_size=batch_size
        ):
            for row_pos, uidx in enumerate(batch_u.tolist()):
                scores_u = batch_scores[row_pos].copy()
                seen = self.train_seen_artists_by_user.get(uidx, frozenset())
                if seen:
                    seen_arr = np.fromiter(seen, dtype=np.int64)
                    scores_u[seen_arr] = -np.inf

                n_eligible = int(np.sum(np.isfinite(scores_u)))
                take_n = min(int(k), n_eligible)
                if take_n == 0:
                    recommendations[uidx] = []
                    continue

                # np.lexsort sorts by last key primary (-scores_u asc == scores_u desc),
                # then earlier key secondary (artist_idx_grid asc).
                order = np.lexsort((artist_idx_grid, -scores_u))
                chosen = [int(a) for a in order[:take_n].tolist() if np.isfinite(scores_u[a])]
                recommendations[uidx] = chosen

        return recommendations

    def save(
        self,
        model_dir: Path,
        sklearn_estimator: TruncatedSVD | None = None,
    ) -> Dict[str, Any]:
        """Persist portable float64 latent factors (.npz), metadata (.json), and optional .joblib."""
        model_dir = Path(model_dir)
        model_dir.mkdir(parents=True, exist_ok=True)

        npz_path = model_dir / MODEL_FACTORS_FILENAME
        np.savez_compressed(
            npz_path,
            user_factors=self.user_factors.astype(np.float64),
            item_components=self.item_components.astype(np.float64),
            singular_values=self.singular_values.astype(np.float64),
            explained_variance=self.explained_variance.astype(np.float64),
            explained_variance_ratio=self.explained_variance_ratio.astype(np.float64),
        )
        npz_sha256 = _sha256_file(npz_path)

        saved_files = [MODEL_FACTORS_FILENAME, MODEL_METADATA_FILENAME]
        joblib_sha256 = None
        if sklearn_estimator is not None:
            joblib_path = model_dir / MODEL_JOBLIB_FILENAME
            joblib.dump(sklearn_estimator, joblib_path, compress=3)
            joblib_sha256 = _sha256_file(joblib_path)
            saved_files.append(MODEL_JOBLIB_FILENAME)

        payload = {
            "format_version": "1.0",
            "model_type": "sklearn.decomposition.TruncatedSVD",
            "n_components": int(self.n_components),
            "random_state": int(self.random_state),
            "algorithm": self.algorithm,
            "n_iter": int(self.n_iter),
            "n_users": self.n_users,
            "n_items": self.n_items,
            "explained_variance_ratio_sum": round(self.explained_variance_ratio_sum, 6),
            "factors_npz_filename": MODEL_FACTORS_FILENAME,
            "factors_npz_sha256": npz_sha256,
            "sklearn_joblib_filename": MODEL_JOBLIB_FILENAME if joblib_sha256 else None,
            "sklearn_joblib_sha256": joblib_sha256,
            "metadata": self.metadata,
            "user_id_to_idx": {str(k): int(v) for k, v in self.user_id_to_idx.items()},
            "idx_to_user_id": {str(k): int(v) for k, v in self.idx_to_user_id.items()},
            "artist_id_to_idx": {str(k): int(v) for k, v in self.artist_id_to_idx.items()},
            "idx_to_artist_id": {str(k): int(v) for k, v in self.idx_to_artist_id.items()},
            "train_seen_artists_by_user": {
                str(u): sorted(int(a) for a in seen)
                for u, seen in sorted(self.train_seen_artists_by_user.items())
            },
        }
        meta_path = model_dir / MODEL_METADATA_FILENAME
        meta_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        return {
            "model_dir": str(model_dir),
            "saved_model_files": saved_files,
            "factors_npz_sha256": npz_sha256,
            "factors_npz_size_kb": round(npz_path.stat().st_size / 1024.0, 2),
            "metadata_json_size_kb": round(meta_path.stat().st_size / 1024.0, 2),
            "sklearn_joblib_size_kb": (
                round((model_dir / MODEL_JOBLIB_FILENAME).stat().st_size / 1024.0, 2)
                if joblib_sha256
                else None
            ),
        }

    @classmethod
    def load(cls, model_dir: Path) -> "TrainedTruncatedSVDModel":
        """Reload persisted TruncatedSVD factors and mappings without retraining (for Phase 5)."""
        model_dir = Path(model_dir)
        meta_path = model_dir / MODEL_METADATA_FILENAME
        npz_path = model_dir / MODEL_FACTORS_FILENAME
        if not meta_path.exists() or not npz_path.exists():
            raise FileNotFoundError(
                f"Persisted Phase 4 model files not found in {model_dir}."
            )

        payload = json.loads(meta_path.read_text(encoding="utf-8"))
        actual_sha = _sha256_file(npz_path)
        if actual_sha != payload["factors_npz_sha256"]:
            raise ValueError(
                f"SHA-256 mismatch when loading {npz_path}: expected "
                f"{payload['factors_npz_sha256']}, got {actual_sha}."
            )

        with np.load(npz_path, allow_pickle=False) as data:
            user_factors = np.asarray(data["user_factors"], dtype=np.float64)
            item_components = np.asarray(data["item_components"], dtype=np.float64)
            singular_values = np.asarray(data["singular_values"], dtype=np.float64)
            explained_variance = np.asarray(data["explained_variance"], dtype=np.float64)
            explained_variance_ratio = np.asarray(
                data["explained_variance_ratio"], dtype=np.float64
            )

        k = int(payload["n_components"])
        n_u = int(payload["n_users"])
        n_i = int(payload["n_items"])
        if user_factors.shape != (n_u, k) or item_components.shape != (k, n_i):
            raise ValueError("Persisted factor shapes do not match model metadata.")
        if not (np.isfinite(user_factors).all() and np.isfinite(item_components).all()):
            raise ValueError("Persisted factor arrays contain non-finite values.")

        return cls(
            n_components=k,
            random_state=int(payload["random_state"]),
            algorithm=str(payload["algorithm"]),
            n_iter=int(payload["n_iter"]),
            user_factors=user_factors,
            item_components=item_components,
            singular_values=singular_values,
            explained_variance=explained_variance,
            explained_variance_ratio=explained_variance_ratio,
            user_id_to_idx={int(uk): int(uv) for uk, uv in payload["user_id_to_idx"].items()},
            idx_to_user_id={int(uk): int(uv) for uk, uv in payload["idx_to_user_id"].items()},
            artist_id_to_idx={int(ak): int(av) for ak, av in payload["artist_id_to_idx"].items()},
            idx_to_artist_id={int(ak): int(av) for ak, av in payload["idx_to_artist_id"].items()},
            train_seen_artists_by_user={
                int(u): frozenset(int(a) for a in alist)
                for u, alist in payload["train_seen_artists_by_user"].items()
            },
            metadata=dict(payload["metadata"]),
        )


def load_phase04_mf_model(model_dir: Path) -> TrainedTruncatedSVDModel:
    """Public convenience loader for Phase 5 Socially Enhanced Matrix Factorization."""
    return TrainedTruncatedSVDModel.load(model_dir)


def rank_candidates_from_score_vector(
    scores_1d: np.ndarray,
    seen_artist_indices: Collection[int] = (),
    k: int = TOP_K,
) -> List[int]:
    """Deterministic Top-K selection from a 1-D score vector (tie-break: ascending artist_idx)."""
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}.")
    arr = np.asarray(scores_1d, dtype=np.float64).copy()
    if arr.ndim != 1:
        raise ValueError(f"Expected 1-D score array, got shape {arr.shape}.")
    if not np.isfinite(arr).all():
        raise ValueError("Input raw score vector contains non-finite values before masking.")

    if seen_artist_indices:
        seen_idx = np.fromiter((int(x) for x in seen_artist_indices), dtype=np.int64)
        arr[seen_idx] = -np.inf

    n_eligible = int(np.sum(np.isfinite(arr)))
    take_n = min(int(k), n_eligible)
    if take_n == 0:
        return []
    artist_idx_grid = np.arange(arr.shape[0], dtype=np.int64)
    order = np.lexsort((artist_idx_grid, -arr))
    return [int(a) for a in order[:take_n].tolist() if np.isfinite(arr[a])]


def fit_truncated_svd_model(
    interaction_matrix: sparse.csr_matrix,
    interactions_df: pd.DataFrame,
    *,
    k: int,
    user_id_to_idx: Mapping[int, int],
    artist_id_to_idx: Mapping[int, int],
    artist_col: str = "artist_idx",
    split_label: str = "outer_train",
    random_state: int = SVD_RANDOM_STATE,
) -> Tuple[TrainedTruncatedSVDModel, TruncatedSVD, Dict[str, Any]]:
    """Fit TruncatedSVD on a sparse CSR log1p matrix and verify exact mathematical invariants."""
    if not sparse.isspmatrix_csr(interaction_matrix):
        interaction_matrix = interaction_matrix.tocsr()
    interaction_matrix = interaction_matrix.astype(np.float64)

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
    fit_seconds = time.perf_counter() - t0

    item_components = np.asarray(svd.components_, dtype=np.float64)
    singular_values = np.asarray(svd.singular_values_, dtype=np.float64)
    explained_variance = np.asarray(svd.explained_variance_, dtype=np.float64)
    explained_variance_ratio = np.asarray(svd.explained_variance_ratio_, dtype=np.float64)

    if not (
        np.isfinite(user_factors).all()
        and np.isfinite(item_components).all()
        and np.isfinite(singular_values).all()
    ):
        raise FloatingPointError("TruncatedSVD produced non-finite latent factors.")

    # Mathematical verification:
    # 1. R @ V_k matches U_k * Sigma_k (fit_transform output)
    sparse_proj = np.asarray(interaction_matrix @ item_components.T, dtype=np.float64)
    proj_max_diff = float(np.max(np.abs(user_factors - sparse_proj)))
    if proj_max_diff > 1e-8:
        raise AssertionError(
            f"Mathematical discrepancy between fit_transform(R) and R @ V_k: {proj_max_diff}"
        )

    # 2. Sample batch reconstruction matches sklearn svd.inverse_transform(user_factors[:16])
    sample_n = min(16, interaction_matrix.shape[0])
    direct_scores = user_factors[:sample_n] @ item_components
    inv_scores = svd.inverse_transform(user_factors[:sample_n])
    inv_max_diff = float(np.max(np.abs(direct_scores - inv_scores)))
    if inv_max_diff > 1e-10:
        raise AssertionError(
            f"Discrepancy between P @ Q^T and svd.inverse_transform(P): {inv_max_diff}"
        )

    # 3. Verify orthonormal rows of item_components (V_k^T @ V_k == I_k)
    gram = item_components @ item_components.T
    orthonormal_max_diff = float(np.max(np.abs(gram - np.eye(int(k), dtype=np.float64))))
    if orthonormal_max_diff > 1e-9:
        raise AssertionError(
            f"Item component rows are not orthonormal: max_diff={orthonormal_max_diff}"
        )

    seen_by_user: Dict[int, FrozenSet[int]] = (
        interactions_df.groupby("user_idx")[artist_col]
        .apply(lambda s: frozenset(int(x) for x in s.tolist()))
        .to_dict()
    )
    for uidx in range(interaction_matrix.shape[0]):
        seen_by_user.setdefault(uidx, frozenset())

    u_to_i = {int(uk): int(uv) for uk, uv in user_id_to_idx.items()}
    i_to_u = {int(uv): int(uk) for uk, uv in u_to_i.items()}
    a_to_i = {int(ak): int(av) for ak, av in artist_id_to_idx.items()}
    i_to_a = {int(av): int(ak) for ak, av in a_to_i.items()}

    factor_mem_mb = round(
        (user_factors.nbytes + item_components.nbytes) / (1024.0 * 1024.0), 4
    )
    batch_buffer_mb = round(
        (min(DEFAULT_SCORE_BATCH_SIZE, interaction_matrix.shape[0]) * interaction_matrix.shape[1] * 8)
        / (1024.0 * 1024.0),
        4,
    )

    fit_diagnostics = {
        "split_label": split_label,
        "k": int(k),
        "random_state": int(random_state),
        "algorithm": SVD_ALGORITHM,
        "n_iter": SVD_N_ITER,
        "fit_seconds": round(fit_seconds, 4),
        "user_factors_shape": list(user_factors.shape),
        "item_components_shape": list(item_components.shape),
        "explained_variance_ratio_sum": round(float(np.sum(explained_variance_ratio)), 6),
        "top_5_singular_values": [round(float(x), 4) for x in singular_values[:5]],
        "min_singular_value": round(float(singular_values[-1]), 4),
        "max_abs_diff_fit_transform_vs_R_dot_Vk": proj_max_diff,
        "max_abs_diff_P_dot_QT_vs_inverse_transform": inv_max_diff,
        "max_abs_diff_Vt_V_vs_identity": orthonormal_max_diff,
        "latent_factors_memory_mb": factor_mem_mb,
        "score_batch_buffer_mb_at_256_users": batch_buffer_mb,
        "library_versions": {
            "scikit_learn": sklearn.__version__,
            "scipy": scipy.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
    }

    model = TrainedTruncatedSVDModel(
        n_components=int(k),
        random_state=int(random_state),
        algorithm=SVD_ALGORITHM,
        n_iter=SVD_N_ITER,
        user_factors=user_factors,
        item_components=item_components,
        singular_values=singular_values,
        explained_variance=explained_variance,
        explained_variance_ratio=explained_variance_ratio,
        user_id_to_idx=u_to_i,
        idx_to_user_id=i_to_u,
        artist_id_to_idx=a_to_i,
        idx_to_artist_id=i_to_a,
        train_seen_artists_by_user=seen_by_user,
        metadata=fit_diagnostics,
    )
    return model, svd, fit_diagnostics


def select_latent_dimension_on_validation(
    subtrain_matrix: sparse.csr_matrix,
    subtrain_df: pd.DataFrame,
    val_df: pd.DataFrame,
    user_mapping_df: pd.DataFrame,
    id_mappings: Mapping[str, Any],
    *,
    candidate_ks: Sequence[int] = CANDIDATE_LATENT_DIMS,
    top_k: int = TOP_K,
    random_state: int = SVD_RANDOM_STATE,
    batch_size: int = DEFAULT_SCORE_BATCH_SIZE,
) -> Dict[str, Any]:
    """Evaluate every candidate k on INNER SUBTRAIN / INNER VALIDATION ONLY.

    Selection Rule (Approved Decision K3 & Phase 2 Technical Plan §5.2):
      - Fit TruncatedSVD(n_components=k, random_state=42) on subtrain_matrix ONLY.
      - Exclude subtrain-seen artists per user; restrict candidates to I_subtrain.
      - Evaluate macro Precision@10, Recall@10, NDCG@10, Hit Rate@10 on warm validation
        relevance (is_warm_subtrain == True) across in_val_eval == True users (1,872 users;
        5 zero-warm validation users documented separately).
      - Handle any invalid k (not 1 <= k < min(shape)) explicitly without silent omission.
      - Select k* maximizing validation macro NDCG@10; break exact ties (within 1e-12)
        in favor of smaller k (parsimony rule).
    """
    if len(candidate_ks) == 0:
        raise ValueError("candidate_ks cannot be empty.")

    val_eval_users = sorted(
        int(u)
        for u in user_mapping_df[user_mapping_df["in_val_eval"]]["user_idx"].tolist()
    )
    zero_warm_val_users_df = user_mapping_df[~user_mapping_df["in_val_eval"]].sort_values(
        "original_userID"
    )
    zero_warm_val_orig_ids = [
        int(uid) for uid in zero_warm_val_users_df["original_userID"].tolist()
    ]

    warm_val_df = val_df[val_df["is_warm_subtrain"]]
    cold_val_df = val_df[~val_df["is_warm_subtrain"]]
    warm_val_relevant_by_user: Dict[int, set[int]] = (
        warm_val_df.groupby("user_idx")["subtrain_artist_idx"]
        .apply(lambda s: set(int(x) for x in s.tolist()))
        .to_dict()
    )

    # Confirm val_eval_users matches warm_val_df users with >= 1 warm item identically
    assert val_eval_users == sorted(warm_val_relevant_by_user.keys())

    u_to_i = {int(k_u): int(v_u) for k_u, v_u in id_mappings["user_id_to_idx"].items()}
    sub_a_to_i = {
        int(k_a): int(v_a)
        for k_a, v_a in id_mappings["artist_id_to_idx_subtrain"].items()
    }

    candidate_results: List[Dict[str, Any]] = []
    valid_candidates: List[Dict[str, Any]] = []

    for cand_k in candidate_ks:
        is_valid, reason = validate_latent_dimension(cand_k, subtrain_matrix.shape)
        if not is_valid:
            candidate_results.append(
                {
                    "k": int(cand_k) if isinstance(cand_k, (int, np.integer)) else str(cand_k),
                    "is_valid": False,
                    "status": "invalid_dimension",
                    "reason": reason,
                    "val_eval_users": len(val_eval_users),
                    "precision_at_10": None,
                    "recall_at_10": None,
                    "ndcg_at_10": None,
                    "exact_ndcg_at_10": None,
                    "hit_rate_at_10": None,
                    "unique_artists_recommended": None,
                    "explained_variance_ratio_sum": None,
                    "fit_seconds": None,
                    "eval_seconds": None,
                }
            )
            continue

        model_k, _, fit_diag = fit_truncated_svd_model(
            subtrain_matrix,
            subtrain_df,
            k=int(cand_k),
            user_id_to_idx=u_to_i,
            artist_id_to_idx=sub_a_to_i,
            artist_col="subtrain_artist_idx",
            split_label="inner_subtrain",
            random_state=random_state,
        )

        t_eval = time.perf_counter()
        recs_val = model_k.recommend_top_k(
            val_eval_users, k=top_k, batch_size=batch_size
        )
        val_metrics, _ = evaluate_recommendations(
            recommendations_by_user=recs_val,
            relevant_by_user=warm_val_relevant_by_user,
            eval_user_indices=val_eval_users,
            k=top_k,
            allow_empty_relevant=False,
        )
        eval_seconds = time.perf_counter() - t_eval

        prec_key = f"precision_at_{top_k}"
        rec_key = f"recall_at_{top_k}"
        ndcg_key = f"ndcg_at_{top_k}"
        row = {
            "k": int(cand_k),
            "is_valid": True,
            "status": "evaluated",
            "reason": "valid",
            "val_eval_users": int(val_metrics["num_eval_users"]),
            "precision_at_10": val_metrics.get(prec_key, round(val_metrics["exact_precision_at_k"], 6)),
            "recall_at_10": val_metrics.get(rec_key, round(val_metrics["exact_recall_at_k"], 6)),
            "ndcg_at_10": val_metrics.get(ndcg_key, round(val_metrics["exact_ndcg_at_k"], 6)),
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
                * val_metrics["recommendation_slate_stats"]["unique_artists_recommended"]
                / subtrain_matrix.shape[1],
                4,
            ),
            "explained_variance_ratio_sum": fit_diag["explained_variance_ratio_sum"],
            "fit_seconds": fit_diag["fit_seconds"],
            "eval_seconds": round(eval_seconds, 4),
        }
        candidate_results.append(row)
        valid_candidates.append(row)

    if len(valid_candidates) == 0:
        raise ValueError(
            f"No valid candidate k found in {list(candidate_ks)} for subtrain shape {subtrain_matrix.shape}."
        )

    # Select best k by highest exact_ndcg_at_10; break exact ties (within 1e-12) by smaller k
    best_row = valid_candidates[0]
    for row in valid_candidates[1:]:
        diff = float(row["exact_ndcg_at_10"]) - float(best_row["exact_ndcg_at_10"])
        if diff > 1e-12 or (abs(diff) <= 1e-12 and int(row["k"]) < int(best_row["k"])):
            best_row = row

    selected_k = int(best_row["k"])
    for row in candidate_results:
        row["is_selected"] = bool(row["is_valid"] and int(row["k"]) == selected_k)

    return {
        "selection_metric": "macro NDCG@10 on inner validation warm-start relevance",
        "tie_break_rule": "smaller k preferred on exact NDCG@10 tie (parsimony)",
        "random_state": int(random_state),
        "outer_test_accessed": False,
        "subtrain_matrix_shape": list(subtrain_matrix.shape),
        "subtrain_interactions": int(len(subtrain_df)),
        "subtrain_artist_vocab_size": int(subtrain_matrix.shape[1]),
        "val_interactions_total": int(len(val_df)),
        "val_warm_interactions": int(len(warm_val_df)),
        "val_warm_interactions_pct": round(100.0 * len(warm_val_df) / len(val_df), 4),
        "val_cold_interactions": int(len(cold_val_df)),
        "val_cold_interactions_pct": round(100.0 * len(cold_val_df) / len(val_df), 4),
        "val_eval_users_count": len(val_eval_users),
        "val_excluded_zero_warm_users_count": len(zero_warm_val_orig_ids),
        "val_excluded_zero_warm_original_userIDs": zero_warm_val_orig_ids,
        "candidate_ks_requested": [
            int(x) if isinstance(x, (int, np.integer)) else str(x) for x in candidate_ks
        ],
        "selected_k": selected_k,
        "selected_candidate_metrics": best_row,
        "candidate_results": candidate_results,
    }


def _summarize_cold_start_outer_test(
    outer_test_df: pd.DataFrame,
    warm_cold_outer_df: pd.DataFrame,
    user_mapping_df: pd.DataFrame,
    phase02_metadata: Mapping[str, Any],
) -> Dict[str, Any]:
    """Verify and summarize outer-test cold-start interactions separately (K2)."""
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
    assert distinct_cold == p2_wc["distinct_test_artists_cold"]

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
        "matches_phase02_metadata_100pct": True,
    }


def _build_top10_recommendations_table(
    model: TrainedTruncatedSVDModel,
    recommendations: Mapping[int, Sequence[int]],
    artist_mapping_outer_df: pd.DataFrame,
    user_mapping_df: pd.DataFrame,
    warm_relevant_by_user: Mapping[int, set[int]],
) -> pd.DataFrame:
    """Build detailed Top-10 MF recommendations table with exact predicted MF scores."""
    idx_to_orig_u = user_mapping_df.set_index("user_idx")["original_userID"].to_dict()
    artist_lookup = artist_mapping_outer_df.set_index("artist_idx")[
        ["original_artistID", "artist_name", "train_unique_listeners"]
    ].to_dict(orient="index")

    rows: List[Dict[str, Any]] = []
    ordered_users = sorted(int(u) for u in recommendations.keys())
    for batch_u, batch_scores in model.iter_batched_raw_scores(ordered_users):
        for pos, uidx in enumerate(batch_u.tolist()):
            orig_uid = int(idx_to_orig_u[uidx])
            rel_set = warm_relevant_by_user.get(uidx, set())
            scores_u = batch_scores[pos]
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
                        "mf_raw_score": round(float(scores_u[int(a_idx)]), 6),
                        "train_unique_listeners": int(info["train_unique_listeners"]),
                        "is_warm_test_hit": bool(int(a_idx) in rel_set),
                    }
                )
    return pd.DataFrame(rows)


def compare_against_phase03_baseline(
    mf_primary_metrics: Mapping[str, Any],
    mf_c3_metrics: Mapping[str, Any],
    mf_secondary_metrics: Mapping[str, Any],
    phase03_summary_path: Path = PHASE03_SUMMARY_REPORT_PATH,
) -> Dict[str, Any]:
    """Compare Phase 4 MF results against committed Phase 3 Popularity Baseline results."""
    if not phase03_summary_path.exists():
        return {"available": False, "reason": f"Not found: {phase03_summary_path}"}

    p3 = json.loads(phase03_summary_path.read_text(encoding="utf-8"))
    p3_pm = p3["primary_warm_start_metrics"]
    p3_c3 = p3["c3_friend_subgroup_metrics_warm"]
    p3_sec1875 = p3["secondary_unfiltered_test_metrics"][
        "on_primary_eval_users_unfiltered_test"
    ]

    def _delta(mf_val: float, pop_val: float) -> Dict[str, float]:
        abs_diff = float(mf_val) - float(pop_val)
        rel_pct = (100.0 * abs_diff / float(pop_val)) if pop_val != 0.0 else 0.0
        return {
            "popularity_baseline": round(float(pop_val), 6),
            "matrix_factorization": round(float(mf_val), 6),
            "absolute_diff": round(abs_diff, 6),
            "relative_change_pct": round(rel_pct, 2),
        }

    primary_comp = {
        "precision_at_10": _delta(
            mf_primary_metrics["exact_precision_at_k"],
            p3_pm["exact_precision_at_k"],
        ),
        "recall_at_10": _delta(
            mf_primary_metrics["exact_recall_at_k"],
            p3_pm["exact_recall_at_k"],
        ),
        "ndcg_at_10": _delta(
            mf_primary_metrics["exact_ndcg_at_k"],
            p3_pm["exact_ndcg_at_k"],
        ),
        "hit_rate_at_10": _delta(
            mf_primary_metrics["hit_rate_at_k"],
            p3_pm["hit_rate_at_k"],
        ),
        "unique_artists_recommended": _delta(
            mf_primary_metrics["recommendation_slate_stats"]["unique_artists_recommended"],
            p3_pm["recommendation_slate_stats"]["unique_artists_recommended"],
        ),
        "catalog_coverage_pct": _delta(
            mf_primary_metrics["catalog_coverage_pct"],
            p3_pm["catalog_coverage_pct"],
        ),
    }

    c3_comp: Dict[str, Any] = {}
    for grp, mf_grp in mf_c3_metrics.items():
        if grp in p3_c3:
            p3_grp = p3_c3[grp]
            c3_comp[grp] = {
                "user_count": int(mf_grp["user_count"]),
                "precision_at_10": _delta(
                    mf_grp["precision_at_10"], p3_grp["precision_at_10"]
                ),
                "recall_at_10": _delta(
                    mf_grp["recall_at_10"], p3_grp["recall_at_10"]
                ),
                "ndcg_at_10": _delta(mf_grp["ndcg_at_10"], p3_grp["ndcg_at_10"]),
                "hit_rate_at_10": _delta(
                    mf_grp["hit_rate_at_k"], p3_grp["hit_rate_at_k"]
                ),
            }

    mf_sec1875 = mf_secondary_metrics["on_primary_eval_users_unfiltered_test"]
    secondary_comp = {
        "precision_at_10": _delta(
            mf_sec1875["exact_precision_at_k"], p3_sec1875["exact_precision_at_k"]
        ),
        "recall_at_10": _delta(
            mf_sec1875["exact_recall_at_k"], p3_sec1875["exact_recall_at_k"]
        ),
        "ndcg_at_10": _delta(
            mf_sec1875["exact_ndcg_at_k"], p3_sec1875["exact_ndcg_at_k"]
        ),
    }

    return {
        "available": True,
        "phase03_reference_report": str(phase03_summary_path),
        "primary_warm_start_comparison": primary_comp,
        "c3_subgroup_warm_comparison": c3_comp,
        "secondary_unfiltered_1875_comparison": secondary_comp,
    }


def verify_phase04_leakage_and_consistency(
    *,
    validation_summary: Mapping[str, Any],
    val_artifacts: Mapping[str, Any],
    outer_artifacts: Mapping[str, Any],
    final_model: TrainedTruncatedSVDModel,
    recs_primary: Mapping[int, Sequence[int]],
    recs_primary_repeat: Mapping[int, Sequence[int]],
    primary_eval_users: Sequence[int],
    reloaded_model: TrainedTruncatedSVDModel | None,
    k_top: int = TOP_K,
) -> Dict[str, Any]:
    """Programmatically verify required Phase 4 leakage, determinism, and reuse checks (1-11)."""
    outer_train_df: pd.DataFrame = outer_artifacts["outer_train_df"]
    outer_test_df: pd.DataFrame = outer_artifacts["outer_test_df"]
    user_mapping_df: pd.DataFrame = outer_artifacts["user_mapping_df"]
    artist_mapping_df: pd.DataFrame = outer_artifacts["artist_mapping_outer_df"]
    phase02_meta: Mapping[str, Any] = outer_artifacts["phase02_metadata"]

    # Checks 1, 2, 3: Inner subtrain fit, inner validation k selection, zero outer_test access
    check_1 = (
        validation_summary["subtrain_interactions"]
        == int(phase02_meta["inner_validation_split"]["train_interactions"])
        == 59391
    )
    check_2 = (
        validation_summary["val_eval_users_count"]
        == int(phase02_meta["warm_cold_statistics"]["inner_validation"]["val_eval_users_count"])
        == 1872
    )
    check_3 = (
        val_artifacts["outer_test_accessed"] is False
        and validation_summary["outer_test_accessed"] is False
    )
    assert check_1 and check_2 and check_3

    # Check 4 & 5: Final model fitted on outer_train only & log1p(play_count) exactness
    check_4 = (
        final_model.n_users == 1877
        and final_model.n_items == 15304
        and final_model.n_components == int(validation_summary["selected_k"])
        and final_model.metadata["split_label"] == "outer_train"
    )
    check_5 = (
        bool(val_artifacts["subtrain_matrix_verification"]["exact_log1p_verified"])
        and bool(outer_artifacts["outer_train_matrix_verification"]["exact_log1p_verified"])
    )
    assert check_4 and check_5

    # Checks 6 & 7: Zero training-history overlap & candidate vocabulary I_train restriction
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

    check_6 = train_overlap_violations == 0
    check_7 = vocab_violations == 0 and length_violations == 0 and duplicate_violations == 0
    assert check_6 and check_7

    # Check 8: Determinism across repeated model refit & recommendation generation
    check_8 = recs_primary == recs_primary_repeat
    assert check_8

    # Check 9: Evaluation users, split, warm-start policy, and vocab match Phase 2 & Phase 3
    p2_eval_users = sorted(
        int(u)
        for u in user_mapping_df[user_mapping_df["in_outer_eval"]]["user_idx"].tolist()
    )
    warm_test_users = sorted(
        int(u)
        for u in outer_test_df[outer_test_df["is_warm_item"]]["user_idx"].unique().tolist()
    )
    check_9 = (
        sorted(int(u) for u in primary_eval_users) == p2_eval_users == warm_test_users
        and len(p2_eval_users) == 1875
        and len(vocab_set) == 15304
    )
    assert check_9

    # Check 11: Persisted model reloads and reproduces identical raw scores & Top-10 without retraining
    max_reload_score_diff = 0.0
    reload_recs_identical = True
    if reloaded_model is not None:
        sample_users = primary_eval_users[:32]
        orig_scores = final_model.predict_raw_scores_for_users(sample_users)
        reload_scores = reloaded_model.predict_raw_scores_for_users(sample_users)
        max_reload_score_diff = float(np.max(np.abs(orig_scores - reload_scores)))
        reload_recs = reloaded_model.recommend_top_k(sample_users, k=k_top)
        reload_recs_identical = all(
            list(reload_recs[u]) == list(recs_primary[u]) for u in sample_users
        )
        assert max_reload_score_diff == 0.0 and reload_recs_identical

    return {
        "check_1_candidate_svd_fitted_on_inner_subtrain_only": check_1,
        "check_2_k_selected_on_inner_validation_only": check_2,
        "check_3_outer_test_not_accessed_during_model_selection": check_3,
        "check_4_final_model_fitted_on_outer_train_only": check_4,
        "check_5_interaction_values_equal_exact_log1p_play_count": check_5,
        "check_6_zero_user_training_artists_in_recommendations": check_6,
        "check_7_all_recommendations_in_outer_train_vocabulary": check_7,
        "check_8_recommendation_output_deterministic": check_8,
        "check_9_eval_users_split_warm_policy_and_vocab_match_phases_2_3": check_9,
        "check_11_reusable_raw_score_api_verified_without_retraining": bool(
            reloaded_model is None or (max_reload_score_diff == 0.0 and reload_recs_identical)
        ),
        "details": {
            "train_overlap_violations": train_overlap_violations,
            "vocab_violations": vocab_violations,
            "length_violations": length_violations,
            "duplicate_violations": duplicate_violations,
            "primary_eval_users_verified": len(p2_eval_users),
            "outer_train_vocab_verified": len(vocab_set),
            "reloaded_model_max_abs_score_diff": max_reload_score_diff,
        },
    }


def run_phase04_matrix_factorization(
    artifacts_dir: Path = DATA_PROCESSED_DIR,
    output_dir: Path | None = PHASE04_DEFAULT_OUTPUT_DIR,
    *,
    candidate_ks: Sequence[int] = CANDIDATE_LATENT_DIMS,
    top_k: int = TOP_K,
    random_state: int = SVD_RANDOM_STATE,
    batch_size: int = DEFAULT_SCORE_BATCH_SIZE,
    save_outputs: bool = True,
    phase03_summary_path: Path = PHASE03_SUMMARY_REPORT_PATH,
) -> Dict[str, Any]:
    """Execute Phase 4 end-to-end: inner validation k selection -> final outer_train refit -> evaluation."""
    t_pipeline_start = time.perf_counter()

    # Stage 1: Load ONLY inner validation artifacts (outer_test NOT accessed!)
    val_artifacts = load_phase02_validation_artifacts(artifacts_dir)
    validation_summary = select_latent_dimension_on_validation(
        subtrain_matrix=val_artifacts["subtrain_matrix"],
        subtrain_df=val_artifacts["subtrain_df"],
        val_df=val_artifacts["val_df"],
        user_mapping_df=val_artifacts["user_mapping_df"],
        id_mappings=val_artifacts["id_mappings"],
        candidate_ks=candidate_ks,
        top_k=top_k,
        random_state=random_state,
        batch_size=batch_size,
    )
    selected_k = int(validation_summary["selected_k"])

    # Stage 2: Load outer_train / outer_test artifacts & refit final model with k* on outer_train ONLY
    outer_artifacts = load_phase02_outer_artifacts(artifacts_dir)
    outer_train_matrix: sparse.csr_matrix = outer_artifacts["outer_train_matrix"]
    outer_train_df: pd.DataFrame = outer_artifacts["outer_train_df"]
    outer_test_df: pd.DataFrame = outer_artifacts["outer_test_df"]
    user_mapping_df: pd.DataFrame = outer_artifacts["user_mapping_df"]
    artist_mapping_outer_df: pd.DataFrame = outer_artifacts["artist_mapping_outer_df"]
    warm_cold_outer_df: pd.DataFrame = outer_artifacts["warm_cold_outer_df"]
    id_mappings: Dict[str, Any] = outer_artifacts["id_mappings"]
    phase02_meta: Dict[str, Any] = outer_artifacts["phase02_metadata"]

    u_to_i = {int(uk): int(uv) for uk, uv in id_mappings["user_id_to_idx"].items()}
    outer_a_to_i = {
        int(ak): int(av)
        for ak, av in id_mappings["artist_id_to_idx_outer_train"].items()
    }

    final_model, final_sklearn_svd, final_fit_diag = fit_truncated_svd_model(
        outer_train_matrix,
        outer_train_df,
        k=selected_k,
        user_id_to_idx=u_to_i,
        artist_id_to_idx=outer_a_to_i,
        artist_col="artist_idx",
        split_label="outer_train",
        random_state=random_state,
    )

    # Determinism check: refit a second independent TruncatedSVD(k*, random_state=42) and compare
    repeat_model, _, _ = fit_truncated_svd_model(
        outer_train_matrix,
        outer_train_df,
        k=selected_k,
        user_id_to_idx=u_to_i,
        artist_id_to_idx=outer_a_to_i,
        artist_col="artist_idx",
        split_label="outer_train",
        random_state=random_state,
    )

    primary_eval_users = sorted(
        int(u)
        for u in user_mapping_df[user_mapping_df["in_outer_eval"]]["user_idx"].tolist()
    )
    all_active_users = sorted(int(u) for u in user_mapping_df["user_idx"].tolist())

    t_eval_outer = time.perf_counter()
    recs_primary = final_model.recommend_top_k(
        primary_eval_users, k=top_k, batch_size=batch_size
    )
    recs_primary_repeat = repeat_model.recommend_top_k(
        primary_eval_users, k=top_k, batch_size=batch_size
    )
    recs_all_active = final_model.recommend_top_k(
        all_active_users, k=top_k, batch_size=batch_size
    )
    outer_eval_seconds = round(time.perf_counter() - t_eval_outer, 4)

    # Stage 3: Primary Warm-Start Evaluation using shared Phase 3 src/evaluation.py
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

    phase03_comparison = compare_against_phase03_baseline(
        mf_primary_metrics=primary_metrics,
        mf_c3_metrics=c3_subgroup_metrics,
        mf_secondary_metrics=secondary_unfiltered,
        phase03_summary_path=phase03_summary_path,
    )

    recs_table_df = _build_top10_recommendations_table(
        model=final_model,
        recommendations=recs_primary,
        artist_mapping_outer_df=artist_mapping_outer_df,
        user_mapping_df=user_mapping_df,
        warm_relevant_by_user=warm_relevant_by_user,
    )
    validation_grid_df = pd.DataFrame(validation_summary["candidate_results"])

    # Stage 4: Persist reusable Phase 5 model artifacts & Phase 4 tables, then verify reload
    reloaded_model: TrainedTruncatedSVDModel | None = None
    persistence_info: Dict[str, Any] = {"saved": False}
    saved_output_files: List[str] = []

    if save_outputs and output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        model_dir = out_path / "model"
        model_save_info = final_model.save(
            model_dir=model_dir, sklearn_estimator=final_sklearn_svd
        )
        reloaded_model = TrainedTruncatedSVDModel.load(model_dir)

        validation_grid_df.to_csv(
            out_path / "mf_validation_k_grid_results.csv", index=False
        )
        recs_table_df.to_csv(
            out_path / "mf_top10_recommendations.csv", index=False
        )
        per_user_enriched_df.to_csv(
            out_path / "mf_per_user_metrics.csv", index=False
        )
        c3_subgroup_df.to_csv(
            out_path / "mf_c3_subgroup_metrics.csv", index=False
        )

        saved_output_files = [
            "mf_validation_k_grid_results.csv",
            "mf_top10_recommendations.csv",
            "mf_per_user_metrics.csv",
            "mf_c3_subgroup_metrics.csv",
            "phase04_metrics_summary.json",
            f"model/{MODEL_FACTORS_FILENAME}",
            f"model/{MODEL_METADATA_FILENAME}",
            f"model/{MODEL_JOBLIB_FILENAME}",
        ]
        persistence_info = {
            "saved": True,
            **model_save_info,
            "phase05_loading_instruction": (
                "from src.matrix_factorization import load_phase04_mf_model; "
                "mf_model = load_phase04_mf_model(Path(PHASE04_DIR) / 'model'); "
                "scores = mf_model.predict_raw_scores_for_users(user_indices)"
            ),
        }

    leakage_checks = verify_phase04_leakage_and_consistency(
        validation_summary=validation_summary,
        val_artifacts=val_artifacts,
        outer_artifacts=outer_artifacts,
        final_model=final_model,
        recs_primary=recs_primary,
        recs_primary_repeat=recs_primary_repeat,
        primary_eval_users=primary_eval_users,
        reloaded_model=reloaded_model,
        k_top=top_k,
    )

    total_pipeline_seconds = round(time.perf_counter() - t_pipeline_start, 4)

    summary: Dict[str, Any] = {
        "phase": "phase_04_matrix_factorization",
        "method_name": "Matrix Factorization Recommender — scikit-learn TruncatedSVD (Method 2)",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_pipeline_seconds": total_pipeline_seconds,
        "dataset_and_split": {
            "dataset": "Last.fm HetRec 2011 ONLY",
            "phase02_artifacts_dir": str(artifacts_dir),
            "consumed_validation_files": val_artifacts["consumed_validation_files"],
            "consumed_outer_files": outer_artifacts["consumed_outer_files"],
            "subtrain_matrix_verification": val_artifacts["subtrain_matrix_verification"],
            "outer_train_matrix_verification": outer_artifacts["outer_train_matrix_verification"],
            "active_users_total": int(id_mappings["num_active_users"]),
            "val_eval_users_count": int(validation_summary["val_eval_users_count"]),
            "primary_outer_eval_users_count": int(len(primary_eval_users)),
        },
        "method_and_memory_configuration": {
            "estimator": "sklearn.decomposition.TruncatedSVD",
            "algorithm": SVD_ALGORITHM,
            "n_iter": SVD_N_ITER,
            "random_state": int(random_state),
            "interaction_weighting": "np.log1p(play_count) = ln(1 + weight) (exact CSR float64)",
            "scoring_formula": "MFScore(u, i) = (U_k * Sigma_k)[u, :] @ V_k^T[:, i]",
            "candidate_vocabulary": "I_train (15,304 outer-train artists)",
            "training_history_excluded": True,
            "tie_breaking": "descending MFScore(u, i), then ascending artist_idx",
            "top_k": int(top_k),
            "score_batch_size_users": int(batch_size),
            "outer_eval_seconds": outer_eval_seconds,
            "methodological_note": (
                "Simple linear low-rank SVD baseline on sparse log1p(play_count) interactions "
                "minimizing squared Frobenius reconstruction error treating unobserved entries as 0; "
                "not a specialized implicit-feedback algorithm such as WRMF/ALS or BPR."
            ),
        },
        "validation_k_selection": validation_summary,
        "final_outer_train_model": final_fit_diag,
        "primary_warm_start_metrics": primary_metrics,
        "c3_friend_subgroup_metrics_warm": c3_subgroup_metrics,
        "cold_start_test_report": cold_start_report,
        "secondary_unfiltered_test_metrics": secondary_unfiltered,
        "comparison_with_phase03_popularity_baseline": phase03_comparison,
        "phase05_model_persistence_and_reuse": persistence_info,
        "leakage_and_consistency_checks": leakage_checks,
        "saved_output_files": saved_output_files,
    }

    if save_outputs and output_dir is not None:
        out_path = Path(output_dir)
        (out_path / "phase04_metrics_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    return {
        "summary": summary,
        "final_model": final_model,
        "validation_grid_df": validation_grid_df,
        "recommendations_primary": recs_primary,
        "recommendations_all_active": recs_all_active,
        "recommendations_table_df": recs_table_df,
        "per_user_metrics_df": per_user_enriched_df,
        "c3_subgroup_df": c3_subgroup_df,
    }
