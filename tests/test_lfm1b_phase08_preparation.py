"""Phase 8 Automated Data Quality, Leakage Prevention, and Reproducibility Tests for LFM-1b.

Covers all 10 mandatory Phase 8 data quality checks on both synthetic streaming
fixtures and (when present on disk) the real prepared LFM-1b artifacts in
``data/lfm1b/processed/``:
  1. User mapping integrity (bijective 0..N-1 indices, exact social ID match).
  2. Artist mapping integrity (original artist IDs preserved, zero invented artist names).
  3. Duplicate interaction handling (repeated listening events summed to play_count; 0 duplicate pairs).
  4. Friendship edge validity (both endpoints in final active cohort, undirected symmetry, row-stochastic A_tilde).
  5. Self-link removal (zero diagonal in A and A_tilde; self-loops and duplicate edges stripped).
  6. Train/validation/test disjointness (outer_train cap outer_test = empty; subtrain cap val = empty; val cap outer_test = empty).
  7. No test leakage (I_train strictly from outer_train; I_subtrain strictly from subtrain; cold-start items excluded from vocab).
  8. Sparse matrix dimensions and exact log1p(play_count) entries.
  9. Interaction count consistency across raw aggregation, K1 filtering, and split partitions.
  10. Reproducibility with the same random seed (and bit-for-bit parity with HetRec split function).
"""

from __future__ import annotations

import io
import json
import tarfile
import zipfile
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from src.lfm1b.download import LFM1B_PROCESSED_DIR
from src.lfm1b.preprocessing import (
    fast_deterministic_per_user_split,
    run_phase08_lfm1b_preparation,
)
from src.preprocessing import deterministic_per_user_split


def _build_synthetic_lfm1b_raw_dir(tmp_path: Path) -> Path:
    """Create a realistic miniature LFM-1b raw directory (.zip + users.tsv + events.tar.gz)."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    # Master LFM-1b_users.txt: users 1001..1008 + uncrawled user 2001 + non-cultural social user 3001
    master_rows = ["user_id\tcountry\tage\tgender\tplaycount\tregistered_unixtime"]
    for uid, ctry in [
        (1001, "US"),
        (1002, "UK"),
        (1003, "DE"),
        (1004, "TR"),
        (1005, "FR"),  # will have only 3 unique artists -> filtered out by K1 (<5)
        (1006, "IT"),  # will have 0 events in events.tsv -> filtered out
        (2001, "CA"),  # in users.tsv & events.tsv, NOT in social ties -> excluded
        (3001, ""),    # in social ties, NOT in users.tsv -> unmatched social user
    ]:
        master_rows.append(f"{uid}\t{ctry}\t28\tm\t500\t1200000000")

    # Single-row canonical undirected social ties + 1 self-link + 1 duplicate row
    ties_rows = [
        "user1_id\tuser2_id",
        "1001\t1002",
        "1001\t1002",  # duplicate row -> must be deduplicated
        "1002\t1003",
        "1003\t1003",  # self-link -> must be removed
        "1004\t1005",  # 1005 drops at K1 -> 1004 becomes degree-0 active user!
        "1004\t3001",  # 3001 has no listening history -> 1004 stays degree-0
        "1005\t1006",
    ]

    with zipfile.ZipFile(raw_dir / "LFM-1b_social.zip", "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("LFM-1b_social/LFM-1b_users.txt", "\n".join(master_rows) + "\n")
        zf.writestr("LFM-1b_social/LFM-1b_social_ties.txt", "\n".join(ties_rows) + "\n")

    # Cultural users.tsv (excludes 3001 who lacked country)
    cultural_rows = [r for r in master_rows if not r.startswith("3001\t")]
    (raw_dir / "users.tsv").write_text("\n".join(cultural_rows) + "\n", encoding="utf-8")

    # events.tsv inside events.tar.gz:
    # Users 1001, 1002, 1003, 1004 each listen to >= 8 distinct artists with repeated events
    # User 1005 listens to only 3 artists (filtered by K1 >= 5)
    # User 2001 is not in social graph (filtered by social-user matching)
    event_lines = ["user_id\tartist_id\talbum_id\ttrack_id\ttimestamp"]
    ts = 1380000000
    user_artist_specs = {
        1001: [(10, 4), (11, 2), (12, 1), (13, 5), (14, 1), (15, 3), (16, 2), (17, 1), (901, 1)],
        1002: [(10, 2), (11, 3), (12, 4), (13, 1), (18, 2), (19, 1), (20, 5), (21, 1)],
        1003: [(11, 1), (12, 2), (14, 4), (15, 2), (18, 3), (20, 1), (22, 2), (23, 1)],
        1004: [(10, 1), (13, 2), (14, 1), (16, 4), (19, 2), (21, 3), (22, 1), (24, 2)],
        1005: [(10, 2), (11, 1), (12, 1)],  # only 3 unique artists -> K1 excluded
        2001: [(10, 5), (11, 5), (12, 5), (13, 5), (14, 5), (15, 5), (999, 5)],  # uncrawled user
    }
    for uid, pairs in user_artist_specs.items():
        for aid, reps in pairs:
            for r in range(reps):
                ts += 60
                event_lines.append(f"{uid}\t{aid}\t100\t200\t{ts}")

    # Add 1 invalid artist_id <= 0 row to verify cleaning
    event_lines.append("1001\t0\t100\t200\t1380099999")

    events_bytes = ("\n".join(event_lines) + "\n").encode("utf-8")
    with tarfile.open(raw_dir / "events.tar.gz", mode="w:gz") as tf:
        ti = tarfile.TarInfo(name="events.tsv")
        ti.size = len(events_bytes)
        tf.addfile(ti, io.BytesIO(events_bytes))

    return raw_dir


def test_fast_split_bit_for_bit_identical_to_hetrec_split() -> None:
    rng = np.random.default_rng(123)
    rows = []
    for uid in [384, 9484073, 31435741, 50967444]:
        aids = rng.choice(np.arange(1, 500), size=47, replace=False)
        weights = rng.integers(1, 300, size=47)
        for a, w in zip(aids, weights):
            rows.append({"userID": int(uid), "artistID": int(a), "weight": int(w)})
    # Shuffle input order to also verify input-order invariance
    df = pd.DataFrame(rows).sample(frac=1.0, random_state=7).reset_index(drop=True)

    tr_ref, te_ref, meta_ref = deterministic_per_user_split(df, test_ratio=0.20, base_seed=42)
    tr_fast, te_fast, meta_fast = fast_deterministic_per_user_split(df, test_ratio=0.20, base_seed=42)

    pd.testing.assert_frame_equal(tr_ref, tr_fast)
    pd.testing.assert_frame_equal(te_ref, te_fast)
    assert meta_ref == meta_fast


def test_end_to_end_synthetic_lfm1b_pipeline_all_10_quality_checks(tmp_path: Path) -> None:
    raw_dir = _build_synthetic_lfm1b_raw_dir(tmp_path)
    out_dir_1 = tmp_path / "proc_1"
    out_dir_2 = tmp_path / "proc_2"

    res1 = run_phase08_lfm1b_preparation(
        raw_dir=raw_dir,
        output_dir=out_dir_1,
        chunk_rows=15,  # force multi-chunk boundary streaming!
        prefer_system_tar=False,
        save_artifacts=True,
    )
    res2 = run_phase08_lfm1b_preparation(
        raw_dir=raw_dir,
        output_dir=out_dir_2,
        chunk_rows=100,  # different chunk size must give identical result!
        prefer_system_tar=False,
        save_artifacts=False,
    )

    meta = res1["metadata"]
    u_map = res1["user_mapping_df"]
    a_outer = res1["artist_mapping_outer_df"]
    a_sub = res1["artist_mapping_subtrain_df"]
    tr = res1["outer_train_df"]
    te = res1["outer_test_df"]
    sub = res1["subtrain_df"]
    val = res1["val_df"]
    adj = res1["friendship_adj"]
    rnorm = res1["friendship_row_norm"]
    rmat = res1["outer_train_matrix"]
    smat = res1["subtrain_matrix"]

    # Check 1: User mapping integrity (only 1001, 1002, 1003, 1004 survive social match + K1>=5)
    assert u_map["original_userID"].tolist() == [1001, 1002, 1003, 1004]
    assert u_map["user_idx"].tolist() == [0, 1, 2, 3]
    assert meta["user_and_interaction_filtering"]["matched_users_with_zero_events_excluded"] == 1  # 1006
    assert meta["user_and_interaction_filtering"]["matched_users_with_1_to_4_artists_excluded"] == 1  # 1005

    # Check 2: Artist mapping integrity & ZERO invented artist names
    assert meta["artist_names_available"] is False
    assert (a_outer["artist_name"] == "").all()
    assert (a_sub["artist_name"] == "").all()
    assert 999 not in set(a_outer["original_artistID"].tolist())  # uncrawled user 2001 excluded

    # Check 3: Duplicate event aggregation & invalid row removal
    assert meta["raw_events_streaming_inspection"]["invalid_non_positive_id_rows_excluded"] == 1
    assert int(tr.duplicated(subset=["user_idx", "artist_idx"]).sum()) == 0
    assert int(te.duplicated(subset=["user_idx", "original_artistID"]).sum()) == 0
    # User 1001 artist 10 had 4 events -> play_count weight must be 4
    u1001_all = pd.concat([tr[tr["original_userID"] == 1001], te[te["original_userID"] == 1001]])
    w_1001_a10 = int(u1001_all.loc[u1001_all["original_artistID"] == 10, "weight"].iloc[0])
    assert w_1001_a10 == 4

    # Check 4 & 5: Friendship edge validity, single-row symmetrization, and self-link removal
    # Surviving undirected edges among {1001,1002,1003,1004}: (1001,1002) and (1002,1003); 1004 is isolated
    assert adj.shape == (4, 4)
    assert (adj - adj.T).nnz == 0
    assert float(np.abs(adj.diagonal()).sum()) == 0.0
    assert float(np.abs(rnorm.diagonal()).sum()) == 0.0
    assert adj.nnz == 4  # 2 undirected edges -> 4 symmetric entries
    row_sums = np.asarray(rnorm.sum(axis=1)).ravel()
    np.testing.assert_allclose(row_sums, np.array([1.0, 1.0, 1.0, 0.0]), atol=1e-12)

    # Check 6 & 7: Split disjointness and zero test leakage
    tr_pairs = set(zip(tr["original_userID"], tr["original_artistID"]))
    te_pairs = set(zip(te["original_userID"], te["original_artistID"]))
    sub_pairs = set(zip(sub["original_userID"], sub["original_artistID"]))
    val_pairs = set(zip(val["original_userID"], val["original_artistID"]))
    assert len(tr_pairs & te_pairs) == 0
    assert len(sub_pairs & val_pairs) == 0
    assert len(val_pairs & te_pairs) == 0
    assert sub_pairs | val_pairs == tr_pairs
    assert set(a_outer["original_artistID"]) == set(tr["original_artistID"])
    assert set(a_sub["original_artistID"]) == set(sub["original_artistID"])

    # Check 8 & 9: Sparse matrix dimensions, log1p weights, and interaction count conservation
    assert rmat.shape == (4, len(a_outer))
    assert smat.shape == (4, len(a_sub))
    assert rmat.nnz == len(tr)
    assert smat.nnz == len(sub)
    np.testing.assert_allclose(tr["log1p_weight"].to_numpy(), np.log1p(tr["weight"].to_numpy()), atol=1e-12)
    assert len(tr) + len(te) == meta["user_and_interaction_filtering"]["aggregated_interactions_after_filtering"]

    # Check 10: Determinism / chunk-size invariance & no Phase 9 model execution
    pd.testing.assert_frame_equal(tr, res2["outer_train_df"])
    pd.testing.assert_frame_equal(te, res2["outer_test_df"])
    pd.testing.assert_frame_equal(sub, res2["subtrain_df"])
    pd.testing.assert_frame_equal(val, res2["val_df"])
    assert meta["recommendation_models_trained_in_phase_08"] is False
    assert meta["recommendation_metrics_computed_in_phase_08"] is False


@pytest.mark.skipif(
    not (LFM1B_PROCESSED_DIR / "phase08_metadata.json").exists(),
    reason="Real prepared LFM-1b artifacts not yet generated on this machine.",
)
def test_real_prepared_lfm1b_artifacts_integrity() -> None:
    """Validate the actual prepared LFM-1b artifacts on disk across all 10 quality gates."""
    meta = json.loads((LFM1B_PROCESSED_DIR / "phase08_metadata.json").read_text(encoding="utf-8"))
    id_map = json.loads((LFM1B_PROCESSED_DIR / "id_mappings.json").read_text(encoding="utf-8"))
    u_map = pd.read_csv(LFM1B_PROCESSED_DIR / "user_id_mapping.csv", keep_default_na=False)
    a_outer = pd.read_csv(
        LFM1B_PROCESSED_DIR / "artist_id_mapping_outer_train.csv",
        keep_default_na=False,
    )
    rmat = sparse.load_npz(LFM1B_PROCESSED_DIR / "outer_train_matrix_log1p.npz").tocsr()
    smat = sparse.load_npz(LFM1B_PROCESSED_DIR / "subtrain_matrix_log1p.npz").tocsr()
    adj = sparse.load_npz(LFM1B_PROCESSED_DIR / "friendship_adj_matrix.npz").tocsr()
    rnorm = sparse.load_npz(LFM1B_PROCESSED_DIR / "friendship_row_norm_matrix.npz").tocsr()

    n_u = int(id_map["num_active_users"])
    n_a_outer = int(id_map["num_outer_train_artists"])
    n_a_sub = int(id_map["num_subtrain_artists"])

    assert len(u_map) == n_u
    assert (u_map["raw_artist_count"] >= 5).all()
    assert len(a_outer) == n_a_outer
    assert (a_outer["artist_name"] == "").all()
    assert rmat.shape == (n_u, n_a_outer)
    assert smat.shape == (n_u, n_a_sub)
    assert adj.shape == (n_u, n_u)
    assert rnorm.shape == (n_u, n_u)
    assert (adj - adj.T).nnz == 0
    assert float(np.abs(adj.diagonal()).sum()) == 0.0
    assert float(np.abs(rnorm.diagonal()).sum()) == 0.0

    deg = np.asarray(adj.sum(axis=1)).ravel()
    rsum = np.asarray(rnorm.sum(axis=1)).ravel()
    np.testing.assert_allclose(rsum[deg > 0], 1.0, atol=1e-12)
    np.testing.assert_allclose(rsum[deg == 0], 0.0, atol=1e-12)

    assert meta["outer_split"]["overlap_pairs"] == 0
    assert meta["inner_validation_split"]["overlap_pairs"] == 0
    assert meta["outer_split"]["train_interactions"] == rmat.nnz
    assert meta["inner_validation_split"]["train_interactions"] == smat.nnz
    assert meta["recommendation_models_trained_in_phase_08"] is False
    assert meta["recommendation_metrics_computed_in_phase_08"] is False
