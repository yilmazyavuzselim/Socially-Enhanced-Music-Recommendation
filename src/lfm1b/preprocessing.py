"""Phase 8: Memory-Efficient Streaming Preprocessing and Split Preparation for LFM-1b.

Processes the two approved Phase 7 open-access (CC-BY-4.0) CERN Zenodo sources:
  - Cultural LFM-1b (Zenodo 3477842): ``users.tsv`` and ``events.tar.gz`` (``events.tsv``)
  - Last.fm Social Connections (Zenodo 5585638): ``LFM-1b_social.zip``

Strictly adheres to Phase 8 methodological and boundary constraints:
  1. Streams ``events.tar.gz`` in bounded-memory chunks without extracting the 13.86 GB
     uncompressed TSV to disk or loading hundreds of millions of rows into RAM.
  2. Performs exact native integer ``user_id`` matching (never row-order or heuristic
     matching) and preserves original ``user_id`` and ``artist_id`` identifiers
     without inventing artist names (``artist_name`` left empty ``""``; ``artist_names_available=False``).
  3. Restricts the experimental population to matched social-network users and applies
     K1 (``min_interactions >= 5`` unique artists per user).
  4. Constructs the symmetrized undirected friendship matrix ``A`` and row-normalized
     ``A_tilde`` over the final filtered user population (removing self-links and duplicates).
  5. Creates deterministic per-user outer 80/20 train/test splits (``seed_u = 42 + original_userID``)
     and inner 80/20 subtrain/validation splits on ``outer_train`` ONLY
     (``seed_u_val = 100_000_042 + original_userID``, strictly disjoint from outer seeds),
     keeping ``outer_test`` completely untouched for Phase 9.
  6. Does NOT train any recommendation models or compute Precision/Recall/NDCG/HitRate.
"""

from __future__ import annotations

import csv
import ctypes
from ctypes import wintypes
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import tracemalloc
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, BinaryIO, Dict, Iterator, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import sparse

from src.config import (
    INNER_VAL_RATIO,
    MIN_USER_INTERACTIONS,
    OUTER_TEST_RATIO,
    PROJECT_ROOT,
    RANDOM_SEED,
    REPORTS_DIR,
    RESULTS_DIR,
)
from src.lfm1b.download import LFM1B_PROCESSED_DIR, LFM1B_RAW_DIR, compute_streaming_hashes
from src.preprocessing import (
    _compute_usable_social_signal_mask,
    build_friendship_matrices,
    build_sparse_interaction_matrix,
    classify_friend_subgroup,
    compute_split_test_size,
)

# LFM-1b original_userID reaches 50,967,444; offset 100,000,000 guarantees disjoint outer/inner seeds
LFM1B_INNER_VAL_SEED_OFFSET: int = 100_000_000
DEFAULT_STREAM_CHUNK_ROWS: int = 4_000_000

PHASE08_REPORT_DIR: Path = REPORTS_DIR / "lfm1b" / "phase_08_preparation"
PHASE08_RESULTS_DIR: Path = RESULTS_DIR / "lfm1b" / "phase_08_preparation"


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def get_process_memory_mb() -> Dict[str, float]:
    """Query OS physical RSS (current and peak Working Set) in MB."""
    current_rss_mb = 0.0
    peak_rss_mb = 0.0
    if sys.platform == "win32":
        pmc = _PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
        k32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(_PROCESS_MEMORY_COUNTERS),
            wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        handle = k32.GetCurrentProcess()
        ok = psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb)
        if ok:
            current_rss_mb = float(pmc.WorkingSetSize) / (1024.0 * 1024.0)
            peak_rss_mb = float(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0)
    else:
        import resource

        ru = resource.getrusage(resource.RUSAGE_SELF)
        # Linux reports KB; macOS reports bytes
        scale = (1024.0 * 1024.0) if sys.platform == "darwin" else 1024.0
        peak_rss_mb = float(ru.ru_maxrss) / scale
        current_rss_mb = peak_rss_mb

    py_cur, py_peak = (0, 0)
    if tracemalloc.is_tracing():
        py_cur, py_peak = tracemalloc.get_traced_memory()

    return {
        "os_current_rss_mb": round(current_rss_mb, 2),
        "os_peak_rss_mb": round(peak_rss_mb, 2),
        "python_traced_current_mb": round(py_cur / (1024.0 * 1024.0), 2),
        "python_traced_peak_mb": round(py_peak / (1024.0 * 1024.0), 2),
    }


def inspect_social_and_user_tables(
    social_zip_path: Path,
    cultural_users_tsv_path: Path,
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray, Dict[str, Any]]:
    """Inspect ``LFM-1b_social.zip`` and ``users.tsv`` schemas, anomalies, and exact user matching.

    Returns
    -------
    social_friends_df:
        DataFrame with columns ``['userID', 'friendID']`` containing all valid raw social rows.
    social_sorted_uids:
        Sorted 1D ``int64`` array of unique social-network ``user_id`` values.
    cultural_sorted_uids:
        Sorted 1D ``int64`` array of unique ``users.tsv`` ``user_id`` values.
    audit_dict:
        Detailed schema, missing-value, edge-directionality, and user-matching report.
    """
    if not social_zip_path.exists():
        raise FileNotFoundError(f"Missing social archive: {social_zip_path}")
    if not cultural_users_tsv_path.exists():
        raise FileNotFoundError(f"Missing users.tsv: {cultural_users_tsv_path}")

    with zipfile.ZipFile(social_zip_path, "r") as zf:
        zip_entries = {
            info.filename: {
                "compressed_bytes": int(info.compress_size),
                "uncompressed_bytes": int(info.file_size),
            }
            for info in zf.infolist()
            if not info.is_dir()
        }
        master_users_bytes = zf.read("LFM-1b_social/LFM-1b_users.txt")
        ties_bytes = zf.read("LFM-1b_social/LFM-1b_social_ties.txt")

    master_users_df = pd.read_csv(
        io.BytesIO(master_users_bytes),
        sep="\t",
        quoting=csv.QUOTE_NONE,
        keep_default_na=False,
        dtype={
            "user_id": "int64",
            "country": "str",
            "age": "int64",
            "gender": "str",
            "playcount": "int64",
            "registered_unixtime": "int64",
        },
    )
    expected_user_cols = [
        "user_id",
        "country",
        "age",
        "gender",
        "playcount",
        "registered_unixtime",
    ]
    if list(master_users_df.columns) != expected_user_cols:
        raise ValueError(f"Unexpected LFM-1b_users.txt columns: {list(master_users_df.columns)}")

    ties_df = pd.read_csv(
        io.BytesIO(ties_bytes),
        sep="\t",
        quoting=csv.QUOTE_NONE,
        keep_default_na=False,
        dtype={"user1_id": "int64", "user2_id": "int64"},
    )
    if list(ties_df.columns) != ["user1_id", "user2_id"]:
        raise ValueError(f"Unexpected LFM-1b_social_ties.txt columns: {list(ties_df.columns)}")

    cultural_users_df = pd.read_csv(
        cultural_users_tsv_path,
        sep="\t",
        quoting=csv.QUOTE_NONE,
        keep_default_na=False,
        dtype={
            "user_id": "int64",
            "country": "str",
            "age": "int64",
            "gender": "str",
            "playcount": "int64",
            "registered_unixtime": "int64",
        },
    )
    if list(cultural_users_df.columns) != expected_user_cols:
        raise ValueError(f"Unexpected users.tsv columns: {list(cultural_users_df.columns)}")

    # Integrity & anomaly checks on user tables
    master_dup_uids = int(master_users_df["user_id"].duplicated().sum())
    cultural_dup_uids = int(cultural_users_df["user_id"].duplicated().sum())
    if master_dup_uids != 0 or cultural_dup_uids != 0:
        raise ValueError(
            f"Duplicate user_ids detected (master={master_dup_uids}, cultural={cultural_dup_uids})."
        )
    if (master_users_df["user_id"] <= 0).any() or (cultural_users_df["user_id"] <= 0).any():
        raise ValueError("Non-positive user_id detected in user metadata tables.")

    # Social edge list inspection
    u1 = ties_df["user1_id"].to_numpy(dtype=np.int64)
    u2 = ties_df["user2_id"].to_numpy(dtype=np.int64)
    invalid_edge_ids = int(((u1 <= 0) | (u2 <= 0)).sum())
    if invalid_edge_ids != 0:
        raise ValueError(f"Invalid non-positive user IDs in social ties: {invalid_edge_ids}")

    self_links_raw = int((u1 == u2).sum())
    dup_ordered_edges = int(ties_df.duplicated(subset=["user1_id", "user2_id"]).sum())

    valid_mask = u1 != u2
    u1_v = u1[valid_mask]
    u2_v = u2[valid_mask]

    ordered_set = set(zip(u1_v.tolist(), u2_v.tolist()))
    reciprocal_reverse_pairs = sum(
        1 for (a, b) in ordered_set if a < b and (b, a) in ordered_set
    )
    undirected_set = {(min(a, b), max(a, b)) for (a, b) in ordered_set}

    master_uid_set = set(master_users_df["user_id"].to_numpy(dtype=np.int64).tolist())
    cultural_uid_set = set(cultural_users_df["user_id"].to_numpy(dtype=np.int64).tolist())
    social_uid_set = set(np.unique(np.concatenate([u1, u2])).tolist())

    matched_users_tsv_social = cultural_uid_set & social_uid_set
    unmatched_listening_users_tsv = cultural_uid_set - social_uid_set
    unmatched_social_users_tsv = social_uid_set - cultural_uid_set

    edges_after_users_tsv_match = sum(
        1 for (a, b) in undirected_set if a in cultural_uid_set and b in cultural_uid_set
    )

    social_friends_df = pd.DataFrame({"userID": u1, "friendID": u2})
    social_sorted_uids = np.array(sorted(social_uid_set), dtype=np.int64)
    cultural_sorted_uids = np.array(sorted(cultural_uid_set), dtype=np.int64)

    audit = {
        "social_zip_file": {
            "path": str(social_zip_path.relative_to(PROJECT_ROOT)) if social_zip_path.is_relative_to(PROJECT_ROOT) else str(social_zip_path),
            "size_bytes": int(social_zip_path.stat().st_size),
            "entries": zip_entries,
        },
        "master_lfm1b_users_txt": {
            "columns": expected_user_cols,
            "dtypes": {c: str(master_users_df[c].dtype) for c in expected_user_cols},
            "row_count": int(len(master_users_df)),
            "duplicate_user_ids": master_dup_uids,
            "min_user_id": int(master_users_df["user_id"].min()),
            "max_user_id": int(master_users_df["user_id"].max()),
            "missing_or_sentinel_counts": {
                "empty_country": int((master_users_df["country"].str.strip() == "").sum()),
                "empty_gender": int((master_users_df["gender"].str.strip() == "").sum()),
                "age_minus_one_sentinel": int((master_users_df["age"] == -1).sum()),
                "profile_playcount_le_zero": int((master_users_df["playcount"] <= 0).sum()),
            },
        },
        "social_ties_txt": {
            "columns": ["user1_id", "user2_id"],
            "dtypes": {"user1_id": "int64", "user2_id": "int64"},
            "raw_row_count": int(len(ties_df)),
            "invalid_non_positive_id_rows": invalid_edge_ids,
            "self_links_raw": self_links_raw,
            "duplicate_ordered_rows": dup_ordered_edges,
            "unique_ordered_pairs_non_self": int(len(ordered_set)),
            "reciprocal_reverse_pairs_present": int(reciprocal_reverse_pairs),
            "unique_undirected_edges": int(len(undirected_set)),
            "directionality_representation": (
                "canonical_single_row_undirected (each undirected Last.fm friendship {u, v} stored once; "
                "explicitly symmetrized into (u, v) and (v, u) for undirected recommendation graph)"
                if reciprocal_reverse_pairs == 0
                else "directed_or_bidirectional"
            ),
            "unique_social_users": int(len(social_uid_set)),
            "social_users_present_in_master_lfm1b_users_txt": int(
                len(social_uid_set & master_uid_set)
            ),
        },
        "cultural_users_tsv": {
            "path": str(cultural_users_tsv_path.relative_to(PROJECT_ROOT)) if cultural_users_tsv_path.is_relative_to(PROJECT_ROOT) else str(cultural_users_tsv_path),
            "size_bytes": int(cultural_users_tsv_path.stat().st_size),
            "columns": expected_user_cols,
            "dtypes": {c: str(cultural_users_df[c].dtype) for c in expected_user_cols},
            "row_count": int(len(cultural_users_df)),
            "duplicate_user_ids": cultural_dup_uids,
            "min_user_id": int(cultural_users_df["user_id"].min()),
            "max_user_id": int(cultural_users_df["user_id"].max()),
            "present_in_master_lfm1b_users_txt": int(len(cultural_uid_set & master_uid_set)),
            "missing_or_sentinel_counts": {
                "empty_country": int((cultural_users_df["country"].str.strip() == "").sum()),
                "empty_gender": int((cultural_users_df["gender"].str.strip() == "").sum()),
                "age_minus_one_sentinel": int((cultural_users_df["age"] == -1).sum()),
                "profile_playcount_le_zero": int((cultural_users_df["playcount"] <= 0).sum()),
            },
        },
        "metadata_table_user_id_matching": {
            "total_listening_history_users_in_users_tsv": int(len(cultural_uid_set)),
            "total_social_network_users": int(len(social_uid_set)),
            "matched_users_metadata_level": int(len(matched_users_tsv_social)),
            "unmatched_listening_history_users_metadata_level": int(
                len(unmatched_listening_users_tsv)
            ),
            "unmatched_social_network_users_metadata_level": int(
                len(unmatched_social_users_tsv)
            ),
            "valid_undirected_edges_metadata_level": int(edges_after_users_tsv_match),
        },
    }
    return social_friends_df, social_sorted_uids, cultural_sorted_uids, audit


def _compact_packed_counts(
    keys_list: List[np.ndarray],
    counts_list: List[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    """Merge and sum packed uint64 ``(user_pos << 32) | artist_id`` count arrays in C."""
    if not keys_list:
        return np.empty(0, dtype=np.uint64), np.empty(0, dtype=np.int64)
    all_k = np.concatenate(keys_list)
    all_c = np.concatenate(counts_list)
    if len(all_k) == 0:
        return all_k, all_c
    order = np.argsort(all_k, kind="mergesort")
    sk = all_k[order]
    sc = all_c[order]
    diff_mask = np.empty(len(sk), dtype=bool)
    diff_mask[0] = True
    if len(sk) > 1:
        diff_mask[1:] = sk[1:] != sk[:-1]
    start_idx = np.flatnonzero(diff_mask)
    summed = np.add.reduceat(sc, start_idx)
    return sk[start_idx], summed


def stream_and_aggregate_events_tar_gz(
    events_tar_gz_path: Path,
    social_sorted_uids: np.ndarray,
    cultural_sorted_uids: np.ndarray,
    chunk_rows: int = DEFAULT_STREAM_CHUNK_ROWS,
    prefer_system_tar: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Stream ``events.tar.gz`` chunk-by-chunk, auditing all raw events and aggregating
    ``(userID, artistID) -> weight (play_count)`` for matched social-network users.

    Never extracts the uncompressed TSV to disk and bounds peak RAM by compacting
    packed 64-bit ``(social_user_pos << 32) | artist_id`` counters incrementally.
    """
    if not events_tar_gz_path.exists():
        raise FileNotFoundError(f"Missing events.tar.gz: {events_tar_gz_path}")

    t0 = time.perf_counter()
    expected_cols = ["user_id", "artist_id", "album_id", "track_id", "timestamp"]

    # Inspect tar member metadata via tarfile header read first (<64 KB, O(1))
    with tarfile.open(events_tar_gz_path, mode="r|gz") as tf_hdr:
        first_member = tf_hdr.next()
        if first_member is None:
            raise ValueError(f"Empty tar archive: {events_tar_gz_path}")
        member_name = first_member.name
        member_uncompressed_bytes = int(first_member.size)

    # Open fast binary stream (system tar.exe on separate CPU core if available, else Python tarfile)
    proc: Optional[subprocess.Popen[bytes]] = None
    tf_obj: Optional[tarfile.TarFile] = None
    stream_handle: Optional[BinaryIO] = None
    tar_bin = shutil.which("tar.exe") or shutil.which("tar")
    decompression_backend = "python_tarfile_r_gz"

    if prefer_system_tar and tar_bin:
        proc = subprocess.Popen(
            [tar_bin, "-xzOf", str(events_tar_gz_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=16 * 1024 * 1024,
        )
        stream_handle = proc.stdout
        decompression_backend = f"system_tar_pipe ({Path(tar_bin).name})"
    else:
        tf_obj = tarfile.open(events_tar_gz_path, mode="r|gz", bufsize=8 * 1024 * 1024)
        m = tf_obj.next()
        if m is None:
            raise ValueError(f"No member inside {events_tar_gz_path}")
        stream_handle = tf_obj.extractfile(m)  # type: ignore[assignment]

    if stream_handle is None:
        raise RuntimeError(f"Could not open stream from {events_tar_gz_path}")

    total_raw_events = 0
    missing_values_by_column: Dict[str, int] = {c: 0 for c in expected_cols}
    rows_with_missing_user_or_artist = 0
    invalid_id_rows = 0
    non_positive_timestamp_rows = 0
    negative_sentinel_album_rows = 0
    negative_sentinel_track_rows = 0
    adjacent_exact_5tuple_duplicates = 0
    min_uid_seen: Optional[int] = None
    max_uid_seen = 0
    min_aid_seen: Optional[int] = None
    max_aid_seen = 0
    min_ts_seen: Optional[int] = None
    max_ts_seen = 0

    observed_event_users: set[int] = set()
    # Dynamic boolean bitmap for exact global distinct positive artist_ids (~4 MB for 4M artists)
    artist_bitmap = np.zeros(4_194_304, dtype=bool)
    overflow_artists: set[int] = set()

    matched_raw_events = 0
    acc_keys: List[np.ndarray] = []
    acc_counts: List[np.ndarray] = []
    prev_last_row: Optional[Tuple[int, int, int, int, int]] = None

    peak_os_rss_mb = 0.0
    peak_py_traced_mb = 0.0
    chunks_processed = 0

    try:
        reader: Iterator[pd.DataFrame] = pd.read_csv(
            stream_handle,
            sep="\t",
            quoting=csv.QUOTE_NONE,
            engine="c",
            chunksize=chunk_rows,
            dtype={
                "user_id": "Int64",
                "artist_id": "Int64",
                "album_id": "Int64",
                "track_id": "Int64",
                "timestamp": "Int64",
            },
        )
        for chunk_df in reader:
            chunks_processed += 1
            if chunks_processed == 1 and list(chunk_df.columns) != expected_cols:
                raise ValueError(
                    f"Unexpected events.tsv columns: {list(chunk_df.columns)} (expected {expected_cols})"
                )

            n_c = len(chunk_df)
            if n_c == 0:
                continue
            total_raw_events += n_c

            na_counts = chunk_df.isna().sum()
            any_na_user_artist = False
            for col_name in expected_cols:
                c_na = int(na_counts[col_name])
                if c_na > 0:
                    missing_values_by_column[col_name] += c_na
                    if col_name in ("user_id", "artist_id"):
                        any_na_user_artist = True

            if any_na_user_artist:
                ua_na_mask = chunk_df["user_id"].isna() | chunk_df["artist_id"].isna()
                rows_with_missing_user_or_artist += int(ua_na_mask.sum())
                chunk_df = chunk_df.loc[~ua_na_mask]
                if len(chunk_df) == 0:
                    continue

            u_arr = chunk_df["user_id"].to_numpy(dtype=np.int64, na_value=-1)
            a_arr = chunk_df["artist_id"].to_numpy(dtype=np.int64, na_value=-1)
            alb_arr = chunk_df["album_id"].to_numpy(dtype=np.int64, na_value=-1)
            trk_arr = chunk_df["track_id"].to_numpy(dtype=np.int64, na_value=-1)
            ts_arr = chunk_df["timestamp"].to_numpy(dtype=np.int64, na_value=-1)

            negative_sentinel_album_rows += int((alb_arr < 0).sum())
            negative_sentinel_track_rows += int((trk_arr < 0).sum())
            bad_mask = (u_arr <= 0) | (a_arr <= 0)
            n_bad = int(bad_mask.sum())
            invalid_id_rows += n_bad
            non_positive_timestamp_rows += int((ts_arr <= 0).sum())

            # Adjacent exact 5-tuple duplicate check (within chunk + across boundary)
            if prev_last_row is not None and len(u_arr) > 0:
                if (
                    int(u_arr[0]) == prev_last_row[0]
                    and int(a_arr[0]) == prev_last_row[1]
                    and int(alb_arr[0]) == prev_last_row[2]
                    and int(trk_arr[0]) == prev_last_row[3]
                    and int(ts_arr[0]) == prev_last_row[4]
                ):
                    adjacent_exact_5tuple_duplicates += 1
            if len(u_arr) > 1:
                adj_dup = (
                    (u_arr[1:] == u_arr[:-1])
                    & (a_arr[1:] == a_arr[:-1])
                    & (alb_arr[1:] == alb_arr[:-1])
                    & (trk_arr[1:] == trk_arr[:-1])
                    & (ts_arr[1:] == ts_arr[:-1])
                )
                adjacent_exact_5tuple_duplicates += int(adj_dup.sum())
            if len(u_arr) > 0:
                prev_last_row = (
                    int(u_arr[-1]),
                    int(a_arr[-1]),
                    int(alb_arr[-1]),
                    int(trk_arr[-1]),
                    int(ts_arr[-1]),
                )

            if n_bad > 0:
                valid_idx = ~bad_mask
                u_arr = u_arr[valid_idx]
                a_arr = a_arr[valid_idx]
                ts_arr = ts_arr[valid_idx]
                if len(u_arr) == 0:
                    continue

            c_u_min, c_u_max = int(u_arr.min()), int(u_arr.max())
            c_a_min, c_a_max = int(a_arr.min()), int(a_arr.max())
            c_t_min, c_t_max = int(ts_arr.min()), int(ts_arr.max())
            min_uid_seen = c_u_min if min_uid_seen is None else min(min_uid_seen, c_u_min)
            max_uid_seen = max(max_uid_seen, c_u_max)
            min_aid_seen = c_a_min if min_aid_seen is None else min(min_aid_seen, c_a_min)
            max_aid_seen = max(max_aid_seen, c_a_max)
            min_ts_seen = c_t_min if min_ts_seen is None else min(min_ts_seen, c_t_min)
            max_ts_seen = max(max_ts_seen, c_t_max)

            observed_event_users.update(np.unique(u_arr).tolist())

            if c_a_max < 100_000_000:
                if c_a_max >= len(artist_bitmap):
                    new_len = max(c_a_max + 1, len(artist_bitmap) * 2)
                    grown = np.zeros(new_len, dtype=bool)
                    grown[: len(artist_bitmap)] = artist_bitmap
                    artist_bitmap = grown
                artist_bitmap[a_arr] = True
            else:
                in_bmp = a_arr < len(artist_bitmap)
                artist_bitmap[a_arr[in_bmp]] = True
                overflow_artists.update(np.unique(a_arr[~in_bmp]).tolist())

            # Filter chunk strictly to verified social-network users via binary search
            pos = np.searchsorted(social_sorted_uids, u_arr)
            in_bounds = pos < len(social_sorted_uids)
            matched_mask = np.zeros(len(u_arr), dtype=bool)
            matched_mask[in_bounds] = social_sorted_uids[pos[in_bounds]] == u_arr[in_bounds]

            if matched_mask.any():
                u_pos_m = pos[matched_mask]
                a_m = a_arr[matched_mask]
                matched_raw_events += int(len(a_m))
                if int(a_m.max()) >= (1 << 32):
                    raise ValueError(
                        f"artist_id {int(a_m.max())} exceeds 32-bit packing bound; requires 128-bit key."
                    )
                packed = (u_pos_m.astype(np.uint64) << np.uint64(32)) | a_m.astype(np.uint64)
                uk, uc = np.unique(packed, return_counts=True)
                acc_keys.append(uk)
                acc_counts.append(uc.astype(np.int64))

            if len(acc_keys) >= 8:
                ck, cc = _compact_packed_counts(acc_keys, acc_counts)
                acc_keys = [ck]
                acc_counts = [cc]

            mem = get_process_memory_mb()
            peak_os_rss_mb = max(peak_os_rss_mb, mem["os_peak_rss_mb"], mem["os_current_rss_mb"])
            peak_py_traced_mb = max(peak_py_traced_mb, mem["python_traced_peak_mb"])

            if chunks_processed % 15 == 0:
                print(
                    f"  [STREAM] Processed {total_raw_events:,} events ({chunks_processed} chunks) "
                    f"| matched_events={matched_raw_events:,} | RSS={mem['os_current_rss_mb']:.1f} MB "
                    f"(peak={peak_os_rss_mb:.1f} MB)",
                    flush=True,
                )
    finally:
        if proc is not None:
            if proc.stdout:
                proc.stdout.close()
            stderr_bytes = proc.stderr.read() if proc.stderr else b""
            if proc.stderr:
                proc.stderr.close()
            ret = proc.wait()
            if ret != 0:
                raise RuntimeError(
                    f"tar stream exited with code {ret}: {stderr_bytes.decode('utf-8', errors='replace').strip()}"
                )
        if tf_obj is not None:
            tf_obj.close()

    final_keys, final_counts = _compact_packed_counts(acc_keys, acc_counts)
    del acc_keys, acc_counts

    u_pos_final = (final_keys >> np.uint64(32)).astype(np.int64)
    orig_uids_final = social_sorted_uids[u_pos_final]
    orig_aids_final = (final_keys & np.uint64(0xFFFFFFFF)).astype(np.int64)

    matched_user_artists_df = (
        pd.DataFrame(
            {
                "userID": orig_uids_final,
                "artistID": orig_aids_final,
                "weight": final_counts.astype(np.int64),
            }
        )
        .sort_values(["userID", "artistID"], kind="mergesort")
        .reset_index(drop=True)
    )

    global_distinct_artists = int(artist_bitmap.sum()) + len(overflow_artists)
    del artist_bitmap

    cultural_uid_set = set(cultural_sorted_uids.tolist())
    social_uid_set = set(social_sorted_uids.tolist())
    matched_event_users = observed_event_users & social_uid_set
    users_in_users_tsv_without_events = cultural_uid_set - observed_event_users
    events_users_missing_from_users_tsv = observed_event_users - cultural_uid_set

    elapsed_s = time.perf_counter() - t0
    mem_end = get_process_memory_mb()
    peak_os_rss_mb = max(peak_os_rss_mb, mem_end["os_peak_rss_mb"])

    events_audit = {
        "archive_path": str(events_tar_gz_path.relative_to(PROJECT_ROOT)) if events_tar_gz_path.is_relative_to(PROJECT_ROOT) else str(events_tar_gz_path),
        "compressed_size_bytes": int(events_tar_gz_path.stat().st_size),
        "tar_member_name": member_name,
        "uncompressed_size_bytes": member_uncompressed_bytes,
        "decompression_backend": decompression_backend,
        "chunk_rows": int(chunk_rows),
        "chunks_processed": int(chunks_processed),
        "columns": expected_cols,
        "dtypes": {c: "int64" for c in expected_cols},
        "missing_values_by_column": missing_values_by_column,
        "rows_with_missing_user_or_artist_excluded": int(rows_with_missing_user_or_artist),
        "total_raw_listening_events": int(total_raw_events),
        "invalid_non_positive_id_rows_excluded": int(invalid_id_rows),
        "negative_sentinel_album_id_rows": int(negative_sentinel_album_rows),
        "negative_sentinel_track_id_rows": int(negative_sentinel_track_rows),
        "non_positive_timestamp_rows_observed": int(non_positive_timestamp_rows),
        "adjacent_exact_5tuple_duplicate_event_rows": int(adjacent_exact_5tuple_duplicates),
        "duplicate_event_aggregation_policy": (
            "All valid listening events (user_id, artist_id) are aggregated by exact event count "
            "into play_count(u, a), matching LFM-1b UAM and HetRec 2011 play-count semantics."
        ),
        "min_user_id_in_events": int(min_uid_seen or 0),
        "max_user_id_in_events": int(max_uid_seen),
        "min_artist_id_in_events": int(min_aid_seen or 0),
        "max_artist_id_in_events": int(max_aid_seen),
        "min_timestamp_in_events": int(min_ts_seen or 0),
        "max_timestamp_in_events": int(max_ts_seen),
        "global_distinct_users_in_events_tsv": int(len(observed_event_users)),
        "global_distinct_artists_in_events_tsv": int(global_distinct_artists),
        "users_in_users_tsv_with_zero_events": int(len(users_in_users_tsv_without_events)),
        "users_in_events_missing_from_users_tsv": int(len(events_users_missing_from_users_tsv)),
        "event_level_user_id_matching": {
            "total_listening_history_users_with_events": int(len(observed_event_users)),
            "total_social_network_users": int(len(social_uid_set)),
            "matched_users_with_events": int(len(matched_event_users)),
            "matched_metadata_users_with_zero_events": int(
                len((cultural_uid_set & social_uid_set) - matched_event_users)
            ),
            "unmatched_listening_history_users_with_events": int(
                len(observed_event_users - social_uid_set)
            ),
            "unmatched_social_network_users_no_events": int(
                len(social_uid_set - observed_event_users)
            ),
        },
        "matched_social_cohort_before_k1": {
            "matched_users_with_events": int(matched_user_artists_df["userID"].nunique()),
            "raw_listening_events_for_matched_users": int(matched_raw_events),
            "aggregated_unique_user_artist_interactions": int(len(matched_user_artists_df)),
            "distinct_artists_in_matched_users": int(matched_user_artists_df["artistID"].nunique()),
        },
        "streaming_elapsed_seconds": round(elapsed_s, 3),
        "streaming_peak_os_rss_mb": round(peak_os_rss_mb, 2),
        "streaming_peak_python_traced_mb": round(peak_py_traced_mb, 2),
    }
    return matched_user_artists_df, events_audit


def fast_deterministic_per_user_split(
    interactions_df: pd.DataFrame,
    test_ratio: float = OUTER_TEST_RATIO,
    base_seed: int = RANDOM_SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Vectorized equivalent of ``src.preprocessing.deterministic_per_user_split``.

    Uses the exact same per-user RNG ``np.random.default_rng(base_seed + original_userID)``,
    same ``[userID, artistID]`` mergesort pre-ordering, and same half-up rounding rule
    ``compute_split_test_size``, producing bit-for-bit identical ``train_df`` and ``test_df``
    without allocating thousands of intermediate DataFrames.
    """
    ordered = interactions_df.sort_values(
        ["userID", "artistID"], kind="mergesort"
    ).reset_index(drop=True)

    u_col = ordered["userID"].to_numpy(dtype=np.int64, copy=False)
    a_col = ordered["artistID"].to_numpy(dtype=np.int64, copy=False)
    unique_uids, start_indices, counts = np.unique(
        u_col, return_index=True, return_counts=True
    )

    is_test_mask = np.zeros(len(ordered), dtype=bool)
    min_train_u: Optional[int] = None
    max_train_u = 0
    min_test_u: Optional[int] = None
    max_test_u = 0

    for uid, start, n_u in zip(
        unique_uids.tolist(), start_indices.tolist(), counts.tolist()
    ):
        n_test = compute_split_test_size(int(n_u), test_ratio)
        n_train = int(n_u) - n_test

        seed_u = int(base_seed) + int(uid)
        rng_u = np.random.default_rng(seed_u)
        perm = rng_u.permutation(int(n_u))
        is_test_mask[start + perm[:n_test]] = True

        min_train_u = n_train if min_train_u is None else min(min_train_u, n_train)
        max_train_u = max(max_train_u, n_train)
        min_test_u = n_test if min_test_u is None else min(min_test_u, n_test)
        max_test_u = max(max_test_u, n_test)

    train_df = ordered.loc[~is_test_mask].reset_index(drop=True)
    test_df = ordered.loc[is_test_mask].reset_index(drop=True)

    # Zero-overlap check in compact 64-bit integer space
    uid_pos_tr = np.searchsorted(unique_uids, train_df["userID"].to_numpy(dtype=np.int64))
    uid_pos_te = np.searchsorted(unique_uids, test_df["userID"].to_numpy(dtype=np.int64))
    if int(a_col.max()) >= (1 << 32):
        raise ValueError("artistID exceeds 32-bit packing limit in overlap check.")
    tr_packed = (uid_pos_tr.astype(np.uint64) << np.uint64(32)) | train_df[
        "artistID"
    ].to_numpy(dtype=np.uint64)
    te_packed = (uid_pos_te.astype(np.uint64) << np.uint64(32)) | test_df[
        "artistID"
    ].to_numpy(dtype=np.uint64)
    overlap = int(len(np.intersect1d(tr_packed, te_packed, assume_unique=False)))
    if overlap != 0:
        raise AssertionError(f"Split leakage detected: {overlap} overlapping pairs!")
    if len(train_df) + len(test_df) != len(ordered):
        raise AssertionError("Interaction count mismatch after per-user split!")

    split_meta = {
        "base_seed": int(base_seed),
        "seed_formula": f"{int(base_seed)} + original_userID",
        "uses_global_rng": False,
        "test_ratio_target": float(test_ratio),
        "rounding_rule": "max(1, min(n_u - 1, floor(test_ratio * n_u + 0.5)))",
        "num_users": int(len(unique_uids)),
        "train_interactions": int(len(train_df)),
        "test_interactions": int(len(test_df)),
        "actual_train_ratio_pct": round(100.0 * len(train_df) / len(ordered), 4),
        "actual_test_ratio_pct": round(100.0 * len(test_df) / len(ordered), 4),
        "min_train_per_user": int(min_train_u or 0),
        "max_train_per_user": int(max_train_u),
        "min_test_per_user": int(min_test_u or 0),
        "max_test_per_user": int(max_test_u),
        "overlap_pairs": overlap,
    }
    return train_df, test_df, split_meta


def _distribution_summary(values: np.ndarray) -> Dict[str, float]:
    if len(values) == 0:
        return {}
    arr = values.astype(np.float64)
    return {
        "count": int(len(arr)),
        "min": float(np.min(arr)),
        "p10": round(float(np.percentile(arr, 10)), 2),
        "p25": round(float(np.percentile(arr, 25)), 2),
        "median": round(float(np.median(arr)), 2),
        "mean": round(float(np.mean(arr)), 4),
        "std": round(float(np.std(arr)), 4),
        "p75": round(float(np.percentile(arr, 75)), 2),
        "p90": round(float(np.percentile(arr, 90)), 2),
        "p99": round(float(np.percentile(arr, 99)), 2),
        "max": float(np.max(arr)),
    }


def _directory_disk_usage_bytes(directory: Path) -> Dict[str, Any]:
    files_info: Dict[str, int] = {}
    total = 0
    if directory.exists():
        for p in sorted(directory.rglob("*")):
            if p.is_file() and p.name != ".gitkeep":
                sz = int(p.stat().st_size)
                files_info[str(p.relative_to(directory))] = sz
                total += sz
    return {
        "total_bytes": total,
        "total_mb": round(total / (1024.0 * 1024.0), 2),
        "files": files_info,
    }


def run_phase08_lfm1b_preparation(
    raw_dir: Path = LFM1B_RAW_DIR,
    output_dir: Path = LFM1B_PROCESSED_DIR,
    min_interactions: int = MIN_USER_INTERACTIONS,
    outer_test_ratio: float = OUTER_TEST_RATIO,
    inner_val_ratio: float = INNER_VAL_RATIO,
    base_seed: int = RANDOM_SEED,
    inner_seed_offset: int = LFM1B_INNER_VAL_SEED_OFFSET,
    chunk_rows: int = DEFAULT_STREAM_CHUNK_ROWS,
    prefer_system_tar: bool = True,
    save_artifacts: bool = True,
) -> Dict[str, Any]:
    """Execute the complete, leakage-free Phase 8 LFM-1b data preparation pipeline."""
    raw_dir = Path(raw_dir)
    output_dir = Path(output_dir)

    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()

    t_pipeline_start = time.perf_counter()
    stage_timings: Dict[str, float] = {}

    # 1. Inspect social archive & users.tsv and determine verified social user IDs
    t0 = time.perf_counter()
    social_friends_df, social_sorted_uids, cultural_sorted_uids, social_users_audit = (
        inspect_social_and_user_tables(
            social_zip_path=raw_dir / "LFM-1b_social.zip",
            cultural_users_tsv_path=raw_dir / "users.tsv",
        )
    )
    stage_timings["inspect_social_and_user_tables_s"] = round(time.perf_counter() - t0, 3)

    # 2. Stream events.tar.gz and aggregate (userID, artistID) -> weight (play_count)
    t0 = time.perf_counter()
    matched_ua_df, events_audit = stream_and_aggregate_events_tar_gz(
        events_tar_gz_path=raw_dir / "events.tar.gz",
        social_sorted_uids=social_sorted_uids,
        cultural_sorted_uids=cultural_sorted_uids,
        chunk_rows=chunk_rows,
        prefer_system_tar=prefer_system_tar,
    )
    stage_timings["stream_and_aggregate_events_s"] = round(time.perf_counter() - t0, 3)

    # 3. Apply K1 user interaction filtering (min_interactions >= 5 unique artists)
    t0 = time.perf_counter()
    user_artist_counts_before = matched_ua_df.groupby("userID", sort=True)["artistID"].size()
    user_event_sums_before = matched_ua_df.groupby("userID", sort=True)["weight"].sum()

    eligible_mask_series = user_artist_counts_before >= int(min_interactions)
    active_user_ids = [int(u) for u in user_artist_counts_before[eligible_mask_series].index.tolist()]
    excluded_low_interaction_series = user_artist_counts_before[~eligible_mask_series]

    # Also account for metadata-matched social users (users.tsv cap social) who had 0 events in events.tsv
    metadata_matched_set = set(cultural_sorted_uids.tolist()) & set(social_sorted_uids.tolist())
    event_matched_set = set(user_artist_counts_before.index.astype(int).tolist())
    zero_event_matched_uids = sorted(metadata_matched_set - event_matched_set)

    active_uid_arr = np.array(active_user_ids, dtype=np.int64)
    in_active_mask = np.isin(matched_ua_df["userID"].to_numpy(dtype=np.int64), active_uid_arr)
    filtered_ua = matched_ua_df.loc[in_active_mask].reset_index(drop=True)

    user_artist_counts_after = filtered_ua.groupby("userID", sort=True)["artistID"].size().to_numpy()
    user_event_sums_after = filtered_ua.groupby("userID", sort=True)["weight"].sum().to_numpy()

    n_users_after = int(len(active_user_ids))
    n_artists_after = int(filtered_ua["artistID"].nunique())
    n_interactions_after = int(len(filtered_ua))
    full_filtered_density = (
        n_interactions_after / float(n_users_after * n_artists_after)
        if (n_users_after and n_artists_after)
        else 0.0
    )

    filter_stats = {
        "min_interactions_threshold": int(min_interactions),
        "matched_users_metadata_level_before_events": int(len(metadata_matched_set)),
        "matched_users_with_zero_events_excluded": int(len(zero_event_matched_uids)),
        "zero_event_matched_user_ids": zero_event_matched_uids,
        "matched_users_with_events_before_k1": int(len(user_artist_counts_before)),
        "matched_users_with_1_to_4_artists_excluded": int(len(excluded_low_interaction_series)),
        "low_interaction_excluded_user_ids_and_counts": {
            str(int(k)): int(v) for k, v in excluded_low_interaction_series.items()
        },
        "users_after_filtering": n_users_after,
        "users_retained_from_metadata_matched_pct": round(
            100.0 * n_users_after / max(1, len(metadata_matched_set)), 4
        ),
        "users_retained_from_event_matched_pct": round(
            100.0 * n_users_after / max(1, len(user_artist_counts_before)), 4
        ),
        "raw_listening_events_global_before_filtering": int(
            events_audit["total_raw_listening_events"]
        ),
        "raw_listening_events_matched_before_k1": int(user_event_sums_before.sum()),
        "raw_listening_events_after_filtering": int(filtered_ua["weight"].sum()),
        "aggregated_interactions_matched_before_k1": int(len(matched_ua_df)),
        "aggregated_interactions_after_filtering": n_interactions_after,
        "aggregated_interactions_removed_by_k1": int(len(matched_ua_df) - n_interactions_after),
        "distinct_artists_global_before_filtering": int(
            events_audit["global_distinct_artists_in_events_tsv"]
        ),
        "distinct_artists_matched_before_k1": int(matched_ua_df["artistID"].nunique()),
        "distinct_artists_after_filtering": n_artists_after,
        "filtered_user_artist_matrix_shape": [n_users_after, n_artists_after],
        "filtered_user_artist_matrix_density_pct": round(full_filtered_density * 100.0, 6),
        "filtered_user_artist_matrix_sparsity_pct": round(
            (1.0 - full_filtered_density) * 100.0, 6
        ),
        "artists_per_user_distribution_after_filtering": _distribution_summary(
            user_artist_counts_after
        ),
        "raw_listening_events_per_user_distribution_after_filtering": _distribution_summary(
            user_event_sums_after
        ),
        "play_count_per_interaction_distribution_after_filtering": _distribution_summary(
            filtered_ua["weight"].to_numpy(dtype=np.int64)
        ),
    }
    del matched_ua_df
    stage_timings["k1_filtering_s"] = round(time.perf_counter() - t0, 3)

    # 4. Deterministic per-user outer train/test and inner subtrain/val splits
    t0 = time.perf_counter()
    max_uid = int(filtered_ua["userID"].max())
    min_uid = int(filtered_ua["userID"].min())
    inner_base_seed = int(base_seed) + int(inner_seed_offset)
    if (int(base_seed) + max_uid) >= (inner_base_seed + min_uid):
        raise ValueError(
            f"Outer ({base_seed}+max_uid={base_seed+max_uid}) and inner "
            f"({inner_base_seed}+min_uid={inner_base_seed+min_uid}) seed ranges overlap!"
        )

    outer_train_raw, outer_test_raw, outer_split_meta = fast_deterministic_per_user_split(
        filtered_ua, test_ratio=outer_test_ratio, base_seed=base_seed
    )
    subtrain_raw, val_raw, inner_split_meta = fast_deterministic_per_user_split(
        outer_train_raw, test_ratio=inner_val_ratio, base_seed=inner_base_seed
    )

    # Verify strict disjointness between validation and outer_test in packed 64-bit space
    val_u_pos = np.searchsorted(active_uid_arr, val_raw["userID"].to_numpy(dtype=np.int64))
    te_u_pos = np.searchsorted(active_uid_arr, outer_test_raw["userID"].to_numpy(dtype=np.int64))
    val_packed = (val_u_pos.astype(np.uint64) << np.uint64(32)) | val_raw["artistID"].to_numpy(
        dtype=np.uint64
    )
    te_packed = (te_u_pos.astype(np.uint64) << np.uint64(32)) | outer_test_raw[
        "artistID"
    ].to_numpy(dtype=np.uint64)
    if len(np.intersect1d(val_packed, te_packed, assume_unique=False)) != 0:
        raise AssertionError("Leakage detected: validation overlaps outer_test!")
    del val_packed, te_packed
    stage_timings["deterministic_splits_s"] = round(time.perf_counter() - t0, 3)

    # 5. Contiguous ID mappings & training-only artist vocabularies (K2; NO invented artist names)
    t0 = time.perf_counter()
    user_id_to_idx: Dict[int, int] = {uid: idx for idx, uid in enumerate(active_user_ids)}

    outer_train_artist_arr = np.unique(outer_train_raw["artistID"].to_numpy(dtype=np.int64))
    subtrain_artist_arr = np.unique(subtrain_raw["artistID"].to_numpy(dtype=np.int64))
    n_users = len(active_user_ids)
    n_outer_artists = int(len(outer_train_artist_arr))
    n_subtrain_artists = int(len(subtrain_artist_arr))

    def _map_sorted_ids(sorted_keys: np.ndarray, values: np.ndarray) -> np.ndarray:
        idx = np.searchsorted(sorted_keys, values)
        valid = (idx < len(sorted_keys))
        matched = np.zeros(len(values), dtype=bool)
        matched[valid] = sorted_keys[idx[valid]] == values[valid]
        return np.where(matched, idx, -1).astype(np.int64)

    outer_train_df = pd.DataFrame(
        {
            "user_idx": _map_sorted_ids(active_uid_arr, outer_train_raw["userID"].to_numpy(dtype=np.int64)),
            "artist_idx": _map_sorted_ids(outer_train_artist_arr, outer_train_raw["artistID"].to_numpy(dtype=np.int64)),
            "original_userID": outer_train_raw["userID"].to_numpy(dtype=np.int64),
            "original_artistID": outer_train_raw["artistID"].to_numpy(dtype=np.int64),
            "weight": outer_train_raw["weight"].to_numpy(dtype=np.int64),
            "log1p_weight": np.log1p(outer_train_raw["weight"].to_numpy(dtype=np.float64)),
        }
    )

    te_artist_idx = _map_sorted_ids(
        outer_train_artist_arr, outer_test_raw["artistID"].to_numpy(dtype=np.int64)
    )
    outer_test_df = pd.DataFrame(
        {
            "user_idx": _map_sorted_ids(active_uid_arr, outer_test_raw["userID"].to_numpy(dtype=np.int64)),
            "artist_idx": te_artist_idx,
            "original_userID": outer_test_raw["userID"].to_numpy(dtype=np.int64),
            "original_artistID": outer_test_raw["artistID"].to_numpy(dtype=np.int64),
            "weight": outer_test_raw["weight"].to_numpy(dtype=np.int64),
            "log1p_weight": np.log1p(outer_test_raw["weight"].to_numpy(dtype=np.float64)),
            "is_warm_item": (te_artist_idx >= 0),
        }
    )

    subtrain_df = pd.DataFrame(
        {
            "user_idx": _map_sorted_ids(active_uid_arr, subtrain_raw["userID"].to_numpy(dtype=np.int64)),
            "subtrain_artist_idx": _map_sorted_ids(subtrain_artist_arr, subtrain_raw["artistID"].to_numpy(dtype=np.int64)),
            "original_userID": subtrain_raw["userID"].to_numpy(dtype=np.int64),
            "original_artistID": subtrain_raw["artistID"].to_numpy(dtype=np.int64),
            "weight": subtrain_raw["weight"].to_numpy(dtype=np.int64),
            "log1p_weight": np.log1p(subtrain_raw["weight"].to_numpy(dtype=np.float64)),
        }
    )

    val_artist_idx = _map_sorted_ids(
        subtrain_artist_arr, val_raw["artistID"].to_numpy(dtype=np.int64)
    )
    val_df = pd.DataFrame(
        {
            "user_idx": _map_sorted_ids(active_uid_arr, val_raw["userID"].to_numpy(dtype=np.int64)),
            "subtrain_artist_idx": val_artist_idx,
            "original_userID": val_raw["userID"].to_numpy(dtype=np.int64),
            "original_artistID": val_raw["artistID"].to_numpy(dtype=np.int64),
            "weight": val_raw["weight"].to_numpy(dtype=np.int64),
            "log1p_weight": np.log1p(val_raw["weight"].to_numpy(dtype=np.float64)),
            "is_warm_subtrain": (val_artist_idx >= 0),
        }
    )

    del outer_train_raw, outer_test_raw, subtrain_raw, val_raw

    # Sparse CSR interaction matrices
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

    # Friendship network matrices over final filtered user population
    friends_active_df, friendship_adj, friendship_row_norm, social_meta = (
        build_friendship_matrices(social_friends_df, user_id_to_idx)
    )
    # Fix raw edge count fields in social_meta to reflect single-row canonical input accurately
    raw_undirected_total = int(social_users_audit["social_ties_txt"]["unique_undirected_edges"])
    matched_undirected_before_k1 = int(
        social_users_audit["metadata_table_user_id_matching"]["valid_undirected_edges_metadata_level"]
    )
    social_meta["original_social_undirected_edges"] = raw_undirected_total
    social_meta["valid_undirected_edges_after_user_matching"] = matched_undirected_before_k1
    social_meta["edges_dropped_due_to_user_filter"] = (
        matched_undirected_before_k1 - int(social_meta["active_undirected_edges"])
    )

    outer_has_signal = _compute_usable_social_signal_mask(
        friendship_row_norm, outer_train_matrix
    )
    subtrain_has_signal = _compute_usable_social_signal_mask(
        friendship_row_norm, subtrain_matrix
    )
    active_degrees = np.asarray(friendship_adj.sum(axis=1)).ravel().astype(int)

    # Vectorized artist & warm/cold mapping tables (NO invented artist names -> empty string "")
    outer_artist_agg = outer_train_df.groupby("artist_idx", sort=True).agg(
        train_unique_listeners=("user_idx", "size"),
        train_sum_weight=("weight", "sum"),
        train_sum_log1p_weight=("log1p_weight", "sum"),
    )
    artist_mapping_outer_df = pd.DataFrame(
        {
            "artist_idx": np.arange(n_outer_artists, dtype=np.int64),
            "original_artistID": outer_train_artist_arr,
            "artist_name": np.full(n_outer_artists, "", dtype=object),
            "train_unique_listeners": outer_artist_agg["train_unique_listeners"].to_numpy(dtype=np.int64),
            "train_sum_weight": outer_artist_agg["train_sum_weight"].to_numpy(dtype=np.int64),
            "train_sum_log1p_weight": np.round(
                outer_artist_agg["train_sum_log1p_weight"].to_numpy(dtype=np.float64), 6
            ),
        }
    )

    sub_artist_listeners = (
        subtrain_df.groupby("subtrain_artist_idx", sort=True)["user_idx"].size().to_numpy(dtype=np.int64)
    )
    artist_mapping_subtrain_df = pd.DataFrame(
        {
            "subtrain_artist_idx": np.arange(n_subtrain_artists, dtype=np.int64),
            "original_artistID": subtrain_artist_arr,
            "artist_name": np.full(n_subtrain_artists, "", dtype=object),
            "subtrain_unique_listeners": sub_artist_listeners,
        }
    )

    te_artist_occ = outer_test_df.groupby("original_artistID", sort=True)["user_idx"].size()
    te_unique_aids = te_artist_occ.index.to_numpy(dtype=np.int64)
    te_mapped_aidx = _map_sorted_ids(outer_train_artist_arr, te_unique_aids)
    te_is_warm = te_mapped_aidx >= 0
    te_tr_listeners = np.where(
        te_is_warm,
        artist_mapping_outer_df["train_unique_listeners"].to_numpy(dtype=np.int64)[
            np.maximum(te_mapped_aidx, 0)
        ],
        0,
    )
    warm_cold_outer_df = pd.DataFrame(
        {
            "original_artistID": te_unique_aids,
            "artist_name": np.full(len(te_unique_aids), "", dtype=object),
            "is_warm_item": te_is_warm,
            "artist_idx": te_mapped_aidx,
            "outer_train_listeners": te_tr_listeners.astype(np.int64),
            "outer_test_occurrences": te_artist_occ.to_numpy(dtype=np.int64),
        }
    )

    # Vectorized per-user mapping & split profile table
    raw_u_cnt = np.bincount(
        _map_sorted_ids(active_uid_arr, filtered_ua["userID"].to_numpy(dtype=np.int64)),
        minlength=n_users,
    )
    tr_u_cnt = np.bincount(outer_train_df["user_idx"].to_numpy(dtype=np.int64), minlength=n_users)
    te_u_cnt = np.bincount(outer_test_df["user_idx"].to_numpy(dtype=np.int64), minlength=n_users)
    te_warm_u_cnt = np.bincount(
        outer_test_df.loc[outer_test_df["is_warm_item"], "user_idx"].to_numpy(dtype=np.int64),
        minlength=n_users,
    )
    sub_u_cnt = np.bincount(subtrain_df["user_idx"].to_numpy(dtype=np.int64), minlength=n_users)
    val_u_cnt = np.bincount(val_df["user_idx"].to_numpy(dtype=np.int64), minlength=n_users)
    val_warm_u_cnt = np.bincount(
        val_df.loc[val_df["is_warm_subtrain"], "user_idx"].to_numpy(dtype=np.int64),
        minlength=n_users,
    )
    del filtered_ua

    subgroups_outer = [
        classify_friend_subgroup(int(active_degrees[i]), bool(outer_has_signal[i]))
        for i in range(n_users)
    ]
    user_mapping_df = pd.DataFrame(
        {
            "user_idx": np.arange(n_users, dtype=np.int64),
            "original_userID": active_uid_arr,
            "raw_artist_count": raw_u_cnt.astype(np.int64),
            "outer_train_count": tr_u_cnt.astype(np.int64),
            "outer_test_count": te_u_cnt.astype(np.int64),
            "outer_test_warm_count": te_warm_u_cnt.astype(np.int64),
            "outer_test_cold_count": (te_u_cnt - te_warm_u_cnt).astype(np.int64),
            "subtrain_count": sub_u_cnt.astype(np.int64),
            "val_count": val_u_cnt.astype(np.int64),
            "val_warm_count": val_warm_u_cnt.astype(np.int64),
            "val_cold_count": (val_u_cnt - val_warm_u_cnt).astype(np.int64),
            "active_friend_count": active_degrees.astype(np.int64),
            "has_usable_outer_social_signal": outer_has_signal.astype(bool),
            "has_usable_subtrain_social_signal": subtrain_has_signal.astype(bool),
            "friend_subgroup_outer": subgroups_outer,
            "in_outer_eval": (te_warm_u_cnt >= 1),
            "in_val_eval": (val_warm_u_cnt >= 1),
        }
    )
    stage_timings["mappings_and_matrices_s"] = round(time.perf_counter() - t0, 3)

    # Warm/cold & matrix statistics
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
    outer_subgroup_counts = eval_outer_users["friend_subgroup_outer"].value_counts().to_dict()

    warm_cold_stats = {
        "outer_test": {
            "total_test_interactions": n_outer_test_total,
            "warm_test_interactions": n_outer_test_warm,
            "warm_test_interactions_pct": round(100.0 * n_outer_test_warm / n_outer_test_total, 4),
            "cold_test_interactions": n_outer_test_cold,
            "cold_test_interactions_pct": round(100.0 * n_outer_test_cold / n_outer_test_total, 4),
            "distinct_test_artists_total": int(len(warm_cold_outer_df)),
            "distinct_test_artists_warm": n_outer_test_unique_warm,
            "distinct_test_artists_cold": n_outer_test_unique_cold,
            "distinct_test_artists_cold_pct": round(
                100.0 * n_outer_test_unique_cold / max(1, len(warm_cold_outer_df)), 4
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
            "outer_eval_users_with_ge_10_warm_items": int(
                (eval_outer_users["outer_test_warm_count"] >= 10).sum()
            ),
            "mean_warm_test_items_per_eval_user": round(
                float(eval_outer_users["outer_test_warm_count"].mean()), 4
            ),
            "median_warm_test_items_per_eval_user": float(
                eval_outer_users["outer_test_warm_count"].median()
            ),
            "theoretical_max_precision_at_10_warm": round(
                float((np.minimum(eval_outer_users["outer_test_warm_count"], 10) / 10.0).mean()),
                6,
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

    social_meta.update(
        {
            "active_users_with_usable_outer_social_signal": int(outer_has_signal.sum()),
            "active_users_without_usable_outer_social_signal": int((~outer_has_signal).sum()),
            "active_users_with_usable_subtrain_social_signal": int(subtrain_has_signal.sum()),
            "active_users_without_usable_subtrain_social_signal": int((~subtrain_has_signal).sum()),
            "outer_eval_c3_subgroups": {
                "1-3_friends": int(outer_subgroup_counts.get("1-3_friends", 0)),
                "4-15_friends": int(outer_subgroup_counts.get("4-15_friends", 0)),
                "16+_friends": int(outer_subgroup_counts.get("16+_friends", 0)),
                "no_usable_social_signal": int(
                    outer_subgroup_counts.get("no_usable_social_signal", 0)
                ),
            },
            "isolation_interpretation_note": (
                "Users with 0 active friends in the filtered cohort may reflect incomplete "
                "social crawl / country-track coverage rather than proof of having zero friends on Last.fm."
            ),
        }
    )

    def _mat_info(mat: sparse.csr_matrix, name: str) -> Dict[str, Any]:
        nr, nc = mat.shape
        tot = nr * nc
        nnz = int(mat.nnz)
        dens = nnz / float(tot) if tot else 0.0
        mem_b = int(mat.data.nbytes + mat.indices.nbytes + mat.indptr.nbytes)
        return {
            "name": name,
            "shape": [int(nr), int(nc)],
            "nnz": nnz,
            "density_pct": round(dens * 100.0, 6),
            "sparsity_pct": round((1.0 - dens) * 100.0, 6),
            "csr_memory_mb": round(mem_b / (1024.0 * 1024.0), 3),
            "min_nonzero_value": round(float(mat.data.min()), 6) if nnz else 0.0,
            "median_nonzero_value": round(float(np.median(mat.data)), 6) if nnz else 0.0,
            "mean_nonzero_value": round(float(mat.data.mean()), 6) if nnz else 0.0,
            "max_nonzero_value": round(float(mat.data.max()), 6) if nnz else 0.0,
        }

    matrices_meta = {
        "outer_train_matrix_log1p": _mat_info(outer_train_matrix, "outer_train_matrix_log1p"),
        "subtrain_matrix_log1p": _mat_info(subtrain_matrix, "subtrain_matrix_log1p"),
        "friendship_adj_matrix": _mat_info(friendship_adj, "friendship_adj_matrix"),
        "friendship_row_norm_matrix": _mat_info(friendship_row_norm, "friendship_row_norm_matrix"),
    }

    id_mappings_payload = {
        "dataset": "LFM-1b (Cultural LFM-1b Zenodo 3477842 cap Last.fm Social Connections Zenodo 5585638)",
        "artist_names_available": False,
        "num_active_users": n_users,
        "num_outer_train_artists": n_outer_artists,
        "num_subtrain_artists": n_subtrain_artists,
        "user_id_to_idx": {str(int(uid)): int(idx) for idx, uid in enumerate(active_user_ids)},
        "idx_to_user_id": {str(int(idx)): int(uid) for idx, uid in enumerate(active_user_ids)},
        "artist_id_to_idx_outer_train": {
            str(int(aid)): int(idx) for idx, aid in enumerate(outer_train_artist_arr.tolist())
        },
        "idx_to_artist_id_outer_train": {
            str(int(idx)): int(aid) for idx, aid in enumerate(outer_train_artist_arr.tolist())
        },
        "artist_id_to_idx_subtrain": {
            str(int(aid)): int(idx) for idx, aid in enumerate(subtrain_artist_arr.tolist())
        },
        "idx_to_artist_id_subtrain": {
            str(int(idx)): int(aid) for idx, aid in enumerate(subtrain_artist_arr.tolist())
        },
    }

    saved_files: List[str] = []
    if save_artifacts:
        t0 = time.perf_counter()
        output_dir.mkdir(parents=True, exist_ok=True)
        csv_targets = [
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
        for fname, df_obj in csv_targets:
            p = output_dir / fname
            df_obj.to_csv(p, index=False, encoding="utf-8")
            saved_files.append(fname)

        npz_targets = [
            ("outer_train_matrix_log1p.npz", outer_train_matrix),
            ("subtrain_matrix_log1p.npz", subtrain_matrix),
            ("friendship_adj_matrix.npz", friendship_adj),
            ("friendship_row_norm_matrix.npz", friendship_row_norm),
        ]
        for fname, mat_obj in npz_targets:
            sparse.save_npz(output_dir / fname, mat_obj)
            saved_files.append(fname)

        (output_dir / "id_mappings.json").write_text(
            json.dumps(id_mappings_payload, ensure_ascii=False),
            encoding="utf-8",
        )
        saved_files.append("id_mappings.json")
        stage_timings["save_artifacts_s"] = round(time.perf_counter() - t0, 3)

    total_elapsed_s = round(time.perf_counter() - t_pipeline_start, 3)
    final_mem = get_process_memory_mb()
    peak_os_rss_total = max(
        final_mem["os_peak_rss_mb"],
        events_audit["streaming_peak_os_rss_mb"],
    )

    if not was_tracing:
        tracemalloc.stop()

    raw_disk = _directory_disk_usage_bytes(raw_dir)
    proc_disk = _directory_disk_usage_bytes(output_dir) if save_artifacts else {"total_bytes": 0, "total_mb": 0.0, "files": {}}

    download_manifest_path = raw_dir / "download_manifest.json"
    download_manifest = (
        json.loads(download_manifest_path.read_text(encoding="utf-8"))
        if download_manifest_path.exists()
        else None
    )

    metadata = {
        "phase": "phase_08_lfm1b_data_preparation",
        "dataset": "LFM-1b (Cultural LFM-1b Zenodo 3477842 + Last.fm Social Connections Zenodo 5585638)",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "recommendation_models_trained_in_phase_08": False,
        "recommendation_metrics_computed_in_phase_08": False,
        "outer_test_untouched_for_phase_09": True,
        "artist_names_available": False,
        "artist_identifier_policy": (
            "Original LFM-1b integer artist_id preserved everywhere; artist_name column left empty ('') "
            "with zero invented artist names."
        ),
        "reproducibility": {
            "base_random_seed": int(base_seed),
            "inner_val_seed_offset": int(inner_seed_offset),
            "outer_seed_formula": f"{int(base_seed)} + original_userID",
            "inner_val_seed_formula": f"{int(inner_base_seed)} + original_userID",
            "uses_global_rng": False,
            "min_user_interactions": int(min_interactions),
            "outer_test_ratio": float(outer_test_ratio),
            "inner_val_ratio": float(inner_val_ratio),
            "weight_transformation": "np.log1p(play_count) = ln(1 + play_count)",
            "python_version": sys.version.split()[0],
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
            "scipy_version": sparse.__name__ and __import__("scipy").__version__,
        },
        "download_manifest": download_manifest,
        "raw_social_and_user_inspection": social_users_audit,
        "raw_events_streaming_inspection": events_audit,
        "user_and_interaction_filtering": filter_stats,
        "outer_split": outer_split_meta,
        "inner_validation_split": inner_split_meta,
        "warm_cold_statistics": warm_cold_stats,
        "friendship_network_after_filtering": social_meta,
        "matrices": matrices_meta,
        "resource_usage": {
            "total_preprocessing_elapsed_seconds": total_elapsed_s,
            "stage_timings_seconds": stage_timings,
            "peak_os_working_set_rss_mb": round(peak_os_rss_total, 2),
            "peak_python_tracemalloc_mb": final_mem["python_traced_peak_mb"],
            "raw_disk_usage": raw_disk,
            "processed_disk_usage": proc_disk,
        },
    }

    if save_artifacts:
        # Save both phase02_metadata.json (for drop-in compatibility with existing loaders) and phase08_metadata.json
        meta_json_text = json.dumps(metadata, indent=2, ensure_ascii=False)
        (output_dir / "phase02_metadata.json").write_text(meta_json_text, encoding="utf-8")
        (output_dir / "phase08_metadata.json").write_text(meta_json_text, encoding="utf-8")
        saved_files.extend(["phase02_metadata.json", "phase08_metadata.json"])
        metadata["resource_usage"]["processed_disk_usage"] = _directory_disk_usage_bytes(output_dir)
        meta_json_final = json.dumps(metadata, indent=2, ensure_ascii=False)
        (output_dir / "phase02_metadata.json").write_text(meta_json_final, encoding="utf-8")
        (output_dir / "phase08_metadata.json").write_text(meta_json_final, encoding="utf-8")

    return {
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
        "id_mappings": id_mappings_payload,
        "metadata": metadata,
        "saved_files": saved_files,
    }
