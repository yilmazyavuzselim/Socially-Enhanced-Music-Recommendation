"""Comprehensive Phase 1 dataset inspection for Last.fm HetRec 2011.

This module inspects raw dataset files without modifying them, computes
descriptive statistics, checks missing/duplicate records, verifies friendship
symmetry and social graph topology, validates cross-file ID consistency, and
evaluates descriptive suitability for the three planned recommendation methods.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import sparse, stats
from scipy.sparse.csgraph import connected_components, shortest_path

from src.config import DATA_RAW_DIR, RANDOM_SEED
from src.data_download import compute_sha256


@dataclass(frozen=True)
class RawFileSpec:
    """Metadata specification for an original HetRec 2011 dataset file."""

    filename: str
    encoding: str
    delimiter: str | None
    expected_columns: Tuple[str, ...]
    description_tr: str


RAW_FILE_SPECS: Tuple[RawFileSpec, ...] = (
    RawFileSpec(
        filename="artists.dat",
        encoding="utf-8",
        delimiter="\t",
        expected_columns=("id", "name", "url", "pictureURL"),
        description_tr=(
            "Kullanıcılar tarafından dinlenen veya etiketlenen müzik sanatçılarının "
            "kimlik (id), ad (name), Last.fm profil URL'si ve görsel URL bilgilerini içerir."
        ),
    ),
    RawFileSpec(
        filename="user_artists.dat",
        encoding="utf-8",
        delimiter="\t",
        expected_columns=("userID", "artistID", "weight"),
        description_tr=(
            "Kullanıcıların dinlediği sanatçıları ve her (userID, artistID) çifti için "
            "toplam dinleme sayısını (weight / listeningCount) içerir."
        ),
    ),
    RawFileSpec(
        filename="user_friends.dat",
        encoding="utf-8",
        delimiter="\t",
        expected_columns=("userID", "friendID"),
        description_tr=(
            "Last.fm sosyal ağındaki kullanıcılar arasındaki arkadaşlık ilişkilerini "
            "(userID, friendID) çiftleri hâlinde içerir."
        ),
    ),
    RawFileSpec(
        filename="tags.dat",
        encoding="latin-1",
        delimiter="\t",
        expected_columns=("tagID", "tagValue"),
        description_tr=(
            "Veri setindeki tüm kullanıcı etiketlerinin (tag) benzersiz kimlik (tagID) "
            "ve metin karşılıklarını (tagValue) içerir. ISO-8859-1 (Latin-1) kodlamalıdır."
        ),
    ),
    RawFileSpec(
        filename="user_taggedartists.dat",
        encoding="utf-8",
        delimiter="\t",
        expected_columns=("userID", "artistID", "tagID", "day", "month", "year"),
        description_tr=(
            "Kullanıcıların sanatçılara atadığı etiketleri gün, ay ve yıl tarih "
            "bileşenleriyle birlikte içerir."
        ),
    ),
    RawFileSpec(
        filename="user_taggedartists-timestamps.dat",
        encoding="utf-8",
        delimiter="\t",
        expected_columns=("userID", "artistID", "tagID", "timestamp"),
        description_tr=(
            "Kullanıcıların sanatçılara atadığı etiketleri Unix milisaniye zaman damgası "
            "(timestamp) biçiminde içerir."
        ),
    ),
    RawFileSpec(
        filename="readme.txt",
        encoding="latin-1",
        delimiter=None,
        expected_columns=(),
        description_tr=(
            "HetRec 2011 Last.fm veri setinin sürüm, lisans, dosya şeması, özet "
            "istatistikler ve akademik atıf bilgilerini içeren resmî açıklama dosyasıdır "
            "(ISO-8859-1 / Latin-1 kodlamalı)."
        ),
    ),
)

NA_LIKE_TOKENS = {"na", "n/a", "nan", "null", "none"}


def detect_utf8_compatibility(file_path: Path) -> Tuple[bool, str | None]:
    """Return whether a file decodes cleanly as UTF-8 and any decode error."""
    raw_bytes = file_path.read_bytes()
    try:
        raw_bytes.decode("utf-8")
        return True, None
    except UnicodeDecodeError as exc:
        return False, str(exc)


def load_raw_tables(raw_dir: Path = DATA_RAW_DIR) -> Dict[str, pd.DataFrame]:
    """Load all six tabular .dat files faithfully without modifying raw files.

    Uses ``quoting=csv.QUOTE_NONE`` and ``keep_default_na=False`` so artist names
    with quote characters or literal tags such as 'none'/'null' are never corrupted
    or silently turned into missing values.
    """
    tables: Dict[str, pd.DataFrame] = {}

    artists = pd.read_csv(
        raw_dir / "artists.dat",
        sep="\t",
        encoding="utf-8",
        quoting=csv.QUOTE_NONE,
        keep_default_na=False,
        dtype={"id": "int64", "name": "str", "url": "str", "pictureURL": "str"},
    )
    tables["artists"] = artists

    tags = pd.read_csv(
        raw_dir / "tags.dat",
        sep="\t",
        encoding="latin-1",
        quoting=csv.QUOTE_NONE,
        keep_default_na=False,
        dtype={"tagID": "int64", "tagValue": "str"},
    )
    tables["tags"] = tags

    user_artists = pd.read_csv(
        raw_dir / "user_artists.dat",
        sep="\t",
        encoding="utf-8",
        quoting=csv.QUOTE_NONE,
        keep_default_na=False,
        dtype={"userID": "int64", "artistID": "int64", "weight": "int64"},
    )
    tables["user_artists"] = user_artists

    user_friends = pd.read_csv(
        raw_dir / "user_friends.dat",
        sep="\t",
        encoding="utf-8",
        quoting=csv.QUOTE_NONE,
        keep_default_na=False,
        dtype={"userID": "int64", "friendID": "int64"},
    )
    tables["user_friends"] = user_friends

    user_tagged = pd.read_csv(
        raw_dir / "user_taggedartists.dat",
        sep="\t",
        encoding="utf-8",
        quoting=csv.QUOTE_NONE,
        keep_default_na=False,
        dtype={
            "userID": "int64",
            "artistID": "int64",
            "tagID": "int64",
            "day": "int64",
            "month": "int64",
            "year": "int64",
        },
    )
    tables["user_taggedartists"] = user_tagged

    user_tagged_ts = pd.read_csv(
        raw_dir / "user_taggedartists-timestamps.dat",
        sep="\t",
        encoding="utf-8",
        quoting=csv.QUOTE_NONE,
        keep_default_na=False,
        dtype={
            "userID": "int64",
            "artistID": "int64",
            "tagID": "int64",
            "timestamp": "int64",
        },
    )
    tables["user_taggedartists_timestamps"] = user_tagged_ts

    return tables


def _describe_numeric(series: pd.Series) -> Dict[str, float | int]:
    """Compute thorough descriptive statistics for a numeric series."""
    arr = series.to_numpy(dtype=np.float64)
    q = np.percentile(arr, [1, 5, 10, 25, 50, 75, 90, 95, 99, 99.9])
    positive = arr[arr > 0]
    geom_mean = float(np.exp(np.mean(np.log(positive)))) if len(positive) > 0 else 0.0
    return {
        "count": int(len(arr)),
        "sum": float(np.sum(arr)),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "min": float(np.min(arr)),
        "p01": float(q[0]),
        "p05": float(q[1]),
        "p10": float(q[2]),
        "q25": float(q[3]),
        "median": float(q[4]),
        "q75": float(q[5]),
        "p90": float(q[6]),
        "p95": float(q[7]),
        "p99": float(q[8]),
        "p99_9": float(q[9]),
        "max": float(np.max(arr)),
        "iqr": float(q[5] - q[3]),
        "skewness": float(stats.skew(arr, bias=False)),
        "kurtosis_excess": float(stats.kurtosis(arr, fisher=True, bias=False)),
        "geometric_mean": geom_mean,
    }


def compute_gini(values: np.ndarray) -> float:
    """Compute the Gini coefficient for non-negative values."""
    arr = np.sort(np.asarray(values, dtype=np.float64))
    if arr.size == 0 or np.sum(arr) == 0:
        return 0.0
    n = arr.size
    index = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(index * arr)) / (n * np.sum(arr)) - (n + 1.0) / n)


def inspect_file_inventory(raw_dir: Path = DATA_RAW_DIR) -> List[Dict[str, Any]]:
    """Inspect metadata, encoding, line counts, and structural validity of all raw files."""
    inventory: List[Dict[str, Any]] = []
    for spec in RAW_FILE_SPECS:
        file_path = raw_dir / spec.filename
        if not file_path.exists():
            raise FileNotFoundError(f"Expected raw file not found: {file_path}")

        size_bytes = file_path.stat().st_size
        utf8_ok, utf8_error = detect_utf8_compatibility(file_path)
        read_encoding = "utf-8" if utf8_ok else "latin-1"
        detected_encoding = "UTF-8" if utf8_ok else "ISO-8859-1 (Latin-1)"
        text_lines = file_path.read_text(encoding=read_encoding).splitlines()

        record: Dict[str, Any] = {
            "filename": spec.filename,
            "size_bytes": int(size_bytes),
            "size_kb": round(size_bytes / 1024.0, 2),
            "size_mb": round(size_bytes / (1024.0 * 1024.0), 4),
            "sha256": compute_sha256(file_path),
            "utf8_valid": utf8_ok,
            "utf8_error": utf8_error,
            "encoding_used": detected_encoding,
            "total_lines": int(len(text_lines)),
            "description_tr": spec.description_tr,
        }

        if spec.delimiter is not None:
            header_cols = tuple(text_lines[0].split(spec.delimiter))
            bad_tab_lines = sum(
                1
                for line in text_lines[1:]
                if len(line.split(spec.delimiter)) != len(spec.expected_columns)
            )
            quote_lines = sum(1 for line in text_lines[1:] if '"' in line)
            record.update(
                {
                    "delimiter": "TAB (\\t)",
                    "columns": list(header_cols),
                    "header_matches_spec": header_cols == spec.expected_columns,
                    "data_rows": int(len(text_lines) - 1),
                    "malformed_column_lines": int(bad_tab_lines),
                    "lines_with_double_quotes": int(quote_lines),
                    "sample_first_row": text_lines[1] if len(text_lines) > 1 else "",
                }
            )
        else:
            record.update(
                {
                    "delimiter": "Plain text",
                    "columns": [],
                    "header_matches_spec": True,
                    "data_rows": int(len(text_lines)),
                    "malformed_column_lines": 0,
                    "lines_with_double_quotes": 0,
                    "sample_first_row": text_lines[2] if len(text_lines) > 2 else "",
                }
            )

        inventory.append(record)
    return inventory


def inspect_missing_and_duplicates(tables: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
    """Audit missing values, NA-like literal strings, and duplicate/anomalous records."""
    missing_summary: Dict[str, Dict[str, Any]] = {}
    duplicate_summary: Dict[str, Dict[str, Any]] = {}

    for name, df in tables.items():
        col_missing: Dict[str, Dict[str, Any]] = {}
        for col in df.columns:
            as_str = df[col].astype(str)
            empty_mask = as_str.str.strip() == ""
            na_like_mask = as_str.str.strip().str.lower().isin(NA_LIKE_TOKENS)
            na_like_examples = (
                df.loc[na_like_mask, col].astype(str).unique().tolist()[:10]
            )
            col_missing[col] = {
                "empty_or_whitespace_count": int(empty_mask.sum()),
                "empty_or_whitespace_pct": round(float(empty_mask.mean() * 100.0), 4),
                "na_like_literal_count": int(na_like_mask.sum()),
                "na_like_literal_examples": na_like_examples,
            }
        missing_summary[name] = {
            "row_count": int(len(df)),
            "total_empty_cells": int(
                sum(v["empty_or_whitespace_count"] for v in col_missing.values())
            ),
            "columns": col_missing,
        }

        exact_dups = int(df.duplicated().sum())
        duplicate_summary[name] = {
            "row_count": int(len(df)),
            "exact_duplicate_rows": exact_dups,
        }

    # Domain-specific key duplicate checks
    artists = tables["artists"]
    duplicate_summary["artists"].update(
        {
            "duplicate_artist_id": int(artists["id"].duplicated().sum()),
            "duplicate_exact_name": int(artists["name"].duplicated().sum()),
            "duplicate_casefolded_name": int(
                artists["name"].str.strip().str.lower().duplicated().sum()
            ),
            "duplicate_url": int(artists["url"].duplicated().sum()),
            "duplicate_nonempty_picture_url": int(
                artists.loc[artists["pictureURL"].str.strip() != "", "pictureURL"]
                .duplicated()
                .sum()
            ),
        }
    )

    tags = tables["tags"]
    duplicate_summary["tags"].update(
        {
            "duplicate_tag_id": int(tags["tagID"].duplicated().sum()),
            "duplicate_exact_tag_value": int(tags["tagValue"].duplicated().sum()),
            "duplicate_casefolded_tag_value": int(
                tags["tagValue"].str.strip().str.lower().duplicated().sum()
            ),
        }
    )

    ua = tables["user_artists"]
    duplicate_summary["user_artists"].update(
        {
            "duplicate_user_artist_pairs": int(
                ua.duplicated(subset=["userID", "artistID"]).sum()
            ),
            "non_positive_weight_rows": int((ua["weight"] <= 0).sum()),
        }
    )

    uf = tables["user_friends"]
    duplicate_summary["user_friends"].update(
        {
            "duplicate_directed_pairs": int(
                uf.duplicated(subset=["userID", "friendID"]).sum()
            ),
            "self_loop_rows": int((uf["userID"] == uf["friendID"]).sum()),
        }
    )

    ut = tables["user_taggedartists"]
    duplicate_summary["user_taggedartists"].update(
        {
            "duplicate_user_artist_tag_triples": int(
                ut.duplicated(subset=["userID", "artistID", "tagID"]).sum()
            ),
            "min_year": int(ut["year"].min()),
            "max_year": int(ut["year"].max()),
            "anomalous_pre_2002_rows": int((ut["year"] < 2002).sum()),
            "anomalous_years": sorted(
                int(y) for y in ut.loc[ut["year"] < 2002, "year"].unique()
            ),
        }
    )

    ut_ts = tables["user_taggedartists_timestamps"]
    duplicate_summary["user_taggedartists_timestamps"].update(
        {
            "duplicate_user_artist_tag_triples": int(
                ut_ts.duplicated(subset=["userID", "artistID", "tagID"]).sum()
            ),
            "min_timestamp_ms": int(ut_ts["timestamp"].min()),
            "max_timestamp_ms": int(ut_ts["timestamp"].max()),
            "negative_timestamp_rows": int((ut_ts["timestamp"] < 0).sum()),
            "matches_user_taggedartists_triples_exactly": bool(
                (ut[["userID", "artistID", "tagID"]].values == ut_ts[["userID", "artistID", "tagID"]].values).all()
            ),
        }
    )

    return {
        "missing": missing_summary,
        "duplicates_and_anomalies": duplicate_summary,
    }


def inspect_friendship_graph(
    user_friends: pd.DataFrame, user_artists: pd.DataFrame
) -> Tuple[Dict[str, Any], pd.Series]:
    """Verify friendship symmetry and compute core social network topology metrics."""
    directed_pairs = set(
        zip(user_friends["userID"].to_numpy(), user_friends["friendID"].to_numpy())
    )
    total_rows = int(len(user_friends))
    unique_directed = int(len(directed_pairs))
    self_loops = int(sum(1 for u, v in directed_pairs if u == v))

    reciprocal_directed = int(
        sum(1 for u, v in directed_pairs if u != v and (v, u) in directed_pairs)
    )
    asymmetric_directed = int(
        sum(1 for u, v in directed_pairs if u != v and (v, u) not in directed_pairs)
    )
    reciprocity_ratio = (
        reciprocal_directed / unique_directed if unique_directed > 0 else 0.0
    )

    undirected_edges = {
        (min(u, v), max(u, v)) for u, v in directed_pairs if u != v
    }
    num_undirected_edges = int(len(undirected_edges))

    all_listening_users = sorted(user_artists["userID"].unique().tolist())
    friend_source_users = set(user_friends["userID"].unique().tolist())
    friend_target_users = set(user_friends["friendID"].unique().tolist())
    all_social_users = sorted(friend_source_users | friend_target_users)
    all_users = sorted(set(all_listening_users) | set(all_social_users))

    user_to_idx = {uid: idx for idx, uid in enumerate(all_users)}
    n_nodes = len(all_users)

    rows: List[int] = []
    cols: List[int] = []
    for u, v in undirected_edges:
        iu, iv = user_to_idx[u], user_to_idx[v]
        rows.extend([iu, iv])
        cols.extend([iv, iu])

    adj = sparse.csr_matrix(
        (np.ones(len(rows), dtype=np.int64), (rows, cols)),
        shape=(n_nodes, n_nodes),
    )

    degrees_arr = np.asarray(adj.sum(axis=1)).ravel().astype(np.int64)
    degree_series = pd.Series(degrees_arr, index=all_users, name="friend_count")

    # Connected components
    n_components, comp_labels = connected_components(
        csgraph=adj, directed=False, return_labels=True
    )
    comp_sizes = sorted(
        pd.Series(comp_labels).value_counts().astype(int).tolist(), reverse=True
    )
    giant_size = comp_sizes[0] if comp_sizes else 0

    # Shortest paths & diameter on giant connected component
    giant_label = int(pd.Series(comp_labels).value_counts().idxmax())
    giant_indices = np.where(comp_labels == giant_label)[0]
    giant_adj = adj[giant_indices][:, giant_indices]
    dist_matrix = shortest_path(csgraph=giant_adj, directed=False, unweighted=True)
    upper_tri = dist_matrix[np.triu_indices(len(giant_indices), k=1)]
    avg_shortest_path = float(np.mean(upper_tri))
    diameter = int(np.max(upper_tri))

    # Triangles, global transitivity, average local clustering coefficient
    # Number of closed 2-paths through node i is diagonal of A^3 / 2
    adj_float = adj.astype(np.float64)
    a2 = adj_float @ adj_float
    triangles_per_node = np.asarray(a2.multiply(adj_float).sum(axis=1)).ravel() / 2.0
    possible_triads = degrees_arr * (degrees_arr - 1) / 2.0
    local_clustering = np.where(
        possible_triads > 0, triangles_per_node / np.maximum(possible_triads, 1.0), 0.0
    )
    avg_clustering = float(np.mean(local_clustering))
    total_triangles = float(np.sum(triangles_per_node) / 3.0)
    global_transitivity = float(
        np.sum(triangles_per_node) / np.sum(possible_triads)
        if np.sum(possible_triads) > 0
        else 0.0
    )

    # Degree assortativity (Pearson correlation of degrees at endpoints of edges)
    edge_u = np.array([degrees_arr[user_to_idx[u]] for u, v in undirected_edges], dtype=np.float64)
    edge_v = np.array([degrees_arr[user_to_idx[v]] for u, v in undirected_edges], dtype=np.float64)
    all_u = np.concatenate([edge_u, edge_v])
    all_v = np.concatenate([edge_v, edge_u])
    degree_assortativity = float(np.corrcoef(all_u, all_v)[0, 1])

    density = float(2.0 * num_undirected_edges / (n_nodes * (n_nodes - 1)))

    # Isolated & threshold counts
    listening_degrees = degree_series.reindex(all_listening_users, fill_value=0)
    social_stats = {
        "total_directed_rows": total_rows,
        "unique_directed_edges": unique_directed,
        "unique_undirected_friendships": num_undirected_edges,
        "self_loops": self_loops,
        "reciprocal_directed_edges": reciprocal_directed,
        "asymmetric_directed_edges": asymmetric_directed,
        "reciprocity_ratio": round(reciprocity_ratio, 6),
        "is_strictly_bidirectional": bool(
            asymmetric_directed == 0 and self_loops == 0 and total_rows == 2 * num_undirected_edges
        ),
        "total_nodes_in_union": int(n_nodes),
        "nodes_in_user_friends": int(len(all_social_users)),
        "listening_users_with_zero_friends": int((listening_degrees == 0).sum()),
        "social_users_with_zero_listening": int(
            len(set(all_social_users) - set(all_listening_users))
        ),
        "users_with_1_friend": int((listening_degrees == 1).sum()),
        "users_with_at_least_5_friends": int((listening_degrees >= 5).sum()),
        "users_with_at_least_10_friends": int((listening_degrees >= 10).sum()),
        "users_with_at_least_50_friends": int((listening_degrees >= 50).sum()),
        "graph_density": round(density, 6),
        "connected_components_count": int(n_components),
        "component_sizes": comp_sizes,
        "giant_component_nodes": int(giant_size),
        "giant_component_pct": round(100.0 * giant_size / n_nodes, 4),
        "giant_component_avg_shortest_path": round(avg_shortest_path, 4),
        "giant_component_diameter": diameter,
        "total_triangles": int(round(total_triangles)),
        "global_transitivity": round(global_transitivity, 6),
        "average_local_clustering": round(avg_clustering, 6),
        "degree_assortativity": round(degree_assortativity, 6),
        "degree_stats_all_users": _describe_numeric(listening_degrees),
    }

    return social_stats, listening_degrees


def inspect_id_consistency(tables: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
    """Verify userID, artistID, and tagID consistency across every dataset file."""
    u_artists = set(tables["user_artists"]["userID"].unique().tolist())
    u_friends_src = set(tables["user_friends"]["userID"].unique().tolist())
    u_friends_dst = set(tables["user_friends"]["friendID"].unique().tolist())
    u_friends = u_friends_src | u_friends_dst
    u_tagged = set(tables["user_taggedartists"]["userID"].unique().tolist())
    u_tagged_ts = set(tables["user_taggedartists_timestamps"]["userID"].unique().tolist())
    u_union = u_artists | u_friends | u_tagged | u_tagged_ts

    a_catalog = set(tables["artists"]["id"].unique().tolist())
    a_listened = set(tables["user_artists"]["artistID"].unique().tolist())
    a_tagged = set(tables["user_taggedartists"]["artistID"].unique().tolist())
    a_tagged_ts = set(tables["user_taggedartists_timestamps"]["artistID"].unique().tolist())
    a_union = a_catalog | a_listened | a_tagged | a_tagged_ts

    t_catalog = set(tables["tags"]["tagID"].unique().tolist())
    t_used = set(tables["user_taggedartists"]["tagID"].unique().tolist())
    t_used_ts = set(tables["user_taggedartists_timestamps"]["tagID"].unique().tolist())

    return {
        "users": {
            "user_artists_count": len(u_artists),
            "user_friends_userID_count": len(u_friends_src),
            "user_friends_friendID_count": len(u_friends_dst),
            "user_friends_union_count": len(u_friends),
            "user_taggedartists_count": len(u_tagged),
            "user_taggedartists_timestamps_count": len(u_tagged_ts),
            "all_files_user_union_count": len(u_union),
            "user_artists_equals_user_friends": bool(u_artists == u_friends),
            "user_friends_src_equals_dst": bool(u_friends_src == u_friends_dst),
            "in_user_artists_not_in_user_friends": len(u_artists - u_friends),
            "in_user_friends_not_in_user_artists": len(u_friends - u_artists),
            "in_user_artists_not_in_tagged": len(u_artists - u_tagged),
            "in_tagged_not_in_user_artists": len(u_tagged - u_artists),
            "tagged_equals_tagged_timestamps": bool(u_tagged == u_tagged_ts),
        },
        "artists": {
            "artists_catalog_count": len(a_catalog),
            "user_artists_count": len(a_listened),
            "user_taggedartists_count": len(a_tagged),
            "user_taggedartists_timestamps_count": len(a_tagged_ts),
            "all_files_artist_union_count": len(a_union),
            "artists_catalog_equals_user_artists": bool(a_catalog == a_listened),
            "in_user_artists_not_in_catalog": len(a_listened - a_catalog),
            "in_catalog_not_in_user_artists": len(a_catalog - a_listened),
            "in_tagged_not_in_catalog": len(a_tagged - a_catalog),
            "in_tagged_not_in_user_artists": len(a_tagged - a_listened),
            "in_catalog_not_in_tagged": len(a_catalog - a_tagged),
            "tagged_equals_tagged_timestamps": bool(a_tagged == a_tagged_ts),
            "sample_tagged_artists_not_in_catalog": sorted(a_tagged - a_catalog)[:15],
        },
        "tags": {
            "tags_catalog_count": len(t_catalog),
            "user_taggedartists_count": len(t_used),
            "user_taggedartists_timestamps_count": len(t_used_ts),
            "in_used_not_in_catalog": len(t_used - t_catalog),
            "in_catalog_not_in_used": len(t_catalog - t_used),
            "tagged_equals_tagged_timestamps": bool(t_used == t_used_ts),
        },
    }


def inspect_recommender_readiness(
    tables: Dict[str, pd.DataFrame],
    degree_series: pd.Series,
    random_seed: int = RANDOM_SEED,
) -> Dict[str, Any]:
    """Compute descriptive EDA diagnostics assessing suitability for Methods 1, 2, and 3.

    Strictly descriptive (no model training, no train/test split, no evaluation metrics).
    """
    ua = tables["user_artists"]
    uf = tables["user_friends"]
    artists = tables["artists"]

    n_users = int(ua["userID"].nunique())
    n_artists = int(ua["artistID"].nunique())
    n_interactions = int(len(ua))
    total_cells = n_users * n_artists
    density = n_interactions / total_cells
    sparsity = 1.0 - density

    # Per-user artist counts
    user_artist_counts = ua.groupby("userID")["artistID"].count()
    artist_listener_counts = ua.groupby("artistID")["userID"].count()
    artist_total_plays = ua.groupby("artistID")["weight"].sum()

    # Popularity rankings comparison (listener count vs total play count)
    top10_by_listeners = set(artist_listener_counts.nlargest(10).index.tolist())
    top10_by_plays = set(artist_total_plays.nlargest(10).index.tolist())
    users_listening_top10_by_listeners = int(
        ua.loc[ua["artistID"].isin(top10_by_listeners), "userID"].nunique()
    )
    users_listening_top10_by_plays = int(
        ua.loc[ua["artistID"].isin(top10_by_plays), "userID"].nunique()
    )

    # Pareto concentration shares
    def top_k_share(series: pd.Series, frac: float) -> float:
        k = max(1, int(np.ceil(len(series) * frac)))
        return round(float(series.nlargest(k).sum() / series.sum() * 100.0), 2)

    # Descriptive social homophily: friend pairs vs random non-friend pairs
    user_to_artists: Dict[int, set[int]] = (
        ua.groupby("userID")["artistID"].apply(set).to_dict()
    )
    undirected_friends = sorted(
        {
            (int(min(u, v)), int(max(u, v)))
            for u, v in zip(uf["userID"].to_numpy(), uf["friendID"].to_numpy())
            if u != v and u in user_to_artists and v in user_to_artists
        }
    )
    friend_pair_set = set(undirected_friends)

    friend_jaccards: List[float] = []
    friend_overlaps: List[int] = []
    for u, v in undirected_friends:
        su, sv = user_to_artists[u], user_to_artists[v]
        inter = len(su & sv)
        union = len(su | sv)
        friend_overlaps.append(inter)
        friend_jaccards.append(inter / union if union > 0 else 0.0)

    # Sample equal number of random non-friend pairs deterministically
    rng = np.random.default_rng(random_seed)
    all_uids = np.array(sorted(user_to_artists.keys()), dtype=np.int64)
    rand_jaccards: List[float] = []
    rand_overlaps: List[int] = []
    sampled_pairs: set[Tuple[int, int]] = set()
    target_n = len(undirected_friends)

    while len(sampled_pairs) < target_n:
        batch_u = rng.choice(all_uids, size=target_n, replace=True)
        batch_v = rng.choice(all_uids, size=target_n, replace=True)
        for u_val, v_val in zip(batch_u.tolist(), batch_v.tolist()):
            if u_val == v_val:
                continue
            pair = (min(u_val, v_val), max(u_val, v_val))
            if pair in friend_pair_set or pair in sampled_pairs:
                continue
            sampled_pairs.add(pair)
            su, sv = user_to_artists[pair[0]], user_to_artists[pair[1]]
            inter = len(su & sv)
            union = len(su | sv)
            rand_overlaps.append(inter)
            rand_jaccards.append(inter / union if union > 0 else 0.0)
            if len(sampled_pairs) >= target_n:
                break

    mw_stat, mw_pvalue = stats.mannwhitneyu(
        friend_jaccards, rand_jaccards, alternative="greater"
    )

    # For each user, fraction of their listened artists also listened to by >=1 friend
    user_friends_map: Dict[int, List[int]] = (
        uf.groupby("userID")["friendID"].apply(list).to_dict()
    )
    user_friend_artist_recall: List[float] = []
    users_with_any_friend_overlap = 0
    for uid, my_artists in user_to_artists.items():
        friends = user_friends_map.get(uid, [])
        friend_pool: set[int] = set()
        for fid in friends:
            friend_pool.update(user_to_artists.get(fid, ()))
        overlap_count = len(my_artists & friend_pool)
        if overlap_count > 0:
            users_with_any_friend_overlap += 1
        user_friend_artist_recall.append(
            overlap_count / len(my_artists) if len(my_artists) > 0 else 0.0
        )

    # Correlation between friend count and listening activity
    user_total_plays = ua.groupby("userID")["weight"].sum()
    aligned = pd.DataFrame(
        {
            "friend_count": degree_series.reindex(all_uids, fill_value=0),
            "unique_artists": user_artist_counts.reindex(all_uids, fill_value=0),
            "total_plays": user_total_plays.reindex(all_uids, fill_value=0),
        }
    )
    spearman_friends_plays = stats.spearmanr(
        aligned["friend_count"], aligned["total_plays"]
    )
    spearman_friends_artists = stats.spearmanr(
        aligned["friend_count"], aligned["unique_artists"]
    )

    return {
        "interaction_matrix": {
            "num_users": n_users,
            "num_artists": n_artists,
            "num_interactions": n_interactions,
            "total_matrix_cells": int(total_cells),
            "density_ratio": round(density, 6),
            "density_pct": round(density * 100.0, 4),
            "sparsity_ratio": round(sparsity, 6),
            "sparsity_pct": round(sparsity * 100.0, 4),
        },
        "user_profile_thresholds": {
            "users_with_exactly_50_artists": int((user_artist_counts == 50).sum()),
            "users_with_exactly_50_artists_pct": round(
                float((user_artist_counts == 50).mean() * 100.0), 2
            ),
            "users_with_lt_50_artists": int((user_artist_counts < 50).sum()),
            "users_with_lt_20_artists": int((user_artist_counts < 20).sum()),
            "users_with_lt_10_artists": int((user_artist_counts < 10).sum()),
            "users_with_lt_5_artists": int((user_artist_counts < 5).sum()),
            "users_with_exactly_1_artist": int((user_artist_counts == 1).sum()),
            "max_artists_per_user": int(user_artist_counts.max()),
        },
        "artist_cold_start_and_concentration": {
            "artists_with_1_listener": int((artist_listener_counts == 1).sum()),
            "artists_with_1_listener_pct": round(
                float((artist_listener_counts == 1).mean() * 100.0), 2
            ),
            "artists_with_lt_5_listeners": int((artist_listener_counts < 5).sum()),
            "artists_with_lt_5_listeners_pct": round(
                float((artist_listener_counts < 5).mean() * 100.0), 2
            ),
            "artists_with_ge_10_listeners": int((artist_listener_counts >= 10).sum()),
            "artists_with_ge_50_listeners": int((artist_listener_counts >= 50).sum()),
            "artists_with_ge_100_listeners": int((artist_listener_counts >= 100).sum()),
            "gini_artist_listeners": round(
                compute_gini(artist_listener_counts.to_numpy()), 4
            ),
            "gini_artist_total_plays": round(
                compute_gini(artist_total_plays.to_numpy()), 4
            ),
            "top_1pct_artists_share_of_interactions_pct": top_k_share(
                artist_listener_counts, 0.01
            ),
            "top_5pct_artists_share_of_interactions_pct": top_k_share(
                artist_listener_counts, 0.05
            ),
            "top_10pct_artists_share_of_interactions_pct": top_k_share(
                artist_listener_counts, 0.10
            ),
            "top_20pct_artists_share_of_interactions_pct": top_k_share(
                artist_listener_counts, 0.20
            ),
            "top_1pct_artists_share_of_plays_pct": top_k_share(
                artist_total_plays, 0.01
            ),
            "top_10pct_artists_share_of_plays_pct": top_k_share(
                artist_total_plays, 0.10
            ),
            "top_20pct_artists_share_of_plays_pct": top_k_share(
                artist_total_plays, 0.20
            ),
            "top10_listeners_vs_plays_overlap_count": int(
                len(top10_by_listeners & top10_by_plays)
            ),
            "users_reached_by_top10_by_listeners": users_listening_top10_by_listeners,
            "users_reached_by_top10_by_listeners_pct": round(
                100.0 * users_listening_top10_by_listeners / n_users, 2
            ),
            "users_reached_by_top10_by_plays": users_listening_top10_by_plays,
            "users_reached_by_top10_by_plays_pct": round(
                100.0 * users_listening_top10_by_plays / n_users, 2
            ),
        },
        "social_homophily_diagnostic": {
            "num_friend_pairs_evaluated": len(undirected_friends),
            "num_random_non_friend_pairs_evaluated": len(rand_jaccards),
            "friend_pairs_mean_jaccard": round(float(np.mean(friend_jaccards)), 6),
            "friend_pairs_median_jaccard": round(float(np.median(friend_jaccards)), 6),
            "random_pairs_mean_jaccard": round(float(np.mean(rand_jaccards)), 6),
            "random_pairs_median_jaccard": round(float(np.median(rand_jaccards)), 6),
            "jaccard_lift_ratio": round(
                float(np.mean(friend_jaccards) / np.mean(rand_jaccards)), 2
            ),
            "friend_pairs_mean_shared_artists": round(float(np.mean(friend_overlaps)), 4),
            "friend_pairs_median_shared_artists": round(
                float(np.median(friend_overlaps)), 4
            ),
            "random_pairs_mean_shared_artists": round(float(np.mean(rand_overlaps)), 4),
            "friend_pairs_with_at_least_1_shared_artist_pct": round(
                float(np.mean(np.array(friend_overlaps) > 0) * 100.0), 2
            ),
            "random_pairs_with_at_least_1_shared_artist_pct": round(
                float(np.mean(np.array(rand_overlaps) > 0) * 100.0), 2
            ),
            "mannwhitney_u_statistic": float(mw_stat),
            "mannwhitney_p_value": float(mw_pvalue),
            "users_with_at_least_1_artist_in_friend_pool": int(
                users_with_any_friend_overlap
            ),
            "users_with_at_least_1_artist_in_friend_pool_pct": round(
                100.0 * users_with_any_friend_overlap / n_users, 2
            ),
            "mean_fraction_of_user_artists_covered_by_friends": round(
                float(np.mean(user_friend_artist_recall) * 100.0), 2
            ),
            "median_fraction_of_user_artists_covered_by_friends": round(
                float(np.median(user_friend_artist_recall) * 100.0), 2
            ),
            "spearman_friend_count_vs_total_plays_rho": round(
                float(spearman_friends_plays.statistic), 4
            ),
            "spearman_friend_count_vs_total_plays_p": float(
                spearman_friends_plays.pvalue
            ),
            "spearman_friend_count_vs_unique_artists_rho": round(
                float(spearman_friends_artists.statistic), 4
            ),
            "spearman_friend_count_vs_unique_artists_p": float(
                spearman_friends_artists.pvalue
            ),
        },
        "homophily_arrays": {
            "friend_jaccards": friend_jaccards,
            "random_jaccards": rand_jaccards,
            "friend_overlaps": friend_overlaps,
            "random_overlaps": rand_overlaps,
            "user_friend_artist_recall": user_friend_artist_recall,
        },
    }


def run_full_inspection(
    raw_dir: Path = DATA_RAW_DIR,
    random_seed: int = RANDOM_SEED,
) -> Tuple[Dict[str, Any], Dict[str, pd.DataFrame], Dict[str, Any]]:
    """Run the complete Phase 1 dataset inspection pipeline.

    Returns:
        Tuple of:
          - ``metrics``: JSON-serializable dictionary of all computed findings.
          - ``tables``: Loaded raw DataFrames (in memory, unmodified on disk).
          - ``artifacts_data``: Helper DataFrames/arrays used for tables & plots.
    """
    file_inventory = inspect_file_inventory(raw_dir)
    tables = load_raw_tables(raw_dir)
    missing_and_dups = inspect_missing_and_duplicates(tables)
    social_stats, degree_series = inspect_friendship_graph(
        tables["user_friends"], tables["user_artists"]
    )
    id_consistency = inspect_id_consistency(tables)
    readiness_full = inspect_recommender_readiness(
        tables, degree_series, random_seed=random_seed
    )
    homophily_arrays = readiness_full.pop("homophily_arrays")

    ua = tables["user_artists"]
    artists = tables["artists"]
    artist_name_map = artists.set_index("id")["name"].to_dict()

    user_unique_artists = ua.groupby("userID")["artistID"].count()
    user_total_plays = ua.groupby("userID")["weight"].sum()
    artist_listeners = ua.groupby("artistID")["userID"].count()
    artist_plays = ua.groupby("artistID")["weight"].sum()

    # Play count distribution & extreme values
    weight_stats = _describe_numeric(ua["weight"])
    iqr_upper_fence = weight_stats["q75"] + 1.5 * weight_stats["iqr"]
    log10_weight_stats = _describe_numeric(np.log10(ua["weight"].astype(np.float64)))
    top10_weight_records = (
        ua.nlargest(10, "weight")
        .assign(artistName=lambda d: d["artistID"].map(artist_name_map))
        .to_dict(orient="records")
    )

    play_count_analysis = {
        "descriptive_stats": weight_stats,
        "log10_descriptive_stats": log10_weight_stats,
        "iqr_upper_fence": round(float(iqr_upper_fence), 2),
        "iqr_outlier_count": int((ua["weight"] > iqr_upper_fence).sum()),
        "iqr_outlier_pct": round(float((ua["weight"] > iqr_upper_fence).mean() * 100.0), 2),
        "weight_eq_1_count": int((ua["weight"] == 1).sum()),
        "weight_eq_1_pct": round(float((ua["weight"] == 1).mean() * 100.0), 2),
        "weight_gt_1000_count": int((ua["weight"] > 1000).sum()),
        "weight_gt_1000_pct": round(float((ua["weight"] > 1000).mean() * 100.0), 2),
        "weight_gt_10000_count": int((ua["weight"] > 10000).sum()),
        "weight_gt_10000_pct": round(float((ua["weight"] > 10000).mean() * 100.0), 2),
        "weight_gt_100000_count": int((ua["weight"] > 100000).sum()),
        "top10_single_interactions": top10_weight_records,
    }

    # Top 20 artists tables
    artist_summary_df = (
        pd.DataFrame(
            {
                "artistID": artist_listeners.index,
                "artist_name": artist_listeners.index.map(artist_name_map),
                "unique_listeners": artist_listeners.values,
                "total_plays": artist_plays.reindex(artist_listeners.index).values,
            }
        )
        .assign(
            mean_plays_per_listener=lambda d: (
                d["total_plays"] / d["unique_listeners"]
            ).round(2),
            listener_share_pct=lambda d: (
                100.0 * d["unique_listeners"] / ua["userID"].nunique()
            ).round(2),
            play_share_pct=lambda d: (
                100.0 * d["total_plays"] / ua["weight"].sum()
            ).round(3),
        )
    )
    top20_by_listeners_df = artist_summary_df.sort_values(
        ["unique_listeners", "total_plays"], ascending=False
    ).head(20).reset_index(drop=True)
    top20_by_plays_df = artist_summary_df.sort_values(
        ["total_plays", "unique_listeners"], ascending=False
    ).head(20).reset_index(drop=True)

    # Tagging summary (secondary files in HetRec 2011)
    ut = tables["user_taggedartists"]
    tagging_stats = {
        "total_tags_catalog": int(len(tables["tags"])),
        "total_tag_assignments": int(len(ut)),
        "distinct_users_tagging": int(ut["userID"].nunique()),
        "distinct_artists_tagged": int(ut["artistID"].nunique()),
        "distinct_tags_used": int(ut["tagID"].nunique()),
        "avg_tas_per_all_users": round(float(len(ut) / ua["userID"].nunique()), 3),
        "avg_tas_per_tagged_artist": round(float(len(ut) / ut["artistID"].nunique()), 3),
    }

    core_statistics = {
        "total_users": int(ua["userID"].nunique()),
        "total_artists_catalog": int(len(artists)),
        "total_artists_listened": int(ua["artistID"].nunique()),
        "total_listening_interactions": int(len(ua)),
        "total_play_count_sum": int(ua["weight"].sum()),
        "total_friendship_rows_directed": social_stats["total_directed_rows"],
        "total_friendship_pairs_undirected": social_stats["unique_undirected_friendships"],
        "avg_unique_artists_per_user": round(float(user_unique_artists.mean()), 4),
        "avg_total_plays_per_user": round(float(user_total_plays.mean()), 4),
        "avg_listeners_per_artist": round(float(artist_listeners.mean()), 4),
        "avg_friends_per_user": round(float(degree_series.mean()), 4),
        "per_user_unique_artists_stats": _describe_numeric(user_unique_artists),
        "per_user_total_plays_stats": _describe_numeric(user_total_plays),
        "per_artist_listeners_stats": _describe_numeric(artist_listeners),
        "per_artist_total_plays_stats": _describe_numeric(artist_plays),
        "per_user_friends_stats": social_stats["degree_stats_all_users"],
    }

    metrics: Dict[str, Any] = {
        "dataset_name": "Last.fm HetRec 2011 (hetrec2011-lastfm-2k)",
        "official_source": "https://grouplens.org/datasets/hetrec-2011/",
        "file_inventory": file_inventory,
        "core_statistics": core_statistics,
        "play_count_analysis": play_count_analysis,
        "missing_and_duplicates": missing_and_dups,
        "friendship_graph": social_stats,
        "id_consistency": id_consistency,
        "tagging_overview": tagging_stats,
        "recommender_readiness": readiness_full,
        "top20_artists_by_listeners": top20_by_listeners_df.to_dict(orient="records"),
        "top20_artists_by_total_plays": top20_by_plays_df.to_dict(orient="records"),
    }

    artifacts_data: Dict[str, Any] = {
        "degree_series": degree_series,
        "user_unique_artists": user_unique_artists,
        "user_total_plays": user_total_plays,
        "artist_listeners": artist_listeners,
        "artist_plays": artist_plays,
        "artist_summary_df": artist_summary_df,
        "top20_by_listeners_df": top20_by_listeners_df,
        "top20_by_plays_df": top20_by_plays_df,
        "homophily_arrays": homophily_arrays,
    }

    return metrics, tables, artifacts_data
