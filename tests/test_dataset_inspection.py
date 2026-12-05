"""Automated verification tests for Phase 1: Last.fm HetRec 2011 Dataset Inspection."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.config import (
    DATA_RAW_DIR,
    PHASE01_REPORT_DIR,
    RESULTS_FIGURES_DIR,
    RESULTS_TABLES_DIR,
)
from src.data_download import compute_sha256
from src.data_inspection import (
    RAW_FILE_SPECS,
    inspect_friendship_graph,
    inspect_id_consistency,
    inspect_missing_and_duplicates,
    load_raw_tables,
    run_full_inspection,
)

# Official unmodified HetRec 2011 Last.fm archive & file checksums verified upon download
EXPECTED_SHA256 = {
    "hetrec2011-lastfm-2k.zip": "6738f48195667ff03caaab4d32ca9a3133d8cc026b7c3cdaf6ce1010e913c59c",
    "artists.dat": "c173881362c6b28551368fecb3c0be5a6a30a6cd859e1f5775413dfe46d48648",
    "user_artists.dat": "001400dc3c7d2667fca6e4ea6dc6acc31a9dd28ad5cd0f74cea988c019934d3b",
    "user_friends.dat": "9a3a8f7fa5f5ec832335e5b58ed69a4cf27c6f6f6afcde62134810eea46445a7",
    "tags.dat": "e95175f259be4c0c47644ae23d66131cd6d5767142a1405000e79f5584691d70",
    "user_taggedartists.dat": "d31fe938fcfeed6f0059f37a36b156f63674d073fc2553e5cc9dc1595e365bc7",
    "user_taggedartists-timestamps.dat": "ec753318e453b15356853674b687da44d9f8c7e1215e1e0ff27aaa5f52e322bd",
    "readme.txt": "6fe5d1e6f67b025fc50cd70883dd1a1ff16c5ff37b5b7abfb33644b83468b209",
}


@pytest.fixture(scope="module")
def raw_tables() -> dict[str, pd.DataFrame]:
    return load_raw_tables(DATA_RAW_DIR)


@pytest.fixture(scope="module")
def inspection_metrics() -> dict:
    metrics, _, _ = run_full_inspection(DATA_RAW_DIR)
    return metrics


def test_raw_files_exist_and_unmodified() -> None:
    """Verify every original HetRec 2011 file exists and matches its unmodified SHA-256."""
    for filename, expected_hash in EXPECTED_SHA256.items():
        path = DATA_RAW_DIR / filename
        assert path.exists(), f"Missing raw dataset file: {path}"
        assert compute_sha256(path) == expected_hash, f"Checksum mismatch for {filename}"


def test_raw_table_row_counts_match_official_readme(raw_tables: dict[str, pd.DataFrame]) -> None:
    """Verify exact row counts match the official HetRec 2011 readme.txt specifications."""
    assert len(raw_tables["artists"]) == 17632
    assert len(raw_tables["tags"]) == 11946
    assert len(raw_tables["user_artists"]) == 92834
    assert len(raw_tables["user_friends"]) == 25434
    assert len(raw_tables["user_taggedartists"]) == 186479
    assert len(raw_tables["user_taggedartists_timestamps"]) == 186479


def test_core_user_artist_and_play_count_metrics(inspection_metrics: dict) -> None:
    """Verify key descriptive statistics against independent invariants."""
    core = inspection_metrics["core_statistics"]
    assert core["total_users"] == 1892
    assert core["total_artists_catalog"] == 17632
    assert core["total_artists_listened"] == 17632
    assert core["total_listening_interactions"] == 92834
    assert core["total_play_count_sum"] == 69183975
    assert pytest.approx(core["avg_unique_artists_per_user"], abs=1e-3) == 92834 / 1892
    assert pytest.approx(core["avg_friends_per_user"], abs=1e-3) == 25434 / 1892

    w_stats = inspection_metrics["play_count_analysis"]["descriptive_stats"]
    assert w_stats["min"] == 1.0
    assert w_stats["max"] == 352698.0
    assert w_stats["median"] == 260.0


def test_missing_values_and_duplicates_audit(raw_tables: dict[str, pd.DataFrame]) -> None:
    """Verify missing value counts, literal 'none' tag preservation, and zero key duplicates."""
    audit = inspect_missing_and_duplicates(raw_tables)
    miss = audit["missing"]
    dups = audit["duplicates_and_anomalies"]

    # Artists: only pictureURL has 444 empty entries
    assert miss["artists"]["total_empty_cells"] == 444
    assert miss["artists"]["columns"]["pictureURL"]["empty_or_whitespace_count"] == 444
    assert miss["artists"]["columns"]["name"]["empty_or_whitespace_count"] == 0

    # Tags: 0 true missing cells; 1 literal "none" tag preserved
    assert miss["tags"]["total_empty_cells"] == 0
    assert miss["tags"]["columns"]["tagValue"]["na_like_literal_count"] == 1
    assert "none" in miss["tags"]["columns"]["tagValue"]["na_like_literal_examples"]

    # Core listening & friendship tables: zero missing, zero duplicates, zero non-positive weights
    assert miss["user_artists"]["total_empty_cells"] == 0
    assert miss["user_friends"]["total_empty_cells"] == 0
    assert dups["user_artists"]["duplicate_user_artist_pairs"] == 0
    assert dups["user_artists"]["non_positive_weight_rows"] == 0
    assert dups["user_friends"]["duplicate_directed_pairs"] == 0
    assert dups["user_friends"]["self_loop_rows"] == 0


def test_friendship_graph_is_strictly_bidirectional(raw_tables: dict[str, pd.DataFrame]) -> None:
    """Verify friendship relations are 100% symmetric (bidirectional) with 12,717 undirected pairs."""
    social, degrees = inspect_friendship_graph(
        raw_tables["user_friends"], raw_tables["user_artists"]
    )
    assert social["total_directed_rows"] == 25434
    assert social["unique_undirected_friendships"] == 12717
    assert social["asymmetric_directed_edges"] == 0
    assert social["self_loops"] == 0
    assert social["reciprocity_ratio"] == 1.0
    assert social["is_strictly_bidirectional"] is True
    assert social["listening_users_with_zero_friends"] == 0
    assert int(degrees.sum()) == 25434
    assert int(degrees.min()) == 1
    assert int(degrees.max()) == 119


def test_cross_file_id_consistency(raw_tables: dict[str, pd.DataFrame]) -> None:
    """Verify 100% user/artist alignment across core tables and detect 390 orphan tagged artistIDs."""
    idc = inspect_id_consistency(raw_tables)
    assert idc["users"]["user_artists_equals_user_friends"] is True
    assert idc["users"]["user_friends_src_equals_dst"] is True
    assert idc["users"]["in_user_artists_not_in_user_friends"] == 0
    assert idc["users"]["in_user_friends_not_in_user_artists"] == 0
    assert idc["artists"]["artists_catalog_equals_user_artists"] is True
    assert idc["artists"]["in_user_artists_not_in_catalog"] == 0
    assert idc["artists"]["in_tagged_not_in_catalog"] == 390
    assert idc["tags"]["in_used_not_in_catalog"] == 0


def test_social_homophily_signal_is_positive(inspection_metrics: dict) -> None:
    """Verify descriptive social homophily finding is positive and statistically significant."""
    hom = inspection_metrics["recommender_readiness"]["social_homophily_diagnostic"]
    assert hom["num_friend_pairs_evaluated"] == 12717
    assert hom["friend_pairs_mean_jaccard"] > hom["random_pairs_mean_jaccard"]
    assert hom["jaccard_lift_ratio"] > 3.0
    assert hom["mannwhitney_p_value"] < 1e-10


def test_generated_outputs_exist_and_are_consistent(inspection_metrics: dict) -> None:
    """Verify all Phase 1 tables, figures, Markdown, DOCX, and JSON outputs exist and align."""
    expected_tables = [
        "01_file_inventory.csv",
        "02_core_dataset_statistics.csv",
        "03_distribution_statistics.csv",
        "04_missing_and_duplicates_audit.csv",
        "05_id_consistency_matrix.csv",
        "06_social_network_topology.csv",
        "07_top20_artists_by_listeners.csv",
        "08_top20_artists_by_total_plays.csv",
        "09_top10_extreme_play_counts.csv",
    ]
    for name in expected_tables:
        p = RESULTS_TABLES_DIR / name
        assert p.exists() and p.stat().st_size > 0, f"Missing or empty table: {p}"

    expected_figures = [
        "01_play_count_distribution.png",
        "02_user_activity_distribution.png",
        "03_artist_popularity_long_tail.png",
        "04_top15_artists_comparison.png",
        "05_social_network_degree_distribution.png",
        "06_social_homophily_and_id_consistency.png",
    ]
    for name in expected_figures:
        p = RESULTS_FIGURES_DIR / name
        assert p.exists() and p.stat().st_size > 10_000, f"Missing or tiny figure: {p}"

    md_path = PHASE01_REPORT_DIR / "Dataset_Inspection_Report.md"
    docx_path = PHASE01_REPORT_DIR / "Dataset_Inspection_Report.docx"
    json_path = PHASE01_REPORT_DIR / "Dataset_Inspection_Summary.json"

    for p in (md_path, docx_path, json_path):
        assert p.exists() and p.stat().st_size > 0, f"Missing report artifact: {p}"

    summary = json.loads(json_path.read_text(encoding="utf-8"))
    assert summary["key_findings"]["total_users"] == inspection_metrics["core_statistics"]["total_users"]
    assert (
        summary["key_findings"]["total_listening_interactions"]
        == inspection_metrics["core_statistics"]["total_listening_interactions"]
    )
    assert (
        summary["key_findings"]["total_friendship_pairs_undirected"]
        == inspection_metrics["core_statistics"]["total_friendship_pairs_undirected"]
    )

    md_text = md_path.read_text(encoding="utf-8")
    for fig in expected_figures:
        assert f"../../results/figures/{fig}" in md_text, f"Figure link missing in Markdown: {fig}"
