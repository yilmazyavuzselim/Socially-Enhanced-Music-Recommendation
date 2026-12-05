"""Export Phase 1 inspection statistics as clean CSV tables under results/tables/."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from src.config import RESULTS_TABLES_DIR


def export_inspection_tables(
    metrics: Dict[str, Any],
    artifacts_data: Dict[str, Any],
    tables_dir: Path = RESULTS_TABLES_DIR,
) -> List[str]:
    """Export all structured Phase 1 statistical tables to CSV files.

    Args:
        metrics: Output dictionary from ``run_full_inspection``.
        artifacts_data: Helper DataFrames/Series from ``run_full_inspection``.
        tables_dir: Output directory (default: ``results/tables``).

    Returns:
        List of generated table filenames.
    """
    tables_dir.mkdir(parents=True, exist_ok=True)
    created_files: List[str] = []

    # 1. File inventory
    inv_rows = []
    for item in metrics["file_inventory"]:
        inv_rows.append(
            {
                "filename": item["filename"],
                "size_bytes": item["size_bytes"],
                "size_kb": item["size_kb"],
                "encoding_detected": item["encoding_used"],
                "utf8_valid": item["utf8_valid"],
                "delimiter": item["delimiter"],
                "columns": ", ".join(item["columns"]),
                "data_rows": item["data_rows"],
                "malformed_column_lines": item["malformed_column_lines"],
                "lines_with_double_quotes": item["lines_with_double_quotes"],
                "sha256": item["sha256"],
            }
        )
    f1 = tables_dir / "01_file_inventory.csv"
    pd.DataFrame(inv_rows).to_csv(f1, index=False, encoding="utf-8")
    created_files.append(f1.name)

    # 2. Core dataset summary statistics
    core = metrics["core_statistics"]
    mat = metrics["recommender_readiness"]["interaction_matrix"]
    social = metrics["friendship_graph"]
    core_rows = [
        ("Toplam Kullanıcı Sayısı", core["total_users"], "Tüm dosyalarda birebir aynı 1.892 kullanıcı"),
        ("Toplam Sanatçı Sayısı (artists.dat)", core["total_artists_catalog"], "user_artists.dat ile %100 birebir eşleşir"),
        ("Toplam Dinleme Etkileşimi", core["total_listening_interactions"], "Benzersiz (userID, artistID) çifti"),
        ("Toplam Dinleme Sayısı (weight toplamı)", core["total_play_count_sum"], "Tüm kullanıcı-sanatçı dinleme ağırlıkları toplamı"),
        ("Kullanıcı-Sanatçı Matrisi Hücre Sayısı", mat["total_matrix_cells"], "1.892 x 17.632"),
        ("Matris Yoğunluğu (%)", mat["density_pct"], "Etkileşim bulunan hücre oranı"),
        ("Matris Seyrekliği (%)", mat["sparsity_pct"], "Boş hücre oranı"),
        ("Toplam Arkadaşlık Satırı (Yönlü)", core["total_friendship_rows_directed"], "user_friends.dat satır sayısı"),
        ("Toplam Arkadaşlık İlişkisi (Çift Yönlü / Benzersiz Çift)", core["total_friendship_pairs_undirected"], "%100 karşılıklı (25.434 / 2)"),
        ("Kullanıcı Başına Ortalama Benzersiz Sanatçı", core["avg_unique_artists_per_user"], "Medyan = 50,0; kullanıcıların %96,67'si tam 50 sanatçı"),
        ("Kullanıcı Başına Ortalama Toplam Dinleme (Play Count)", core["avg_total_plays_per_user"], "Medyan = 21.573,0"),
        ("Sanatçı Başına Ortalama Dinleyici Sayısı", core["avg_listeners_per_artist"], "Medyan = 1,0; sanatçıların %60,57'si tek dinleyicili"),
        ("Kullanıcı Başına Ortalama Arkadaş Sayısı", core["avg_friends_per_user"], "Medyan = 6,0; min = 1, maks = 119"),
        ("Sosyal Ağ Karşılıklılık (Reciprocity) Oranı", social["reciprocity_ratio"], "1,0000 -> tam simetrik (çift yönlü)"),
    ]
    f2 = tables_dir / "02_core_dataset_statistics.csv"
    pd.DataFrame(core_rows, columns=["metric", "value", "notes"]).to_csv(
        f2, index=False, encoding="utf-8"
    )
    created_files.append(f2.name)

    # 3. Full numerical distributions
    dist_map = [
        ("Play Count (weight)", metrics["play_count_analysis"]["descriptive_stats"]),
        ("log10(Play Count)", metrics["play_count_analysis"]["log10_descriptive_stats"]),
        ("Kullanıcı Başına Benzersiz Sanatçı", core["per_user_unique_artists_stats"]),
        ("Kullanıcı Başına Toplam Dinleme", core["per_user_total_plays_stats"]),
        ("Sanatçı Başına Benzersiz Dinleyici", core["per_artist_listeners_stats"]),
        ("Sanatçı Başına Toplam Dinleme", core["per_artist_total_plays_stats"]),
        ("Kullanıcı Başına Arkadaş Sayısı", core["per_user_friends_stats"]),
    ]
    dist_rows = []
    for label, stats_dict in dist_map:
        row = {"distribution": label}
        for key, val in stats_dict.items():
            row[key] = round(val, 4) if isinstance(val, float) else val
        dist_rows.append(row)
    f3 = tables_dir / "03_distribution_statistics.csv"
    pd.DataFrame(dist_rows).to_csv(f3, index=False, encoding="utf-8")
    created_files.append(f3.name)

    # 4. Missing values and duplicates audit
    miss = metrics["missing_and_duplicates"]["missing"]
    dups = metrics["missing_and_duplicates"]["duplicates_and_anomalies"]
    audit_rows = []
    for table_key, m_info in miss.items():
        d_info = dups[table_key]
        empty_cols = [
            f"{col}: {cinfo['empty_or_whitespace_count']}"
            for col, cinfo in m_info["columns"].items()
            if cinfo["empty_or_whitespace_count"] > 0
        ]
        na_like_cols = [
            f"{col}: {cinfo['na_like_literal_count']} ({', '.join(cinfo['na_like_literal_examples'])})"
            for col, cinfo in m_info["columns"].items()
            if cinfo["na_like_literal_count"] > 0
        ]
        key_dup_notes = []
        for k, v in d_info.items():
            if k in {"row_count", "exact_duplicate_rows"}:
                continue
            key_dup_notes.append(f"{k}={v}")
        audit_rows.append(
            {
                "table": table_key,
                "row_count": m_info["row_count"],
                "total_empty_cells": m_info["total_empty_cells"],
                "empty_columns_detail": "; ".join(empty_cols) if empty_cols else "Yok",
                "na_like_literal_strings": "; ".join(na_like_cols) if na_like_cols else "Yok",
                "exact_duplicate_rows": d_info["exact_duplicate_rows"],
                "key_duplicates_and_anomalies": "; ".join(key_dup_notes),
            }
        )
    f4 = tables_dir / "04_missing_and_duplicates_audit.csv"
    pd.DataFrame(audit_rows).to_csv(f4, index=False, encoding="utf-8")
    created_files.append(f4.name)

    # 5. Cross-file ID consistency matrix
    idc = metrics["id_consistency"]
    id_rows = [
        ("userID", "user_artists.dat", idc["users"]["user_artists_count"], 0, "Referans kullanıcı kümesi"),
        ("userID", "user_friends.dat (userID)", idc["users"]["user_friends_userID_count"], idc["users"]["in_user_friends_not_in_user_artists"], "user_artists ile %100 aynı"),
        ("userID", "user_friends.dat (friendID)", idc["users"]["user_friends_friendID_count"], idc["users"]["in_user_friends_not_in_user_artists"], "userID kümesi ile %100 aynı"),
        ("userID", "user_taggedartists.dat", idc["users"]["user_taggedartists_count"], idc["users"]["in_tagged_not_in_user_artists"], "user_artists ile %100 aynı"),
        ("userID", "user_taggedartists-timestamps.dat", idc["users"]["user_taggedartists_timestamps_count"], 0, "user_taggedartists ile %100 aynı"),
        ("artistID", "artists.dat (katalog)", idc["artists"]["artists_catalog_count"], 0, "Referans sanatçı kataloğu"),
        ("artistID", "user_artists.dat", idc["artists"]["user_artists_count"], idc["artists"]["in_user_artists_not_in_catalog"], "artists.dat ile %100 birebir eşleşir"),
        ("artistID", "user_taggedartists.dat", idc["artists"]["user_taggedartists_count"], idc["artists"]["in_tagged_not_in_catalog"], "390 sanatçı ID'si artists.dat ve user_artists.dat içinde yok"),
        ("artistID", "user_taggedartists-timestamps.dat", idc["artists"]["user_taggedartists_timestamps_count"], idc["artists"]["in_tagged_not_in_catalog"], "user_taggedartists.dat ile birebir aynı"),
        ("tagID", "tags.dat (katalog)", idc["tags"]["tags_catalog_count"], 0, "2.197 etiket hiç kullanılmamış"),
        ("tagID", "user_taggedartists.dat", idc["tags"]["user_taggedartists_count"], idc["tags"]["in_used_not_in_catalog"], "Kullanılan tüm tagID'ler tags.dat içinde mevcut"),
    ]
    f5 = tables_dir / "05_id_consistency_matrix.csv"
    pd.DataFrame(
        id_rows,
        columns=["entity_type", "file", "distinct_id_count", "ids_missing_from_reference", "notes"],
    ).to_csv(f5, index=False, encoding="utf-8")
    created_files.append(f5.name)

    # 6. Social network topology & homophily table
    hom = metrics["recommender_readiness"]["social_homophily_diagnostic"]
    topo_rows = [
        ("Yönlü Arkadaşlık Satırı", social["total_directed_rows"]),
        ("Benzersiz Yönsüz Arkadaşlık Kenarı", social["unique_undirected_friendships"]),
        ("Öz-Döngü (Self-Loop) Sayısı", social["self_loops"]),
        ("Tek Yönlü (Asimetrik) Kenar Sayısı", social["asymmetric_directed_edges"]),
        ("Karşılıklılık (Reciprocity) Oranı", social["reciprocity_ratio"]),
        ("Çift Yönlü / Simetrik Yapı", social["is_strictly_bidirectional"]),
        ("Arkadaşı Olmayan (İzole) Kullanıcı Sayısı", social["listening_users_with_zero_friends"]),
        ("Tek Arkadaşlı Kullanıcı Sayısı", social["users_with_1_friend"]),
        ("Graf Yoğunluğu (Density)", social["graph_density"]),
        ("Bağlı Bileşen (Connected Components) Sayısı", social["connected_components_count"]),
        ("En Büyük Bağlı Bileşen (Giant Component) Düğüm Sayısı", social["giant_component_nodes"]),
        ("En Büyük Bağlı Bileşen Oranı (%)", social["giant_component_pct"]),
        ("Ortalama En Kısa Yol Uzunluğu (Giant Component)", social["giant_component_avg_shortest_path"]),
        ("Çap / Diameter (Giant Component)", social["giant_component_diameter"]),
        ("Toplam Üçgen (Triangle) Sayısı", social["total_triangles"]),
        ("Küresel Geçişkenlik (Global Transitivity)", social["global_transitivity"]),
        ("Ortalama Yerel Kümelenme Katsayısı", social["average_local_clustering"]),
        ("Derece Assortativitesi (Degree Assortativity)", social["degree_assortativity"]),
        ("Arkadaş Çiftleri Ortalama Jaccard Benzerliği", hom["friend_pairs_mean_jaccard"]),
        ("Rastgele Çiftler Ortalama Jaccard Benzerliği", hom["random_pairs_mean_jaccard"]),
        ("Homofili Artış Oranı (Friend / Random Lift)", hom["jaccard_lift_ratio"]),
        ("Arkadaş Çiftleri Ortalama Ortak Sanatçı", hom["friend_pairs_mean_shared_artists"]),
        ("Rastgele Çiftler Ortalama Ortak Sanatçı", hom["random_pairs_mean_shared_artists"]),
        ("Kullanıcı Sanatçılarının Arkadaş Havuzunda Bulunma Oranı (Ort. %)", hom["mean_fraction_of_user_artists_covered_by_friends"]),
        ("Spearman Korelasyonu (Arkadaş Sayısı vs Toplam Dinleme)", hom["spearman_friend_count_vs_total_plays_rho"]),
    ]
    f6 = tables_dir / "06_social_network_topology.csv"
    pd.DataFrame(topo_rows, columns=["metric", "value"]).to_csv(
        f6, index=False, encoding="utf-8"
    )
    created_files.append(f6.name)

    # 7 & 8. Top 20 artists tables
    f7 = tables_dir / "07_top20_artists_by_listeners.csv"
    artifacts_data["top20_by_listeners_df"].to_csv(f7, index=False, encoding="utf-8")
    created_files.append(f7.name)

    f8 = tables_dir / "08_top20_artists_by_total_plays.csv"
    artifacts_data["top20_by_plays_df"].to_csv(f8, index=False, encoding="utf-8")
    created_files.append(f8.name)

    # 9. Top 10 extreme single interactions
    f9 = tables_dir / "09_top10_extreme_play_counts.csv"
    pd.DataFrame(metrics["play_count_analysis"]["top10_single_interactions"]).to_csv(
        f9, index=False, encoding="utf-8"
    )
    created_files.append(f9.name)

    return created_files
