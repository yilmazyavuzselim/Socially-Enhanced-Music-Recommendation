"""Publication-quality visualizations for Phase 1 dataset inspection."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless/reproducible rendering

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import RESULTS_FIGURES_DIR


PALETTE = {
    "primary": "#1F4E79",     # Deep academic blue
    "secondary": "#2E86AB",   # Medium steel blue
    "accent": "#D95F02",      # Warm burnt orange
    "teal": "#1B9E77",        # Emerald teal
    "purple": "#7570B3",      # Muted indigo
    "danger": "#C0392B",      # Crimson highlight
    "muted": "#7F8C8D",       # Neutral slate gray
    "bg_box": "#F4F6F9",      # Soft callout tint
}


def _configure_style() -> None:
    """Configure consistent, clean academic typography and axes styling."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#CCCCCC",
            "axes.linewidth": 0.9,
            "grid.color": "#E6E6E6",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "font.family": "DejaVu Sans",
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.2,
            "figure.titlesize": 14,
            "figure.titleweight": "bold",
        }
    )


def _plot_01_play_count_distribution(
    ua: pd.DataFrame, metrics: Dict[str, Any], out_path: Path
) -> None:
    """Plot play count (weight) log-distribution and log-log CCDF heavy tail."""
    weights = ua["weight"].to_numpy(dtype=np.float64)
    log_weights = np.log10(weights)
    w_stats = metrics["play_count_analysis"]["descriptive_stats"]
    lw_stats = metrics["play_count_analysis"]["log10_descriptive_stats"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=300)

    # Panel A: log10(weight) histogram + KDE
    sns.histplot(
        log_weights,
        bins=45,
        kde=True,
        stat="density",
        color=PALETTE["primary"],
        alpha=0.65,
        edgecolor="white",
        linewidth=0.4,
        ax=ax1,
    )
    markers = [
        (np.log10(w_stats["median"]), f"Medyan: {w_stats['median']:,.0f}", PALETTE["teal"], "-"),
        (np.log10(w_stats["mean"]), f"Ortalama: {w_stats['mean']:,.1f}", PALETTE["accent"], "--"),
        (np.log10(w_stats["p95"]), f"P95: {w_stats['p95']:,.0f}", PALETTE["purple"], "-."),
        (np.log10(w_stats["p99"]), f"P99: {w_stats['p99']:,.0f}", PALETTE["danger"], ":"),
    ]
    for xpos, label, color, ls in markers:
        ax1.axvline(xpos, color=color, linestyle=ls, linewidth=1.8, label=label)

    ax1.set_title("A. Dinleme Sayısı Dağılımı — log10(weight)")
    ax1.set_xlabel("log10(Dinleme Sayısı / weight)")
    ax1.set_ylabel("Olasılık Yoğunluğu")
    ax1.set_xticks([0, 1, 2, 3, 4, 5])
    ax1.set_xticklabels(["10⁰\n(1)", "10¹\n(10)", "10²\n(100)", "10³\n(1K)", "10⁴\n(10K)", "10⁵\n(100K)"])
    ax1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92)

    info_text = (
        f"Ham weight:\n"
        f"• Çarpıklık: {w_stats['skewness']:.2f}\n"
        f"• Basıklık: {w_stats['kurtosis_excess']:.1f}\n"
        f"• Maks: {w_stats['max']:,.0f}\n"
        f"log10(weight):\n"
        f"• Çarpıklık: {lw_stats['skewness']:.2f}\n"
        f"• Basıklık: {lw_stats['kurtosis_excess']:.2f}"
    )
    ax1.text(
        0.97,
        0.96,
        info_text,
        transform=ax1.transAxes,
        ha="right",
        va="top",
        fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.45", facecolor=PALETTE["bg_box"], edgecolor="#CCCCCC"),
    )

    # Panel B: Log-log CCDF P(Weight >= x)
    sorted_w = np.sort(weights)
    ccdf = 1.0 - np.arange(len(sorted_w), dtype=np.float64) / len(sorted_w)
    # Downsample smoothly for clean vector curve while preserving tail points
    step_idx = np.unique(
        np.concatenate(
            [
                np.linspace(0, len(sorted_w) - 1000, 1500, dtype=int),
                np.arange(max(0, len(sorted_w) - 1000), len(sorted_w), dtype=int),
            ]
        )
    )
    ax2.loglog(
        sorted_w[step_idx],
        ccdf[step_idx],
        color=PALETTE["secondary"],
        linewidth=2.2,
        label="Ampirik CCDF: P(weight ≥ x)",
    )

    ax2.axvline(1000, color=PALETTE["purple"], linestyle="--", linewidth=1.3, alpha=0.85)
    ax2.axvline(10000, color=PALETTE["accent"], linestyle="--", linewidth=1.3, alpha=0.85)
    ax2.axvline(100000, color=PALETTE["danger"], linestyle=":", linewidth=1.5, alpha=0.9)

    pc = metrics["play_count_analysis"]
    ax2.annotate(
        f"> 1.000\n({pc['weight_gt_1000_count']:,} | %{pc['weight_gt_1000_pct']})",
        xy=(1000, pc["weight_gt_1000_pct"] / 100.0),
        xytext=(150, 0.045),
        arrowprops=dict(arrowstyle="->", color=PALETTE["purple"], lw=1.1),
        fontsize=8.6,
        color=PALETTE["purple"],
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#DDDDDD"),
    )
    ax2.annotate(
        f"> 10.000\n({pc['weight_gt_10000_count']:,} | %{pc['weight_gt_10000_pct']})",
        xy=(10000, pc["weight_gt_10000_pct"] / 100.0),
        xytext=(450, 0.0022),
        arrowprops=dict(arrowstyle="->", color=PALETTE["accent"], lw=1.1),
        fontsize=8.6,
        color=PALETTE["accent"],
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#DDDDDD"),
    )
    ax2.annotate(
        f"> 100.000 ({pc['weight_gt_100000_count']} kayıt)\nMaks: 352.698",
        xy=(100000, pc["weight_gt_100000_count"] / len(sorted_w)),
        xytext=(3000, 0.00018),
        arrowprops=dict(arrowstyle="->", color=PALETTE["danger"], lw=1.1),
        fontsize=8.6,
        color=PALETTE["danger"],
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#DDDDDD"),
    )

    ax2.set_title("B. Ağır Kuyruk Analizi — Tamamlayıcı Kümülatif Dağılım (Log-Log)")
    ax2.set_xlabel("Dinleme Sayısı Eşiği x (log ölçek)")
    ax2.set_ylabel("P(weight ≥ x) (log ölçek)")
    ax2.legend(loc="lower left", frameon=True, facecolor="white")

    fig.suptitle("Last.fm HetRec 2011 — Etkileşim Bazlı Dinleme Sayısı (weight) Dağılımı (N = 92.834)")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_02_user_activity_distribution(
    user_unique_artists: pd.Series,
    user_total_plays: pd.Series,
    metrics: Dict[str, Any],
    out_path: Path,
) -> None:
    """Plot unique artists per user (highlighting 50-cap) and total plays per user."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=300)

    # Panel A: Grouped breakdown of unique artists per user
    bins_labels = ["1–9", "10–19", "20–29", "30–39", "40–49", "Tam 50"]
    vals = [
        int((user_unique_artists < 10).sum()),
        int(((user_unique_artists >= 10) & (user_unique_artists < 20)).sum()),
        int(((user_unique_artists >= 20) & (user_unique_artists < 30)).sum()),
        int(((user_unique_artists >= 30) & (user_unique_artists < 40)).sum()),
        int(((user_unique_artists >= 40) & (user_unique_artists < 50)).sum()),
        int((user_unique_artists == 50).sum()),
    ]
    colors = [PALETTE["danger"], PALETTE["accent"], PALETTE["secondary"], PALETTE["secondary"], PALETTE["secondary"], PALETTE["primary"]]
    bars = ax1.bar(bins_labels, vals, color=colors, edgecolor="white", linewidth=0.8)
    ax1.set_yscale("log")
    ax1.set_ylim(1, 5000)
    for bar, v in zip(bars, vals):
        pct = 100.0 * v / len(user_unique_artists)
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            v * 1.18,
            f"{v:,}\n(%{pct:.2f})",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold" if v == max(vals) else "normal",
        )

    ax1.set_title("A. Kullanıcı Başına Benzersiz Sanatçı Sayısı (Üst Sınır = 50)")
    ax1.set_xlabel("Dinlenen Benzersiz Sanatçı Aralığı")
    ax1.set_ylabel("Kullanıcı Sayısı (log ölçek)")

    upt = metrics["recommender_readiness"]["user_profile_thresholds"]
    note = (
        f"Ortalama: {metrics['core_statistics']['avg_unique_artists_per_user']:.2f} | Medyan: 50\n"
        f"• Tam 50 sanatçı: {upt['users_with_exactly_50_artists']:,} (%{upt['users_with_exactly_50_artists_pct']})\n"
        f"• < 50 sanatçı: {upt['users_with_lt_50_artists']} kullanıcı\n"
        f"• < 10 sanatçı: {upt['users_with_lt_10_artists']} | Tek sanatçı: {upt['users_with_exactly_1_artist']}"
    )
    ax1.text(
        0.03,
        0.95,
        note,
        transform=ax1.transAxes,
        ha="left",
        va="top",
        fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.45", facecolor=PALETTE["bg_box"], edgecolor="#CCCCCC"),
    )

    # Panel B: Total plays per user (log10)
    log_plays = np.log10(user_total_plays.to_numpy(dtype=np.float64))
    p_stats = metrics["core_statistics"]["per_user_total_plays_stats"]
    sns.histplot(
        log_plays,
        bins=38,
        kde=True,
        color=PALETTE["teal"],
        alpha=0.65,
        edgecolor="white",
        linewidth=0.4,
        ax=ax2,
    )
    ax2.axvline(np.log10(p_stats["median"]), color=PALETTE["primary"], linestyle="-", linewidth=1.8, label=f"Medyan: {p_stats['median']:,.0f}")
    ax2.axvline(np.log10(p_stats["mean"]), color=PALETTE["accent"], linestyle="--", linewidth=1.8, label=f"Ortalama: {p_stats['mean']:,.0f}")
    ax2.axvline(np.log10(p_stats["p95"]), color=PALETTE["danger"], linestyle=":", linewidth=1.8, label=f"P95: {p_stats['p95']:,.0f}")

    ax2.set_title("B. Kullanıcı Başına Toplam Dinleme Hacmi — log10(Toplam Play)")
    ax2.set_xlabel("log10(Kullanıcı Toplam Dinleme Sayısı)")
    ax2.set_ylabel("Kullanıcı Sayısı")
    ax2.set_xticks([1, 2, 3, 4, 5])
    ax2.set_xticklabels(["10¹\n(10)", "10²\n(100)", "10³\n(1K)", "10⁴\n(10K)", "10⁵\n(100K)"])
    ax2.legend(loc="upper left", frameon=True, facecolor="white")

    ax2.text(
        0.03,
        0.65,
        f"Min: {p_stats['min']:,.0f}\nQ25: {p_stats['q25']:,.0f}\nQ75: {p_stats['q75']:,.0f}\nMaks: {p_stats['max']:,.0f}",
        transform=ax2.transAxes,
        ha="left",
        va="top",
        fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.4", facecolor=PALETTE["bg_box"], edgecolor="#CCCCCC"),
    )

    fig.suptitle("Kullanıcı Dinleme Aktivitesi ve Profil Uzunluğu Analizi (U = 1.892 Kullanıcı)")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_03_artist_popularity_long_tail(
    artist_listeners: pd.Series,
    artist_plays: pd.Series,
    metrics: Dict[str, Any],
    out_path: Path,
) -> None:
    """Plot log-log rank-frequency curve and Pareto/Lorenz concentration curves."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=300)

    # Panel A: Rank-frequency curve (log-log)
    sorted_listeners = np.sort(artist_listeners.to_numpy(dtype=np.float64))[::-1]
    ranks = np.arange(1, len(sorted_listeners) + 1)
    ax1.loglog(ranks, sorted_listeners, color=PALETTE["primary"], linewidth=2.2)
    ax1.fill_between(ranks, sorted_listeners, 1, color=PALETTE["secondary"], alpha=0.14)

    n_single = metrics["recommender_readiness"]["artist_cold_start_and_concentration"]["artists_with_1_listener"]
    pct_single = metrics["recommender_readiness"]["artist_cold_start_and_concentration"]["artists_with_1_listener_pct"]
    first_single_rank = int(np.argmax(sorted_listeners == 1)) + 1

    ax1.axvline(first_single_rank, color=PALETTE["danger"], linestyle="--", linewidth=1.4)
    ax1.annotate(
        f"Tek dinleyicili uzun kuyruk başlangıcı\nSıra ≥ {first_single_rank:,} ({n_single:,} sanatçı = %{pct_single})",
        xy=(first_single_rank, 1.05),
        xytext=(25, 2.8),
        arrowprops=dict(arrowstyle="->", color=PALETTE["danger"], lw=1.2),
        fontsize=8.8,
        color=PALETTE["danger"],
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#DDDDDD"),
    )
    ax1.annotate(
        "1. Lady Gaga\n(611 dinleyici)",
        xy=(1, 611),
        xytext=(18, 420),
        arrowprops=dict(arrowstyle="->", color=PALETTE["primary"], lw=1.2),
        fontsize=8.8,
        fontweight="bold",
        color=PALETTE["primary"],
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#DDDDDD"),
    )

    ax1.set_title("A. Sanatçı Popülerliği Sıra–Frekans Eğrisi (Log-Log)")
    ax1.set_xlabel("Sanatçı Popülerlik Sırası (log ölçek)")
    ax1.set_ylabel("Benzersiz Dinleyici Sayısı (log ölçek)")

    # Panel B: Cumulative Pareto concentration curves
    x_pct = np.linspace(0, 100, len(sorted_listeners) + 1)
    cum_interactions = np.concatenate([[0.0], np.cumsum(sorted_listeners) / np.sum(sorted_listeners) * 100.0])
    sorted_plays = np.sort(artist_plays.to_numpy(dtype=np.float64))[::-1]
    cum_plays = np.concatenate([[0.0], np.cumsum(sorted_plays) / np.sum(sorted_plays) * 100.0])

    conc = metrics["recommender_readiness"]["artist_cold_start_and_concentration"]
    ax2.plot(
        x_pct,
        cum_interactions,
        color=PALETTE["primary"],
        linewidth=2.3,
        label=f"Etkileşim Payı (Gini = {conc['gini_artist_listeners']:.3f})",
    )
    ax2.plot(
        x_pct,
        cum_plays,
        color=PALETTE["accent"],
        linewidth=2.3,
        label=f"Toplam Dinleme Payı (Gini = {conc['gini_artist_total_plays']:.3f})",
    )
    ax2.plot([0, 100], [0, 100], color=PALETTE["muted"], linestyle="--", linewidth=1.2, label="Eşit Dağılım Çizgisi")

    for pct_mark, y_int, y_play in [
        (1, conc["top_1pct_artists_share_of_interactions_pct"], conc["top_1pct_artists_share_of_plays_pct"]),
        (10, conc["top_10pct_artists_share_of_interactions_pct"], conc["top_10pct_artists_share_of_plays_pct"]),
        (20, conc["top_20pct_artists_share_of_interactions_pct"], conc["top_20pct_artists_share_of_plays_pct"]),
    ]:
        ax2.scatter([pct_mark, pct_mark], [y_int, y_play], color=[PALETTE["primary"], PALETTE["accent"]], s=36, zorder=5)

    ax2.annotate(
        f"İlk %1 Sanatçı:\n• %{conc['top_1pct_artists_share_of_interactions_pct']} etkileşim\n• %{conc['top_1pct_artists_share_of_plays_pct']} toplam dinleme",
        xy=(1, conc["top_1pct_artists_share_of_plays_pct"]),
        xytext=(18, 43),
        arrowprops=dict(arrowstyle="->", color="#444444", lw=1.0),
        fontsize=8.6,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=PALETTE["bg_box"], edgecolor="#CCCCCC"),
    )
    ax2.annotate(
        f"İlk %20 Sanatçı:\n• %{conc['top_20pct_artists_share_of_interactions_pct']} etkileşim\n• %{conc['top_20pct_artists_share_of_plays_pct']} toplam dinleme",
        xy=(20, conc["top_20pct_artists_share_of_plays_pct"]),
        xytext=(44, 72),
        arrowprops=dict(arrowstyle="->", color="#444444", lw=1.0),
        fontsize=8.6,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=PALETTE["bg_box"], edgecolor="#CCCCCC"),
    )

    ax2.set_title("B. Kümülatif Yoğunlaşma (Pareto) Eğrileri")
    ax2.set_xlabel("En Popüler Sanatçıların Kümülatif Yüzdesi (%)")
    ax2.set_ylabel("Kümülatif Pay (%)")
    ax2.set_xlim(0, 100)
    ax2.set_ylim(0, 102)
    ax2.legend(loc="lower right", frameon=True, facecolor="white")

    fig.suptitle("Sanatçı Popülerliği Uzun Kuyruk ve Yoğunlaşma Analizi (I = 17.632 Sanatçı)")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_04_top15_artists_comparison(
    top20_listeners: pd.DataFrame,
    top20_plays: pd.DataFrame,
    out_path: Path,
) -> None:
    """Side-by-side comparison of Top 15 artists by listener count vs total play count."""
    top15_l = top20_listeners.head(15).iloc[::-1]
    top15_p = top20_plays.head(15).iloc[::-1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 6.2), dpi=300)

    bars1 = ax1.barh(top15_l["artist_name"], top15_l["unique_listeners"], color=PALETTE["primary"], alpha=0.88)
    ax1.set_title("A. En Popüler 15 Sanatçı — Benzersiz Dinleyici Sayısına Göre")
    ax1.set_xlabel("Benzersiz Dinleyici Sayısı")
    ax1.set_xlim(0, top15_l["unique_listeners"].max() * 1.18)
    for bar, (_, row) in zip(bars1, top15_l.iterrows()):
        ax1.text(
            bar.get_width() + 8,
            bar.get_y() + bar.get_height() / 2.0,
            f"{int(row['unique_listeners'])} (%{row['listener_share_pct']:.1f})",
            va="center",
            fontsize=8.6,
        )

    # Highlight artists in top 15 by plays that are NOT in top 15 by listeners
    listener_set = set(top15_l["artistID"].tolist())
    bar_colors_2 = [
        PALETTE["accent"] if aid not in listener_set else PALETTE["secondary"]
        for aid in top15_p["artistID"]
    ]
    bars2 = ax2.barh(top15_p["artist_name"], top15_p["total_plays"] / 1e6, color=bar_colors_2, alpha=0.9)
    ax2.set_title("B. En Popüler 15 Sanatçı — Toplam Dinleme Sayısına Göre")
    ax2.set_xlabel("Toplam Dinleme Sayısı (Milyon)")
    ax2.set_xlim(0, (top15_p["total_plays"].max() / 1e6) * 1.28)
    for bar, (_, row) in zip(bars2, top15_p.iterrows()):
        ax2.text(
            bar.get_width() + 0.03,
            bar.get_y() + bar.get_height() / 2.0,
            f"{row['total_plays']/1e6:.2f}M ({int(row['unique_listeners'])} dinl.)",
            va="center",
            fontsize=8.5,
        )

    # Legend explaining orange bars (placed in open right-hand whitespace)
    from matplotlib.patches import Patch
    legend_handles = [
        Patch(facecolor=PALETTE["secondary"], label="Her iki İlk-15 listesinde de mevcut"),
        Patch(facecolor=PALETTE["accent"], label="Yalnızca toplam dinleme hacmiyle İlk-15'te\n(yoğun dinleyici etkisi)"),
    ]
    ax2.legend(
        handles=legend_handles,
        loc="center right",
        bbox_to_anchor=(0.99, 0.36),
        fontsize=8.3,
        frameon=True,
        facecolor="white",
    )

    fig.suptitle("Popülerlik Tanımına Göre İlk 15 Sanatçının Karşılaştırılması (Yöntem 1 Tasarım Bulgusu)")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_05_social_network_degree_distribution(
    degree_series: pd.Series, metrics: Dict[str, Any], out_path: Path
) -> None:
    """Plot friendship network degree histogram, log-log CCDF, and topology summary."""
    degrees = degree_series.to_numpy(dtype=np.float64)
    social = metrics["friendship_graph"]
    d_stats = social["degree_stats_all_users"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=300)

    # Panel A: Degree histogram
    sns.histplot(
        degrees,
        bins=36,
        color=PALETTE["purple"],
        alpha=0.72,
        edgecolor="white",
        linewidth=0.5,
        ax=ax1,
    )
    ax1.axvline(d_stats["median"], color=PALETTE["teal"], linestyle="-", linewidth=1.9, label=f"Medyan: {d_stats['median']:.0f}")
    ax1.axvline(d_stats["mean"], color=PALETTE["accent"], linestyle="--", linewidth=1.9, label=f"Ortalama: {d_stats['mean']:.2f}")
    ax1.axvline(d_stats["p90"], color=PALETTE["danger"], linestyle=":", linewidth=1.9, label=f"P90: {d_stats['p90']:.0f}")

    ax1.set_title("A. Kullanıcı Başına Arkadaş Sayısı (Derece) Dağılımı")
    ax1.set_xlabel("Arkadaş Sayısı (Derece)")
    ax1.set_ylabel("Kullanıcı Sayısı")
    ax1.legend(loc="upper right", frameon=True, facecolor="white")

    topo_box = (
        f"Sosyal Ağ Topoloji Özeti:\n"
        f"• Düğüm: {social['nodes_in_user_friends']:,} (İzole = 0)\n"
        f"• Yönsüz Kenar: {social['unique_undirected_friendships']:,}\n"
        f"• Karşılıklılık: %{social['reciprocity_ratio']*100:.0f} (Tam Simetrik)\n"
        f"• Graf Yoğunluğu: {social['graph_density']:.4f}\n"
        f"• Dev Bileşen: {social['giant_component_nodes']:,} (%{social['giant_component_pct']:.2f})\n"
        f"• Ort. En Kısa Yol: {social['giant_component_avg_shortest_path']:.2f} | Çap: {social['giant_component_diameter']}\n"
        f"• Ort. Kümelenme: {social['average_local_clustering']:.3f}"
    )
    ax1.text(
        0.97,
        0.68,
        topo_box,
        transform=ax1.transAxes,
        ha="right",
        va="top",
        fontsize=8.6,
        bbox=dict(boxstyle="round,pad=0.45", facecolor=PALETTE["bg_box"], edgecolor="#CCCCCC"),
    )

    # Panel B: Degree CCDF (log-log)
    sorted_d = np.sort(degrees)
    ccdf = 1.0 - np.arange(len(sorted_d), dtype=np.float64) / len(sorted_d)
    ax2.loglog(sorted_d, ccdf, color=PALETTE["primary"], linewidth=2.3, label="Derece CCDF: P(derece ≥ k)")

    # Reference threshold annotations
    for k_val, label_txt, xytext in [
        (5, f"≥ 5 arkadaş\n({social['users_with_at_least_5_friends']:,} kullanıcı | %{100*social['users_with_at_least_5_friends']/len(degrees):.1f})", (1.3, 0.25)),
        (10, f"≥ 10 arkadaş\n({social['users_with_at_least_10_friends']:,} kullanıcı | %{100*social['users_with_at_least_10_friends']/len(degrees):.1f})", (2.2, 0.09)),
        (50, f"≥ 50 arkadaş\n({social['users_with_at_least_50_friends']:,} kullanıcı | %{100*social['users_with_at_least_50_friends']/len(degrees):.1f})", (8.5, 0.014)),
    ]:
        p_ge = float(np.mean(degrees >= k_val))
        ax2.scatter([k_val], [p_ge], color=PALETTE["accent"], s=45, zorder=5)
        ax2.annotate(
            label_txt,
            xy=(k_val, p_ge),
            xytext=xytext,
            arrowprops=dict(arrowstyle="->", color="#555555", lw=1.0),
            fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#DDDDDD"),
        )

    ax2.set_title("B. Derece Tamamlayıcı Kümülatif Dağılımı (Log-Log)")
    ax2.set_xlabel("Arkadaş Sayısı Eşiği k (log ölçek)")
    ax2.set_ylabel("P(derece ≥ k) (log ölçek)")
    ax2.legend(loc="lower left", frameon=True, facecolor="white")

    fig.suptitle("Last.fm Sosyal Arkadaşlık Ağı Yapısal Analizi (V = 1.892, E = 12.717 Yönsüz Kenar)")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_06_homophily_and_id_consistency(
    homophily_arrays: Dict[str, List[float]],
    metrics: Dict[str, Any],
    out_path: Path,
) -> None:
    """Plot social taste homophily (friends vs random pairs) and cross-file ID consistency."""
    hom = metrics["recommender_readiness"]["social_homophily_diagnostic"]
    idc = metrics["id_consistency"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.5), dpi=300)

    # Panel A: Social Homophily (Jaccard similarity distribution & mean comparison)
    plot_df = pd.DataFrame(
        {
            "Grup": (
                ["Arkadaş Çiftleri\n(n = 12.717)"] * len(homophily_arrays["friend_jaccards"])
                + ["Rastgele Çiftler\n(n = 12.717)"] * len(homophily_arrays["random_jaccards"])
            ),
            "Jaccard Benzerliği": (
                list(homophily_arrays["friend_jaccards"])
                + list(homophily_arrays["random_jaccards"])
            ),
        }
    )
    sns.boxplot(
        data=plot_df,
        x="Grup",
        y="Jaccard Benzerliği",
        hue="Grup",
        palette=[PALETTE["teal"], PALETTE["muted"]],
        width=0.48,
        showfliers=False,
        legend=False,
        ax=ax1,
    )
    # Overlay mean diamond markers
    means = [hom["friend_pairs_mean_jaccard"], hom["random_pairs_mean_jaccard"]]
    ax1.scatter([0, 1], means, color=PALETTE["danger"], marker="D", s=65, zorder=6, label="Ortalama")

    ax1.set_title("A. Sosyal Homofili: Dinlenen Sanatçı Jaccard Benzerliği")
    ax1.set_xlabel("")
    ax1.set_ylabel("Sanatçı Kümesi Jaccard Benzerliği (Aykırı Değerler Gizli)")
    ax1.set_ylim(-0.008, 0.39)
    ax1.legend(loc="upper right", frameon=True, facecolor="white")

    hom_box = (
        f"Homofili Doğrulama Bulguları:\n"
        f"• Ort. Jaccard: {hom['friend_pairs_mean_jaccard']:.4f} vs {hom['random_pairs_mean_jaccard']:.4f}\n"
        f"• Artış Katsayısı (Lift): {hom['jaccard_lift_ratio']:.2f}× daha benzer\n"
        f"• Ort. Ortak Sanatçı: {hom['friend_pairs_mean_shared_artists']:.2f} vs {hom['random_pairs_mean_shared_artists']:.2f}\n"
        f"• ≥1 Ortak Sanatçı: %{hom['friend_pairs_with_at_least_1_shared_artist_pct']:.1f} vs %{hom['random_pairs_with_at_least_1_shared_artist_pct']:.1f}\n"
        f"• Mann-Whitney U: p < 1e-300\n"
        f"• Arkadaş Havuzu Kapsama (Ort.): %{hom['mean_fraction_of_user_artists_covered_by_friends']:.1f}"
    )
    ax1.text(
        0.97,
        0.84,
        hom_box,
        transform=ax1.transAxes,
        ha="right",
        va="top",
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.45", facecolor=PALETTE["bg_box"], edgecolor="#CCCCCC"),
    )

    # Panel B: Cross-File ID Consistency Audit
    categories = [
        "Kullanıcı\n(user_artists)",
        "Kullanıcı\n(user_friends)",
        "Kullanıcı\n(tagged)",
        "Sanatçı\n(artists.dat)",
        "Sanatçı\n(user_artists)",
        "Sanatçı\n(tagged)",
    ]
    matched_counts = [
        idc["users"]["user_artists_count"],
        idc["users"]["user_friends_union_count"],
        idc["users"]["user_taggedartists_count"],
        idc["artists"]["artists_catalog_count"],
        idc["artists"]["user_artists_count"],
        idc["artists"]["user_taggedartists_count"] - idc["artists"]["in_tagged_not_in_catalog"],
    ]
    unmatched_counts = [
        0,
        idc["users"]["in_user_friends_not_in_user_artists"],
        idc["users"]["in_tagged_not_in_user_artists"],
        0,
        idc["artists"]["in_user_artists_not_in_catalog"],
        idc["artists"]["in_tagged_not_in_catalog"],
    ]

    x_pos = np.arange(len(categories))
    b1 = ax2.bar(x_pos, matched_counts, color=PALETTE["primary"], label="Referans Katalogla Eşleşen ID")
    b2 = ax2.bar(
        x_pos,
        unmatched_counts,
        bottom=matched_counts,
        color=PALETTE["danger"],
        label="Referans Katalogda Bulunmayan ID (Yetim)",
    )
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(categories, fontsize=8.5)
    ax2.set_ylabel("Benzersiz ID Sayısı")
    ax2.set_title("B. Dosyalar Arası Kullanıcı ve Sanatçı ID Tutarlılığı")
    ax2.set_ylim(0, 21800)
    ax2.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))

    for idx, (m, u) in enumerate(zip(matched_counts, unmatched_counts)):
        total = m + u
        lbl = f"{total:,}" if u == 0 else f"{total:,}\n(+{u} yetim)"
        ax2.text(
            idx,
            total + 320,
            lbl,
            ha="center",
            va="bottom",
            fontsize=8.3,
            color=PALETTE["danger"] if u > 0 else "#222222",
            fontweight="bold" if u > 0 else "normal",
        )

    ax2.legend(loc="upper left", frameon=True, facecolor="white", fontsize=8.5)

    fig.suptitle("Yöntem 3 İçin Sosyal Homofili Kanıtı ve Dosyalar Arası Kimlik Tutarlılığı Denetimi")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_all_figures(
    metrics: Dict[str, Any],
    tables: Dict[str, pd.DataFrame],
    artifacts_data: Dict[str, Any],
    figures_dir: Path = RESULTS_FIGURES_DIR,
) -> List[str]:
    """Generate all six Phase 1 publication-quality figures.

    Returns:
        List of generated figure filenames.
    """
    _configure_style()
    figures_dir.mkdir(parents=True, exist_ok=True)

    outputs = [
        ("01_play_count_distribution.png", lambda p: _plot_01_play_count_distribution(tables["user_artists"], metrics, p)),
        ("02_user_activity_distribution.png", lambda p: _plot_02_user_activity_distribution(artifacts_data["user_unique_artists"], artifacts_data["user_total_plays"], metrics, p)),
        ("03_artist_popularity_long_tail.png", lambda p: _plot_03_artist_popularity_long_tail(artifacts_data["artist_listeners"], artifacts_data["artist_plays"], metrics, p)),
        ("04_top15_artists_comparison.png", lambda p: _plot_04_top15_artists_comparison(artifacts_data["top20_by_listeners_df"], artifacts_data["top20_by_plays_df"], p)),
        ("05_social_network_degree_distribution.png", lambda p: _plot_05_social_network_degree_distribution(artifacts_data["degree_series"], metrics, p)),
        ("06_social_homophily_and_id_consistency.png", lambda p: _plot_06_homophily_and_id_consistency(artifacts_data["homophily_arrays"], metrics, p)),
    ]

    created: List[str] = []
    for filename, fn in outputs:
        target = figures_dir / filename
        fn(target)
        created.append(filename)

    return created
