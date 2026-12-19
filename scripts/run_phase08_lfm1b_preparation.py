"""CLI entry point for Phase 8: LFM-1b Download, Checksum Verification, and Data Preparation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.lfm1b.download import LFM1B_PROCESSED_DIR, LFM1B_RAW_DIR, download_and_verify_lfm1b_raw  # noqa: E402
from src.lfm1b.preprocessing import PHASE08_RESULTS_DIR, run_phase08_lfm1b_preparation  # noqa: E402


def main() -> None:
    print("=== PHASE 8 STEP 1: DOWNLOAD & CHECKSUM VERIFICATION ===", flush=True)
    dl_manifest = download_and_verify_lfm1b_raw(LFM1B_RAW_DIR)
    print(
        f"[OK] Verified {len(dl_manifest['files'])} files "
        f"({dl_manifest['total_actual_bytes']:,} bytes) in {dl_manifest['total_wall_seconds']:.2f}s.\n",
        flush=True,
    )

    print("=== PHASE 8 STEP 2: STREAMING PREPROCESSING & SPLIT PREPARATION ===", flush=True)
    result = run_phase08_lfm1b_preparation(
        raw_dir=LFM1B_RAW_DIR,
        output_dir=LFM1B_PROCESSED_DIR,
        save_artifacts=True,
    )
    meta = result["metadata"]

    PHASE08_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = PHASE08_RESULTS_DIR / "Phase_08_Data_Preparation_Summary.json"
    summary_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    uf = meta["user_and_interaction_filtering"]
    osplit = meta["outer_split"]
    isplit = meta["inner_validation_split"]
    wc = meta["warm_cold_statistics"]["outer_test"]
    soc = meta["friendship_network_after_filtering"]
    res = meta["resource_usage"]

    print("\n=== PHASE 8 COMPLETED SUMMARY ===", flush=True)
    print(f"  Metadata-matched users:     {uf['matched_users_metadata_level_before_events']:,}")
    print(f"  Event-matched users:        {uf['matched_users_with_events_before_k1']:,}")
    print(f"  Final active users (K1>=5): {uf['users_after_filtering']:,}")
    print(f"  Final active friendships:   {soc['active_undirected_edges']:,} undirected edges")
    print(f"  Final unique interactions:  {uf['aggregated_interactions_after_filtering']:,}")
    print(f"  Final distinct artists:     {uf['distinct_artists_after_filtering']:,}")
    print(f"  Outer train / test:         {osplit['train_interactions']:,} / {osplit['test_interactions']:,}")
    print(f"  Inner subtrain / val:       {isplit['train_interactions']:,} / {isplit['test_interactions']:,}")
    print(
        f"  Outer warm / cold test:     {wc['warm_test_interactions']:,} ({wc['warm_test_interactions_pct']:.2f}%) "
        f"/ {wc['cold_test_interactions']:,} ({wc['cold_test_interactions_pct']:.2f}%)"
    )
    print(f"  Primary eval users U_eval:  {wc['outer_eval_users_count']:,}")
    print(f"  Peak OS Working Set RSS:    {res['peak_os_working_set_rss_mb']:.2f} MB")
    print(f"  Total preprocessing time:   {res['total_preprocessing_elapsed_seconds']:.2f} s")
    print(f"  Summary JSON saved to:      {summary_path}", flush=True)


if __name__ == "__main__":
    main()
