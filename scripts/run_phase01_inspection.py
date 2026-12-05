"""End-to-end CLI pipeline for Phase 1: Dataset Inspection.

Executes:
  1. Official Last.fm HetRec 2011 download/verification (without altering raw files)
  2. Full statistical, social-network, quality, and ID-consistency inspection
  3. CSV statistical table exports under results/tables/
  4. Publication-quality figure generation under results/figures/
  5. Markdown, DOCX, and structured JSON reports under reports/phase_01_dataset_inspection/
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import PHASE01_REPORT_DIR, RESULTS_FIGURES_DIR, RESULTS_TABLES_DIR
from src.data_download import download_hetrec_lastfm
from src.data_inspection import run_full_inspection
from src.report_generator import write_phase01_reports
from src.tables_export import export_inspection_tables
from src.visualization import generate_all_figures


DEFAULT_REPO_URL = (
    "https://github.com/yilmazyavuzselim/Socially-Enhanced-Music-Recommendation"
)

DEFAULT_MODEL_INFO = {
    "primary_model": "Gemini 4 Neon (Yüksek Akıl Yürütme)",
    "rationale": (
        "Proje mimarisi kurulumu, veri kalitesi ve kodlama/ayrıştırma kenar "
        "durumlarının tespiti, sosyal ağ topolojisi hesaplamaları, istatistiksel "
        "yorumlama ve akademik raporlama görevlerinde yüksek doğruluk sağladığı için seçilmiştir."
    ),
    "agent_strategy": (
        "Aşama 1'de kod geliştirme, veri analizi, görsel denetim ve raporlama "
        "birincil mühendislik ajanı ile yürütülmüş; gereksiz çoklu ajan maliyeti "
        "oluşturulmadan bağımsız pytest doğrulama paketi ile kalite güvencesi (QA) sağlanmıştır."
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Phase 1 Last.fm HetRec 2011 dataset inspection pipeline."
    )
    parser.add_argument(
        "--repo-url",
        default=DEFAULT_REPO_URL,
        help="GitHub repository URL to embed in reports.",
    )
    parser.add_argument(
        "--test-results-json",
        type=Path,
        default=None,
        help="Optional JSON file containing pytest execution summary to embed in reports.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    download_summary = download_hetrec_lastfm()
    metrics, tables, artifacts_data = run_full_inspection()
    metrics["download_verification"] = download_summary

    generated_tables = export_inspection_tables(
        metrics, artifacts_data, tables_dir=RESULTS_TABLES_DIR
    )
    generated_figures = generate_all_figures(
        metrics, tables, artifacts_data, figures_dir=RESULTS_FIGURES_DIR
    )

    test_summary: Optional[Dict[str, Any]] = None
    if args.test_results_json is not None and args.test_results_json.exists():
        test_summary = json.loads(args.test_results_json.read_text(encoding="utf-8"))

    report_paths = write_phase01_reports(
        metrics=metrics,
        generated_tables=generated_tables,
        generated_figures=generated_figures,
        repo_url=args.repo_url,
        local_dir=str(PROJECT_ROOT),
        model_info=DEFAULT_MODEL_INFO,
        test_summary=test_summary,
        report_dir=PHASE01_REPORT_DIR,
        figures_dir=RESULTS_FIGURES_DIR,
    )

    output_summary = {
        "tables_generated": len(generated_tables),
        "figures_generated": len(generated_figures),
        "reports": report_paths,
    }
    print(json.dumps(output_summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
