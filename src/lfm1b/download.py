"""Phase 8: Reproducible Downloader and Checksum Verifier for Approved LFM-1b Sources.

Downloads ONLY the two official Open-Access (CC-BY-4.0) CERN Zenodo datasets
approved after Phase 7:
  1. Cultural LFM-1b (Zenodo Record 3477842, DOI: 10.5281/zenodo.3477842):
       - ``users.tsv`` (1,885,718 bytes, MD5: cc8f3f5755668f1766b11a74018f64c1)
       - ``README.md`` -> saved as ``Cultural_LFM1b_README.md`` (6,422 bytes, MD5: 55a1292437ef00e3c22facba75fea05b)
       - ``events.tar.gz`` (2,816,111,467 bytes, MD5: 0a7a8096933c6d58721791c9aae5752f)
  2. Last.fm Social Connections (Zenodo Record 5585638, DOI: 10.5281/zenodo.5585638):
       - ``LFM-1b_social.zip`` (1,786,815 bytes, MD5: 4a6a2951115da48ee53f89c06891f6e6)

Verifies exact byte size and official MD5 checksum (plus SHA-256) in streaming 4-MB
buffers without loading large archives into RAM, and writes ``download_manifest.json``.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import time
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

from src.config import DATA_DIR

LFM1B_RAW_DIR: Path = DATA_DIR / "lfm1b" / "raw"
LFM1B_PROCESSED_DIR: Path = DATA_DIR / "lfm1b" / "processed"


@dataclass(frozen=True)
class ZenodoFileSpec:
    dataset_name: str
    zenodo_record_id: int
    doi: str
    dataset_version: str
    license_id: str
    remote_key: str
    local_filename: str
    download_url: str
    expected_size_bytes: int
    expected_md5: str


APPROVED_LFM1B_FILES: Tuple[ZenodoFileSpec, ...] = (
    ZenodoFileSpec(
        dataset_name="Last.fm Social Connections",
        zenodo_record_id=5585638,
        doi="10.5281/zenodo.5585638",
        dataset_version="v1 (Zenodo revision 3, published 2021-10-20)",
        license_id="CC-BY-4.0",
        remote_key="LFM-1b_social.zip",
        local_filename="LFM-1b_social.zip",
        download_url="https://zenodo.org/api/records/5585638/files/LFM-1b_social.zip/content",
        expected_size_bytes=1_786_815,
        expected_md5="4a6a2951115da48ee53f89c06891f6e6",
    ),
    ZenodoFileSpec(
        dataset_name="Culture-Aware Music Recommendation Dataset (Cultural LFM-1b)",
        zenodo_record_id=3477842,
        doi="10.5281/zenodo.3477842",
        dataset_version="v1 (published 2019-10-09)",
        license_id="CC-BY-4.0",
        remote_key="README.md",
        local_filename="Cultural_LFM1b_README.md",
        download_url="https://zenodo.org/api/records/3477842/files/README.md/content",
        expected_size_bytes=6_422,
        expected_md5="55a1292437ef00e3c22facba75fea05b",
    ),
    ZenodoFileSpec(
        dataset_name="Culture-Aware Music Recommendation Dataset (Cultural LFM-1b)",
        zenodo_record_id=3477842,
        doi="10.5281/zenodo.3477842",
        dataset_version="v1 (published 2019-10-09)",
        license_id="CC-BY-4.0",
        remote_key="users.tsv",
        local_filename="users.tsv",
        download_url="https://zenodo.org/api/records/3477842/files/users.tsv/content",
        expected_size_bytes=1_885_718,
        expected_md5="cc8f3f5755668f1766b11a74018f64c1",
    ),
    ZenodoFileSpec(
        dataset_name="Culture-Aware Music Recommendation Dataset (Cultural LFM-1b)",
        zenodo_record_id=3477842,
        doi="10.5281/zenodo.3477842",
        dataset_version="v1 (published 2019-10-09)",
        license_id="CC-BY-4.0",
        remote_key="events.tar.gz",
        local_filename="events.tar.gz",
        download_url="https://zenodo.org/api/records/3477842/files/events.tar.gz/content",
        expected_size_bytes=2_816_111_467,
        expected_md5="0a7a8096933c6d58721791c9aae5752f",
    ),
)


def compute_streaming_hashes(file_path: Path, chunk_size: int = 4 * 1024 * 1024) -> Tuple[str, str, int]:
    """Compute MD5, SHA-256, and exact byte count in bounded O(1) memory."""
    md5 = hashlib.md5()
    sha256 = hashlib.sha256()
    total_bytes = 0
    with open(file_path, "rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            total_bytes += len(buf)
            md5.update(buf)
            sha256.update(buf)
    return md5.hexdigest(), sha256.hexdigest(), total_bytes


def _download_single_file(spec: ZenodoFileSpec, dest_path: Path) -> float:
    """Download ``spec.download_url`` to ``dest_path`` atomically via temporary ``.part`` file."""
    part_path = dest_path.with_suffix(dest_path.suffix + ".part")
    t0 = time.perf_counter()

    curl_bin = shutil.which("curl.exe") or shutil.which("curl")
    if curl_bin:
        cmd = [
            curl_bin,
            "-L",
            "--fail",
            "--retry",
            "3",
            "--retry-delay",
            "2",
            "-C",
            "-",
            "-sS",
            "-o",
            str(part_path),
            spec.download_url,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if res.returncode != 0:
            raise RuntimeError(
                f"Download failed for {spec.download_url} (exit {res.returncode}): {res.stderr.strip()}"
            )
    else:
        req = urllib.request.Request(spec.download_url, headers={"User-Agent": "Python-AcademicResearch/1.0"})
        with urllib.request.urlopen(req, timeout=120) as resp, open(part_path, "wb") as out_f:
            shutil.copyfileobj(resp, out_f, length=4 * 1024 * 1024)

    part_path.replace(dest_path)
    return time.perf_counter() - t0


def download_and_verify_lfm1b_raw(raw_dir: Path = LFM1B_RAW_DIR) -> Dict[str, Any]:
    """Download (if absent or size-mismatched) and checksum-verify all approved LFM-1b files."""
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    manifest_path = raw_dir / "download_manifest.json"
    prev_by_name: Dict[str, Dict[str, Any]] = {}
    if manifest_path.exists():
        try:
            prev_data = json.loads(manifest_path.read_text(encoding="utf-8"))
            for pf in prev_data.get("files", []):
                if isinstance(pf, dict) and "local_filename" in pf:
                    prev_by_name[str(pf["local_filename"])] = pf
        except Exception:
            prev_by_name = {}

    file_records: List[Dict[str, Any]] = []

    for spec in APPROVED_LFM1B_FILES:
        dest = raw_dir / spec.local_filename
        action = "reused_existing_verified"
        dl_seconds = 0.0

        need_download = (not dest.exists()) or (dest.stat().st_size != spec.expected_size_bytes)
        if need_download:
            print(
                f"[DOWNLOADING] {spec.local_filename} ({spec.expected_size_bytes / 1e6:.2f} MB) "
                f"from {spec.download_url} ...",
                flush=True,
            )
            dl_seconds = _download_single_file(spec, dest)
            action = "downloaded_fresh"

        print(f"[VERIFYING CHECKSUM] {spec.local_filename} ...", flush=True)
        t_hash0 = time.perf_counter()
        actual_md5, actual_sha256, actual_bytes = compute_streaming_hashes(dest)
        hash_seconds = time.perf_counter() - t_hash0

        if actual_bytes != spec.expected_size_bytes:
            raise ValueError(
                f"Size mismatch for {dest}: expected {spec.expected_size_bytes:,} bytes, got {actual_bytes:,} bytes."
            )
        if actual_md5.lower() != spec.expected_md5.lower():
            raise ValueError(
                f"MD5 checksum mismatch for {dest}: expected {spec.expected_md5}, got {actual_md5}."
            )

        print(
            f"  [OK] {spec.local_filename}: {actual_bytes:,} bytes | MD5={actual_md5} (MATCH) "
            f"| dl={dl_seconds:.2f}s, hash={hash_seconds:.2f}s",
            flush=True,
        )
        prev_entry = prev_by_name.get(spec.local_filename, {})
        orig_dl_at = prev_entry.get("originally_downloaded_at_utc") or prev_entry.get("verified_at_utc")
        orig_dl_sec = prev_entry.get("original_download_elapsed_seconds") or prev_entry.get("download_elapsed_seconds", 0.0)
        now_utc_str = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        rec = asdict(spec)
        rec.update(
            {
                "action": action,
                "originally_downloaded_at_utc": now_utc_str if action == "downloaded_fresh" else (orig_dl_at or now_utc_str),
                "verified_at_utc": now_utc_str,
                "actual_size_bytes": int(actual_bytes),
                "actual_md5": actual_md5,
                "actual_sha256": actual_sha256,
                "size_match": True,
                "md5_match": True,
                "original_download_elapsed_seconds": round(dl_seconds, 3) if action == "downloaded_fresh" else orig_dl_sec,
                "download_elapsed_seconds": round(dl_seconds, 3),
                "checksum_elapsed_seconds": round(hash_seconds, 3),
            }
        )
        file_records.append(rec)

    manifest = {
        "phase": "Phase 8 — Raw LFM-1b Download & Checksum Manifest",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "raw_dir": str(raw_dir),
        "all_files_verified": True,
        "total_expected_bytes": int(sum(s.expected_size_bytes for s in APPROVED_LFM1B_FILES)),
        "total_actual_bytes": int(sum(r["actual_size_bytes"] for r in file_records)),
        "total_wall_seconds": round(time.perf_counter() - t_start, 3),
        "files": file_records,
    }

    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    download_and_verify_lfm1b_raw()
