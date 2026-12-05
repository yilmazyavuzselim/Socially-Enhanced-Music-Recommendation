"""Download and extract the official Last.fm HetRec 2011 dataset.

Original dataset files are preserved untouched inside ``data/raw/``.
"""

from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path
from typing import Dict, List

import requests

from src.config import DATA_RAW_DIR, HETREC_LASTFM_URL, HETREC_ZIP_FILENAME


def compute_sha256(file_path: Path, chunk_size: int = 65536) -> str:
    """Compute the SHA-256 hex digest of a file without modifying it."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_hetrec_lastfm(
    raw_dir: Path = DATA_RAW_DIR,
    url: str = HETREC_LASTFM_URL,
    zip_filename: str = HETREC_ZIP_FILENAME,
    timeout: int = 60,
) -> Dict[str, object]:
    """Download the official Last.fm HetRec 2011 ZIP archive and extract its files.

    Existing archive and extracted files are preserved and never modified in place.

    Args:
        raw_dir: Destination directory for the raw archive and extracted files.
        url: Official GroupLens download URL.
        zip_filename: Filename for the downloaded ZIP archive.
        timeout: HTTP request timeout in seconds.

    Returns:
        Dictionary summarizing download location, extracted files, and SHA-256 hashes.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    zip_path = raw_dir / zip_filename

    downloaded_now = False
    if not zip_path.exists():
        response = requests.get(url, stream=True, timeout=timeout)
        response.raise_for_status()
        temp_path = zip_path.with_suffix(".zip.part")
        with temp_path.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=65536):
                if chunk:
                    handle.write(chunk)
        temp_path.replace(zip_path)
        downloaded_now = True

    extracted_files: List[str] = []
    with zipfile.ZipFile(zip_path, "r") as archive:
        # Validate archive integrity before extraction
        corrupt_member = archive.testzip()
        if corrupt_member is not None:
            raise zipfile.BadZipFile(f"Corrupt member in ZIP archive: {corrupt_member}")

        for member in archive.infolist():
            if member.is_dir():
                continue
            target_path = (raw_dir / member.filename).resolve()
            if not str(target_path).startswith(str(raw_dir.resolve())):
                raise ValueError(f"Unsafe path in ZIP archive: {member.filename}")
            if not target_path.exists():
                archive.extract(member, raw_dir)
            extracted_files.append(member.filename)

    file_checksums = {
        zip_filename: compute_sha256(zip_path),
    }
    for rel_name in sorted(extracted_files):
        file_path = raw_dir / rel_name
        if file_path.is_file():
            file_checksums[rel_name] = compute_sha256(file_path)

    return {
        "source_url": url,
        "raw_dir": str(raw_dir),
        "zip_path": str(zip_path),
        "downloaded_now": downloaded_now,
        "extracted_files": sorted(extracted_files),
        "sha256": file_checksums,
    }
