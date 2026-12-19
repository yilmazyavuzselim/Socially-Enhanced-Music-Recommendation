# LFM-1b Second Dataset — Download, Verification, and Data Preparation Guide

Raw archives (`data/lfm1b/raw/`, `~2.69 GiB`) and generated processed artifacts (`data/lfm1b/processed/`, `~369.43 MiB`) are excluded from GitHub via `.gitignore` due to file size and research data management best practices. Every artifact can be recreated bit-for-bit from official CERN Zenodo endpoints using the scripts below.

---

## 1. Approved Official Sources, Checksums, and Licenses (Phase 8 Verified)

Both datasets are published by the Johannes Kepler University Linz / Know-Center / TU Graz / University of Innsbruck LFM-1b research team under **`Creative Commons Attribution 4.0 International (CC-BY-4.0)`** (`access_right: open`).

| File (in `data/lfm1b/raw/`) | Zenodo Record & DOI | Version / Publication Date | Exact Size (Bytes) | Official MD5 Checksum | Verified SHA-256 Checksum |
| :--- | :--- | :--- | ---: | :--- | :--- |
| `LFM-1b_social.zip` | **5585638** (`10.5281/zenodo.5585638`) | v1 (rev. 3, `2021-10-20`) | `1,786,815` | `4a6a2951115da48ee53f89c06891f6e6` | `ac4bbd8af3dcceb9f92084866d3888510d0b0fb88509cbd67cbac7e044ed8be6` |
| `Cultural_LFM1b_README.md` | **3477842** (`10.5281/zenodo.3477842`) | v1 (`2019-10-09`) | `6,422` | `55a1292437ef00e3c22facba75fea05b` | `e0bd75defa66c5f7b3ea112de493074ba602c79001c27fd55ba599f69bf8f779` |
| `users.tsv` | **3477842** (`10.5281/zenodo.3477842`) | v1 (`2019-10-09`) | `1,885,718` | `cc8f3f5755668f1766b11a74018f64c1` | `2ee1e4826f03d5a65cd9e9305310ad4f95e5dd56d4766395b6630ff9da8e75ee` |
| `events.tar.gz` | **3477842** (`10.5281/zenodo.3477842`) | v1 (`2019-10-09`) | `2,816,111,467` | `0a7a8096933c6d58721791c9aae5752f` | `06938e34860bd1063aa4f6617c458ceccf6e3f3a718ddafa7f4a5ba1b4dd11f7` |

Direct download URLs:
- `https://zenodo.org/api/records/5585638/files/LFM-1b_social.zip/content`
- `https://zenodo.org/api/records/3477842/files/README.md/content`
- `https://zenodo.org/api/records/3477842/files/users.tsv/content`
- `https://zenodo.org/api/records/3477842/files/events.tar.gz/content`

---

## 2. Reproducing Phase 8 Data Preparation End-to-End

From the repository root:

```powershell
# 1. Download raw files (if absent) and verify exact byte sizes + MD5/SHA-256 checksums
.\.venv\Scripts\python.exe -m src.lfm1b.download

# 2. Stream-process all 351,469,333 listening events without extracting 13.86 GB to disk,
#    match verified social-network user IDs, apply K1 (min_interactions >= 5),
#    build symmetric & row-normalized friendship matrices, and generate deterministic splits
.\.venv\Scripts\python.exe scripts/run_phase08_lfm1b_preparation.py

# 3. Run the complete automated test suite (HetRec 2011 + LFM-1b Phases 7-8)
.\.venv\Scripts\python.exe -m pytest -v
```

---

## 3. Local Directory Structure and Generated Artifacts

```text
data/lfm1b/
├── README.md                                 # Tracked reproducibility guide (this file)
├── raw/                                      # Excluded from GitHub (.gitignore; ~2,689.17 MiB)
│   ├── .gitkeep
│   ├── Cultural_LFM1b_README.md              # 6,422 bytes
│   ├── LFM-1b_social.zip                     # 1,786,815 bytes (LFM-1b_users.txt + LFM-1b_social_ties.txt)
│   ├── users.tsv                             # 1,885,718 bytes (55,190 Cultural LFM-1b users)
│   ├── events.tar.gz                         # 2,816,111,467 bytes (streams 13.86 GB events.tsv, 351,469,333 events)
│   └── download_manifest.json                # Verified download timestamps, sizes, MD5 & SHA-256 hashes
└── processed/                                # Excluded from GitHub (.gitignore; ~369.43 MiB)
    ├── .gitkeep
    ├── user_id_mapping.csv                   # 10,369 active users (user_idx 0..10368 <-> original_userID, split counts, C3 groups)
    ├── artist_id_mapping_outer_train.csv     # 175,883 outer_train artists (artist_idx 0..175882 <-> original_artistID; artist_name='')
    ├── artist_id_mapping_subtrain.csv        # 160,574 subtrain artists (subtrain_artist_idx <-> original_artistID; artist_name='')
    ├── warm_cold_artists_outer_test.csv      # 96,232 distinct outer_test artists (79,884 warm / 16,348 cold)
    ├── outer_train_interactions.csv          # 3,178,952 outer_train interactions (weight & log1p_weight)
    ├── outer_test_interactions.csv           # 794,730 outer_test interactions (777,050 warm / 17,680 cold; untouched for Phase 9)
    ├── subtrain_interactions.csv             # 2,543,173 inner subtrain interactions
    ├── val_interactions.csv                  # 635,779 inner validation interactions (619,202 warm / 16,577 cold)
    ├── friends_active.csv                    # 131,604 directed symmetric rows (65,802 undirected edges among 10,369 active users)
    ├── outer_train_matrix_log1p.npz          # 10,369 x 175,883 sparse CSR float64 matrix (3,178,952 nnz, 99.825690% sparsity)
    ├── subtrain_matrix_log1p.npz             # 10,369 x 160,574 sparse CSR float64 matrix (2,543,173 nnz, 99.847256% sparsity)
    ├── friendship_adj_matrix.npz             # 10,369 x 10,369 symmetric binary CSR adjacency matrix (0 diagonal)
    ├── friendship_row_norm_matrix.npz        # 10,369 x 10,369 row-stochastic CSR friendship matrix (252 zero rows for deg=0 users)
    ├── id_mappings.json                      # Exact bidirectional ID dictionaries (artist_names_available: false)
    ├── phase08_metadata.json                 # Complete Phase 8 audit, split, topology, and resource metadata
    └── phase02_metadata.json                 # Mirror of phase08_metadata.json for drop-in compatibility with shared loaders
```

### Artist Identifier Note
Human-readable artist names (`LFM-1b_artists.txt`) are not distributed in `Zenodo 3477842` (and were removed from JKU's original server due to licensing). Per project policy, **no artist names are invented**: all processed tables preserve the canonical LFM-1b positive integer `original_artistID` and leave `artist_name` empty (`""`).
