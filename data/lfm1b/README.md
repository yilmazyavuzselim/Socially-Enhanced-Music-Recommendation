# LFM-1b Second Dataset — Sources, Checksums, and Directory Structure

Raw and processed dataset binaries in `data/lfm1b/raw/` and `data/lfm1b/processed/` are excluded from GitHub via `.gitignore` due to archive size (`~2.82 GB` compressed) and standard research data management practice.

## 1. Official Data Sources & Licenses (Verified in Phase 7 — 2026-12-14)

> **Historical Note on Original JKU Hosting (`https://www.cp.jku.at/datasets/LFM-1b/`):**
> As of 2026-12-14, the original Johannes Kepler University Linz landing page states: *"The dataset is not available for download anymore due to license issues"*, and legacy direct links (`LFM-1b.zip`, `LFM-1b_LEs.mat`, `LFM-1b_artists.txt`) return `HTTP 404 Not Found` / `403 Forbidden`.
>
> Accordingly, this study uses the **official Open-Access (`CC-BY-4.0`) CERN Zenodo repositories** published by the LFM-1b research group (Schedl, Kowald, Đuričić, Zangerle, & Lex), which share the **exact native LFM-1b integer `user_id` and `artist_id` identifier space** (`100.00%` verified ID match).

### A. Social Network & Master User Index — *Last.fm Social Connections*
- **Zenodo Record:** `5585638`
- **Official URL / DOI:** https://doi.org/10.5281/zenodo.5585638 (`https://zenodo.org/records/5585638`)
- **Authors:** Tomislav Đuričić, Dominik Kowald, Markus Schedl, Elisabeth Lex (ASONAM 2021)
- **License:** `CC-BY-4.0` (`access_right: open`)
- **Required File:**
  - `LFM-1b_social.zip` (`1,786,815` bytes / `1.79 MB`)
  - **MD5 Checksum:** `4a6a2951115da48ee53f89c06891f6e6`
  - **Direct Download Endpoint:** `https://zenodo.org/api/records/5585638/files/LFM-1b_social.zip/content`
  - **Extracted Contents:**
    - `LFM-1b_social/LFM-1b_social_ties.txt` (`1,372,662` bytes; `78,989` canonical single-row undirected friendship edges across `11,792` unique LFM-1b users; header: `user1_id\tuser2_id`).
    - `LFM-1b_social/LFM-1b_users.txt` (`3,816,278` bytes; `120,322` LFM-1b master user records; header: `user_id\tcountry\tage\tgender\tplaycount\tregistered_unixtime`).

### B. Listening-History Events — *Culture-Aware Music Recommendation Dataset (Cultural LFM-1b)*
- **Zenodo Record:** `3477842`
- **Official URL / DOI:** https://doi.org/10.5281/zenodo.3477842 (`https://zenodo.org/records/3477842`)
- **Author:** Eva Zangerle (LFM-1b research group; see also Bauer & Schedl, *PLOS ONE* 2019; Müllner et al., *EPJ Data Science* 2021)
- **License:** `CC-BY-4.0` (`access_right: open`)
- **Required Files:**
  1. `users.tsv` (`1,885,718` bytes / `1.89 MB`)
     - **MD5 Checksum:** `cc8f3f5755668f1766b11a74018f64c1`
     - **Direct Download Endpoint:** `https://zenodo.org/api/records/3477842/files/users.tsv/content`
     - **Contents:** `55,190` LFM-1b users (`100.00%` exact `user_id` subset of `LFM-1b_users.txt`), overlapping **`10,389` (`88.10%`)** of the `11,792` social-network users and **`65,884` (`83.41%`)** of the `78,989` undirected friendship edges (`10,144` users with `>= 1` in-dataset friend).
  2. `events.tar.gz` (`2,816,111,467` bytes / `2.82 GB` compressed; `13,860,791,375` bytes / `13.86 GB` uncompressed `events.tsv`)
     - **MD5 Checksum:** `0a7a8096933c6d58721791c9aae5752f`
     - **Direct Download Endpoint:** `https://zenodo.org/api/records/3477842/files/events.tar.gz/content`
     - **Contents:** `351,469,333` raw listening events with tab-separated header `user_id\tartist_id\talbum_id\ttrack_id\ttimestamp`. Streamed directly via `tarfile.open(..., mode="r|gz")` without full `13.86 GB` disk extraction.

## 2. Expected Local / Google Colab Directory Layout (Phase 8+)

```text
data/lfm1b/
├── README.md                 # Tracked documentation & checksums (this file)
├── raw/                      # Excluded from GitHub (.gitignore)
│   ├── .gitkeep
│   ├── LFM-1b_social.zip     # Zenodo 5585638 (MD5: 4a6a2951115da48ee53f89c06891f6e6)
│   ├── users.tsv             # Zenodo 3477842 (MD5: cc8f3f5755668f1766b11a74018f64c1)
│   └── events.tar.gz         # Zenodo 3477842 (MD5: 0a7a8096933c6d58721791c9aae5752f)
└── processed/                # Excluded from GitHub (.gitignore); generated in Phase 8 after approval
    └── .gitkeep
```
