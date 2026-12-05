# Aşama 2 Uygulama Raporu: Veri Ön İşleme ve Veri Seti Hazırlığı

**Proje:** Socially Enhanced Music Recommendation Using Matrix Factorization  
**Kurum / Program:** Gazi Üniversitesi — Bilgisayar Mühendisliği Yüksek Lisans Programı  
**Ders:** Sosyal Ağ Analizi ve Güvenliği  
**Veri Seti:** Yalnızca Last.fm HetRec 2011 (`artists.dat`, `user_artists.dat`, `user_friends.dat`)  
**Aşama:** Faz 2 — Veri Ön İşleme, Ayrım ve Çıktı Hazırlığı Uygulaması  
**Durum:** Uygulandı ve Google Colab'da Doğrulandı (22/22 Test PASSED — Aşama 3 Onayı Bekleniyor)  
**Rapor Tarihi:** 2026-12-05 16:57 UTC  
**GitHub Repository:** https://github.com/yilmazyavuzselim/Socially-Enhanced-Music-Recommendation  
**Çalıştırılmış Google Colab Defteri (Doğrudan Drive Bağlantısı):** https://colab.research.google.com/drive/1EzzJ3mUR3qhskOXrNUk8UmQ-Bsb9TOFM  
**Çalıştırılmış Google Colab Defteri (GitHub Üzerinden Colab):** https://colab.research.google.com/github/yilmazyavuzselim/Socially-Enhanced-Music-Recommendation/blob/main/notebooks/Phase_02_Data_Preprocessing.ipynb  
**Yerel / GitHub Notebook Yolu:** [`notebooks/Phase_02_Data_Preprocessing.ipynb`](../../notebooks/Phase_02_Data_Preprocessing.ipynb)  
**Onaylı Teknik Plan Referansı:** [`Phase_02_Technical_Plan.md`](Phase_02_Technical_Plan.md)  
**Birincil Model / QA Ajanı:** Gemini 4 Neon (High Reasoning / Yüksek Akıl Yürütme) | Research/QA Engineer — Read-Only (bağımsız tutarlılık, sızıntı ve Colab çıktı denetimi)  

> **Kesin Kapsam Sınırı:** Bu aşama yalnızca onaylı Aşama 2 Teknik Planı (v2.0 — **K1–K5** ve **C1–C3**) uyarınca veri temizleme, filtreleme, deterministik dış/iç ayrım, warm/cold-start etiketleme, `log1p` seyrek matris ve arkadaşlık matrisi üretimi ile veri sızıntısı testlerini kapsamaktadır. **Hiçbir öneri modeli (Popularity, TruncatedSVD, Social MF) eğitilmemiş, `k` veya `alpha` seçilmemiş ve dış test seti üzerinde herhangi bir öneri metriği hesaplanmamıştır.**

---

## 1. Yönetici Özeti ve Google Colab Yürütme Ortamı

Aşama 2 ön işleme boru hattı (`src/preprocessing.py`), doğrulama test paketi (`tests/test_preprocessing.py`) ve tam açıklamalı Jupyter defteri (`notebooks/Phase_02_Data_Preprocessing.ipynb`) geliştirilmiş ve **birincil yürütme ortamı olarak Google Colab (CPU)** üzerinde gerçek Last.fm HetRec 2011 veri setiyle baştan sona çalıştırılmıştır. Tüm 8 kod hücresi (`execution_count = 1..8`) hatasız tamamlanmış, üretilen 15 artifact Google Drive kalıcı depolamasına kaydedilmiş ve **22/22 otomatik `pytest` testi** doğrudan Google Colab ortamında başarıyla geçmiştir.

### Google Colab Çalıştırma Ortamı ve Çapraz Platform Doğrulaması

| Ortam Özelliği | Google Colab Gerçek Çalıştırma Değeri |
| :--- | :--- |
| `in_google_colab` | `True` |
| İşletim Sistemi / Çekirdek | `Linux-6.6.159+-x86_64-with-glibc2.39` (CPU: `2` çekirdek, GPU kullanılmadı) |
| Python / NumPy / pandas / SciPy / pytest | `3.13.18` / `2.4.6` / `2.2.3` / `1.16.3` / `8.4.2` |
| Colab Git Commit (çalıştırılan) | `ac21231` |
| Colab Çalıştırma Zaman Damgası | `2026-12-05T16:53:27.168183+00:00` |
| Kalıcı Google Drive Artifact Klasörü | `/content/drive/MyDrive/Colab Notebooks/Socially_Enhanced_Music_Recommendation/phase_02_artifacts` ([Drive Klasörü](https://drive.google.com/drive/folders/1vmffBNIesyXf3_23QNH2wM0HveOHXFvl)) |
| Çapraz Platform Bit-Birebir Doğrulama | Google Colab (Linux / Python 3.13 / NumPy 2.4.6) çıktıları ile yerel Windows (Python 3.12 / NumPy 2.5.5) çıktıları tüm 8 istatistik bölümünde **%100 birebir özdeş** doğrulanmıştır. |

---

## 2. Uygulanan Ön İşleme Adımları ve Karar Gerekçeleri

1. **Çekirdek Veri Yükleme ve Doğrulama (Adım A):** Yalnızca `artists.dat`, `user_artists.dat` ve `user_friends.dat` dosyaları `quoting=csv.QUOTE_NONE` ve `keep_default_na=False` ile okundu; SHA-256 doğrulamaları, sütun şemaları, pozitif `weight` (`> 0`), sıfır eksik/tekrar kayıt, sıfır öz-döngü ve %100 arkadaşlık simetrisi doğrulandı. `artists.dat`'taki 444 boş `pictureURL` (modellemede kullanılmıyor) ve 12 büyük/küçük harf duyarsız Unicode sanatçı adı varyantı orijinal `artistID` izlenebilirliği için değiştirilmeden korundu. Etiketleme dosyaları kapsam dışı olduğu ve 390 yetim `artistID` içerdiği için hariç tutuldu.
2. **Kullanıcı Filtreleme — K1 (Adım B):** `min_interactions >= 5` eşiği uygulanarak tek sanatçılı bölünemeyen 8 kullanıcı ve 2–4 sanatçılı 7 uç kullanıcı (toplam 15 kullanıcı, 33 etkileşim) dışlandı. Kalan **1.877 kullanıcı (%99,2072)** Aşama 1 bulgularıyla birebir örtüştü.
3. **Deterministik Kullanıcı Bazlı Dış Ayrım — C1 (Adım C):** Küresel RNG kesinlikle kullanılmadı. Her aktif kullanıcının etkileşimleri önce artan `original_artistID` sırasına dizildi, `np.random.default_rng(42 + original_userID)` ile karıştırıldı ve yarım-yukarı yuvarlama kuralı `n_test = max(1, min(n_u - 1, floor(0.20 * n_u + 0.5)))` ile %80 eğitim / %20 test ayrımı yapıldı.
4. **İç Doğrulama Ayrımı — K3 (Adım D):** Dış test seti tamamen kilitli tutularak yalnızca `outer_train` verisi aynı deterministik kullanıcı bazlı mekanizmayla ancak çakışmasız tohum ofsetiyle (`seed_u_val = 10042 + original_userID`; dış tohum üst sınırı `42 + 2100 = 2142 < 10044 = 10042 + 2`) `subtrain` (%80) ve `val` (%20) kümelerine bölündü.
5. **Eğitim-Only Sanatçı Sözlükleri ve Warm/Cold Etiketleme — K2 (Adım E):** `I_train` yalnızca `outer_train` sanatçılarından (`15.304` sanatçı), `I_subtrain` yalnızca `subtrain` sanatçılarından (`13.310` sanatçı) oluşturuldu; test verisi sözlük inşasında kesinlikle kullanılmadı. `outer_test` ve `val` içindeki tüm etkileşimler `is_warm_item` / `is_warm_subtrain` bayraklarıyla etiketlendi (`artist_idx = -1` cold-start için).
6. **`log1p(play_count)` Dönüşümü ve Seyrek CSR Matrisler (Adım F):** Ham `weight` değerleri tüm etkileşim tablolarında korunurken `log1p_weight = ln(1 + weight)` hesaplandı ve yoğun matrise hiç dönüştürülmeden `scipy.sparse.csr_matrix` olarak saklandı.
7. **Yönsüz ve Satır-Normalize Arkadaşlık Matrisleri — K5 & C3 (Adım G):** `user_friends.dat` aktif 1.877 kullanıcıya indirgendi, simetrik ikili komşuluk matrisi `A` ve satır-normalize `A_norm` oluşturuldu. K1 filtresi sonrası 0 aktif arkadaşı kalan 2 kullanıcı (`original_userID = 1355` ve `1518`) için açık sıfır satırları korundu ve **C3** alt-grup etiketleri üretildi.

---

## 3. Filtreleme Öncesi ve Sonrası Veri Seti Boyutları (K1)

| Boyut / Metrik | Filtreleme Öncesi (Ham) | Filtreleme Sonrası (`min_interactions >= 5`) | Fark / Oran |
| :--- | ---: | ---: | ---: |
| Kullanıcı Sayısı | 1.892 | **1.877** | -15 (**%99,21** korundu) |
| Dinleme Etkileşimi | 92.834 | **92.801** | -33 etkileşim |
| Benzersiz Sanatçı | 17.632 | **17.617** | -15 sanatçı |
| Yönsüz Arkadaşlık Kenarı | 12.717 | **12.609** | -108 kenar |
| Yönlü Arkadaşlık Satırı | 25.434 | **25.218** | -216 yönlü satır |

*Dışlanan 15 kullanıcı (`original_userID: sanatçı sayısı`):* `112:1`, `188:2`, `374:4`, `615:1`, `1013:1`, `1266:3`, `1307:1`, `1334:4`, `1603:1`, `1611:4`, `1634:4`, `1731:1`, `1758:1`, `1893:4`, `2085:1`.

---

## 4. Gerçekleşen Eğitim / Doğrulama / Test Ayrımı İstatistikleri (C1 & K3)

| Ayrım Kümesi | Kullanılan Tohum Formülü | Kullanıcı | Etkileşim | Gerçek Oran (%) | Kullanıcı Başına Min–Maks | Çakışma |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **`outer_train`** (Nihai Eğitim) | `42 + original_userID` | 1.877 | **74.239** | %79,9981 | 4 – 40 | 0 |
| **`outer_test`** (Kilitli Nihai Test) | `42 + original_userID` | 1.877 | **18.562** | %20,0019 | 1 – 10 | 0 |
| **`subtrain`** (İç Model Eğitimi) | `10042 + original_userID` | 1.877 | **59.391** | %79,9997 | 3 – 32 | 0 |
| **`val`** (Yalnızca `k` & `alpha` Seçimi) | `10042 + original_userID` | 1.877 | **14.848** | %20,0003 | 1 – 8 | 0 |

- **Kullanım Sınırı:** `subtrain` ve `val` yalnızca Aşama 4–5'te `k` ve `alpha` seçimi için kullanılacak; seçilen hiperparametrelerle nihai modeller tam `outer_train` üzerinde bir kez yeniden eğitilip dokunulmamış `outer_test` üzerinde yalnızca bir kez değerlendirilecektir.

---

## 5. Warm-Start ve Cold-Start Sanatçı İstatistikleri (K2)

| Gösterge | Dış Test (`outer_test` vs `I_train`) | İç Doğrulama (`val` vs `I_subtrain`) |
| :--- | ---: | ---: |
| Eğitim Sanatçı Sözlüğü Boyutu | **15.304** (`I_train`) | **13.310** (`I_subtrain`) |
| Toplam Holdout Etkileşimi | 18.562 | 14.848 |
| **Warm-Start Etkileşimleri (Birincil Kapsam)** | **16.127 (%86,88)** | **12.747 (%85,85)** |
| **Cold-Start Etkileşimleri (Ayrı Raporlanan)** | **2.435 (%13,12)** | **2.101 (%14,15)** |
| Benzersiz Test Sanatçısı (Warm / Cold) | 6.459 (4.146 / 2.313 = %35,81 cold) | — |
| En Az 1 Cold-Start Test Öğesi Olan Kullanıcı | 1.076 | — |
| 0 Warm Öğesi Olan (Birincil Eval Dışı) Kullanıcı | **2** (`userID`: `745`, `1847`) | **5** (`userID`: `467, 745, 1499, 1882, 2095`) |
| **Birincil Değerlendirme Kullanıcı Sayısı (`U_eval`)** | **1.875** | **1.872** |
| `< 10` vs `= 10` Warm Öğeli `U_eval` Kullanıcısı | 1.097 (`< 10`) / 778 (`= 10`) | — |
| `U_eval` Başına Ortalama / Medyan Warm Öğe | 8,6011 / 9,0 | 6,8093 |
| Warm `Precision@10` Teorik Üst Sınırı | **0,8601** | — |

> **K2 Metodolojik Gözlem:** Dış test etkileşimlerinin **%13,12**'si (`2.435` etkileşim, `2.313` benzersiz sanatçı) eğitim setinde hiç görünmeyen tek/az dinleyicili cold-start sanatçılardır. `1.076` kullanıcının en az 1 cold-start test sanatçısı vardır; `2` kullanıcının (`745` ve `1847`) tüm test sanatçıları cold-start olduğu için birincil warm değerlendirme kümesi **`1.875` kullanıcı** olarak sabitlenmiştir. Cold-start sanatçıların tamamı `warm_cold_artists_outer_test.csv` ve `outer_test_interactions.csv` içinde korunmaktadır.

---

## 6. Filtreleme Sonrası Sosyal Ağ ve C3 Alt-Grup İstatistikleri

| Sosyal Ağ Özelliği | Filtreleme Sonrası Değer (`U_active = 1.877`) |
| :--- | ---: |
| Aktif Düğüm / Yönsüz Kenar / Yönlü Kenar | 1.877 / 12.609 / 25.218 |
| Simetri ve Sıfır Köşegen (Self-Loop = 0) | `is_symmetric = True`, `self_loops_removed = 0` |
| Graf Yoğunluğu | `0.007162` |
| Bağlı Bileşen Sayısı / Dev Bileşen | 23 bileşen / 1.824 düğüm (**%97,18**) |
| Derece (Min / Medyan / Ortalama / Maks) | 0 / 6,0 / 13,4353 / 118 |
| **K1 Sonrası 0 Aktif Arkadaşlı (İzole) Kullanıcı** | **2** (`original_userID`: `1355`, `1518` — satır-normalize matriste sıfır satır) |
| Kullanılabilir Dış Eğitim Sosyal Sinyali Olan / Olmayan (`U_active`) | 1.875 / 2 |

### C3 Arkadaş Sayısı Alt-Grup Dağılımı (`U_eval = 1.875` Birincil Değerlendirme Kullanıcısı)

| C3 Değerlendirme Alt-Grubu | Kullanıcı Sayısı | `U_eval` Payı (%) |
| :--- | ---: | ---: |
| **1–3 arkadaş** (`g_max > 0`) | **593** | %31,63 |
| **4–15 arkadaş** (`g_max > 0`) | **777** | %41,44 |
| **16 ve üzeri arkadaş** (`g_max > 0`) | **503** | %26,83 |
| **Kullanılabilir sosyal sinyali olmayanlar** (MF fallback) | **2** | %0,11 |
| **Toplam (`U_eval`)** | **1.875** | **%100,00** |

---

## 7. Seyrek Matris Boyutları, Seyreklik ve `log1p` Dönüşüm Özeti

| Seyrek CSR Matris | Boyut `(Satır × Sütun)` | `nnz` | Seyreklik (%) | Yoğunluk (%) | CSR Bellek (KB) | Min / Medyan / Ort / Maks Değer |
| :--- | :---: | ---: | ---: | ---: | ---: | :---: |
| `outer_train_matrix_log1p` | `1877 × 15304` | 74.239 | %99,7416 | %0,2584 | 877,32 | `0.6931` / `5.5607` / `5.4873` / `12.7734` |
| `subtrain_matrix_log1p` | `1877 × 13310` | 59.391 | %99,7623 | %0,2377 | 703,32 | `0.6931` / `5.5568` / `5.4878` / `12.7734` |
| `friendship_adj_matrix` | `1877 × 1877` | 25.218 | %99,2842 | %0,7158 | 302,86 | `1.0000` / `1.0000` / `1.0000` / `1.0000` |
| `friendship_row_norm_matrix` | `1877 × 1877` | 25.218 | %99,2842 | %0,7158 | 302,86 | `0.0085` / `0.0333` / `0.0744` / `1.0000` |

---

## 8. Üretilen Kalıcı Çıktılar (Artifacts)

Tüm 15 çıktı Google Colab çalıştırması sırasında hem çalışma alanındaki `data/processed/` dizinine hem de kalıcı Google Drive klasörüne (`Colab Notebooks/Socially_Enhanced_Music_Recommendation/phase_02_artifacts/`) kaydedilmiştir. Ham ve işlenmiş veri dosyaları `.gitignore` kuralları gereği GitHub deposuna yüklenmemiştir.

- **Eşleme ve Meta Tablolar:** `user_id_mapping.csv`, `artist_id_mapping_outer_train.csv`, `artist_id_mapping_subtrain.csv`, `warm_cold_artists_outer_test.csv`, `id_mappings.json`, `phase02_metadata.json`
- **Etkileşim ve Sosyal Ağ Tabloları:** `outer_train_interactions.csv`, `outer_test_interactions.csv`, `subtrain_interactions.csv`, `val_interactions.csv`, `friends_active.csv`
- **SciPy Seyrek CSR Matrisleri (`.npz`):** `outer_train_matrix_log1p.npz`, `subtrain_matrix_log1p.npz`, `friendship_adj_matrix.npz`, `friendship_row_norm_matrix.npz`

---

## 9. Google Colab'da Çalıştırılan Otomatik Test Sonuçları (`pytest`)

- **Durum:** **`PASSED`** (`22/22` başarılı, `0` başarısız, süre: `21.15s`)
- **Kapsam:** `14` Aşama 2 veri sızıntısı ve doğrulama testi (`tests/test_preprocessing.py`) + `8` Aşama 1 bütünlük testi (`tests/test_dataset_inspection.py`)
- **Komut:** `python3 -m pytest -v (Google Colab CPU)`

| # | Test Fonksiyonu | Sonuç (Google Colab) |
| ---: | :--- | :--- |
| 1 | `tests/test_dataset_inspection.py::test_raw_files_exist_and_unmodified` | **PASSED** |
| 2 | `tests/test_dataset_inspection.py::test_raw_table_row_counts_match_official_readme` | **PASSED** |
| 3 | `tests/test_dataset_inspection.py::test_core_user_artist_and_play_count_metrics` | **PASSED** |
| 4 | `tests/test_dataset_inspection.py::test_missing_values_and_duplicates_audit` | **PASSED** |
| 5 | `tests/test_dataset_inspection.py::test_friendship_graph_is_strictly_bidirectional` | **PASSED** |
| 6 | `tests/test_dataset_inspection.py::test_cross_file_id_consistency` | **PASSED** |
| 7 | `tests/test_dataset_inspection.py::test_social_homophily_signal_is_positive` | **PASSED** |
| 8 | `tests/test_dataset_inspection.py::test_generated_outputs_exist_and_are_consistent` | **PASSED** |
| 9 | `tests/test_preprocessing.py::test_k1_user_filtering_matches_phase01_findings` | **PASSED** |
| 10 | `tests/test_preprocessing.py::test_no_outer_train_test_overlap` | **PASSED** |
| 11 | `tests/test_preprocessing.py::test_no_val_outer_test_overlap_and_subtrain_val_disjoint` | **PASSED** |
| 12 | `tests/test_preprocessing.py::test_no_outer_test_or_val_leakage_in_training_vocabularies` | **PASSED** |
| 13 | `tests/test_preprocessing.py::test_no_duplicate_interactions_after_preprocessing` | **PASSED** |
| 14 | `tests/test_preprocessing.py::test_user_and_artist_index_mappings_exact` | **PASSED** |
| 15 | `tests/test_preprocessing.py::test_sparse_matrix_dimensions_and_log1p_values` | **PASSED** |
| 16 | `tests/test_preprocessing.py::test_friendship_matrix_symmetry_and_no_self_loops` | **PASSED** |
| 17 | `tests/test_preprocessing.py::test_friendship_row_normalization_for_users_with_friends` | **PASSED** |
| 18 | `tests/test_preprocessing.py::test_zero_rows_for_users_without_usable_friends_real_and_synthetic` | **PASSED** |
| 19 | `tests/test_preprocessing.py::test_split_reproducibility_and_row_order_invariance` | **PASSED** |
| 20 | `tests/test_preprocessing.py::test_consistent_eval_users_and_candidate_policies` | **PASSED** |
| 21 | `tests/test_preprocessing.py::test_warm_and_cold_start_classification_exact` | **PASSED** |
| 22 | `tests/test_preprocessing.py::test_saved_artifacts_exist_and_reload_cleanly` | **PASSED** |

---

## 10. Onaylı Plandan Sapmalar ve Sonraki Aşamalar İçin Sınırlılıklar

### Onaylı Aşama 2 Planından Sapmalar
- **Sapma Yok (`0` sapma):** Uygulama onaylanan **K1–K5** kararları ile **C1–C3** teknik düzeltmelerine %100 birebir sadık kalmıştır. İki aktif kullanıcının (`1355`, `1518`) K1 filtresi sonrasında 0 aktif arkadaşlı kalması ve 2 kullanıcının (`745`, `1847`) 0 warm dış test öğesine sahip olması önceden planlanan C2/C3/K2 kenar durum mekanizmalarıyla sorunsuz yönetilmiştir.

### Aşama 3–6 İçin Önemli Sınırlılıklar
1. **Warm `Precision@10` Üst Sınırı (`0,8601`):** `1.097` değerlendirme kullanıcısının (`%58,51`) 10'dan az warm test sanatçısına sahip olması nedeniyle (ortalama `8,6011`), `Precision@10` için ulaşılabilir küresel tavan `1,00` değil `0,8601`'dir. Aşama 6'da `Precision@10` sonuçları bu teorik tavan, `Recall@10` ve `NDCG@10` ile birlikte yorumlanmalıdır.
2. **Yüksek Cold-Start Test Sanatçısı Oranı (`%13,12` etkileşim / `%35,81` benzersiz test sanatçısı):** Aşama 6'da birincil warm değerlendirme yanında ham test seti (cold-start dahil) ikincil betimsel tablosu mutlaka sunulmalıdır.
3. **İki İzole Kullanıcı (`1355`, `1518`):** Yöntem 3'te bu iki kullanıcı için sosyal skor satırı sıfırdır; `alpha > 0` için C2 fallback kuralıyla Yöntem 2 (`MF`) sıralamasına geri düşecek ve C3'te `no_usable_social_signal` grubunda ayrı raporlanacaktır.
4. **Düşük Dereceli Sosyal Alt-Grup (`1–3 arkadaş`: `593` kullanıcı = `%31,63`):** Satır normalizasyonu ölçeği dengelese de bu grubun sosyal ortalaması yüksek varyanslıdır; Aşama 6'da C3 alt-grup kırılımıyla incelenmesi kritiktir.
5. **50 Sanatçı Kırpılması ve Zaman Damgası Yokluğu:** Aşama 1'de belgelenen sağdan kırpma ve kronolojik ayrım eksikliği sonraki tüm deneylerin yorum sınırını belirlemeye devam etmektedir.
