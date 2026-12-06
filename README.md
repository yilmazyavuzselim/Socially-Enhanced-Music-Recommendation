# Socially Enhanced Music Recommendation

Gazi Üniversitesi Bilgisayar Mühendisliği Yüksek Lisans Programı — **Sosyal Ağ Analizi ve Güvenliği** dersi kapsamında geliştirilen akademik müzik öneri sistemi projesi.

## Proje Özeti

Bu çalışma, kullanıcıların müzik dinleme geçmişlerine ek olarak sosyal arkadaşlık ilişkilerinin müzik öneri sistemlerinin performansını artırıp artırmadığını **Last.fm HetRec 2011** veri seti üzerinde bilimsel, açıklanabilir ve tekrarlanabilir biçimde araştırmaktadır.

### Üç Öneri Yaklaşımı

1. **Yöntem 1 — Popularity-Based Recommendation:** Eğitim verisindeki dinleme geçmişine göre en popüler sanatçıları öneren temel karşılaştırma (baseline) yaklaşımı.
2. **Yöntem 2 — Matrix Factorization (`TruncatedSVD`):** Kullanıcı–sanatçı etkileşim matrisi üzerinde `scikit-learn` `TruncatedSVD` ile gizil faktör temsilleri öğrenen işbirlikçi filtreleme modeli.
3. **Yöntem 3 — Socially Enhanced Matrix Factorization:** İkinci yöntemde eğitilmiş Matrix Factorization modelinin tahmin skorlarını, kullanıcının arkadaşlarının eğitim verisindeki dinleme geçmişinden hesaplanan normalize sosyal tercih skorlarıyla birleştiren hibrit yaklaşım:

   $$\text{FinalScore}(u, i) = \alpha \cdot \text{NormalizedMF}(u, i) + (1 - \alpha) \cdot \text{NormalizedSocial}(u, i)$$

### Değerlendirme Metrikleri

Tüm yaklaşımlar aynı eğitim/test ayrımı ve ortak deney koşulları altında **Precision@10**, **Recall@10** ve **NDCG@10** metrikleriyle karşılaştırılacaktır.

## Aşama 1 Temel Veri Seti Bulguları (Özet)

- **Veri Seti:** Last.fm HetRec 2011 (`hetrec2011-lastfm-2k`) — [GroupLens Resmî Kaynağı](https://grouplens.org/datasets/hetrec-2011/)
- **Kullanıcı / Sanatçı / Etkileşim:** **1.892** kullanıcı · **17.632** sanatçı · **92.834** dinleme etkileşimi (**%99,7217** matris seyrekliği)
- **Sosyal Ağ:** **25.434** yönlü satır = **12.717** benzersiz yönsüz arkadaşlık (**%100 çift yönlü / simetrik**, `reciprocity = 1,0000`, `0` izole kullanıcı, kullanıcı başına ortalama **13,44** arkadaş)
- **Kritik Keşifler:**
  - Kullanıcıların **%96,67**'si (`1.829 / 1.892`) tam olarak **50 sanatçı** kaydına sahiptir (üst sınır / right-censoring).
  - Sanatçıların **%60,57**'si (`10.679 / 17.632`) yalnızca **1 dinleyiciye** sahiptir (uzun kuyruk / cold-start).
  - Dinleme sayıları (`weight`) aşırı sağa çarpıktır (`1` – `352.698`, çarpıklık = `43,27`); `log10(weight)` çarpıklığı `-0,50`'ye düşürmektedir.
  - Betimsel analizde gerçek arkadaş çiftleri rastgele kullanıcı çiftlerine kıyasla **4,33×** daha yüksek sanatçı Jaccard benzerliğine (`0,1026` vs `0,0237`; `8,75` vs `2,16` ortak sanatçı) sahiptir *(çiftler arası kullanıcı bağımlılığı nedeniyle standart p-değeri kesin istatistiksel kanıt değil, Yöntem 3 için betimsel motivasyon olarak değerlendirilmektedir)*.

## Aşama 2 Veri Ön İşleme ve Hazırlık Özeti (Google Colab)

- **Yürütme Ortamı:** Google Colab CPU (`Python 3.13.18`, `NumPy 2.4.6`, `pandas 2.2.3`, `SciPy 1.16.3`) — [Google Colab'da Aç (Drive)](https://colab.research.google.com/drive/1EzzJ3mUR3qhskOXrNUk8UmQ-Bsb9TOFM) · [Google Colab'da Aç (GitHub)](https://colab.research.google.com/github/yilmazyavuzselim/Socially-Enhanced-Music-Recommendation/blob/main/notebooks/Phase_02_Data_Preprocessing.ipynb)
- **Kullanıcı Filtreleme (K1 — `min_interactions >= 5`):** **1.877 / 1.892** kullanıcı (**%99,21**) korundu (`15` kullanıcı / `33` etkileşim dışlandı → `92.801` etkileşim).
- **Deterministik Ayrım (C1 & K3 — Küresel RNG Yok):**
  - Dış ayrım (`seed_u = 42 + original_userID`): **`74.239`** `outer_train` (`%80,00`) / **`18.562`** `outer_test` (`%20,00`, kilitli) — `0` çakışma.
  - İç doğrulama (`seed_u_val = 10042 + original_userID`): **`59.391`** `subtrain` / **`14.848`** `val` — `0` çakışma.
- **Warm/Cold-Start & Matrisler (K2):** `I_train = 15.304` sanatçı (`outer_train_matrix_log1p`: `1.877 × 15.304`, `%99,7416` seyreklik, `877 KB` CSR). Dış testte `16.127` warm (`%86,88`) ve `2.435` cold-start (`%13,12`, `2.313` sanatçı); birincil değerlendirme kümesi **`U_eval = 1.875`** kullanıcı (`Precision@10` warm teorik tavanı = `0,8601`).
- **Sosyal Ağ & C3 Alt-Grupları:** `12.609` aktif yönsüz bağ (`2` izole kullanıcı `1355, 1518` için sıfır satır korundu); `U_eval` alt-grupları: `1–3 arkadaş = 593`, `4–15 arkadaş = 777`, `16+ arkadaş = 503`, `sinyalsiz = 2`.
- **Kalıcı Çıktılar & Testler:** `15` artifact yerelde `data/processed/` ve Google Drive'da kalıcı saklandı (GitHub'da `.gitignore` ile hariç); Google Colab'da **`22/22 pytest PASSED`** (`14` Aşama 2 + `8` Aşama 1).

## Aşama 3 Popülerlik Tabanlı Öneri Taban Çizgisi Özeti (Yöntem 1 — Google Colab)

- **Yürütme Ortamı:** Google Colab CPU (`Python 3.13.18`, `NumPy 2.4.6`, `pandas 2.2.3`, `SciPy 1.16.3`, GPU gerekmedi) — [Google Colab'da Aç (Drive)](https://colab.research.google.com/drive/1XK5Cunef_hjqbF_Wq1cO-89zwX3zzFyT) · [Google Colab'da Aç (GitHub)](https://colab.research.google.com/github/yilmazyavuzselim/Socially-Enhanced-Music-Recommendation/blob/main/notebooks/Phase_03_Popularity_Baseline.ipynb)
- **Yöntem (Onaylı Karar K4 — Yalnızca `outer_train`):** Aşama 2 çıktıları salt-okunur tüketilerek `I_train` (`15.304` sanatçı) sözlüğünde `unique_listeners_train` (azalan) → `sum(log1p(play_count))` (azalan) → `artist_idx` (artan) sıralaması oluşturuldu; her kullanıcı için kendi `outer_train` geçmişi dışlanarak ilk 10 uygun sanatçı önerildi. En popüler 3 sanatçı: **Lady Gaga** (`479`), **Britney Spears** (`431`), **The Beatles** (`396`).
- **Birincil Warm-Start Değerlendirme (`U_eval = 1.875`, yalnızca warm test sanatçıları):**
  - **`Precision@10 = 0.069173`** *(teorik warm üst sınır `0.860107`'nin `%8,04`'ü; ortalama `8,6011` warm test sanatçısı; `1.097` kullanıcı `< 10` warm öğe)*
  - **`Recall@10 = 0.075586`**
  - **`NDCG@10 = 0.081573`**
  - **Hit Rate@10:** `%39,09` (`733 / 1.875` kullanıcıda `≥ 1` isabet; `1.142` kullanıcı = `%60,91` sıfır isabet) · **Katalog Kapsamı:** `26 / 15.304` sanatçı (`%0,1699`).
- **Ayrı Cold-Start & İkincil K2 Raporlaması:** `2.435 / 18.562` (`%13,12`, `2.313` sanatçı) cold-start test etkileşimi ayrı raporlandı (`2` sıfır-warm kullanıcı `745, 1847` Aşama 2'den devralınarak `U_eval` dışı). İkincil betimsel filtresiz test setinde (`U_eval = 1.875`): `Precision@10 = 0.069173`, `Recall@10 = 0.070477`, `NDCG@10 = 0.078092`.
- **C3 Alt-Grup Referansı (Betimsel):** `1–3 arkadaş` (`593`): `NDCG@10 = 0.037866` · `4–15 arkadaş` (`777`): `NDCG@10 = 0.067304` · `16+ arkadaş` (`503`): `NDCG@10 = 0.155465` · `sinyalsiz` (`2`): `0.000000`.
- **Doğrulama & Testler:** `10/10` veri sızıntısı ve tutarlılık kontrolü geçti (Aşama 2 dosyaları/ayrımı değiştirilmedi); Google Colab'da **`32/32 pytest PASSED`** (`8` Aşama 1 + `14` Aşama 2 + `10` Aşama 3, `30.75s`).

## Aşama Takibi ve Raporlar

| Aşama | Durum | Raporlar ve Çıktılar |
| :--- | :--- | :--- |
| **Aşama 1: Veri Setinin İncelenmesi** | Tamamlandı (v1.1) | [Markdown Raporu](reports/phase_01_dataset_inspection/Dataset_Inspection_Report.md) · [DOCX Raporu](reports/phase_01_dataset_inspection/Dataset_Inspection_Report.docx) · [JSON Özet](reports/phase_01_dataset_inspection/Dataset_Inspection_Summary.json) |
| **Aşama 2: Veri Ön İşleme ve Ayrım** | Tamamlandı (Colab — 22/22 Test PASSED) | [Uygulama Raporu (MD)](reports/phase_02_preprocessing/Phase_02_Implementation_Report.md) · [Uygulama Raporu (DOCX)](reports/phase_02_preprocessing/Phase_02_Implementation_Report.docx) · [JSON Özet](reports/phase_02_preprocessing/Phase_02_Implementation_Summary.json) · [Colab Defteri](notebooks/Phase_02_Data_Preprocessing.ipynb) ([Colab'da Aç](https://colab.research.google.com/drive/1EzzJ3mUR3qhskOXrNUk8UmQ-Bsb9TOFM)) · [Teknik Plan (MD)](reports/phase_02_preprocessing/Phase_02_Technical_Plan.md) |
| **Aşama 3: Popularity Baseline (Yöntem 1)** | Tamamlandı (Colab — 32/32 Test PASSED) | [Uygulama Raporu (MD)](reports/phase_03_popularity/Phase_03_Implementation_Report.md) · [Uygulama Raporu (DOCX)](reports/phase_03_popularity/Phase_03_Implementation_Report.docx) · [JSON Özet](reports/phase_03_popularity/Phase_03_Implementation_Summary.json) · [Colab Defteri](notebooks/Phase_03_Popularity_Baseline.ipynb) ([Colab'da Aç](https://colab.research.google.com/drive/1XK5Cunef_hjqbF_Wq1cO-89zwX3zzFyT)) · [Kod (`src/popularity.py`)](src/popularity.py) · [Metrikler (`src/evaluation.py`)](src/evaluation.py) · [Testler (`tests/test_popularity.py`)](tests/test_popularity.py) |
| **Aşama 4: Matrix Factorization (TruncatedSVD)** | Planlandı (Onay Bekliyor) | — |
| **Aşama 5: Sosyal Entegrasyon** | Planlandı | — |
| **Aşama 6: Karşılaştırmalı Değerlendirme** | Planlandı | — |
| **Aşama 7: Sonuç Analizi ve Nihai Rapor** | Planlandı | — |

## Proje Klasör Yapısı

```text
Socially Enhanced Music Recommendation/
├── data/
│   ├── raw/                  # Orijinal HetRec 2011 veri dosyaları (.gitignore ile hariç)
│   └── processed/            # İşlenmiş veri dosyaları (.gitignore ile hariç)
├── notebooks/
│   ├── Phase_02_Data_Preprocessing.ipynb      # Google Colab'da çalıştırılmış Aşama 2 defteri
│   └── Phase_03_Popularity_Baseline.ipynb     # Google Colab'da çalıştırılmış Aşama 3 defteri
├── src/                      # Modüler Python kaynak kodları
│   ├── config.py
│   ├── data_download.py
│   ├── data_inspection.py
│   ├── evaluation.py         # Ortak Top-K metrikleri (Precision@10, Recall@10, NDCG@10, C3, K2)
│   ├── popularity.py         # Aşama 3 Yöntem 1 popülerlik taban çizgisi (K4 — outer_train only)
│   ├── preprocessing.py      # Aşama 2 ön işleme, deterministik split ve matris üretimi
│   ├── tables_export.py
│   ├── visualization.py
│   └── report_generator.py
├── scripts/                  # Çalıştırılabilir CLI boru hatları
│   ├── download_dataset.py
│   ├── run_phase01_inspection.py
│   ├── run_phase02_preprocessing.py
│   └── run_phase03_popularity.py
├── results/
│   ├── figures/              # 6 adet 300-DPI analiz grafiği
│   └── tables/               # 9 adet CSV istatistik tablosu
├── reports/
│   ├── phase_01_dataset_inspection/
│   │   ├── Dataset_Inspection_Report.md
│   │   ├── Dataset_Inspection_Report.docx
│   │   └── Dataset_Inspection_Summary.json
│   ├── phase_02_preprocessing/
│   │   ├── Phase_02_Technical_Plan.md
│   │   ├── Phase_02_Technical_Plan.docx
│   │   ├── Phase_02_Technical_Plan_Summary.json
│   │   ├── Phase_02_Implementation_Report.md
│   │   ├── Phase_02_Implementation_Report.docx
│   │   └── Phase_02_Implementation_Summary.json
│   └── phase_03_popularity/
│       ├── Phase_03_Implementation_Report.md
│       ├── Phase_03_Implementation_Report.docx
│       └── Phase_03_Implementation_Summary.json
├── tests/                    # Otomatik pytest doğrulama testleri (32/32 PASSED)
│   ├── test_dataset_inspection.py
│   ├── test_preprocessing.py
│   └── test_popularity.py
├── README.md
├── requirements.txt
├── .gitignore
└── .env.example
```

## Kurulum ve Yeniden Üretilebilirlik

Ham veri seti dosyaları boyut ve veri yönetimi ilkeleri gereği GitHub deposuna eklenmemiştir. Tüm Aşama 1 analizleri aşağıdaki komutlarla sıfırdan yeniden üretilebilir:

```powershell
# 1. Sanal ortam oluşturma ve bağımlılık kurulumu
python -m venv .venv
.venv\Scripts\pip.exe install -r requirements.txt

# 2. Resmî Last.fm HetRec 2011 veri setini data/raw/ klasörüne indirme
.venv\Scripts\python.exe scripts/download_dataset.py

# 3. Aşama 1 inceleme, CSV tabloları, grafikler ve raporları üretme
.venv\Scripts\python.exe scripts/run_phase01_inspection.py

# 4. Aşama 2 veri ön işleme ve veri seti hazırlığı (veya Google Colab defteri)
.venv\Scripts\python.exe scripts/run_phase02_preprocessing.py

# 5. Aşama 3 popülerlik tabanlı öneri taban çizgisi (veya Google Colab defteri)
.venv\Scripts\python.exe scripts/run_phase03_popularity.py

# 6. Tüm otomatik doğrulama testlerini çalıştırma (Aşama 1 + Aşama 2 + Aşama 3: 32 test)
.venv\Scripts\pytest.exe -v
```

## Akademik Atıf

Veri seti kullanımı için resmî HetRec 2011 atıf bilgisi:

```bibtex
@inproceedings{Cantador:RecSys2011,
  author    = {Cantador, Iv\'{a}n and Brusilovsky, Peter and Kuflik, Tsvi},
  title     = {2nd Workshop on Information Heterogeneity and Fusion in Recommender Systems (HetRec 2011)},
  booktitle = {Proceedings of the 5th ACM Conference on Recommender Systems},
  series    = {RecSys 2011},
  year      = {2011},
  location  = {Chicago, IL, USA},
  publisher = {ACM}
}
```
