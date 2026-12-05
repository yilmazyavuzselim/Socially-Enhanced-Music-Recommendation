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

## Aşama Takibi ve Raporlar

| Aşama | Durum | Raporlar ve Çıktılar |
| :--- | :--- | :--- |
| **Aşama 1: Veri Setinin İncelenmesi** | Tamamlandı (v1.1) | [Markdown Raporu](reports/phase_01_dataset_inspection/Dataset_Inspection_Report.md) · [DOCX Raporu](reports/phase_01_dataset_inspection/Dataset_Inspection_Report.docx) · [JSON Özet](reports/phase_01_dataset_inspection/Dataset_Inspection_Summary.json) |
| **Aşama 2: Veri Ön İşleme ve Ayrım** | Teknik Plan Kesinleştirildi (v2.0 — Uygulama Onayı Bekliyor) | [Teknik Plan (MD)](reports/phase_02_preprocessing/Phase_02_Technical_Plan.md) · [Teknik Plan (DOCX)](reports/phase_02_preprocessing/Phase_02_Technical_Plan.docx) · [Plan Özeti (JSON)](reports/phase_02_preprocessing/Phase_02_Technical_Plan_Summary.json) |
| **Aşama 3: Popularity Baseline** | Planlandı | — |
| **Aşama 4: Matrix Factorization (TruncatedSVD)** | Planlandı | — |
| **Aşama 5: Sosyal Entegrasyon** | Planlandı | — |
| **Aşama 6: Karşılaştırmalı Değerlendirme** | Planlandı | — |
| **Aşama 7: Sonuç Analizi ve Nihai Rapor** | Planlandı | — |

## Proje Klasör Yapısı

```text
Socially Enhanced Music Recommendation/
├── data/
│   ├── raw/                  # Orijinal HetRec 2011 veri dosyaları (.gitignore ile hariç)
│   └── processed/            # İşlenmiş veri dosyaları (.gitignore ile hariç)
├── notebooks/                # Keşif / sunum defterleri
├── src/                      # Modüler Python kaynak kodları
│   ├── config.py
│   ├── data_download.py
│   ├── data_inspection.py
│   ├── tables_export.py
│   ├── visualization.py
│   └── report_generator.py
├── scripts/                  # Çalıştırılabilir CLI boru hatları
│   ├── download_dataset.py
│   └── run_phase01_inspection.py
├── results/
│   ├── figures/              # 6 adet 300-DPI analiz grafiği
│   └── tables/               # 9 adet CSV istatistik tablosu
├── reports/
│   ├── phase_01_dataset_inspection/
│   │   ├── Dataset_Inspection_Report.md
│   │   ├── Dataset_Inspection_Report.docx
│   │   └── Dataset_Inspection_Summary.json
│   └── phase_02_preprocessing/
│       ├── Phase_02_Technical_Plan.md
│       ├── Phase_02_Technical_Plan.docx
│       └── Phase_02_Technical_Plan_Summary.json
├── tests/                    # Otomatik pytest doğrulama testleri
│   └── test_dataset_inspection.py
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

# 4. Otomatik doğrulama testlerini çalıştırma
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
