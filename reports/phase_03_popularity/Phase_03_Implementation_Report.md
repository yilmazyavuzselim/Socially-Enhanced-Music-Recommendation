# Aşama 3 Uygulama Raporu: Popülerlik Tabanlı Öneri Taban Çizgisi (Yöntem 1)

**Proje:** Socially Enhanced Music Recommendation Using Matrix Factorization  
**Kurum / Program:** Gazi Üniversitesi — Bilgisayar Mühendisliği Yüksek Lisans Programı  
**Ders:** Sosyal Ağ Analizi ve Güvenliği  
**Veri Seti:** Yalnızca Last.fm HetRec 2011 *(Aşama 2 kalıcı çıktıları salt-okunur tüketilerek)*  
**Aşama:** Faz 3 — Popularity-Based Recommendation Baseline (Yöntem 1 — Onaylı Karar K4)  
**Durum:** Uygulandı ve Google Colab'da Doğrulandı (`32/32` Test PASSED — Aşama 4 Başlatılmadı, İnceleme Bekleniyor)  
**Rapor Tarihi:** 2026-12-06 12:21 UTC  
**Colab Yürütme Zaman Damgası:** `2026-12-06T12:06:04.864353+00:00`  
**GitHub Repository:** https://github.com/yilmazyavuzselim/Socially-Enhanced-Music-Recommendation  
**Çalıştırılmış Google Colab Defteri (Doğrudan Drive Bağlantısı):** https://colab.research.google.com/drive/1XK5Cunef_hjqbF_Wq1cO-89zwX3zzFyT  
**Çalıştırılmış Google Colab Defteri (GitHub Üzerinden Colab):** https://colab.research.google.com/github/yilmazyavuzselim/Socially-Enhanced-Music-Recommendation/blob/main/notebooks/Phase_03_Popularity_Baseline.ipynb  
**Yerel / GitHub Notebook Yolu:** [`notebooks/Phase_03_Popularity_Baseline.ipynb`](../../notebooks/Phase_03_Popularity_Baseline.ipynb)  
**Google Drive Aşama 3 Kalıcı Çıktı Klasörü:** [`phase_03_popularity`](https://drive.google.com/drive/folders/1gmzm_ABNzBMJEyp0R2Efd9z_gSQQx3Gv)  
**Onaylı Teknik Plan Referansı:** [`Phase_02_Technical_Plan.md`](../phase_02_preprocessing/Phase_02_Technical_Plan.md) (v2.0)  
**Birincil Model / QA Ajanı:** Gemini 4 Neon (High Reasoning / Yüksek Akıl Yürütme) | Research/QA Engineer — Read-Only

> **Kesin Aşama 3 Kapsam Sınırı:** Bu aşama yalnızca projenin üç öneri yaklaşımından ilki olan **Yöntem 1 — Popülerlik Tabanlı Öneri Taban Çizgisini (Popularity-Based Recommendation Baseline)** kapsamaktadır. Aşama 2'de üretilen hiçbir kaynak dosya, eğitim/test ayrımı, ID eşlemesi veya geçmiş rapor değiştirilmemiştir. **Matrix Factorization (`TruncatedSVD` — Aşama 4) ve Socially Enhanced Matrix Factorization (Aşama 5) başlatılmamıştır.**

---

## 1. Yönetici Özeti ve Google Colab Yürütme Ortamı

Aşama 3 kapsamında ortak değerlendirme modülü (`src/evaluation.py`), dış-eğitim-temelli popülerlik önericisi (`src/popularity.py`), komut satırı çalıştırıcısı (`scripts/run_phase03_popularity.py`), kapsamlı birim/entegrasyon test paketi (`tests/test_popularity.py`) ve tam açıklamalı Google Colab defteri (`notebooks/Phase_03_Popularity_Baseline.ipynb`) geliştirilmiştir.

Defter, **Google Colab CPU** ortamında mevcut Google Drive `phase_02_artifacts/` klasörü salt-okunur tüketilerek baştan sona çalıştırılmış (`8/8` kod hücresi, `execution_count = 1..8`, `0` hata), üretilen 5 çıktı dosyası Drive'daki `phase_03_popularity/` alt klasörüne kaydedilmiş ve tüm Aşama 1 + Aşama 2 + Aşama 3 otomatik testleri (**`32/32 pytest PASSED`**) doğrudan Colab ortamında doğrulanmıştır.

### Temel Birincil Sonuç Özeti (Warm-Start Dış Test — `U_eval = 1.875`)

- **Precision@10:** **`0.069173`** *(teorik warm üst sınır `0.860107`'nin **%8,04**'ü)*
- **Recall@10:** **`0.075586`**
- **NDCG@10:** **`0.081573`**
- **Hit Rate@10:** **`0.390933`** (`733` kullanıcıda en az 1 isabet; `1.142` kullanıcıda = **%60,91** sıfır isabet)
- **Katalog Kapsamı (Catalog Coverage):** `15.304` eğitim sanatçısından yalnızca **`26` benzersiz sanatçı (%0,1699)** önerilmiştir.

### Google Colab Yürütme Ortamı ve Çapraz Platform Doğrulaması

| Ortam Özelliği | Google Colab Gerçek Çalıştırma Değeri |
| :--- | :--- |
| `in_google_colab` | `True` |
| İşletim Sistemi / Çekirdek | `Linux-6.6.159+-x86_64-with-glibc2.39` |
| CPU / GPU Durumu | `2` CPU çekirdeği · `gpu_available = False` *(Popülerlik taban çizgisi için GPU gerekmemektedir)* |
| Python / NumPy / pandas / SciPy / pytest | `3.13.18` / `2.4.6` / `2.2.3` / `1.16.3` / `8.4.2` |
| Çalıştırılan Git Commit | `8d10f59` (`main` dalı) |
| Yürütülen Kod Hücreleri | `8/8` (`execution_count = [1, 2, 3, 4, 5, 6, 7, 8]`, `0` hata) |
| Salt-Okunur Aşama 2 Girdi Klasörü (Drive) | `/content/drive/MyDrive/Colab Notebooks/Socially_Enhanced_Music_Recommendation/phase_02_artifacts` ([Drive Klasörü](https://drive.google.com/drive/folders/1vmffBNIesyXf3_23QNH2wM0HveOHXFvl)) |
| Kalıcı Aşama 3 Çıktı Klasörü (Drive) | `/content/drive/MyDrive/Colab Notebooks/Socially_Enhanced_Music_Recommendation/phase_03_popularity` ([Drive Klasörü](https://drive.google.com/drive/folders/1gmzm_ABNzBMJEyp0R2Efd9z_gSQQx3Gv)) |
| Çapraz Platform Doğrulaması | Google Colab (Linux / Python `3.13.18` / NumPy `2.4.6`) ile yerel Windows (Python `3.12.16` / NumPy `2.5.5`) arasında **`15.304` sanatçı sırasının tamamı (`0` sıra farkı)**, tüm `18.750` Top-10 önerisi ve tüm birincil/C3/ikincil değerlendirme metrikleri **%100 birebir özdeş** doğrulanmıştır *(uzun kuyrukta 3 matematiksel özdeş 2-dinleyicili `log1p` çiftinde `libm` 1-ULP farkı nedeniyle salt betimsel bağ sayımı Colab'da `8.831`, Windows'ta `8.825` olarak raporlanmış olup hiçbir sıralama veya öneri değişmemiştir)*. |

---

## 2. Veri Kaynakları, Yöntem Tanımı (K4) ve Değerlendirme Protokolü

### 2.1 Tüketilen Aşama 2 Çıktıları (Salt-Okunur, Değiştirilmedi)

Aşama 3 hiçbir ön işleme adımını yeniden üretmemiş, Aşama 2'de Google Drive'a kaydedilmiş olan 7 dosyayı doğrudan salt-okunur olarak tüketmiştir. Aşağıdaki SHA-256 özetleri hem çalıştırma öncesinde hem de tüm `pytest` testleri sonrasında birebir aynı kalarak değişmezliği kanıtlamıştır:

| Tüketilen Aşama 2 Dosyası | SHA-256 Öneki (Colab Drive) | Erişim / Bütünlük Durumu |
| :--- | :--- | :--- |
| `outer_train_interactions.csv` | `4e15b7e07e290959...` | Salt-okunur (değiştirilmedi) |
| `outer_test_interactions.csv` | `b19c2b648a4ee300...` | Salt-okunur (değiştirilmedi) |
| `user_id_mapping.csv` | `025cf7801d460939...` | Salt-okunur (değiştirilmedi) |
| `artist_id_mapping_outer_train.csv` | `082fe6ba104a93fe...` | Salt-okunur (değiştirilmedi) |
| `warm_cold_artists_outer_test.csv` | `a9c863fca2fbac7d...` | Salt-okunur (değiştirilmedi) |
| `id_mappings.json` | `6423b8fa267d98d3...` | Salt-okunur (değiştirilmedi) |
| `phase02_metadata.json` | `7d9719b1213bf321...` | Salt-okunur (değiştirilmedi) |

- **Ayrım ve Kullanıcı Kapsamı:** `1.877` aktif kullanıcı (`K1: min_interactions >= 5`), `74.239` `outer_train` etkileşimi (`seed_u = 42 + original_userID`, küresel RNG yok), `18.562` `outer_test` etkileşimi (`16.127` warm + `2.435` cold-start), `15.304` dış eğitim sanatçısı (`I_train`), **`1.875` birincil değerlendirme kullanıcısı (`U_eval`)**.
- **Aşama 2'den Devralınan Kullanıcı Dışlamaları:**
  - `15` ham kullanıcı (`1.892 → 1.877`): K1 gereği `< 5` sanatçı etkileşimine sahip olduğu için Aşama 2'de filtrelendi.
  - `2` aktif kullanıcı (`1.877 → 1.875`, `original_userID = 745` ve `1847`): dış test etkileşimlerinin tamamı cold-start olduğu (`0` warm test sanatçısı) için K2 gereği birincil warm değerlendirme kümesinden (`U_eval`) Aşama 2'de çıkarıldı; ikincil filtresiz test analizinde (`U_active = 1.877`) ayrıca raporlanmaktadır. Sonuçları iyileştirmek amacıyla hiçbir kullanıcı çıkarılmamıştır.

### 2.2 Popülerlik Sıralaması ve Eşitlik Bozma Formülü (Onaylı Karar K4)

Dış eğitim sanatçı sözlüğündeki ($I_{\text{train}}$, $|I_{\text{train}}| = 15.304$) her sanatçı $i$ için popülerlik **yalnızca `outer_train_interactions.csv`** etkileşimlerinden hesaplanır (doğrulama `val` ve dış test `outer_test` kesinlikle kullanılmaz):

1. **Birincil Ölçüt (Azalan):**
   $$\text{unique\_listeners\_train}(i) = \bigl|\{u \in U_{\text{active}} : (u, i) \in \text{OuterTrain}\}\bigr|$$
2. **Birinci Eşitlik Bozucu — Tie-Breaker 1 (Azalan):**
   $$S_{\log1p}(i) = \sum_{u : (u, i) \in \text{OuterTrain}} \ln\bigl(1 + \text{weight}^{\text{train}}_{u, i}\bigr)$$
3. **İkinci Eşitlik Bozucu — Tie-Breaker 2 (Artan):** `artist_idx` (artan `original_artistID`).

*Uygulama Kararı:* `artist_id_mapping_outer_train.csv` içindeki `train_sum_log1p_weight` sütunu Aşama 2'de 6 ondalık basamağa yuvarlanarak kaydedildiğinden, `src/popularity.py` hem `unique_listeners_train` hem de $S_{\log1p}(i)$ değerlerini doğrudan `outer_train_interactions.csv` üzerinden tam `float64` hassasiyetle (`["artist_idx", "user_idx"]` deterministik sıralama sonrası) hesaplar ve ardından `artist_id_mapping_outer_train.csv` ile birebir tutarlılık doğrulaması yapar.

### 2.3 Kullanıcı Bazlı Top-10 Öneri Üretimi

Küresel popülerlik listesi $G = (i_1, i_2, \dots, i_{15304})$ tüm kullanıcılar için ortaktır; ancak her değerlendirme kullanıcısı $u \in U_{\text{eval}}$ için öneri listesi bireysel olarak üretilir:

$$\text{Top10}_u = \text{first}_{10}\bigl([i \in G : i \notin \text{Train}_u]\bigr) \subset C_u = I_{\text{train}} \setminus \text{Train}_u$$

Böylece kullanıcının dış eğitim geçmişinde zaten dinlediği sanatçılar ($\text{Train}_u$) kesinlikle önerilmez ve tüm adaylar sonraki Aşama 4–5 modelleriyle birebir aynı $C_u$ aday havuzundan seçilir.

### 2.4 Değerlendirme Metrikleri ve `< 10` Warm Test Öğesi Yönetimi

Her birincil değerlendirme kullanıcısı $u \in U_{\text{eval}}$ ($|U_{\text{eval}}| = 1.875$) için warm test ilgililik kümesi $T_u^{\text{warm}} = \{i \in \text{OuterTest}_u : i \in I_{\text{train}}\}$ ($|T_u^{\text{warm}}| \ge 1$) ve ikili ilgililik $\text{rel}(i_r) = \mathbb{I}[i_r \in T_u^{\text{warm}}]$ olmak üzere:

$$\text{Precision@10}(u) = \frac{|\text{Top10}_u \cap T_u^{\text{warm}}|}{10}, \qquad \text{Recall@10}(u) = \frac{|\text{Top10}_u \cap T_u^{\text{warm}}|}{|T_u^{\text{warm}}|}$$

$$\text{DCG@10}(u) = \sum_{r=1}^{10} \frac{\text{rel}(i_r)}{\log_2(r + 1)}, \qquad \text{IDCG@10}(u) = \sum_{r=1}^{\min(10,\ |T_u^{\text{warm}}|)} \frac{1}{\log_2(r + 1)}, \qquad \text{NDCG@10}(u) = \frac{\text{DCG@10}(u)}{\text{IDCG@10}(u)}$$

- Tüm küresel metrikler `1.875` kullanıcı üzerinde eşit ağırlıklı **makro-ortalama** olarak hesaplanır.
- `1.097` kullanıcının (`%58,51`) 10'dan az warm test sanatçısı bulunduğundan, `Precision@10` paydası standart tanıma uygun biçimde sabit `10` tutulur ve ulaşılabilir teorik tavan $\frac{1}{1875}\sum_{u} \frac{\min(10, |T_u^{\text{warm}}|)}{10} = \mathbf{0.860107}$ birlikte raporlanır. `Recall@10` ve `NDCG@10` paydaları sırasıyla $|T_u^{\text{warm}}|$ ve $\min(10, |T_u^{\text{warm}}|)$ olduğundan `[0, 1]` aralığında yansızdır.

---

## 3. Dış Eğitim Popülerlik Sıralaması Bulguları (K4)

### 3.1 Eşitlik Yapısı (Tie Structure — `I_train = 15.304`)

| Gösterge | Gözlenen Değer (Colab) |
| :--- | ---: |
| Sıralanan Toplam Sanatçı (`I_train`) | **15.304** |
| Farklı Dinleyici Sayısı Düzeyi | 167 |
| `unique_listeners_train` Değeri Eşit Olan Sanatçılar *(Tie-Breaker 1 etkin)* | 15.234 |
| Hem Dinleyici Hem `sum(log1p)` Eşit Olanlar *(Tie-Breaker 2 `artist_idx` etkin)* | 8.831 |
| En Yüksek / Medyan / En Düşük Dinleyici Sayısı | `479` / `1.0` / `1` |

### 3.2 Dış Eğitim Setindeki En Popüler 20 Sanatçı (`outer_train` ONLY)

| Sıra | `artist_idx` | `original_artistID` | Sanatçı Adı | Benzersiz Dinleyici (`outer_train`) | `sum(log1p(weight))` | Ham `weight` Toplamı *(sıralamada kullanılmaz)* |
| ---: | :---: | :---: | :--- | ---: | ---: | ---: |
| 1 | `82` | `89` | Lady Gaga | **479** | 3079.2705 | 969.441 |
| 2 | `269` | `289` | Britney Spears | **431** | 2949.9494 | 1.797.107 |
| 3 | `210` | `227` | The Beatles | **396** | 2453.3997 | 551.029 |
| 4 | `268` | `288` | Rihanna | **389** | 2449.9962 | 822.323 |
| 5 | `280` | `300` | Katy Perry | **378** | 2313.0663 | 428.171 |
| 6 | `60` | `67` | Madonna | **347** | 2183.5047 | 725.154 |
| 7 | `313` | `333` | Avril Lavigne | **334** | 1975.7622 | 416.705 |
| 8 | `272` | `292` | Christina Aguilera | **331** | 2185.8361 | 901.561 |
| 9 | `173` | `190` | Muse | **328** | 1905.6893 | 403.697 |
| 10 | `475` | `498` | Paramore | **320** | 1973.1643 | 796.366 |
| 11 | `139` | `154` | Radiohead | **311** | 1882.3767 | 294.887 |
| 12 | `275` | `295` | Beyoncé | **305** | 1789.4800 | 386.771 |
| 13 | `443` | `466` | Ke\$ha | **286** | 1725.5220 | 313.576 |
| 14 | `58` | `65` | Coldplay | **279** | 1588.9681 | 177.452 |
| 15 | `286` | `306` | Black Eyed Peas | **254** | 1350.8749 | 160.883 |
| 16 | `667` | `701` | Shakira | **253** | 1499.0964 | 614.895 |
| 17 | `48` | `55` | Kylie Minogue | **248** | 1545.3936 | 406.997 |
| 18 | `282` | `302` | P!nk | **244** | 1372.9791 | 174.512 |
| 19 | `212` | `229` | The Killers | **240** | 1403.5688 | 159.912 |
| 20 | `438` | `461` | Miley Cyrus | **226** | 1353.8808 | 397.761 |

> **K4 Ölçütü Gözlemi:** Britney Spears (`1.797.107` ham dinleme), Lady Gaga'nın (`969.441` ham dinleme) yaklaşık `1,85` katı toplam dinlenme sayısına sahip olmasına karşın; Lady Gaga'yı dış eğitimde `479` farklı kullanıcı dinlerken Britney Spears'ı `431` kullanıcı dinlemiştir. Benzer şekilde Christina Aguilera (`901.561` ham dinleme, `331` dinleyici) Avril Lavigne'in (`416.705` ham dinleme, `334` dinleyici) gerisinde kalmıştır. Bu tablo, K4'te `unique_listeners_train` ölçütünün seçilmesinin az sayıda yoğun dinleyicinin (superfan) küresel sıralamayı çarpıtmasını nasıl önlediğini somut olarak göstermektedir.

---

## 4. Birincil Warm-Start Değerlendirme Sonuçları (`U_eval = 1.875`)

### 4.1 Ana Performans Tablosu (Birincil Kıyaslama Ölçütleri)

| Değerlendirme Ölçütü / Gösterge | Gözlenen Değer (Colab — Warm-Start) |
| :--- | :--- |
| Birincil Değerlendirme Kullanıcı Sayısı (`U_eval`) | **1.875** *(2 sıfır-warm kullanıcı `745, 1847` Aşama 2'den devralınarak hariç)* |
| **Precision@10 (Makro-Ortalama)** | **`0.069173`** *(teorik warm tavanın **%8,04**'ü)* |
| **Recall@10 (Makro-Ortalama)** | **`0.075586`** |
| **NDCG@10 (Makro-Ortalama)** | **`0.081573`** |
| Hit Rate@10 (En Az 1 Warm İsabet Alan Kullanıcı Oranı) | `0.390933` (**733** / `1.875` = **%39,09**) |
| 0 İsabet Alan Kullanıcı Sayısı | **1.142** (**%60,91**) |
| Kullanıcı Başına Ortalama / Maksimum İsabet (Top-10) | `0.691733` / `5` |
| Kullanıcı Başına Ortalama / Medyan Uygun Warm Test Sanatçısı | `8.6011` / `9.0` (Min `1` – Maks `10`) |
| `< 10` vs `= 10` Warm Test Öğesine Sahip Kullanıcı | `1.097` (`< 10`) · `778` (`= 10`) |
| Teorik Maksimum Warm `Precision@10` | **`0.860107`** |
| Öneri Listesi Uzunluğu (Min / Maks) & Toplam Öneri | `10` / `10` · `18.750` öneri |
| Önerilen Benzersiz Sanatçı / Katalog Kapsamı | **`26`** / `15.304` (**%0,1699**) |

### 4.2 Kullanıcı Bazlı Metrik Dağılımı (`U_eval = 1.875`)

| Metrik | Ortalama | Standart Sapma | Medyan (p50) | 75. Yüzdelik (p75) | Maksimum |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Precision@10** | `0.069173` | `0.105826` | `0.000000` | `0.100000` | `0.500000` |
| **Recall@10** | `0.075586` | `0.116107` | `0.000000` | `0.111111` | `1.000000` |
| **NDCG@10** | `0.081573` | `0.132242` | `0.000000` | `0.117523` | `0.877215` |

---

## 5. Ayrı Cold-Start Raporlaması ve İkincil Filtresiz Test Seti Analizi (K2)

Onaylı **K2** kararı gereği cold-start test sanatçıları sessizce atılmamış ve birincil warm-start metriklerine gizlice dahil edilmemiştir.

### 5.1 Dış Test Seti Cold-Start İstatistikleri (Aşama 2 ile %100 Uyumlu)

| Cold-Start Göstergesi | Değer |
| :--- | ---: |
| Toplam Dış Test Etkileşimi (`outer_test`) | 18.562 |
| Warm-Start Test Etkileşimi (`artist_idx >= 0`) | 16.127 (**%86,88**) |
| **Cold-Start Test Etkileşimi (`artist_idx == -1`)** | **2.435 (%13,12)** |
| Benzersiz Dış Test Sanatçısı (Warm / Cold-Start) | 6.459 (4.146 / **2.313** = **%35,81** cold) |
| En Az 1 Cold-Start Test Sanatçısına Sahip Aktif Kullanıcı | 1.076 |
| 0 Warm Test Sanatçısı Nedeniyle `U_eval` Dışında Kalan Kullanıcı | **2** (`original_userID`: `745`, `1847`) |

### 5.2 Birincil Warm-Start vs. İkincil Filtresiz Test Seti (Cold-Start Dahil) Karşılaştırması

> **K2 Ayrım Notu:** Aşağıdaki tabloda ilk satır projenin **birincil kıyaslama ölçütüdür**. İkinci ve üçüncü satırlar, birebir aynı `I_train`-kısıtlı Top-10 önerilerinin cold-start sanatçıları da içeren orijinal (ham) test seti ($T_u^{\text{all}}$) üzerindeki **ikincil betimsel duyarlılığını** göstermektedir.

| Değerlendirme Kapsamı | Kullanıcı | Ort. İlgili Öğe | Teorik Maks P@10 | Precision@10 | Recall@10 | NDCG@10 | Hit Rate@10 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **BİRİNCİL — Warm-Start Test (`U_eval`)** | **1.875** | `8.6011` | `0.860107` | **`0.069173`** | **`0.075586`** | **`0.081573`** | `0.390933` |
| *İKİNCİL (Betimsel K2) — Filtresiz Test, Cold-Start Dahil (`U_eval`)* | 1.875 | `9.8933` | `0.989333` | `0.069173` | `0.070477` | `0.078092` | `0.390933` |
| *İKİNCİL (Betimsel K2) — Filtresiz Test, Cold-Start Dahil (`U_active`)* | 1.877 | `9.8892` | `0.988918` | `0.069100` | `0.070402` | `0.078009` | `0.390517` |

---

## 6. C3 Arkadaş Sayısı Alt-Grubu Taban Çizgisi (Betimsel Referans)

Popülerlik taban çizgisi hiçbir sosyal ağ bilgisini kullanmamaktadır; ancak Aşama 6'da üç yöntemin aynı C3 alt-grupları üzerinde adil biçimde karşılaştırılabilmesi amacıyla birincil warm-start metriklerinin C3 dağılımı aşağıda belgelenmiştir:

| C3 Alt-Grubu | Kullanıcı | Pay | Ort. Warm Öğe | Teorik Maks P@10 | Precision@10 | Recall@10 | NDCG@10 | Hit Rate@10 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1–3 arkadaş (`g_max > 0`) | 593 | %31,63 | 8.3086 | 0.8309 | **0.033390** | **0.037031** | **0.037866** | %23,10 |
| 4–15 arkadaş (`g_max > 0`) | 777 | %41,44 | 8.5418 | 0.8542 | **0.056371** | **0.062695** | **0.067304** | %35,14 |
| 16 ve üzeri arkadaş (`g_max > 0`) | 503 | %26,83 | 9.0318 | 0.9032 | **0.131412** | **0.141252** | **0.155465** | %64,21 |
| Kullanılabilir sosyal sinyali olmayanlar | 2 | %0,11 | 10.0000 | 1.0000 | **0.000000** | **0.000000** | **0.000000** | %0,00 |

---

## 7. Gözlenen Bulgular ile Akademik Yorumların Açık Ayrımı

Yüksek lisans ders sunumu ve bilimsel değerlendirme açısından, deneyden **doğrudan ölçülen olgular** ile bunlara ilişkin **yorum ve çıkarımlar** aşağıda bilinçli olarak ayrılmıştır.

### 7.1 Doğrudan Gözlenen Deneysel Bulgular (Observed Results)

1. **Ortalama İsabet Düzeyi:** Popülerlik taban çizgisi, `1.875` birincil değerlendirme kullanıcısında ortalama `Precision@10 = 0.069173` (10 öneride ortalama `0,69` isabet), `Recall@10 = 0.075586` ve `NDCG@10 = 0.081573` üretmiştir.
2. **Sıfır-İsabet Çoğunluğu ve Katalog Yoğunlaşması:** Kullanıcıların **%60,91**'i (`1.142 / 1.875`) Top-10 önerilerinde hiç isabet alamamıştır (medyan `0,000000`). Toplam `18.750` öneri yuvasının tamamı `15.304` sanatçılık eğitim sözlüğünden yalnızca **`26` farklı sanatçı** (%0,1699 kapsam) tarafından doldurulmuştur.
3. **Cold-Start Duyarlılığı:** Cold-start sanatçıların dahil edildiği ikincil filtresiz değerlendirmede `U_eval` için `Precision@10` değişmeden (`0.069173`) kalırken, ulaşılamaz cold-start test sanatçıları paydaları büyüttüğü için `Recall@10` `0.075586 → 0.070477` (`-0.005109`) ve `NDCG@10` `0.081573 → 0.078092` (`-0.003481`) gerilemiştir.
4. **Sosyal Bilgi Kullanmadan C3 Alt-Grup Farklılaşması:** Popülerlik modeli arkadaşlık grafını hiç kullanmadığı hâlde, `16+ arkadaş` grubu (`NDCG@10 = 0.155465`, Hit Rate `%64,21`) ile `1–3 arkadaş` grubu (`NDCG@10 = 0.037866`, Hit Rate `%23,10`) arasında **4,11 katlık** bir `NDCG@10` farkı gözlenmiştir; `16+ arkadaş` grubunun ortalama warm test öğesi de (`9.0318`) `1–3 arkadaş` grubundan (`8.3086`) daha yüksektir.

### 7.2 Akademik Yorumlar ve Sonraki Aşamalar İçin Çıkarımlar (Interpretations)

1. **Taban Çizgisinin Anlamı (Neden `~%6,9` Precision / `~%8,2` NDCG?):** Last.fm HetRec 2011 veri setinde `15.304` eğitim sanatçısı bulunmakta ve kullanıcı profilleri ağırlıklı olarak niş/uzun kuyruk müzik türlerini de içermektedir. Kişiselleştirme yapmayan bir popülerlik modeli, her kullanıcıya aynı ana akım pop/rock zirvesini (Lady Gaga, Britney Spears, The Beatles, Rihanna vb.) önerdiği için ana akım dinleyicilerde kısmi başarı sağlarken, niş müzik zevkine sahip kullanıcıların %60,9'unda tek bir isabet dahi üretememektedir. Bu sonuç, kişiselleştirilmiş Matrix Factorization (`TruncatedSVD` — Aşama 4) için sağlam, temiz ve kolay yorumlanabilir bir **alt referans eşiği (lower-bound benchmark)** oluşturmaktadır.
2. **Aşama 6 İçin Kritik Karıştırıcı (Confounding) Farkındalığı:** `16+ arkadaş` grubunda sosyal bilgi hiç kullanılmadığı hâlde popülerlik başarısının 4 kat yüksek çıkması, bu veri setinde sosyal olarak daha bağlantılı kullanıcıların aynı zamanda daha ana akım (mainstream) sanatçıları dinleme eğiliminde olabileceğine işaret eden **betimsel bir hipotez** sunmaktadır *(nedensel bir kanıt değildir)*. Bu taban çizgisini Aşama 3'te C3 alt-gruplarına göre kayıt altına almak, Aşama 6'da Sosyal MF'nin (Yöntem 3) `16+ arkadaş` grubundaki yüksek mutlak skorunu tek başına "sosyal modelin başarısı" sanma hatasını önleyecek; her alt-gruptaki gerçek kazancın mutlaka `Yöntem 3 − Yöntem 2` (ve `Yöntem 3 − Yöntem 1`) farkıyla değerlendirilmesini sağlayacaktır.
3. **Teorik Tavan Bağlamı:** Warm `Precision@10` için ulaşılabilir üst sınır `0.860107` olduğundan, popülerlik taban çizgisi ulaşılabilir hassasiyet kapasitesinin yalnızca **%8,04**'ünü yakalayabilmiştir; kişiselleştirme ve sosyal bilgi için geniş bir iyileştirme alanı bulunmaktadır.

---

## 8. Zorunlu Veri Sızıntısı ve Tutarlılık Kontrolleri (10/10 PASSED)

| # | Doğrulama Maddesi | Sonuç | Kanıt / Ayrıntı |
| ---: | :--- | :---: | :--- |
| 1 | Popülerlik sayıları ve eşitlik-bozma toplamları yalnızca `outer_train` verisinden hesaplandı | **PASSED** | Toplam dinleyici toplamı = `74.239` = `len(outer_train)` |
| 2 | Hiçbir doğrulama (`val`) veya test (`outer_test`) etkileşimi popülerlik hesabına girmedi | **PASSED** | `compute_popularity_ranking` yalnızca `outer_train_df` kabul eder |
| 3 | Hedef kullanıcının dış eğitim geçmişindeki (`Train_u`) hiçbir sanatçı önerilmedi | **PASSED** | İhlal sayısı = `0` (`1.875` kullanıcı) |
| 4 | Önerilen tüm sanatçılar dış eğitim sanatçı sözlüğü (`I_train`) içindedir | **PASSED** | Sözlük dışı öneri = `0` (`|I_train| = 15.304`) |
| 5 | Öneriler ve metrikler tekrarlanan çalıştırmalarda %100 deterministiktir | **PASSED** | İki bağımsız çalıştırma birebir özdeş + Colab/Windows 0 sıra farkı |
| 6 | Değerlendirme kullanıcıları (`1.875`) ve dış ayrım Aşama 2 çıktılarıyla birebir örtüşmektedir | **PASSED** | `74.239` train / `18.562` test / `1.875` `U_eval` doğrulandı |
| 7 | Her kullanıcıya en fazla 10 (gerçek veride tam 10) benzersiz uygun sanatçı önerildi | **PASSED** | Uzunluk/tekrar ihlali = `0` / `0` |
| 8 | Birincil metrikler yalnızca warm-start test ilgililiği (`is_warm_item == True`) ile hesaplandı | **PASSED** | `16.127` warm test etkileşimi (`artist_idx >= 0`) |
| 9 | Cold-start test etkileşimleri ayrı raporlandı ve birincil metriklere gizlice katılmadı | **PASSED** | `2.435` cold-start etkileşimi (`%13,12`) ayrı K2 tablosunda sunuldu |
| 10 | Hiçbir Aşama 2 kaynak dosyası, ayrım dosyası veya geçmiş rapor değiştirilmedi | **PASSED** | Drive `phase_02_artifacts` 7/7 SHA-256 değişmedi + `git diff` temiz |

---

## 9. Google Colab'da Çalıştırılan Otomatik Test Sonuçları (`pytest`)

- **Durum:** **`PASSED`** (`32/32` başarılı, `0` başarısız, süre: **`30.75s`**)
- **Dağılım:** `8` Aşama 1 testi (`test_dataset_inspection.py`) + `14` Aşama 2 testi (`test_preprocessing.py`) + **`10` yeni Aşama 3 testi (`test_popularity.py`)**
- **Komut ve Ortam:** `python3 -m pytest -v (Google Colab CPU, PHASE02_ARTIFACTS_DIR=Drive phase_02_artifacts)` (`Python 3.13.18`, `pytest 8.4.2`)

| # | Çalıştırılan Test Fonksiyonu | Google Colab Sonucu |
| ---: | :--- | :---: |
| 1 | `tests/test_dataset_inspection.py::test_raw_files_exist_and_unmodified` | **PASSED** |
| 2 | `tests/test_dataset_inspection.py::test_raw_table_row_counts_match_official_readme` | **PASSED** |
| 3 | `tests/test_dataset_inspection.py::test_core_user_artist_and_play_count_metrics` | **PASSED** |
| 4 | `tests/test_dataset_inspection.py::test_missing_values_and_duplicates_audit` | **PASSED** |
| 5 | `tests/test_dataset_inspection.py::test_friendship_graph_is_strictly_bidirectional` | **PASSED** |
| 6 | `tests/test_dataset_inspection.py::test_cross_file_id_consistency` | **PASSED** |
| 7 | `tests/test_dataset_inspection.py::test_social_homophily_signal_is_positive` | **PASSED** |
| 8 | `tests/test_dataset_inspection.py::test_generated_outputs_exist_and_are_consistent` | **PASSED** |
| 9 | `tests/test_popularity.py::test_unique_listener_count_primary_ranking` | **PASSED** |
| 10 | `tests/test_popularity.py::test_log1p_play_count_first_tie_breaker` | **PASSED** |
| 11 | `tests/test_popularity.py::test_ascending_artist_idx_final_tie_breaker` | **PASSED** |
| 12 | `tests/test_popularity.py::test_training_only_popularity_and_leakage_prevention` | **PASSED** |
| 13 | `tests/test_popularity.py::test_exclusion_of_user_training_artists` | **PASSED** |
| 14 | `tests/test_popularity.py::test_candidate_vocabulary_restriction` | **PASSED** |
| 15 | `tests/test_popularity.py::test_deterministic_recommendation_output` | **PASSED** |
| 16 | `tests/test_popularity.py::test_precision_recall_ndcg_correctness_and_edge_cases` | **PASSED** |
| 17 | `tests/test_popularity.py::test_handling_users_with_fewer_than_10_warm_test_artists` | **PASSED** |
| 18 | `tests/test_popularity.py::test_consistency_of_eval_users_and_split_with_phase02` | **PASSED** |
| 19 | `tests/test_preprocessing.py::test_k1_user_filtering_matches_phase01_findings` | **PASSED** |
| 20 | `tests/test_preprocessing.py::test_no_outer_train_test_overlap` | **PASSED** |
| 21 | `tests/test_preprocessing.py::test_no_val_outer_test_overlap_and_subtrain_val_disjoint` | **PASSED** |
| 22 | `tests/test_preprocessing.py::test_no_outer_test_or_val_leakage_in_training_vocabularies` | **PASSED** |
| 23 | `tests/test_preprocessing.py::test_no_duplicate_interactions_after_preprocessing` | **PASSED** |
| 24 | `tests/test_preprocessing.py::test_user_and_artist_index_mappings_exact` | **PASSED** |
| 25 | `tests/test_preprocessing.py::test_sparse_matrix_dimensions_and_log1p_values` | **PASSED** |
| 26 | `tests/test_preprocessing.py::test_friendship_matrix_symmetry_and_no_self_loops` | **PASSED** |
| 27 | `tests/test_preprocessing.py::test_friendship_row_normalization_for_users_with_friends` | **PASSED** |
| 28 | `tests/test_preprocessing.py::test_zero_rows_for_users_without_usable_friends_real_and_synthetic` | **PASSED** |
| 29 | `tests/test_preprocessing.py::test_split_reproducibility_and_row_order_invariance` | **PASSED** |
| 30 | `tests/test_preprocessing.py::test_consistent_eval_users_and_candidate_policies` | **PASSED** |
| 31 | `tests/test_preprocessing.py::test_warm_and_cold_start_classification_exact` | **PASSED** |
| 32 | `tests/test_preprocessing.py::test_saved_artifacts_exist_and_reload_cleanly` | **PASSED** |

---

## 10. Onaylı Plandan Sapmalar, Sınırlılıklar, Kaydedilen Çıktılar ve Durdurma Sınırı

### Onaylı Aşama 2 Planından (v2.0) Sapmalar
- **Sapma Yok (`0` sapma):** Popülerlik ölçütü (K4), deterministik 3 kademeli eşitlik bozma, kullanıcı eğitim geçmişi dışlaması, `I_train` sözlük kısıtı, warm-start birincil değerlendirme + ayrı cold-start / ikincil filtresiz raporlama (K2) ve C3 alt-grup referansı onaylı planla **%100 uyumludur**.

### Yöntem 1 Sınırlılıkları
1. **Kişiselleştirme Yokluğu ve Aşırı Popülerlik Yanlılığı:** Katalog kapsamı yalnızca `%0,1699` (`26 / 15.304` sanatçı) olup uzun kuyruk sanatçıları hiçbir kullanıcıya önerilememektedir.
2. **Yüksek Sıfır-İsabet Oranı:** Değerlendirme kullanıcılarının `%60,91`'i (`1.142` kullanıcı) ilk 10 öneride 0 isabet almaktadır.
3. **Cold-Start ve 50-Sanatçı Sınırı:** Dış test etkileşimlerinin `%13,12`'si eğitim sözlüğü dışındaki cold-start sanatçılardır; `1.097` kullanıcı `< 10` warm test öğesine sahiptir ve veri seti zaman damgası içermemektedir.

### Google Drive'a Kaydedilen Aşama 3 Çıktıları (`phase_03_popularity/`, Git Dışı)
- `popularity_global_ranking.csv` (`15.304` sanatçı — K4 sıralaması)
- `popularity_top10_recommendations.csv` (`18.750` satır — `1.875` kullanıcı × Top-10)
- `popularity_per_user_metrics.csv` (`1.875` kullanıcı bazlı `P@10`, `R@10`, `NDCG@10` ve C3 bilgisi)
- `popularity_c3_subgroup_metrics.csv` (`4` C3 alt-grubu özet tablosu)
- `phase03_metrics_summary.json` (tüm metrikler ve doğrulama kontrolleri)

### Durdurma Sınırı
Proje protokolü uyarınca çalışma **Aşama 3 sonunda durdurulmuştur**. **Aşama 4 (Matrix Factorization — `TruncatedSVD`)** ve **Aşama 5 (Socially Enhanced Matrix Factorization)**, GitHub çıktılarının ChatGPT tarafından incelenmesi ve açık kullanıcı onayı verilmeden başlatılmayacaktır.
