# Aşama 4 Uygulama Raporu: Matrix Factorization (`TruncatedSVD`) Öneri Sistemi (Yöntem 2)

**Proje:** Socially Enhanced Music Recommendation Using Matrix Factorization  
**Kurum / Program:** Gazi Üniversitesi — Bilgisayar Mühendisliği Yüksek Lisans Programı  
**Ders:** Sosyal Ağ Analizi ve Güvenliği  
**Veri Seti:** Yalnızca Last.fm HetRec 2011 *(Aşama 2 kalıcı çıktıları salt-okunur tüketilerek)*  
**Aşama:** Faz 4 — Matrix Factorization Recommender (`sklearn.decomposition.TruncatedSVD`, Yöntem 2)  
**Durum:** Uygulandı ve Google Colab'da Doğrulandı (`45/45` Test PASSED — Aşama 5 Başlatılmadı, İnceleme Bekleniyor)  
**Rapor Tarihi:** 2026-12-06 16:05 UTC  
**Colab Yürütme Zaman Damgası:** `2026-12-06T15:50:24.769091+00:00`  
**GitHub Repository:** https://github.com/yilmazyavuzselim/Socially-Enhanced-Music-Recommendation  
**Çalıştırılmış Google Colab Defteri (Doğrudan Drive Bağlantısı):** https://colab.research.google.com/drive/1dNiHQUe1d4ie3mi3Hj93d3g7GIAXaK7V  
**Çalıştırılmış Google Colab Defteri (GitHub Üzerinden Colab):** https://colab.research.google.com/github/yilmazyavuzselim/Socially-Enhanced-Music-Recommendation/blob/main/notebooks/Phase_04_Matrix_Factorization.ipynb  
**Yerel / GitHub Notebook Yolu:** [`notebooks/Phase_04_Matrix_Factorization.ipynb`](../../notebooks/Phase_04_Matrix_Factorization.ipynb)  
**Google Drive Aşama 4 Çıktı Klasörü:** [`phase_04_matrix_factorization`](https://drive.google.com/drive/folders/18H7JrSZRG40r6oQarq2RwKuyZhzdAp6h)  
**Google Drive Aşama 5 Yeniden Kullanılabilir Model Klasörü:** [`phase_04_matrix_factorization/model`](https://drive.google.com/drive/folders/1edRBrkaDOB7ts91i2bd-hx1Dbb_hTKkN)  
**Onaylı Teknik Plan Referansı:** [`Phase_02_Technical_Plan.md`](../phase_02_preprocessing/Phase_02_Technical_Plan.md) (v2.0)  
**Birincil Model / QA Ajanı:** Gemini 4 Carbon (High Reasoning / Yüksek Akıl Yürütme) | Research/QA Engineer — Read-Only

> **Kesin Aşama 4 Kapsam ve Metodolojik Konumlandırma:** Bu aşama, projenin üç öneri yaklaşımından ikincisi olan **Yöntem 2 — Matrix Factorization (`TruncatedSVD`)** modelini uygular ve değerlendirir. Bu model bilinçli olarak **yalın, açıklanabilir ve deterministik bir doğrusal SVD taban çizgisidir**; ağırlıklı örtük geri bildirim (implicit ALS / WRMF), ikili sıralama (BPR) veya son teknoloji (state-of-the-art) derin bir önerici **değildir**. Sosyal arkadaşlık bilgisi bu aşamada kesinlikle kullanılmamıştır; eğitilen `k* = 16` modeli Aşama 5'te yeniden eğitilmeden doğrudan sosyal skor birleştirmesinde kullanılmak üzere Google Drive'a kaydedilmiştir. **Aşama 5 başlatılmamıştır.**

---

## 1. Yönetici Özeti ve Google Colab Yürütme Ortamı

Aşama 4 kapsamında `scikit-learn` `TruncatedSVD` tabanlı matris ayrıştırma modülü (`src/matrix_factorization.py`), Aşama 5 için yeniden kullanılabilir `TrainedTruncatedSVDModel` skorlama API'si, CLI çalıştırıcısı (`scripts/run_phase04_matrix_factorization.py`), 13 kapsamlı birim/entegrasyon testi (`tests/test_matrix_factorization.py`) ve Google Colab defteri (`notebooks/Phase_04_Matrix_Factorization.ipynb`) geliştirilmiştir.

Defter, **Google Colab CPU** ortamında mevcut Google Drive `phase_02_artifacts/` klasörü salt-okunur okunarak baştan sona çalıştırılmış (`7/7` kod hücresi, `execution_count = 1..7`, `0` hata, toplam boru hattı süresi `34.48s`), tüm çıktı tabloları ve kalıcı model dosyaları Drive `phase_04_matrix_factorization/` klasörüne kaydedilmiş ve Aşama 1–4 birleşik test paketi (**`45/45 pytest PASSED`**) doğrudan Colab üzerinde doğrulanmıştır.

### Temel Bulgular Özeti (`k* = 16`, `U_eval = 1.875` Birincil Warm-Start Değerlendirme)

- **İç Doğrulama `k` Seçimi (K3):** `k ∈ {16, 32, 50, 64, 100}` adayları yalnızca `subtrain` (`59.391` etkileşim) üzerinde eğitilip `val` (`1.872` warm kullanıcı) üzerinde değerlendirilmiş; en yüksek doğrulama **`NDCG@10 = 0.153615`** değeriyle **`k* = 16`** seçilmiştir (`outer_test` hiç erişilmemiştir).
- **Precision@10:** **`0.163787`** *(Aşama 3 Popülerlik `0.069173`'e göre **`+0.094613` / `+136.78%`**; teorik warm tavan `0.860107`'nin **%19,04**'si)*
- **Recall@10:** **`0.180869`** *(Popülerlik `0.075586`'ya göre **`+0.105284` / `+139.29%`**)*
- **NDCG@10:** **`0.210075`** *(Popülerlik `0.081573`'e göre **`+0.128502` / `+157.53%`**)*
- **Hit Rate@10:** **`0.735467`** (`1.379 / 1.875` = **%73,55** kullanıcıda en az 1 isabet; Popülerlik `%39,09`'a göre **`+88.13%`**)
- **Katalog Kapsamı:** Önerilen benzersiz sanatçı sayısı `26`'dan **`264` sanatçıya (`%1,7250`, `+915,38%`)** yükselmiştir.

### Google Colab Yürütme Ortamı ve Bellek Özeti

| Ortam / Kaynak Özelliği | Google Colab Gerçek Çalıştırma Değeri |
| :--- | :--- |
| `in_google_colab` | `True` |
| İşletim Sistemi / Çekirdek | `Linux-6.6.159+-x86_64-with-glibc2.39` |
| CPU / GPU Durumu | `2` CPU çekirdeği · `gpu_available = False` *(`scikit-learn` `TruncatedSVD` için GPU gerekmemektedir)* |
| Python / NumPy / SciPy / pandas | `3.13.18` / `2.4.6` / `1.16.3` / `2.2.3` |
| `scikit-learn` / `joblib` / `pytest` | `1.6.1` / `1.6.0` / `8.4.2` |
| Çalıştırılan Git Commit / Hücreler | `b862743` (`main`) · `7/7` kod hücresi (`execution_count = [1..7]`, `0` hata) |
| Toplam Aşama 4 Boru Hattı Süresi | `34.48` saniye (5 aday `k` doğrulaması + nihai `outer_train` refit + değerlendirme + model kaydı) |
| Bellek Yönetimi (Seyrek CSR & Parti Skorlama) | `outer_train` CSR: `877.32 KB` (`219.16 MB` yoğun matristen kaçınıldı) · Gizil faktörler: `2.0973 MB` · `256` kullanıcılık parti (batch) skor tamponu: `29.8906 MB` |
| Salt-Okunur Aşama 2 Girdi Klasörü | `/content/drive/MyDrive/Colab Notebooks/Socially_Enhanced_Music_Recommendation/phase_02_artifacts` ([Drive Klasörü](https://drive.google.com/drive/folders/1vmffBNIesyXf3_23QNH2wM0HveOHXFvl)) |
| Kalıcı Aşama 4 Çıktı & Model Klasörü | `/content/drive/MyDrive/Colab Notebooks/Socially_Enhanced_Music_Recommendation/phase_04_matrix_factorization` ([Drive Klasörü](https://drive.google.com/drive/folders/18H7JrSZRG40r6oQarq2RwKuyZhzdAp6h) · [Model Alt Klasörü](https://drive.google.com/drive/folders/1edRBrkaDOB7ts91i2bd-hx1Dbb_hTKkN)) |

---

## 2. Matrix Factorization, Gizil Faktörler ve `TruncatedSVD` Metodolojisi

### 2.1 Gizil Faktörlerin (Latent Factors) Erişilebilir Kavramsal Açıklaması

Popülerlik tabanlı önerici (Aşama 3) her kullanıcıya aynı ana akım listeyi sunarken, **Matrix Factorization (Matris Ayrıştırma)** kullanıcıların birlikte dinleme (co-listening) örüntülerinden hem kullanıcıları hem de sanatçıları ortak, düşük boyutlu bir **gizil zevk uzayına (latent taste space, boyut $k$)** yerleştirir.

Sezgisel olarak her gizil boyut; veri setinde açıkça etiketlenmemiş olsa bile "ana akım pop", "alternatif/indie rock", "elektronik / trip-hop / IDM" veya "metal" gibi birlikte dinlenen sanatçı kümelerini temsil eden bir eksen gibi davranır. Bir kullanıcı $u$'nun dinlediği sanatçılar belirli bir gizil eksende yüksek ağırlığa sahipse, kullanıcının daha önce hiç dinlemediği fakat aynı eksende yüksek ağırlık taşıyan diğer sanatçılar yüksek tahmin skoru alır. Örneğin Colab çıktılarında `user_idx = 1` (`original_userID = 3`) için modelin küresel pop yıldızları yerine *Björk, Massive Attack, Boards of Canada, Portishead, Crystal Castles, Air* ve *Aphex Twin* gibi tutarlı elektronik/trip-hop sanatçılarını (`50–150` dinleyicili niş küme) ilk 10'da önermesi bu gizil faktör mekanizmasının doğrudan bir sonucudur.

### 2.2 Matematiksel Formülasyon ve Skorlama Eşdeğerliği

Seyrek eğitim etkileşim matrisi $R \in \mathbb{R}^{|U_{\text{active}}| \times |I_{\text{train}}|}$ üzerinde sıfır olmayan her giriş $R_{u,i} = \ln(1 + \text{weight}_{u,i})$ olarak tanımlanır. `sklearn.decomposition.TruncatedSVD(n_components=k, algorithm="randomized", n_iter=5, random_state=42)` matrisi en büyük $k$ tekil değer üzerinden yaklaşıklar:

$$R \approx U_k \Sigma_k V_k^T$$

Burada:
- $P = U_k \Sigma_k = \text{svd.fit\_transform}(R) \in \mathbb{R}^{|U| \times k}$ kullanıcı gizil temsil matrisidir ($V_k$ sütunları ortonormal olduğundan matematiksel olarak $R V_k = U_k \Sigma_k$ özdeşliği sağlanır),
- $Q^T = V_k^T = \text{svd.components\_} \in \mathbb{R}^{k \times |I|}$ sanatçı gizil bileşen matrisidir ($V_k^T V_k = I_k$),
- Kullanıcı $u$ ve sanatçı $i$ için ham tahmin skoru:

$$\text{MFScore}(u, i) = P_{u, :} \cdot (Q^T)_{:, i} = \sum_{f=1}^{k} (U_{u, f} \sigma_f) V_{i, f}$$

Colab çalıştırmasında nihai model üzerinde bu matematiksel özdeşlikler sayısal olarak doğrulanmıştır:
- $\|\text{fit\_transform}(R) - R V_k\|_\infty = \mathbf{0.000e+00}$,
- $\|P Q^T - \text{svd.inverse\_transform}(P)\|_\infty = \mathbf{0.000e+00}$,
- $\|V_k^T V_k - I_k\|_\infty = \mathbf{1.110e-15}$.

### 2.3 Neden `TruncatedSVD` Seçildi ve Algoritmik Sınırlılıkları Nelerdir?

- **Seçim Gerekçesi:** (1) Seyrek `CSR` matrisler üzerinde yoğunlaştırma yapmadan `< 0,4` saniyede deterministik olarak çalışır, (2) karmaşık negatif örnekleme veya öğrenme oranı ayarları gerektirmez, (3) Aşama 5'te sosyal arkadaşlık sinyalinin sıralama aşamasındaki net katkısını izole etmek için temiz, doğrusal ve tamamen şeffaf bir işbirlikçi filtreleme referansı sağlar.
- **Açık Metodolojik Sınırlılıklar:** `TruncatedSVD`, örtük geri bildirim için özelleştirilmiş **ağırlıklı alternatif en küçük kareler (implicit ALS / WRMF)** veya **BPR** algoritması **değildir**. Gözlemlenmemiş tüm `(u, i)` çiftlerini (`%99,74`) gerçek `0,0` tercihi gibi ele alarak ağırlıksız kare Frobenius hatasını ($\|R - P Q^T\|_F^2$) minimize eder ve açık bir $L_2$ düzenlileştirme (regularization) terimi içermez; aşırı uyumu (overfitting) kontrol eden tek mekanizma gizil boyut $k$ kısıtıdır.

---

## 3. Veri Hazırlığı, `log1p` Doğrulaması ve Bellek Yönetimi

### 3.1 Tüketilen Aşama 2 Çıktıları (Salt-Okunur, 12/12 SHA-256 Korundu)

| Tüketilen Aşama 2 Dosyası | SHA-256 Öneki (Colab Drive) | Erişim / Bütünlük Durumu |
| :--- | :--- | :--- |
| `subtrain_matrix_log1p.npz` | `0dafe5f8adff1f04...` | Salt-okunur (değiştirilmedi) |
| `subtrain_interactions.csv` | `ac3070b80626bce5...` | Salt-okunur (değiştirilmedi) |
| `val_interactions.csv` | `9bde5364f5978a57...` | Salt-okunur (değiştirilmedi) |
| `artist_id_mapping_subtrain.csv` | `012b075cb972e48d...` | Salt-okunur (değiştirilmedi) |
| `user_id_mapping.csv` | `025cf7801d460939...` | Salt-okunur (değiştirilmedi) |
| `id_mappings.json` | `6423b8fa267d98d3...` | Salt-okunur (değiştirilmedi) |
| `phase02_metadata.json` | `7d9719b1213bf321...` | Salt-okunur (değiştirilmedi) |
| `outer_train_matrix_log1p.npz` | `b6a228864462ec7e...` | Salt-okunur (değiştirilmedi) |
| `outer_train_interactions.csv` | `4e15b7e07e290959...` | Salt-okunur (değiştirilmedi) |
| `outer_test_interactions.csv` | `b19c2b648a4ee300...` | Salt-okunur (değiştirilmedi) |
| `artist_id_mapping_outer_train.csv` | `082fe6ba104a93fe...` | Salt-okunur (değiştirilmedi) |
| `warm_cold_artists_outer_test.csv` | `a9c863fca2fbac7d...` | Salt-okunur (değiştirilmedi) |

- **`log1p(play_count)` Doğrulaması:** Hem `subtrain_matrix_log1p.npz` (`1877 × 13310`, `nnz = 59.391`, `%99,7623` seyreklik) hem de `outer_train_matrix_log1p.npz` (`1877 × 15304`, `nnz = 74.239`, `%99,7416` seyreklik) etkileşim CSV dosyalarından tam `np.log1p(weight)` ile yeniden inşa edilerek karşılaştırılmış ve maksimum mutlak fark her ikisinde de **`0.0`** olarak doğrulanmıştır.
- **Parti Bazlı (Batched) Skor Üretimi ve Sıralama:** Tam `1.877 × 15.304` `float64` matrisini tek seferde bellekte açmak `219,16 MB` gerektirir. Bunun yerine `iter_batched_raw_scores` fonksiyonu skorları `256` kullanıcılık partiler hâlinde (`29,89 MB` tepe tampon) üretir; her kullanıcının `outer_train` geçmişindeki sanatçıları $-\infty$ ile maskeler ve kalan `I_train` adaylarını azalan `MFScore(u, i)` ve eşitlikte artan `artist_idx` (`np.lexsort`) kuralıyla deterministik olarak sıralar.

---

## 4. İç Doğrulama ile Gizil Boyut Seçimi (`k ∈ {16, 32, 50, 64, 100}` — K3)

Onaylı **K3** protokolü gereği `load_phase02_validation_artifacts` fonksiyonu `outer_test_interactions.csv` dosyasını hiç açmaz (`outer_test_accessed = False`). Aday modeller yalnızca `subtrain` (`59.391` etkileşim, `I_subtrain = 13.310` sanatçı) üzerinde eğitilmiş ve iç doğrulama kümesindeki **`1.872` warm kullanıcı** (`in_val_eval == True`, `12.747` warm etkileşim = `%85,85`; tüm doğrulama öğeleri cold-start olan `5` kullanıcı `467, 745, 1499, 1882, 2095` ve `2.101` cold-start etkileşim `%14,15` ayrı belgelenmiştir) üzerinde değerlendirilmiştir.

Tüm adaylar $1 \le k < \min(1877, 13310) = 1877$ koşulunu sağladığından geçerlidir (`is_valid = True`; geçersiz $k \ge \min(\text{boyut})$ durumlarını sessizce atlamadan raporlayan açık kontrol de koda ve birim testlerine eklenmiştir):

| Aday `k` | Geçerli | `U_val` | Val `Precision@10` | Val `Recall@10` | Val `NDCG@10` *(Seçim Ölçütü)* | Val `Hit Rate@10` | Önerilen Sanatçı (`I_subtrain` %) | Açıklanan Varyans | Eğitim / Değerlendirme Süresi |
| :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **16 (SEÇİLDİ)** | `True` | 1.872 | **0.106464** | **0.147986** | **0.153615** | 0.608974 | 211 (%1,59) | %13,85 | 0.1671s / 2.7341s |
| 32 | `True` | 1.872 | 0.095620 | 0.134047 | 0.137074 | 0.603632 | 309 (%2,32) | %19,48 | 0.1409s / 2.6980s |
| 50 | `True` | 1.872 | 0.090919 | 0.128448 | 0.130926 | 0.576923 | 395 (%2,97) | %24,37 | 0.2253s / 3.3629s |
| 64 | `True` | 1.872 | 0.088141 | 0.125078 | 0.127649 | 0.568376 | 465 (%3,49) | %27,61 | 2.2436s / 4.3504s |
| 100 | `True` | 1.872 | 0.082585 | 0.117664 | 0.119241 | 0.543269 | 646 (%4,85) | %34,46 | 1.9362s / 2.7742s |

- **Seçilen Gizil Boyut:** **`k* = 16`** (`val NDCG@10 = 0.153615`, en yakın aday `k = 32` değerinin `+0.016541` üzerinde).

---

## 5. Nihai `outer_train` Modeli ve Birincil Değerlendirme Sonuçları (`U_eval = 1.875`)

Doğrulamada `k* = 16` seçildikten sonra `TruncatedSVD(n_components=16, random_state=42)` tam `outer_train_matrix_log1p` (`1.877 × 15.304`, `74.239` etkileşim) üzerinde bir kez yeniden eğitilmiştir (`user_factors`: `1877 × 16`, `item_components`: `16 × 15304`, açıklanan varyans toplamı `= 0.159350`, ilk 5 tekil değer `[404.9917, 266.7793, 182.3886, 172.449, 147.4478]`, 16. tekil değer `97.6657`).

### 5.1 Birincil Warm-Start Performans Tablosu (`U_eval = 1.875`, Ortak `src/evaluation.py`)

| Değerlendirme Ölçütü / Gösterge | Gözlenen Değer (Colab — Warm-Start, `k* = 16`) |
| :--- | :--- |
| Birincil Değerlendirme Kullanıcısı (`U_eval`) | **1.875** *(2 sıfır-warm kullanıcı `745, 1847` Aşama 2–3 ile aynı biçimde hariç)* |
| **Precision@10 (Makro-Ortalama)** | **`0.163787`** *(teorik warm tavan `0.860107`'nin **%19,04**'si)* |
| **Recall@10 (Makro-Ortalama)** | **`0.180869`** |
| **NDCG@10 (Makro-Ortalama)** | **`0.210075`** |
| **Hit Rate@10 (En Az 1 Warm İsabet Oranı)** | **`0.735467`** (**1.379** / `1.875` = **%73,55**) |
| 0 İsabet Alan Kullanıcı Sayısı | **496** (**%26,45** — Aşama 3'teki `%60,91`'den `%26,45`'e düştü) |
| Kullanıcı Başına Ortalama / Maksimum İsabet (Top-10) | `1.637867` / `7` |
| Kullanıcı Başına Ort. / Medyan Uygun Warm Test Öğesi | `8.6011` / `9.0` (`1.097` kullanıcı `< 10`, `778` kullanıcı `= 10`) |
| Önerilen Benzersiz Sanatçı / Katalog Kapsamı | **`264`** / `15.304` (**%1,7250** · `18.750` toplam öneri) |

### 5.2 Kullanıcı Bazlı Metrik Dağılımı (`U_eval = 1.875`)

| Metrik | Ortalama | Standart Sapma | Medyan (p50) | 75. Yüzdelik (p75) | Maksimum |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Precision@10** | `0.163787` | `0.148972` | `0.100000` | `0.300000` | `0.700000` |
| **Recall@10** | `0.180869` | `0.159601` | `0.142857` | `0.300000` | `1.000000` |
| **NDCG@10** | `0.210075` | `0.193194` | `0.169460` | `0.336274` | `0.793584` |

---

## 6. Aşama 3 Popülerlik Taban Çizgisi ile Karşılaştırma, C3 Alt-Grupları ve Cold-Start (K2)

### 6.1 Yöntem 2 (`TruncatedSVD`, `k=16`) vs. Yöntem 1 (Popülerlik) Ana Karşılaştırma

| Ölçüt (`U_eval = 1.875`, Warm-Start) | Aşama 3: Popülerlik (Yöntem 1) | Aşama 4: `TruncatedSVD` (`k=16`, Yöntem 2) | Mutlak Fark (`MF - Pop`) | Bağıl Değişim (`%`) |
| :--- | ---: | ---: | ---: | ---: |
| **Precision@10 (Warm, Makro)** | `0.069173` | **`0.163787`** | `+0.094613` | **`+136.78%`** |
| **Recall@10 (Warm, Makro)** | `0.075586` | **`0.180869`** | `+0.105284` | **`+139.29%`** |
| **NDCG@10 (Warm, Makro)** | `0.081573` | **`0.210075`** | `+0.128502` | **`+157.53%`** |
| **Hit Rate@10 (≥ 1 İsabet Oranı)** | `0.390933` | **`0.735467`** | `+0.344534` | **`+88.13%`** |
| **Önerilen Benzersiz Sanatçı Sayısı** | `26` | **`264`** | `+238` | **`+915.38%`** |
| **Katalog Kapsamı (`I_train` %)** | `0.1699` | **`1.7250`** | `+1.5551` | **`+915.30%`** |

### 6.2 C3 Arkadaş Sayısı Alt-Gruplarında Karşılaştırma (Warm-Start)

| C3 Alt-Grubu | Kullanıcı | Teorik Maks P@10 | Aşama 3 Pop `NDCG@10` | Aşama 4 MF `P@10` | Aşama 4 MF `R@10` | Aşama 4 MF `NDCG@10` | `NDCG@10` Kazancı (`MF - Pop`) | MF `Hit Rate@10` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1–3 arkadaş (`g_max > 0`) | 593 | 0.8309 | `0.037866` | **`0.119224`** | **`0.134504`** | **`0.151182`** | `+0.113316` (+299.26%) | %63,41 |
| 4–15 arkadaş (`g_max > 0`) | 777 | 0.8542 | `0.067304` | **`0.156628`** | **`0.176983`** | **`0.200414`** | `+0.133110` (+197.77%) | %75,29 |
| 16 ve üzeri arkadaş (`g_max > 0`) | 503 | 0.9032 | `0.155465` | **`0.227237`** | **`0.241458`** | **`0.294379`** | `+0.138914` (+89.35%) | %82,70 |
| Kullanılabilir sosyal sinyali olmayanlar | 2 | 1.0000 | `0.000000` | **`0.200000`** | **`0.200000`** | **`0.222378`** | `+0.222378` (Tanımsız (`0 → 0.2224`)) | %100,00 |

### 6.3 Ayrı Cold-Start Raporu ve İkincil Filtresiz Test Duyarlılığı (K2)

- **Ayrı Cold-Start Özeti:** Dış testteki `18.562` etkileşimin **`2.435` adedi (`%13,1182`, `2.313` benzersiz sanatçı = test sanatçılarının `%35,8105`'i)** `I_train` sözlüğü dışındaki cold-start etkileşimleridir (`1.076` kullanıcıda en az 1 cold-start öğe; `745` ve `1847` numaralı `2` kullanıcıda `0` warm öğe). Cold-start öğeler birincil metriklere kesinlikle dahil edilmemiştir.

| Değerlendirme Kapsamı (K2 Ayrımı) | Kullanıcı | Ort. İlgili Öğe | Teorik Maks P@10 | Precision@10 | Recall@10 | NDCG@10 | Hit Rate@10 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **BİRİNCİL — Warm-Start Test (`U_eval`)** | **1.875** | `8.6011` | `0.860107` | **`0.163787`** | **`0.180869`** | **`0.210075`** | `0.735467` |
| *İKİNCİL (Betimsel K2) — Filtresiz Test, Cold-Start Dahil (`U_eval`)* | 1.875 | `9.8933` | `0.989333` | `0.163787` | `0.165672` | `0.199334` | `0.735467` |
| *İKİNCİL (Betimsel K2) — Filtresiz Test, Cold-Start Dahil (`U_active`)* | 1.877 | `9.8892` | `0.988918` | `0.163612` | `0.165495` | `0.199121` | `0.734683` |

---

## 7. Gözlenen Bulgular ile Akademik Yorumların Açık Ayrımı

### 7.1 Doğrudan Gözlenen Deneysel Bulgular (Observed Results)

1. **Tekdüze (Monoton) Doğrulama Eğrisi:** İç doğrulamada `k = 16, 32, 50, 64, 100` arttıkça açıklanan varyans `%13,85`'ten `%34,46`'ya ve önerilen sanatçı çeşitliliği `211`'den `646`'ya yükselmiş; buna karşın doğrulama `NDCG@10` metriği `0.153615` (`k=16`) seviyesinden `0.119241` (`k=100`) seviyesine düzenli olarak gerilemiştir.
2. **Güçlü Kişiselleştirme Sıçraması:** Nihai dış testte `TruncatedSVD` (`k=16`), Popülerlik taban çizgisine kıyasla `Precision@10`'da **`+136,78%`**, `Recall@10`'da **`+139,29%`**, `NDCG@10`'da **`+157,53%`** ve `Hit Rate@10`'da **`+88,13%`** artış sağlamış; sıfır isabet alan kullanıcı oranını `%60,91`'den `%26,45`'e indirerek medyan `NDCG@10`'u `0.0`'dan `0.169460`'a taşımıştır.
3. **Tüm C3 Alt-Gruplarında İyileşme:** Sosyal ağ bilgisi hiç kullanılmadan `1–3 arkadaş` grubunun `NDCG@10` skoru `0.037866 → 0.151182` (`+299,26%`), `4–15 arkadaş` grubunun `0.067304 → 0.200414` (`+197,77%`), `16+ arkadaş` grubunun `0.155465 → 0.294379` (`+89,35%`) ve `0` aktif arkadaşlı `2` izole kullanıcının (`1355, 1518`) skoru `0.000000 → 0.222378` düzeyine yükselmiştir.

### 7.2 Akademik Yorumlar ve Aşama 5 İçin Çıkarımlar (Interpretations)

1. **Neden `k = 16` Daha Büyük Boyutlardan Daha Başarılı Oldu? ( Derece Düzenlileştirmesi / Rank Regularization):** `TruncatedSVD` gözlemlenmemiş hücreleri `0` kabul edip açık $L_2$ cezası uygulamadığı için gizil boyut $k$, modelin tek düzenlileştirme mekanizmasıdır. Kullanıcı başına ortalama `~31,6` etkileşim içeren `%99,76` seyrek bir `subtrain` matrisinde ilk `16` tekil vektör geniş ve paylaşılan müzik türü/topluluk yapılarını yakalarken, `k = 50–100` aralığındaki ek bileşenler tekil kullanıcıların kendine özgü seyrek sıfır/bir gürültüsünü ezberleyerek (overfitting) görünmemiş test sanatçılarındaki sıralama genellemesini düşürmektedir.
2. **Niş Dinleyicilerde İşbirlikçi Filtreleme Etkisi:** Bağıl kazancın `1–3 arkadaş` grubunda (`+299,26%`) `16+ arkadaş` grubuna (`+89,35%`) göre çok daha yüksek olması, Aşama 3'te ana akım popülerlik listesiyle hiç örtüşmeyen niş kullanıcıların kendi dinleme geçmişlerindeki gizil tür kümeleri yakalandığında büyük ölçüde kurtarıldığını göstermektedir.
3. **Aşama 5 Araştırma Sorusu İçin Zorlu ve Adil Kıyaslama Eşiği:** Yöntem 2 tek başına `NDCG@10 = 0.210075` seviyesine ulaşmıştır. Aşama 5'te (Yöntem 3 — Socially Enhanced MF) bu **aynı `k* = 16` modelinin skorlarına** arkadaşların eğitim tercihleri eklendiğinde elde edilecek herhangi bir iyileşme, yeniden eğitim farkından değil doğrudan sosyal arkadaşlık bilgisinin katkısından kaynaklanacaktır.

---

## 8. Aşama 5 İçin Model Kalıcılığı ve Yeniden Kullanılabilir Skor API'si

Büyük ikili model dosyaları `.gitignore` kuralları gereği GitHub'a yüklenmemiş; kalıcı Google Drive [`phase_04_matrix_factorization/model/`](https://drive.google.com/drive/folders/1edRBrkaDOB7ts91i2bd-hx1Dbb_hTKkN) klasörüne kaydedilmiştir:

| Kalıcı Model Dosyası (Google Drive) | Boyut (KB) | Amaç ve Taşınabilirlik |
| :--- | ---: | :--- |
| `model/outer_train_svd_factors.npz` | `1981.16` | Sıkıştırılmış `float64` `user_factors` (`1877×16`), `item_components` (`16×15304`), tekil değerler ve varyans dizileri (`SHA-256: 1f66ac1aafc157a3...`) — Python/`sklearn` sürüm farklarından %100 bağımsız. |
| `model/outer_train_svd_model_metadata.json` | `1495.11` | Model hiperparametreleri (`k=16`, `random_state=42`), kütüphane sürümleri, SHA-256 doğrulaması, tam kullanıcı/sanatçı ID eşlemeleri ve kullanıcı bazlı `outer_train` maske indeksleri. |
| `model/outer_train_truncated_svd_sklearn.joblib` | `1769.47` | Doğrudan `scikit-learn` `TruncatedSVD` nesnesi yedeği (`joblib`, sıkıştırma=3). |

### Aşama 5 Yükleme ve Skorlama Kullanımı (Yeniden Eğitimsiz)

```python
from pathlib import Path
from src.matrix_factorization import load_phase04_mf_model

mf_model = load_phase04_mf_model(
    Path("/content/drive/MyDrive/Colab Notebooks/Socially_Enhanced_Music_Recommendation/phase_04_matrix_factorization/model")
)

# 1) Seçili kullanıcılar için tüm I_train (15.304 sanatçı) üzerinde ham float64 MF skorları:
raw_scores = mf_model.predict_raw_scores_for_users(user_indices=[0, 1, 2])

# 2) Bellek dostu parti (batch) iterasyonu (~29.9 MB tampon):
for batch_users, batch_raw_scores in mf_model.iter_batched_raw_scores(batch_size=256):
    ...

# 3) K5 / C2 güvenli aday Min-Max [0, 1] normalize MF skoru (s_max == s_min ise sabit 0.5):
norm_mf_u0, stats_u0 = mf_model.compute_candidate_normalized_scores_for_user(user_idx=0)
```

---

## 9. Doğrulama, Veri Sızıntısı Kontrolleri (`11/11`) ve Otomatik Test Sonuçları (`45/45 PASSED`)

### 9.1 Zorunlu Doğrulama, Sızıntı ve Yeniden Kullanılabilirlik Kontrolleri

| # | Doğrulama Maddesi | Sonuç | Kanıt / Ayrıntı |
| ---: | :--- | :---: | :--- |
| 1 | Aday `TruncatedSVD` modelleri yalnızca iç `subtrain` (`59.391` etkileşim) üzerinde eğitildi | **PASSED** | `subtrain_matrix_log1p.npz` (`1877 × 13310`) |
| 2 | Gizil boyut `k` seçimi yalnızca iç `validation` (`1.872` warm kullanıcı) üzerinde `NDCG@10` ile yapıldı | **PASSED** | Seçilen `k* = 16` (`val NDCG@10 = 0.153615`) |
| 3 | Model seçimi sırasında dış test setine (`outer_test`) hiçbir şekilde erişilmedi | **PASSED** | `outer_test_accessed = False` + izole dizin birim testi |
| 4 | Nihai model yalnızca tam dış eğitim (`outer_train`, `74.239` etkileşim) üzerinde eğitildi | **PASSED** | `shape = (1877, 15304)`, `k* = 16`, `random_state = 42` |
| 5 | Tüm etkileşim ağırlıklarının tam `np.log1p(play_count)` olduğu doğrulandı | **PASSED** | `subtrain` ve `outer_train` CSR `max_abs_diff = 0.0` |
| 6 | Hiçbir kullanıcının dış eğitimde dinlediği sanatçı (`Train_u`) öneri listesinde yer almadı | **PASSED** | Eğitim çakışma ihlali = `0` (`1.875` kullanıcı) |
| 7 | Tüm öneriler dış eğitim sanatçı sözlüğünden (`I_train = 15.304`) seçildi | **PASSED** | Sözlük dışı/uzunluk/tekrar ihlali = `0` / `0` / `0` |
| 8 | Model eğitimi ve Top-10 öneri çıktısı tekrarlanan çalıştırmalarda %100 deterministiktir | **PASSED** | Bağımsız ikinci refit ile birebir özdeş öneriler |
| 9 | Değerlendirme kullanıcıları (`1.875`), ayrım, warm-start politikası ve sözlük Aşama 2–3 ile aynıdır | **PASSED** | Ortak `src/evaluation.py` fonksiyonları doğrudan kullanıldı |
| 10 | Aşama 1, Aşama 2 ve Aşama 3 kaynak dosyaları, ayrımları ve geçmiş raporları değiştirilmedi | **PASSED** | Drive `phase_02_artifacts` 12/12 SHA-256 korundu + `git diff` doğrulandı |
| 11 | Nihai modelin ham ve normalize MF skorları yeniden eğitimsiz Aşama 5 tarafından yüklenebilir | **PASSED** | `load_phase04_mf_model` geri yükleme `max_abs_score_diff = 0.0` |

### 9.2 Google Colab Birleşik `pytest` Sonuçları (`45/45 PASSED`)

- **Durum:** **`PASSED`** (`45/45` başarılı, `0` başarısız, süre: **`70.91s (0:01:10)`**)
- **Kapsam:** `8` Aşama 1 + `14` Aşama 2 + `10` Aşama 3 + **`13` yeni Aşama 4 testi (`tests/test_matrix_factorization.py`)**
- **Komut:** `python3 -m pytest -v (Google Colab CPU, PHASE02_ARTIFACTS_DIR=Drive phase_02_artifacts)`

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
| 9 | `tests/test_matrix_factorization.py::test_sparse_matrix_construction_and_dimensions` | **PASSED** |
| 10 | `tests/test_matrix_factorization.py::test_log1p_interaction_weights_exactness` | **PASSED** |
| 11 | `tests/test_matrix_factorization.py::test_truncated_svd_fitting_and_valid_invalid_k_handling` | **PASSED** |
| 12 | `tests/test_matrix_factorization.py::test_reconstruction_score_dimensions_and_finite_values` | **PASSED** |
| 13 | `tests/test_matrix_factorization.py::test_score_ordering_and_deterministic_tie_breaking` | **PASSED** |
| 14 | `tests/test_matrix_factorization.py::test_exclusion_of_user_training_artists` | **PASSED** |
| 15 | `tests/test_matrix_factorization.py::test_candidate_vocabulary_restriction` | **PASSED** |
| 16 | `tests/test_matrix_factorization.py::test_deterministic_fitting_and_batch_size_invariance` | **PASSED** |
| 17 | `tests/test_matrix_factorization.py::test_validation_only_k_selection_and_parsimony_tie_break` | **PASSED** |
| 18 | `tests/test_matrix_factorization.py::test_no_outer_test_leakage_in_model_selection` | **PASSED** |
| 19 | `tests/test_matrix_factorization.py::test_final_outer_train_refit_and_shared_metrics` | **PASSED** |
| 20 | `tests/test_matrix_factorization.py::test_reusable_mf_score_api_for_phase05` | **PASSED** |
| 21 | `tests/test_matrix_factorization.py::test_edge_cases_zero_warm_val_users_and_constant_score_fallback` | **PASSED** |
| 22 | `tests/test_popularity.py::test_unique_listener_count_primary_ranking` | **PASSED** |
| 23 | `tests/test_popularity.py::test_log1p_play_count_first_tie_breaker` | **PASSED** |
| 24 | `tests/test_popularity.py::test_ascending_artist_idx_final_tie_breaker` | **PASSED** |
| 25 | `tests/test_popularity.py::test_training_only_popularity_and_leakage_prevention` | **PASSED** |
| 26 | `tests/test_popularity.py::test_exclusion_of_user_training_artists` | **PASSED** |
| 27 | `tests/test_popularity.py::test_candidate_vocabulary_restriction` | **PASSED** |
| 28 | `tests/test_popularity.py::test_deterministic_recommendation_output` | **PASSED** |
| 29 | `tests/test_popularity.py::test_precision_recall_ndcg_correctness_and_edge_cases` | **PASSED** |
| 30 | `tests/test_popularity.py::test_handling_users_with_fewer_than_10_warm_test_artists` | **PASSED** |
| 31 | `tests/test_popularity.py::test_consistency_of_eval_users_and_split_with_phase02` | **PASSED** |
| 32 | `tests/test_preprocessing.py::test_k1_user_filtering_matches_phase01_findings` | **PASSED** |
| 33 | `tests/test_preprocessing.py::test_no_outer_train_test_overlap` | **PASSED** |
| 34 | `tests/test_preprocessing.py::test_no_val_outer_test_overlap_and_subtrain_val_disjoint` | **PASSED** |
| 35 | `tests/test_preprocessing.py::test_no_outer_test_or_val_leakage_in_training_vocabularies` | **PASSED** |
| 36 | `tests/test_preprocessing.py::test_no_duplicate_interactions_after_preprocessing` | **PASSED** |
| 37 | `tests/test_preprocessing.py::test_user_and_artist_index_mappings_exact` | **PASSED** |
| 38 | `tests/test_preprocessing.py::test_sparse_matrix_dimensions_and_log1p_values` | **PASSED** |
| 39 | `tests/test_preprocessing.py::test_friendship_matrix_symmetry_and_no_self_loops` | **PASSED** |
| 40 | `tests/test_preprocessing.py::test_friendship_row_normalization_for_users_with_friends` | **PASSED** |
| 41 | `tests/test_preprocessing.py::test_zero_rows_for_users_without_usable_friends_real_and_synthetic` | **PASSED** |
| 42 | `tests/test_preprocessing.py::test_split_reproducibility_and_row_order_invariance` | **PASSED** |
| 43 | `tests/test_preprocessing.py::test_consistent_eval_users_and_candidate_policies` | **PASSED** |
| 44 | `tests/test_preprocessing.py::test_warm_and_cold_start_classification_exact` | **PASSED** |
| 45 | `tests/test_preprocessing.py::test_saved_artifacts_exist_and_reload_cleanly` | **PASSED** |

---

## 10. Onaylı Plandan Sapmalar, Sınırlılıklar ve Durdurma Sınırı

- **Onaylı Plandan Sapmalar:** **`0` sapma.** Uygulama onaylı Aşama 2 Teknik Planı (v2.0) K1–K5 ve C1–C3 kararlarına birebir sadık kalmıştır.
- **Sınırlılıklar:** Gözlemlenmemiş etkileşimleri `0` kabul eden ağırlıksız Frobenius SVD yapısı (implicit ALS/BPR değil), açık $L_2$ düzenlileştirmesi bulunmaması, `%13,12` cold-start test etkileşimi sınırı, `0.860107` warm `Precision@10` tavanı, 50-sanatçı kırpılması ve zaman damgası yokluğu.
- **Durdurma Sınırı:** Proje protokolü gereği çalışma **Aşama 4 sonunda durdurulmuştur**. **Aşama 5 (Socially Enhanced Matrix Factorization)** ve sosyal skorlama kodlaması, ChatGPT'nin bağımsız incelemesi ve açık kullanıcı onayı alınmadan başlatılmayacaktır.
