# Aşama 9 — İkinci Veri Seti (LFM-1b) Öneri Deneyleri, Değerlendirme, İstatistiksel Analiz ve Veri Setleri Arası Karşılaştırma Raporu

**Proje:** Socially Enhanced Music Recommendation Using Matrix Factorization  
**Kurum / Ders:** Gazi Üniversitesi — Teknoloji Fakültesi — Bilgisayar Mühendisliği Bölümü — *Sosyal Ağ Analizi ve Güvenliği*  
**Öğrenci:** Yavuz Selim Yılmaz  
**Aşama:** Faz 9 — İkinci Veri Seti (`LFM-1b`) Öneri Deneyleri, İstatistiksel Analiz ve HetRec 2011 ile Karşılaştırma  
**Durum:** Tamamlandı — **Sonraki Aşama Öncesi Kullanıcı Onayı Bekleniyor**  
**Üretim Zamanı (UTC):** `2026-12-19T09:48:48Z`  
**GitHub Repository:** https://github.com/yilmazyavuzselim/Socially-Enhanced-Music-Recommendation  
**Deney Sonuç Dizini:** [`results/lfm1b/phase_09_experiments/`](../../../results/lfm1b/phase_09_experiments/)

> **Bilimsel Bütünlük ve Metodolojik Şeffaflık Özeti:** Bu aşamada Faz 8'de hazırlanan **LFM-1b** (`10.369` aktif kullanıcı, `175.883` `outer_train` aday sanatçısı, `3.973.682` etkileşim, `65.802` yönsüz arkadaşlık bağı) üzerinde **Last.fm HetRec 2011** (Faz 1–6) çalışmasıyla birebir aynı üç öneri yaklaşımı ve sızıntısız deney protokolü çalıştırılmıştır. Hiperparametreler yalnızca iç doğrulama (`subtrain` $\rightarrow$ `val`, $U_{\text{val}} = 10.368$) üzerinde seçilmiş (**$k^* = 64$**, **$\alpha^* = 0.95$**) ve kilitlendikten sonra dış test kümesi (`outer_test`, $U_{\text{eval}} = 10.369$) üzerinde **yalnızca bir kez** değerlendirilmiştir. Nihai sonuçlar hiçbir müdahale yapılmadan tüm yönleriyle raporlanmıştır.

---

## 1. Araştırma Amacı ve Kapsam (Research Objective)

Bu aşamanın temel amacı, projemizin ana araştırma sorusunu ikinci ve önemli ölçüde daha büyük ölçekli bir Last.fm veri seti olan **LFM-1b** üzerinde sınamaktır:

> **Araştırma Sorusu:** *"Kullanıcıların kendi dinleme geçmişlerine ek olarak sosyal arkadaşlık ilişkilerinin öneri sürecine dahil edilmesi, yalnızca kişisel dinleme geçmişine dayanan yaklaşıma kıyasla müzik öneri performansını artırmakta mıdır?"*

Deneysel çalışma dört temel boyutu nicel olarak ölçmektedir:
1. Üç öneri yaklaşımının (*Popularity-Based Recommendation*, *Matrix Factorization [`TruncatedSVD`]*, *Socially Enhanced Matrix Factorization*) aynı `Top-10` warm-start protokolü altındaki performansı,
2. Sosyal arkadaşlık bilgisinin kişisel matris faktörizasyonu üzerine sağladığı marjinal (incremental) katkı,
3. Kullanıcı bazlı eşleştirilmiş farkların istatistiksel anlamlılığı ile pratik etki büyüklüğü arasındaki ayrım,
4. Sonuçların arkadaş sayısı alt-gruplarına (`C3`) göre dağılımı ve birinci veri seti (**Last.fm HetRec 2011**) bulgularıyla yapısal karşılaştırması.

Bu çalışma gözlemsel (observational) sosyal ağ ve dinleme verilerine dayandığından **hiçbir nedensellik (causality) iddiasında bulunulmamakta**, yalnızca öngörüsel öneri performansı değerlendirilmektedir.

---

## 2. Veri Seti Tanımı ve Doğrulanan Faz 8 Girdileri (Dataset Description)

Deneylerde Faz 8'de (`commit d1e7dc31da7c2e3196b04a390da3212c8f124bb0`) indirilen, MD5 sağlama toplamları doğrulanan ve `data/lfm1b/processed/` dizinine kaydedilen *Cultural LFM-1b* (`Zenodo 3477842`, `CC-BY-4.0`) ile *Last.fm Social Connections* (`Zenodo 5585638`, `CC-BY-4.0`) birleşik veri seti kullanılmıştır. Deney başlangıcında `load_and_verify_phase08_artifacts` fonksiyonu tüm dosyaları yükleyerek Faz 8 özet raporuyla **%100 tam sayısal mutabakat (`phase08_summary_parity_verified = True`)** doğrulamıştır:

| Veri Seti Özelliği | Faz 8 Referans Değeri | Faz 9 Yüklenen Doğrulanmış Değer | Durum |
| :--- | ---: | ---: | :--- |
| Nihai aktif kullanıcı sayısı (`K1: min_interactions >= 5`) | `10.369` | `10.369` | **DOĞRULANDI** |
| Filtrelenmiş toplam benzersiz sanatçı sayısı | `192.231` | `192.231` | **DOĞRULANDI** |
| Toplam tekil `(kullanıcı, sanatçı)` etkileşimi | `3.973.682` | `3.973.682` | **DOĞRULANDI** |
| Dış eğitim etkileşimi (`outer_train`) | `3.178.952` | `3.178.952` | **DOĞRULANDI** |
| Dış test etkileşimi (`outer_test`) | `794.730` | `794.730` | **DOĞRULANDI** |
| İç alt-eğitim etkileşimi (`subtrain`) | `2.543.173` | `2.543.173` | **DOĞRULANDI** |
| İç doğrulama etkileşimi (`validation`) | `635.779` | `635.779` | **DOĞRULANDI** |
| Dış eğitim aday sanatçı evreni (`|I_train|`) | `175.883` | `175.883` | **DOĞRULANDI** |
| İç alt-eğitim aday sanatçı evreni (`|I_subtrain|`) | `160.574` | `160.574` | **DOĞRULANDI** |
| Warm-start dış test etkileşimi (`%97,7753`) | `777.050` | `777.050` | **DOĞRULANDI** |
| Cold-start dış test etkileşimi (`%2,2247`) | `17.680` | `17.680` | **DOĞRULANDI** |
| Aktif yönsüz arkadaşlık bağı (`friends_active.csv`) | `65.802` | `65.802` | **DOĞRULANDI** |
| Gözlenen aktif sosyal sinyali bulunmayan kullanıcı sayısı | `252` | `252` | **DOĞRULANDI** |

**Önemli Veri Kısıtları:**
- *Cultural LFM-1b* paketinde metinsel sanatçı adları (`artist_name`) yer almamaktadır (`artist_names_available = False`). Hiçbir sanatçı adı tahmin edilmemiş veya uydurulmamış; tüm tablo ve analizlerde orijinal tamsayı `original_artistID` değerleri korunmuştur.
- Aktif sosyal sinyali bulunmayan `252` kullanıcı (`%2,43`), gerçek dünyada Last.fm üzerinde hiç arkadaşı olmayan kullanıcılar olarak yorumlanmamalıdır; bu durum BFS sosyal ağ örneklemesi ile ülke bilgisi filtrelenmiş dinleme kohortunun kısmi örtüşmesinden kaynaklanmaktadır.

---

## 3. Sızıntısız Deney Protokolü, Bölme Yapısı ve Kalite Kontrolleri (Experimental Protocol & Leakage Prevention)

1. **İki Kademeli Sızıntısız Bölme:**
   - **Aşama 9A (İç Doğrulama / Hyperparameter Selection):** Yalnızca `subtrain_interactions.csv` (`2.543.173` etkileşim, `160.574` aday sanatçı) üzerinde modeller eğitilmiş ve sosyal tercihler hesaplanmış; `val_interactions.csv` içindeki warm-start doğrulama kümesi ($U_{\text{val}} = 10.368$ kullanıcı, `619.202` warm doğrulama etkileşimi; `16.577` cold etkileşim hariç) üzerinde `TruncatedSVD` gizil boyutu $k^*$ ve sosyal birleştirme katsayısı $\alpha^*$ seçilmiştir. Bu aşamada `outer_test` verisine kesinlikle erişilmemiştir (`outer_test_accessed = False`).
   - **Aşama 9B (Nihai Dış Test Değerlendirmesi):** Seçilen $k^* = 64$ ve $\alpha^* = 0.95$ kilitlendikten sonra popülerlik sıralaması, `TruncatedSVD` modeli ve $\tilde{A} R_{\text{outer\_train}}$ sosyal skorları tam `outer_train` (`3.178.952` etkileşim, `175.883` aday sanatçı) üzerinde yeniden hesaplanmış ve `outer_test` üzerinde **tek seferde** değerlendirilmiştir.
2. **Birincil Warm-Start Değerlendirme ve Ayrı Cold-Start Muhasebesi (`K2`):**
   - Birincil değerlendirme evreni $U_{\text{eval}} = 10.369 / 10.369$ aktif kullanıcının **tamamını (`%100,00`)** kapsamaktadır (`0` kullanıcı dışlanmıştır).
   - Toplam `794.730` dış test etkileşiminin **`777.050`'i (`%97.7753`, `79.884` sanatçı) warm-start**, **`17.680`'i (`%2.2247`, `16.348` eğitimde görülmemiş sanatçı) cold-start** etkileşimidir.
   - Kullanıcı başına ortalama warm ilgili test sanatçısı **`74.9397`** (medyan **`54.0`**), teorik maksimum warm `Precision@10` tavanı ise **`0.982072`**'dir.
   - Cold-start etkileşimler birincil metriklere sessizce karıştırılmamış; ayrıca Tablo 6.3'te ikincil `K2` filtresiz test referansı olarak raporlanmıştır.
3. **Otomatik Sızıntı ve Tutarlılık Denetimleri (`9/9 PASSED`):**
   - `phase08_summary_parity_verified = True`
   - `outer_test_accessed_during_validation = False`
   - `alpha_1_0_matches_raw_subtrain_mf_on_validation = True`
   - `no_usable_social_signal_exact_mf_fallback_verified = True`
   - `identical_eval_users_across_methods = True` ($U_{\text{eval}} = 10.369$)
   - `identical_candidate_universe_across_methods = True` ($|I_{\text{train}}| = 175.883$)
   - `training_seen_artists_excluded_verified = True`
   - `cold_start_excluded_from_primary_metrics = True`
   - `full_dense_score_matrix_materialized = False`

---

## 4. Üç Öneri Yöntemi ve Matematiksel Yapılandırma (Recommendation Methods)

1. **Yöntem 1 — Popularity-Based Recommendation (`K4`):** Yalnızca ilgili eğitim kümesindeki (`outer_train`) benzersiz dinleyici sayısına (`unique_listeners_train`, azalan), eşitlikte `sum(log1p(play_count))` toplamına (azalan) ve son eşitlik bozucu olarak artan `artist_idx` sırasına göre sıralama yapar; hedef kullanıcının eğitimde dinlediği sanatçılar dışlanarak ilk `10` sanatçı önerilir.
2. **Yöntem 2 — Matrix Factorization (`scikit-learn` `TruncatedSVD`):** Seyrek CSR kullanıcı–sanatçı `log1p(play_count)` matrisi üzerinde `TruncatedSVD(n_components=k, algorithm="randomized", n_iter=5, random_state=42)` ile düşük ranklı faktörizasyon uygular ($\hat{R} = U_k \Sigma_k V_k^\top = W H$). Bu yöntem ağırlıksız Frobenius normu tabanlı klasik tekil değer ayrışımıdır; örtük geri bildirim için özelleştirilmiş ALS/WRMF, BPR veya derin sinir ağı değildir.
3. **Yöntem 3 — Socially Enhanced Matrix Factorization (`K5` & `C2`):** Yöntem 2'de eğitilmiş **aynı dondurulmuş (frozen) `TruncatedSVD` modelini yeniden eğitmeden** kullanır. Aday sanatçılar $C_u = I_{\text{train}} \setminus I_u^{\text{train}}$ üzerinde:
   - Ham sosyal skor yalnızca eğitim etkileşimlerinden satır-normalize arkadaşlık matrisiyle hesaplanır: $\text{SocialScore}_{\text{raw}}(u, i) = (\tilde{A} R_{\text{train}})(u, i)$.
   - Kişisel MF skorları kullanıcı bazında güvenli Min-Max normalizasyonuna (`max == min` ise sabit `0.5`), sosyal skorlar kullanıcı bazında aday maksimumuna (`max == 0` ise tüm adaylara `0.0`) bölünerek `[0, 1]` aralığına getirilir.
   - Nihai sıralama skoru: $\text{FinalScore}(u, i) = \alpha \cdot \text{NormalizedMF}(u, i) + (1 - \alpha) \cdot \text{NormalizedSocial}(u, i)$, eşitliklerde artan `artist_idx` ile belirlenir.
   - Gözlenen aktif sosyal sinyali sıfır olan kullanıcılar ($\max_{i \in C_u} s^{\text{soc}}_u(i) = 0$), $\alpha > 0$ için matematiksel olarak `%100` saf MF sıralamasına geri döner (graceful fallback). Bu yaklaşım sıralama aşamasında skor birleştirmedir (post-processing score fusion); GNN veya ortak sosyal düzenlileştirme (joint social regularization) değildir.

---

## 5. İç Doğrulama Sonuçları ve Hiperparametre Seçimi (Validation Results & Hyperparameter Selection)

### Tablo 5.1 — `TruncatedSVD` Gizil Boyut ($k$) İç Doğrulama Sonuçları (`subtrain` $\rightarrow$ `val`, $U_{\text{val}} = 10.368$, $|I_{\text{subtrain}}| = 160.574$)

*(Not: İç doğrulama referansı olarak `subtrain` Popülerlik taban çizgisi: `P@10 = 0.072627`, `R@10 = 0.015968`, `NDCG@10 = 0.077076`, `HR@10 = 0.451389`.)*

| Gizil Boyut `k` | Durum | Val `Precision@10` | Val `Recall@10` | Val `NDCG@10` (Seçim Ölçütü) | Val `Hit Rate@10` | Önerilen Benzersiz Sanatçı (`Kapsam`) | Açıklanan Varyans Oranı | Fit Süresi |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `16` | `Aday` | `0.193200` | `0.047018` | **`0.207996`** | `0.797550` | `579` (`%0.3606`) | `0.108838` | `1.13 s` |
| `32` | `Aday` | `0.211757` | `0.052215` | **`0.227895`** | `0.828993` | `902` (`%0.5617`) | `0.140050` | `3.66 s` |
| `50` | `Aday` | `0.218306` | `0.054048` | **`0.234656`** | `0.837867` | `1.142` (`%0.7112`) | `0.162826` | `4.98 s` |
| `64` | `SEÇİLDİ (k*)` | `0.221171` | `0.054986` | **`0.236895`** | `0.844715` | `1.287` (`%0.8015`) | `0.177478` | `6.26 s` |
| `100` | `Aday` | `0.220997` | `0.054690` | **`0.236877`** | `0.843268` | `1.585` (`%0.9871`) | `0.209078` | `9.38 s` |

- Tüm `k ∈ {16, 32, 50, 64, 100}` adayları $\min(10.369, 160.574) - 1 = 10.368$ sınırının altında olduğundan geçerlidir.
- HetRec 2011'in aksine (`k* = 16` sonrası düşüş), LFM-1b'nin çok daha derin kullanıcı profilleri (`~383` sanatçı/kullanıcı) ve `160.574` sanatçılık alt-eğitim kataloğu daha yüksek gizil kapasiteyi desteklemiş; doğrulama `NDCG@10` değeri `k = 16` (`0.207996`) düzeyinden **`k* = 64` (`0.236895`)** zirvesine yükselmiş ve `k = 100` (`0.236877`) noktasında doygunluğa ulaşmıştır.

### Tablo 5.2 — Sosyal Skor Birleştirme Katsayısı ($\alpha$) İç Doğrulama Sonuçları (`k* = 64` Sabit, $U_{\text{val}} = 10.368$)

| `alpha` ($\alpha$) | Metodolojik Rolü | Seçim | Val `Precision@10` | Val `Recall@10` | Val `NDCG@10` (Seçim Ölçütü) | Val `Hit Rate@10` | Önerilen Benzersiz Sanatçı (`Kapsam`) |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `0.00` | `social_only_diagnostic` | `Hayır` | `0.070544` | `0.017188` | **`0.077515`** | `0.432002` | `10.841` (`%6.7514`) |
| `0.10` | `candidate` | `Hayır` | `0.081771` | `0.020005` | **`0.089563`** | `0.475984` | `10.547` (`%6.5683`) |
| `0.20` | `candidate` | `Hayır` | `0.090750` | `0.022319` | **`0.099149`** | `0.512056` | `10.136` (`%6.3124`) |
| `0.30` | `candidate` | `Hayır` | `0.102797` | `0.025377` | **`0.111929`** | `0.559606` | `9.499` (`%5.9157`) |
| `0.40` | `candidate` | `Hayır` | `0.118451` | `0.029176` | **`0.129428`** | `0.611593` | `8.722` (`%5.4318`) |
| `0.50` | `candidate` | `Hayır` | `0.141252` | `0.035043` | **`0.154239`** | `0.684124` | `7.454` (`%4.6421`) |
| `0.60` | `candidate` | `Hayır` | `0.172897` | `0.042983` | **`0.189704`** | `0.771701` | `5.365` (`%3.3411`) |
| `0.70` | `candidate` | `Hayır` | `0.201755` | `0.050361` | **`0.219235`** | `0.821856` | `2.918` (`%1.8172`) |
| `0.75` | `candidate` | `Hayır` | `0.210031` | `0.052258` | **`0.227432`** | `0.831211` | `2.097` (`%1.3059`) |
| `0.80` | `reference_point_0_8` | `Hayır` | `0.215856` | `0.053674` | **`0.232594`** | `0.837384` | `1.628` (`%1.0139`) |
| `0.85` | `candidate` | `Hayır` | `0.219001` | `0.054469` | **`0.235233`** | `0.840856` | `1.433` (`%0.8924`) |
| `0.90` | `candidate` | `Hayır` | `0.220380` | `0.054834` | **`0.236652`** | `0.843171` | `1.342` (`%0.8358`) |
| `0.95` | `candidate` | `EVET (α*)` | `0.221258` | `0.055007` | **`0.236993`** | `0.843846` | `1.303` (`%0.8115`) |
| `1.00` | `mf_only_sanity_check` | `Hayır` | `0.221171` | `0.054986` | **`0.236895`** | `0.844715` | `1.287` (`%0.8015`) |

- **Sanity Check (`α = 1.00`):** Doğrulama öneri listeleri ham `subtrain` `TruncatedSVD` (`k* = 64`) listeleriyle `10.368` kullanıcının tamamında **%100 bit-düzeyinde özdeş** çıkmıştır (`NDCG@10 = 0.236895`).
- **Tanısal Saf Sosyal Taban Çizgisi (`α = 0.00`):** Yalnızca arkadaşların dinleme geçmişine dayanan sıralama `NDCG@10 = 0.077515` ile `subtrain` Popülerlik taban çizgisini (`0.077076`) hafifçe geçmiş ve katalog kapsamını `10.841` sanatçıya (`%6,7514`) çıkarmıştır; ancak kişisel `k* = 64` MF modelinin (`0.236895`) yaklaşık üçte biri düzeyinde kalmıştır.
- **Kazanan Katsayı (`α* = 0.95`):** Kişisel MF ağırlığı arttıkça doğrulama başarısı monoton biçimde yükselmiş ve **`α* = 0.95` (%95 kişisel MF + %5 sosyal tercih)** noktasında `NDCG@10 = 0.236993` (`Precision@10 = 0.221258`, `Recall@10 = 0.055007`) ile saf MF'nin (`0.236895`) `+0.000098` üzerine çıkarak iç doğrulama zirvesini oluşturmuştur (`α = 0.80` referans noktası: `NDCG@10 = 0.232594`). Kural gereği `α* = 0.95` dış test görülmeden kilitlenmiştir.

![Şekil 1 — LFM-1b İç Doğrulama k ve Alpha Eğrileri](figures/fig01_lfm1b_validation_k_and_alpha_curves.png)

---

## 6. Nihai Dış Test Sonuçları (Final Outer-Test Results on LFM-1b)

### Tablo 6.1 — LFM-1b Üç Öneri Yönteminin Birincil Warm-Start Performans Karşılaştırması ($U_{\text{eval}} = 10.369$, $|I_{\text{train}}| = 175.883$)

| Öneri Yöntemi | `Precision@10` | `Recall@10` | `NDCG@10` | `Hit Rate@10` (`≥1` İsabetli Kullanıcı) | Önerilen Benzersiz Sanatçı | Katalog Kapsamı (`175.883` içinde) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Yöntem 1 — Popularity-Based** | `0.102401` | `0.017726` | `0.108585` | `0.526087` (`%52,6087` — `5.455 / 10.369`) | `53` | `%0,0301` |
| **Yöntem 2 — Matrix Factorization (`TruncatedSVD`, `k*=64`)** | **`0.387154`** | `0.072797` | **`0.427694`** | **`0.919857`** (`%91,9857` — `9.538 / 10.369`) | **`1.719`** | **`%0,9774`** |
| **Yöntem 3 — Socially Enhanced MF (`k*=64`, `α*=0.95`)** | `0.386546` | **`0.072901`** | `0.427097` | `0.919182` (`%91,9182` — `9.531 / 10.369`) | `1.707` | `%0,9705` |

> **Not (`Recall@10` Ölçeği Üzerine):** LFM-1b'de kullanıcı başına ortalama warm test sanatçısı `74,94` (medyan `54,0`) olduğundan, `K = 10` uzunluğundaki bir öneri listesi `4` isabet yakaladığında dahi (`Precision@10 = 0.40`), `80` ilgili sanatçısı olan bir kullanıcı için `Recall@10 = 4 / 80 = 0.050` olmaktadır. Bu nedenle `Precision@10` (`~0.387`, teorik warm tavan `0.982072`'nin `%39,42`'si), `NDCG@10` (`~0.427`) ve `Hit Rate@10` (`~%92,0`) oldukça yüksek iken `Recall@10`'un sayısal ölçeği doğal olarak `~0.073` bandındadır.

### Tablo 6.2 — Yöntem Çiftleri Arasındaki Mutlak ve Göreli Performans Farkları (LFM-1b)

| Karşılaştırma Çifti | `Precision@10` Fark (`%`) | `Recall@10` Fark (`%`) | `NDCG@10` Fark (`%`) | `Hit Rate@10` Fark (`pp` / `%`) | Benzersiz Sanatçı Farkı (`%`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **MF vs. Popularity** *(Kişiselleştirme Etkisi)* | `+0.284753` (**`+278,08%`**) | `+0.055070` (**`+310,67%`**) | `+0.319110` (**`+293,88%`**) | `+0.393770` (**`+39,38 pp`** / `+74,85%`) | `+1.666` (`+3.143,40%`) |
| **Social MF vs. MF** *(Sosyal Bilgi Etkisi — Ana Soru)* | `-0.000608` (`-0,16%`) | `+0.000104` (`+0,14%`) | `-0.000597` (`-0,14%`) | `-0.000675` (`-0,07 pp` / `-0,07%`) | `-12` (`-0,70%`) |
| **Social MF vs. Popularity** *(Toplam Etki)* | `+0.284145` (**`+277,48%`**) | `+0.055175` (**`+311,26%`**) | `+0.318513` (**`+293,33%`**) | `+0.393095` (**`+39,31 pp`** / `+74,72%`) | `+1.654` (`+3.120,75%`) |

### Tablo 6.3 — İkincil Betimsel `K2` Filtresiz Dış Test Sonuçları (Cold-Start Sanatçılar Paydaya Dahil, $U_{\text{eval}} = 10.369$)

| Yöntem | Filtresiz `Precision@10` | Filtresiz `Recall@10` | Filtresiz `NDCG@10` | Filtresiz `Hit Rate@10` |
| :--- | ---: | ---: | ---: | ---: |
| **Popularity-Based** | `0.102401` | `0.017554` | `0.108580` | `0.526087` |
| **Matrix Factorization (`k*=64`)** | `0.387154` | `0.072097` | `0.427667` | `0.919857` |
| **Socially Enhanced MF (`k*=64`, `α*=0.95`)** | `0.386546` | `0.072196` | `0.427069` | `0.919182` |

### Tablo 6.4 — LFM-1b `outer_train` Küresel En Popüler İlk 10 Sanatçı (`original_artistID` Korunmuştur)

| Sıra | `original_artistID` | İç `artist_idx` | `outer_train` Benzersiz Dinleyici | `sum(log1p(play_count))` | Ham Toplam Dinleme (`play_count`) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `1` | `1602` | `966` | `3.033` | `8717.3264` | `176.091` |
| `2` | `295` | `249` | `3.013` | `7874.2106` | `134.574` |
| `3` | `320` | `269` | `2.937` | `8267.2838` | `164.199` |
| `4` | `4115` | `2767` | `2.551` | `7846.0369` | `239.611` |
| `5` | `470` | `383` | `2.550` | `7104.3195` | `151.429` |
| `6` | `27` | `25` | `2.521` | `5600.4750` | `55.616` |
| `7` | `379` | `315` | `2.446` | `6432.7939` | `139.269` |
| `8` | `163` | `143` | `2.438` | `5901.0009` | `107.008` |
| `9` | `245` | `213` | `2.387` | `5726.8268` | `76.522` |
| `10` | `55` | `49` | `2.381` | `5936.8115` | `93.872` |

![Şekil 2 — LFM-1b Nihai Test Metrikleri ve Sosyal Alt-Gruplar](figures/fig02_lfm1b_final_test_metrics_and_subgroups.png)

---

## 7. Kullanıcı Bazlı Eşleştirilmiş İstatistiksel Analiz (Statistical Analysis: Social MF vs. MF)

`N = 10.369` değerlendirme kullanıcısının tamamı üzerinde kullanıcı bazlı eşleştirilmiş farklar ($\Delta_u = M_{\text{SocialMF}}(u) - M_{\text{MF}}(u)$), sabit `seed = 42` ile `10.000` tekrarlı eşleştirilmiş bootstrap `%95` güven aralığı, çift yönlü Wilcoxon işaretli sıra testi, `Cohen's dz` ve `rank-biserial r` etki büyüklükleri hesaplanmıştır:

| Metrik (`Social MF - MF`) | MF Ort. / Medyan | Social MF Ort. / Medyan | Eşleştirilmiş Ort. Fark (`Göreli %`) | Bootstrap `%95` GA (`10.000` tekrar) | Wilcoxon `W` ve `p`-değeri | `Cohen's dz` / `Rank-Biserial r` | İyileşen / Değişmeyen / Gerileyen Kullanıcı |
| :--- | ---: | ---: | ---: | :--- | :--- | ---: | :--- |
| **`NDCG@10` (Merkezî)** | `0.427694` / `0.422575` | `0.427097` / `0.422851` | **`-0.000597`** (`-0,1396%`, medyan fark `0.000000`) | `[-0.001126, -0.000091]` | `W = 5.437.964,5`<br>`p = 0.03504` | `dz = -0.0220`<br>`r = -0.0353` | `2.281` (`%22,00`) / `5.621` (`%54,21`) / `2.467` (`%23,79`) |
| **`Precision@10`** | `0.387154` / `0.400000` | `0.386546` / `0.400000` | `-0.000608` (`-0,1569%`, medyan fark `0.000000`) | `[-0.001321, +0.000097]` | `W = 407.958,0`<br>`p = 0.15629` | `dz = -0.0166`<br>`r = -0.0440` | `628` (`%6,06`) / `9.063` (`%87,40`) / `678` (`%6,54`) |
| **`Recall@10`** | `0.072797` / `0.058824` | `0.072901` / `0.058824` | `+0.000104` (`+0,1430%`, medyan fark `0.000000`) | `[-0.000111, +0.000319]` | `W = 420.752,5`<br>`p = 0.66075` | `dz = +0.0094`<br>`r = -0.0140` | `628` (`%6,06`) / `9.063` (`%87,40`) / `678` (`%6,54`) |
| **`Hit Rate@10`** | `0.919857` / `1.000000` | `0.919182` / `1.000000` | `-0.000675` (`-0,0675 pp`, `-0,0734%`) | `[-0.002315, +0.000964]` | `W = 1.221,0`<br>`p = 0.41262` | `dz = -0.0080`<br>`r = -0.0959` | `33` (`%0,32`) / `10.296` (`%99,30`) / `40` (`%0,39`) |

*(Karşılaştırma referansı olarak **MF vs. Popularity `NDCG@10`** eşleştirilmiş farkı: `+0.319110` [`+293,88%`], `%95` GA `[+0.314315, +0.323973]`, `p < 1e-300`, **`Cohen's dz = +1.2665`**, **`rank-biserial r = +0.9651`**, `9.035` kullanıcıda [`%87,13`] iyileşme!)*

**İstatistiksel Anlamlılık ile Pratik Etki Büyüklüğünün Ayrıştırılması:**
1. **`Precision@10`, `Recall@10` ve `Hit Rate@10` açısından sıfırdan ayırt edilemez fark:** Bu üç metrikte `%95` bootstrap güven aralıkları sıfırı içermekte (`p = 0.156` – `0.661`) ve iki yöntem pratikte aynı doğruluğu üretmektedir (`Recall@10` hafif pozitif `+0,14%`, `Precision@10` hafif negatif `-0,16%`).
2. **`NDCG@10`'da büyük örneklem (`N = 10.369`) duyarlılığı vs. ihmal edilebilir etki büyüklüğü:** `NDCG@10` medyan değerinde Social MF çok hafif daha yüksek (`0.422851` vs `0.422575`) olmasına karşın, ortalamada `-0.000597` (`-0,14%`) düzeyinde mikroskobik bir azalma gözlenmiştir. `N = 10.369` gibi geniş bir örneklemde bu fark sınırda istatistiksel anlamlılık (`p = 0.0350`) verse de **`|Cohen's dz| = 0.0220` (`<< 0.20` "çok küçük" eşiği) ve `|rank-biserial r| = 0.0353`** değerleri pratik etkinin **sıfıra yakın / ihmal edilebilir (practically negligible)** olduğunu göstermektedir. Kullanıcıların `%54,21`'inin (`5.621`) sıralaması hiç değişmemiş, `%22,00`'si (`2.281`) iyileşirken `%23,79`'u (`2.467`) hafif gerilemiştir.
3. **Sosyal Ağ Bağımlılığı Sınırlılığı:** Kullanıcılar aynı gözlemsel sosyal ağ üzerinde birbirine bağlı olduğundan, kullanıcı bazlı eşleştirilmiş farklar tam bağımsız (i.i.d.) gözlemler olmayabilir; bu durum özellikle sınırda `p = 0.035` gibi değerlerin aşırı yorumlanmaması gerektiğini bir kez daha doğrulamaktadır.

---

## 8. Sosyal Arkadaş Sayısı Alt-Grup Analizi (C3 Social Subgroup Analysis)

### Tablo 8.1 — C3 Arkadaş Sayısı Alt-Gruplarına Göre Betimsel Performans Karşılaştırması ($U_{\text{eval}} = 10.369$)

| Sosyal Alt-Grup (`C3`) | Kullanıcı Sayısı (`Pay`) | Ort. Warm Test Sanatçısı | Popularity `NDCG@10` | MF `NDCG@10` (`k*=64`) | Social MF `NDCG@10` (`α*=0.95`) | Mutlak Fark (`Social - MF`) | Göreli Fark (`%`) | `Hit Rate@10` Farkı (`pp`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1-3_friends` | `4.782` (`%46.12`) | `72.91` | `0.113327` | `0.412466` | `0.412177` | `-0.000289` | `-0.0701%` | `-0.1882 pp` |
| `4-15_friends` | `3.305` (`%31.87`) | `74.65` | `0.104405` | `0.431654` | `0.430954` | `-0.000700` | `-0.1622%` | `-0.0907 pp` |
| `16+_friends` | `2.030` (`%19.58`) | `80.90` | `0.103278` | `0.458971` | `0.457742` | `-0.001229` | `-0.2678%` | `+0.2463 pp` |
| `no_usable_social_signal` | `252` (`%2.43`) | `69.29` | `0.116149` | `0.412777` | `0.412777` | `+0.000000` | `+0.0000%` | `+0.0000 pp` |

**Betimsel Alt-Grup Yorumu (Nedensel Değildir):**
- **Sosyal Bağlantılılık ve Temel MF Başarısı:** Hem HetRec 2011'de hem LFM-1b'de aktif arkadaş sayısı daha yüksek olan alt-gruplar (`1–3` $\rightarrow$ `4–15` $\rightarrow$ `16+`), daha zengin etkileşim geçmişlerine sahip olduklarından saf MF modelinde dahi daha yüksek baz `NDCG@10` (`0.4125` $\rightarrow$ `0.4317` $\rightarrow$ `0.4590`) sergilemektedir. Bu fark arkadaş sayısının nedensel etkisi değil, platform katılım yoğunluğuyla ilişkili betimsel bir özelliktir.
- **Alt-Gruplar Genelinde Tutarlı Doygunluk:** `%5` sosyal skor katkısı (`1 - α* = 0.05`), üç bağlı alt-grubun hiçbirinde anlamlı bir `NDCG@10` kazancı üretmemiştir (`-0,07%` ile `-0,27%` arası mikroskobik değişim; buna karşılık `16+` arkadaş grubunda `Hit Rate@10` `+0,25` yüzde puan artarak `%93,69`'dan `%93,94`'e çıkmış, `1–3` ve `4–15` gruplarında ise `Recall@10` çok hafif pozitif kalmıştır).
- **Sinyalsiz `252` Kullanıcıda Kusursuz Geri Dönüş (Graceful Fallback):** Gözlenen aktif arkadaşı bulunmayan `252` kullanıcının tamamında sosyal skor vektörü sıfır kalmış ve `α* = 0.95 > 0` için Social MF önerileri saf MF ile **%100 özdeş (`0.000000` fark)** çıkmıştır.

---

## 9. Hesaplama Verimliliği ve Kaynak Kullanımı (Computational Efficiency & Resource Usage)

`10.369 × 175.883` boyutundaki tam yoğun skor matrisini bellekte oluşturmak tek başına **`13.913,96 MB` (`~13,59 GiB`)** gerektireceğinden, Faz 9 boru hattı `batch_size = 128` kullanıcı yığınlarıyla (`171,76 MB` geçici yığın tamponu) ve `O(|I|)` `np.argpartition` deterministik Top-K seçimiyle çalıştırılmıştır:

| Kaynak / Aşama Ölçümü | Gerçekleşen Değer | Teknik Açıklama |
| :--- | ---: | :--- |
| Tam yoğun `10.369 × 175.883` matris üretildi mi? | **`Hayır (False)`** | `13.913,96 MB` yoğun tahsis tamamen önlendi (`MemoryError` korumalı) |
| Faz 8 girdilerini yükleme ve SHA-256/özet doğrulaması | `6.37 s` | `14` girdi dosyasının tamamı Faz 8 özetiyle doğrulandı |
| İç doğrulama `TruncatedSVD` fit toplam süresi (`5` aday `k`) | `25.40 s` | `subtrain` (`10.369 × 160.574`, `2.543.173` nnz) üzerinde `k ∈ {16..100}` |
| İç doğrulama `TruncatedSVD` skorlama + değerlendirme | `132.24 s` | `5 × 10.368` kullanıcı yığınlı Top-10 seçimi |
| İç doğrulama `14` noktalı `alpha` ızgarası skorlama + değerlendirme | `581.32 s` | Tek yığın geçişinde `14 × 10.368` kullanıcı aday normalizasyonu ve birleştirme |
| Nihai `outer_train` Popularity fit + skorlama + değerlendirme | `6.87 s` | `3.178.952` etkileşim, `175.883` aday sanatçı |
| Nihai `outer_train` `TruncatedSVD` (`k*=64`) fit süresi | `7.60 s` | Açıklanan varyans oranı toplamı: `0.212202` |
| Nihai `outer_train` MF skorlama + değerlendirme | `36.71 s` | `10.369` kullanıcı, `batch_size = 128` |
| Nihai `outer_train` Social MF (`α*=0.95`) skorlama + değerlendirme | `88.84 s` | Dondurulmuş `k*=64` MF yeniden kullanıldı (yeniden eğitim süresi `0.00 s`) |
| İstatistiksel (`10.000` bootstrap + Wilcoxon) ve alt-grup analizi | `3.40 s` | `4` metrik × `10.369` eşleştirilmiş kullanıcı |
| **Toplam uçtan uca çalışma süresi (Wall-Clock Time)** | **`969.66 s` (`16 dk 10 sn`)** | Tek CPU iş parçacıklı/vektörel yerel yürütme |
| **Ölçülen gerçek işletim sistemi tepe RAM (Win32 Peak RSS)** | **`2224.31 MB` (`2,17 GiB`)** | Python `tracemalloc` tepe tahsisi: `1576.02 MB` |
| Üretilen sonuç dosyaları disk kullanımı (`results/lfm1b/phase_09_experiments/`) | **`1.058 MB` (`1.109.054` B)** | `7` dosya (Git'te izlenir); kaydedilen model faktörleri `78.005 MB` (`.gitignore` ile hariç) |

---

## 10. Birinci Veri Seti (Last.fm HetRec 2011) ile Karşılaştırmalı Değerlendirme (Cross-Dataset Comparison)

*(Metodolojik Kural: İki farklı veri setinden gelen ham kullanıcı metrikleri tek bir ortak istatistiksel testte birleştirilmemiştir. Her iki veri seti de Last.fm ekosisteminden geldiğinden sonuçlar **platformlar arası genelleme** olarak değil, **iki farklı ölçek ve örnekleme yapısına sahip Last.fm veri seti arasındaki tutarlılık ve yapısal farklılıklar** olarak yorumlanmıştır.)*

### Tablo 10.1 — Veri Seti 1 Özeti: Last.fm HetRec 2011 (Faz 6 Doğrulanmış Sonuçlar, $U_{\text{eval}} = 1.875$, $|I_{\text{train}}| = 15.304$, $k^* = 16$, $\alpha^* = 0.75$)

| Yöntem (HetRec 2011) | `Precision@10` | `Recall@10` | `NDCG@10` | `Hit Rate@10` | Benzersiz Sanatçı | Katalog Kapsamı |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Popularity-Based** | `0.069173` | `0.075586` | `0.081573` | `%39,0933` | `26` | `%0,1699` |
| **Matrix Factorization (`TruncatedSVD`, `k*=16`)** | `0.163787` | `0.180869` | `0.210075` | `%73,5467` | `264` | `%1,7250` |
| **Socially Enhanced MF (`k*=16`, `α*=0.75`)** | **`0.168533`** | **`0.187766`** | **`0.218773`** | **`%74,6133`** | **`615`** | **`%4,0186`** |

### Tablo 10.2 — Veri Seti 2 Özeti: LFM-1b (Faz 9 Doğrulanmış Sonuçlar, $U_{\text{eval}} = 10.369$, $|I_{\text{train}}| = 175.883$, $k^* = 64$, $\alpha^* = 0.95$)

| Yöntem (LFM-1b) | `Precision@10` | `Recall@10` | `NDCG@10` | `Hit Rate@10` | Benzersiz Sanatçı | Katalog Kapsamı |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Popularity-Based** | `0.102401` | `0.017726` | `0.108585` | `%52,6087` | `53` | `%0,0301` |
| **Matrix Factorization (`TruncatedSVD`, `k*=64`)** | **`0.387154`** | `0.072797` | **`0.427694`** | **`%91,9857`** | **`1.719`** | **`%0,9774`** |
| **Socially Enhanced MF (`k*=64`, `α*=0.95`)** | `0.386546` | **`0.072901`** | `0.427097` | `%91,9182` | `1.707` | `%0,9705` |

### Tablo 10.3 — Veri Setleri Arası Bütünleşik Yapısal ve Deneysel Karşılaştırma Tablosu

| Karşılaştırma Boyutu | Veri Seti 1: Last.fm HetRec 2011 | Veri Seti 2: Last.fm LFM-1b | Yapısal ve Deneysel Karşılaştırma |
| :--- | :--- | :--- | :--- |
| **Değerlendirme kullanıcısı ($U_{\text{eval}}$)** | `1.875` (`1.877` aktif) | `10.369` (`10.369` aktif) | LFM-1b **`5,53×`** daha geniş değerlendirme popülasyonu |
| **Dış eğitim etkileşimi / Aday katalog ($|I_{\text{train}}|$)** | `74.239` / `15.304` sanatçı | `3.178.952` / `175.883` sanatçı | **`42,8×`** daha fazla eğitim etkileşimi; **`11,49×`** daha geniş katalog |
| **Kullanıcı başına sanatçı geçmişi derinliği** | Ort. `~49,4` (`%96,67` tam `50` sanatçı tavanlı) | Ort. `383,23` (medyan `272`, üst sınırsız) | LFM-1b kullanıcı başına **`~7,7×`** daha zengin kişisel profil |
| **Sosyal ağ (`aktif bağ` / `ort. derece` / `sinyalsiz`)** | `12.609` bağ / ort. `13,44` / `2` (`%0,11`) | `65.802` bağ / ort. `12,69` (medyan `4`) / `252` (`%2,43`) | LFM-1b `5,22×` daha çok bağ, fakat daha çarpık derece dağılımı |
| **Warm-start dış test oranı** | `%86,88` (ort. `8,60` warm öğe/kullanıcı) | `%97,78` (ort. `74,94` warm öğe/kullanıcı) | LFM-1b'de çok daha düşük cold-start kaybı (`%2,22` vs `%13,12`) |
| **Seçilen `TruncatedSVD` boyutu ($k^*$)** | **`k* = 16`** | **`k* = 64`** | Derin profiller ve geniş katalog `4×` daha yüksek gizil boyutu destekledi |
| **Seçilen sosyal birleştirme katsayısı ($\alpha^*$)** | **`α* = 0.75`** (`%25` sosyal ağırlık) | **`α* = 0.95`** (`%5` sosyal ağırlık) | Zengin kişisel geçmişte doğrulama optimal sosyal ağırlığı `%25`'ten `%5`'e indirdi |
| **Kişiselleştirme kazancı (`MF vs. Popularity`)** | `NDCG@10`: **`+157,53%`** (`+0.128502`)<br>`HR@10`: **`+34,45 pp`** | `NDCG@10`: **`+293,88%`** (`+0.319110`)<br>`HR@10`: **`+39,38 pp`** | Her iki veri setinde de kişisel geçmiş **baskın birincil başarı kaynağıdır** |
| **Sosyal katkı (`Social MF vs. MF`)** | `P@10`: **`+2,90%`** · `R@10`: **`+3,81%`**<br>`NDCG@10`: **`+4,14%`** (`+0.008698`)<br>`HR@10`: **`+1,07 pp`** | `P@10`: `-0,16%` · `R@10`: **`+0,14%`**<br>`NDCG@10`: `-0,14%` (`-0.000597`)<br>`HR@10`: `-0,07 pp` | HetRec'te tutarlı mütevazı kazanç; LFM-1b'de kişisel MF doygunluğu nedeniyle pratik nötrlük |
| **İstatistiksel anlamlılık ve etki büyüklüğü (`NDCG@10`)** | `%95` GA `[+0.005798, +0.011660]`<br>`p = 4.84e-08`, **`dz = +0.1354`**, `r = +0.1796` | `%95` GA `[-0.001126, -0.000091]`<br>`p = 0.0350`, **`dz = -0.0220`**, `r = -0.0353` | HetRec'te anlamlı ve küçük-mütevazı pozitif etki; LFM-1b'de pratik olarak sıfıra yakın etki |
| **Katalog kapsamı değişimi (`MF` $\rightarrow$ `Social MF`)** | `264` $\rightarrow$ `615` sanatçı (`%1,73` $\rightarrow$ `%4,02`, **`+132,95%`**) | `1.719` $\rightarrow$ `1.707` sanatçı (`%0,98` $\rightarrow$ `%0,97`, `-0,70%`) | `%25` sosyal ağırlık çeşitliliği güçlü artırırken `%5` ağırlıkta kapsam sabit kalmaktadır |

![Şekil 3 — Veri Setleri Arası Karşılaştırma: HetRec 2011 ve LFM-1b](figures/fig03_cross_dataset_hetrec_vs_lfm1b_comparison.png)

### Veri Setleri Arası Benzerlikler ve Farklılıkların Bilimsel Yorumu

1. **Tutarlı Temel Bulgu — Kişisel Dinleme Geçmişinin Baskın Rolü:** Her iki Last.fm veri setinde de kişisel işbirlikçi filtreleme (`TruncatedSVD`), küresel popülerlik taban çizgisine kıyasla muazzam ve istatistiksel olarak tartışmasız bir sıçrama sağlamıştır (`HetRec NDCG@10 +157,53%`; `LFM-1b NDCG@10 +293,88%`, `Cohen's dz = +1.2665`).
2. **Sosyal Bilginin Koşullu (Profil Derinliğine Bağlı) Katkısı:** İki veri seti arasındaki temel fark, doğrusal sıralama-aşaması sosyal skor birleştirmenin (`Social MF`) HetRec 2011'de anlamlı ve mütevazı bir ek kazanç (`+4,14%` `NDCG@10`, `α* = 0.75`) sağlarken, LFM-1b'de neredeyse tamamen nötr kalmasıdır (`-0,14%` `NDCG@10`, `+0,14%` `Recall@10`, `α* = 0.95`, `|dz| = 0.0220`). Bu farklılığı tek bir nedene indirgemeden, birbiriyle etkileşen dört yapısal faktör açıklayabilmektedir:
   - **Kişisel Profil Derinliği ve Bilgi Doygunluğu:** HetRec 2011'de kullanıcıların `%96,67`'si en fazla `50` sanatçıyla sınırlandırılmıştır (`outer_train`'de `~40` sanatçı/kullanıcı); bu kısıtlı kişisel sinyal altında arkadaşların ortalama dinleme geçmişi (`1 - α* = 0.25`) tamamlayıcı bir komşuluk sinyali sunmaktadır. LFM-1b'de ise kullanıcı başına ortalama `~306,6` eğitim sanatçısı bulunmakta ve `k* = 64` boyutlu kişisel SVD zaten `%91,99` `Hit Rate@10` ve `0.4277` `NDCG@10` başarısına ulaşarak sosyal ortalamaya çok az iyileştirme alanı bırakmaktadır.
   - **Katalog Ölçeği ve Saf Sosyal Sinyal Gücü:** HetRec'in `15.304` sanatçılık kataloğunda saf sosyal sıralama (`α = 0.0`) doğrulamada saf MF'nin `%82,7`'si kadar (`0.1270` vs `0.1536`) başarı üretebilirken, LFM-1b'nin `11,5×` daha büyük uzun kuyruklu kataloğunda (`160.574` / `175.883` sanatçı) saf sosyal sıralama saf MF'nin yalnızca `%32,7`'si (`0.0775` vs `0.2369`) düzeyinde kalmaktadır.
   - **Aday Maksimum Normalizasyonu ve Eşit Ağırlıklı Arkadaş Ortalaması:** Sosyal skorların aday maksimumuna bölünmesi (`s / max(s)`), `α* = 0.95` seviyesinde dahi arkadaş çevresinde en çok dinlenen tekil sanatçıya tam `+0.05` puan ekleyerek top-10 sınırındaki yakın kişisel MF skorlarının sırasını hafifçe değiştirebilmektedir (`2.281` kullanıcıda sıralama iyileşirken `2.467` kullanıcıda hafif gerileme).
   - **Sosyal Ağ Örnekleme Topolojisi:** HetRec `%100` karşılıklı kartopu (snowball) örneklemesine dayanırken, LFM-1b sosyal ağı kısmi BFS taraması ile ülke bilgili kullanıcı kohortunun kesişiminden oluşmaktadır (medyan arkadaş sayısı `4,0` ve `%2,43` sinyalsiz kullanıcı).

---

## 11. Yeniden Üretilebilirlik ve Dosya Sağlama Toplamları (Reproducibility & Checksums)

- **Sabit Rastgelelik Tohumları (Random Seeds):** Faz 8 dış ayrım `base_seed = 42` (`seed_u = 42 + userID`), Faz 8 iç doğrulama ayrımı `base_seed = 100000042`, `TruncatedSVD` `random_state = 42`, eşleştirilmiş bootstrap `random_seed = 42` (`10.000` tekrar).
- **Çalışma Ortamı:** `Python 3.12.16` · `Windows-11-10.0.26300-SP0` · `Intel64 Family 6 Model 186 Stepping 2, GenuineIntel` · `NumPy 2.5.5` · `SciPy 1.18.1` · `pandas 3.1.2` · `scikit-learn 1.9.1`.
- **Tek Komutla Yeniden Üretim:** `.venv\Scripts\python.exe scripts/run_phase09_lfm1b_experiments.py`

### Tablo 11.1 — Faz 9 Girdi Artifact SHA-256 Sağlama Toplamları (`data/lfm1b/processed/`)

| Dosya Adı | Boyut (Bayt) | SHA-256 Sağlama Toplamı |
| :--- | ---: | :--- |
| `user_id_mapping.csv` | `805.472` | `bdb77dc02a3ce378151dcef96d91f69dbd23b8a16238aa39ab832b7be4ed424d` |
| `artist_id_mapping_outer_train.csv` | `5.186.784` | `44d87f22b865a801f74e32b21012592014d4d1d105513f18c4ceda4145caa1ea` |
| `artist_id_mapping_subtrain.csv` | `2.788.259` | `206bed81c92eda77ea15d939f2c72322b81d60a898c321f4da2fb6d82270b504` |
| `warm_cold_artists_outer_test.csv` | `2.303.840` | `232a30e54ad5b9c5812e446c6f4ed030ced9716d2b7c731f991057851993b5dc` |
| `outer_train_interactions.csv` | `148.137.596` | `4b5a355d1d67c733f58d895cfb0793260b189f27dd606661cd6cb5a4a312e3cd` |
| `outer_test_interactions.csv` | `40.960.250` | `20ddb03723ca48ff512ffea4e9aff4af2854ac8e8d7bae24e0f20cc46a4505f7` |
| `subtrain_interactions.csv` | `118.481.181` | `e3b4bb3cc92606ff267773dbf6fd08c7fb99fea677d38481d2e45da3deee509b` |
| `val_interactions.csv` | `32.757.352` | `29d69c4b6cb15fa49c4972703d8c093ad83d4822f130ba6113577985b6bc56ed` |
| `friends_active.csv` | `3.715.443` | `00240360c2f69236b13c0e4ac285d60c79e39c7e128f97fc76a2705376f0f531` |
| `outer_train_matrix_log1p.npz` | `10.984.217` | `28ecf176140957feddfa9cbc54210abacae06435cb9355a1e163af7ee338c979` |
| `subtrain_matrix_log1p.npz` | `8.894.369` | `00472a376567ad767e53559550d1a399b0d77b5051699df92768bbd0ec4a3c81` |
| `friendship_adj_matrix.npz` | `184.380` | `53344e6da06771daa57d57e668159e41de3596c2cf09dd73b5dc63b88e77cd07` |
| `friendship_row_norm_matrix.npz` | `210.718` | `2dd692383220e9eef623f1f1c34f064b1ca9f55a5ad59420b1234be9388fd099` |
| `id_mappings.json` | `11.924.319` | `62c2605169c47e38c44f4319b9377e678ca1839b8215f9517c42128d2ae169b6` |
| `phase08_metadata.json` | `21.655` | `9f5414d93c51c7bdec836493128beeaed7fb3b10662f214740b49ff6dce53a70` |

### Tablo 11.2 — Faz 9 Çıktı Dosyaları SHA-256 Sağlama Toplamları (`results/lfm1b/phase_09_experiments/`)

| Çıktı Dosyası | Boyut (Bayt) | SHA-256 Sağlama Toplamı |
| :--- | ---: | :--- |
| `lfm1b_validation_results.json` | `14.383` | `1c55560388724c2316b6a9f898bdb1e69f6469229fe8c08907aa80d897001a29` |
| `lfm1b_final_test_results.json` | `10.273` | `008203a0d50e2a0f570eaa73ebd9f97d33f202f541f966b890c1ad0d823c5b05` |
| `lfm1b_user_level_metrics.csv` | `1.072.724` | `1c0b38019289dbcccc1c295fa8f8060c07b282f417d4408cfd23b5df955b83f4` |
| `lfm1b_statistical_analysis.json` | `8.349` | `226cfc13429515dbcbd1256fcbadeef26d44ee472b545cd90addd847c843f920` |
| `lfm1b_social_subgroup_results.json` | `3.325` | `9362a9cbf41d453b85ae5f00adac37010979b18c637974396300adac8fa301cf` |
| `lfm1b_resource_usage.json` | `1.279` | `cd85b1921898f8636f046b78e4cc463542275c770d0076e88af0aa111dad7f9e` |

---

## 12. Sınırlılıklar (Limitations)

1. **Aynı Platform Kökeni (Last.fm):** Hem HetRec 2011 hem LFM-1b Last.fm platformundan elde edilmiştir; dolayısıyla bulgular Spotify, Apple Music veya YouTube Music gibi farklı akış platformlarına doğrudan genellenemez.
2. **Sanatçı Adı Meta-Verisinin Bulunmaması:** *Cultural LFM-1b* sürümünde metinsel sanatçı isimleri yer almadığından niteliksel tür/sanatçı yorumlaması yapılamamış, tüm analizler orijinal `artist_id` kimlikleriyle yürütülmüştür.
3. **Kısmi Sosyal Ağ Kapsamı:** Aktif sosyal sinyali bulunmayan `252` kullanıcı gerçek dünyada arkadaşsız kullanıcılar olarak yorumlanamaz; BFS örnekleme penceresi dışında kalan bağlantılar gözlenememektedir.
4. **`TruncatedSVD` ve Doğrusal Sonradan Skor Birleştirme Sınırı:** Kullanılan temel model örtük geri bildirim için özelleşmiş WRMF/ALS veya BPR değildir; sosyal bilgi ise arkadaş bazlı güven/benzerlik ağırlıklandırması veya kullanıcıya özgü $\alpha_u$ uyarlaması olmaksızın küresel sabit $\alpha^*$ ile doğrusal olarak birleştirilmiştir.
5. **Warm-Start Birincil Kapsam ve Gözlemsel Ağ Bağımlılığı:** Eğitimde hiç görülmemiş `16.348` cold-start test sanatçısı (`17.680` etkileşim, `%2,22`) işbirlikçi modellerce önerilemeyeceğinden birincil warm-start metriklerinden ayrı tutulmuştur. Ayrıca sosyal ağdaki kullanıcılar birbirinden tamamen bağımsız gözlemler değildir ve gözlemsel veriden nedensel sosyal etki çıkarımı yapılamaz.

---

## 13. Sonuç ve Hazırlık Değerlendirmesi (Conclusion & Readiness Assessment)

İki farklı Last.fm veri seti üzerinde yürütülen sızıntısız ve karşılaştırmalı deneyler, araştırma sorumuza dengeli, kanıta dayalı ve nüanslı bir yanıt sunmaktadır:

- **Kişisel dinleme geçmişi**, her iki veri setinde de öneri başarısının tartışmasız ana belirleyicisidir (`TruncatedSVD`, Popülerlik taban çizgisine kıyasla `NDCG@10`'u HetRec 2011'de **`+157,53%`**, LFM-1b'de **`+293,88%`** artırmıştır).
- **Sosyal arkadaşlık bilgisinin sıralama aşamasında doğrusal skor birleştirmeyle eklenmesi**, kullanıcı başına dinleme geçmişinin sınırlı olduğu **HetRec 2011** (`50` sanatçı tavanı) veri setinde tüm birincil metriklerde **istatistiksel olarak anlamlı, tutarlı fakat mütevazı** bir performans ve çeşitlilik kazancı sağlamıştır (`NDCG@10 +4,14%`, `α* = 0.75`, `Cohen's dz = +0.1354`, katalog kapsamı `+132,95%`). Buna karşılık, kullanıcı başına ortalama `~383` sanatçılık derin ve üst sınırsız dinleme geçmişine sahip **LFM-1b** veri setinde yüksek kapasiteli kişisel `TruncatedSVD` (`k* = 64`) modeli tek başına güçlü bir doygunluğa (`Hit Rate@10 = %91,99`, `NDCG@10 = 0.4277`) ulaşmış; iç doğrulama sosyal ağırlığı `%5`'e (`α* = 0.95`) indirmiş ve dış testte sosyal birleştirme **pratik açıdan nötr / ihmal edilebilir** bir etki göstermiştir (`NDCG@10 -0,14%`, `Recall@10 +0,14%`, `|Cohen's dz| = 0.0220`).
- **Hazırlık Durumu:** Faz 9 kapsamındaki tüm deneyler, `7` zorunlu sonuç dosyası, `3` yayın kalitesinde grafik, karşılaştırmalı tablolar ve otomatik birim/entegrasyon testleri eksiksiz tamamlanmış ve doğrulanmıştır. Çalışma kullanıcı incelemesine ve sonraki nihai raporlama aşamasına tamamen hazırdır.
