# Aşama 5 Uygulama Raporu: Socially Enhanced Matrix Factorization — Sıralama Aşamasında Sosyal Skor Birleştirme (Yöntem 3)

**Proje:** Socially Enhanced Music Recommendation Using Matrix Factorization  
**Kurum / Program:** Gazi Üniversitesi — Bilgisayar Mühendisliği Yüksek Lisans Programı  
**Ders:** Sosyal Ağ Analizi ve Güvenliği  
**Veri Seti:** Yalnızca Last.fm HetRec 2011 *(Aşama 2, 3 ve 4 kalıcı çıktıları salt-okunur tüketilerek)*  
**Aşama:** Faz 5 — Socially Enhanced Matrix Factorization (Post-Processing Score Fusion, Yöntem 3)  
**Durum:** Uygulandı, Google Colab'da Doğrulandı (`54/54` Test PASSED) ve Bağımsız QA Denetiminden Geçti *(Aşama 6 Başlatılmadı)*  
**Rapor Tarihi:** 2026-12-06 17:39 UTC  
**Colab Yürütme Zaman Damgası:** `2026-12-06T17:16:31.955478+00:00`  
**GitHub Repository:** https://github.com/yilmazyavuzselim/Socially-Enhanced-Music-Recommendation  
**Çalıştırılmış Google Colab Defteri (Doğrudan Drive Bağlantısı):** https://colab.research.google.com/drive/1BHTYETnU_mPQcVt9GySdDdCVQbNsvqa4  
**Çalıştırılmış Google Colab Defteri (GitHub Üzerinden Colab):** https://colab.research.google.com/github/yilmazyavuzselim/Socially-Enhanced-Music-Recommendation/blob/main/notebooks/Phase_05_Socially_Enhanced_MF.ipynb  
**Yerel / GitHub Notebook Yolu:** [`notebooks/Phase_05_Socially_Enhanced_MF.ipynb`](../../notebooks/Phase_05_Socially_Enhanced_MF.ipynb)  
**Google Drive Aşama 5 Çıktı Klasörü:** [`phase_05_socially_enhanced_mf`](https://drive.google.com/drive/folders/1__q4-rrzJzBwoBBpdKC0ijg0JN5QbJZH)  
**Tüketilen Google Drive Klasörleri (Salt-Okunur):** [`phase_02_artifacts`](https://drive.google.com/drive/folders/1vmffBNIesyXf3_23QNH2wM0HveOHXFvl) · [`phase_03_popularity`](https://drive.google.com/drive/folders/1gmzm_ABNzBMJEyp0R2Efd9z_gSQQx3Gv) · [`phase_04_matrix_factorization`](https://drive.google.com/drive/folders/18H7JrSZRG40r6oQarq2RwKuyZhzdAp6h) ([`model/`](https://drive.google.com/drive/folders/1edRBrkaDOB7ts91i2bd-hx1Dbb_hTKkN))  
**Bağımsız QA Raporları:** [`Phase_05_Independent_QA_Report.md`](Phase_05_Independent_QA_Report.md) · [`Phase_05_Independent_QA_Report.docx`](Phase_05_Independent_QA_Report.docx)  
**Onaylı Teknik Plan Referansı:** [`Phase_02_Technical_Plan.md`](../phase_02_preprocessing/Phase_02_Technical_Plan.md) (v2.0)  
**Birincil Model / QA Ajanı:** Gemini 4 Carbon (High Reasoning / Yüksek Akıl Yürütme) | Read-Only QA Engineer (`16a44e2e-82d5-4079-9730-186d545785ec` — mevcut boşta olan subagent yeniden kullanıldı; yeni subagent oluşturulmadı)

> **Kesin Aşama 5 Kapsam ve Metodolojik Konumlandırma:** Bu aşama, projenin temel araştırma sorusunu (*"Kullanıcıların kendi dinleme geçmişlerine ek olarak sosyal arkadaşlık bilgilerinin dahil edilmesi müzik öneri performansını artırır mı?"*) test etmek üzere **Yöntem 3 — Socially Enhanced Matrix Factorization** yaklaşımını uygular. Onaylı teknik plan (Karar K5 & C2) uyarınca bu yöntem **karmaşık bir grafik sinir ağı (GNN/GCN/GAT), ortak sosyal-düzenlileştirmeli matris ayrıştırma (SocialMF / SoRec / TrustSVD) veya derin öğrenme modeli DEĞİLDİR**; Aşama 4'te eğitilip dondurulan `TruncatedSVD` ($k^* = 16$) modelini **hiç yeniden eğitmeden**, kullanıcının aktif arkadaşlarının eğitim verisindeki dinleme geçmişinden türetilen normalize sosyal tercih skorlarıyla sıralama aşamasında birleştiren **yalın, açıklanabilir ve kontrollü bir son-işleme skor birleştirme (post-processing score fusion)** yöntemidir. **Aşama 6 başlatılmamıştır.**

---

## 1. Yönetici Özeti ve Google Colab Yürütme Ortamı

Aşama 5 kapsamında sosyal tercih skoru ve aday-kümesi normalizasyonlu skor birleştirme modülü (`src/socially_enhanced_mf.py`), uçtan uca CLI boru hattı (`scripts/run_phase05_socially_enhanced_mf.py`), 16 zorunlu denetim alanının tamamını kapsayan 9 kapsamlı test fonksiyonu (`tests/test_socially_enhanced_mf.py`) ve Google Colab yürütme defteri (`notebooks/Phase_05_Socially_Enhanced_MF.ipynb`) geliştirilmiştir.

Defter **Google Colab CPU** ortamında mevcut Google Drive `phase_02_artifacts/` ve `phase_04_matrix_factorization/model/` klasörleri salt-okunur tüketilerek baştan sona çalıştırılmış (`8/8` kod hücresi, `execution_count = 1..8`, `0` hata, boru hattı çalışma süresi `91.65s`, tüm defter duvar saati süresi `320.72s`), tüm çıktı tabloları Drive `phase_05_socially_enhanced_mf/` klasörüne kaydedilmiş ve Aşama 1–5 birleşik test paketi (**`54/54 pytest PASSED`**) doğrudan Colab üzerinde doğrulanmıştır.

### Temel Deneysel Bulgular Özeti (`alpha* = 0.75`, `k* = 16`, `U_eval = 1.875`)

- **İç Doğrulama ile `alpha` Seçimi (K3 & K5):** `alpha ∈ {0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0}` ızgarası yalnızca iç doğrulama kümesinde (`subtrain` + `val`, `U_val = 1.872` warm kullanıcı; `outer_test_accessed = False`) değerlendirilmiş; tek tepeli (unimodal) içbükey eğrinin zirvesi olan **`alpha* = 0.75`** (`%75` kişisel MF + `%25` sosyal tercih, doğrulama **`NDCG@10 = 0.165066`** vs. saf MF `alpha = 1.0` için `0.153615`) seçilerek dış test öncesinde kilitlenmiştir.
- **Birincil Warm-Start Dış Test Sonuçları (`U_eval = 1.875`, Dondurulmuş Aşama 4 `k* = 16` Modeli):**
  - **Precision@10:** **`0.168533`** *(Aşama 4 MF `0.163787`'ye göre **`+0.004747` / `+2.90%`**; Aşama 3 Popülerlik `0.069173`'e göre **`+143.64%`**; teorik warm tavan `0.860107`'nin **`%19,59`**'si)*
  - **Recall@10:** **`0.187766`** *(Aşama 4 MF `0.180869`'a göre **`+0.006896` / `+3.81%`**; Popülerliğe göre **`+148.41%`**)*
  - **NDCG@10:** **`0.218773`** *(Aşama 4 MF `0.210075`'e göre **`+0.008698` / `+4.14%`**; Popülerliğe göre **`+168.19%`**)*
  - **Hit Rate@10:** **`0.746133`** (`1.399 / 1.875` kullanıcıda en az 1 isabet vs. Aşama 4'te `1.379` kullanıcı; `+1.45%`)
  - **Katalog Kapsamı:** Önerilen benzersiz sanatçı sayısı `264`'ten **`615 / 15.304` sanatçıya (`%4,0186`, `+132.95%`)** çıkarak iki katından fazla genişlemiştir.
- **Eşleştirilmiş Kullanıcı Düzeyinde İstatistiksel Kanıt (`N = 1.875`):** Kullanıcı başına `NDCG@10` farkı için `10.000` tekrarlı eşleştirilmiş bootstrap **%95 güven aralığı `[+0.005798, +0.011660]`** sıfırı net biçimde dışlamaktadır (iki yönlü Wilcoxon işaretli sıra testi `W = 310537.0`, **`p = 4.8441e-08`**, `679` kullanıcıda iyileşme / `645` değişim yok / `551` düşüş; `Cohen's d_z = +0.1354`, `rank-biserial r = +0.1796`).
- **Araştırma Sorusunun Yanıtı:** **Evet** — sosyal arkadaşlık bilgisinin sıralama aşamasında dahil edilmesi, aynı gizil faktör modelinin öneri doğruluğunu tüm birincil metriklerde istatistiksel olarak anlamlı biçimde (`NDCG@10`'da `+%4,14`, `p = 4,84 × 10^-8`) ve pratik açıdan mütevazı ama tutarlı bir etki büyüklüğüyle iyileştirmekte, aynı zamanda katalog çeşitliliğini belirgin biçimde artırmaktadır.

### Google Colab Donanım, Bellek ve Çalışma Süresi Telemetrisi

| Ortam / Kaynak Özelliği | Google Colab Gerçek Çalıştırma Değeri |
| :--- | :--- |
| `in_google_colab` / İşletim Sistemi | `True` · `Linux-6.6.159+-x86_64-with-glibc2.39` |
| İşlemci (CPU) Modeli ve Çekirdek | `Intel(R) Xeon(R) CPU @ 2.20GHz` (`2` mantıksal CPU çekirdeği; GPU gerekmedi) |
| Sistem RAM / Boş RAM (Başlangıç → Bitiş) | Toplam `12.67 GB` · Kullanılabilir `11.32 GB` → `11.0 GB` |
| Süreç RSS Belleği / Python `tracemalloc` Zirvesi | Başlangıç `272.77 MB` → Bitiş `594.71 MB` · `tracemalloc` tepe: `424.15 MB` |
| Seyrek Sosyal Matris (`outer_social_csr`) Belleği | `6795.18 KB` (`1.877 × 15.304`, `nnz = 579.229` — `219,16 MB` yoğun matristen kaçınıldı) |
| Python / NumPy / SciPy / pandas / `scikit-learn` / `pytest` | `3.13.18` / `2.4.6` / `1.16.3` / `2.2.3` / `1.6.1` / `8.4.2` |
| Çalıştırılan Git Commit / Hücreler / Süre | `9e9c844` (`main`) · `8/8` kod hücresi (`execution_count = [1..8]`, `0` hata) · Faz 5 boru hattı: `91.65s` (`pytest` dahil toplam: `320.72s`) |
| Platformlar Arası Tekrarlanabilirlik | Yerel Windows (`Python 3.12.16`, `sklearn 1.9.1`) ve Colab Linux (`Python 3.13.18`, `sklearn 1.6.1`) çıktıları `alpha* = 0.75` ve tüm 6-ondalıklı metriklerde **`%100` birebir özdeştir** |

---

## 2. Socially Enhanced Matrix Factorization Metodolojisi ve Matematiksel Formülasyon

### 2.1 Tasarım Mantığı: Neden Sıralama Aşamasında Skor Birleştirme (Post-Processing Score Fusion)?

Araştırma sorusunu bilimsel olarak temiz bir kontrollü deneyle yanıtlayabilmek için, kişisel işbirlikçi filtreleme bileşeni ile sosyal ağ bileşeninin birbirinden izole edilebilir olması gerekir. Eğer Aşama 5'te tamamen farklı bir kayıp fonksiyonu veya sinir ağı mimarisi eğitilseydi, gözlenen performans farkının sosyal arkadaşlık bilgisinden mi yoksa değişen optimizasyon dinamiklerinden mi kaynaklandığı belirsiz kalacaktı.

Bu nedenle onaylı teknik plan (Karar K5 ve C2), **Aşama 4'te eğitilmiş `TruncatedSVD` ($k^* = 16$) modelini sabit tutarak** her kullanıcı-sanatçı adayı için kişisel gizil faktör skoru ile arkadaşların eğitim dinleme geçmişinden gelen sosyal tercih skorunu ortak `[0, 1]` ölçeğinde birleştirir.

### 2.2 Sosyal Tercih Skoru Hesaplaması (`SocialScore`)

Aktif kullanıcılar ($|U_{\text{active}}| = 1.877$) arasındaki yönsüz ve öz-döngüsüz arkadaşlık matrisi $F \in \lbrace 0, 1 \rbrace^{1877 \times 1877}$ (`12.609` yönsüz = `25.218` yönlü bağ) Aşama 2'de satır-normalize edilerek $\tilde{F} = D^{-1} F$ (`friendship_row_norm_matrix.npz`) olarak kaydedilmiştir:

$$\tilde{F}_{u, v} = \begin{cases} \dfrac{1}{|N_{\text{active}}(u)|}, & \text{eğer } v \in N_{\text{active}}(u) \\[6pt] 0, & \text{aksi hâlde} \end{cases}$$

Aktif arkadaşı bulunan `1.875` kullanıcı için $\sum_v \tilde{F}_{u,v} = 1.0$, yalnızca elenen düşük etkileşimli kullanıcılara bağlı olduğu için aktif ağda derecesi sıfır olan `2` izole kullanıcı (`user_idx = 1219, 1364` / `original_userID = 1355, 1518`) için ise satır tamamen sıfırdır ($\sum_v \tilde{F}_{u,v} = 0.0$).

Yalnızca ilgili eğitim matrisi $R^{\text{train}} \in \mathbb{R}^{|U| \times |I_{\text{train}}|}$ ($R^{\text{train}}_{v, i} = \ln(1 + \text{play\_count}_{v, i})$) kullanılarak ham sosyal tercih matrisi tek bir seyrek matris çarpımıyla hesaplanır:

$$\text{SocialScore}(u, i) = (\tilde{F} R^{\text{train}})_{u, i} = \sum_{v \in N_{\text{active}}(u)} \tilde{F}_{u, v} \cdot R^{\text{train}}_{v, i}$$

Bu tanım sayesinde bir sanatçıyı kullanıcının arkadaşlarının **hem ne kadar büyük bir oranının dinlediği** hem de **ne yoğunlukta (`log1p`) dinlediği** doğal biçimde birleşir; doğrulama veya test etkileşimleri bu hesaba kesinlikle girmez.

### 2.3 Kullanıcı Bazlı Aday Kümesi Normalizasyonu ve Skor Birleştirme (K5 & C2)

Kullanıcı $u$'nun eğitimde dinlemediği aday sanatçı kümesi $C_u = I_{\text{train}} \setminus I_{\text{train}}(u)$ olsun. Ham MF skorları ($\text{MFScore}(u, i) \in \mathbb{R}$, negatif değerler alabilir) ile ham sosyal skorlar ($\text{SocialScore}(u, i) \ge 0$) farklı ölçeklerde olduğu için her kullanıcı $u$ özelinde **yalnızca aday kümesi $C_u$ üzerinden** `[0, 1]` aralığına normalize edilir (eğitimde dinlenen yüksek skorlu sanatçıların min/max ölçeğini bozması böylece önlenir):

1. **Kişisel MF Aday Min-Max Normalizasyonu:**
   $$m_u^{\min} = \min_{j \in C_u} \text{MFScore}(u, j), \qquad m_u^{\max} = \max_{j \in C_u} \text{MFScore}(u, j)$$
   $$\text{NormalizedMF}(u, i) = \begin{cases} \dfrac{\text{MFScore}(u, i) - m_u^{\min}}{m_u^{\max} - m_u^{\min}}, & m_u^{\max} > m_u^{\min} \\[6pt] 0.5, & m_u^{\max} = m_u^{\min} \end{cases}$$

2. **Sosyal Tercih Aday Maksimum Normalizasyonu (Sıfır-Bölme Korumalı — C2):**
   $$s_u^{\max} = \max_{j \in C_u} \text{SocialScore}(u, j)$$
   $$\text{NormalizedSocial}(u, i) = \begin{cases} \dfrac{\text{SocialScore}(u, i)}{s_u^{\max}}, & s_u^{\max} > 0 \\[6pt] 0.0, & s_u^{\max} = 0 \end{cases}$$

3. **Konveks Skor Birleştirme ve Deterministik Sıralama:**
   $$\text{FinalScore}(u, i) = \alpha \cdot \text{NormalizedMF}(u, i) + (1 - \alpha) \cdot \text{NormalizedSocial}(u, i), \qquad \alpha \in [0, 1]$$
   - Eğitimde dinlenen sanatçılar ($i \in I_{\text{train}}(u)$) $-\infty$ ile maskelenerek önerilerden kesin olarak çıkarılır.
   - Kalan adaylar azalan `FinalScore(u, i)` ve tam eşitlik durumunda artan `artist_idx` (`np.lexsort`) kuralıyla deterministik olarak sıralanıp ilk $K = 10$ sanatçı seçilir.
   - **C2 Güvenli Geri Dönüş (Fallback) Özelliği:** Aktif arkadaşı olmayan (`2` izole kullanıcı) veya arkadaşlarının hiçbir aday sanatçıyı dinlemediği ($s_u^{\max} = 0$) bir kullanıcıda tüm adaylar için $\text{NormalizedSocial}(u, i) = 0$ olur; dolayısıyla $\alpha > 0$ olduğu sürece $\text{FinalScore}(u, i) = \alpha \cdot \text{NormalizedMF}(u, i)$ pozitif doğrusal ölçeklemesi sıralamayı hiç değiştirmez ve sistem otomatik olarak **%100 Aşama 4 MF sıralamasına** geri döner.

### 2.4 Önemli Metodolojik Netleştirme: Doğrulama MF Skorları vs. Dondurulmuş Aşama 4 Nihai Modeli

Aşama 4 yalnızca nihai `outer_train` ($k^* = 16$) modelini (`model/outer_train_svd_factors.npz`, `outer_train_svd_model_metadata.json`, `outer_train_truncated_svd_sklearn.joblib`) kalıcı olarak diske kaydetmiş; iç doğrulama sırasında kurulan geçici `subtrain` faktörlerini diske yazmamıştır. Dış test verisinden veya `val` etkileşimlerini içeren `outer_train` modelinden doğrulama aşamasına bilgi sızmasını (`outer_train -> val` sızıntısı) kesin olarak önlemek amacıyla:

1. **İç Doğrulama (`alpha` Seçimi):** `select_alpha_on_validation` fonksiyonu `subtrain_matrix_log1p.npz` (`1.877 × 13.310`, `59.391` etkileşim) üzerinde deterministik `TruncatedSVD(n_components=16, random_state=42)` modelini **yalnızca doğrulama MF skorlarını elde etmek için** kurmuş ve $\alpha = 1.0$ noktasının Aşama 4'te kaydedilen $k = 16$ doğrulama sonucuyla (`NDCG@10 = 0.153615`, `Precision@10 = 0.106464`, `Recall@10 = 0.147986`) **`%100` birebir örtüştüğünü** programatik olarak doğrulamıştır.
2. **Nihai Dış Test Değerlendirmesi:** Nihai öneri üretimi ve dış test değerlendirmesinde hiçbir MF modeli yeniden eğitilmemiş; Aşama 4'ün diske kaydedilmiş `outer_train` ($k^* = 16$) modeli `load_phase04_mf_model` aracılığıyla **salt-okunur** yüklenmiştir (`phase04_final_model_retrained_or_modified = False`).

---

## 3. Tüketilen Aşama 2 ve Aşama 4 Çıktılarının Bütünlük Doğrulaması (Salt-Okunur)

Colab yürütmesinin başında ve sonunda Google Drive üzerindeki tüm `15` Aşama 2 ve `4` Aşama 4 dosyasının SHA-256 özetleri karşılaştırılmış ve tamamının değiştirilmeden korunduğu kanıtlanmıştır:

| Tüketilen Google Drive Dosyası | SHA-256 Öneki (Colab Drive) | Erişim ve Bütünlük Durumu |
| :--- | :--- | :--- |
| `phase_02_artifacts/subtrain_matrix_log1p.npz` | `0dafe5f8adff1f04...` | Salt-okunur (`15/15` değişmedi) |
| `phase_02_artifacts/subtrain_interactions.csv` | `ac3070b80626bce5...` | Salt-okunur (`15/15` değişmedi) |
| `phase_02_artifacts/val_interactions.csv` | `9bde5364f5978a57...` | Salt-okunur (`15/15` değişmedi) |
| `phase_02_artifacts/artist_id_mapping_subtrain.csv` | `012b075cb972e48d...` | Salt-okunur (`15/15` değişmedi) |
| `phase_02_artifacts/user_id_mapping.csv` | `025cf7801d460939...` | Salt-okunur (`15/15` değişmedi) |
| `phase_02_artifacts/id_mappings.json` | `6423b8fa267d98d3...` | Salt-okunur (`15/15` değişmedi) |
| `phase_02_artifacts/phase02_metadata.json` | `7d9719b1213bf321...` | Salt-okunur (`15/15` değişmedi) |
| `phase_02_artifacts/outer_train_matrix_log1p.npz` | `b6a228864462ec7e...` | Salt-okunur (`15/15` değişmedi) |
| `phase_02_artifacts/outer_train_interactions.csv` | `4e15b7e07e290959...` | Salt-okunur (`15/15` değişmedi) |
| `phase_02_artifacts/outer_test_interactions.csv` | `b19c2b648a4ee300...` | Salt-okunur (`15/15` değişmedi) |
| `phase_02_artifacts/artist_id_mapping_outer_train.csv` | `082fe6ba104a93fe...` | Salt-okunur (`15/15` değişmedi) |
| `phase_02_artifacts/warm_cold_artists_outer_test.csv` | `a9c863fca2fbac7d...` | Salt-okunur (`15/15` değişmedi) |
| `phase_02_artifacts/friendship_row_norm_matrix.npz` | `7aaaa0503f38149f...` | Salt-okunur (`15/15` değişmedi) |
| `phase_02_artifacts/friendship_adj_matrix.npz` | `bd8822e27ff3d553...` | Salt-okunur (`15/15` değişmedi) |
| `phase_02_artifacts/friends_active.csv` | `13d01b2933b0732b...` | Salt-okunur (`15/15` değişmedi) |
| `phase_04_matrix_factorization/model/outer_train_svd_factors.npz` | `1f66ac1aafc157a3...` | Salt-okunur (`4/4` değişmedi) |
| `phase_04_matrix_factorization/model/outer_train_svd_model_metadata.json` | `15863821477a605b...` | Salt-okunur (`4/4` değişmedi) |
| `phase_04_matrix_factorization/model/outer_train_truncated_svd_sklearn.joblib` | `2831e47ec89f63be...` | Salt-okunur (`4/4` değişmedi) |
| `phase_04_matrix_factorization/mf_per_user_metrics.csv` | `12809b930480e86c...` | Salt-okunur (`4/4` değişmedi) |

---

## 4. İç Doğrulama ile `alpha` Ağırlık Seçimi (`subtrain` + `val` — Karar K3 & K5)

`outer_test` kümesine hiçbir şekilde erişilmeden (`outer_test_accessed = False`), `subtrain` sosyal tercih matrisi ($\tilde{F} R^{\text{subtrain}}$, `nnz = 487.386`) ile `subtrain` $k=16$ MF skorları birleştirilerek `14` farklı $\alpha$ değeri **`U_val = 1.872` warm doğrulama kullanıcısı** üzerinde değerlendirilmiştir. Eşitlik kuralı olarak en yüksek doğrulama `NDCG@10`, eşitlik hâlinde ise kişisel sinyali tercih eden **daha büyük $\alpha$** tanımlanmıştır:

| Aday `alpha` | Rol / Kontrol Noktası | `U_val` | Val `Precision@10` | Val `Recall@10` | Val `NDCG@10` *(Seçim Ölçütü)* | Val `Hit Rate@10` | Önerilen Sanatçı (`I_subtrain` %) |
| :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.00 | Tanısal (Yalnızca Sosyal, α=0.0) | `1.872` | `0.088622` | `0.123878` | `0.127037` | `0.514957` | `2.538` (`%19,07`) |
| 0.10 | Aday α | `1.872` | `0.091453` | `0.127747` | `0.131914` | `0.526709` | `2.426` (`%18,23`) |
| 0.20 | Aday α | `1.872` | `0.097062` | `0.135510` | `0.138762` | `0.552350` | `2.271` (`%17,06`) |
| 0.30 | Aday α | `1.872` | `0.101068` | `0.140953` | `0.144496` | `0.567842` | `2.120` (`%15,93`) |
| 0.40 | Aday α | `1.872` | `0.104968` | `0.146650` | `0.150858` | `0.583333` | `1.938` (`%14,56`) |
| 0.50 | Aday α | `1.872` | `0.108173` | `0.151428` | `0.156139` | `0.596688` | `1.744` (`%13,10`) |
| 0.60 | Aday α | `1.872` | `0.111752` | `0.156629` | `0.160948` | `0.619124` | `1.399` (`%10,51`) |
| 0.70 | Aday α | `1.872` | `0.113622` | `0.158307` | `0.163699` | `0.637821` | `930` (`%6,99`) |
| **0.75 (SEÇİLDİ)** | Aday α | `1.872` | `0.114797` | `0.159821` | **`0.165066`** | `0.640491` | `684` (`%5,14`) |
| 0.80 | Referans Noktası (α=0.8) | `1.872` | `0.113568` | `0.157807` | `0.162802` | `0.634081` | `485` (`%3,64`) |
| 0.85 | Aday α | `1.872` | `0.111859` | `0.155343` | `0.160489` | `0.629274` | `345` (`%2,59`) |
| 0.90 | Aday α | `1.872` | `0.109241` | `0.152202` | `0.157788` | `0.617521` | `258` (`%1,94`) |
| 0.95 | Aday α | `1.872` | `0.108120` | `0.150516` | `0.156020` | `0.614850` | `219` (`%1,65`) |
| 1.00 | Tutarlılık Kontrolü (Yalnızca MF, α=1.0) | `1.872` | `0.106464` | `0.147986` | `0.153615` | `0.608974` | `211` (`%1,59`) |

### İç Doğrulama Eğrisinin Analizi
- **Tanısal Saf Sosyal Sinyal ($\alpha = 0.0$):** Kullanıcının kendi gizil faktörleri hiç kullanılmadan yalnızca arkadaşlarının dinlediği sanatçılar önerildiğinde dahi doğrulama `NDCG@10 = 0.127037` değerine ulaşmakta ve `2.538` farklı sanatçı (`%19,07`) önerilmektedir.
- **Tutarlılık Kontrolü Saf MF ($\alpha = 1.0$):** `NDCG@10 = 0.153615` değeri Aşama 4'teki $k=16$ doğrulama sonucuyla virgülden sonraki tüm basamaklarda birebir aynıdır (`alpha_1_0_matches_phase04_recorded_k16_val = True`).
- **Tek Tepeli (Unimodal) Optimal Denge ($\alpha^* = 0.75$):** $\alpha$ değeri `1.0`'dan aşağı çekildikçe doğrulama `NDCG@10` skoru düzgün biçimde yükselerek $\alpha = 0.80$ referans noktasında `0.162802`'ye ve **`\alpha^* = 0.75`** noktasında zirve değeri olan **`0.165066`**'ya (`+%7,45` doğrulama artışı) ulaşmakta; sosyal ağırlık aşırı artırıldığında ($\alpha < 0.5$) ise kişisel zevk sinyalinin zayıflamasıyla tekrar düşmektedir. Seçilen **`\alpha^* = 0.75`** dış test görülmeden önce kilitlenmiş ve sonrasında kesinlikle değiştirilmemiştir.

---

## 5. Nihai Dış Test Sonuçları ve Üç Yöntemin Karşılaştırması (`U_eval = 1.875`)

Kilitlenen **`\alpha^* = 0.75`**, dondurulmuş Aşama 4 `outer_train` ($k^* = 16$) modeli ve $\tilde{F} R^{\text{outer\_train}}$ (`1.877 × 15.304`, `nnz = 579.229`, `6.795,18 KB`) kullanılarak nihai Top-10 önerileri üretilmiş ve Aşama 3–4 ile birebir aynı `src/evaluation.py` modülüyle **`U_eval = 1.875`** birincil warm-start kullanıcısı üzerinde değerlendirilmiştir:

### 5.1 Birincil Warm-Start Değerlendirme Özeti (`alpha* = 0.75`)

| Birincil Değerlendirme Göstergesi (`U_eval = 1.875`, Warm-Start) | Gözlenen Değer (Colab) |
| :--- | :--- |
| Seçilen Birleştirme Ağırlığı (`alpha*`) / Dondurulmuş MF Boyutu (`k*`) | **`0.75`** (`0.75` Kişisel MF + `0.25` Sosyal Tercih) · **`k* = 16`** |
| **Precision@10 (Makro-Ortalama)** | **`0.168533`** *(tam: `0.168533333333`; teorik warm tavan `0.860107`'nin **%19,59**'si)* |
| **Recall@10 (Makro-Ortalama)** | **`0.187766`** *(tam: `0.187765714286`)* |
| **NDCG@10 (Makro-Ortalama)** | **`0.218773`** *(tam: `0.218772829808`)* |
| **Hit Rate@10 (`≥ 1` Warm İsabet Alan Kullanıcı Oranı)** | **`0.746133`** (`1.399 / 1.875` = **%74,61**) |
| `0` İsabet Alan Kullanıcı Sayısı | `476 / 1.875` (**%25,39** — Aşama 4'teki `496` kullanıcıdan `20` azalma) |
| Kullanıcı Başına Ortalama / Maksimum Warm İsabet | `1.685333` isabet / maks `8` isabet |
| Katalog Kapsamı (Önerilen Benzersiz Sanatçı / `I_train`) | **`615 / 15.304`** (**%4,0186** · toplam `18.750` öneri, her kullanıcıya tam `10` öneri) |

| Metrik (`U_eval = 1.875`) | Makro Ortalama | Standart Sapma | Medyan (`p50`) | 75. Yüzdelik (`p75`) | Maksimum |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Precision@10** | `0.168533` | `0.148564` | `0.100000` | `0.300000` | `0.800000` |
| **Recall@10** | `0.187766` | `0.160964` | `0.200000` | `0.300000` | `1.000000` |
| **NDCG@10** | `0.218773` | `0.194400` | `0.179477` | `0.361879` | `0.857205` |

### 5.2 Üç Öneri Yaklaşımının Ortak Tabloda Karşılaştırması (Aşama 3 vs. Aşama 4 vs. Aşama 5)

| Ölçüt (`U_eval = 1.875` Ortak Warm-Start) | Yöntem 1: Popularity (Faz 3) | Yöntem 2: MF `k*=16` (Faz 4) | Yöntem 3: Social MF `α*=0.75` (Faz 5) | Faz 5 − Faz 4 *(Sosyal Katkı)* | Faz 5 − Faz 3 *(Toplam Kazanç)* |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Precision@10** (Warm, Makro) | `0.069173` | `0.163787` | **`0.168533`** | **`+0.004747` (`+2.90%`)** | `+0.099360` (`+143.64%`) |
| **Recall@10** (Warm, Makro) | `0.075586` | `0.180869` | **`0.187766`** | **`+0.006896` (`+3.81%`)** | `+0.112180` (`+148.41%`) |
| **NDCG@10** (Warm, Makro) | `0.081573` | `0.210075` | **`0.218773`** | **`+0.008698` (`+4.14%`)** | `+0.137200` (`+168.19%`) |
| **Hit Rate@10** (`≥ 1` Warm İsabet) | `0.390933` | `0.735467` | **`0.746133`** | **`+0.010666` (`+1.45%`)** | `+0.355200` (`+90.86%`) |
| Önerilen Benzersiz Sanatçı (`I_train = 15.304`) | `26` | `264` | **`615`** | **`+351` (`+132.95%`)** | `+589` (`+2265.38%`) |

---

## 6. Eşleştirilmiş Kullanıcı Düzeyinde İstatistiksel Karşılaştırma (`Phase 5 Social MF` vs. `Phase 4 MF`)

Aşama 1'de vurgulanan çiftler arası (dyadic) kenar bağımlılığı sorununa düşmemek için istatistiksel çıkarımın analiz birimi **eşleştirilmiş birincil değerlendirme kullanıcısıdır** ($N = 1.875$). Her kullanıcı $u \in U_{\text{eval}}$ için $\Delta_u = M_{\text{SocialMF}}(u) - M_{\text{MF}}(u)$ farkı hesaplanmış; normallik varsayımı gerektirmeyen **`10.000` tekrarlı eşleştirilmiş yüzdelik bootstrap (`random_seed = 42`)** ve **iki yönlü Wilcoxon işaretli sıra testi** uygulanmıştır:

| Metrik (`N = 1.875` Eşleştirilmiş Kullanıcı) | Faz 4 MF Ort. | Faz 5 Social MF Ort. | Ort. Fark ($\bar{\Delta}$) | Ort. $|\Delta_u|$ | Bootstrap `%95` GA (`10.000` tekrar) | Wilcoxon `W` | İki Yönlü `p`-Değeri | İyileşen / Aynı / Düşen | `Cohen's d_z` / `r_rb` |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | :---: | :---: |
| **NDCG@10 *(Birincil)*** | `0.210075` | **`0.218773`** | **`+0.008698`** (`+4.14%`) | `0.040507` | **`[+0.005798, +0.011660]`** | `310537.0` | **`4.8441e-08`** | `679 / 645 / 551` | `+0.1354` / `+0.1796` |
| **Precision@10** | `0.163787` | **`0.168533`** | **`+0.004747`** (`+2.90%`) | `0.032693` | **`[+0.001920, +0.007573]`** | `65052.5` | **`8.7992e-04`** | `316 / 1319 / 240` | `+0.0758` / `+0.1598` |
| **Recall@10** | `0.180869` | **`0.187766`** | **`+0.006896`** (`+3.81%`) | `0.037925` | **`[+0.003436, +0.010365]`** | `62889.5` | **`1.1944e-04`** | `316 / 1319 / 240` | `+0.0901` / `+0.1877` |

### İstatistiksel Anlamlılık ile Pratik Etki Büyüklüğünün Dengeli Akademik Yorumu
- **İstatistiksel Güvenirlik:** Üç birincil metriğin tamamında `%95` bootstrap güven aralıkları sıfırın tamamen üzerindedir ve Wilcoxon $p$-değerleri $10^{-3}$'ün altındadır (`NDCG@10` için $p = 4.84 \times 10^{-8}$). Dolayısıyla gözlenen kazancın rastlantısal örnekleme gürültüsünden kaynaklanma olasılığı son derece düşüktür.
- **Pratik Etki Büyüklüğü (Effect Size):** Eşleştirilmiş etki büyüklükleri (`Cohen's d_z = +0.1354`, sıra-iki-serili korelasyon `r = +0.1796`, bağıl `NDCG@10` artışı `+%4,14`) standart istatistiksel ölçütlere göre **küçük-orta (modest)** düzeydedir. Nitekim `679` kullanıcının sıralaması iyileşirken `551` kullanıcıda arkadaş tercihlerinin gürültü eklemesi nedeniyle küçük düşüşler yaşanmış, ancak kazançların hem sıklığı hem de büyüklüğü kayıplara ağır basmıştır. Bu bulgu, arkadaşların tamamının aynı müzik zevkini paylaşmadığı gerçek sosyal ağ doğasıyla tamamen tutarlıdır.

---

## 7. Arkadaş Sayısı Alt-Gruplarına Göre C3 Analizi ve Cold-Start / K2 Raporlaması

### 7.1 C3 Arkadaş Sayısı Alt-Grup Analizi *(Betimsel, Nedensel Olmayan Gözlem)*

| C3 Aktif Arkadaş Alt-Grubu | `N` (`U_eval` Payı) | Faz 3 Pop `NDCG@10` | Faz 4 MF `P@10` | Faz 5 `P@10` | Faz 4 MF `R@10` | Faz 5 `R@10` | Faz 4 MF `NDCG@10` | Faz 5 `NDCG@10` | `NDCG@10` Fark (`Faz 5 − Faz 4`) | Faz 5 `HitRate` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1-3_friends` (Düşük sosyal derece) | `593` (`%31,63`) | `0.037866` | `0.119224` | `0.121754` | `0.134504` | `0.140094` | `0.151182` | **`0.155652`** | `+0.004470` (`+2.96%`) | `%64,25` |
| `4-15_friends` (Orta sosyal derece) | `777` (`%41,44`) | `0.067304` | `0.156628` | `0.161647` | `0.176983` | `0.183120` | `0.200414` | **`0.211568`** | `+0.011154` (`+5.57%`) | `%75,80` |
| `16+_friends` (Yüksek sosyal derece) | `503` (`%26,83`) | `0.155465` | `0.227237` | `0.234195` | `0.241458` | `0.251094` | `0.294379` | **`0.304302`** | `+0.009923` (`+3.37%`) | `%84,89` |
| `no_usable_social_signal` (Aktif arkadaşı yok — C2 MF yedekleme) | `2` (`%0,11`) | `0.000000` | `0.200000` | `0.200000` | `0.200000` | `0.200000` | `0.222378` | **`0.222378`** | `+0.000000` (`+0.00%`) | `%100,00` |

- **Alt-Gruplar İçi Tutarlı Sosyal Kazanç:** Aktif arkadaşı bulunan üç alt-grubun tamamında Aşama 5 modeli aynı kullanıcılar üzerinde Aşama 4 MF modelini geride bırakmıştır. En yüksek mutlak ve bağıl kazanç **`4–15 arkadaş` orta derece grubunda (`+0.011154` / `+%5,57` `NDCG@10`)** elde edilmiştir: `1–3 arkadaş` grubunda (`+%2,96`) sosyal sinyal daha seyrek kalırken, `16+ arkadaş` grubunda (`+%3,37`) hem baz MF skoru zaten yüksektir (`0.294379`) hem de çok geniş arkadaş çevresinin ortalaması daha genel bir dağılıma yaklaşmaktadır.
- **İzole Kullanıcı Yedekleme Kanıtı (`no_usable_social_signal`, `N = 2`):** `user_idx = 1219` (`orig = 1355`) ve `user_idx = 1364` (`orig = 1518`) için Top-10 öneri listesi ve tüm metrikler (`NDCG@10 = 0.222378`, fark `0.000000`) Aşama 4 MF ile `%100` özdeştir.
- **Metodolojik Uyarı (Betimsel / Nedensel Olmayan Yorum):** Alt-gruplar *arasındaki* seviye farkları (`0.1557` vs. `0.2116` vs. `0.3043`) arkadaş sayısının nedensel etkisi olarak yorumlanamaz; Aşama 3 ve Aşama 4'te kanıtlandığı üzere yüksek arkadaş sayılı kullanıcılar aynı zamanda daha fazla warm test öğesine ve daha yüksek ana akım örtüşmesine sahiptir. Nedensel/kontrollü karşılaştırma yalnızca **aynı alt-grup içindeki Faz 5 − Faz 4 farkıdır**.

### 7.2 Somut Kullanıcı Örneği (Sosyal Sinyalin Sıralamaya Etkisi)

- **En Yüksek `NDCG@10` Kazancı Sağlayan Örnek (`user_idx = 736`, `original_userID = 797`, `19` aktif arkadaş):** Saf MF modelinde Top-10 önerileri *Miley Cyrus, Kelly Clarkson, Paramore, Demi Lovato, Selena Gomez & the Scene, Ashley Tisdale, The Veronicas, Hilary Duff, P!nk, The Pretty Reckless* olup `0` warm test isabeti üretirken (`NDCG@10 = 0.000000`), arkadaşların eğitim dinleme sinyali (`alpha* = 0.75`) eklendiğinde Top-10 öneri listesi *Miley Cyrus, Paramore, Kelly Clarkson, Selena Gomez & the Scene, Demi Lovato, Rihanna, Christina Aguilera, Ashley Tisdale, Hilary Duff, Lady Gaga* olarak güncellenmiş ve sosyal sinyal aracılığıyla Top-10 listesine giren *Christina Aguilera (sıra 7), Lady Gaga (sıra 10)* warm test isabetleri sayesinde `NDCG@10` değerini **`0.381622`** düzeyine (`+0.381622`) taşımıştır.

### 7.3 Cold-Start Muhasebesi ve İkincil K2 Filtresiz Test Raporlaması

Aşama 5 sıralama aşamasında birleştirme yaptığı için aday sözlüğü Aşama 2–4 ile birebir aynıdır (`I_train = 15.304`). Dış testteki **`2.435 / 18.562` (`%13,12`)** cold-start etkileşimi (`2.313` eğitim-dışı sanatçı; en az 1 cold-start test öğesi bulunan `1.076` kullanıcı ve tüm test öğeleri cold-start olan `2` kullanıcı `745, 1847`) sessizce silinmeden ayrı raporlanmış ve birincil warm-start metrikleriyle karıştırılmamıştır:

| Değerlendirme Kapsamı (Onaylı Karar K2) | Kullanıcı (`N`) | Ort. İlgili Öğe | Teorik `P@10` Tavanı | `Precision@10` | `Recall@10` | `NDCG@10` | `Hit Rate@10` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **BİRİNCİL — Warm-Start Test (`U_eval`, Cold Hariç)** | **`1.875`** | `8.6011` | `0.860107` | **`0.168533`** | **`0.187766`** | **`0.218773`** | **`0.746133`** |
| İKİNCİL (Betimsel K2) — Filtresiz Test, Cold Dahil (`U_eval`) | `1.875` | `9.8933` | `0.989333` | `0.168533` | `0.171136` | `0.207144` | `0.746133` |
| İKİNCİL (Betimsel K2) — Filtresiz Test, Cold Dahil (`U_active`) | `1.877` | `9.8892` | `0.988918` | `0.168354` | `0.170954` | `0.206923` | `0.745338` |

---

## 8. Gözlenen Deneysel Bulgular ile Akademik Yorumların Açık Ayrımı

### 8.1 Doğrudan Gözlenen Deneysel Bulgular (Observed Results)
1. İç doğrulama kümesinde (`U_val = 1.872`) doğrulama `NDCG@10` değeri $\alpha = 1.0$ (`0.153615`) noktasından başlayarak $\alpha^* = 0.75$ (`0.165066`) noktasında maksimuma ulaşmış, $\alpha = 0.0$ saf sosyal modunda ise `0.127037` olarak ölçülmüştür.
2. Kilitli dış test kümesinde (`U_eval = 1.875`) Aşama 5 modeli (`alpha* = 0.75`), aynı dondurulmuş $k^*=16$ MF modeline kıyasla `Precision@10`'da `+%2,90`, `Recall@10`'da `+%3,81`, `NDCG@10`'da `+%4,14` (`p = 4.8441e-08`, `%95 GA [+0.005798, +0.011660]`) ve `Hit Rate@10`'da `+%1,45` artış sağlamıştır.
3. Önerilen benzersiz sanatçı sayısı `26` (Popülerlik) ve `264` (MF) düzeyinden **`615` sanatçıya (`+%132,95`)** yükselmiştir.

### 8.2 Akademik Yorumlar (Interpretations)
1. **Düşük Dereceli SVD'yi Tamamlayan Yerel Ağ Sinyali:** $k^* = 16$ boyutlu doğrusal SVD küresel tür kümelerini başarıyla yakalasa da aynı tür kümesi içindeki yüzlerce niş sanatçı arasında ince ayrım yapmakta sınırlı kalır (`264` sanatçı). Arkadaşların eğitim dinleme geçmişi (%25 ağırlıkla), kullanıcının sosyal çevresinde fiilen dinlenen spesifik uzun-kuyruk sanatçılarını öne çıkararak hem sıralama isabetini (`NDCG@10`) hem de katalog çeşitliliğini (`615` sanatçı) aynı anda iyileştirmektedir.
2. **Kişisel Tercihin Baskınlığı ($\alpha^* = 0.75 > 0.50$):** Optimal ağırlığın `%75` kişisel MF ve `%25` sosyal tercih olarak çıkması, müzik önerisinde bireyin kendi dinleme geçmişinin birincil belirleyici olduğunu, sosyal arkadaşlık bilgisinin ise ikincil/tamamlayıcı bir düzeltme sinyali olarak en verimli çalıştığını göstermektedir.

---

## 9. Veri Sızıntısı / Tutarlılık Kontrolleri (12/12) ve Google Colab `pytest` Sonuçları (`54/54 PASSED`)

| # | Doğrulama ve Sızıntı Kontrol Maddesi | Durum | Kanıt ve Ayrıntı |
| :---: | :--- | :---: | :--- |
| 1 | Sosyal skorların yalnızca eğitim etkileşimlerinden (`subtrain` / `outer_train`) hesaplanması | **PASSED** | `outer_social_csr` = `F_row_norm @ outer_train_log1p` (`nnz = 579.229`); doğrulama ve test etkileşimleri sosyal matriste sıfır kez yer alır. |
| 2 | Satır-normalize arkadaşlık matrisi (`friendship_row_norm_matrix.npz`) bütünlüğü | **PASSED** | `1.877 × 1.877`, `25.218` yönlü (`12.609` yönsüz) bağ, sıfır köşegen, `1.875` bağlı kullanıcıda satır toplamı `1.0`, `2` izole kullanıcıda `0.0`. |
| 3 | `alpha` seçiminin yalnızca iç doğrulama (`subtrain` + `val`) üzerinde yapılması | **PASSED** | `14` aday `alpha` yalnızca `U_val = 1.872` warm doğrulama kullanıcısında değerlendirildi (`alpha* = 0.75`). |
| 4 | `alpha` seçimi sırasında kilitli `outer_test` verisine sıfır erişim (K3) | **PASSED** | `outer_test_accessed = False` (`test_no_outer_test_leakage_during_alpha_selection` birim testiyle de kanıtlandı). |
| 5 | Aşama 4 nihai `outer_train` MF modelinin yeniden eğitilmeden / değiştirilmeden kullanılması | **PASSED** | `load_phase04_mf_model` ile salt-okunur yüklendi (`k*=16`, SHA-256 `1f66ac1aafc157a3...` korundu). |
| 6 | Kullanıcının eğitimde dinlediği sanatçıların (`I_train(u)`) önerilerden `%100` dışlanması | **PASSED** | `train_overlap_violations = 0` (`18.750` önerinin tamamı kontrol edildi). |
| 7 | Tüm önerilerin `outer_train` aday sözlüğü (`I_train = 15.304`) içinde kalması (K2) | **PASSED** | `vocab_violations = 0`, `length_violations = 0`, `duplicate_violations = 0`. |
| 8 | `alpha = 1.0` noktasının Aşama 4 MF sonuçlarıyla `%100` birebir eşleşmesi | **PASSED** | Hem iç doğrulamada (`NDCG@10 = 0.153615`) hem dış testte (`1.875 × 10` öneri listesi dahil) `%100` tam eşleşme. |
| 9 | Sosyal sinyali olmayan kullanıcıların (`alpha > 0` için) güvenli biçimde saf MF'e dönmesi (C2) | **PASSED** | İzole kullanıcılar `[1219, 1364]` (`orig = 1355, 1518`) için `NormalizedSocial = 0` ve Top-10 listesi Phase 4 MF ile birebir aynı. |
| 10 | Deterministik sıralama ve parti boyutu (`batch_size`) değişmezliği | **PASSED** | `batch_size=7` (boru hattı kontrolü) ve `batch_size ∈ {1, 9, 256}` (birim testleri) çalışmaları bit-düzeyinde özdeş Top-10 üretir. |
| 11 | Değerlendirme kullanıcı kümesi (`U_eval = 1.875`) ve ortak `src/evaluation.py` tutarlılığı | **PASSED** | Aşama 2, Aşama 3 ve Aşama 4 ile birebir aynı `1.875` kullanıcı ve aynı metrik fonksiyonları kullanıldı. |
| 12 | Aşama 1, Aşama 2, Aşama 3 ve Aşama 4 dosyalarının/sonuçlarının değiştirilmemesi | **PASSED** | Drive üzerindeki `15` Aşama 2 + `4` Aşama 4 SHA-256 özeti ve Git geçmişindeki tüm Aşama 1–4 dosyaları `%100` korundu. |

### Google Colab Birleşik Test Paketi Sonucu (`54/54 PASSED`)

- **Çalıştırılan Komut:** `python3 -m pytest -v (Google Colab CPU, PHASE02_ARTIFACTS_DIR & PHASE04_ARTIFACTS_DIR on Drive)`
- **Sonuç:** **`54 / 54 PASSED`** (`0` başarısız, süre: `129.25s (0:02:09)`) — `8` Aşama 1 + `14` Aşama 2 + `10` Aşama 3 + `13` Aşama 4 + `9` yeni Aşama 5 testi.

| # | Google Colab'da Çalıştırılan Test Fonksiyonu | Sonuç |
| :---: | :--- | :---: |
| 1 | `tests/test_dataset_inspection.py::test_raw_files_exist_and_unmodified` | `PASSED` |
| 2 | `tests/test_dataset_inspection.py::test_raw_table_row_counts_match_official_readme` | `PASSED` |
| 3 | `tests/test_dataset_inspection.py::test_core_user_artist_and_play_count_metrics` | `PASSED` |
| 4 | `tests/test_dataset_inspection.py::test_missing_values_and_duplicates_audit` | `PASSED` |
| 5 | `tests/test_dataset_inspection.py::test_friendship_graph_is_strictly_bidirectional` | `PASSED` |
| 6 | `tests/test_dataset_inspection.py::test_cross_file_id_consistency` | `PASSED` |
| 7 | `tests/test_dataset_inspection.py::test_social_homophily_signal_is_positive` | `PASSED` |
| 8 | `tests/test_dataset_inspection.py::test_generated_outputs_exist_and_are_consistent` | `PASSED` |
| 9 | `tests/test_matrix_factorization.py::test_sparse_matrix_construction_and_dimensions` | `PASSED` |
| 10 | `tests/test_matrix_factorization.py::test_log1p_interaction_weights_exactness` | `PASSED` |
| 11 | `tests/test_matrix_factorization.py::test_truncated_svd_fitting_and_valid_invalid_k_handling` | `PASSED` |
| 12 | `tests/test_matrix_factorization.py::test_reconstruction_score_dimensions_and_finite_values` | `PASSED` |
| 13 | `tests/test_matrix_factorization.py::test_score_ordering_and_deterministic_tie_breaking` | `PASSED` |
| 14 | `tests/test_matrix_factorization.py::test_exclusion_of_user_training_artists` | `PASSED` |
| 15 | `tests/test_matrix_factorization.py::test_candidate_vocabulary_restriction` | `PASSED` |
| 16 | `tests/test_matrix_factorization.py::test_deterministic_fitting_and_batch_size_invariance` | `PASSED` |
| 17 | `tests/test_matrix_factorization.py::test_validation_only_k_selection_and_parsimony_tie_break` | `PASSED` |
| 18 | `tests/test_matrix_factorization.py::test_no_outer_test_leakage_in_model_selection` | `PASSED` |
| 19 | `tests/test_matrix_factorization.py::test_final_outer_train_refit_and_shared_metrics` | `PASSED` |
| 20 | `tests/test_matrix_factorization.py::test_reusable_mf_score_api_for_phase05` | `PASSED` |
| 21 | `tests/test_matrix_factorization.py::test_edge_cases_zero_warm_val_users_and_constant_score_fallback` | `PASSED` |
| 22 | `tests/test_popularity.py::test_unique_listener_count_primary_ranking` | `PASSED` |
| 23 | `tests/test_popularity.py::test_log1p_play_count_first_tie_breaker` | `PASSED` |
| 24 | `tests/test_popularity.py::test_ascending_artist_idx_final_tie_breaker` | `PASSED` |
| 25 | `tests/test_popularity.py::test_training_only_popularity_and_leakage_prevention` | `PASSED` |
| 26 | `tests/test_popularity.py::test_exclusion_of_user_training_artists` | `PASSED` |
| 27 | `tests/test_popularity.py::test_candidate_vocabulary_restriction` | `PASSED` |
| 28 | `tests/test_popularity.py::test_deterministic_recommendation_output` | `PASSED` |
| 29 | `tests/test_popularity.py::test_precision_recall_ndcg_correctness_and_edge_cases` | `PASSED` |
| 30 | `tests/test_popularity.py::test_handling_users_with_fewer_than_10_warm_test_artists` | `PASSED` |
| 31 | `tests/test_popularity.py::test_consistency_of_eval_users_and_split_with_phase02` | `PASSED` |
| 32 | `tests/test_preprocessing.py::test_k1_user_filtering_matches_phase01_findings` | `PASSED` |
| 33 | `tests/test_preprocessing.py::test_no_outer_train_test_overlap` | `PASSED` |
| 34 | `tests/test_preprocessing.py::test_no_val_outer_test_overlap_and_subtrain_val_disjoint` | `PASSED` |
| 35 | `tests/test_preprocessing.py::test_no_outer_test_or_val_leakage_in_training_vocabularies` | `PASSED` |
| 36 | `tests/test_preprocessing.py::test_no_duplicate_interactions_after_preprocessing` | `PASSED` |
| 37 | `tests/test_preprocessing.py::test_user_and_artist_index_mappings_exact` | `PASSED` |
| 38 | `tests/test_preprocessing.py::test_sparse_matrix_dimensions_and_log1p_values` | `PASSED` |
| 39 | `tests/test_preprocessing.py::test_friendship_matrix_symmetry_and_no_self_loops` | `PASSED` |
| 40 | `tests/test_preprocessing.py::test_friendship_row_normalization_for_users_with_friends` | `PASSED` |
| 41 | `tests/test_preprocessing.py::test_zero_rows_for_users_without_usable_friends_real_and_synthetic` | `PASSED` |
| 42 | `tests/test_preprocessing.py::test_split_reproducibility_and_row_order_invariance` | `PASSED` |
| 43 | `tests/test_preprocessing.py::test_consistent_eval_users_and_candidate_policies` | `PASSED` |
| 44 | `tests/test_preprocessing.py::test_warm_and_cold_start_classification_exact` | `PASSED` |
| 45 | `tests/test_preprocessing.py::test_saved_artifacts_exist_and_reload_cleanly` | `PASSED` |
| 46 | `tests/test_socially_enhanced_mf.py::test_social_score_calculation_and_train_only_isolation` | `PASSED` |
| 47 | `tests/test_socially_enhanced_mf.py::test_friendship_matrix_loading_and_invariants` | `PASSED` |
| 48 | `tests/test_socially_enhanced_mf.py::test_candidate_only_mf_and_social_normalizations_including_edge_cases` | `PASSED` |
| 49 | `tests/test_socially_enhanced_mf.py::test_alpha_fusion_formula_exactness` | `PASSED` |
| 50 | `tests/test_socially_enhanced_mf.py::test_validation_alpha_selection_and_higher_alpha_tie_break` | `PASSED` |
| 51 | `tests/test_socially_enhanced_mf.py::test_no_outer_test_leakage_during_alpha_selection` | `PASSED` |
| 52 | `tests/test_socially_enhanced_mf.py::test_exclusion_of_training_artists_and_vocabulary_preservation` | `PASSED` |
| 53 | `tests/test_socially_enhanced_mf.py::test_deterministic_tie_breaking_and_no_social_signal_fallback` | `PASSED` |
| 54 | `tests/test_socially_enhanced_mf.py::test_alpha_1_0_consistency_with_phase04_and_batch_invariance` | `PASSED` |

---

## 10. Kalıcı Google Drive Çıktıları, Sınırlılıklar ve Durdurma Sınırı

### 10.1 Google Drive `phase_05_socially_enhanced_mf/` Çıktı Dosyaları

1. `social_mf_validation_alpha_grid.csv` — `14` aday $\alpha$ değerinin iç doğrulama metrikleri ve katalog kapsamları.
2. `social_mf_top10_recommendations.csv` — `1.875` birincil değerlendirme kullanıcısı × `10` öneri (`18.750` satır; `FinalScore`, `NormalizedMF`, `NormalizedSocial`, ham skorlar ve warm-hit bayrakları).
3. `social_mf_per_user_metrics.csv` — `1.875` birincil değerlendirme kullanıcısı için kullanıcı bazlı metrikler ve C3 alt-grup etiketleri.
4. `social_mf_vs_mf_paired_user_diffs.csv` — `1.875` eşleştirilmiş kullanıcı için Faz 5 ve Faz 4 kullanıcı bazlı `NDCG@10`, `Precision@10`, `Recall@10` farkları.
5. `social_mf_c3_subgroup_metrics.csv` — C3 arkadaş sayısı alt-grupları bazında özet performans tablosu.
6. `phase05_metrics_summary.json` — Tüm metrikleri, bootstrap/Wilcoxon testlerini, soğuk-başlangıç muhasebesini ve 11 sızıntı kontrolünü içeren makine-okunur özet.

### 10.2 Metodolojik Sınırlılıklar ve Kapsam Sınırı
- **Tek Küresel $\alpha^*$ Ağırlığı:** Açıklanabilirlik ve aşırı uyumdan kaçınma ilkeleri gereği tüm kullanıcılar için tek bir küresel $\alpha^* = 0.75$ kullanılmıştır; kullanıcı başına uyarlamalı (adaptive) ağırlıklandırma veya arkadaş bazlı güven öğrenimi uygulanmamıştır.
- **Eşit Ağırlıklı Arkadaşlık Bağları:** HetRec 2011 sosyal ağında etkileşim sıklığı veya bağ gücü bulunmadığından aktif arkadaşlar $\tilde{F}_{u,v} = 1 / |N_{\text{active}}(u)|$ ile eşit ağırlıklandırılmıştır.
- **Veri Seti Yapısal Sınırları:** `%13,12` cold-start dış test etkileşimi sınırı (`I_train` dışı sanatçılar), `0.860107` teorik warm `Precision@10` üst sınırı, kullanıcı başına 50-sanatçı kırpılması ve zaman damgası bulunmaması nedeniyle zamansal nedensellik (sosyal etki vs. homofili/seçilim) ayrımı yapılamaması Aşama 1–4 ile ortak yapısal sınırlılıklardır.
- **Onaylı Plandan Sapmalar:** **`0` sapma.** Uygulama onaylı Aşama 2 Teknik Planı (v2.0) K1–K5 ve C1–C3 kararlarına `%100` sadık kalmıştır.
- **Durdurma Sınırı:** Proje protokolü gereği çalışma **Aşama 5 sonunda durdurulmuştur**. **Aşama 6 (Karşılaştırmalı Değerlendirme ve Görselleştirme)**, ChatGPT incelemesi ve açık kullanıcı onayı alınmadan başlatılmayacaktır.
