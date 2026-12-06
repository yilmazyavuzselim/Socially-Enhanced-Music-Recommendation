# Aşama 5 Bağımsız Salt-Okunur Kalite Güvence (QA) Denetim Raporu: Socially Enhanced Matrix Factorization (Yöntem 3)

**Proje:** Socially Enhanced Music Recommendation Using Matrix Factorization  
**Kurum / Program:** Gazi Üniversitesi — Bilgisayar Mühendisliği Yüksek Lisans Programı (*Sosyal Ağ Analizi ve Güvenliği*)  
**Veri Seti:** Yalnızca Last.fm HetRec 2011 (`hetrec2011-lastfm-2k`)  
**Denetlenen Aşama:** Faz 5 — Socially Enhanced Matrix Factorization (Sıralama Aşamasında Sosyal Skor Birleştirme / Yöntem 3)  
**Denetim Rolü ve Modu:** Independent Read-Only QA Engineer Subagent (`16a44e2e-82d5-4079-9730-186d545785ec` — Mevcut boşta olan subagent yeniden kullanıldı; yeni subagent oluşturulmadı; `%100` Salt-Okunur Denetim)  
**Referans Teknik Plan:** [`Phase_02_Technical_Plan.md`](../phase_02_preprocessing/Phase_02_Technical_Plan.md) (Onaylı Sürüm v2.0 — Kararlar K1–K5, Düzeltmeler C1–C3)  
**Denetim Tarihi:** 2026-12-06 UTC  
**Genel Denetim Kararı:** **QA PASSED (ONAYLANDI)**  
**Bulgu Özeti:** **`0` Kritik · `0` Majör · `4` Minör (Tümü Rapor Anlatım Metninde Nihai Commit Öncesi Giderildi → `0` Açık Bulgu)**

> **Bağımsız Denetim Özeti:** Aşama 5 kapsamında geliştirilen tüm kaynak kodlar, CLI betiği, 16 zorunlu doğrulama alanını kapsayan test paketi, Google Colab yürütme defteri, JSON çıktı özetleri, uygulama raporları ve `README.md` belgesi onaylı **Aşama 2 Teknik Planı (v2.0)** ile karşılaştırmalı olarak satır satır incelenmiştir. Yöntemin yalnızca sıralama aşamasında skor birleştirme (*post-processing score fusion*) uyguladığı, dondurulmuş Aşama 4 `TruncatedSVD` ($k^* = 16$) modelini yeniden eğitmeden salt-okunur kullandığı, hiperparametre ($\alpha^* = 0.75$) seçiminde dış test verisine sıfır erişim sağlandığı (`outer_test_accessed = False`), tüm matematiksel ve istatistiksel hesaplamaların hatasız olduğu ve Google Colab üzerinde `54/54 pytest PASSED` sonucuyla doğrulandığı bağımsız olarak teyit edilmiştir. Aşama 1–4 dosyalarında hiçbir değişiklik yapılmamış ve **Aşama 6 başlatılmamıştır**.

---

## 1. İncelenen Dosyalar ve Bütünlük Tablosu

Denetim süresince çalışma dizinindeki hiçbir dosya QA ajanı tarafından değiştirilmemiş; Git sürüm geçmişi (`git diff 2a33fc8`), SHA-256 sağlama toplamları ve dosya içerikleri salt-okunur olarak doğrulanmıştır:

| # | İncelenen Dosya / Dizin | Rol / Kapsam | Denetim Durumu | Bütünlük / Tutarlılık Kanıtı |
| :---: | :--- | :--- | :---: | :--- |
| 1 | `reports/phase_02_preprocessing/Phase_02_Technical_Plan.md` | Onaylı v2.0 Teknik Plan (K1–K5, C1–C3) | **DOĞRULANDI** | Aşama 2'den itibaren değişmez referans (`0` fark). |
| 2 | `src/socially_enhanced_mf.py` | Aşama 5 çekirdek skor birleştirme ve istatistik modülü (`1.437` satır) | **PASSED** | K2, K3, K5, C2, C3 kurallarıyla `%100` uyumlu; sıfır veri sızıntısı. |
| 3 | `scripts/run_phase05_socially_enhanced_mf.py` | Aşama 5 uçtan uca CLI giriş noktası (`107` satır) | **PASSED** | Parametreler, varsayılan yollar ve özet çıktılar tam tutarlı. |
| 4 | `tests/test_socially_enhanced_mf.py` | Aşama 5 birim ve entegrasyon test paketi (`9` test fonksiyonu, `418` satır) | **PASSED** | 16/16 zorunlu doğrulama alanının tamamını kapsar; izole `tmp_path` kullanır. |
| 5 | `notebooks/Phase_05_Socially_Enhanced_MF.ipynb` | Google Colab gerçek yürütme defteri (`8` kod + `10` açıklama hücresi) | **PASSED** | `in_google_colab = True`, `execution_count = 1..8`, `0` hata, `54/54 pytest PASSED`. |
| 6 | `data/processed/phase_05_socially_enhanced_mf/phase05_metrics_summary.json` | Yerel çalışma özeti ve 5 yardımcı CSV tablosu | **PASSED** | Colab özeti ile tüm metrik, alt-grup ve istatistik alanlarında `%100` bit-özdeş. |
| 7 | `reports/phase_05_socially_enhanced_mf/Phase_05_Implementation_Summary.json` | Aşama 5 yapılandırılmış uygulama özeti | **PASSED** | Colab Hücre 8 JSON çıktısı ve yerel JSON ile 6 ondalık basamakta birebir aynı. |
| 8 | `reports/phase_05_socially_enhanced_mf/Phase_05_Implementation_Report.{md,docx}` | Aşama 5 akademik uygulama raporları (MD & DOCX) | **PASSED** | Tüm metrik tabloları ve düzeltme sonrası tüm anlatım metni `%100` tam uyumlu. |
| 9 | `README.md` | Proje ana dokümantasyonu ve aşama takip tablosu | **PASSED** | Aşama 1–4 geçmişi korundu, Aşama 5 sayıları tam uyumlu, Aşama 6 `Planlandı (Onay Bekliyor)`. |
| 10 | Aşama 1–4 Kod, Defter ve Raporları (`src/*`, `tests/*`, `notebooks/*`, `reports/phase_01..04/*`) | Geçmiş aşamaların değişmezliği (Immutability) | **PASSED** | `2a33fc8` (Faz 4 final commit) karşısında `0` satır fark; Drive `15` Faz 2 + `4` Faz 4 SHA-256 korundu. |

---

## 2. Kapsam ve Mimari Sınır Denetimi

1. **Yalnızca Sıralama Aşamasında Skor Birleştirme (Post-Processing Score Fusion):** `src/socially_enhanced_mf.py` modülünde yalnızca önceden eğitilmiş gizil faktör skorları ile eğitim verisinden türetilen sosyal tercih skorlarının aday kümesi üzerinde doğrusal konveks birleşimi uygulanmıştır.
2. **Yasaklı Karmaşık Mimarilerin Yokluğu:** Kod tabanında veya bağımlılıklarda grafik sinir ağları (`GNN`, `GCN`, `GAT`, `LightGCN`), derin öğrenme çatıları (`PyTorch`, `TensorFlow`, `Keras`), ortak sosyal-düzenlileştirmeli matris ayrıştırma (`SocialMF`, `SoRec`, `TrustSVD`), kullanıcı bazlı uyarlamalı $\alpha_u$ öğrenimi veya çok adımlı rastgele yürüyüş / graf yayılımı **kesinlikle bulunmamaktadır**.
3. **Ortak Değerlendirme Modülü Kullanımı:** Birincil warm-start metrikleri, C3 alt-grup metrikleri ve ikincil K2 filtresiz test metrikleri yeniden kodlanmadan doğrudan Aşama 3'te doğrulanan ortak `src/evaluation.py` (`evaluate_recommendations`, `evaluate_by_c3_subgroups`, `evaluate_secondary_unfiltered_test`) fonksiyonları çağrılarak hesaplanmıştır.

---

## 3. Matematiksel Formüller, Normalizasyon ve Sıralama Kuralları Denetimi (Karar K5 & C2)

### 3.1 Eğitim Verisi İzolasyonlu Sosyal Tercih Skoru (`compute_sparse_raw_social_matrix`)
- **Arkadaşlık Matrisi Doğrulaması (`load_and_verify_friendship_matrices`):** Aşama 2'de üretilen `friendship_adj_matrix.npz` ve `friendship_row_norm_matrix.npz` (`1.877 × 1.877`, `25.218` yönlü = `12.609` yönsüz kenar) yüklenirken simetri (`(adj - adj.T).nnz == 0`), öz-döngüsüzlük (`diagonal == 0`), pozitif dereceli `1.875` kullanıcı için satır toplamının `1.0` (`rtol=1e-12`) ve `0` aktif arkadaşlı `2` izole kullanıcı (`user_idx = [1219, 1364]`, `original_userID = [1355, 1518]`) için satır toplamının `0.0` olduğu programatik olarak doğrulanmaktadır.
- **Ham Sosyal Skor Eşitliği:** Yoğun matris açılımı yapılmadan seyrek `CSR` çarpımıyla
  $$\text{SocialScore}_{\text{raw}}(u, i) = (\tilde{A} \cdot R_{\text{train}})_{u, i} = \begin{cases} \dfrac{1}{|N_{\text{active}}(u)|} \sum_{v \in N_{\text{active}}(u)} \ln(1 + \text{weight}^{\text{train}}_{v, i}), & |N_{\text{active}}(u)| > 0 \\ 0.0, & |N_{\text{active}}(u)| = 0 \end{cases}$$
  hesaplanmaktadır. İç doğrulamada yalnızca `subtrain_matrix_log1p.npz` (`nnz = 487.386`), nihai testte yalnızca `outer_train_matrix_log1p.npz` (`nnz = 579.229`, `6.795,18 KB`) kullanılmış; doğrulama veya test etkileşimlerinin sosyal skorlara sızması yapısal olarak engellenmiştir.

### 3.2 Kullanıcı Bazlı Güvenli Aday Kümesi Normalizasyonu (Karar K5 & Düzeltme C2)
Her kullanıcı $u$ için normalizasyon tüm katalog üzerinden değil, **yalnızca eğitimde dinlenmemiş aday kümesi** $C_u = I_{\text{train}} \setminus I_{\text{train}}(u)$ (`candidate_mask == True`) üzerinden hesaplanmakta; eğitimde görülen sanatçılar $-\infty$ olarak maskelenmektedir:
1. **MF Aday Min-Max Normalizasyonu (`normalize_mf_scores_on_candidates`):** $s_{\max}(u) > s_{\min}(u)$ iken $(\text{MFScore}(u,i) - s_{\min}(u)) / (s_{\max}(u) - s_{\min}(u)) \in [0, 1]$ uygulanmakta; $s_{\max}(u) = s_{\min}(u)$ sıfır-aralık sınır durumunda sıfıra bölmeyi önlemek üzere tüm adaylara sabit **`0.5`** atanmaktadır (`zero_range_fallback = True`).
2. **Sosyal Aday Maksimum Normalizasyonu (`normalize_social_scores_on_candidates`):** $g_{\max}(u) = \max_{j \in C_u} \text{SocialScore}_{\text{raw}}(u, j) > 0$ iken $\text{SocialScore}_{\text{raw}}(u, i) / g_{\max}(u) \in [0, 1]$ (`0 -> 0` korunarak) uygulanmakta; $g_{\max}(u) = 0$ durumunda tüm adaylara sabit **`0.0`** atanmaktadır (`zero_social_signal = True`).
3. **Birleştirme, Maskeleme ve Eşitlik Bozma (`compute_fused_scores_for_user` & `generate_socially_enhanced_recommendations`):**
   $$\text{FinalScore}(u, i) = \alpha \cdot \text{NormalizedMF}(u, i) + (1 - \alpha) \cdot \text{NormalizedSocial}(u, i), \qquad \alpha \in [0.0, 1.0]$$
   Aday kümesi kesin olarak `I_train` (`15.304` sanatçı) ile sınırlandırılmış, kullanıcının eğitim sanatçıları $-\infty$ ile dışlanmış ve sıralama `np.lexsort((artist_idx_grid, -fused_scores))` ile önce azalan `FinalScore`, eşitlikte artan `artist_idx` kuralına göre `%100` deterministik biçimde gerçekleştirilmiştir (`batch_size = 256` parti bellek sınırı ile tam parti değişmezliği doğrulanmıştır).
4. **İzole / Sinyalsiz Kullanıcı Geri Dönüşü (C2 Fallback):** `2` izole kullanıcı (`user_idx = 1219, 1364`) için $g_{\max}(u) = 0 \implies \text{NormalizedSocial}(u, i) = 0.0$ olduğundan, $\alpha^* = 0.75 > 0$ altında $\text{FinalScore}(u, i) = 0.75 \cdot \text{NormalizedMF}(u, i)$ pozitif doğrusal dönüşümü Aşama 4 MF Top-10 sıralamasını `%100` birebir yeniden üretmiştir (`check_9 = True`).

---

## 4. İç Doğrulama `alpha` Seçimi, Faz 4 Model Yeniden Kullanımı ve Test Kapsamı Denetimi (Karar K3)

1. **Dış Teste Sıfır Erişimle `alpha` Seçimi:** Onaylı teknik plandaki `14` aday değerin tamamı (`0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0`) yalnızca iç doğrulama kümesinde (`U_val = 1.872` warm kullanıcı; `outer_test_accessed = False`) değerlendirilmiştir. Eşitlik bozma kuralı `1e-12` tolerans içinde daha az sosyal müdahale gerektiren **daha yüksek $\alpha$** değerini tercih edecek biçimde doğru kodlanmıştır.
2. **Optimal $\alpha^* = 0.75$ ve Kontrol Noktaları:** Doğrulama eğrisi tek tepeli (unimodal) bir yapı sergileyerek **`\alpha^* = 0.75`** noktasında zirveye ulaşmış (`val NDCG@10 = 0.165066`, `P@10 = 0.114797`, `R@10 = 0.159821`) ve dış test öncesinde kilitlenmiştir. Başlangıç referans noktası $\alpha = 0.80$ (`0.162802`), tanısal saf-sosyal nokta $\alpha = 0.00$ (`0.127037`) ve tutarlılık kontrol noktası $\alpha = 1.00$ (`NDCG@10 = 0.153615`, `P@10 = 0.106464`, `R@10 = 0.147986` — Aşama 4'te kaydedilen $k = 16$ doğrulama metrikleriyle **`%100` özdeş**) eksiksiz doğrulanmıştır.
3. **Doğrulama vs. Nihai Model Ayrımının Şeffaflığı:** Aşama 4 yalnızca nihai `outer_train` ($k^* = 16$) modelini diske kaydettiği için, `outer_train` içinde yer alan `val` etkileşimlerinin doğrulama aşamasına sızmasını önlemek adına `subtrain_matrix_log1p.npz` üzerinde yalnızca iç doğrulama için deterministik `TruncatedSVD(n_components=16, random_state=42)` kurulduğu; nihai dış test değerlendirmesinde ise kaydedilmiş Aşama 4 `outer_train` modelinin `load_phase04_mf_model` ile **hiç yeniden eğitilmeden salt-okunur** yüklendiği hem kodda hem tüm raporlarda açık biçimde belgelenmiştir (`check_5 = True`, `check_8_alpha_1_0_matches_phase04_mf_100pct = True`).
4. **16 Zorunlu Test Alanının Tam Kapsamı (`tests/test_socially_enhanced_mf.py`):**

| Test Alanı # | Zorunlu Doğrulama Konusu | Kapsayan Test Fonksiyonu | Colab Durumu |
| :---: | :--- | :--- | :---: |
| 1–2 | Ham sosyal skor hesabı ($\tilde{A} R_{\text{train}}$) ve yalnızca eğitim verisi izolasyonu | `test_social_score_calculation_and_train_only_isolation` | **PASSED** |
| 3 | Satır-normalize arkadaşlık matrisi simetri, sıfır köşegen ve satır toplamı (`1.0` / `0.0`) değişmezleri | `test_friendship_matrix_loading_and_invariants` | **PASSED** |
| 4–7 | Aday kümesi MF Min-Max (`0.5` sabit geri dönüş) ve Sosyal Maksimum (`0.0` geri dönüş) normalizasyonları | `test_candidate_only_mf_and_social_normalizations_including_edge_cases` | **PASSED** |
| 8 | Konveks $\alpha$ birleştirme formülü ve `[0, 1]` sınır doğrulaması | `test_alpha_fusion_formula_exactness` | **PASSED** |
| 9 | İç doğrulamada $\alpha$ seçimi ve eşitlikte daha yüksek $\alpha$ kuralı | `test_validation_alpha_selection_and_higher_alpha_tie_break` | **PASSED** |
| 10 | `outer_test` dosyaları diskte yokken izole dizinde $\alpha$ seçimi (sıfır sızıntı kanıtı) | `test_no_outer_test_leakage_during_alpha_selection` | **PASSED** |
| 11–12 | Eğitim sanatçılarının dışlanması ve `I_train = 15.304` sözlük kısıtının korunması | `test_exclusion_of_training_artists_and_vocabulary_preservation` | **PASSED** |
| 13–14 | Artan `artist_idx` eşitlik bozma ve sinyalsiz kullanıcılarda $\alpha > 0$ MF geri dönüşü vs. $\alpha = 0$ davranışı | `test_deterministic_tie_breaking_and_no_social_signal_fallback` | **PASSED** |
| 15–16 | Doğrulama/dış testte $\alpha = 1.0$ Faz 4 MF eşdeğerliği, `batch_size={1,9,256}` değişmezliği ve eşleştirilmiş istatistik testi | `test_alpha_1_0_consistency_with_phase04_and_batch_invariance` | **PASSED** |

---

## 5. Google Colab Gerçek Yürütme, İstatistiksel Analiz ve Sayısal Tutarlılık Denetimi

### 5.1 Google Colab Yürütme Kanıtı ve Donanım Telemetrisi
- `notebooks/Phase_05_Socially_Enhanced_MF.ipynb` dosyasındaki hücre üst verileri (`executionInfo`) ve çıktıları gerçek Google Colab Linux çalışma zamanını kanıtlamaktadır: `in_google_colab = True`, `Linux-6.6.159+-x86_64-with-glibc2.39`, `Intel(R) Xeon(R) CPU @ 2.20GHz` (`2` çekirdek), toplam `12.67 GB` RAM (`11.32 GB -> 11.0 GB` kullanılabilir), süreç RSS belleği `272.77 MB -> 594.71 MB`, Python `tracemalloc` zirvesi `424.15 MB`, `git_commit_short = 9e9c844`.
- `8` kod hücresinin tamamı ardışık `execution_count = [1, 2, 3, 4, 5, 6, 7, 8]` ve `0` hata ile tamamlanmış; Hücre 8'de birleşik test paketi **`54 passed in 129.25s (0:02:09)`** (`8` Faz 1 + `14` Faz 2 + `10` Faz 3 + `13` Faz 4 + `9` Faz 5) sonucu vermiş ve Drive üzerindeki `15` Faz 2 + `4` Faz 4 dosyasının SHA-256 özetlerinin `%100` korunduğu doğrulanmıştır.

### 5.2 Eşleştirilmiş İstatistiksel Analiz, C3 Alt-Grupları ve Cold-Start (K2) Doğrulaması
- **Analiz Birimi ve Formül Doğruluğu (`run_paired_user_statistical_comparison`):** Kenar bağımlılığından kaçınmak üzere analiz birimi doğru biçimde eşleştirilmiş birincil değerlendirme kullanıcısı (`N = 1.875`) olarak seçilmiştir. `10.000` tekrarlı eşleştirilmiş yüzdelik bootstrap (`seed = 42`), sıfır olmayan farklar üzerinde iki yönlü Wilcoxon işaretli sıra testi (`zero_method="wilcox"`), eşleştirilmiş `Cohen's d_z = mean_diff / std_diff(ddof=1)` ve sıra-iki-serili korelasyon `r_rb = (R^+ - R^-) / (N_nz * (N_nz + 1) / 2)` matematiksel olarak bağımsız kontrolle doğrulanmıştır (`NDCG@10` için `N_nz = 1.230`, `W = 310.537,0`, `r_rb = +0.179629`, `p = 4.8441e-08`, `%95 GA = [+0.005798, +0.011660]`, `d_z = +0.135424`).
- **Dengeli Akademik Çerçeve:** Raporlar yüksek istatistiksel anlamlılık ($p = 4.84 \times 10^{-8}$) ile mütevazı pratik etki büyüklüğü (`+%4,14` bağıl `NDCG@10` artışı, `d_z = +0.1354`, `679` iyileşen vs. `551` düşen kullanıcı) arasındaki ayrımı abartısız ve bilimsel olgunlukla sunmaktadır.
- **C3 Alt-Grupları ve K2 Cold-Start Ayrımı:** C3 arkadaş sayısı alt-grupları *arasındaki* farkların betimsel/nedensel olmayan doğası açıkça vurgulanmış; alt-gruplar *içinde* Faz 5 − Faz 4 karşılaştırmasının tüm bağlı gruplarda pozitif olduğu (`1–3 arkadaş`: `+0.004470`, `4–15 arkadaş`: `+0.011154`, `16+ arkadaş`: `+0.009923`) ve `no_usable_social_signal` (`N = 2`) grubunda farkın tam `0.000000` olduğu doğrulanmıştır. Cold-start dış test etkileşimleri (`2.435 / 18.562 = %13,12`, `2.313` sanatçı, `1.076` kullanıcı) birincil warm-start metriklerinden kesin biçimde ayrı tutulmuştur.

### 5.3 Çapraz Belge Sayısal Parite Özeti (6 Ondalık Basamak Kontrolü)
Aşağıdaki tüm temel metriklerin `Phase_05_Socially_Enhanced_MF.ipynb`, `phase05_metrics_summary.json`, `Phase_05_Implementation_Summary.json`, `Phase_05_Implementation_Report.md`, `Phase_05_Implementation_Report.docx` ve `README.md` genelinde **virgülden sonra 6 basamağa kadar `%100` birebir örtüştüğü** teyit edilmiştir:
- **Doğrulama Seçimi (`U_val = 1.872`):** `alpha* = 0.75` (`P@10 = 0.114797`, `R@10 = 0.159821`, `NDCG@10 = 0.165066`, `Hit Rate@10 = 0.640491`, `684` sanatçı); `alpha = 0.80` (`0.162802`); `alpha = 0.00` (`0.127037`); `alpha = 1.00` (`0.153615`).
- **Nihai Dış Test Birincil Warm-Start (`U_eval = 1.875`):** `Precision@10 = 0.168533` (`+0.004747` / `+2.90%`), `Recall@10 = 0.187766` (`+0.006896` / `+3.81%`), `NDCG@10 = 0.218773` (`+0.008698` / `+4.14%`), `Hit Rate@10 = 0.746133` (`1.399 / 1.875`), önerilen benzersiz sanatçı `615 / 15.304` (`%4,0186`, `+132.95%`).
- **İkincil K2 Filtresiz Test:** `U_eval = 1.875` için `0.168533 / 0.171136 / 0.207144`; `U_active = 1.877` için `0.168354 / 0.170954 / 0.206923`.

---

## 6. Tespit Edilen Bulgular ve Giderim Kaydı (Kritik: 0 · Majör: 0 · Minör: 4/4 Giderildi)

- **Kritik Bulgular:** **Yok (`0`)**
- **Majör Bulgular:** **Yok (`0`)**
- **Minör Editöryal Bulgular ve Nihai Commit Öncesi Giderim Durumu (`4/4` Tamamlandı):**

| # | Bağımsız QA Tarafından Tespit Edilen Minör Anlatım Notu | Nihai Commit Öncesi Uygulanan Giderim | Durum |
| :---: | :--- | :--- | :---: |
| M1 | `Phase_05_Implementation_Report.md` §4 anlatımında `subtrain` sosyal matrisi için `nnz = 528.887` yazılması (JSON kaydı: `487.386`) | Rapor üreteci doğrudan `VAL['social_matrix_subtrain_nnz']` (`487.386`) değerini okuyacak biçimde güncellendi. | **GİDERİLDİ** |
| M2 | §7.3 anlatımında en az 1 cold-start test öğesi bulunan kullanıcı sayısının `953` yazılması (JSON kaydı: `1.076`) | Rapor üreteci doğrudan `CS['active_users_with_at_least_1_cold_start_test_item']` (`1.076`) değerini okuyacak biçimde güncellendi. | **GİDERİLDİ** |
| M3 | §5 ve §10.1 anlatımında `social_mf_top10_recommendations.csv` satır sayısının `1.877 × 10 = 18.770` ve bellek yuvarlamasının `6.795,21 KB` yazılması | `1.875 birincil değerlendirme kullanıcısı × 10 öneri (18.750 satır)` ve tam `6.795,18 KB` olarak güncellendi. | **GİDERİLDİ** |
| M4 | Yardımcı dosya adının metinde `user_friend_matrix_row_norm.npz`, parti kontrolünün `batch_size=37` ve `user_idx=736` örneğinin yalnızca ilk 5 sıra olarak yazılması | Tam dosya adı `friendship_row_norm_matrix.npz`, `batch_size=7` & `{1, 9, 256}` ve `user_idx=736` tam Top-10 warm isabetleri (*Christina Aguilera* sıra 7, *Lady Gaga* sıra 10) eklendi. | **GİDERİLDİ** |

---

## 7. Sonuç ve Aşama 6 Öncesi Durdurma Sınırı Doğrulaması

- **Nihai Denetim Kararı:** **QA PASSED (ONAYLANDI)** — Aşama 5 (Socially Enhanced Matrix Factorization — Yöntem 3) uygulaması metodolojik doğruluk, matematiksel formülasyon, veri sızıntısızlığı, dondurulmuş Aşama 4 modelinin yeniden kullanımı, istatistiksel çıkarım titizliği ve Google Colab tekrarlanabilirliği açılarından onaylı **Aşama 2 Teknik Planı (v2.0)** gereksinimlerini eksiksiz karşılamaktadır.
- **Durdurma Sınırı Doğrulaması:** Çalışma dizininde Aşama 6'ya ait hiçbir kod, betik, defter veya rapor oluşturulmadığı (`README.md` üzerinde Aşama 6 durumunun `Planlandı (Onay Bekliyor)` olarak korunduğu) bağımsız olarak doğrulanmıştır. Proje, bağımsız inceleme ve açık kullanıcı onayı için Aşama 6 öncesinde güvenli biçimde durdurulmuştur.
