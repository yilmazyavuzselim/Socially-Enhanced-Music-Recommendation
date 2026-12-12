# Aşama 6 Nihai Karşılaştırmalı Değerlendirme ve Sonuç Raporu: Üç Müzik Öneri Yaklaşımının Sentezi

**Proje:** Socially Enhanced Music Recommendation Using Matrix Factorization  
**Kurum / Program:** Gazi Üniversitesi — Bilgisayar Mühendisliği Yüksek Lisans Programı  
**Ders:** Sosyal Ağ Analizi ve Güvenliği  
**Veri Seti:** Yalnızca Last.fm HetRec 2011 (`hetrec2011-lastfm-2k`)  
**Aşama:** Faz 6 — Üç Yöntemin Karşılaştırmalı Değerlendirilmesi ve Nihai Sonuç Raporu  
**Durum:** Tamamlandı (`54/54` Mevcut Test PASSED · Bağımsız Salt-Okunur QA Denetiminden Geçti · Yeni Deney / Model Üretilmedi)  
**Rapor Tarihi:** 2026-12-06 18:03 UTC  
**GitHub Repository:** https://github.com/yilmazyavuzselim/Socially-Enhanced-Music-Recommendation  
**Temel Araştırma Sorusu:** *"Kullanıcıların kendi dinleme geçmişlerine ek olarak sosyal arkadaşlık bilgilerinin dahil edilmesi müzik öneri performansını artırır mı?"*  
**Doğrulanan Kaynak Raporlar ve Commitler:**  
- Aşama 1 Veri Seti İncelemesi (v1.1): [`Dataset_Inspection_Report.md`](../phase_01_dataset_inspection/Dataset_Inspection_Report.md) · [`Dataset_Inspection_Summary.json`](../phase_01_dataset_inspection/Dataset_Inspection_Summary.json)  
- Aşama 2 Teknik Plan (v2.0) ve Ön İşleme (`56b7c9f`): [`Phase_02_Technical_Plan.md`](../phase_02_preprocessing/Phase_02_Technical_Plan.md) · [`Phase_02_Implementation_Summary.json`](../phase_02_preprocessing/Phase_02_Implementation_Summary.json)  
- Aşama 3 Yöntem 1 — Popularity Baseline (`b37645f`): [`Phase_03_Implementation_Report.md`](../phase_03_popularity/Phase_03_Implementation_Report.md) · [`Phase_03_Implementation_Summary.json`](../phase_03_popularity/Phase_03_Implementation_Summary.json)  
- Aşama 4 Yöntem 2 — Matrix Factorization (`2a33fc8`): [`Phase_04_Implementation_Report.md`](../phase_04_matrix_factorization/Phase_04_Implementation_Report.md) · [`Phase_04_Implementation_Summary.json`](../phase_04_matrix_factorization/Phase_04_Implementation_Summary.json)  
- Aşama 5 Yöntem 3 — Socially Enhanced MF (`32ae664`): [`Phase_05_Implementation_Report.md`](../phase_05_socially_enhanced_mf/Phase_05_Implementation_Report.md) · [`Phase_05_Implementation_Summary.json`](../phase_05_socially_enhanced_mf/Phase_05_Implementation_Summary.json)  
- Aşama 6 Bağımsız QA Raporu: [`Phase_06_Independent_QA_Report.md`](Phase_06_Independent_QA_Report.md)

> **Çalışma Sınırı ve İzlenebilirlik Notu:** Bu aşamada hiçbir yeni algoritma, model, alt-grup veya ek deney geliştirilmemiştir. Aşama 1–5 kapsamındaki hiçbir dosya değiştirilmemiştir. Raporlanan tüm metrikler, farklar, güven aralıkları ve grafikler doğrudan Aşama 3, 4 ve 5'te Google Colab üzerinde doğrulanmış JSON özetlerinden ve kullanıcı bazlı metrik tablolarından izlenebilir biçimde türetilmiştir (`0` kaynak uyuşmazlığı).

---

## 1. Ortak Deney Protokolü ve Üç Öneri Yönteminin Tanımı

Üç öneri yaklaşımının adil ve yanlılıksız biçimde karşılaştırılabilmesi için tüm yöntemler **Aşama 2 Teknik Planı (v2.0 — Kararlar K1–K5, Düzeltmeler C1–C3)** ile kilitlenen birebir aynı veri kümesi ve değerlendirme protokolü üzerinde çalıştırılmıştır:

| Ortak Protokol Bileşeni | Doğrulanmış Sabit Değer (Yöntem 1, Yöntem 2 ve Yöntem 3 İçin Ortak) | Kaynak Referansı |
| :--- | :--- | :--- |
| **Aktif Kullanıcı Kümesi (K1)** | `1.877 / 1.892` kullanıcı (`min_interactions >= 5`, `%99,21` koruma; `92.801` etkileşim) | `Phase_02_Implementation_Summary.json` |
| **Dış Eğitim / Test Ayrımı (C1)** | Kullanıcı bazlı deterministik `%80 / %20` ayrım (`seed_u = 42 + original_userID`): **`74.239`** `outer_train` / **`18.562`** `outer_test` (`0` çakışma) | `phase02_metadata.outer_split` |
| **İç Doğrulama Ayrımı (K3)** | `outer_train` üzerinde `%80 / %20` (`seed_u_val = 10042 + original_userID`): **`59.391`** `subtrain` / **`14.848`** `val` (`U_val = 1.872` warm kullanıcı; `outer_test_accessed = False`) | `phase02_metadata.inner_validation_split` |
| **Aday Sanatçı Sözlüğü (K2)** | Yalnızca dış eğitimde görülen **`I_train = 15.304`** sanatçı; her kullanıcının kendi `outer_train` geçmişi önerilerden `%100` dışlanır | `src/evaluation.py` & Faz 3–5 JSON |
| **Birincil Değerlendirme Kümesi** | **`U_eval = 1.875`** birincil warm-start kullanıcısı (`16.127` warm test etkileşimi = `%86,88`; sıfır warm öğeli `2` kullanıcı `[745, 1847]` üç yöntemde de aynı biçimde kapsam dışı) | Faz 3–5 `primary_warm_start_metrics` |
| **Cold-Start Ayrımı (K2)** | `2.435 / 18.562` (`%13,12`) cold-start test etkileşimi (`2.313` eğitim-dışı sanatçı, `1.076` etkilenen kullanıcı) birincil metriklerden ayrı raporlanır | Faz 3–5 `cold_start_test_report` |
| **Öneri Listesi ve Üst Sınır** | Kullanıcı başına tam **`Top-10`** öneri (`18.750` toplam öneri); `1.097` kullanıcıda `< 10` warm test öğesi bulunduğundan teorik warm `Precision@10` tavanı = **`0.860107`** | `src/evaluation.py` |

### Karşılaştırılan Üç Öneri Yaklaşımı

1. **Yöntem 1 — Popularity-Based Recommendation (Aşama 3, Karar K4):** Kişiselleştirme ve sosyal ağ bilgisi kullanmayan temel referans (baseline) modelidir. Sanatçılar yalnızca `outer_train` içindeki benzersiz dinleyici sayısına (`unique_listeners_train`), eşitlik hâlinde toplam `log1p(play_count)` ağırlığına ve artan `artist_idx` değerine göre sıralanır; her kullanıcıya henüz dinlemediği en popüler 10 sanatçı önerilir.
2. **Yöntem 2 — Matrix Factorization (`scikit-learn TruncatedSVD`, $k^* = 16$, Aşama 4):** Sosyal arkadaşlık bilgisi kullanmadan yalnızca kullanıcı–sanatçı `log1p(play_count)` seyrek etkileşim matrisi üzerinde düşük dereceli gizil faktör temsilleri öğrenen işbirlikçi filtreleme yaklaşımıdır. İç doğrulama kümesinde `k ∈ {16, 32, 50, 64, 100}` adayları arasından en yüksek doğrulama `NDCG@10 = 0.153615` skoruyla **`k* = 16`** seçilmiş ve tam `outer_train` üzerinde bir kez yeniden eğitilerek diske kaydedilmiştir.
3. **Yöntem 3 — Socially Enhanced Matrix Factorization (Aşama 5, Karar K5 & C2):** **Ortaklaşa eğitilmiş (jointly trained) yeni bir matris ayrıştırma modeli veya grafik sinir ağı DEĞİLDİR.** Aşama 4'te eğitilip dondurulan **`k* = 16` `TruncatedSVD` modelini hiçbir yeniden eğitim yapmadan salt-okunur olarak kullanır**; sıralama aşamasında her kullanıcının eğitimde görmediği aday sanatçılar ($C_u$) üzerinde normalize edilmiş kişisel MF skorları ile satır-normalize aktif arkadaşlık matrisi üzerinden yalnızca arkadaşların eğitim dinleme geçmişinden türetilen normalize sosyal tercih skorlarını doğrusal olarak birleştirir ($\alpha \cdot \text{NormalizedMF} + (1 - \alpha) \cdot \text{NormalizedSocial}$). İç doğrulama ızgarasında (`14` aday $\alpha \in [0.0, 1.0]$) seçilip kilitlenen optimal ağırlık **`\alpha^* = 0.75`** (`%75` kişisel MF + `%25` sosyal tercih; doğrulama `NDCG@10 = 0.165066` vs. $\alpha = 1.0$ saf MF `0.153615`) olmuştur. Aktif arkadaşı bulunmayan kullanıcılar (`N = 2`) C2 kuralı gereği otomatik ve kesintisiz biçimde `%100` Aşama 4 MF sıralamasına geri döner.

---

## 2. Üç Yöntemin Birincil Performans Karşılaştırması (`U_eval = 1.875`, Warm-Start)

Kaynak JSON dosyalarından (`Phase_03_Implementation_Summary.json`, `Phase_04_Implementation_Summary.json`, `Phase_05_Implementation_Summary.json`) birebir doğrulanan birincil warm-start metrikleri aşağıda tek tabloda sunulmuştur:

| Öneri Yöntemi (`U_eval = 1.875`, `Top-10`) | `Precision@10` | `Recall@10` | `NDCG@10` *(Ana Sıralama Ölçütü)* | `Hit Rate@10` (`≥ 1` İsabet Alan Kullanıcı) | Önerilen Benzersiz Sanatçı (`I_train = 15.304`) | Teorik Warm `P@10` Tavanına Oran (`0.860107`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Yöntem 1: Popularity Baseline** *(Faz 3)* | `0.069173` | `0.075586` | `0.081573` | `0.390933` (`733 / 1.875` = `%39,09`) | `26` (`%0,1699`) | `%8,04` |
| **Yöntem 2: Matrix Factorization (`TruncatedSVD`, `k*=16`)** *(Faz 4)* | `0.163787` | `0.180869` | `0.210075` | `0.735467` (`1.379 / 1.875` = `%73,55`) | `264` (`%1,7250`) | `%19,04` |
| **Yöntem 3: Socially Enhanced MF (`k*=16`, `α*=0.75`)** *(Faz 5)* | **`0.168533`** | **`0.187766`** | **`0.218773`** | **`0.746133`** (`1.399 / 1.875` = **`%74,61`**) | **`615`** (**`%4,0186`**) | **`%19,59`** |

![Üç Öneri Yönteminin Dört Temel Metrik Üzerinden Karşılaştırması](figures/fig01_three_methods_core_metrics.png)

![Üç Yöntemin Tek Tablo Karşılaştırma Özeti](figures/fig03_three_methods_summary_table.png)

---

## 3. İkili Performans Farkları Analizi (Mutlak Fark, Göreli `%` ve Yüzde Puan `pp`)

Aşağıdaki tablo üç yöntem arasındaki tüm ikili farkları tam duyarlıklı kaynak akümülatörlerinden (`exact_*_at_k` ve isabet sayıları `/ 1.875`) bağımsız olarak hesaplayarak mutlak fark, göreli yüzde değişim (`%`) ve `Hit Rate@10` için yüzde puan (`pp`) cinsinden ayrı ayrı göstermektedir:

| Karşılaştırma Çifti | `Precision@10` Fark (`Göreli %`) | `Recall@10` Fark (`Göreli %`) | `NDCG@10` Fark (`Göreli %`) | `Hit Rate@10` Fark (`% Puan` / `Göreli %` / Ek Kullanıcı) | Katalog Kapsamı Farkı (`Sanatçı` / `Göreli %`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **1. MF − Popularity** *(Kişisel Dinleme Geçmişinin Katkısı)* | `+0.094613` (`+136.78%`) | `+0.105284` (`+139.29%`) | `+0.128502` (`+157.53%`) | `+0.344533` (**`+34.45 pp`** / `+88.13%` / `+646` kullanıcı) | `+238` sanatçı (`+915.38%` · `+1,56 pp`) |
| **2. Socially Enhanced MF − MF** *(Sosyal Arkadaşlık Katkısı — **Ana Araştırma Sorusu**)* | **`+0.004747`** (**`+2.90%`**) | **`+0.006896`** (**`+3.81%`**) | **`+0.008698`** (**`+4.14%`**) | **`+0.010667`** (**`+1.07 pp`** / **`+1.45%`** / **`+20` kullanıcı**) | **`+351` sanatçı** (**`+132.95%`** · **`+2,29 pp`**) |
| **3. Socially Enhanced MF − Popularity** *(Toplam İyileşme)* | `+0.099360` (`+143.64%`) | `+0.112180` (`+148.41%`) | `+0.137200` (`+168.19%`) | `+0.355200` (**`+35.52 pp`** / `+90.86%` / `+666` kullanıcı) | `+589` sanatçı (`+2265.38%` · `+3,85 pp`) |

> **Yuvarlama Şeffaflığı Notu:** Tablodaki mutlak farklar Aşama 3–5 kaynak JSON dosyalarındaki tam duyarlıklı kayan nokta değerlerinden (`exact_precision_at_k`, `exact_recall_at_k`, `exact_ndcg_at_k` ve `users_with_at_least_1_hit / 1875`) hesaplanıp 6 ondalığa yuvarlanmıştır (`Precision@10` toplam warm isabet sayıları: Popularity `1.297`, MF `3.071`, Social MF `3.160` `/ 18.750`). Önceden 6 ondalığa yuvarlanmış gösterim sayılarının doğrudan birbirinden çıkarılması 6. ondalık basamakta `0.000001` yuvarlama farkı verebilir (ör. `0.168533 - 0.163787 = 0.004746` iken tam fark `89 / 18.750 = +0.00474667 -> +0.004747`; `0.746133 - 0.735467 = 0.010666` iken tam fark `20 / 1.875 = +0.01066667 -> +0.010667` = `+1,0667` yüzde puan). Her iki değer de `Phase_06_Final_Comparative_Summary.json` içinde açıkça kayıtlıdır.

### Kademeli Katkı Ayrıştırması (Büyüklük Sırası Analizi)
- **Birincil Sıçrama (Kişiselleştirme — MF vs. Popularity):** Genel popülerlikten kişisel gizil faktör modeline geçiş `NDCG@10` skorunu `0.081573`'ten `0.210075`'e (`+0.128502`, **`+%157,53`**) ve en az 1 isabet alan kullanıcı oranını `%39,09`'dan `%73,55`'e (**`+34,45` yüzde puan**, `+646` kullanıcı) taşımıştır. Toplam performans kazancının yaklaşık **`%93,7`'si** (`0.128502 / 0.137200`) kullanıcının kendi dinleme geçmişini modellemekten gelmektedir.
- **İkincil Tamamlayıcı İyileşme (Sosyal Entegrasyon — Social MF vs. MF):** Aynı dondurulmuş $k^*=16$ MF modelinin üzerine sıralama aşamasında arkadaşların eğitim dinleme sinyali ($\alpha^* = 0.75$) eklendiğinde `NDCG@10` **`+0.008698` (`+%4,14`)**, `Recall@10` **`+0.006896` (`+%3,81`)**, `Precision@10` **`+0.004747` (`+%2,90`, net `+89` ek doğru öneri)** ve `Hit Rate@10` **`+1,07` yüzde puan (`+%1,45` göreli, net `+20` ek kullanıcı)** artmıştır. Toplam `NDCG@10` kazancının kalan **`%6,3`'lük** bölümü sosyal arkadaşlık bilgisinden kaynaklanmakta olup, önerilen benzersiz sanatçı sayısı `264`'ten `615`'e (**`+%132,95`**) genişlemiştir.

![Socially Enhanced MF vs. MF Göreli Değişim Grafiği](figures/fig02_social_mf_vs_mf_relative_changes.png)

---

## 4. Eşleştirilmiş Kullanıcı Bazlı İstatistiksel Analiz ve Metodolojik Yorum (`N = 1.875`)

Aşama 5'te `U_eval = 1.875` eşleştirilmiş kullanıcı üzerinde gerçekleştirilen parametrik olmayan istatistiksel karşılaştırma sonuçları (`Phase_05_Implementation_Summary.json` -> `statistical_comparison_vs_phase04_mf`) aşağıda doğrulanarak özetlenmiştir:

| Metrik (`N = 1.875` Eşleştirilmiş Kullanıcı) | Faz 4 MF Ort. | Faz 5 Social MF Ort. | Ort. Fark ($\bar{\Delta}$) | Bootstrap `%95` Güven Aralığı (`10.000` tekrar, `seed=42`) | Wilcoxon `W` (`N_sıfırdışı`) | İki Yönlü `p`-Değeri | Kullanıcı Dağılımı (`İyileşen / Değişmeyen / Gerileyen`) | `Cohen's d_z` | `Rank-Biserial r` |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: | :---: | ---: | ---: |
| **NDCG@10 *(Birincil)*** | `0.210075` | **`0.218773`** | **`+0.008698`** (`+4.14%`) | **`[+0.005798, +0.011660]`** (`SE = 0.001485`) | `310537.0` (`1.230`) | **`4.8441e-08`** | **`679` (`%36,21`) / `645` (`%34,40`) / `551` (`%29,39`)** | `+0.1354` | `+0.1796` |
| **Precision@10** | `0.163787` | **`0.168533`** | **`+0.004747`** (`+2.90%`) | **`[+0.001920, +0.007573]`** (`SE = 0.001445`) | `65052.5` (`556`) | **`8.7992e-04`** | `316` (`%16,85`) / `1.319` (`%70,35`) / `240` (`%12,80`) | `+0.0758` | `+0.1598` |
| **Recall@10** | `0.180869` | **`0.187766`** | **`+0.006896`** (`+3.81%`) | **`[+0.003436, +0.010365]`** (`SE = 0.001762`) | `62889.5` (`556`) | **`1.1944e-04`** | `316` (`%16,85`) / `1.319` (`%70,35`) / `240` (`%12,80`) | `+0.0901` | `+0.1877` |

### İstatistiksel Anlamlılık, Pratik Etki Büyüklüğü ve Ağ Bağımlılığı Sınırlılığı
1. **İstatistiksel Anlamlılık ile Pratik Etki Büyüklüğünün Ayrımı:** `NDCG@10` için `10.000` tekrarlı eşleştirilmiş bootstrap `%95` güven aralığı (`[+0.005798, +0.011660]`) sıfırın tamamen üzerindedir ve Wilcoxon testi ($p = 4,84 \times 10^{-8}$) ortalama artışın şans eseri ortaya çıkma olasılığının çok düşük olduğunu göstermektedir. **Buna karşılık pratik etki büyüklüğü mütevazıdır (modest):** `Cohen's d_z = +0.1354` ve `rank-biserial r = +0.1796` standart etki büyüklüğü ölçeklerinde "küçük" aralığındadır; `Precision@10` bazında kullanıcı başına ortalama artış `+0.004747` (her `1.000` kullanıcıya sunulan `10.000` öneride yaklaşık `+47,5` ek isabet) düzeyindedir. Dolayısıyla sosyal bilgi devrimsel bir sıçrama değil, tutarlı bir ince ayar (refinement) sağlamaktadır.
2. **Kullanıcılar Arası Ağ Bağımlılığı Sınırlılığı:** Analiz birimini kenar (arkadaş çifti) yerine kullanıcı (`N = 1.875`) olarak seçmek Aşama 1'deki çiftler arası örneklem şişmesini önlese de, sosyal ağdaki kullanıcılar birbirinden **tamamen bağımsız (i.i.d.) değildir**. Aktif kullanıcıların `%97,18`'i (`1.824` düğüm) tek bir dev bağlı bileşende yer aldığından ortak arkadaş komşulukları ($\tilde{F}_{u,\cdot}$) kullanıcılar arasında örtüşmektedir. Bu ağ öz-ilişkisi (network autocorrelation) nedeniyle standart kullanıcı bazlı bootstrap güven aralıkları ve Wilcoxon $p$-değerleri, tamamen bağımsız ağ kümelerine kıyasla bir miktar iyimser olabilir.
3. **Nedensellik İddiasının Bulunmaması:** Gözlenen iyileşme, "arkadaşların bir kullanıcıyı belirli sanatçıları dinlemeye ikna ettiği" (sosyal bulaşma / nedensel etki) anlamına **gelmez**. Zaman damgasız gözlemsel ağ verisinde benzer müzik zevkine sahip kişilerin arkadaş olma eğilimi (**homofili / seçilim**) ile sosyal etki birbirinden ayrılamaz; bu çalışma yalnızca arkadaşların eğitim verisindeki tercihlerinin **tahmin edici bir yardımcı sinyal (predictive signal)** olarak sıralama doğruluğuna katkısını ölçmektedir.

---

## 5. C3 Arkadaş Sayısı Alt-Grupları ve K2 Cold-Start Karşılaştırması

### 5.1 C3 Arkadaş Sayısı Alt-Grupları Analizi *(Betimsel, Nedensel Olmayan Değerlendirme)*

| C3 Aktif Arkadaş Alt-Grubu | Kullanıcı (`N`, Pay) | Ort. Warm Öğe | Faz 3 Popularity `NDCG@10` | Faz 4 MF `NDCG@10` | Faz 5 Social MF `NDCG@10` | `Social MF − MF` `NDCG@10` Farkı (`Göreli %`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `1-3_friends` (1–3 aktif arkadaş) | `593` (`%31,63`) | `8.3086` | `0.037866` | `0.151182` | **`0.155652`** | **`+0.004470` (`+2.96%`)** |
| `4-15_friends` (4–15 aktif arkadaş) | `777` (`%41,44`) | `8.5418` | `0.067304` | `0.200414` | **`0.211568`** | **`+0.011154` (`+5.57%`)** |
| `16+_friends` (16+ aktif arkadaş) | `503` (`%26,83`) | `9.0318` | `0.155465` | `0.294379` | **`0.304302`** | **`+0.009923` (`+3.37%`)** |
| `no_usable_social_signal` (Sosyal sinyalsiz — C2 MF geri dönüşü) | `2` (`%0,11`) | `10.0000` | `0.000000` | `0.222378` | **`0.222378`** | **`+0.000000` (`+0.00%`)** |

| C3 Alt-Grubu (`N`) | `Precision@10`: `MF → Social MF` (`Fark / %`) | `Recall@10`: `MF → Social MF` (`Fark / %`) | `Hit Rate@10`: `MF → Social MF` (`% Puan / Göreli %`) |
| :--- | ---: | ---: | ---: |
| `1-3_friends` (1–3 aktif arkadaş) (`N=593`) | `0.119224` → **`0.121754`** (`+0.002530` / `+2.12%`) | `0.134504` → **`0.140094`** (`+0.005590` / `+4.16%`) | `0.634064` → **`0.642496`** (`+0.84 pp` / `+1.33%`) |
| `4-15_friends` (4–15 aktif arkadaş) (`N=777`) | `0.156628` → **`0.161647`** (`+0.005019` / `+3.20%`) | `0.176983` → **`0.183120`** (`+0.006137` / `+3.47%`) | `0.752896` → **`0.758044`** (`+0.51 pp` / `+0.68%`) |
| `16+_friends` (16+ aktif arkadaş) (`N=503`) | `0.227237` → **`0.234195`** (`+0.006958` / `+3.06%`) | `0.241458` → **`0.251094`** (`+0.009636` / `+3.99%`) | `0.827038` → **`0.848907`** (`+2.19 pp` / `+2.64%`) |
| `no_usable_social_signal` (Sosyal sinyalsiz — C2 MF geri dönüşü) (`N=2`) | `0.200000` → **`0.200000`** (`+0.000000` / `+0.00%`) | `0.200000` → **`0.200000`** (`+0.000000` / `+0.00%`) | `1.000000` → **`1.000000`** (`+0.00 pp` / `+0.00%`) |

![C3 Arkadaş Sayısı Alt-Grupları Karşılaştırma Grafiği](figures/fig04_c3_friend_subgroups_comparison.png)

- **Alt-Gruplar İçi Tutarlı Yön:** Aktif arkadaşı bulunan her üç alt-grupta da Socially Enhanced MF, aynı kullanıcılar üzerinde saf MF modelini tüm dört metrikte geride bırakmıştır. En belirgin bağıl `NDCG@10` iyileşmesi **`4–15 arkadaş` grubunda (`+0.011154` / `+%5,57`)** gözlenmiştir (`1–3 arkadaş` grubunda dar örneklem nedeniyle `+%2,96`, `16+ arkadaş` grubunda ise zaten yüksek olan baz MF skoru ve geniş arkadaş ortalamasının seyrelmesi nedeniyle `+%3,37`).
- **Sinyalsiz Kullanıcılarda Güvenli Davranış (`N = 2`):** Aktif arkadaşı bulunmayan `2` kullanıcıda (`original_userID = 1355, 1518`) C2 kuralı tam beklendiği gibi çalışmış ve tüm metriklerde `0.000000` farkla Aşama 4 MF önerileri korunmuştur.
- **Betimsel Çerçeve Uyarısı:** Alt-gruplar *arasında* `1–3 arkadaş` (`0.155652`) → `4–15 arkadaş` (`0.211568`) → `16+ arkadaş` (`0.304302`) şeklinde yükselen mutlak performans düzeyi **arkadaş sayısının nedensel bir sonucu değildir**. Tabloda görüldüğü üzere sosyal bilgiyi hiç kullanmayan Popularity (`0.037866 -> 0.067304 -> 0.155465`) ve saf MF (`0.151182 -> 0.200414 -> 0.294379`) modellerinde de aynı eğilim mevcuttur; çünkü yüksek dereceli kullanıcıların ortalama warm test öğesi sayısı (`8.3086 -> 8.5418 -> 9.0318`) ve ana akım / ortak dinleme örtüşmesi yapısal olarak daha yüksektir.

### 5.2 K2 İkincil Filtresiz Test Kümesi Özeti (Cold-Start Dahil Betimsel Referans)

Dış testteki `2.435` cold-start etkileşimi (`%13,12`) aday sözlüğü `I_train` dışında kaldığından üç yöntem tarafından da önerilemez; bu öğeler paydaya dahil edildiğinde (`U_eval = 1.875` filtresiz dış test) yöntemlerin göreli sıralaması hiç değişmemektedir:
- **Popularity:** `Precision@10 = 0.069173` · `Recall@10 = 0.070477` · `NDCG@10 = 0.078092`
- **Matrix Factorization (`k*=16`):** `Precision@10 = 0.163787` · `Recall@10 = 0.165672` · `NDCG@10 = 0.199334`
- **Socially Enhanced MF (`α*=0.75`):** `Precision@10 = 0.168533` · `Recall@10 = 0.171136` · `NDCG@10 = 0.207144`

---

## 6. Akademik Değerlendirme, Araştırma Sorularının Yanıtları ve Sınırlılıklar

### 6.1 Temel Değerlendirme Sorularının Yanıtları

1. **En başarılı yöntem hangisidir?**  
   İncelenen dört temel doğruluk metriğinin tamamında (`Precision@10 = 0.168533`, `Recall@10 = 0.187766`, `NDCG@10 = 0.218773`, `Hit Rate@10 = 0.746133`) ve katalog kapsamında (`615` benzersiz sanatçı = `%4,02`) en başarılı yaklaşım **Yöntem 3 — Socially Enhanced Matrix Factorization** ($\alpha^* = 0.75$) olmuştur.

2. **Kişisel dinleme geçmişi, genel popülerliğe kıyasla ne kadar katkı sağlamıştır?**  
   Kişisel dinleme geçmişini gizil faktörlerle modellemek (MF vs. Popularity), öneri başarısındaki **açık ara en büyük sıçramayı** üretmiştir: `Precision@10` **`+%136,78`** (`+0.094613`), `Recall@10` **`+%139,29`** (`+0.105284`), `NDCG@10` **`+%157,53`** (`+0.128502`) ve `Hit Rate@10` **`+34,45` yüzde puan** (`+%88,13` göreli, `733`'ten `1.379` kullanıcıya) yükselmiştir. Başka bir ifadeyle toplam sıralama kazancının **`%93,7`'si** kullanıcının kendi geçmişinden gelmektedir.

3. **Sosyal arkadaşlık bilgisinin MF üzerine eklenmesi ne kadar iyileşme sağlamıştır?**  
   Aynı dondurulmuş $k^*=16$ MF modelinin üzerine arkadaşların eğitim dinleme geçmişinin sıralama aşamasında eklenmesi ($\alpha^* = 0.75$), `Precision@10`'da **`+%2,90`** (`+0.004747`), `Recall@10`'da **`+%3,81`** (`+0.006896`), `NDCG@10`'da **`+%4,14`** (`+0.008698`, `%95` GA `[+0.005798, +0.011660]`, $p = 4,84 \times 10^{-8}$) ve `Hit Rate@10`'da **`+1,07` yüzde puan** (`+%1,45` göreli, `+20` kullanıcı) oranında **istatistiksel olarak anlamlı fakat pratik açıdan mütevazı** bir iyileşme sağlamış; buna ek olarak önerilen benzersiz sanatçı sayısını `264`'ten `615`'e (**`+%132,95`**) çıkarmıştır.

4. **Sosyal bilgi bütün kullanıcılarda faydalı olmuş mudur?**  
   **Hayır.** `NDCG@10` bazında `1.875` kullanıcının **`679`'unda (`%36,21`)** sıralama iyileşirken, **`645`'inde (`%34,40`)** değişmemiş ve **`551`'inde (`%29,39`)** arkadaş tercihlerinin kullanıcının bireysel zevkiyle uyuşmaması (sosyal gürültü) nedeniyle gerileme görülmüştür. Ortalama kazancın pozitif ve anlamlı çıkması, iyileşen kullanıcılardaki kazanç sıklığı ve büyüklüğünün gerileyen kullanıcılardaki kayıplardan daha yüksek olmasından kaynaklanmaktadır.

5. **Sonuçların pratik anlamı nedir?**  
   Müzik öneri sistemlerinde birincil sinyal her zaman kullanıcının kendi dinleme geçmişi olmalıdır ($\alpha^* = 0.75$ ağırlığı da bunu doğrular). Bununla birlikte mevcut bir işbirlikçi filtreleme modelini sıfırdan yeniden eğitmeye veya karmaşık derin graf mimarileri kurmaya gerek kalmadan, sıralama aşamasında düşük maliyetli bir sosyal skor birleştirmesiyle hem sıralama kalitesinde küçük ama güvenilir bir artış (`~%3–%4`) hem de niş/uzun-kuyruk sanatçı görünürlüğünde iki katından fazla genişleme (`264 -> 615` sanatçı) elde edilebilmektedir.

### 6.2 Çalışmanın Sınırlılıkları

1. **Tek Veri Kümesi Kapsamı:** Bulgular yalnızca **Last.fm HetRec 2011** veri kümesi (`1.877` aktif kullanıcı, `15.304` eğitim sanatçısı) üzerinde elde edilmiştir; farklı ölçek, yoğunluk veya sosyal bağ yapısına sahip platformlara doğrudan genellenemez.
2. **Tarihsel Dönem Sınırlılığı (2011 Ekosistemi):** Veri kümesi 2011 yılındaki masaüstü/scrobbling tabanlı Last.fm dinleme alışkanlıklarını ve o dönemin açık arkadaşlık ağını yansıtmaktadır; günümüzün algoritmik çalma listesi ve kısa kesit odaklı modern akış (streaming) platformlarındaki tüketim dinamiklerinden farklılık gösterebilir.
3. **`TruncatedSVD`'nin Örtük Geri Bildirim Sınırlılığı:** Yöntem 2'de kullanılan `TruncatedSVD`, gözlemlenmemiş tüm etkileşimleri sıfır kabul ederek ağırlıksız Frobenius hatasını minimize eden yalın bir doğrusal SVD yaklaşımıdır; örtük geri bildirim için özelleştirilmiş **WRMF / Implicit ALS** veya **BPR** gibi güven ağırlıklı / ikili sıralama kayıplı bir algoritma değildir. Daha güçlü bir baz model üzerinde sosyal birleştirmenin marjinal katkısı daha farklı (muhtemelen daha küçük) olabilir.
4. **Cold-Start Sanatçıların Birincil Değerlendirmeden Ayrı Tutulması (K2):** Dış test etkileşimlerinin `%13,12`'sini oluşturan `2.313` cold-start sanatçı eğitim sözlüğünde (`I_train`) hiç yer almadığından içerik/metaveri kullanmayan bu üç yöntem tarafından önerilemez ve birincil warm-start metriklerinden ayrı tutulmuştur.
5. **Gözlemsel Sosyal Ağ, Nedensellik Yokluğu ve Ağ Bağımlılığı:** Arkadaşlık bağları statik ve gözlemseldir; zaman damgası bulunmadığından sosyal etki (akran yönlendirmesi) ile homofili (benzer zevklilerin arkadaş olması) birbirinden ayrılamaz ve hiçbir nedensellik iddiası kurulamaz. Ayrıca bağlı ağdaki ortak komşuluklar kullanıcı bazlı gözlemler arasında kısmi bağımlılık yaratmaktadır.
6. **Sınırlı / Kırpılmış Sanatçı Geçmişi ve Teorik Tavan:** Veri setinde kullanıcı başına en fazla 50 sanatçı kaydı bulunması (`%96,67` üst sınır kırpılması) ve bazı kullanıcılarda sınırlı geçmiş nedeniyle `1.097` değerlendirme kullanıcısının `< 10` warm test sanatçısına sahip olması, `Precision@10` metriğini teorik olarak en fazla `0.860107` ile sınırlandırmaktadır.
7. **Sosyal Sinyalin Gürültü Oluşturabilmesi ve Tek Küresel $\alpha^*$:** Arkadaşlık bağlarının eşit ağırlıklandırılması ve tüm kullanıcılar için tek bir küresel $\alpha^* = 0.75$ kullanılması nedeniyle, arkadaş çevresiyle müzik zevki ayrışan `551` kullanıcıda (`%29,39`) sosyal sinyal gürültü oluşturarak sıralama performansını hafifçe düşürmüştür.

---

## 7. Üretilen Dosyalar ve Doğrulama Özeti

- **Aşama 6 Rapor ve Özet Dosyaları (`reports/phase_06_final_comparison/`):**
  - `Phase_06_Final_Comparative_Report.md` *(bu teknik karşılaştırma raporu)*
  - `Phase_06_Final_Comparative_Report.docx` *(akademik ve görsel gömülü Word raporu)*
  - `Phase_06_Final_Comparative_Summary.json` *(tüm doğrulanmış metrik ve farkların yapılandırılmış özeti)*
  - `Phase_06_Independent_QA_Report.md` *(mevcut Read-Only QA Engineer subagent tarafından hazırlanan bağımsız denetim raporu)*
- **Aşama 6 Karşılaştırma Görselleri (`reports/phase_06_final_comparison/figures/`):**
  - `fig01_three_methods_core_metrics.png`
  - `fig02_social_mf_vs_mf_relative_changes.png`
  - `fig03_three_methods_summary_table.png`
  - `fig04_c3_friend_subgroups_comparison.png`
- **Doğrulama Durumu:** Aşama 1–5 dosyalarında `0` değişiklik yapılmış, mevcut `54/54 pytest` testi hatasız geçmiş ve tüm tablo/grafik sayıları kaynak JSON dosyalarıyla `%100` doğrulanmıştır.
