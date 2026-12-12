# Aşama 6 Bağımsız Salt-Okunur Kalite Güvencesi (QA) Denetim Raporu: Üç Öneri Yönteminin Karşılaştırmalı Değerlendirilmesi ve Nihai Sonuç Raporu

| Denetim Üst Bilgisi | Ayrıntı |
| :--- | :--- |
| **Proje Adı** | Socially Enhanced Music Recommendation Using Matrix Factorization |
| **Kurum / Program** | Gazi Üniversitesi — Bilgisayar Mühendisliği Yüksek Lisans Programı (*Sosyal Ağ Analizi ve Güvenliği*) |
| **Veri Kümesi Kapsamı** | Yalnızca **Last.fm HetRec 2011** (`1.892` ham kullanıcı $\rightarrow$ `1.877` aktif kullanıcı, `92.801` etkileşim, `12.609` aktif yönsüz arkadaşlık bağı) |
| **Denetlenen Aşama** | **Aşama 6:** Üç Öneri Yönteminin Karşılaştırmalı Değerlendirilmesi ve Nihai Sonuç Raporu |
| **Denetçi Rolü** | Bağımsız Salt-Okunur Araştırma / Kalite Güvencesi Mühendisi (*Independent Read-Only QA Engineer* — `16a44e2e-82d5-4079-9730-186d545785ec`, mevcut boşta olan subagent yeniden kullanıldı; yeni subagent oluşturulmadı) |
| **Denetim Modu ve Tarihi** | `%100` Salt-Okunur (*Zero-Write / Read-Only Audit*) · `2026-12-06 UTC` |
| **Referans Temel Commit** | `32ae664` (Aşama 5 nihai durumuna göre Faz 1–5 tam değişmezlik kontrolü) |
| **Genel Denetim Kararı** | **QA PASSED (KOŞULSUZ ONAYLANDI)** |
| **Bulgu Dağılımı** | **Kritik:** `0` · **Majör:** `0` · **Minör:** `0` |

---

## 1. Genel Karar ve Yönetici Özeti

> **GENEL DENETİM KARARI: `QA PASSED`**  
> **Kritik Bulgu:** `0` | **Majör Bulgu:** `0` | **Minör Bulgu:** `0`

Aşama 6 kapsamında üretilen nihai karşılaştırma raporu (`Phase_06_Final_Comparative_Report.md` ve `.docx`), makine-okunur karşılaştırma özeti (`Phase_06_Final_Comparative_Summary.json`), dört adet yüksek çözünürlüklü karşılaştırma görseli (`figures/fig01..fig04.png`) ve güncellenen `README.md` dosyası; Aşama 1–5 kaynak çıktıları ve onaylı `Phase_02_Technical_Plan.md` (v2.0: `K1–K5`, `C1–C3`) kararları referans alınarak **bağımsız ve salt-okunur** olarak denetlenmiştir.

Bağımsız denetim sonucunda ulaşılan temel bulgular şunlardır:

1. **Sıfır Yeni Deney / Tam Kaynak Sadakati:** Aşama 6'da hiçbir yeni model eğitimi, hiperparametre araması veya veri ayrımı yapılmamış; Aşama 3 (*Popularity Baseline*), Aşama 4 (*Matrix Factorization — `TruncatedSVD`, `k* = 16`*) ve Aşama 5 (*Socially Enhanced MF — Dondurulmuş `k* = 16` MF + Sıralama Aşamasında Sosyal Skor Birleştirme, `α* = 0.75`*) çıktıları kaynak JSON dosyalarıyla **bit-hassasiyetinde (`%100`)** örtüşecek biçimde sentezlenmiştir.
2. **Mimari Dürüstlük:** Yöntem 3 (*Socially Enhanced MF*), ortaklaşa eğitilmiş (*jointly trained*) yeni bir gizil faktör modeli veya çizge sinir ağı (GNN/GCN/GAT) olarak **değil**; Aşama 4'te eğitilip dondurulan `k* = 16` `TruncatedSVD` modelini salt-okunur koruyan **sıralama aşaması skor birleştirmesi (*post-processing score fusion*, `α* = 0.75`)** olarak hem metinlerde hem tablolarda hem de görsellerde tam bir şeffaflıkla konumlandırılmıştır.
3. **Bağımsız Matematiksel Doğrulama:** Üç yöntemin tüm birincil (`U_eval = 1.875`, warm-start) ve ikincil (filtresiz K2) metrikleri ile `MF − Popularity`, `Social MF − MF` ve `Social MF − Popularity` ikili farkları, göreli yüzde (`%`) değişimleri, `Hit Rate@10` yüzde puan (`pp`) artışları ve ek kullanıcı sayıları bağımsız Python hesaplamalarıyla doğrulanmış; tek bir yuvarlama veya aritmetik hatasına rastlanmamıştır.
4. **Akademik ve İstatistiksel Titizlik:** Eşleştirilmiş bootstrap `%95` güven aralıkları ve Wilcoxon işaretli sıra testlerinin gösterdiği **istatistiksel anlamlılık** (`NDCG@10` için `p = 4.8441e-08`) ile **mütevazı pratik etki büyüklüğü** (`Cohen's d_z = +0.1354`, `rank-biserial r = +0.1796`, `%29,39` kullanıcıda sosyal gürültü kaynaklı gerileme) net biçimde ayrıştırılmış; sosyal ağdaki ortak komşuluk bağımlılığı (*non-i.i.d. network dependence*), C3 alt-grup analizinin betimsel/nedensel olmayan niteliği ve 7 temel metodolojik sınırlılık eksiksiz tartışılmıştır.
5. **Görsel Dürüstlük ve Faz 1–5 Değişmezliği:** Dört PNG grafiğin tamamı `300 DPI` yayın kalitesinde, sıfır tabanlı (`y = 0`) yanıltıcı olmayan eksenlerle üretilmiştir. `git diff 32ae664` kontrolüyle Aşama 1–5'e ait hiçbir kaynak kodun, testin, veri ayrımının, defterin veya geçmiş raporun değiştirilmediği kanıtlanmıştır.

---

## 2. Denetlenen Dosyalar ve Bütünlük Tablosu

| # | Dosya Yolu | Rol / Kapsam | Denetim Durumu | Doğrulama Bulgusu |
| :---: | :--- | :--- | :---: | :--- |
| 1 | `reports/phase_01_dataset_inspection/Dataset_Inspection_Summary.json` | Kaynak (Aşama 1) | **DOĞRULANDI** | Ham veri sayıları (`1.892` kullanıcı, `17.632` sanatçı, `92.834` etkileşim, `12.717` yönsüz bağ) değişmeden korundu ve Aşama 6 bağlamıyla uyumlu. |
| 2 | `reports/phase_02_preprocessing/Phase_02_Technical_Plan.md` & `Phase_02_Implementation_Summary.json` | Kaynak (Aşama 2 Plan v2.0 & Özet) | **DOĞRULANDI** | `K1–K5` ve `C1–C3` kararları (`1.877` aktif kullanıcı, `74.239 / 18.562` dış ayrım, `I_train = 15.304`, `U_eval = 1.875`, `U_val = 1.872`, `12.609` aktif yönsüz bağ) `%100` korundu. |
| 3 | `reports/phase_03_popularity/Phase_03_Implementation_Summary.json` | Kaynak (Aşama 3 — Yöntem 1) | **DOĞRULANDI** | Popularity metrikleri (`0.069173`, `0.075586`, `0.081573`, `0.390933`, `733` kullanıcı, `26` sanatçı) tam hassasiyetle eşleşti. |
| 4 | `reports/phase_04_matrix_factorization/Phase_04_Implementation_Summary.json` | Kaynak (Aşama 4 — Yöntem 2) | **DOĞRULANDI** | `TruncatedSVD` (`k* = 16`) metrikleri (`0.163787`, `0.180869`, `0.210075`, `0.735467`, `1.379` kullanıcı, `264` sanatçı) tam hassasiyetle eşleşti. |
| 5 | `reports/phase_05_socially_enhanced_mf/Phase_05_Implementation_Summary.json` | Kaynak (Aşama 5 — Yöntem 3) | **DOĞRULANDI** | Socially Enhanced MF (`k* = 16`, `α* = 0.75`) metrikleri (`0.168533`, `0.187766`, `0.218773`, `0.746133`, `1.399` kullanıcı, `615` sanatçı), eşleştirilmiş istatistikler ve C3 alt-grupları `%100` eşleşti. |
| 6 | `reports/phase_06_final_comparison/Phase_06_Final_Comparative_Summary.json` | Hedef (Aşama 6 JSON Özeti) | **GEÇTİ** | Tam çift duyarlıklı (`exact_*`) ve 6 ondalıklı değerler, üç ikili fark tablosu, eşleştirilmiş testler, C3, K2 ve 7 sınırlılık eksiksiz. |
| 7 | `reports/phase_06_final_comparison/Phase_06_Final_Comparative_Report.md` | Hedef (Aşama 6 Markdown Raporu) | **GEÇTİ** | Akademik Türkçe, mimari netlik, yuvarlama şeffaflığı notu, 4 gömülü görsel bağlantısı, C3, K2 ve 7 sınırlılık tam uyumlu. |
| 8 | `reports/phase_06_final_comparison/Phase_06_Final_Comparative_Report.docx` | Hedef (Aşama 6 Word Raporu) | **GEÇTİ** | `6` tablo ve `4` gömülü yüksek çözünürlüklü şekil; tüm birincil tablolar ve istatistikler MD/JSON ile birebir aynı. |
| 9 | `reports/phase_06_final_comparison/figures/fig01..fig04.png` | Hedef (4 Karşılaştırma Grafiği) | **GEÇTİ** | `300 DPI` PNG; sıfır tabanlı eksenler, okunaklı etiketler ve `%100` sayısal doğruluk. |
| 10 | `README.md` | Hedef (Proje Ana Sayfası) | **GEÇTİ** | Faz 1–5 geçmişi, test sayıları ve Colab bağlantıları dokunulmadan korundu; Aşama 6 özeti, durum satırı ve klasör ağacı doğru eklendi. |

---

## 3. Ortak Deney Protokolü, Mimari Doğruluk ve Matematiksel / İkili Fark Doğrulaması

### 3.1 Ortak Deney Protokolü ve Yöntem 3 Mimari Konumlandırma Denetimi

| Denetim Kriteri | Kaynak Karar (`Phase_02_Technical_Plan.md` v2.0) | Aşama 6 Raporlama Durumu | Sonuç |
| :--- | :--- | :--- | :---: |
| **Aktif Kullanıcı ve Dış Ayrım (`K1`, `K3`)** | `1.877` aktif kullanıcı (`>= 5` etkileşim), deterministik `%80 / %20` kullanıcı bazlı ayrım (`seed_u = 42 + userID`): `74.239` `outer_train` / `18.562` `outer_test` (`0` kesişim) | Üç yöntemde birebir aynı dış ayrım ve `log1p(play_count)` ağırlıklandırması raporlandı | **BAŞARILI** |
| **Aday Sanatçı Sözlüğü ve Maskeleme** | `I_train = 15.304` eğitim sanatçısı; aday kümesi $C_u = I_{\text{train}} \setminus I_{\text{train}}(u)$; deterministik `artist_idx` artan eşitlik bozma | Üç yöntemde aynı `15.304` sanatçılık eğitim sözlüğü, eğitimde dinlenenlerin dışlanması ve `Top-10` kuralı doğrulandı | **BAŞARILI** |
| **Birincil Değerlendirme Kohortu (`K2`)** | `U_eval = 1.875` warm-start kullanıcısı (`0` warm test öğeli `2` kullanıcı `[745, 1847]` hariç; `16.127` warm / `2.435` cold etkileşim) | Üç yöntemin tamamı aynı `U_eval = 1.875` kohortunda değerlendirildi; K2 ikincil filtresiz metrikler ayrı tutuldu | **BAŞARILI** |
| **İç Doğrulama ve Sıfır Test Sızıntısı (`K3`)** | `subtrain = 59.391`, `val = 14.848`, `U_val = 1.872`; `outer_test_accessed = False` | Hem `k* = 16` (Aşama 4) hem `α* = 0.75` (Aşama 5) seçimlerinin dış teste dokunmadan yapıldığı doğru açıklandı | **BAŞARILI** |
| **Yöntem 3 Mimari Tanımı (`K5`, `C2`)** | Dondurulmuş Aşama 4 `k* = 16` `TruncatedSVD` + sıralama aşaması doğrusal skor birleştirme (`α* = 0.75` MF Min-Max + `0.25` Sosyal Maksimuma Bölme) | Ortaklaşa eğitilmiş yeni bir MF modeli veya GNN **olmadığı**, dondurulmuş `k* = 16` modelini yeniden eğitmeden kullandığı açıkça vurgulandı | **BAŞARILI** |

### 3.2 Üç Yöntemin Kaynaklarla Sayısal Uyumu (`U_eval = 1.875`, Warm-Start, `Top-10`)

| Öneri Yöntemi | Kaynak JSON | `Precision@10` | `Recall@10` | `NDCG@10` (Birincil) | `Hit Rate@10` (`Kullanıcı / 1.875`) | Katalog Kapsamı (`Sanatçı / 15.304`) | Kaynak Uyumu |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Yöntem 1: Popularity Baseline** | Aşama 3 | `0.069173` (`1.297/18.750`) | `0.075586` | `0.081573` | `0.390933` (`%39,09` · `733`) | `26` (`%0,1699`) | **`%100` Tam Eşleşme** |
| **Yöntem 2: Matrix Factorization (`k*=16`)** | Aşama 4 | `0.163787` (`3.071/18.750`) | `0.180869` | `0.210075` | `0.735467` (`%73,55` · `1.379`) | `264` (`%1,7250`) | **`%100` Tam Eşleşme** |
| **Yöntem 3: Socially Enhanced MF (`k*=16, α*=0.75`)** | Aşama 5 | **`0.168533`** (`3.160/18.750`) | **`0.187766`** | **`0.218773`** | **`0.746133`** (`%74,61` · `1.399`) | **`615`** (`%4,0186`) | **`%100` Tam Eşleşme** |

### 3.3 Bağımsız Matematiksel ve İkili Fark Hesaplama Doğrulama Tablosu

| İkili Karşılaştırma ve Metrik | Tam Duyarlıklı Bağımsız Hesaplama ($\Delta_{\text{exact}}$) | Aşama 6 Raporlanan Mutlak Fark | Bağımsız Göreli Değişim (`%`) / Yüzde Puan (`pp`) | Aşama 6 Raporlanan `%` / `pp` / Ek Birim | Denetim Sonucu |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`MF − Popularity` · `Precision@10`** | `+0.094613333333` | `+0.094613` | `+136.7772%` | **`+136,78%`** (`+1.774` isabet) | **DOĞRU** |
| **`MF − Popularity` · `Recall@10`** | `+0.105283527337` | `+0.105284` | `+139.2904%` | **`+139,29%`** | **DOĞRU** |
| **`MF − Popularity` · `NDCG@10`** | `+0.128501885095` | `+0.128502` | `+157.5302%` | **`+157,53%`** (toplam kazancın `%93,66`'sı) | **DOĞRU** |
| **`MF − Popularity` · `Hit Rate@10`** | `+0.344533333333` | `+0.344533` | `+34.4533 pp` / `+88.1309%` | **`+34,45 pp`** / **`+88,13%`** / **`+646` kullanıcı** | **DOĞRU** |
| **`MF − Popularity` · Katalog** | `+238` sanatçı (`+1.5551 pp`) | `+238` (`+1.5551 pp`) | `+915.3846%` | **`+915,38%`** (`26 → 264`) | **DOĞRU** |
| **`Social MF − MF` · `Precision@10`** *(Ana Soru)* | `+0.004746666667` | `+0.004747` | `+2.8981%` | **`+2,90%`** (`+89` isabet) | **DOĞRU** |
| **`Social MF − MF` · `Recall@10`** *(Ana Soru)* | `+0.006896296296` | `+0.006896` | `+3.8129%` | **`+3,81%`** | **DOĞRU** |
| **`Social MF − MF` · `NDCG@10`** *(Ana Soru)* | `+0.008698287731` | `+0.008698` | `+4.1406%` | **`+4,14%`** (toplam kazancın `%6,34`'ü) | **DOĞRU** |
| **`Social MF − MF` · `Hit Rate@10`** *(Ana Soru)* | `+0.010666666667` | `+0.010667` | `+1.0667 pp` / `+1.4503%` | **`+1,07 pp`** / **`+1,45%`** / **`+20` kullanıcı** | **DOĞRU** |
| **`Social MF − MF` · Katalog** *(Ana Soru)* | `+351` sanatçı (`+2.2935 pp`) | `+351` (`+2.2935 pp`) | `+132.9545%` | **`+132,95%`** (`264 → 615`) | **DOĞRU** |
| **`Social MF − Popularity` · `Precision@10`** | `+0.099360000000` | `+0.099360` | `+143.6392%` | **`+143,64%`** (`+1.863` isabet) | **DOĞRU** |
| **`Social MF − Popularity` · `Recall@10`** | `+0.112179823633` | `+0.112180` | `+148.4139%` | **`+148,41%`** | **DOĞRU** |
| **`Social MF − Popularity` · `NDCG@10`** | `+0.137200172826` | `+0.137200` | `+168.1941%` | **`+168,19%`** | **DOĞRU** |
| **`Social MF − Popularity` · `Hit Rate@10`** | `+0.355200000000` | `+0.355200` | `+35.5200 pp` / `+90.8596%` | **`+35,52 pp`** / **`+90,86%`** / **`+666` kullanıcı** | **DOĞRU** |
| **`Social MF − Popularity` · Katalog** | `+589` sanatçı (`+3.8487 pp`) | `+589` (`+3.8487 pp`) | `+2265.3846%` | **`+2265,38%`** (`26 → 615`) | **DOĞRU** |

---

## 4. İstatistiksel Yorum, C3 Alt-Grupları, Sınırlılıklar ve Görsel Denetim Bulguları

### 4.1 Eşleştirilmiş İstatistiksel Analiz ve Akademik Yorum Denetimi (`N = 1.875`)

1. **Kaynakla Birebir Sayısal Uyum:** `Phase_05_Implementation_Summary.json` içindeki `statistical_comparison_vs_phase04_mf` bloğu ile Aşama 6 tabloları arasında `%100` uyum doğrulandı:
   - **`NDCG@10`:** Ortalama fark `+0.008698`, `10.000` tekrarlı eşleştirilmiş bootstrap `%95` GA **`[+0.005798, +0.011660]`** (`SE = 0.001485`, `seed = 42`), çift yönlü Wilcoxon `W = 310537.0` (`N_nonzero = 1.230`, **`p = 4.8441e-08`**), kullanıcı dağılımı **`679` iyileşen (`%36,21`) / `645` değişmeyen (`%34,40`) / `551` gerileyen (`%29,39`)**, `Cohen's d_z = +0.1354`, `rank-biserial r = +0.1796`.
   - **`Precision@10`:** Ortalama fark `+0.004747`, `%95` GA **`[+0.001920, +0.007573]`**, Wilcoxon `W = 65052.5` (`p = 8.7992e-04`), `316 / 1.319 / 240`, `d_z = +0.0758`, `r_rb = +0.1598`.
   - **`Recall@10`:** Ortalama fark `+0.006896`, `%95` GA **`[+0.003436, +0.010365]`**, Wilcoxon `W = 62889.5` (`p = 1.1944e-04`), `316 / 1.319 / 240`, `d_z = +0.0901`, `r_rb = +0.1877`.
2. **İstatistiksel Anlamlılık vs. Pratik Etki Büyüklüğü Ayrımı:** Aşama 6 raporu, küçük *p*-değerlerini abartılı bir başarı iddiasına dönüştürmekten kaçınmış; kişisel dinleme geçmişinin toplam `NDCG@10` kazancının **`~%93,7`'sini**, sosyal arkadaşlık bilgisinin ise **`~%6,3`'ünü** ürettiğini ve `d_z = +0.1354` değerinin istatistiksel olarak güvenilir fakat **pratik açıdan mütevazı** bir ince ayar (*refinement*) anlamına geldiğini dengeli bir akademik dille açıklamıştır.
3. **Ağ Bağımlılığı (*Non-i.i.d. Network Dependence*) ve Nedensellik Çekincesi:** Aktif kullanıcıların `%97,18`'inin (`1.824 / 1.877`) dev bağlı bileşende yer alması ve ortak arkadaş komşuluklarını paylaşması nedeniyle kullanıcı bazlı farkların tam bağımsız (*i.i.d.*) olmadığı açıkça tartışılmış; hiçbir nedensellik iddiasında bulunulmamıştır.

### 4.2 C3 Alt-Grupları, K2 Cold-Start Ayrımı ve 7 Temel Sınırlılık Denetimi

- **C3 Arkadaş Sayısı Alt-Grupları (`593 + 777 + 503 + 2 = 1.875`):** Aktif arkadaşı bulunan her üç kohortta da Socially Enhanced MF'nin saf MF'yi geçtiği (`1–3` arkadaş: `0.151182 → 0.155652`, **`+2,96%`**; `4–15` arkadaş: `0.200414 → 0.211568`, **`+5,57%`**; `16+` arkadaş: `0.294379 → 0.304302`, **`+3,37%`**), sosyal sinyalsiz `2` C2 geri dönüş kullanıcısında (`[1219, 1364]`) ise tam `0.000000` (`%0,00`) farkla saf MF sıralamasının korunduğu ve alt-gruplar arası seviye farklarının betimsel/nedensel olmayan niteliği doğrulandı.
- **K2 Cold-Start Ayrımı:** Eğitimde hiç görülmemiş `2.313` sanatçıya ait `2.435 / 18.562` (`%13,1182`) cold-start test etkileşiminin birincil metriklerden ayrı tutulduğu; ikincil filtresiz K2 değerlendirmesinde de (`U_eval = 1.875`) aynı sıralamanın korunduğu (`NDCG@10`: Popularity `0.078092` < MF `0.199334` < Social MF **`0.207144`**) doğrulandı.
- **7 Temel Sınırlılığın Eksiksizliği:** Tek veri kümesi (Last.fm HetRec 2011), 2011 dönemi, `TruncatedSVD` örtük geri bildirim sınırı, cold-start sanatçıların ayrı tutulması, gözlemsel sosyal bağlar ve ağ bağımlılığı, 50-sanatçı kırpılması / `<10` warm test öğesi tavanı (`0.860107`) ve `%29,39` kullanıcıda sosyal gürültü sınırlılıklarının tamamı eksiksiz belgelenmiştir.

### 4.3 Görsellerin Kalite, Okunabilirlik ve Eksen Dürüstlüğü Denetimi (`figures/fig01..fig04.png`)

| Görsel Dosyası | Çözünürlük & DPI | Eksen Başlangıcı & Ölçek Dürüstlüğü | Görsel Kalite ve Sayısal Uyum Bulgusu | Sonuç |
| :--- | :---: | :--- | :--- | :---: |
| `fig01_three_methods_core_metrics.png` | `4080 × 1680 px` · `300 DPI` | Sol panel `y ∈ [0.00, 0.258]`, Sağ panel `y ∈ [0.00, 0.88]` — **her ikisi de `0.00` tabanlı** | İki panelli gruplandırılmış sütun grafiği; tüm metrik etiketleri `%100` doğru, çakışmasız ve yüksek kontrastlı. | **GEÇTİ** |
| `fig02_social_mf_vs_mf_relative_changes.png` | `3240 × 1620 px` · `300 DPI` | `y ∈ [0%, 7.1%]` — **`0%` tabanlı**, kırpılmış eksen yok | Göreli değişimler (`+%4,14`, `+%3,81`, `+%2,90`, `+%1,45`), `%95` bootstrap GA hata çubukları, mutlak farklar ve Wilcoxon *p*-değerleri eksiksiz. | **GEÇTİ** |
| `fig03_three_methods_summary_table.png` | `4440 × 1530 px` · `300 DPI` | Tablo görseli (`6` veri satırı × `6` sütun) | Üç yöntemin 6 ondalıklı tüm metrikleri, katalog sayıları ve üç ikili fark satırı metin ve JSON ile karakter-karakter aynı; sıfır taşma veya kesilme. | **GEÇTİ** |
| `fig04_c3_friend_subgroups_comparison.png` | `4140 × 1650 px` · `300 DPI` | Sol panel `y ∈ [0.00, 0.355]`, Sağ panel `y ∈ [0.000, 0.0142]` — **her ikisi de `0` tabanlı** | Başlıkta açık *"Nedensel İddia İçermez"* uyarısı; alt-grup düzeyleri ve `Social MF − MF` kazançları `%100` doğru. | **GEÇTİ** |

---

## 5. Faz 1–5 Değişmezlik (Immutability) ve Nihai Denetçi Onayı

Aşama 5 sonundaki referans commit (`32ae664`) ile mevcut çalışma ağacı arasında yürütülen salt-okunur `git diff --name-status 32ae664` kontrolü sonucunda:
- `src/`, `scripts/`, `tests/`, `notebooks/` ve `reports/phase_01_dataset_inspection/` .. `reports/phase_05_socially_enhanced_mf/` altındaki **hiçbir Aşama 1–5 dosyasının değiştirilmediği (`0` diff)** kanıtlanmıştır.
- **Nihai Karar:** **`QA PASSED (KOŞULSUZ ONAYLANDI)`** (`0` Kritik, `0` Majör, `0` Minör bulgu).
