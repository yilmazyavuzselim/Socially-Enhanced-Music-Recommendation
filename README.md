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

## Aşama 4 Matrix Factorization (`TruncatedSVD`) Özeti (Yöntem 2 — Google Colab)

- **Yürütme Ortamı:** Google Colab CPU (`Python 3.13.18`, `NumPy 2.4.6`, `SciPy 1.16.3`, `scikit-learn 1.6.1`, GPU gerekmedi) — [Google Colab'da Aç (Drive)](https://colab.research.google.com/drive/1dNiHQUe1d4ie3mi3Hj93d3g7GIAXaK7V) · [Google Colab'da Aç (GitHub)](https://colab.research.google.com/github/yilmazyavuzselim/Socially-Enhanced-Music-Recommendation/blob/main/notebooks/Phase_04_Matrix_Factorization.ipynb)
- **Yöntem ve `k` Seçimi (K3 — Dış Teste Sıfır Erişim):** Yalın doğrusal SVD taban çizgisi (`TruncatedSVD(n_components=k, random_state=42)`, `log1p(play_count)` seyrek CSR matrisler üzerinde; implicit ALS/BPR değil). `k ∈ {16, 32, 50, 64, 100}` adayları yalnızca `subtrain` (`59.391` etkileşim) üzerinde eğitilip `val` (`1.872` warm kullanıcı) üzerinde değerlendirildi:
  - Doğrulama `NDCG@10`: **`k=16: 0.153615` (SEÇİLDİ)** · `k=32: 0.137074` · `k=50: 0.130926` · `k=64: 0.127649` · `k=100: 0.119241`.
- **Nihai `outer_train` (`k* = 16`) Birincil Warm-Start Sonuçları (`U_eval = 1.875`, Aşama 3 ile Ortak `src/evaluation.py`):**
  - **`Precision@10 = 0.163787`** *(Aşama 3 Popülerlik `0.069173`'e göre **`+0.094613` / `+136,78%`**; teorik warm tavan `0.860107`'nin `%19,04`'ü)*
  - **`Recall@10 = 0.180869`** *(Popülerlik `0.075586`'ya göre **`+0.105284` / `+139,29%`**)*
  - **`NDCG@10 = 0.210075`** *(Popülerlik `0.081573`'e göre **`+0.128502` / `+157,53%`**)*
  - **`Hit Rate@10 = 0.735467`** (`1.379 / 1.875` = `%73,55` kullanıcıda `≥ 1` isabet, `+88,13%`) · **Katalog Kapsamı:** `264 / 15.304` sanatçı (`%1,7250`, `26` sanatçıya göre `+915,38%`).
- **Aşama 5 Yeniden Kullanılabilirlik & Testler:** Nihai `k* = 16` modeli (`outer_train_svd_factors.npz` + `outer_train_svd_model_metadata.json` + `.joblib`) yeniden eğitimsiz Aşama 5 kullanımına hazır biçimde [Google Drive `phase_04_matrix_factorization/model`](https://drive.google.com/drive/folders/1edRBrkaDOB7ts91i2bd-hx1Dbb_hTKkN) klasörüne kaydedildi (`load_phase04_mf_model`, `0.0` skor farkı); `11/11` sızıntı/tutarlılık kontrolü ve Google Colab'da **`45/45 pytest PASSED`** (`8` Aşama 1 + `14` Aşama 2 + `10` Aşama 3 + `13` Aşama 4, `70.91s`) doğrulandı.

## Aşama 5 Socially Enhanced Matrix Factorization Özeti (Yöntem 3 — Google Colab)

- **Yürütme Ortamı:** Google Colab CPU (`Intel(R) Xeon(R) CPU @ 2.20GHz`, `2` çekirdek, `12,67 GB` RAM, `Python 3.13.18`, `NumPy 2.4.6`, `SciPy 1.16.3`, `scikit-learn 1.6.1`, GPU gerekmedi) — [Google Colab'da Aç (Drive)](https://colab.research.google.com/drive/1BHTYETnU_mPQcVt9GySdDdCVQbNsvqa4) · [Google Colab'da Aç (GitHub)](https://colab.research.google.com/github/yilmazyavuzselim/Socially-Enhanced-Music-Recommendation/blob/main/notebooks/Phase_05_Socially_Enhanced_MF.ipynb)
- **Yöntem (Onaylı Karar K5 & C2 — Sıralama Aşamasında Skor Birleştirme):** GNN/GCN/GAT veya ortak sosyal-düzenlileştirmeli yeniden eğitim kullanılmadan, dondurulmuş Aşama 4 `TruncatedSVD` (`k* = 16`) modelinin aday-normalize skorları ile satır-normalize arkadaşlık matrisi üzerinden yalnızca eğitim verisinden hesaplanan sosyal tercih skorları ($\tilde{F} R^{\text{train}}$) birleştirildi (`sinyalsiz` 2 izole kullanıcı `1355, 1518` güvenli biçimde `%100` saf MF sıralamasına döner).
- **İç Doğrulama `alpha` Seçimi (K3 — Dış Teste Sıfır Erişim):** `14` aday `alpha` değeri yalnızca iç doğrulama kümesinde (`subtrain` + `val`, `U_val = 1.872` warm kullanıcı) değerlendirildi (`alpha = 0.0` saf sosyal: `0.127037` · **`alpha* = 0.75`: `0.165066` (SEÇİLDİ)** · `alpha = 0.8` referans: `0.162802` · `alpha = 1.0` saf MF kontrolü: `0.153615`, Aşama 4 doğrulama sonucuyla `%100` özdeş).
- **Nihai Dış Test Birincil Warm-Start Sonuçları (`U_eval = 1.875`, `alpha* = 0.75`, Dondurulmuş Faz 4 `k* = 16` Modeli):**
  - **`Precision@10 = 0.168533`** *(Aşama 4 MF `0.163787`'ye göre **`+0.004747` / `+2,90%`**; Aşama 3 Popülerlik `0.069173`'e göre **`+143,64%`**; teorik tavan `0.860107`'nin `%19,59`'u)*
  - **`Recall@10 = 0.187766`** *(Aşama 4 MF `0.180869`'a göre **`+0.006896` / `+3,81%`**; Popülerliğe göre **`+148,41%`**)*
  - **`NDCG@10 = 0.218773`** *(Aşama 4 MF `0.210075`'e göre **`+0.008698` / `+4,14%`**; Popülerliğe göre **`+168,19%`**)*
  - **`Hit Rate@10 = 0.746133`** (`1.399 / 1.875` = `%74,61` kullanıcıda `≥ 1` isabet, `+1,45%`) · **Katalog Kapsamı:** `615 / 15.304` sanatçı (`%4,0186`, Aşama 4'teki `264` sanatçıya göre **`+132,95%`**).
- **Eşleştirilmiş İstatistiksel Kanıt ve Araştırma Sorusu Yanıtı (`N = 1.875`):** Kullanıcı bazlı `NDCG@10` farkı için `10.000` tekrarlı eşleştirilmiş bootstrap **`%95` GA `[+0.005798, +0.011660]`** sıfırı dışlamaktadır (Wilcoxon `W = 310537.0`, **`p = 4.8441e-08`**, `Cohen's d_z = +0.1354`). Sosyal arkadaşlık bilgisinin eklenmesi tüm birincil metriklerde istatistiksel olarak anlamlı, tutarlı ve pratik açıdan mütevazı ama anlamlı bir performans artışı sağlamaktadır.
- **Bağımsız QA & Testler:** Mevcut Read-Only QA Engineer subagent tarafından bağımsız denetim gerçekleştirildi; `12/12` sızıntı/tutarlılık kontrolü ve Google Colab'da **`54/54 pytest PASSED`** (`8` Aşama 1 + `14` Aşama 2 + `10` Aşama 3 + `13` Aşama 4 + `9` Aşama 5, `129.25s`) doğrulandı.

## Aşama 6 Üç Yöntemin Karşılaştırmalı Değerlendirilmesi ve Nihai Sonuç Özeti

- **Ortak Deney Protokolü (`U_eval = 1.875`, Warm-Start, `Top-10`):** Yeni bir model veya deney üretilmeden, Aşama 3, 4 ve 5'te aynı `Last.fm HetRec 2011` dış ayrımı (`74.239` eğitim / `18.562` test, `I_train = 15.304`) üzerinde doğrulanan üç yaklaşım karşılaştırıldı:
  - **Yöntem 1 — Popularity Baseline:** `P@10 = 0.069173` · `R@10 = 0.075586` · `NDCG@10 = 0.081573` · `Hit Rate@10 = 0.390933` (`%39,09`) · `26` sanatçı.
  - **Yöntem 2 — Matrix Factorization (`TruncatedSVD`, `k*=16`):** `P@10 = 0.163787` · `R@10 = 0.180869` · `NDCG@10 = 0.210075` · `Hit Rate@10 = 0.735467` (`%73,55`) · `264` sanatçı *(Popularity'ye göre `NDCG@10`'da **`+157,53%`**, `Hit Rate@10`'da **`+34,45` yüzde puan**)*.
  - **Yöntem 3 — Socially Enhanced MF (Dondurulmuş `k*=16` MF + Sıralama Aşamasında Sosyal Skor Birleştirme, `α*=0.75`):** **`P@10 = 0.168533`** (`+2,90%` vs MF) · **`R@10 = 0.187766`** (`+3,81%` vs MF) · **`NDCG@10 = 0.218773`** (**`+4,14%`** vs MF; `+168,19%` vs Popularity) · **`Hit Rate@10 = 0.746133`** (`%74,61`, **`+1,07` yüzde puan** / `+1,45%` vs MF) · **`615` sanatçı** (`+132,95%` vs MF).
- **Nihai Akademik Değerlendirme:** Kişisel dinleme geçmişi öneri başarısının birincil belirleyicisidir (toplam `NDCG@10` kazancının `%93,7`'si); aktif arkadaşların eğitim dinleme geçmişinin sıralama aşamasında eklenmesi ise modeli yeniden eğitmeden **istatistiksel olarak anlamlı** (`%95` bootstrap GA `[+0.005798, +0.011660]`, Wilcoxon `p = 4.8441e-08`) ancak **pratik etki büyüklüğü açısından mütevazı** (`Cohen's d_z = +0.1354`; `679` iyileşen / `645` sabit / `551` gerileyen kullanıcı) bir iyileşme ve belirgin bir katalog çeşitliliği artışı sağlamaktadır.

## Aşama 7 İkinci Veri Seti (LFM-1b ve Sosyal Ağ) Uyumluluk ve Fizibilite Özeti

- **Araştırma Kapsamı Genişletmesi:** Birinci veri seti olan **Last.fm HetRec 2011** (Aşama 1–6) sonuçları ve dosyaları birebir korunarak, çalışmanın ikinci bir veri seti üzerinde aynı araştırma sorusu ve aynı üç öneri yöntemiyle sınanması için **LFM-1b** ve **Last.fm Social Connections** (`zenodo.org/records/5585638`) uyumluluk incelemesi gerçekleştirildi *(Faz 7 onay kapısı kuralı gereği büyük ham arşiv henüz indirilmedi ve Faz 8 başlatılmadı)*.
- **Erişilebilirlik ve Lisans Doğrulaması (`2026-12-14`):** Orijinal JKU LFM-1b sayfasının (`cp.jku.at/datasets/LFM-1b/`) tam `LFM-1b.zip` indirmesini lisans sorunları nedeniyle kapattığı (`HTTP 404` / `403`) tespit edildi. Aynı araştırma grubunun CERN Zenodo üzerindeki açık erişimli (`CC-BY-4.0`) tüm LFM-1b veri setleri denetlendi ve **`Zenodo 3477842` (*Culture-Aware Music Recommendation Dataset / Cultural LFM-1b*, `55.190` kullanıcı, `351.469.333` ham dinleme olayı)** ile **`Zenodo 5585638` (*Last.fm Social Connections*, `11.792` kullanıcı, `78.989` yönsüz arkadaşlık bağı)** ikilisinin canlı, MD5-doğrulamalı ve akademik kullanıma açık olduğu doğrulandı.
- **Kimlik ve Sosyal Ağ Örtüşmesi (`%100,00` Yerel `user_id` Uyumu):** İki kaynak kesiştirildiğinde yayınlanmış sosyal ağın **`%88,10`'una karşılık gelen `10.389` eşleşen kullanıcı** (`10.144` bağlı kullanıcı + `245` aktif arkadaşı kalmayan doğal kontrol kullanıcısı) ve **`65.884` geçerli yönsüz arkadaşlık bağı (`%83,41`)** korunmaktadır (ortalama derece `12,99`, dev bağlı bileşen `%85,66`; HetRec 2011'in `5,53×` kullanıcı ve `5,23×` arkadaşlık bağı ölçeği).
- **Hesaplama Fizibilitesi ve Testler:** `events.tar.gz` (`2,82 GB`) diske `13,86 GB` açılmadan tek geçişli akışsal (streaming) okumayla işlenebilmekte ve `batch_size = 256` yığın skorlama ile toplam tepe RAM gereksinimi `~1,32 – 2,18 GB` aralığında kalmaktadır. Tüm mevcut ve yeni Faz 7 birim testleri çalıştırıldı: **`59/59 pytest PASSED`** (`54` HetRec 2011 + `5` LFM-1b Faz 7).

## Aşama 8 İkinci Veri Seti (LFM-1b) İndirme, Ön İşleme ve Veri Hazırlığı Özeti

- **İndirme ve MD5/SHA-256 Bütünlük Doğrulaması (`CC-BY-4.0`):** Onaylanan `Zenodo 3477842` (*Cultural LFM-1b*: `events.tar.gz` `2,82 GB`, `users.tsv` `1,89 MB`, `README.md`) ve `Zenodo 5585638` (*Last.fm Social Connections*: `LFM-1b_social.zip` `1,79 MB`) dosyaları indirildi ve `4/4` dosyanın resmî MD5 sağlama toplamları doğrulandı (`data/lfm1b/raw/` GitHub'dan hariçtir).
- **Akışsal (Streaming) Ön İşleme ve Kaynak Kullanımı:** `13,86 GB` açık boyutlu `events.tsv` diske çıkarılmadan `88` yığında akışsal olarak tarandı (**`351.469.333` ham olay**, `0` eksik/geçersiz değer; akışsal tarama süresi `~80 s`, toplam boru hattı `311,65 s`, ölçülen gerçek Win32 işletim sistemi tepe RAM kullanımı **`1.316,88 MB` / `~1,29 GiB`**).
- **Kullanıcı Eşleştirme ve K1 Filtrelemesi (`min_interactions >= 5`):** Meta-veri düzeyinde `10.389`, olay akışı düzeyinde `10.388` kullanıcı eşleşti (`1` sıfır-olaylı kullanıcı + `19` düşük etkileşimli kullanıcı dışlandı) → **`U_active = 10.369` aktif kullanıcı (`%99,81` koruma)**, **`192.231` benzersiz sanatçı** (hiçbir sanatçı metin adı uydurulmadı; orijinal `artist_id` korundu), **`3.973.682` tekil `(kullanıcı, sanatçı)` etkileşimi** (`%99,800642` seyreklik).
- **Sosyal Ağ ve Deterministik Bölme (`seed_u = 42 + userID`, `seed_val = 100000042 + userID`):**
  - **Sosyal Ağ (`10.369 × 10.369`):** **`65.802` yönsüz arkadaşlık bağı** (`131.604` simetrik yönlü kayıt, `0` öz-döngü, ortalama derece `12,6921`, medyan `4`, yoğunluk `0,001224`; `10.117` bağlı + `252` gözlenen aktif bağı kalmayan kullanıcı).
  - **Dış Ayrım:** **`3.178.952` `outer_train`** (`|I_train| = 175.883`, `%99,825690` seyreklik, `36,42 MB` CSR) / **`794.730` `outer_test`** (`777.050` warm = `%97,78` + `17.680` cold = `%2,22`; **`U_eval = 10.369`**, ort. `74,94` warm test sanatçısı; Faz 9 için dokunulmadan kilitli).
  - **İç Doğrulama Ayrımı:** **`2.543.173` `subtrain`** (`|I_subtrain| = 160.574`) / **`635.779` `val`** (`U_val = 10.368`).
- **Doğrulama & Yeniden Üretilebilirlik:** İki bağımsız tam koşu arasında tüm CSV ayrım dosyalarının SHA-256 özetleri `%100` bit-düzeyinde özdeş çıktı; **`62/62 pytest PASSED`** (`54` HetRec 2011 + `5` Faz 7 + `3` Faz 8). *Bu aşamada hiçbir öneri modeli eğitilmedi.*

## Aşama 9 İkinci Veri Seti (LFM-1b) Öneri Deneyleri, İstatistiksel Analiz ve HetRec 2011 ile Karşılaştırma Özeti

- **Sızıntısız Protokol & İç Doğrulama Seçimi (`subtrain` → `val`, `U_val = 10.368`, `outer_test_accessed = False`):** Faz 8'de hazırlanan `data/lfm1b/processed/` girdileri `%100` sağlama toplamı ve sayısal mutabakatla yüklendi (`13,91 GB` tam yoğun matris bellekte üretilmeden `batch_size = 128` ve `O(|I|)` `argpartition` ile toplam `969,66 s` çalışma süresi, **`2.224,31 MB` / `2,17 GiB` gerçek Win32 tepe RAM**). İç doğrulamada **`k* = 64`** (`val NDCG@10 = 0.236895`) ve **`α* = 0.95`** (`val NDCG@10 = 0.236993`; `α = 1.0` saf MF ile `%100` özdeş, `α = 0.0` saf sosyal `0.077515`) seçilerek kilitlendi.
- **Nihai Dış Test Birincil Warm-Start Sonuçları (`U_eval = 10.369`, `|I_train| = 175.883`, `777.050` warm test etkileşimi = `%97,78`):**
  - **Yöntem 1 — Popularity Baseline:** `P@10 = 0.102401` · `R@10 = 0.017726` · `NDCG@10 = 0.108585` · `Hit Rate@10 = 0.526087` (`%52,61`, `5.455` kullanıcı) · `53` sanatçı (`%0,0301`).
  - **Yöntem 2 — Matrix Factorization (`TruncatedSVD`, `k* = 64`):** **`P@10 = 0.387154`** (`+278,08%` vs Pop) · `R@10 = 0.072797` (`+310,67%` vs Pop) · **`NDCG@10 = 0.427694`** (`+293,88%` vs Pop, `Cohen's dz = +1.2665`) · **`Hit Rate@10 = 0.919857`** (`%91,99`, `+39,38 pp` vs Pop) · **`1.719` sanatçı** (`%0,9774`).
  - **Yöntem 3 — Socially Enhanced MF (Dondurulmuş `k* = 64` MF + Sosyal Skor Birleştirme, `α* = 0.95`):** `P@10 = 0.386546` (`-0,16%` vs MF) · **`R@10 = 0.072901`** (`+0,14%` vs MF) · `NDCG@10 = 0.427097` (`-0,14%` vs MF) · `Hit Rate@10 = 0.919182` (`%91,92`, `-0,07 pp` vs MF) · `1.707` sanatçı (`%0,9705`); sinyalsiz `252` kullanıcı `%100` saf MF sıralamasına geri döndü (`0.000000` fark).
- **Eşleştirilmiş İstatistiksel Analiz ve Veri Setleri Arası Karşılaştırma (`N = 10.369`):** `Social MF - MF` `NDCG@10` farkı `-0.000597` (`%95` bootstrap GA `[-0.001126, -0.000091]`, Wilcoxon `p = 0.0350`, **`Cohen's dz = -0.0220`**, `rank-biserial r = -0.0353`; `2.281` iyileşen / `5.621` sabit / `2.467` gerileyen; `P@10`, `R@10` ve `HR@10` farkları istatistiksel olarak sıfırdan ayırt edilemez `p ≥ 0.156`). Kişisel profil derinliğinin `50` sanatçıyla sınırlı olduğu **HetRec 2011**'de doğrusal sosyal birleştirme anlamlı ve mütevazı bir kazanç (`+4,14%` `NDCG@10`, `α* = 0.75`, `dz = +0.1354`) sağlarken, kullanıcı başına `~383` sanatçılık derin geçmişe ve `11,5×` daha büyük kataloğa sahip **LFM-1b**'de yüksek kapasiteli kişisel `TruncatedSVD` (`k* = 64`) doygunluğa ulaşarak sosyal birleştirmeyi pratik açıdan nötr/ihmal edilebilir kılmaktadır (`|dz| = 0.0220`). Tüm mevcut ve yeni Faz 9 testleri doğrulandı: **`69/69 pytest PASSED`**.

## Nihai İki Veri Kümeli Akademik Proje Raporu ve Ders Sunumu (`reports/final/`)

- **Nihai Akademik Proje Raporu (`20` Sayfa, Türkçe, IEEE Kaynakçalı):** **Last.fm HetRec 2011** (`N = 1.875`) ve **Last.fm LFM-1b** (`N = 10.369`) üzerinde yürütülen tüm sızıntısız deneylerin, `9` adet Türkçe mimari/sonuç görselinin, `7` karşılaştırmalı tablonun ve `21` doğrulanmış IEEE kaynağının yer aldığı nihai rapor:
  - [Word Raporu (`.docx`)](reports/final/Socially_Enhanced_Music_Recommendation_Project_Report.docx) · [PDF Raporu (`.pdf`)](reports/final/Socially_Enhanced_Music_Recommendation_Project_Report.pdf) · [Markdown Kaynağı (`.md`)](reports/final/Socially_Enhanced_Music_Recommendation_Project_Report.md) · [Nihai Görseller (`reports/final/figures/`)](reports/final/figures/)
- **Nihai Ders Sunumu (`14` Slayt, `~10` Dakika, Türkçe):** [PowerPoint Sunumu (`.pptx`)](reports/final/Socially_Enhanced_Music_Recommendation_Presentation.pptx)

## Aşama Takibi ve Raporlar

| Aşama | Durum | Raporlar ve Çıktılar |
| :--- | :--- | :--- |
| **Aşama 1: Veri Setinin İncelenmesi** | Tamamlandı (v1.1) | [Markdown Raporu](reports/phase_01_dataset_inspection/Dataset_Inspection_Report.md) · [DOCX Raporu](reports/phase_01_dataset_inspection/Dataset_Inspection_Report.docx) · [JSON Özet](reports/phase_01_dataset_inspection/Dataset_Inspection_Summary.json) |
| **Aşama 2: Veri Ön İşleme ve Ayrım** | Tamamlandı (Colab — 22/22 Test PASSED) | [Uygulama Raporu (MD)](reports/phase_02_preprocessing/Phase_02_Implementation_Report.md) · [Uygulama Raporu (DOCX)](reports/phase_02_preprocessing/Phase_02_Implementation_Report.docx) · [JSON Özet](reports/phase_02_preprocessing/Phase_02_Implementation_Summary.json) · [Colab Defteri](notebooks/Phase_02_Data_Preprocessing.ipynb) ([Colab'da Aç](https://colab.research.google.com/drive/1EzzJ3mUR3qhskOXrNUk8UmQ-Bsb9TOFM)) · [Teknik Plan (MD)](reports/phase_02_preprocessing/Phase_02_Technical_Plan.md) |
| **Aşama 3: Popularity Baseline (Yöntem 1)** | Tamamlandı (Colab — 32/32 Test PASSED) | [Uygulama Raporu (MD)](reports/phase_03_popularity/Phase_03_Implementation_Report.md) · [Uygulama Raporu (DOCX)](reports/phase_03_popularity/Phase_03_Implementation_Report.docx) · [JSON Özet](reports/phase_03_popularity/Phase_03_Implementation_Summary.json) · [Colab Defteri](notebooks/Phase_03_Popularity_Baseline.ipynb) ([Colab'da Aç](https://colab.research.google.com/drive/1XK5Cunef_hjqbF_Wq1cO-89zwX3zzFyT)) · [Kod (`src/popularity.py`)](src/popularity.py) · [Metrikler (`src/evaluation.py`)](src/evaluation.py) · [Testler (`tests/test_popularity.py`)](tests/test_popularity.py) |
| **Aşama 4: Matrix Factorization (`TruncatedSVD`, Yöntem 2)** | Tamamlandı (Colab — 45/45 Test PASSED) | [Uygulama Raporu (MD)](reports/phase_04_matrix_factorization/Phase_04_Implementation_Report.md) · [Uygulama Raporu (DOCX)](reports/phase_04_matrix_factorization/Phase_04_Implementation_Report.docx) · [JSON Özet](reports/phase_04_matrix_factorization/Phase_04_Implementation_Summary.json) · [Colab Defteri](notebooks/Phase_04_Matrix_Factorization.ipynb) ([Colab'da Aç](https://colab.research.google.com/drive/1dNiHQUe1d4ie3mi3Hj93d3g7GIAXaK7V)) · [Kod (`src/matrix_factorization.py`)](src/matrix_factorization.py) · [CLI (`scripts/run_phase04_matrix_factorization.py`)](scripts/run_phase04_matrix_factorization.py) · [Testler (`tests/test_matrix_factorization.py`)](tests/test_matrix_factorization.py) |
| **Aşama 5: Sosyal Entegrasyon (Socially Enhanced MF, Yöntem 3)** | Tamamlandı (Colab — 54/54 Test PASSED) | [Uygulama Raporu (MD)](reports/phase_05_socially_enhanced_mf/Phase_05_Implementation_Report.md) · [Uygulama Raporu (DOCX)](reports/phase_05_socially_enhanced_mf/Phase_05_Implementation_Report.docx) · [JSON Özet](reports/phase_05_socially_enhanced_mf/Phase_05_Implementation_Summary.json) · [Bağımsız QA Raporu (MD)](reports/phase_05_socially_enhanced_mf/Phase_05_Independent_QA_Report.md) · [Bağımsız QA Raporu (DOCX)](reports/phase_05_socially_enhanced_mf/Phase_05_Independent_QA_Report.docx) · [Colab Defteri](notebooks/Phase_05_Socially_Enhanced_MF.ipynb) ([Colab'da Aç](https://colab.research.google.com/drive/1BHTYETnU_mPQcVt9GySdDdCVQbNsvqa4)) · [Kod (`src/socially_enhanced_mf.py`)](src/socially_enhanced_mf.py) · [CLI (`scripts/run_phase05_socially_enhanced_mf.py`)](scripts/run_phase05_socially_enhanced_mf.py) · [Testler (`tests/test_socially_enhanced_mf.py`)](tests/test_socially_enhanced_mf.py) |
| **Aşama 6: Karşılaştırmalı Değerlendirme ve Nihai Sonuç Raporu** | Tamamlandı (54/54 Test & QA PASSED) | [Nihai Karşılaştırma Raporu (MD)](reports/phase_06_final_comparison/Phase_06_Final_Comparative_Report.md) · [Nihai Karşılaştırma Raporu (DOCX)](reports/phase_06_final_comparison/Phase_06_Final_Comparative_Report.docx) · [JSON Özet](reports/phase_06_final_comparison/Phase_06_Final_Comparative_Summary.json) · [Bağımsız QA Raporu (MD)](reports/phase_06_final_comparison/Phase_06_Independent_QA_Report.md) · [Bağımsız QA Raporu (DOCX)](reports/phase_06_final_comparison/Phase_06_Independent_QA_Report.docx) · [Karşılaştırma Grafikleri (`figures/`)](reports/phase_06_final_comparison/figures/) |
| **Aşama 7: İkinci Veri Seti (LFM-1b) Uyumluluk ve Fizibilite Analizi** | Tamamlandı (`59/59` Test PASSED) | [Uyumluluk Raporu (MD)](reports/lfm1b/phase_07_compatibility/Phase_07_LFM1b_Compatibility_and_Feasibility_Report.md) · [Uyumluluk Raporu (DOCX)](reports/lfm1b/phase_07_compatibility/Phase_07_LFM1b_Compatibility_and_Feasibility_Report.docx) · [JSON Özet](reports/lfm1b/phase_07_compatibility/Phase_07_LFM1b_Compatibility_Summary.json) · [Veri Kaynakları & MD5 (`data/lfm1b/README.md`)](data/lfm1b/README.md) · [Kod (`src/lfm1b/compatibility.py`)](src/lfm1b/compatibility.py) · [Testler (`tests/test_lfm1b_phase07_compatibility.py`)](tests/test_lfm1b_phase07_compatibility.py) |
| **Aşama 8: İkinci Veri Seti (LFM-1b) İndirme, Ön İşleme ve Veri Hazırlığı** | Tamamlandı (`62/62` Test PASSED) | [Hazırlık Raporu (MD)](reports/lfm1b/phase_08_preparation/Phase_08_LFM1b_Data_Preparation_Report.md) · [Hazırlık Raporu (DOCX)](reports/lfm1b/phase_08_preparation/Phase_08_LFM1b_Data_Preparation_Report.docx) · [JSON Özet (`results/lfm1b/`)](results/lfm1b/phase_08_preparation/Phase_08_Data_Preparation_Summary.json) · [Yeniden Üretim Kılavuzu (`data/lfm1b/README.md`)](data/lfm1b/README.md) · [İndirici (`src/lfm1b/download.py`)](src/lfm1b/download.py) · [Ön İşleme (`src/lfm1b/preprocessing.py`)](src/lfm1b/preprocessing.py) · [CLI (`scripts/run_phase08_lfm1b_preparation.py`)](scripts/run_phase08_lfm1b_preparation.py) · [Testler (`tests/test_lfm1b_phase08_preparation.py`)](tests/test_lfm1b_phase08_preparation.py) |
| **Aşama 9: İkinci Veri Seti (LFM-1b) Öneri Deneyleri ve Karşılaştırmalı İstatistiksel Analiz** | Tamamlandı (`69/69` Test PASSED) | [Deney Raporu (MD)](reports/lfm1b/phase_09_experiments/Phase_09_LFM1b_Experimental_Results_Report.md) · [Deney Raporu (DOCX)](reports/lfm1b/phase_09_experiments/Phase_09_LFM1b_Experimental_Results_Report.docx) · [Nihai Test JSON](results/lfm1b/phase_09_experiments/lfm1b_final_test_results.json) · [İç Doğrulama JSON](results/lfm1b/phase_09_experiments/lfm1b_validation_results.json) · [İstatistiksel Analiz JSON](results/lfm1b/phase_09_experiments/lfm1b_statistical_analysis.json) · [Sosyal Alt-Grup JSON](results/lfm1b/phase_09_experiments/lfm1b_social_subgroup_results.json) · [Grafikler (`figures/`)](reports/lfm1b/phase_09_experiments/figures/) · [Kod (`src/lfm1b/experiments.py`)](src/lfm1b/experiments.py) · [CLI (`scripts/run_phase09_lfm1b_experiments.py`)](scripts/run_phase09_lfm1b_experiments.py) · [Testler (`tests/test_lfm1b_phase09_experiments.py`)](tests/test_lfm1b_phase09_experiments.py) |
| **Nihai Rapor ve Sunum: İki Veri Kümeli Akademik Proje Raporu ve Ders Sunumu** | Tamamlandı (`20` Sayfa Rapor & `14` Slayt Sunum) | [Nihai Word Raporu (DOCX)](reports/final/Socially_Enhanced_Music_Recommendation_Project_Report.docx) · [Nihai PDF Raporu (PDF)](reports/final/Socially_Enhanced_Music_Recommendation_Project_Report.pdf) · [Markdown Kaynağı (MD)](reports/final/Socially_Enhanced_Music_Recommendation_Project_Report.md) · [Nihai PowerPoint Sunumu (PPTX)](reports/final/Socially_Enhanced_Music_Recommendation_Presentation.pptx) · [Nihai Görseller (`reports/final/figures/`)](reports/final/figures/) |

## Proje Klasör Yapısı

```text
Socially Enhanced Music Recommendation/
├── data/
│   ├── raw/                  # Orijinal HetRec 2011 veri dosyaları (.gitignore ile hariç)
│   └── processed/            # İşlenmiş veri dosyaları (.gitignore ile hariç)
├── notebooks/
│   ├── Phase_02_Data_Preprocessing.ipynb       # Google Colab'da çalıştırılmış Aşama 2 defteri
│   ├── Phase_03_Popularity_Baseline.ipynb      # Google Colab'da çalıştırılmış Aşama 3 defteri
│   ├── Phase_04_Matrix_Factorization.ipynb     # Google Colab'da çalıştırılmış Aşama 4 defteri
│   └── Phase_05_Socially_Enhanced_MF.ipynb     # Google Colab'da çalıştırılmış Aşama 5 defteri
├── src/                      # Modüler Python kaynak kodları
│   ├── config.py
│   ├── data_download.py
│   ├── data_inspection.py
│   ├── evaluation.py           # Ortak Top-K metrikleri (Precision@10, Recall@10, NDCG@10, C3, K2)
│   ├── matrix_factorization.py # Aşama 4 Yöntem 2 TruncatedSVD ve Aşama 5 yeniden kullanılabilir skor API'si
│   ├── popularity.py           # Aşama 3 Yöntem 1 popülerlik taban çizgisi (K4 — outer_train only)
│   ├── preprocessing.py        # Aşama 2 ön işleme, deterministik split ve matris üretimi
│   ├── socially_enhanced_mf.py # Aşama 5 Yöntem 3 sıralama aşaması sosyal skor birleştirme (K5 & C2)
│   ├── tables_export.py
│   ├── visualization.py
│   └── report_generator.py
├── scripts/                  # Çalıştırılabilir CLI boru hatları
│   ├── download_dataset.py
│   ├── run_phase01_inspection.py
│   ├── run_phase02_preprocessing.py
│   ├── run_phase03_popularity.py
│   ├── run_phase04_matrix_factorization.py
│   └── run_phase05_socially_enhanced_mf.py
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
│   ├── phase_03_popularity/
│   │   ├── Phase_03_Implementation_Report.md
│   │   ├── Phase_03_Implementation_Report.docx
│   │   └── Phase_03_Implementation_Summary.json
│   ├── phase_04_matrix_factorization/
│   │   ├── Phase_04_Implementation_Report.md
│   │   ├── Phase_04_Implementation_Report.docx
│   │   └── Phase_04_Implementation_Summary.json
│   ├── phase_05_socially_enhanced_mf/
│   │   ├── Phase_05_Implementation_Report.md
│   │   ├── Phase_05_Implementation_Report.docx
│   │   ├── Phase_05_Implementation_Summary.json
│   │   ├── Phase_05_Independent_QA_Report.md
│   │   └── Phase_05_Independent_QA_Report.docx
│   └── phase_06_final_comparison/
│       ├── Phase_06_Final_Comparative_Report.md
│       ├── Phase_06_Final_Comparative_Report.docx
│       ├── Phase_06_Final_Comparative_Summary.json
│       ├── Phase_06_Independent_QA_Report.md
│       ├── Phase_06_Independent_QA_Report.docx
│       └── figures/
│           ├── fig01_three_methods_core_metrics.png
│           ├── fig02_social_mf_vs_mf_relative_changes.png
│           ├── fig03_three_methods_summary_table.png
│           └── fig04_c3_friend_subgroups_comparison.png
├── tests/                    # Otomatik pytest doğrulama testleri (54/54 PASSED)
│   ├── test_dataset_inspection.py
│   ├── test_preprocessing.py
│   ├── test_popularity.py
│   ├── test_matrix_factorization.py
│   └── test_socially_enhanced_mf.py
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

# 6. Aşama 4 Matrix Factorization (TruncatedSVD) öneri modeli (veya Google Colab defteri)
.venv\Scripts\python.exe scripts/run_phase04_matrix_factorization.py

# 7. Aşama 5 Socially Enhanced Matrix Factorization skor birleştirme modeli (veya Google Colab defteri)
.venv\Scripts\python.exe scripts/run_phase05_socially_enhanced_mf.py

# 8. Tüm otomatik doğrulama testlerini çalıştırma (Aşama 1–5: 54 test)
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
