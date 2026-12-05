# Aşama 2 Kesinleştirilmiş Teknik Planı: Veri Ön İşleme, Eğitim/Test Ayrımı ve Üç Öneri Yöntemi Hazırlığı

**Proje:** Socially Enhanced Music Recommendation Using Matrix Factorization  
**Kurum / Program:** Gazi Üniversitesi — Bilgisayar Mühendisliği Yüksek Lisans Programı  
**Ders:** Sosyal Ağ Analizi ve Güvenliği  
**Veri Seti:** Yalnızca Last.fm HetRec 2011 (`hetrec2011-lastfm-2k`)  
**Aşama:** Faz 2 — Kesinleştirilmiş Teknik Plan *(v2.0 — K1–K5 Onaylandı, C1–C3 Uygulandı)*  
**Durum:** Plan Kesinleştirildi — Aşama 2 Uygulama Onayı Bekleniyor (`implementation_started: false`)  
**Tarih:** 2026-12-05 16:28 UTC  
**GitHub Repository:** https://github.com/yilmazyavuzselim/Socially-Enhanced-Music-Recommendation  
**Önceki Aşama Raporu:** [Aşama 1 Veri Seti İnceleme Raporu (v1.1)](../phase_01_dataset_inspection/Dataset_Inspection_Report.md)  
**Birincil Antigravity Modeli:** Gemini 4 Neon (High Reasoning / Yüksek Akıl Yürütme)  
**QA Denetimi:** Read-Only QA Engineer Ajanı (bağımsız tutarlılık incelemesi)  

> **Önemli Kapsam ve Durdurma Bildirimi:** Bu belge, onaylanan **K1–K5** tasarım kararları ve **C1–C3** teknik düzeltmeleriyle kesinleştirilmiş **Aşama 2 teknik planıdır**. Aşama 2 henüz **uygulanmamıştır**: ön işleme kodu (`src/preprocessing.py`) yazılmamış, veri seti dönüştürülmemiş, model eğitilmemiş ve ham veri dosyalarına dokunulmamıştır. Kodlama ve veri dönüşümüne yalnızca bu kesinleştirilmiş planın son onayı alındıktan sonra başlanacaktır.

---

## 1. Onaylanan Tasarım Kararları (K1–K5) ve Teknik Düzeltmeler (C1–C3) Özeti

| Kod | Başlık | Durum | Kesinleştirilmiş Kural |
| :--- | :--- | :--- | :--- |
| **K1** | Minimum Kullanıcı Etkileşim Eşiği | **ONAYLANDI** | `min_interactions >= 5` (Aşama 1 istatistiklerine göre 1.892 kullanıcının **1.877'si = %99,21** korunur; yalnızca `< 5` sanatçılı 15 uç kullanıcı dışlanır). |
| **K2** | Item Cold-Start Politikası | **ONAYLANDI** | Birincil değerlendirme yalnızca eğitim sanatçı sözlüğünde (`I_train`) bulunan **warm** test sanatçılarını kullanır. Cold-start test sanatçıları sessizce silinmez; sayıları, oranları ve etkileri ayrı raporlanır ve teknik olarak anlamlı olduğu ölçüde cold-start öğelerini içeren orijinal test seti için ikincil betimsel tablo sunulur. |
| **K3** | Hiperparametre Doğrulama Protokolü | **ONAYLANDI** | Dış `train/test` ayrımı sabitlenir (`test` kilitlenir). Yalnızca dış `train` verisi içsel `subtrain/validation` olarak bölünür; `k` (`TruncatedSVD`) ve `alpha` yalnızca `subtrain` üzerinde eğitilip `validation` üzerinde seçilir. Ardından nihai model **tam dış `train`** üzerinde yeniden eğitilir ve dokunulmamış dış `test` setinde **yalnızca bir kez** değerlendirilir. |
| **K4** | Birincil Popülerlik Ölçütü | **ONAYLANDI** | Yalnızca eğitim verisinden hesaplanan **`unique_listeners_train`** (sanatçıyı eğitim setinde dinleyen benzersiz kullanıcı sayısı). Eşitlik bozma: (1) daha yüksek `unique_listeners_train`, (2) daha yüksek `sum(log1p(play_count))`, (3) artan `artist_idx`. |
| **K5** | Sosyal Skor ve Normalizasyon | **ONAYLANDI** | Satır-normalize arkadaşlık matrisi kullanılarak arkadaşların **yalnızca eğitim** etkileşimlerinin ortalama `log1p(play_count)` değeri hesaplanır. MF skorları kullanıcı bazlı güvenli Min-Max `[0, 1]` ile, sosyal skorlar aday maksimumuna bölünerek (`0 → 0` korunarak) normalize edilir. `FinalScore(u,i) = alpha * NormalizedMF(u,i) + (1 - alpha) * NormalizedSocial(u,i)`. `alpha` doğrulama `NDCG@10` ile seçilir (`alpha=0,8` yalnızca referans noktasıdır; `alpha=1,0` MF sıralamasını birebir yeniden üretmeli; `alpha=0,0` salt-sosyal tanısal referanstır). |
| **C1** | Deterministik Kullanıcı Bazlı Ayrım | **UYGULANDI** | Küresel RNG kesinlikle kullanılmaz. Her uygun kullanıcı için ayrı deterministik üreteç **`seed_u = 42 + original_userID`** (`np.random.default_rng(42 + original_userID)`) kullanılır; iç doğrulama ayrımı çakışmayı önlemek için ayrı deterministik ofset **`seed_u_val = 10042 + original_userID`** kullanır. |
| **C2** | Sıfır-Aralık (Zero-Range) Güvenli Normalizasyon | **UYGULANDI** | Aday MF skorlarında `max(score) == min(score)` durumunda sıfıra bölme yapılmaz; tüm adaylara sabit **`0.5`** atanır ve deterministik `artist_idx` eşitlik bozması uygulanır. Sosyal normalizasyonda `max(social) == 0` ise tüm adaylara **`0.0`** atanır; bu sayede her `alpha > 0` için Yöntem 2 (MF) sıralamasına otomatik geri dönüş (graceful fallback) korunur. |
| **C3** | Arkadaş Sayısı Alt-Grup Analizi | **UYGULANDI** | Basit sosyal skor yöntemi korunur (ek güven ağırlıklandırması veya karmaşık graf algoritması eklenmez). Nihai değerlendirmede performans **1–3 arkadaş**, **4–15 arkadaş**, **16 ve üzeri arkadaş** gruplarına ve **kullanılabilir sosyal sinyali olmayan kullanıcılara** göre ayrı raporlanır. Satır normalizasyonunun ölçeği kontrol ettiği ancak farklı arkadaş sayılarında eşit güvenilirlik garanti etmediği açıkça belgelenir. |

---

## 2. Projenin Amacı ve Aşama 1 Veri Kısıtları

Projemizin temel amacı, Last.fm HetRec 2011 veri seti üzerinde kullanıcıların müzik dinleme geçmişlerine ek olarak sosyal arkadaşlık ilişkilerinin müzik öneri performansını artırıp artırmadığını basit, anlaşılabilir, tekrarlanabilir ve adil koşullarda araştırmaktır.

Karşılaştırılacak üç yaklaşım:
1. **Yöntem 1 — Popularity-Based Recommendation:** Yalnızca eğitim verisinden hesaplanan popülerlik taban çizgisi (baseline).
2. **Yöntem 2 — Matrix Factorization (`TruncatedSVD`):** Yalnızca eğitim etkileşim matrisi üzerinde `scikit-learn` `TruncatedSVD` ile öğrenilen doğrusal düşük-dereceli (low-rank) matris yaklaşımı.
3. **Yöntem 3 — Socially Enhanced Matrix Factorization:** **Yöntem 2'de eğitilmiş aynı `TruncatedSVD` modelinin** skorlarını, arkadaşların eğitim dinleme geçmişinden üretilen normalize sosyal tercih skorlarıyla birleştiren hibrit yaklaşım. *(Üçüncü yöntem için ayrı bir Matrix Factorization modeli eğitilmeyecek; sosyal bilgi SVD eğitimine dahil edilmeyecektir.)*

### Aşama 1'den Devralınan Sabit Veri Kısıtları

| Aşama 1 Bulgusu (v1.1) | Ölçülen Değer | Aşama 2 Tasarımındaki Yeri |
| :--- | ---: | :--- |
| Çekirdek kullanıcı / sanatçı tutarlılığı | 1.892 kullanıcı · 17.632 sanatçı (%100 uyum) | Çekirdek üç dosya kayıpsız ardışık indekslenebilir. |
| Dinleme etkileşimi & matris seyrekliği | 92.834 etkileşim · %99,7217 seyreklik | `scipy.sparse.csr_matrix` ile `< 1 MB` eğitim belleği. |
| Ham `weight` çarpıklığı | Min 1 · Medyan 260 · Maks 352.698 · Çarpıklık 43,27 | `log1p(weight)` dönüşümü ölçek kararlılığı sağlar. |
| 50 sanatçı üst sınırı (right-censoring) | 1.829 kullanıcı (%96,67) tam 50 sanatçı | %80/%20 ayrımında çoğunlukta 40 eğitim + 10 test öğesi. |
| Düşük etkileşimli uç kullanıcılar | 15 kullanıcı `< 5` (8 kullanıcı `= 1`), 18 kullanıcı `< 10` | **K1** (`min_interactions >= 5`) ile 1.877 kullanıcı (%99,21) korunur. |
| Tek dinleyicili uzun kuyruk sanatçıları | 10.679 sanatçı (%60,57) tek dinleyici | **K2** iki katmanlı warm/cold-start raporlama politikasını zorunlu kılar. |
| Arkadaşlık ağı simetrisi ve derece dağılımı | 12.717 yönsüz bağ (%100 çift yönlü); 203 kullanıcı tek arkadaşlı | **K5** satır-normalize matris ve **C3** arkadaş-derecesi alt-grup analizini gerekçelendirir. |
| Dinleme zaman damgası yokluğu | `user_artists.dat` yalnızca kümülatif toplam içerir | Kronolojik ayrım mümkün değil; **C1** kullanıcı bazlı deterministik ayrım uygulanır. |

---

## 3. Veri Ön İşleme Planı

### 3.1 Kullanılacak ve Hariç Tutulacak Dosyalar

| Dosya | Karar | Gerekçe |
| :--- | :--- | :--- |
| `data/raw/user_artists.dat` | **Kullanılacak** | Kullanıcı–sanatçı etkileşimlerinin ve `weight` değerlerinin tek kaynağı (92.834 satır, UTF-8). |
| `data/raw/user_friends.dat` | **Kullanılacak** | Yöntem 3 için yönsüz/simetrik arkadaşlık ağı (25.434 yönlü satır = 12.717 yönsüz çift, UTF-8). |
| `data/raw/artists.dat` | **Kullanılacak** | Sanatçı kimlik doğrulaması ve raporlarda sanatçı adı gösterimi (17.632 satır, UTF-8). Model girdisi olarak kullanılmaz. |
| `data/raw/tags.dat` | **Hariç** | Etiket tabanlı içerik önerisi proje kapsamı dışındadır. |
| `data/raw/user_taggedartists.dat` | **Hariç** | Kapsam dışıdır; Aşama 1'de katalogda bulunmayan 390 yetim `artistID` ve 5 adet 2002 öncesi yıl anomalisi (`1956, 1957, 1979`) tespit edilmiştir. |
| `data/raw/user_taggedartists-timestamps.dat` | **Hariç** | Etiketleme zamanı dinleme tarihini temsil etmez; 390 yetim `artistID` ve 4 negatif Unix timestamp içerir. |
| `data/raw/readme.txt` | **Hariç** | Yalnızca veri seti dokümantasyonu ve akademik atıf kaynağıdır. |

### 3.2 Güvenli Yükleme ve Savunmacı Veri Kontrolleri

Orijinal ham dosyalar kesinlikle değiştirilmeyecektir. Çekirdek dosyalar okunurken şu standart kontroller uygulanacaktır:
1. `sep="\t"`, `encoding="utf-8"`, `quoting=csv.QUOTE_NONE` ve `keep_default_na=False` (özellikle `artists.dat`'taki 16 çift tırnaklı satırın bozulmaması için).
2. `user_artists.dat`: `weight > 0` tamsayı doğrulaması, `(userID, artistID)` tekillik doğrulaması, tüm `artistID`'lerin `artists.dat` içinde mevcut olduğunun doğrulanması.
3. `user_friends.dat`: öz-döngü yokluğu (`userID != friendID`), `(userID, friendID)` tekilliği ve `%100` çift yönlü simetri doğrulaması.
4. `artists.dat` içindeki 444 boş `pictureURL` (%2,52) kullanılmadığından satır silinmeyecek; 12 büyük/küçük harf duyarsız Unicode/Kiril sanatçı adı varyantı (%0,07) ham `artistID` düzeyinde birleştirilmeden korunacaktır.

### 3.3 Kullanıcı ve Sanatçı ID Eşleştirmesi (Veri Sızıntısız Sözlük İnşası)

- **Aktif Kullanıcı İndeksi (`0 .. |U_active| - 1`):** **K1** filtresi (`min_interactions >= 5`) sonrası kalan 1.877 aktif kullanıcı, artan `original_userID` sırasıyla ardışık tamsayı `user_idx` değerlerine eşlenir (`user_id_to_idx`, `idx_to_user_id`).
- **Eğitim Sanatçı Sözlüğü (`I_train`, `0 .. |I_train| - 1`):** **Test verisi sanatçı sözlüğü oluşturmak için kesinlikle kullanılmaz (K2).**
  - Dış nihai eğitimde sanatçı sözlüğü yalnızca dış `train` kümesinde en az 1 kez dinlenen sanatçılardan (`I_train`) oluşturulur ve artan `original_artistID` sırasıyla `0 .. |I_train| - 1` indekslerine eşlenir.
  - İç doğrulama aşamasında (**K3**) hiperparametre seçilirken aynı kural geçerlidir: iç aday/model sözlüğü yalnızca `subtrain` kümesinde görünen sanatçılardan (`I_subtrain`) oluşturulur; `validation` kümesi sözlük inşasına dahil edilmez.
- Tüm eşleme sözlükleri `data/processed/id_mappings.json` dosyasında saklanır (`.gitignore` kapsamında, yalnızca yerelde).

### 3.4 `log1p(weight)` Dönüşümü ve Seyrek Matris Maliyeti

- **Ağırlık Dönüşümü:** Tüm eğitim etkileşim ağırlıklarına $w'_{u,i} = \ln(1 + \text{weight}_{u,i})$ (`np.log1p`) uygulanacaktır.
  - Sıfır hücreleri korur ($\ln(1 + 0) = 0$), parametresiz olduğu için veri sızıntısı üretmez ve ham `weight`'teki `43,27` çarpıklığı bastırarak hem `TruncatedSVD`'nin kare hata optimizasyonunu hem de Yöntem 3 sosyal skor toplamasını aykırı dinleyicilere karşı dengeler.
- **Seyrek Matris & Hesaplama Maliyeti:**
  - `scipy.sparse.csr_matrix` (`shape = (|U_active|, |I_train|)`, `dtype = np.float32` / `np.float64`): ~74.000 sıfır-olmayan girdi için `< 1 MB` RAM.
  - Tam tahmin skor matrisi (`~1.877 × ~15.500`): `float32` ile `~116 MB`, `float64` ile `~233 MB`; kullanıcı blokları (batch) ile `< 30 MB` tepe bellek.
  - `TruncatedSVD` (`k = 16..100`) standart CPU'da `< 2 saniye` sürede eğitilir.

---

## 4. Kesinleştirilmiş Eğitim / Doğrulama / Test Ayrımı (K1, K2, K3, C1)

### 4.1 Dış Eğitim / Test Ayrımı — Deterministik Kullanıcı Bazlı Üreteç (C1)

`user_artists.dat` dinleme zaman damgası içermediğinden kullanıcı bazlı rastgele ayrım kullanılır. **Küresel bir RNG kesinlikle kullanılmayacak ve bu prosedür küresel RNG ile karıştırılmayacaktır (C1).**

**Kesin Prosedür:**
1. **K1 Filtresi:** Ham `user_artists.dat` içinde en az `5` benzersiz sanatçıya sahip kullanıcılar seçilir (`min_interactions >= 5` → **1.877 kullanıcı = %99,21**; `< 5` sanatçılı 15 kullanıcı çıkarılır).
2. **Aktif Arkadaşlık Grafı:** `user_friends.dat` yalnızca her iki ucu da $U_{\text{active}}$ içinde kalan kenarlara (`u ∈ U_active` ve `v ∈ U_active`) indirgenir. Bu indirgeme sonrası 0 arkadaşlı (izole) kalan kullanıcı oluşursa sayısı raporlanır ve **C2/C3** kapsamında yönetilir.
3. **Kullanıcı Bazlı Deterministik Karıştırma (C1):** Her uygun kullanıcı $u \in U_{\text{active}}$ için:
   - Kullanıcının etkileşimleri önce artan `original_artistID` sırasına dizilir (girdi satır sırasından tam bağımsızlık için).
   - Kullanıcıya özel bağımsız üreteç oluşturulur:
     $$\text{rng}_u = \text{np.random.default\_rng}(\text{seed}_u), \qquad \text{seed}_u = 42 + \text{original\_userID}$$
   - Kullanıcının $n_u$ adet etkileşimi `rng_u.permutation(n_u)` ile karıştırılır.
4. **Yuvarlama ve Kenar Durum Kuralı (%80 Eğitim / %20 Test):**
   $$n_{\text{test}}(u) = \max\Bigl(1,\ \min\bigl(n_u - 1,\ \lfloor 0.20 \cdot n_u + 0.5 \rfloor\bigr)\Bigr), \qquad n_{\text{train}}(u) = n_u - n_{\text{test}}(u)$$
   - *Yuvarlama Notu:* Standart yarım-yukarı yuvarlama ($\lfloor 0.20 \cdot n_u + 0.5 \rfloor$) Python'ın banker yuvarlamasından (`round(2.5) == 2`) kaynaklanan belirsizlikleri ortadan kaldırır.
   - Karıştırılmış dizinin ilk $n_{\text{test}}(u)$ etkileşimi `outer_test`, kalan $n_{\text{train}}(u)$ etkileşimi `outer_train` kümesine atanır.

| Profil Uzunluğu ($n_u$) | $0.20 \times n_u$ | $n_{\text{train}}(u)$ | $n_{\text{test}}(u)$ | İç Doğrulama (`subtrain` / `val`) |
| ---: | ---: | ---: | ---: | :--- |
| 5 (K1 alt sınırı) | 1,0 | **4** | **1** | 3 subtrain + 1 val |
| 6 – 7 | 1,2 – 1,4 | **5 – 6** | **1** | 4–5 subtrain + 1 val |
| 8 – 12 | 1,6 – 2,4 | **6 – 10** | **2** | 5–8 subtrain + 1–2 val |
| 15 | 3,0 | **12** | **3** | 10 subtrain + 2 val |
| 25 | 5,0 | **20** | **5** | 16 subtrain + 4 val |
| 50 (%96,67 çoğunluk) | 10,0 | **40** | **10** | **32 subtrain + 8 val** |

- **Çakışmasızlık ve Tekrarlanabilirlik Garantisi:** Her kullanıcıda `outer_train` ve `outer_test` aynı permütasyonun ayrık dilimleri olduğundan `(userID, artistID)` kesişimi matematiksel olarak boş kümedir (`outer_train ∩ outer_test = ∅`). Üç öneri yöntemi birebir bu aynı dış ayrımı kullanır.

### 4.2 İç Eğitim / Doğrulama Ayrımı (K3 — Sızıntısız Hiperparametre Seçimi)

Dış `outer_test` seti **nihai değerlendirmeye kadar kilitli ve dokunulmamış** tutulur; hiçbir parametre seçiminde kullanılmaz.

1. Yalnızca `outer_train` etkileşimleri alınır.
2. Her aktif kullanıcı $u \in U_{\text{active}}$ için `outer_train` etkileşimleri artan `original_artistID` sırasına dizilir ve dış ayrımdan farklı, deterministik kullanıcı-özgü üreteçle karıştırılır:
   $$\text{rng}^{\text{val}}_u = \text{np.random.default\_rng}(\text{seed}^{\text{val}}_u), \qquad \text{seed}^{\text{val}}_u = 10042 + \text{original\_userID}$$
   *(Not: `10042` sabit ofseti, `original_userID`'nin en fazla 2.100 olması nedeniyle tüm dış tohumlar `42 + userID ≤ 2142` ile tamamen ayrışıktır; böylece küresel RNG kullanılmadan iç/dış tohum çakışması engellenir.)*
3. Aynı yuvarlama kuralıyla `n_val(u) = max(1, min(n_train(u) - 1, floor(0.20 * n_train(u) + 0.5)))` ve `n_subtrain(u) = n_train(u) - n_val(u)` ayrımı yapılır (`K1` sayesinde $n_{\text{train}}(u) \ge 4$ olduğundan her kullanıcı için en az `3 subtrain + 1 val` garantidir).
4. **Sözlük İzolasyonu:** Doğrulama sırasında sanatçı sözlüğü yalnızca `subtrain` içindeki sanatçılardan (`I_subtrain`) kurulur; popülerlik, `TruncatedSVD` (`k` adayları) ve arkadaş sosyal skorları **yalnızca `subtrain`** ile hesaplanır ve `val` üzerindeki warm öğelerde `NDCG@10` ile değerlendirilir.
5. **Nihai Yeniden Eğitim (Refit) ve Tek Seferlik Test:** En iyi `k*` (Yöntem 2) ve `alpha*` (Yöntem 3) belirlendikten sonra tüm modeller **tam `outer_train`** (sözlük `I_train`) üzerinde bir kez yeniden eğitilir ve dokunulmamış **`outer_test`** üzerinde **yalnızca bir kez** değerlendirilir.

### 4.3 Item Cold-Start Politikası ve `< 10` Test Öğesi Yönetimi (K2)

Aşama 1'de sanatçıların %60,57'sinin (10.679 sanatçı) yalnızca tek bir dinleyiciye sahip olduğu görülmüştür. %80/%20 ayrımında tek-dinleyicili sanatçıların yaklaşık %20'si (~2.100 sanatçı) yalnızca `outer_test` içinde kalacak ve `I_train` sözlüğünde hiç görünmeyecektir.

- **Birincil Değerlendirme (Warm-Item Protokolü):**
  - Aday sanatçı sözlüğü kesinlikle **yalnızca eğitim verisinden** (`I_train`) oluşturulur (`outer_test` sözlük inşasında kullanılmaz).
  - Test etkileşimleri `is_warm_item = artistID in I_train` bayrağıyla etiketlenir.
  - Birincil `Precision@10`, `Recall@10` ve `NDCG@10` metrikleri her kullanıcının warm test sanatçıları kümesi $T^{\text{warm}}_u = \{i \in \text{Test}_u : i \in I_{\text{train}}\}$ üzerinden hesaplanır.
  - Warm test sanatçısı `0` kalan kullanıcı olursa ($|T^{\text{warm}}_u| = 0$), bu kullanıcı birincil değerlendirme kümesinden ($U_{\text{eval}}$) çıkarılır ve sayısı ile kimlik istatistiği açıkça raporlanır.
- **Cold-Start Şeffaflığı ve İkincil Betimsel Raporlama:**
  - Cold-start test sanatçıları **sessizce atılmaz**: toplam cold-start test etkileşimi sayısı, toplam test içindeki yüzdesi, benzersiz cold-start sanatçı sayısı, etkilenen kullanıcı sayısı ve kullanıcı başına ortalama warm/cold-start test öğesi dağılımı ayrı tabloda raporlanır.
  - Teknik olarak anlamlı olduğu ölçüde, aynı Top-10 öneri listelerinin **cold-start öğelerini içeren orijinal (ham) test seti ($T^{\text{all}}_u$)** üzerindeki sonuçları da ikincil betimsel tablo olarak ayrıca sunulur; birincil warm değerlendirme ile ikincil cold-start raporlaması görsel ve metinsel olarak kesin biçimde ayrıştırılır.
- **Testte 10'dan Az Uygun Sanatçı Kalması ($1 \le |T^{\text{warm}}_u| < 10$):**
  - Bu kullanıcılar değerlendirmeden çıkarılmaz ($|T^{\text{warm}}_u| \ge 1$ olan tüm aktif kullanıcılar $U_{\text{eval}}$ içinde kalır).
  - `Precision@10` paydası sabit `10` olarak tutulur (ulaşılabilir maksimum değer $|T^{\text{warm}}_u|/10$ olduğundan ortalama $|T^{\text{warm}}_u|$ ve ortalama teorik tavan birlikte raporlanır).
  - `Recall@10` paydası $|T^{\text{warm}}_u|$ ve `NDCG@10` `IDCG` paydası $\min(10, |T^{\text{warm}}_u|)$ üzerinden hesaplandığı için her iki metrik de `[0, 1]` aralığında tutarlı ve yansız kalır.

---

## 5. Üç Öneri Yönteminin Kesinleştirilmiş Veri ve Skorlama Planı (K4, K5, C2, C3)

### 5.1 Yöntem 1 — Popularity-Based Recommendation (K4)

- **Eğitim Verisi:** Yalnızca ilgili eğitim bölümü (`subtrain` doğrulamada, tam `outer_train` nihai testte).
- **Birincil Popülerlik Ölçütü:** `unique_listeners_train(i)` = sanatçı $i$'yi eğitim setinde dinleyen benzersiz kullanıcı sayısı.
- **Deterministik Eşitlik Bozma (Tie-Breaking) Sırası:**
  1. Daha yüksek `unique_listeners_train(i)`,
  2. Eşitlikte daha yüksek $\sum_{u \in \text{Train}} \ln(1 + \text{weight}^{\text{train}}_{u,i})$,
  3. Eşitlikte artan `artist_idx` (artan `original_artistID`).
- **Aday Filtreleme:** Her kullanıcı $u$ için kendi eğitimde dinlediği sanatçılar ($\text{Train}_u$) listeden çıkarılır ve kalan en yüksek sıralı 10 sanatçı önerilir.

### 5.2 Yöntem 2 — Matrix Factorization (`TruncatedSVD`)

- **Eğitim Verisi:** Yalnızca ilgili eğitim bölümünden (`subtrain` veya tam `outer_train`) oluşturulan seyrek `CSR` matris $R_{\text{train}} \in \mathbb{R}^{|U_{\text{active}}| \times |I_{\text{train}}|}$, değerler $R_{\text{train}}(u, i) = \ln(1 + \text{weight}^{\text{train}}_{u,i})$.
- **Algoritma ve Sınırlılıkların Açık Beyanı:** `sklearn.decomposition.TruncatedSVD(n_components=k, random_state=42)`.
  - **Önemli Metodolojik Not:** `TruncatedSVD`, özelleşmiş bir örtük geri bildirim (implicit-feedback) öneri algoritması (ör. WRMF/ALS veya BPR) **değildir**. Gözlemlenmemiş tüm etkileşimleri `0` olarak ele alıp kare Frobenius yeniden yapılandırma hatasını minimize eden doğrusal bir düşük-dereceli matris ayrıştırmasıdır. Proje kapsamında basitlik, açıklanabilirlik ve tekrarlanabilirlik amacıyla tercih edilmekte olup bu algoritmik sınır tüm raporlarda açıkça belirtilecektir.
- **Parametre Seçimi (`k`):** Aday ızgara `k ∈ {16, 32, 50, 64, 100}` yalnızca `subtrain` üzerinde eğitilip `val` üzerinde `NDCG@10` ile seçilir (eşitlikte daha küçük `k` tercih edilir — parsimoni kuralı). Seçilen `k*` ile model tam `outer_train` üzerinde bir kez yeniden eğitilir.
- **Tahmin ve Maskeleme:** $\text{MFScore}(u, i) = (P_u \cdot Q_i^T)$ hesaplanır; $i \in \text{Train}_u$ için skor $-\infty$ ile maskelenir; aday kümesi $C_u = I_{\text{train}} \setminus \text{Train}_u$ üzerinde azalan skor ve eşitlikte artan `artist_idx` ile Top-10 seçilir.

### 5.3 Yöntem 3 — Socially Enhanced Matrix Factorization (K5, C2, C3)

- **Tek MF Modeli Kuralı:** Sosyal bilgi `TruncatedSVD` eğitimine dahil edilmez; Yöntem 3 için ayrı bir MF modeli **kesinlikle eğitilmez**. Yöntem 2'de eğitilen aynı modelin $\text{MFScore}(u, i)$ skorları doğrudan kullanılır.
- **Sosyal Tercih Skoru (Yalnızca Eğitim Etkileşimlerinden):**
  Aktif kullanıcılar arasındaki simetrik arkadaşlık grafından satır-normalize komşuluk matrisi $\tilde{A} \in \mathbb{R}^{|U| \times |U|}$ oluşturulur:
  $$\tilde{A}_{u,v} = \begin{cases} \dfrac{1}{|N_{\text{active}}(u)|}, & v \in N_{\text{active}}(u) \text{ ve } |N_{\text{active}}(u)| > 0 \\ 0, & \text{aksi hâlde} \end{cases}$$
  Sosyal tercih skoru yalnızca ilgili eğitim matrisi $R_{\text{train}}$ (`log1p(weight)`) ile hesaplanır:
  $$\text{SocialScore}_{\text{raw}}(u, i) = (\tilde{A} \cdot R_{\text{train}})_{u, i} = \begin{cases} \dfrac{1}{|N_{\text{active}}(u)|} \sum_{v \in N_{\text{active}}(u)} \ln(1 + \text{weight}^{\text{train}}_{v, i}), & |N_{\text{active}}(u)| > 0 \\[8pt] 0, & |N_{\text{active}}(u)| = 0 \end{cases}$$
- **Güvenli Kullanıcı Bazlı Normalizasyon (K5 & C2):**
  Her kullanıcı $u$'nun yalnızca **eğitimde dinlenmemiş aday kümesi** $C_u = I_{\text{train}} \setminus \text{Train}_u$ üzerinde:
  1. **Güvenli MF Min-Max Normalizasyonu (C2):**
     $s_{\min}(u) = \min_{j \in C_u} \text{MFScore}(u, j)$ ve $s_{\max}(u) = \max_{j \in C_u} \text{MFScore}(u, j)$ olmak üzere:
     $$\text{NormalizedMF}(u, i) = \begin{cases} \dfrac{\text{MFScore}(u, i) - s_{\min}(u)}{s_{\max}(u) - s_{\min}(u)}, & \text{eğer } s_{\max}(u) > s_{\min}(u) \\[10pt] 0.5, & \text{eğer } s_{\max}(u) = s_{\min}(u) \quad (\text{sıfıra bölme önlenir}) \end{cases}$$
  2. **Güvenli Sosyal Maksimum Normalizasyonu (K5 & C2 — Sıfır Koruyan):**
     $g_{\max}(u) = \max_{j \in C_u} \text{SocialScore}_{\text{raw}}(u, j)$ olmak üzere:
     $$\text{NormalizedSocial}(u, i) = \begin{cases} \dfrac{\text{SocialScore}_{\text{raw}}(u, i)}{g_{\max}(u)}, & \text{eğer } g_{\max}(u) > 0 \\[10pt] 0.0, & \text{eğer } g_{\max}(u) = 0 \end{cases}$$
- **Nihai Birleştirme Formülü (K5):**
  $$\text{FinalScore}(u, i) = \alpha \cdot \text{NormalizedMF}(u, i) + (1 - \alpha) \cdot \text{NormalizedSocial}(u, i)$$
- **`alpha` Seçimi, Sanity Check ve Fallback Kuralları:**
  - `alpha ∈ {0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0}` ızgarası yalnızca iç **`validation`** seti üzerinde `NDCG@10` metriğine göre değerlendirilir.
  - **`alpha = 0.8`:** Yalnızca başlangıç referans noktasıdır; en iyi değer olarak varsayılmaz. Doğrulama sonuçlarında `alpha = 0.8` ile doğrulama-optimal `alpha*` karşılaştırmalı sunulur.
  - **`alpha = 1.0` Sanity Check:** `FinalScore(u, i) = NormalizedMF(u, i)` olur. `NormalizedMF` tüm $s_{\max} > s_{\min}$ durumlarında kesin artan afin dönüşüm (ve $s_{\max} = s_{\min}$ durumunda sabit `0.5`) olduğundan ve deterministik `artist_idx` eşitlik bozması korunduğundan, `alpha = 1.0` sıralaması **Yöntem 2 (`TruncatedSVD`) sıralamasıyla %100 birebir aynı** olmalıdır (otomatik birim testi ile doğrulanacaktır; kayan nokta yuvarlama farkı oluşmaması için `float64` skorlama ve tolerans kontrolü uygulanır).
  - **`alpha = 0.0` Tanısal Referans:** Yalnızca sosyal tercihlere dayalı (social-only) tanısal taban çizgisidir. Kullanılabilir sosyal sinyali sıfır ($g_{\max}(u) = 0$) olan kullanıcılar için `alpha = 0.0` altında tüm adaylar `0.0` alır (MF'ye gizli geri dönüş yapılmaz; deterministik `artist_idx` ile çözülür ve ayrı grupta raporlanır).
  - **Zarif Geri Dönüş (Graceful Fallback, `alpha > 0`):** Kullanıcının aktif arkadaşı yoksa ($|N_{\text{active}}(u)| = 0$) veya arkadaşlarının eğitim setinde aday sanatçı sinyali yoksa ($g_{\max}(u) = 0$), $\text{NormalizedSocial}(u, i) = 0.0$ olduğundan her $\alpha > 0$ için $\text{FinalScore}(u, i) = \alpha \cdot \text{NormalizedMF}(u, i)$ olur ve sıralama **otomatik olarak Yöntem 2 (`MF`) sıralamasına** geri döner.

---

## 6. Değerlendirme Planı ve Arkadaş Sayısı Alt-Grup Analizi (C3)

### 6.1 Metrikler ve Aday Politikası Uyumu

Her değerlendirme kullanıcısı $u \in U_{\text{eval}}$ için ilk 10 öneri $\text{Top10}_u \subset C_u$ ($C_u = I_{\text{train}} \setminus \text{Train}_u$) ve uygun test kümesi $T_u$ üzerinden ($\text{rel}(i_r) = \mathbb{I}[i_r \in T_u]$):

- **Precision@10:** $\text{Precision@10}(u) = \dfrac{|\text{Top10}_u \cap T_u|}{10}$ *(ilk 10 önerinin isabet oranı)*.
- **Recall@10:** $\text{Recall@10}(u) = \dfrac{|\text{Top10}_u \cap T_u|}{|T_u|}$ *(uygun test sanatçılarının ilk 10'da yakalanma oranı)*.
- **NDCG@10:** $\text{DCG@10}(u) = \sum_{r=1}^{10} \dfrac{\text{rel}(i_r)}{\log_2(r+1)}$, $\text{IDCG@10}(u) = \sum_{r=1}^{\min(10, |T_u|)} \dfrac{1}{\log_2(r+1)}$, $\text{NDCG@10}(u) = \dfrac{\text{DCG@10}(u)}{\text{IDCG@10}(u)}$ *(sıralama duyarlı kalite ölçütü)*.

Tüm küresel sonuçlar $U_{\text{eval}}$ üzerinde **makro-ortalama** (her kullanıcı eşit ağırlıklı) olarak hesaplanır. Birincil tablo $T^{\text{warm}}_u$, ikincil betimsel tablo $T^{\text{all}}_u$ (cold-start dahil) üzerinden sunulur.

### 6.2 Adil Karşılaştırma Kuralları (14 Maddelik Tutarlılık Kontrolüyle Uyumlu)

1. Dış test seti (`outer_test`) nihai değerlendirmeye kadar kesinlikle dokunulmamış tutulur.
2. Popülerlik (Yöntem 1), `TruncatedSVD` (Yöntem 2) ve arkadaş sosyal skorları (Yöntem 3) yalnızca ilgili eğitim bölümünden (`subtrain` veya tam `outer_train`) hesaplanır.
3. `k` ve `alpha` yalnızca `validation` setinde seçilir; ardından nihai model tam `outer_train` üzerinde yeniden eğitilir.
4. Üç yöntem birebir aynı dış ayrımı, aynı $U_{\text{eval}}$ kullanıcılarını ve aynı $C_u = I_{\text{train}} \setminus \text{Train}_u$ aday havuzunu kullanır.
5. Daha önce eğitimde dinlenen sanatçılar ($\text{Train}_u$) üç yöntemde de kesinlikle öneri dışı bırakılır.
6. Eşitlik bozma (tie-breaking) tüm yöntemlerde deterministiktir (son kademe: artan `artist_idx`).
7. Aşama 6'da Yöntem 3 ile Yöntem 2 arasındaki kullanıcı bazlı metrik farkları ($\Delta_u$) üzerinde eşleştirilmiş (paired) bootstrap %95 güven aralığı ve Wilcoxon işaretli sıra testi uygulanacaktır.

### 6.3 Arkadaş Sayısı Alt-Grup Analizi (C3 — Analiz Gereksinimi, Yeni Model Değil)

Satır normalizasyonu ($1 / |N_{\text{active}}(u)|$) sosyal skorun **büyüklük/ölçeğini** farklı arkadaş sayılarına sahip kullanıcılar arasında kontrol altında tutar; ancak **eşit istatistiksel güvenilirlik veya düşük varyans garanti etmez** (ör. 1–3 arkadaşın ortalaması çok daha yüksek örnekleme varyansına sahipken 16+ arkadaşın ortalaması daha kararlı bir topluluk sinyali üretir).

Bu etkiyi yeni bir model veya karmaşık güven ağırlıklandırması eklemeden şeffaf biçimde incelemek için, nihai değerlendirme aşamasında (Aşama 6–7) üç yöntemin `Precision@10`, `Recall@10` ve `NDCG@10` sonuçları şu dört kullanıcı alt-grubu için ayrıca raporlanacaktır:

| Alt-Grup | Tanım | Analiz Amacı |
| :--- | :--- | :--- |
| **1–3 arkadaş** | $1 \le |N_{\text{active}}(u)| \le 3$ ve kullanılabilir sosyal sinyali var ($g_{\max}(u) > 0$) | Düşük dereceli / yüksek varyanslı sosyal sinyalin öneri kalitesine etkisini ölçmek. |
| **4–15 arkadaş** | $4 \le |N_{\text{active}}(u)| \le 15$ ve $g_{\max}(u) > 0$ | Orta düzey sosyal komşuluğun MF üzerindeki katkısını ölçmek. |
| **16 ve üzeri arkadaş** | $|N_{\text{active}}(u)| \ge 16$ ve $g_{\max}(u) > 0$ | Zengin sosyal çevrenin katkı veya aşırı-popülerlik seyreltme etkisini görmek. |
| **Kullanılabilir sosyal sinyali olmayanlar** | $|N_{\text{active}}(u)| = 0$ veya $g_{\max}(u) = 0$ | Fallback davranışını ve bu kullanıcıların genel ortalamaya etkisini şeffafça ayırmak. |

---

## 7. Önerilen Klasör ve Dosya Yapısı (Aşama 2 Uygulaması İçin)

Mevcut depo yapısına tam uyumlu, yalın dosya düzeni *(yalnızca son uygulama onayı verildikten sonra oluşturulacaktır)*:

```text
Socially Enhanced Music Recommendation/
├── data/
│   ├── raw/                             # Orijinal HetRec 2011 dosyaları (DEĞİŞTİRİLMEZ, Git dışı)
│   └── processed/                       # Aşama 2 çıktıları (Git dışı — .gitignore ile korunur)
│       ├── train_interactions.csv       # Dış eğitim etkileşimleri (user_idx, artist_idx, weight, log1p_weight)
│       ├── test_interactions.csv        # Kilitli dış test etkileşimleri (is_warm_item bayrağı dahil)
│       ├── subtrain_interactions.csv    # İç doğrulama alt-eğitim seti (seed_u_val = 10042 + original_userID)
│       ├── val_interactions.csv         # İç doğrulama seti (is_warm_subtrain bayrağı dahil)
│       ├── friends_active.csv           # Aktif kullanıcılar arası simetrik arkadaşlık kenarları
│       └── id_mappings.json             # user_id_to_idx, I_train/I_subtrain eşlemeleri ve ayrım istatistikleri
├── src/
│   └── preprocessing.py                 # [PLANLI — HENÜZ OLUŞTURULMADI] Yükleme, K1, C1 split, K3 val, CSR
├── scripts/
│   └── run_phase02_preprocessing.py     # [PLANLI — HENÜZ OLUŞTURULMADI] Aşama 2 CLI boru hattı
├── reports/
│   ├── phase_01_dataset_inspection/     # Tamamlandı (v1.1)
│   └── phase_02_preprocessing/
│       ├── Phase_02_Technical_Plan.md               # [MEVCUT — Kesinleştirilmiş v2.0]
│       ├── Phase_02_Technical_Plan.docx             # [MEVCUT — Word sürümü]
│       ├── Phase_02_Technical_Plan_Summary.json     # [MEVCUT — Yapılandırılmış özet]
│       └── (Uygulama sonrası: Preprocessing_Report.md / .docx / _Summary.json)
└── tests/
    ├── test_dataset_inspection.py       # Mevcut (8/8 PASSED)
    └── test_preprocessing.py            # [PLANLI — HENÜZ OLUŞTURULMADI] Sızıntı, C1 seed, K2 cold-start, CSR testleri
```

---

## 8. Riskler, Sınırlılıklar ve Çözüm Stratejileri

| # | Risk / Sınırlılık | Akademik / Teknik Etki | Kesinleştirilmiş Çözüm |
| ---: | :--- | :--- | :--- |
| 1 | **Veri Sızıntısı (Data Leakage)** | Test etkileşimlerinin sözlük, popülerlik, SVD, sosyal skor veya `k`/`alpha` seçimine karışması sonuçları geçersiz kılar. | `outer_train ∩ outer_test = ∅` testi, `I_train` ve `I_subtrain` sözlük izolasyonu, iç `subtrain/val` doğrulaması (**K3**) ve test setinin tek seferlik son değerlendirmesi. |
| 2 | **50 Sanatçı Sınırı (Right-Censoring)** | Kullanıcıların %96,67'si en çok dinlediği 50 sanatçı ile kırpılmıştır. | %80/%20 ayrımında 40/10 dengesi korunur; sonuçlar üst-50 profil penceresi sınırında temkinli yorumlanır. |
| 3 | **Uzun Kuyruk & Item Cold-Start** | Tek dinleyicili 10.679 sanatçının (%60,57) ~%20'si yalnızca testte kalır. | **K2:** Birincil warm (`I_train`) değerlendirme + cold-start kayıp raporu + ikincil ham test seti tablosu. |
| 4 | **Sıfır-Aralık (Zero-Range) Normalizasyon ve Zayıf Sosyal Sinyal** | `max == min` durumunda sıfıra bölme hatası; 203 tek arkadaşlı kullanıcıda yüksek varyans veya 0 sosyal sinyal. | **C2:** MF için sabit `0.5` + deterministik tie-break; sosyal için `0.0` + `alpha > 0` için MF fallback. **C3:** Arkadaş derecesi alt-grup raporlaması (`1–3`, `4–15`, `16+`, `sinyalsiz`). |
| 5 | **`TruncatedSVD`'nin Implicit Feedback Sınırlılığı** | `TruncatedSVD` özelleşmiş bir implicit-feedback önerici değildir; gözlemlenmemiş hücreleri 0 kabul edip kare hata minimize eder. | `log1p(weight)` dönüşümüyle ölçek aşırılığı azaltılır, `k` iç doğrulama ile seçilir ve algoritmik sınırlılık raporlarda açıkça beyan edilir. |
| 6 | **Satır Normalizasyonunun Güvenilirlik Sınırı** | $1/|N(u)|$ ölçeği eşitler ancak 1 arkadaşlı ortalama ile 25 arkadaşlı ortalamanın istatistiksel güvenilirliği aynı değildir. | **C3** alt-grup analizi ile bu güvenilirlik farkı deneysel olarak görünür kılınır (model karmaşıklaştırılmaz). |
| 7 | **Üç Yöntemin Adil Karşılaştırılması ve `alpha` Seçimi** | Farklı aday/kullanıcı kümeleri veya keyfi sabit `alpha = 0,8` karşılaştırmayı zayıflatır. | Ortak dış ayrım (**C1**), ortak `U_eval` ve `C_u`, deterministik tie-breaking, `alpha=1,0` sanity check ve iç `val` üzerinden `alpha*` seçimi (**K3, K5**). |

---

## 9. Onay Durumu ve Sonraki Adımlar

- **K1–K5 Tasarım Kararları:** Tamamı onaylanmış ve plana tutarlı biçimde işlenmiştir.
- **C1–C3 Teknik Düzeltmeleri:** Tamamı plana matematiksel ve işlemsel ayrıntılarıyla işlenmiştir.
- **Bekleyen Tek Onay:** Kesinleştirilmiş bu Aşama 2 Teknik Planı (v2.0) üzerinden kullanıcı ve ChatGPT'nin **uygulamaya geçiş (Go / No-Go) onayı**.
- **Onay Sonrası Aşama 2 Uygulama Adımları:**
  1. `src/preprocessing.py` ve `scripts/run_phase02_preprocessing.py` modüllerinin geliştirilmesi (`K1–K5`, `C1–C3` kurallarına birebir sadık kalınarak).
  2. `tests/test_preprocessing.py` ile otomatik sızıntısızlık, `seed_u = 42 + original_userID` tekrarlanabilirliği, `I_train`/`I_subtrain` sözlük izolasyonu, CSR matris ve aktif arkadaşlık simetrisi testlerinin çalıştırılması.
  3. İşlenmiş verilerin yalnızca yerel `data/processed/` dizinine kaydedilmesi ve Aşama 2 uygulama raporlarının (`Preprocessing_Report.md`, `.docx`, `_Summary.json`) üretilerek GitHub ve Google Drive (`.docx`) ile paylaşılması.
