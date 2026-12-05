# Aşama 2 Teknik Planı: Veri Ön İşleme, Eğitim/Test Ayrımı ve Model Veri Hazırlığı

**Proje:** Socially Enhanced Music Recommendation  
**Kurum / Program:** Gazi Üniversitesi — Bilgisayar Mühendisliği Yüksek Lisans Programı  
**Ders:** Sosyal Ağ Analizi ve Güvenliği  
**Aşama:** Faz 2 — Teknik Planlama *(Uygulama Öncesi Onay Dokümanı)*  
**Durum:** Planlandı — Kullanıcı ve ChatGPT Onayı Bekleniyor  
**Tarih:** 2026-12-05 09:36 UTC  
**GitHub Repository:** https://github.com/yilmazyavuzselim/Socially-Enhanced-Music-Recommendation  
**Önceki Aşama Raporu:** [Aşama 1 Veri Seti İnceleme Raporu (v1.1)](../phase_01_dataset_inspection/Dataset_Inspection_Report.md)  
**Kullanılan Antigravity Modeli:** Gemini 4 Neon (Yüksek Akıl Yürütme)  

> **Önemli Kapsam Bildirimi:** Bu belge yalnızca **Aşama 2 teknik tasarım ve uygulama planıdır**. Aşama 2'ye ilişkin ön işleme kodu henüz yazılmamış, veri seti dönüştürülmemiş ve herhangi bir eğitim/test ayrımı veya model eğitimi çalıştırılmamıştır. Uygulamaya yalnızca bu plan kullanıcı ve ChatGPT tarafından incelenip onaylandıktan sonra geçilecektir.

---

## 1. Planın Amacı, Kapsamı ve Aşama 1 Bulgularıyla Bağlantısı

Projemizin temel araştırma sorusu, kullanıcıların müzik dinleme geçmişlerine ek olarak sosyal arkadaşlık ilişkilerini kullanmanın müzik öneri performansını artırıp artırmadığını **Last.fm HetRec 2011** veri seti üzerinde basit, anlaşılabilir, tekrarlanabilir ve adil koşullarda sınamaktır.

Karşılaştırılacak üç öneri yaklaşımı şunlardır:

1. **Yöntem 1 — Popularity-Based Recommendation:** Eğitim verisindeki dinleme geçmişine göre en popüler sanatçıları öneren temel karşılaştırma (baseline) yaklaşımı.
2. **Yöntem 2 — Matrix Factorization (`TruncatedSVD`):** Yalnızca eğitim etkileşim matrisi üzerinde `scikit-learn` `TruncatedSVD` ile gizil kullanıcı–sanatçı temsilleri öğrenen işbirlikçi filtreleme yaklaşımı.
3. **Yöntem 3 — Socially Enhanced Matrix Factorization:** **Yöntem 2'de eğitilmiş aynı `TruncatedSVD` modelinin** ürettiği tahmin skorlarını, kullanıcının doğrudan arkadaşlarının eğitim verisindeki dinleme geçmişinden hesaplanan normalize sosyal tercih skorlarıyla birleştiren hibrit yaklaşım. *(Yöntem 3 için ayrı bir Matrix Factorization modeli kesinlikle eğitilmeyecektir.)*

### Aşama 1'den Devralınan ve Planı Doğrudan Şekillendiren Gerçek Veri Kısıtları

| Aşama 1 Bulgusu | Ölçülen Değer | Aşama 2 Tasarımına Etkisi |
| :--- | ---: | :--- |
| Çekirdek kullanıcı / sanatçı tutarlılığı | 1.892 kullanıcı · 17.632 sanatçı (%100 uyum) | Çekirdek üç dosya arasında ID kaybı olmadan ardışık indeksleme kurulabilir. |
| Dinleme etkileşimi & matris seyrekliği | 92.834 etkileşim · %99,7217 seyreklik | `scipy.sparse.csr_matrix` ile `< 1 MB` bellek kullanımı sağlanır. |
| Ham `weight` dağılımı | Min 1 · Medyan 260 · Maks 352.698 · Çarpıklık 43,27 | `log1p(weight)` dönüşümü `TruncatedSVD` ve `SocialScore` ölçek kararlılığı için kritiktir. |
| 50 sanatçı üst sınırı (right-censoring) | 1.829 kullanıcı (%96,67) tam 50 sanatçı | %80/%20 ayrımında kullanıcıların %96,67'si tam 40 eğitim + 10 test sanatçısı alır. |
| Düşük etkileşimli uç kullanıcılar | 15 kullanıcı `< 5`, 18 kullanıcı `< 10`, 8 kullanıcı `= 1` | 1 sanatçılı 8 kullanıcı bölünemez; açık minimum etkileşim eşiği zorunludur. |
| Tek dinleyicili uzun kuyruk sanatçıları | 10.679 sanatçı (%60,57) yalnızca 1 dinleyici | %80/%20 ayrımda ~%20'si (~2.100 sanatçı) yalnızca testte kalır (item cold-start). |
| Arkadaşlık ağı simetrisi ve kapsama | 12.717 yönsüz bağ (%100 çift yönlü), 0 izole kullanıcı | Tüm aktif kullanıcılar için simetrik komşuluk listesi hazırdır; ancak 203 kullanıcı (%10,73) tek arkadaşlıdır. |
| Dinleme zaman damgasının yokluğu | `user_artists.dat` kümülatif toplam içerir | Kronolojik ayrım yapılamaz; sabit tohumlu (`seed=42`) kullanıcı bazlı ayrım gereklidir. |

---

## 2. Veri Ön İşleme Planı (Bölüm 2.1)

### 2.1 Kullanılacak ve Hariç Tutulacak Dosyalar

| Dosya | Karar | Kullanım Amacı / Hariç Tutma Gerekçesi |
| :--- | :--- | :--- |
| `data/raw/user_artists.dat` | **Kullanılacak** | Kullanıcı–sanatçı dinleme etkileşimlerinin ve `weight` değerlerinin tek kaynağı (92.834 satır, UTF-8). |
| `data/raw/user_friends.dat` | **Kullanılacak** | Yöntem 3 için yönsüz/simetrik arkadaşlık komşuluk haritası (25.434 yönlü satır = 12.717 yönsüz bağ, UTF-8). |
| `data/raw/artists.dat` | **Kullanılacak** | Sanatçı kimlik doğrulaması ve raporlarda sanatçı adlarının okunabilir sunumu (17.632 satır, UTF-8). Model özelliği olarak kullanılmayacaktır. |
| `data/raw/tags.dat` | **Hariç** | Proje kapsamı yalnızca dinleme + arkadaşlık ilişkileridir; içerik/etiket tabanlı modelleme yapılmayacaktır. |
| `data/raw/user_taggedartists.dat` | **Hariç** | Kapsam dışıdır; ayrıca Aşama 1'de katalogda bulunmayan 390 yetim `artistID` ve 5 adet 2002 öncesi yıl anomalisi (`1956, 1957, 1979`) tespit edilmiştir. |
| `data/raw/user_taggedartists-timestamps.dat` | **Hariç** | Etiketleme zaman damgaları dinleme tarihini temsil etmez; 390 yetim `artistID` ve 4 negatif Unix timestamp içerir. |
| `data/raw/readme.txt` | **Hariç** | Yalnızca veri seti dokümantasyonu ve akademik atıf kaynağıdır. |

### 2.2 Güvenli Yükleme ve Eksik/Hatalı Kayıt Politikası

Aşama 1 denetiminde çekirdek dosyalarda eksik veya bozuk etkileşim bulunmamıştır (`user_artists.dat` ve `user_friends.dat`: 0 boş hücre, 0 tekrar, 0 negatif/sıfır ağırlık, 0 öz-döngü). Yine de ön işleme hattı deterministik savunmacı kontroller (defensive assertions) uygulayacaktır:

1. **Ayrıştırma Standardı:** Tüm çekirdek `.dat` dosyaları `sep="\t"`, `encoding="utf-8"`, `quoting=csv.QUOTE_NONE` ve `keep_default_na=False` ile okunacaktır (`artists.dat`'taki 16 çift tırnaklı satırın bozulmaması için).
2. **Etkileşim Doğrulaması:** `weight > 0` tamsayı kontrolü, `(userID, artistID)` benzersizlik kontrolü ve `artists.dat` katalog referans bütünlüğü kontrolü zorunlu olacaktır.
3. **Sosyal Ağ Doğrulaması:** `userID != friendID` (öz-döngü reddi), `(userID, friendID)` tekillik kontrolü ve her `(u, v)` için `(v, u)` simetri doğrulaması yapılacaktır.
4. **Eksik `pictureURL` ve Sanatçı Adı Varyantları:** `artists.dat`'taki 444 boş `pictureURL` (%2,52) öneri algoritmalarında kullanılmadığından satır silinmeyecektir. Büyük/küçük harf duyarsız 12 Unicode/Kiril sanatçı adı varyantı (%0,07) ham `artistID` bazında birleştirilmeden korunacaktır (orijinal ID tutarlılığı ve dış literatürle karşılaştırılabilirlik için).

### 2.3 Kullanıcı ve Sanatçı ID Eşleştirmesi (Contiguous Indexing)

Ham kimlik numaraları ardışık değildir (`userID` 2..2100 aralığında, `artistID` 1..18745 aralığında boşlukludur). Matris eksenlerinde gereksiz boş satır/sütun oluşturmamak için:

- Aktif kullanıcı kümesi $U_{\text{active}}$ artan `userID` sırasıyla `0 .. |U| - 1` indekslerine eşlenecektir (`user_id_to_idx`, `idx_to_user_id`).
- Eğitim setinde en az bir kez görünen sanatçı kataloğu $I_{\text{train}}$ artan `artistID` sırasıyla `0 .. |I_train| - 1` indekslerine eşlenecektir (`artist_id_to_idx`, `idx_to_artist_id`).
- Tüm eşleme sözlükleri `data/processed/id_mappings.json` dosyasında saklanarak üç öneri yaklaşımının birebir aynı matris eksenlerini kullanması garanti altına alınacaktır.

### 2.4 Play Count (`weight`) Dönüşümü: `log1p(weight)` Değerlendirmesi

Aşama 1 bulguları, ham `weight` değerlerinin `1` ile `352.698` arasında 5 mertebeden fazla yayıldığını (`skewness = 43,27`, `excess kurtosis = 2.893,74`) ve `log10(weight)` uygulandığında çarpıklığın `-0,50`'ye, basıklığın `1,34`'e düştüğünü göstermiştir.

- **Önerilen Dönüşüm:** Tüm etkileşim ağırlıkları için doğal logaritma tabanlı **`log1p(weight)`** uygulanacaktır:
  $$w'_{u,i} = \ln(1 + \text{weight}_{u,i})$$
- **Neden `log1p(weight)`?**
  1. **Sıfır Koruma:** Dinlenmeyen hücreler `0` iken $\ln(1 + 0) = 0$ olarak kalır; seyrek matris yapısı bozulmaz.
  2. **Ölçek Kararlılığı (`TruncatedSVD`):** `TruncatedSVD` Frobenius normu (kare hata) minimize eder. Ham ağırlıklarla tek bir kullanıcının 352.698 dinlemesi, yüzlerce normal kullanıcının dinleme sinyalini bastırır; `log1p` bu farkı `~12,77` vs `~5,56` (medyan 260) gibi dengeli bir aralığa çeker.
  3. **Veri Sızıntısı Yokluğu:** `log1p(x)` parametresiz ve noktasal (monoton) bir dönüşümdür; eğitim/test istatistiklerini birbirine karıştırmaz.
  4. **Yöntem 3 Uyumluluğu:** Arkadaşların eğitim dinleme ağırlıkları toplanırken tek bir aşırı dinleyici arkadaşın sosyal skoru domine etmesi önlenir.
- **Not:** Ham `weight` değerleri `train_interactions.csv` içinde ek sütun olarak saklanacak; istenirse Aşama 4'te ham `weight` vs `log1p(weight)` için tek adımlı bir duyarlılık kontrolü yapılabilecektir.

### 2.5 Seyrek Kullanıcı–Sanatçı Matrisi, Bellek ve Hesaplama Maliyeti

- **Veri Yapısı:** `scipy.sparse.csr_matrix` (`shape = (|U|, |I_train|)`, `dtype = np.float32` veya `np.float64`).
- **Bellek Bütçesi:**
  - Eğitim CSR matrisi (~74.000 sıfır-olmayan girdi, `float64`): **< 1 MB RAM**.
  - Tahmin aşamasında tam skor matrisi $\widehat{R} \in \mathbb{R}^{|U| \times |I_{\text{train}}|}$ (`~1.877 × ~15.500`): `float32` ile **~116 MB**, `float64` ile **~233 MB** RAM. İstenirse kullanıcı blokları (batch) hâlinde hesaplanarak tepe bellek **< 30 MB** düzeyinde tutulabilir.
- **Hesaplama Süresi:** `TruncatedSVD` (`k = 16..100`) bu boyuttaki seyrek CSR matriste standart CPU üzerinde **< 2 saniye** sürer. GPU, PyTorch veya karmaşık altyapıya ihtiyaç yoktur.

---

## 3. Eğitim / Test Ayrımı Stratejisi (Bölüm 2.2)

### 3.1 Neden Kullanıcı Bazlı Sabit Tohumlu Ayrım?

`user_artists.dat` dosyasında dinleme tarihleri (timestamp) bulunmadığından kronolojik ayrım mümkün değildir. Bu nedenle her kullanıcının etkileşim kümesi kendi içinde sabit rastgele tohumla (`RANDOM_SEED = 42`) karıştırılarak eğitim ve test kümelerine ayrılacaktır.

### 3.2 %80 Eğitim / %20 Test Ayrımının Veri Setine Göre Eleştirel Değerlendirmesi

Başlangıç yaklaşımı olan **kullanıcı bazında %80 eğitim / %20 test** ayrımı Last.fm HetRec 2011'in yapısıyla büyük ölçüde örtüşmekle birlikte iki kritik kenar durumun açık kurallara bağlanmasını gerektirir:

1. **50 Sanatçılı Kullanıcı Çoğunluğu (%96,67 — 1.829 kullanıcı):**
   - %80 / %20 ayrımı bu kullanıcıların tamamında tam **40 eğitim + 10 test** sanatçısı üretir.
   - Bu yapı `Precision@10`, `Recall@10` ve `NDCG@10` değerlendirmesi için oldukça dengelidir; testte 10 gerçek sanatçı bulunduğundan `Precision@10` ve `Recall@10` için teorik üst sınır tam `1,00` olur.
2. **Düşük Etkileşimli Uç Kullanıcılar (%3,33 — 63 kullanıcı):**
   - `8` kullanıcı yalnızca **1 sanatçıya** sahiptir: Hem eğitim hem test setine etkileşim düşürmek matematiksel olarak imkânsızdır.
   - `15` kullanıcı (`%0,79`) **5'ten az sanatçıya** (`1–4` sanatçı) sahiptir: 2–4 sanatçılı kullanıcılar bölündüğünde eğitimde çok zayıf profil (1–3 sanatçı) ve testte yalnızca 1 sanatçı kalır; bu da `@10` metriklerinde yüksek varyans yaratır.
   - `18` kullanıcı (`%0,95`) **10'dan az sanatçıya** sahiptir (`5–9` sanatçı aralığında yalnızca **3 kullanıcı** bulunmaktadır).

#### Önerilen Minimum Etkileşim Eşiği (Karar Noktası 1)

| Seçenek | Eşik Kuralı | Korunan Kullanıcı | Dışlanan Kullanıcı | Değerlendirme |
| :--- | :--- | ---: | ---: | :--- |
| **Seçenek A (Önerilen)** | `min_interactions >= 5` | **1.877 (%99,21)** | 15 (%0,79) | En az 4 eğitim + 1 test etkileşimi garanti eder; veri kaybı ihmal edilebilir düzeydedir (`< %0,8`). |
| Seçenek B | `min_interactions >= 10` | 1.874 (%99,05) | 18 (%0,95) | En az 8 eğitim + 2 test etkileşimi sağlar; Seçenek A'dan yalnızca 3 kullanıcı daha azdır. |
| Seçenek C | `min_interactions >= 2` | 1.884 (%99,58) | 8 (%0,42) | Yalnızca bölünemeyen tek-sanatçılıları çıkarır; 2–4 sanatçılı 7 kullanıcıda eğitim/test gürültüsü artar. |

- **Deterministik Ayrım Kuralı:** Aktif her kullanıcı $u \in U_{\text{active}}$ için sanatçılar artan `artistID` sırasına dizilir, kullanıcıya özgü deterministik tohum (`seed_u = 42 + userID` veya sabit sıralı tek `np.random.default_rng(42)`) ile karıştırılır ve:
  $$n_{\text{test}}(u) = \max\left(1,\ \text{round}(0.20 \times n_u)\right), \qquad n_{\text{train}}(u) = n_u - n_{\text{test}}(u)$$
  kuralıyla çakışmasız iki kümeye bölünür. (Satır sırası değişse dahi aynı kullanıcı için birebir aynı ayrım elde edilir.)
- **Sosyal Graf Tutarlılığı:** Eşik altında kalan kullanıcılar (Seçenek A'da 15 kullanıcı) çıkarıldıktan sonra `user_friends.dat` yalnızca $U_{\text{active}}$ içindeki kenarlarla (`u ∈ U_active` ve `v ∈ U_active`) sınırlandırılır. Bu filtreleme sonucunda arkadaşı kalmayan (izole) aktif kullanıcı oluşup oluşmadığı Aşama 2 uygulamasında raporlanacak ve oluşursa Yöntem 3'ün fallback kuralıyla sorunsuz yönetilecektir.

### 3.3 Hiperparametre Seçimi İçin İç Doğrulama Ayrımı (Validation Split — Veri Sızıntısını Önleme)

Yöntem 2'deki `n_components` ($k$) ve Yöntem 3'teki `alpha` ($\alpha$) hiperparametrelerinin **test seti üzerinde taranarak seçilmesi** ciddi bir veri sızıntısı (test-set overfitting) oluşturur. Bunu önlemek için:

1. Ana ayrım: `full_data` → **`train` (%80)** ve **`test` (%20)** *(test seti kilitlenir, model/parametre seçimine kesinlikle girmez)*.
2. İç doğrulama ayrımı: Yalnızca `train` seti kendi içinde kullanıcı bazında **`subtrain` (%80)** ve **`val` (%20)** olarak bölünür (`RANDOM_SEED = 42`).
3. Parametre seçimi: `n_components` ($k$) ve `alpha` ($\alpha$) adayları `subtrain` üzerinde eğitilip `val` üzerinde (`NDCG@10` birincil ölçüt) karşılaştırılır.
4. Nihai değerlendirme: Seçilen `k*` ve `alpha*` ile modeller **tam `train`** setinde bir kez eğitilir ve kilitli **`test`** setinde yalnızca bir kez değerlendirilir.

### 3.4 Eğitimde Hiç Görünmeyen Sanatçılar (Item Cold-Start) Nasıl Ele Alınacak? (Karar Noktası 2)

Aşama 1'de **10.679 sanatçının (%60,57)** yalnızca **1 dinleyiciye** sahip olduğu tespit edilmiştir. Kullanıcı bazlı %80/%20 rastgele ayrımda bu sanatçıların yaklaşık %20'si (~2.100 sanatçı) yalnızca test setine düşecek ve eğitim setinde **0 kez** görünecektir.

- **Temel Gerçek:** Eğitim setinde 0 kez görünen bir sanatçı için:
  - Yöntem 1 (Popülerlik) skoru = `0`,
  - Yöntem 2 (`TruncatedSVD`) gizil vektörü = **tanımsız / sıfır vektörü**,
  - Yöntem 3 (Arkadaş dinleme skoru) = `0` *(çünkü tek dinleyicisi kullanıcının kendisidir ve testtedir)*.
  - Dolayısıyla üç yöntemden hiçbiri 0-eğitimli bir cold-start sanatçıyı öğrenebilir biçimde öneremez.

| Yaklaşım | Tanım | Avantaj / Dezavantaj |
| :--- | :--- | :--- |
| **Seçenek A (Önerilen — İki Katmanlı Şeffaf Raporlama)** | **Birincil değerlendirme:** Aday sanatçı havuzu $I_{\text{train}}$ (eğitimde ≥1 etkileşimli sanatçılar) olarak tanımlanır; testte olup $I_{\text{train}}$ dışında kalan cold-start kayıtlar birincil test kümesinden çıkarılır ve kayıp sayısı/oranı açıkça raporlanır. **İkincil (ek) değerlendirme:** Aynı öneri listeleri, soğuk başlangıç sanatçıları çıkarılmadan ham test seti üzerinde de ek tablo olarak raporlanır. | Hem adil öğrenebilirlik karşılaştırması sağlar hem de cold-start tavan etkisini gizlemeden bilimsel şeffaflıkla sunar; veri setinin %60,57'sini ön işlemede zorla silmez. |
| Seçenek B (Alternatif — Ön İşlemede `min_listeners >= 2`) | Bölme öncesi yalnızca ≥2 dinleyicisi olan sanatçılar (6.953 sanatçı) tutulur; tek dinleyicili 10.679 sanatçı tamamen silinir. | Cold-start oranı büyük ölçüde azalır; ancak kullanıcıların 50'lik profilleri ciddi biçimde kısalır ve 2 dinleyicili sanatçılarda her iki etkileşimin de teste düşme olasılığı (%4) hâlâ sıfır değildir. |

*Not:* Seçenek A'da cold-start temizliği sonrası `0` adet warm test sanatçısı kalan kullanıcı olursa (çok düşük olasılık), bu kullanıcı $U_{\text{eval}}$ kümesinden çıkarılır ve sayısı açıkça raporlanır.

### 3.5 Bir Kullanıcı İçin Testte 10'dan Az Uygun Sanatçı Kalması Durumu (`|T_u| < 10`)

İki nedenle bazı kullanıcıların değerlendirilebilir test kümesi büyüklüğü $|T_u| < 10$ olabilir: (i) 50'den az sanatçılı kullanıcılar (`5 ≤ n_u < 50`, ör. 35 sanatçı → 7 test öğesi), (ii) 50 sanatçılı kullanıcılarda 10 test sanatçısından birkaçının tek-dinleyicili cold-start olması (ör. 8 veya 9 warm test öğesi kalması).

**Önerilen Standart RecSys Kuralı:**
1. En az 1 uygun test sanatçısına sahip her kullanıcı (`|T_u| >= 1`) $U_{\text{eval}}$ değerlendirme kümesinde **tutulur** (yalnızca `|T_u| == 10` olanları seçmek seçim yanlılığı oluşturur).
2. Metrik formülleri $|T_u| < 10$ durumunu tutarlı biçimde yönetir:
   - **`Precision@10`:** Payda daima `10`'dur ($\frac{|\text{Top10}_u \cap T_u|}{10}$). $|T_u| < 10$ olan kullanıcılarda ulaşılabilir maksimum değer $|T_u|/10$ olduğundan, raporlarda ortalama $|T_u|$ ve ortalama teorik maksimum `Precision@10` değeri birlikte verilecektir.
   - **`Recall@10`:** Payda $|T_u|$ olduğu için ($\frac{|\text{Top10}_u \cap T_u|}{|T_u|}$) $|T_u| < 10$ durumunda da `[0, 1]` aralığında tam ölçekli çalışır.
   - **`NDCG@10`:** İdeal DCG paydası $\min(10, |T_u|)$ üzerinden hesaplandığı için ($\text{IDCG@10}(u) = \sum_{r=1}^{\min(10, |T_u|)} \frac{1}{\log_2(r+1)}$) $|T_u| < 10$ durumunda da kusursuz sıralama tam `1,00` skor üretir.
3. Aşama 6/7 sonuç analizinde $|T_u| = 10$ ve $|T_u| < 10$ kullanıcı grupları ek alt-grup kırılımı (slice analysis) olarak ayrıca incelenecektir.

### 3.6 Veri Sızıntısı (Data Leakage) Sıfırlama Garantileri

- `train_df` ve `test_df` arasında `(userID, artistID)` kesişimi **kesinlikle boş küme** (`assert len(train_pairs & test_pairs) == 0`).
- `subtrain_df` ve `val_df` kesişimi boş küme ve her ikisi de `train_df`'nin kesin alt kümesi.
- Popülerlik sıralaması (Yöntem 1), `TruncatedSVD` matrisi (Yöntem 2) ve arkadaş dinleme geçmişinden üretilen `SocialScore` (Yöntem 3) **yalnızca eğitim verisinden** (`subtrain` veya `train`) hesaplanır; test etkileşimleri hiçbir hesaplamaya girmez.

---

## 4. Üç Öneri Yönteminin Uygulanması İçin Veri Hazırlığı (Bölüm 2.3)

### 4.1 Yöntem 1 — Popularity-Based Recommendation

- **Gerekli Veri:** Yalnızca `train_df` (`user_idx`, `artist_idx`, `weight`, `log1p_weight`).
- **Popülerlik Ölçütlerinin Değerlendirmesi:**
  1. **Benzersiz Dinleyici Sayısı (`unique_listeners_train`):** Her kullanıcı sanatçıya eşit `1` oy verir. Aşama 1'de gösterildiği üzere tekil uç dinleyicilerin (ör. 352.698 dinleme ile Depeche Mode'u 2. sıraya taşıyan kullanıcı 1642) küresel popülerlik listesini çarpıtmasını engeller.
  2. **Toplam Ham Dinleme (`sum_weight_train`):** Aşırı sağa çarpıklık (`skewness = 43,27`) nedeniyle fanatik dinleyicilere aşırı duyarlıdır; önerilmez.
  3. **Toplam `log1p(weight)` (`sum_log1p_weight_train`):** Dinleyici yaygınlığı ile dinleme yoğunluğunu dengeler; güçlü bir ikincil adaydır.
- **Önerilen Birincil Ölçüt (Karar Noktası 4):** **Eğitim setindeki benzersiz dinleyici sayısı** (`unique_listeners_train`); eşitlik durumunda `sum_log1p_weight_train` ve ardından `artist_idx` artan sırasıyla deterministik tie-breaking. *(İstenirse Aşama 3'te `sum_log1p_weight_train` ile küçük bir tablo karşılaştırması eklenebilir.)*
- **Öneri Üretimi:** Her test kullanıcısı $u$ için küresel popülerlik listesinden kendi eğitim sanatçıları ($\text{Train}_u$) çıkarılır ve kalan en yüksek skorlu 10 sanatçı önerilir.

### 4.2 Yöntem 2 — Matrix Factorization (`TruncatedSVD`)

- **Gerekli Veri:** `train_df` kullanılarak oluşturulmuş seyrek `scipy.sparse.csr_matrix` $R_{\text{train}} \in \mathbb{R}^{|U| \times |I_{\text{train}}|}$, giriş değerleri $R_{\text{train}}(u, i) = \ln(1 + \text{weight}^{\text{train}}_{u,i})$.
- **Model ve Kütüphane:** `sklearn.decomposition.TruncatedSVD(n_components=k, random_state=42)` (`algorithm="randomized"`, `n_iter=7`).
- **Gizil Faktör Sayısı ($k$) Seçimi:** `k ∈ {16, 32, 50, 64, 100}` aday değerleri `subtrain → val` ayrımında denenir; `val` üzerinde en yüksek `NDCG@10` sağlayan `k*` seçilip tam `train_df` üzerinde tek bir nihai model eğitilir.
- **Tahmin Skoru Hesabı:**
  $$P = \text{svd.transform}(R_{\text{train}}) \in \mathbb{R}^{|U| \times k}, \qquad Q^T = \text{svd.components\_} \in \mathbb{R}^{k \times |I_{\text{train}}|}$$
  $$\text{MFScore}(u, i) = \langle P_u, Q_i \rangle = (P Q^T)_{u, i}$$
- **Eğitim Maskelemesi:** Her kullanıcı $u$ için $i \in \text{Train}_u$ konumları $-\infty$ ile maskelenerek yalnızca eğitimde henüz dinlenmemiş sanatçılar arasından Top-10 seçilir.

### 4.3 Yöntem 3 — Socially Enhanced Matrix Factorization

- **Temel Mimari Kural:** Sosyal bilgi `TruncatedSVD` modelinin eğitimine **dahil edilmez** ve üçüncü yöntem için ayrı bir MF modeli **eğitilmez**. Yöntem 2'de eğitilen modelin ürettiği $\text{MFScore}(u, i)$ skorları doğrudan girdi olarak alınır.
- **Gerekli Veriler:**
  1. Yöntem 2'den gelen $\text{MFScore}(u, i)$ skorları,
  2. `user_friends.dat` dosyasından aktif kullanıcılar için türetilen simetrik komşuluk haritası $N(u)$ (seyrek komşuluk matrisi $A \in \{0, 1\}^{|U| \times |U|}$),
  3. **Yalnızca eğitim verisindeki** etkileşim matrisi $R_{\text{train}}$ (`log1p(weight)`).
- **Sosyal Tercih Skoru Formülasyonu (Matris Çarpımıyla Hızlı ve Sızıntısız):**
  Her kullanıcının arkadaş sayısı $|N(u)|$ (1 ile 119 arasında) çok değişken olduğundan, satır-normalize komşuluk matrisi $\tilde{A}_{u,v} = \frac{1}{|N(u)|}$ ($v \in N(u)$ ise) tanımlanarak:
  $$\text{SocialScore}_{\text{raw}}(u, i) = (\tilde{A} \cdot R_{\text{train}})_{u, i} = \frac{1}{|N(u)|} \sum_{v \in N(u)} \ln(1 + \text{weight}^{\text{train}}_{v, i})$$
  - *Avantajları:* (i) Yalnızca eğitim etkileşimlerini (`R_train`) kullanır — test sızıntısı sıfırdır; (ii) $|N(u)|$ ile normalizasyon 119 arkadaşlı kullanıcı ile 1 arkadaşlı kullanıcının ölçek farkını dengeler; (iii) `scipy.sparse` çarpımıyla milisaniyeler içinde hesaplanır.
- **Skor Normalizasyonu (Karar Noktası 5):**
  $\text{MFScore}(u, i)$ pozitif ve negatif değerler alabilen yoğun bir reel sayı dağılımına sahipken, $\text{SocialScore}_{\text{raw}}(u, i) \ge 0$ olup aday sanatçıların çoğunda `0`'dır. Adil doğrusal birleştirme için **kullanıcı bazlı aday kümesi ($C_u = I_{\text{train}} \setminus \text{Train}_u$) üzerinde Min-Max `[0, 1]` normalizasyonu** önerilmektedir:
  $$\widetilde{\text{MF}}(u, i) = \frac{\text{MFScore}(u, i) - \min_{j \in C_u} \text{MFScore}(u, j)}{\max_{j \in C_u} \text{MFScore}(u, j) - \min_{j \in C_u} \text{MFScore}(u, j)}$$
  $$\widetilde{\text{Social}}(u, i) = \begin{cases} \dfrac{\text{SocialScore}_{\text{raw}}(u, i)}{\max_{j \in C_u} \text{SocialScore}_{\text{raw}}(u, j)}, & \text{eğer } \max_{j \in C_u} \text{SocialScore}_{\text{raw}}(u, j) > 0 \\[8pt] 0, & \text{aksi hâlde} \end{cases}$$
  - *Neden Min-Max?* Sıfır sosyal skoru sıfırda korur (`0 → 0`), her iki bileşeni tam olarak `[0, 1]` aralığına getirir ve $\alpha$'nın ağırlık yorumunu sezgisel kılar. *(Z-score normalizasyonunda seyrek sosyal vektörün sıfır değerleri negatif skora kayabilir; yine de gerekirse Aşama 5'te duyarlılık kontrolü yapılabilir.)*
- **Nihai Birleştirme Formülü ve `alpha` Belirleme:**
  $$\text{FinalScore}(u, i) = \alpha \cdot \widetilde{\text{MF}}(u, i) + (1 - \alpha) \cdot \widetilde{\text{Social}}(u, i)$$
  - `alpha = 0.8` yalnızca **başlangıç hipotezi / referans noktası** olarak değerlendirilecek, doğrulanmış veya en iyi değer olarak varsayılmayacaktır.
  - İç doğrulama setinde (`val`) `alpha ∈ {0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0}` ızgarası taranacaktır:
    - `alpha = 1.0` tam olarak Yöntem 2 sonuçlarını yeniden üretmelidir (otomatik doğrulama / sanity check).
    - `alpha = 0.0` yalnızca sosyal tercihlerin tek başına gücünü gösteren referans noktası sağlar.
  - En yüksek doğrulama `NDCG@10` skorunu veren `alpha*` değeri sabitlenerek test setinde nihai karşılaştırma yapılacaktır.
- **Sosyal Sinyal Eksikliği / Geri Dönüş (Fallback) Kuralları:**
  1. **Kullanıcının aktif arkadaşı yoksa ($N(u) = \emptyset$) veya arkadaşlarının eğitim setinde aday sanatçı kaydı yoksa ($\max_{j \in C_u} \text{SocialScore}_{\text{raw}}(u, j) = 0$):** $\widetilde{\text{Social}}(u, i) = 0$ atanır. Her $\alpha > 0$ için $\text{FinalScore}(u, i) = \alpha \cdot \widetilde{\text{MF}}(u, i)$ olacağından sıralama **birebir Yöntem 2 (`TruncatedSVD`) sıralamasına geri döner** (zarif geri dönüş / graceful fallback). *(Yalnızca $\alpha = 0,0$ tanısal referans koşusunda sosyal sinyal tamamen 0 ise eşitlik bozucu olarak eğitim popülerliği veya MF kullanılır.)*
  2. **Tek bir aday sanatçı $i$ için arkadaş dinlemesi yoksa:** $\widetilde{\text{Social}}(u, i) = 0$ olur ve sanatçı yalnızca $\alpha \cdot \widetilde{\text{MF}}(u, i)$ katkısıyla değerlendirilir.

---

## 5. Değerlendirme Planı (Bölüm 2.4)

### 5.1 Değerlendirme Metrikleri

Her değerlendirme kullanıcısı $u \in U_{\text{eval}}$ için üretilen ilk 10 öneri listesi $\text{Top10}_u = (i_1, i_2, \dots, i_{10})$ ve kullanıcının uygun test sanatçıları kümesi $T_u$ üzerinden (ikili ilgililik $\text{rel}(i_r) = \mathbb{I}[i_r \in T_u]$):

1. **Precision@10:** Önerilen ilk 10 sanatçının kaçta kaçının kullanıcının gerçek test kümesinde yer aldığını ölçer (isabet kesinliği):
   $$\text{Precision@10}(u) = \frac{|\text{Top10}_u \cap T_u|}{10}$$
2. **Recall@10:** Kullanıcının test kümesindeki gerçek sanatçıların kaçta kaçının ilk 10 öneri içinde yakalandığını ölçer (kapsama):
   $$\text{Recall@10}(u) = \frac{|\text{Top10}_u \cap T_u|}{|T_u|}$$
3. **NDCG@10 (Normalized Discounted Cumulative Gain @ 10):** Doğru önerilerin yalnızca listede bulunmasını değil, üst sıralarda (1., 2., 3. sıra) yer almasını logaritmik indirimle ödüllendiren sıralama duyarlı ölçüttür:
   $$\text{DCG@10}(u) = \sum_{r=1}^{10} \frac{\text{rel}(i_r)}{\log_2(r + 1)}, \qquad \text{IDCG@10}(u) = \sum_{r=1}^{\min(10, |T_u|)} \frac{1}{\log_2(r + 1)}, \qquad \text{NDCG@10}(u) = \frac{\text{DCG@10}(u)}{\text{IDCG@10}(u)}$$

Tüm nihai skorlar $U_{\text{eval}}$ üzerindeki kullanıcıların **makro-ortalaması** (her kullanıcı eşit ağırlıklı) olarak hesaplanacaktır.

### 5.2 Adil Karşılaştırma Kuralları

1. **Ortak Değerlendirme Kümesi:** Üç yöntem birebir aynı $U_{\text{eval}}$ kullanıcıları üzerinde değerlendirilir.
2. **Ortak Aday Havuzu ve Eğitim Maskelemesi:** Her kullanıcı için aday havuzu $C_u = I_{\text{train}} \setminus \text{Train}_u$ olarak sabitlenir; kullanıcının eğitimde zaten dinlediği sanatçılar üç yöntemde de kesinlikle öneri dışı bırakılır.
3. **Test Verisinin İzolasyonu:** $T_u$ yalnızca metrik hesaplama fonksiyonuna verilir; hiçbir model veya normalizasyon katmanı $T_u$'yu göremez.
4. **Cold-Start Politikası:** Birincil karşılaştırmada $I_{\text{train}}$ içindeki (warm) test sanatçıları değerlendirilir; şeffaflık adına cold-start öğelerinin dahil olduğu ham test seti skorları ek tablo olarak ayrıca sunulur.
5. **Deterministik Eşitlik Bozma:** Skor eşitliği hâlinde artan `artist_idx` (orijinal `artistID`) sırası kullanılır; rastgele kırılım yapılmaz.
6. **İstatistiksel Anlamlılık (Aşama 6 Planı):** Yöntem 3 ile Yöntem 2 arasındaki kullanıcı bazlı metrik farkları ($\Delta_u = m_{\text{SocialMF}}(u) - m_{\text{MF}}(u)$) üzerinde eşleştirilmiş (paired) bootstrap %95 güven aralığı ve Wilcoxon işaretli sıra testi uygulanacaktır. *(Gözlem birimi kullanıcı olduğu için Aşama 1'deki çift-bazlı bağımlılık sorunu oluşmaz.)*

---

## 6. Önerilen Klasör ve Dosya Yapısı (Bölüm 2.5)

Mevcut proje yapısı korunarak yalnızca Aşama 2 uygulaması için eklenecek yalın dosya düzeni aşağıdadır *(onay sonrası oluşturulacaktır)*:

```text
Socially Enhanced Music Recommendation/
├── data/
│   ├── raw/                             # Orijinal HetRec 2011 dosyaları (DEĞİŞTİRİLMEZ, Git dışı)
│   └── processed/                       # Aşama 2 çıktıları (Git dışı — .gitignore ile korunur)
│       ├── train_interactions.csv       # Ana eğitim etkileşimleri (user_idx, artist_idx, weight, log1p_weight)
│       ├── test_interactions.csv        # Kilitli test etkileşimleri (is_warm_item bayrağı dahil)
│       ├── subtrain_interactions.csv    # Hiperparametre doğrulama alt-eğitim seti
│       ├── val_interactions.csv         # Hiperparametre doğrulama seti
│       ├── friends_active.csv           # Aktif kullanıcılar arası simetrik arkadaşlık kenarları
│       └── id_mappings.json             # user_id_to_idx, artist_id_to_idx ve ayrım özeti
├── src/
│   ├── config.py                        # (Mevcut — PHASE02_REPORT_DIR vb. sabitler eklenecek)
│   ├── data_download.py                 # (Mevcut — dokunulmayacak)
│   ├── data_inspection.py               # (Mevcut — dokunulmayacak)
│   ├── tables_export.py                 # (Mevcut — dokunulmayacak)
│   ├── visualization.py                 # (Mevcut — dokunulmayacak)
│   ├── report_generator.py              # (Mevcut — Aşama 1 rapor üreticisi)
│   └── preprocessing.py                 # [YENİ — Aşama 2] Doğrulama, indeksleme, log1p, split, CSR üretici
├── scripts/
│   ├── download_dataset.py              # (Mevcut)
│   ├── run_phase01_inspection.py        # (Mevcut)
│   └── run_phase02_preprocessing.py     # [YENİ — Aşama 2] Ön işleme, ayrım doğrulama ve rapor CLI betiği
├── results/
│   ├── figures/                         # Aşama 2 ayrım & cold-start özet grafikleri eklenecek
│   └── tables/                          # Aşama 2 ayrım özet tabloları (CSV) eklenecek
├── reports/
│   ├── phase_01_dataset_inspection/     # (Tamamlandı — v1.1 revize edildi)
│   └── phase_02_preprocessing/
│       ├── Phase_02_Technical_Plan.md               # [MEVCUT — bu belge]
│       ├── Phase_02_Technical_Plan.docx             # [MEVCUT — Word sürümü]
│       ├── Phase_02_Technical_Plan_Summary.json     # [MEVCUT — yapılandırılmış özet]
│       └── (Onay sonrası: Preprocessing_Report.md / .docx / _Summary.json)
└── tests/
    ├── test_dataset_inspection.py       # (Mevcut — 8/8 PASSED)
    └── test_preprocessing.py            # [YENİ — Aşama 2] Sızıntı, tekrarlanabilirlik, CSR ve split testleri
```

*(Not: Aşama 3–6'da bu yapıya yalnızca `src/models/` veya yalın modüller `src/popularity.py`, `src/matrix_factorization.py`, `src/social_recommender.py`, `src/evaluation.py` eklenecek; gereksiz framework veya karmaşık soyutlamalardan kaçınılacaktır.)*

---

## 7. Riskler, Sınırlılıklar ve Çözüm Önerileri (Bölüm 2.6)

| # | Risk / Sınırlılık | Akademik / Teknik Etki | Önerilen Basit ve Uygulanabilir Çözüm |
| ---: | :--- | :--- | :--- |
| 1 | **Veri Sızıntısı (Data Leakage)** | Test etkileşimlerinin popülerlik, SVD, sosyal skor veya `k`/`alpha` seçimine sızması performansı yapay şişirir ve çalışmayı geçersiz kılar. | (i) `assert train ∩ test == ∅` otomatik testi; (ii) `k` ve `alpha` seçimi için yalnızca `train` içi `subtrain/val` ayrımı; (iii) tüm skorlayıcıların yalnızca eğitim tablosunu girdi alması. |
| 2 | **Kullanıcı Başına 50 Sanatçı Sınırı (Right-Censoring)** | Kullanıcıların %96,67'si en çok dinlediği 50 sanatçıyla kısıtlıdır; daha düşük hacimli uzun kuyruk tercihleri gözlenmez. | %80/%20 ayrımında 40/10 dengesi korunur; sonuçlar *"kullanıcının üst-50 profil penceresi"* kapsamında yorumlanır ve aşırı genellemeden kaçınılır. |
| 3 | **Uzun Kuyruk ve Item Cold-Start** | 10.679 tek dinleyicili sanatçının (%60,57) ~%20'si rastgele ayrımda yalnızca teste düşer; hiçbir model bu öğeleri öğrenemez. | Birincil değerlendirmede `I_train` (warm) aday havuzu kullanılır; cold-start kaybı şeffaf biçimde raporlanır ve ikincil tabloda ham test seti sonuçları da verilir. |
| 4 | **Sosyal Skorun Yetersiz Kaldığı Kullanıcılar** | 203 kullanıcı (%10,73) tek arkadaşlıdır; bazı kullanıcılarda arkadaşların eğitim dinlemeleri aday havuzuyla zayıf veya sıfır örtüşme üretebilir. | Kullanıcı bazlı Min-Max normalizasyon + sıfır sosyal sinyalde otomatik Yöntem 2 (`MF`) sıralamasına geri dönüş (graceful fallback) + Aşama 6'da arkadaş derecesi dilim analizi (`1–3` vs `4–15` vs `≥16`). |
| 5 | **`TruncatedSVD`'nin Implicit Feedback Sınırlılığı** | `TruncatedSVD` gözlemlenmemiş hücreleri (0) kesin negatif gibi görüp kare hata minimize eder; ağırlıklı örtük modellerden (ALS/BPR) farklı olarak güven ağırlığı içermez. | `log1p(weight)` dönüşümüyle ölçek aşırılığı bastırılır, doğrulama setinde uygun `k` seçilir ve bu algoritmik sınır akademik tartışma bölümünde açıkça belgelenir (proje kapsamı korunur). |
| 6 | **`alpha` Değerinin Seçimi** | `alpha = 0,8` değerini deneysel doğrulama olmadan sabitlemek bilimsel gerekçeden yoksundur; test setinde aramak ise veri sızıntısıdır. | İç doğrulama (`val`) setinde `alpha ∈ [0, 1]` ızgara taraması yapılır; `alpha = 0,8` referansı ile doğrulama-optimal `alpha*` karşılaştırmalı sunulur. |
| 7 | **Üç Yöntemin Adil Karşılaştırılması** | Farklı kullanıcı/aday kümeleri, farklı maskeleme veya rastgele eşitlik bozma yöntemler arası kıyaslamayı bozar. | Ortak `U_eval`, ortak `I_train \ Train_u` aday havuzu, ortak `src/evaluation.py` modülü, sabit `RANDOM_SEED = 42` ve deterministik tie-breaking zorunlu tutulur. |

---

## 8. Kullanıcı ve ChatGPT Onayına Sunulan Karar Noktaları

Aşama 2 kodlamasına başlamadan önce aşağıdaki **5 tasarım kararı** için onayınız (veya tercih ettiğiniz alternatif) beklenmektedir:

| # | Karar Konusu | Önerilen Varsayılan | Alternatif(ler) |
| ---: | :--- | :--- | :--- |
| **K1** | Minimum kullanıcı etkileşim eşiği | `min_interactions >= 5` (`1.877` kullanıcı, %99,21) | `>= 10` (`1.874` kullanıcı) veya `>= 2` (`1.884` kullanıcı) |
| **K2** | Item cold-start (0-train sanatçılar) politikası | Birincil değerlendirmede `I_train` (warm) filtresi + ikincil ek tabloda ham test seti | Bölme öncesi `min_listeners >= 2` ile tek-dinleyicili sanatçıları tamamen silme |
| **K3** | Hiperparametre (`k`, `alpha`) doğrulama yöntemi | `train` içi %80/%20 `subtrain/val` ayrımı (`seed=42`, sızıntısız) | Doğrulama ayrımı olmadan sabit parametreler kullanma |
| **K4** | Yöntem 1 birincil popülerlik ölçütü | Eğitim setindeki benzersiz dinleyici sayısı (`unique_listeners_train`) | Eğitim setindeki `sum(log1p(weight))` toplamı |
| **K5** | Yöntem 3 sosyal skor ve normalizasyon | Arkadaşların `train` `log1p(weight)` ortalaması + kullanıcı bazlı aday Min-Max `[0, 1]` | Z-score normalizasyonu veya ağırlıksız arkadaş dinleme oranı |

> **Sonraki Adım:** Bu teknik plan onaylandığında `src/preprocessing.py`, `scripts/run_phase02_preprocessing.py` ve `tests/test_preprocessing.py` dosyaları geliştirilerek Aşama 2 uygulamasına geçilecek; ön işleme çıktıları, ayrım doğrulama testleri ve Aşama 2 uygulama raporları (`Preprocessing_Report.md/.docx/_Summary.json`) üretilecektir.
