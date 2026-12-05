# Aşama 1 Raporu: Last.fm HetRec 2011 Veri Setinin İncelenmesi

**Proje:** Socially Enhanced Music Recommendation  
**Kurum / Program:** Gazi Üniversitesi — Bilgisayar Mühendisliği Yüksek Lisans Programı  
**Ders:** Sosyal Ağ Analizi ve Güvenliği  
**Aşama:** Faz 1 — Veri Setinin İndirilmesi, Yapısal Doğrulama ve Keşifsel Veri Analizi (EDA)  
**Rapor Tarihi:** 2026-12-05 16:29 UTC  
**Sürüm:** v1.1 (Aşama 1 Metodolojik Yorum Revizyonu — Sayısal Bulgular Korunmuştur)  
**GitHub Repository:** https://github.com/yilmazyavuzselim/Socially-Enhanced-Music-Recommendation  
**Kullanılan Antigravity Modeli:** Gemini 4 Neon (Yüksek Akıl Yürütme) (Proje mimarisi kurulumu, veri kalitesi ve kodlama/ayrıştırma kenar durumlarının tespiti, sosyal ağ topolojisi hesaplamaları, istatistiksel yorumlama ve akademik raporlama görevlerinde yüksek doğruluk sağladığı için seçilmiştir.)

> **Kapsam Notu:** Bu aşama yalnızca proje altyapısının kurulması, resmî Last.fm HetRec 2011 veri setinin indirilmesi, veri kalitesi ve sosyal ağ yapısının incelenmesi ile üç öneri yaklaşımı açısından uygunluk değerlendirmesini kapsamaktadır. Öneri modeli eğitimi, eğitim/test ayrımı veya performans değerlendirmesi (Precision@10, Recall@10, NDCG@10) bu aşamada **yapılmamıştır**.

> **Metodolojik Revizyon Notu (v1.1):** ChatGPT teknik incelemesi sonrasında hiçbir sayısal sonuç değiştirilmeden ve yeni hesaplama yapılmadan iki akademik yorum düzeltilmiştir: (1) Sosyal homofili karşılaştırmasındaki Mann–Whitney U p-değerinin çiftler arası kullanıcı bağımlılığı nedeniyle bağımsız gözlem varsayımını ihlal edebileceği açıkça belirtilmiş ve bulgular betimsel olarak konumlandırılmıştır; (2) sosyal ağ topolojisinin rastgele ağ karşılaştırması olmadan kesin olarak küçük dünya özelliği gösterdiği varsayımı kaldırılarak *"küçük dünya özelliği açısından incelenmeye değer ağ yapısı"* biçiminde temkinli ifade edilmiştir.

## 1. Yönetici Özeti ve Temel Bulgular

Bu çalışmanın temel amacı, kullanıcıların müzik dinleme geçmişlerine ek olarak sosyal arkadaşlık ilişkilerinin müzik öneri sistemlerinin performansını artırıp artırmadığını bilimsel ve tekrarlanabilir biçimde araştırmaktır. İlk aşamada GroupLens tarafından yayımlanan resmî **Last.fm HetRec 2011 (`hetrec2011-lastfm-2k`)** veri seti hiçbir orijinal dosya değiştirilmeden `data/raw/` klasörüne indirilmiş ve tüm tablolar uçtan uca denetlenmiştir.

| Temel Gösterge | Ölçülen Değer | Akademik / Teknik Yorum |
| :--- | ---: | :--- |
| **Toplam Kullanıcı Sayısı** | **1.892** | Tüm veri dosyalarında %100 birebir aynı kullanıcı kümesi |
| **Toplam Sanatçı Sayısı (`artists.dat`)** | **17.632** | `user_artists.dat` ile %100 birebir eşleşmektedir |
| **Toplam Dinleme Etkileşimi** | **92.834** | Benzersiz `(userID, artistID)` çifti; tekrarlanan çift = 0 |
| **Toplam Dinleme Hacmi (`weight` toplamı)** | **69.183.975** | Aşırı sağa çarpık (çarpıklık = 43,27) |
| **Kullanıcı–Sanatçı Matris Seyrekliği** | **%99,7217** | Yoğunluk = %0,2783 (`1.892 × 17.632` matris) |
| **Toplam Arkadaşlık İlişkisi (Yönsüz Çift)** | **12.717** | `25.434` yönlü satır; **%100 çift yönlü (simetrik)** |
| **Kullanıcı Başına Ort. Benzersiz Sanatçı** | **49,0666** | Medyan = 50,0; kullanıcıların **%96,67**'si tam 50 sanatçıya sahip |
| **Kullanıcı Başına Ort. Toplam Dinleme** | **36.566,58** | Medyan = 21.573; maks = 480.039 |
| **Kullanıcı Başına Ort. Arkadaş Sayısı** | **13,4429** | Medyan = 6,0; min = 1 (izole kullanıcı = 0), maks = 119 |
| **Sosyal Homofili Artışı (Betimsel Lift)** | **4,33×** | Betimsel bulgu: arkadaşlar ortalama 4,33× daha yüksek Jaccard benzerliğine sahip *(çiftler bağımlı olduğundan standart p-değeri kesin kanıt değildir)* |

## 2. Kullanılan Antigravity Modeli ve Ajan Stratejisi

- **Birincil Geliştirme ve Analiz Modeli:** `Gemini 4 Neon (Yüksek Akıl Yürütme)`
- **Seçim Gerekçesi:** Proje mimarisi kurulumu, veri kalitesi ve kodlama/ayrıştırma kenar durumlarının tespiti, sosyal ağ topolojisi hesaplamaları, istatistiksel yorumlama ve akademik raporlama görevlerinde yüksek doğruluk sağladığı için seçilmiştir.
- **Ajan Mimarisi:** Aşama 1'de kod geliştirme, veri analizi, görsel denetim ve raporlama birincil mühendislik ajanı ile yürütülmüş; gereksiz çoklu ajan maliyeti oluşturulmadan bağımsız pytest doğrulama paketi ile kalite güvencesi (QA) sağlanmıştır.

## 3. Veri Seti Kaynağı ve Dosya Envanteri

Veri seti resmî GroupLens dağıtım kaynağından (`https://files.grouplens.org/datasets/hetrec2011/hetrec2011-lastfm-2k.zip`, referans sayfa: `https://grouplens.org/datasets/hetrec-2011/`) indirilmiş ve orijinal hâliyle `data/raw/` dizininde saklanmıştır. `.gitignore` yapılandırması sayesinde ham veri dosyaları GitHub deposuna yüklenmemektedir.

| Dosya Adı | Boyut (KB) | Algılanan Kodlama | Ayırıcı | Sütunlar | Veri Satırı | Bozuk Satır | SHA-256 (İlk 12 Karakter) |
| :--- | ---: | :--- | :--- | :--- | ---: | ---: | :--- |
| `artists.dat` | 1.880,74 | UTF-8 | TAB (\t) | `id`, `name`, `url`, `pictureURL` | 17.632 | 0 | `c173881362c6` |
| `user_artists.dat` | 1.266,07 | UTF-8 | TAB (\t) | `userID`, `artistID`, `weight` | 92.834 | 0 | `001400dc3c7d` |
| `user_friends.dat` | 245,67 | UTF-8 | TAB (\t) | `userID`, `friendID` | 25.434 | 0 | `9a3a8f7fa5f5` |
| `tags.dat` | 228,97 | ISO-8859-1 (Latin-1) | TAB (\t) | `tagID`, `tagValue` | 11.946 | 0 | `e95175f259be` |
| `user_taggedartists.dat` | 4.264,35 | UTF-8 | TAB (\t) | `userID`, `artistID`, `tagID`, `day`, `month`, `year` | 186.479 | 0 | `d31fe938fcfe` |
| `user_taggedartists-timestamps.dat` | 5.126,87 | UTF-8 | TAB (\t) | `userID`, `artistID`, `tagID`, `timestamp` | 186.479 | 0 | `ec753318e453` |
| `readme.txt` | 4,52 | ISO-8859-1 (Latin-1) | Plain text | Düz metin | 164 | 0 | `6fe5d1e6f67b` |

### Dosya İçerik Açıklamaları

- **`artists.dat`:** Kullanıcılar tarafından dinlenen veya etiketlenen müzik sanatçılarının kimlik (id), ad (name), Last.fm profil URL'si ve görsel URL bilgilerini içerir. *(Örnek ilk satır: `1	MALICE MIZER	http://www.last.fm/music/MALICE+MIZER	http://userserve-ak.last.fm/serve/252/10808.jpg`)*
- **`user_artists.dat`:** Kullanıcıların dinlediği sanatçıları ve her (userID, artistID) çifti için toplam dinleme sayısını (weight / listeningCount) içerir. *(Örnek ilk satır: `2	51	13883`)*
- **`user_friends.dat`:** Last.fm sosyal ağındaki kullanıcılar arasındaki arkadaşlık ilişkilerini (userID, friendID) çiftleri hâlinde içerir. *(Örnek ilk satır: `2	275`)*
- **`tags.dat`:** Veri setindeki tüm kullanıcı etiketlerinin (tag) benzersiz kimlik (tagID) ve metin karşılıklarını (tagValue) içerir. ISO-8859-1 (Latin-1) kodlamalıdır. *(Örnek ilk satır: `1	metal`)*
- **`user_taggedartists.dat`:** Kullanıcıların sanatçılara atadığı etiketleri gün, ay ve yıl tarih bileşenleriyle birlikte içerir. *(Örnek ilk satır: `2	52	13	1	4	2009`)*
- **`user_taggedartists-timestamps.dat`:** Kullanıcıların sanatçılara atadığı etiketleri Unix milisaniye zaman damgası (timestamp) biçiminde içerir. *(Örnek ilk satır: `2	52	13	1238536800000`)*
- **`readme.txt`:** HetRec 2011 Last.fm veri setinin sürüm, lisans, dosya şeması, özet istatistikler ve akademik atıf bilgilerini içeren resmî açıklama dosyasıdır (ISO-8859-1 / Latin-1 kodlamalı). *(Örnek ilk satır: `hetrec2011-lastfm-2k`)*

**Önemli Kodlama ve Ayrıştırma Bulguları:**
1. `tags.dat` ve `readme.txt` dosyaları geçerli UTF-8 değildir (`0xe1` baytında UTF-8 çözme hatası vermektedir); her iki dosya **ISO-8859-1 (Latin-1)** kodlamasıyla kayıpsız okunmuştur.
2. `artists.dat` dosyasında çift tırnak (`"`) içeren **16** satır bulunmaktadır. Satır birleştirme/bozulma riskini ortadan kaldırmak için tüm `.dat` dosyaları `quoting=csv.QUOTE_NONE` ile okunmuştur.
3. `tags.dat` dosyasında `tagID = 10386` için literal metin değeri **`"none"`** olan geçerli bir etiket bulunmaktadır. Varsayılan `pandas.read_csv(..., keep_default_na=True)` kullanımı bu etiketi hatalı biçimde eksik değer (`NaN`) olarak işaretlemektedir; bu nedenle denetimde `keep_default_na=False` uygulanarak gerçek boş hücreler ile literal etiket metinleri ayrıştırılmıştır.

## 4. Temel İstatistikler ve Dağılım Özeti

Aşağıdaki tablo, veri setindeki tüm çekirdek sayısal dağılımların konum (ortalama, medyan, çeyrekler), yayılım (standart sapma, IQR) ve şekil (çarpıklık, aşırı basıklık, geometrik ortalama) ölçümlerini bir arada sunmaktadır. Ayrıntılı CSV çıktısı [03_distribution_statistics.csv](../../results/tables/03_distribution_statistics.csv) dosyasında yer almaktadır.

| Dağılım | N | Ortalama | Std. Sapma | Min | Q25 | Medyan | Q75 | P90 | P95 | P99 | Maks | Çarpıklık | Aşırı Basıklık |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Play Count (`weight`) | 92.834 | 745,24 | 3.751,32 | 1,0 | 107,0 | 260,0 | 614,0 | 1.387,0 | 2.328,0 | 7.228,0 | 352.698,0 | 43,27 | 2.893,74 |
| `log10(weight)` | 92.834 | 2,37 | 0,66 | 0,00 | 2,03 | 2,41 | 2,79 | 3,14 | 3,37 | 3,86 | 5,55 | -0,50 | 1,34 |
| Kullanıcı / Benzersiz Sanatçı | 1.892 | 49,07 | 5,85 | 1,0 | 50,0 | 50,0 | 50,0 | 50,0 | 50,0 | 50,0 | 50,0 | -6,81 | 46,81 |
| Kullanıcı / Toplam Dinleme | 1.892 | 36.566,58 | 48.744,55 | 3,0 | 9.742,2 | 21.573,0 | 42.963,8 | 81.203,7 | 124.724,6 | 248.939,2 | 480.039,0 | 3,63 | 18,68 |
| Sanatçı / Benzersiz Dinleyici | 17.632 | 5,27 | 20,62 | 1,0 | 1,0 | 1,0 | 3,0 | 8,0 | 18,0 | 81,0 | 611,0 | 12,78 | 226,00 |
| Sanatçı / Toplam Dinleme | 17.632 | 3.923,77 | 34.099,34 | 1,0 | 113,0 | 350,0 | 1.234,2 | 4.645,4 | 10.693,4 | 60.096,0 | 2.393.140,0 | 34,89 | 1.800,57 |
| Kullanıcı / Arkadaş Sayısı | 1.892 | 13,44 | 17,31 | 1,0 | 3,0 | 6,0 | 17,0 | 36,0 | 52,0 | 80,1 | 119,0 | 2,32 | 5,84 |

## 5. Dinleme Sayısı (Play Count / `weight`) Dağılımı ve Aykırı Değerler

Toplam **92.834** kullanıcı–sanatçı etkileşimindeki dinleme sayıları (`weight`) `1` ile `352.698` arasında 5 mertebeden fazla değişim göstermektedir. Ortalama dinleme sayısı **745,24** iken medyan yalnızca **260**'dır (geometrik ortalama = 237,13). Bu büyük fark, dağılımın aşırı sağa çarpık (`skewness = 43,27`) ve son derece sivri/ağır kuyruklu (`excess kurtosis = 2.893,74`) olduğunu göstermektedir.

- **IQR Üst Sınırı (`Q75 + 1,5 × IQR`):** `1.374,5` — bu sınırın üzerinde **9.404** kayıt (**%10,13**) bulunmaktadır.
- **Eşik Yoğunlukları:** `weight = 1` olan 636 (%0,69), `weight > 1.000` olan 14.060 (%15,15), `weight > 10.000` olan 630 (%0,68) ve `weight > 100.000` olan **25** uç etkileşim mevcuttur.
- **Logaritmik Dönüşüm Etkisi:** `log10(weight)` uygulandığında ortalama `2,375`, medyan `2,415`, standart sapma `0,665` olurken çarpıklık **`43,27` → `-0,50`** ve aşırı basıklık **`2.893,74` → `1,34`** düzeyine inerek simetrik ve dengeli bir dağılıma yaklaşmaktadır.

### En Yüksek 10 Tekil Etkileşim Kaydı

| Sıra | `userID` | `artistID` | Sanatçı Adı | Dinleme Sayısı (`weight`) |
| ---: | ---: | ---: | :--- | ---: |
| 1 | 1642 | 72 | Depeche Mode | 352.698 |
| 2 | 2071 | 792 | Thalía | 324.663 |
| 3 | 1094 | 511 | U2 | 320.725 |
| 4 | 1905 | 203 | Blur | 257.978 |
| 5 | 1664 | 498 | Paramore | 227.829 |
| 6 | 1146 | 378 | Evanescence | 203.165 |
| 7 | 514 | 292 | Christina Aguilera | 176.133 |
| 8 | 1983 | 701 | Shakira | 172.496 |
| 9 | 757 | 701 | Shakira | 169.596 |
| 10 | 1086 | 679 | Glee Cast | 165.902 |

![Şekil 1: Dinleme Sayısı Dağılımı ve Ağır Kuyruk Analizi](../../results/figures/01_play_count_distribution.png)

*Şekil 1: `log10(weight)` olasılık yoğunluğu dağılımı (sol) ve log-log eksende tamamlayıcı kümülatif dağılım CCDF eğrisi (sağ).*

## 6. Kullanıcı Dinleme Aktivitesi ve Sanatçı Popülerliği (Uzun Kuyruk)

### 6.1 Kullanıcı Profil Uzunluğu ve 50 Sanatçı Üst Sınırı

Veri setindeki en kritik yapısal bulgulardan biri, **1.892 kullanıcının 1.829** tanesinin (**%96,67**) **tam olarak 50 sanatçı** dinleme kaydına sahip olmasıdır. Hiçbir kullanıcı 50'den fazla sanatçıya sahip değildir (`max = 50`). Bunun nedeni HetRec 2011 veri setinin Last.fm API üzerinden her kullanıcının *en çok dinlediği ilk 50 sanatçı* listesi çekilerek oluşturulmuş olmasıdır.

- 50'den az sanatçıya sahip yalnızca **63** kullanıcı (%3,33) mevcuttur.
- 20'den az sanatçıya sahip **32**, 10'dan az sanatçıya sahip **18**, 5'ten az sanatçıya sahip **15** ve yalnızca **1** sanatçıya sahip **8** kullanıcı vardır.
- Kullanıcı başına toplam dinleme hacmi ise oldukça heterojendir: minimum 3, medyan 21.573, ortalama 36.566,6 ve maksimum 480.039 dinleme.

![Şekil 2: Kullanıcı Aktivitesi ve Profil Uzunluğu](../../results/figures/02_user_activity_distribution.png)

*Şekil 2: Kullanıcı başına benzersiz sanatçı sayısı dağılımı (sol) ve toplam dinleme hacmi log10 dağılımı (sağ).*

### 6.2 Sanatçı Popülerliği, Uzun Kuyruk ve Pareto Yoğunlaşması

17.632 sanatçının popülerlik dağılımı çok belirgin bir uzun kuyruk (long-tail) yapısına sahiptir: **10.679 sanatçı (%60,57) yalnızca 1 kullanıcı**, **14.804 sanatçı (%83,96) ise 5'ten az kullanıcı** tarafından dinlenmiştir. Buna karşılık en az 10 dinleyiciye sahip 1.530, en az 50 dinleyiciye sahip 323 ve en az 100 dinleyiciye sahip yalnızca 126 sanatçı bulunmaktadır.

- **Gini Katsayısı:** Dinleyici sayısı dağılımında **0,7301**, toplam dinleme hacminde **0,8927**.
- **Pareto Yoğunlaşması (Etkileşim Payı):** İlk %1 sanatçı **%31,64**, ilk %5 sanatçı **%58,89**, ilk %10 sanatçı **%70,05**, ilk %20 sanatçı **%79,94** etkileşim payına sahiptir.
- **Pareto Yoğunlaşması (Toplam Dinleme Hacmi Payı):** İlk %1 sanatçı **%52,03**, ilk %10 sanatçı **%84,96**, ilk %20 sanatçı **%92,19** toplam dinleme payına sahiptir.

![Şekil 3: Sanatçı Popülerliği Uzun Kuyruk ve Pareto Eğrileri](../../results/figures/03_artist_popularity_long_tail.png)

*Şekil 3: Sanatçı dinleyici sayısı sıra–frekans eğrisi (sol) ve etkileşim/toplam dinleme Pareto yoğunlaşma eğrileri (sağ).*

### 6.3 Popülerlik Tanımının Etkisi: İlk 10 Sanatçı Karşılaştırması

En popüler 10 sanatçı **benzersiz dinleyici sayısı** ve **toplam dinleme hacmi (`weight` toplamı)** ölçütlerine göre ayrı ayrı sıralandığında 10 sanatçıdan **8** tanesi ortaktır; ancak sıralama belirgin biçimde değişmektedir. Örneğin **Lady Gaga** 611 dinleyiciyle (%32,29) en yaygın dinlenen sanatçı iken, **Britney Spears** (2,39M dinleme) ve yalnızca 282 dinleyicisi olmasına karşın tek bir kullanıcının 352.698 dinleme ürettiği **Depeche Mode** (1,30M dinleme) toplam dinleme hacminde ilk iki sıraya çıkmaktadır. Bu bulgu, Yöntem 1 (Popularity-Based Baseline) tasarımında popülerlik ölçütünün (`dinleyici sayısı` vs `toplam weight` vs `log1p(weight)`) açıkça tanımlanmasının kritik olduğunu kanıtlamaktadır.

| Sıra | Dinleyici Sayısına Göre İlk 10 | Dinleyici (Oran) | Toplam Dinleme Sayısına Göre İlk 10 | Toplam Dinleme (Dinleyici) |
| ---: | :--- | ---: | :--- | ---: |
| 1 | Lady Gaga | 611 (%32,3) | Britney Spears | 2.393.140 (522) |
| 2 | Britney Spears | 522 (%27,6) | Depeche Mode | 1.301.308 (282) |
| 3 | Rihanna | 484 (%25,6) | Lady Gaga | 1.291.387 (611) |
| 4 | The Beatles | 480 (%25,4) | Christina Aguilera | 1.058.405 (407) |
| 5 | Katy Perry | 473 (%25,0) | Paramore | 963.449 (399) |
| 6 | Madonna | 429 (%22,7) | Madonna | 921.198 (429) |
| 7 | Avril Lavigne | 417 (%22,0) | Rihanna | 905.423 (484) |
| 8 | Christina Aguilera | 407 (%21,5) | Shakira | 688.529 (319) |
| 9 | Muse | 400 (%21,1) | The Beatles | 662.116 (480) |
| 10 | Paramore | 399 (%21,1) | Katy Perry | 532.545 (473) |

![Şekil 4: Popülerlik Tanımına Göre İlk 15 Sanatçı Karşılaştırması](../../results/figures/04_top15_artists_comparison.png)

*Şekil 4: Benzersiz dinleyici sayısı (sol) ve toplam dinleme hacmine (sağ) göre ilk 15 sanatçı. Turuncu çubuklar yoğun tekil dinleyici etkisiyle toplam dinleme listesine giren sanatçıları gösterir.*

## 7. Sosyal Ağ (Arkadaşlık İlişkileri) Yapısı ve Topoloji Analizi

Sosyal ağ dosyası (`user_friends.dat`), **yönlü / çift yönlü olma** durumu ve graf topolojisi açısından ayrıntılı olarak incelenmiştir:

1. **Kesin Çift Yönlülük (Simetri) Doğrulaması:** Dosyada toplam **25.434** `(userID, friendID)` satırı bulunmaktadır. Her `(u, v)` kaydının ters yönlü `(v, u)` karşılığı mevcuttur (`asymmetric_directed_edges = 0`, `self_loops = 0`, **`reciprocity = 1,0000`**). Dolayısıyla arkadaşlık ilişkileri **tamamen çift yönlü (yönsüz)** bir graf oluşturur ve benzersiz yönsüz kenar sayısı tam olarak **12.717** (`25.434 / 2`) olarak doğrulanmıştır.
2. **Tam Sosyal Kapsama:** Dinleme geçmişi bulunan 1.892 kullanıcının tamamının en az 1 arkadaşı vardır (`0 arkadaşlı / izole kullanıcı = 0`). Kullanıcı başına arkadaş sayısı ortalama **13,4429**, medyan **6,0**, standart sapma **17,31**, minimum **1** ve maksimum **119**'dur.
3. **Bağlı Bileşenler ve Küçük Dünya Özelliği Açısından Yapısal Gözlemler:** Sosyal graf **20** bağlı bileşenden oluşmaktadır. En büyük bağlı bileşen (giant component) **1.843** kullanıcıyı (**%97,41**) kapsamaktadır; kalan 19 küçük bileşende toplam 49 kullanıcı (boyutlar: `[7, 4, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2]`) bulunmaktadır. Dev bileşende ortalama en kısa yol uzunluğu **3,5186**, çap (diameter) **9**, ortalama yerel kümelenme katsayısı **0,1865**, küresel geçişkenlik **0,1338** ve toplam üçgen sayısı **19.690** olarak hesaplanmıştır. Görece kısa ortalama yol uzunluğu (`3,5186`) ve gözlenen kümelenme düzeyi (`0,1865`), bu ağı **küçük dünya özelliği açısından incelenmeye değer bir ağ yapısı** olarak öne çıkarmaktadır; ancak bu iki ölçüm tek başına küçük dünya özelliğini kanıtlamaz. Küçük dünya özelliğinin istatistiksel olarak doğrulanabilmesi için aynı düğüm ve kenar sayısına (veya aynı derece dağılımına) sahip rastgele ağ referans modelleriyle (ör. Erdős–Rényi veya konfigürasyon modeli) karşılaştırma yapılması gereklidir; bu aşamada ek rastgele ağ benzetimi yapılmamıştır.
4. **Derece Assortativitesi:** `r = +0,1114` değeri, insan sosyal ağlarına özgü biçimde yüksek dereceli kullanıcıların yine görece yüksek dereceli kullanıcılarla arkadaş olma eğilimi gösterdiğini doğrulamaktadır.

![Şekil 5: Sosyal Ağ Derece Dağılımı ve Topoloji Özeti](../../results/figures/05_social_network_degree_distribution.png)

*Şekil 5: Kullanıcı başına arkadaş sayısı histogramı ve topoloji özeti (sol) ile log-log derece CCDF eğrisi (sağ).*

## 8. Veri Kalitesi Denetimi: Eksikler, Tekrarlar ve ID Tutarlılığı

### 8.1 Eksik ve Tekrarlanan Kayıtlar Denetimi

| Tablo | Satır Sayısı | Gerçek Boş Hücre | Eksik Sütun Detayı | Tam Satır Tekrarı | Anahtar Tekrarı / Anomaliler |
| :--- | ---: | ---: | :--- | ---: | :--- |
| `artists.dat` | 17.632 | 444 | `pictureURL`: 444 (%2,52) | 0 | `id` tekrarı = 0; büyük/küçük harf duyarsız ad tekrarı = 12 (Unicode/Kiril varyantları) |
| `user_artists.dat` | 92.834 | 0 | Yok | 0 | `(userID, artistID)` tekrarı = 0; `weight ≤ 0` = 0 |
| `user_friends.dat` | 25.434 | 0 | Yok | 0 | `(userID, friendID)` tekrarı = 0; öz-döngü = 0 |
| `tags.dat` | 11.946 | 0 | Yok *(1 literal `"none"` etiketi)* | 0 | `tagID` ve `tagValue` tekrarı = 0 |
| `user_taggedartists.dat` | 186.479 | 0 | Yok | 0 | `(u,a,t)` tekrarı = 0; **5 adet 2002 öncesi yıl anomalisi** (`1956, 1957, 1979`) |
| `user_taggedartists-timestamps.dat` | 186.479 | 0 | Yok | 0 | 4 adet negatif Unix timestamp; `user_taggedartists.dat` ile satır-satır eşleşir |

**Detay Notu (Sanatçı Adı Varyantları):** `artists.dat` tablosunda tüm 17.632 `id`, tam `name` ve `url` değeri benzersizdir. Ancak büyük/küçük harf duyarsız kontrolde 11 sanatçı grubuna ait 12 fazla kayıt tespit edilmiştir (ör. `Michel Teló` [7091] vs `MICHEL TELÓ` [12654], `Слот` [4502] vs `СЛОТ` [4914]). Bu durum Last.fm'in 2011 dönemindeki ASCII-dışı URL harf duyarlılığından kaynaklanmaktadır; toplam sanatçı havuzunun %0,07'sini oluşturduğundan temel ID eşlemesi korunmalıdır.

### 8.2 Dosyalar Arası Kullanıcı, Sanatçı ve Etiket ID Tutarlılığı

| Varlık Türü | Dosya | Benzersiz ID | Referans Katalogda Eksik ID | Tutarlılık Sonucu |
| :--- | :--- | ---: | ---: | :--- |
| `userID` | `user_artists.dat` | 1.892 | 0 | Referans kullanıcı kümesi |
| `userID` | `user_friends.dat` (`userID` & `friendID`) | 1.892 | 0 | **%100 tutarlı** (`user_artists` ile özdeş) |
| `userID` | `user_taggedartists*.dat` | 1.892 | 0 | **%100 tutarlı** (`user_artists` ile özdeş) |
| `artistID` | `artists.dat` | 17.632 | 0 | Referans sanatçı kataloğu |
| `artistID` | `user_artists.dat` | 17.632 | 0 | **%100 tutarlı** (`artists.dat` ile birebir özdeş) |
| `artistID` | `user_taggedartists*.dat` | 12.523 | **390** | **Tutarsızlık:** 390 etiketli sanatçı `artists.dat` ve `user_artists.dat` içinde yok |
| `tagID` | `tags.dat` / `user_taggedartists*.dat` | 11.946 / 9.749 | 0 | Kullanılan tüm etiketler katalogda mevcut (2.197 etiket hiç kullanılmamış) |

**Tutarlılık Değerlendirmesi:** Projemizin üç öneri yaklaşımında kullanacağı çekirdek dosyalar (`artists.dat`, `user_artists.dat`, `user_friends.dat`) arasında **sıfır tutarsızlık (%100 birebir kullanıcı ve sanatçı eşleşmesi)** bulunmaktadır. Etiketleme dosyalarındaki **390 yetim `artistID`** (ör. `14, 29, 33, 35, 1903, ...`) ve 5 adet 2002 öncesi tarih kaydı, yalnızca etiket verileri kullanıldığında dikkate alınması gereken ikincil veri kalitesi bulgularıdır.

## 9. Üç Öneri Yaklaşımı İçin Veri Seti Uygunluk Değerlendirmesi

### Yöntem 1 — Popularity-Based Recommendation (Temel Karşılaştırma)

- **Uygunluk:** **Yüksek.** Güçlü popülerlik yoğunlaşması (`Gini = 0,730`, ilk %10 sanatçının etkileşimlerin **%70,05**'ini oluşturması) ve en popüler 10 sanatçının tek başına kullanıcıların **%71,78**'ine (1.358 kullanıcı) ulaşması nedeniyle anlamlı ve zorlayıcı bir taban çizgisi (baseline) oluşturacaktır.
- **Kritik Tasarım Notu:** Dinleyici sayısına göre popülerlik ile ham `weight` toplamına göre popülerlik sıralamaları aykırı dinleyiciler (ör. 352.698 dinleme) nedeniyle farklılaşmaktadır. Aşama 3'te popülerlik skoru açıkça tanımlanmalı (birincil olarak eğitim setindeki benzersiz dinleyici sayısı veya `log1p(weight)` toplamı) ve gerekirse ikisi karşılaştırılmalıdır.

### Yöntem 2 — Matrix Factorization (`TruncatedSVD`)

- **Uygunluk:** **Uygun, ancak ön işleme kritik önemde.** Matris boyutu (`1.892 × 17.632`) `scipy.sparse` + `scikit-learn TruncatedSVD` için hesaplama açısından son derece verimlidir (saniyeler içinde eğitilebilir).
- **Dikkat Edilmesi Gereken Noktalar:**
  1. **Ölçek Bozulması:** Ham `weight` değerlerinin 1 ile 352.698 arasında değişmesi (`skewness = 43,27`), kare hata / Frobenius normu minimize eden `TruncatedSVD`'nin birkaç aşırı dinleyici tarafından domine edilmesine yol açar. Aşama 2'de `log1p(weight)` dönüşümü (veya kullanıcı içi normalizasyon) mutlaka değerlendirilmelidir.
  2. **Yüksek Seyreklik ve Uzun Kuyruk:** Matris seyrekliği **%99,7217** ve sanatçıların **%60,57**'i tek dinleyicilidir. Tek dinleyicili sanatçılar test setine düştüğünde eğitim setinde hiç görünmeyecek (item cold-start); bu durum Aşama 2 ayrım stratejisinde açıkça ele alınmalıdır.

### Yöntem 3 — Socially Enhanced Matrix Factorization

Üçüncü yöntemin teorik motivasyonunu *herhangi bir öneri modeli eğitmeden* **betimsel (descriptive)** düzeyde incelemek amacıyla, tüm **12.717 gerçek arkadaş çifti** ile sabit rastgele tohum (`seed = 42`) kullanılarak örneklenen **12.717 rastgele arkadaş olmayan çift** arasındaki dinlenen sanatçı kümesi benzerliği karşılaştırılmıştır:

- **Arkadaş Çiftleri Jaccard Benzerliği (Betimsel):** Ortalama `0,1026`, medyan `0,0870`
- **Rastgele Çiftler Jaccard Benzerliği (Betimsel):** Ortalama `0,0237`, medyan `0,0101`
- **Betimsel Sosyal Homofili Artışı (Lift):** Arkadaş çiftleri, rastgele arkadaş olmayan çiftlere kıyasla ortalama **4,33 kat** daha yüksek sanatçı Jaccard benzerliği sergilemektedir.
- **Ortak Sanatçı Sayısı (Betimsel):** Arkadaş çiftleri ortalama **8,75** (medyan 8) ortak sanatçı paylaşırken, rastgele çiftler yalnızca **2,16** sanatçı paylaşmaktadır. Arkadaş çiftlerinin **%92,15**'inde en az 1 ortak sanatçı vardır (rastgele çiftlerde %56,16).
- **Arkadaş Havuzu Kapsama Oranı (Betimsel):** Kullanıcıların **%97,94**'inin (`1.853 / 1.892`) dinlediği sanatçılardan en az biri arkadaşları tarafından da dinlenmektedir; ortalama olarak bir kullanıcının dinlediği sanatçıların **%44,11**'i (medyan **%42,00**) doğrudan arkadaşlarının dinleme geçmişinde yer almaktadır.
- **Aktivite–Bağlantı İlişkisi (Kullanıcı Düzeyi):** Kullanıcı bazında arkadaş sayısı ile toplam dinleme hacmi arasında pozitif yönlü Spearman sıra korelasyonu gözlenmiştir (`ρ = +0,2521`, `p = 8,30 × 10⁻²⁹`).

#### İstatistiksel Çıkarım Çekincesi (Bağımsızlık Varsayımı)

- **Bağımsız Gözlem Varsayımı İhlali:** Keşifsel kodda hesaplanan tek yönlü Mann–Whitney U testi (`U = 134.372.073`, `p < 1e-300`), tüm çiftlerin birbirinden bağımsız gözlemler olduğu varsayımına dayanmaktadır. Oysa sosyal ağda aynı kullanıcı birden fazla arkadaşlık çiftinde (en yüksek dereceli kullanıcılarda 119 çifte kadar) tekrar yer almaktadır. Bu düğüm-düzeyi bağımlılık (dyadic dependence) nedeniyle standart Mann–Whitney U p-değeri **kesin istatistiksel kanıt olarak değerlendirilmemelidir**.
- **İleride Araştırılması Gereken Daha Sağlam Yöntemler:** Kullanıcı bağımlılığını dikkate alan istatistiksel çıkarım için ilerleyen aşamalarda (i) **ağ/etiket permütasyon testi** (ör. QAP / düğüm permütasyonu), (ii) **düğüm düzeyinde (node-level / cluster) bootstrap** veya (iii) **kullanıcı düzeyinde eşleştirilmiş özet istatistik testi** (her kullanıcı için kendi arkadaşlarıyla ortalama benzerliği ile rastgele kullanıcılarla ortalama benzerliği arasındaki farkların incelenmesi) yöntemleri araştırılmalıdır. Mevcut Aşama 1 kodları (`src/data_inspection.py`) bu bağımlılık-duyarlı testleri içermemektedir; bu revizyonda yeni veya doğrulanmamış bir istatistiksel test sonucu üretilmemiştir.
- **Yöntem 3 Uygunluk Sonucu:** Veri setinde %100 sosyal kapsama, %100 çift yönlü arkadaşlık yapısı ve betimsel düzeyde belirgin bir sanatçı örtüşmesi (4,33× Jaccard artışı; ortalama %44,11 arkadaş havuzu kapsaması) bulunduğundan **Yöntem 3 deneysel olarak incelenmeye son derece uygundur**. Ancak 203 kullanıcının (%10,73) yalnızca 1 arkadaşı olduğu ve MF skoru ile Sosyal skor farklı ölçeklere sahip olacağı için, `FinalScore(u,i) = α · MFScore(u,i) + (1 - α) · SocialScore(u,i)` birleştirmesinde her iki skorun kullanıcı bazlı tutarlı normalizasyonu ve `α` parametresinin doğrulama seti/deneysel tarama ile gerekçelendirilmesi zorunludur.

![Şekil 6: Betimsel Sosyal Homofili Karşılaştırması ve Dosyalar Arası ID Tutarlılığı](../../results/figures/06_social_homophily_and_id_consistency.png)

*Şekil 6: Arkadaş çiftleri ile rastgele çiftler arasındaki betimsel sanatçı Jaccard benzerliği (sol) ve dosyalar arası ID eşleşme/yetim kayıt denetimi (sağ). Not: Grafik kutusundaki `Mann-Whitney U: p < 1e-300` değeri bağımsız gözlem varsayımına dayanan ham çift-bazlı hesaplamayı gösterir ve düğüm bağımlılığı nedeniyle kesin istatistiksel kanıt olarak yorumlanmamalıdır.*

## 10. Veri Setinin Olası Sınırlılıkları

1. **Kullanıcı Başına 50 Sanatçı Kırpılması (Right-Censoring):** Kullanıcıların %96,67'sinin yalnızca en çok dinlediği ilk 50 sanatçısı kaydedilmiştir. Daha az dinlenen niş/yeni keşif sanatçıları veri setinde yer almadığından, sistemin gerçek uzun kuyruk keşif başarısı kısmen kısıtlı bir pencereden ölçülecektir.
2. **Dinleme Zaman Damgasının Yokluğu:** `user_artists.dat` yalnızca kümülatif dinleme toplamlarını (`weight`) içerir; ne zaman dinlendiği bilgisi yoktur. Bu nedenle zamansal (chronological) eğitim/test ayrımı yapılamamakta, kullanıcı içi rastgele/stratified ayrım gerekebilmektedir (yalnızca etiketleme dosyalarında zaman damgası mevcuttur).
3. **Örneklem Boyutu ve Dönem Yanlılığı (2011 Kesiti):** 1.892 kullanıcı ve 2011 dönemi Last.fm topluluğu (pop/rock ağırlıklı, ör. Lady Gaga, Britney Spears, Rihanna, The Beatles) günümüz dijital akış platformlarının ölçeğini ve müzik dağılımını tam olarak temsil etmez; sonuçlar bu tarihsel/örneklem çerçevesinde yorumlanmalıdır.
4. **Aşırı Matris Seyrekliği (%99,72) ve Sanatçı Soğuk Başlangıcı:** 17.632 sanatçının 10.679'u (%60,57) yalnızca tek bir kullanıcı tarafından dinlenmiştir. Bu sanatçılar işbirlikçi filtreleme yöntemleriyle genellenemez.
5. **Örtük Geri Bildirim (Implicit Feedback) Doğası:** Veri setinde açık beğenmeme (negatif değerlendirme) yoktur. Bir kullanıcının bir sanatçıyı dinlememiş olması, onu sevmediği değil henüz keşfetmediği anlamına da gelebilir.
6. **Düşük Etkileşimli ve Düşük Dereceli Uç Kullanıcılar:** 18 kullanıcının 10'dan az sanatçısı (8 kullanıcının yalnızca 1 sanatçısı) vardır; bu kullanıcılar için anlamlı eğitim/test ayrımı yapılması ve `@10` metriklerinin hesaplanması Aşama 2'de açık kural (ör. minimum etkileşim filtresi veya ayrı raporlama) gerektirir. Benzer biçimde 203 kullanıcının (%10,73) yalnızca 1 arkadaşı olduğundan sosyal sinyalleri yüksek varyanslı olabilir.
7. **Aykırı Dinleme Sayıları ve Popülerlik Yanlılığı:** Tekil `weight` değerlerinin 352.698'e ulaşması (muhtemel sürekli açık bırakma / otomatik scrobbling davranışı) dönüşümsüz skorlamalarda ciddi çarpıtma riski doğurur.
8. **Sosyal Ağın Statik ve Ağırlıksız Olması:** `user_friends.dat` arkadaşlıkların gücünü, etkileşim sıklığını veya kurulma tarihini içermez; tüm arkadaşlık bağları eşit ağırlıklı kabul edilmektedir.

## 11. Teknik Kararlar, Karşılaşılan Sorunlar ve Çözümler

| # | Karşılaşılan Durum / Karar Noktası | Neden Önemli? | Uygulanan Çözüm |
| ---: | :--- | :--- | :--- |
| 1 | `tags.dat` ve `readme.txt` UTF-8 hatası (`0xe1`) | Standart UTF-8 okuma çalışma zamanında `UnicodeDecodeError` üretir. | Kodlama otomatik algılandı; bu iki dosya ISO-8859-1 (Latin-1) ile kayıpsız okundu. |
| 2 | `tags.dat` içindeki literal `"none"` etiketi (`tagID=10386`) | `pandas.read_csv` varsayılan olarak `"none"` değerini `NaN` yapıp yanlış eksik değer raporu üretir. | Tüm tablolarda `keep_default_na=False` kullanılarak gerçek boş hücreler ile literal metinler ayrıştırıldı. |
| 3 | `artists.dat` içindeki 16 çift tırnaklı satır | Varsayılan CSV tırnak ayrıştırması satır kaymasına neden olabilir. | Tüm `.dat` dosyaları `quoting=csv.QUOTE_NONE` ile okunarak 17.632 satır birebir korundu. |
| 4 | Yerel sistemde kurulu Python bulunmaması | Küresel `pip` veya yönetici izinli kurulum olmadan tekrarlanabilir ortam gerekir. | `uv` aracılığıyla izole Python 3.12 ve proje içi `.venv` oluşturuldu; bağımlılıklar `requirements.txt` dosyasına sabitlendi. |
| 5 | Ham verilerin GitHub güvenliği | Büyük/ham veri dosyalarının Git deposuna eklenmemesi gerekir. | `data/raw/*` ve `data/processed/*` desenleri `.gitignore` ile hariç tutuldu; orijinal dosyalar yalnızca yerelde değiştirilmeden saklandı. |
| 6 | GitHub repository adında boşluk kısıtı | GitHub URL'leri boşluk kabul etmez ve otomatik tireye dönüştürür. | Yerel masaüstü klasörü `Socially Enhanced Music Recommendation` adıyla korunurken GitHub deposu `Socially-Enhanced-Music-Recommendation` olarak oluşturuldu. |

## 12. Üretilen Kodlar, Çıktılar ve Test Doğrulaması

### Modüler Kod Yapısı
- `src/config.py`: Merkezi dosya yolları, veri seti URL'si ve sabit rastgele tohum (`RANDOM_SEED = 42`).
- `src/data_download.py` & `scripts/download_dataset.py`: Resmî GroupLens arşiv indirme, ZIP bütünlük testi ve SHA-256 doğrulama.
- `src/data_inspection.py`: Dosya envanteri, istatistikler, eksik/tekrar denetimi, sosyal ağ topolojisi, ID tutarlılığı ve homofili analizi.
- `src/tables_export.py`: Tüm istatistiklerin `results/tables/` altına CSV olarak dışa aktarımı.
- `src/visualization.py`: 6 adet 300-DPI akademik analiz grafiğinin `results/figures/` altına üretimi.
- `src/report_generator.py` & `scripts/run_phase01_inspection.py`: Markdown, DOCX ve JSON raporlarının tek komutta üretimi.
- `tests/test_dataset_inspection.py`: Veri bütünlüğü, hesaplama doğruluğu ve rapor tutarlılığı için otomatik `pytest` doğrulama testleri.

### Üretilen İstatistik Tabloları (`results/tables/`)
- [`01_file_inventory.csv`](../../results/tables/01_file_inventory.csv)
- [`02_core_dataset_statistics.csv`](../../results/tables/02_core_dataset_statistics.csv)
- [`03_distribution_statistics.csv`](../../results/tables/03_distribution_statistics.csv)
- [`04_missing_and_duplicates_audit.csv`](../../results/tables/04_missing_and_duplicates_audit.csv)
- [`05_id_consistency_matrix.csv`](../../results/tables/05_id_consistency_matrix.csv)
- [`06_social_network_topology.csv`](../../results/tables/06_social_network_topology.csv)
- [`07_top20_artists_by_listeners.csv`](../../results/tables/07_top20_artists_by_listeners.csv)
- [`08_top20_artists_by_total_plays.csv`](../../results/tables/08_top20_artists_by_total_plays.csv)
- [`09_top10_extreme_play_counts.csv`](../../results/tables/09_top10_extreme_play_counts.csv)

### Üretilen Grafikler (`results/figures/`)
- [`01_play_count_distribution.png`](../../results/figures/01_play_count_distribution.png)
- [`02_user_activity_distribution.png`](../../results/figures/02_user_activity_distribution.png)
- [`03_artist_popularity_long_tail.png`](../../results/figures/03_artist_popularity_long_tail.png)
- [`04_top15_artists_comparison.png`](../../results/figures/04_top15_artists_comparison.png)
- [`05_social_network_degree_distribution.png`](../../results/figures/05_social_network_degree_distribution.png)
- [`06_social_homophily_and_id_consistency.png`](../../results/figures/06_social_homophily_and_id_consistency.png)

### Otomatik Test Sonuçları (`pytest`)

- **Durum:** `PASSED`
- **Toplam Test:** `8` | **Başarılı:** `8` | **Başarısız:** `0`
- **Komut:** `.venv\Scripts\pytest.exe -v`

## 13. Sonraki Aşama (Aşama 2: Kesinleştirilmiş Teknik Plan Referansı)

Aşama 1 bulgularına dayanan Aşama 2 tasarım kararları (**K1–K5**) ve teknik düzeltmeleri (**C1–C3**) [Aşama 2 Kesinleştirilmiş Teknik Planı (v2.0)](../phase_02_preprocessing/Phase_02_Technical_Plan.md) belgesinde kesinleştirilmiştir (uygulama onayı beklenmektedir):

1. **Deterministik Eğitim/Test Ayrımı (K1, C1):** `min_interactions >= 5` eşiği (`1.877` kullanıcı, %99,21) ve küresel RNG olmaksızın kullanıcı bazlı `seed_u = 42 + original_userID` üreteciyle %80/%20 ayrım.
2. **İç Doğrulama ve Cold-Start Politikası (K2, K3):** Dış test kilitli tutularak dış `train` içinden `subtrain/val` ayrımı (`seed_u_val = 10042 + original_userID`) ile `k` ve `alpha` seçimi; birincil değerlendirmede `I_train` (warm) sözlüğü, cold-start öğelerinin şeffaf ayrı raporlanması ve ikincil ham test seti tablosu.
3. **Etkileşim Ağırlığı ve Sızıntısız Üç Yöntem (K4, K5, C2, C3):** `log1p(weight)` dönüşümü; Yöntem 1 için `unique_listeners_train`; Yöntem 2 için `TruncatedSVD` (implicit-feedback sınırları açıkça belirtilerek); Yöntem 3 için aynı MF modelinin yeniden eğitilmeden satır-normalize arkadaş eğitim skoruyla güvenli Min-Max/maksimum normalizasyonu ve arkadaş derecesi alt-grup analizi (`1–3`, `4–15`, `16+`, `sinyalsiz`).
