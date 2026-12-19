# Aşama 8 — İkinci Veri Seti (LFM-1b) İndirme, Ön İşleme ve Deneysel Veri Hazırlığı Raporu

**Proje:** Socially Enhanced Music Recommendation Using Matrix Factorization  
**Kurum / Ders:** Gazi Üniversitesi — Teknoloji Fakültesi — Bilgisayar Mühendisliği Bölümü — *Sosyal Ağ Analizi ve Güvenliği*  
**Öğrenci:** Yavuz Selim Yılmaz  
**Aşama:** Faz 8 — İkinci Veri Seti (`LFM-1b`) İndirme, Sağlama Toplamı Doğrulaması, Akışsal Ön İşleme ve Bölme  
**Durum:** Tamamlandı — **Faz 9 Öneri Modeli Deneyleri Öncesi Kullanıcı Onayı Bekleniyor**  
**Tarih:** 2026-12-19T09:18:00Z  
**GitHub Repository:** https://github.com/yilmazyavuzselim/Socially-Enhanced-Music-Recommendation  
**Makine Okunabilir Özet:** [`results/lfm1b/phase_08_preparation/Phase_08_Data_Preparation_Summary.json`](../../../results/lfm1b/phase_08_preparation/Phase_08_Data_Preparation_Summary.json)

> **Faz 8 Sınır Kuralı Doğrulaması:** Bu aşamada **hiçbir öneri modeli (*Popularity*, `TruncatedSVD`, *Social MF*) eğitilmemiş, hiçbir hiperparametre seçilmemiş ve hiçbir öneri performans metriği (`Precision@10`, `Recall@10`, `NDCG@10`, `Hit Rate@10`) hesaplanmamıştır.** Tamamlanmış birinci veri seti (**Last.fm HetRec 2011**, Faz 1–6) ve Faz 7 çıktıları üzerinde hiçbir değişiklik yapılmamıştır. Dış test kümesi (`outer_test_interactions.csv`) tamamen dokunulmamış biçimde Faz 9 için kilitlenmiştir.

---

## 1. Veri Kaynakları, İndirme ve Sağlama Toplamı (Checksum) Doğrulaması

Faz 7'de onaylanan iki resmî CERN Zenodo açık erişim (`CC-BY-4.0`) veri kaynağı indirilmiş, bayt boyutları ve resmî MD5 (ek olarak SHA-256) sağlama toplamları `4 MB` akışsal tamponlarla doğrulanmıştır:

| Dosya Adı (`data/lfm1b/raw/`) | Kaynak & DOI | Sürüm ve Lisans | İndirme Tarihi (UTC) | Gerçek Boyut (Bayt) | Resmî MD5 & Doğrulama Durumu |
| :--- | :--- | :--- | :--- | ---: | :--- |
| `LFM-1b_social.zip` | *Last.fm Social Connections*<br>`10.5281/zenodo.5585638` | v1 (rev. 3, `2021-10-20`)<br>`CC-BY-4.0` | `2026-12-14T17:26:22Z` | `1.786.815` | `4a6a2951115da48ee53f89c06891f6e6`<br>**EŞLEŞTİ (`MATCH`)** |
| `Cultural_LFM1b_README.md` | *Cultural LFM-1b*<br>`10.5281/zenodo.3477842` | v1 (`2019-10-09`)<br>`CC-BY-4.0` | `2026-12-14T17:26:23Z` | `6.422` | `55a1292437ef00e3c22facba75fea05b`<br>**EŞLEŞTİ (`MATCH`)** |
| `users.tsv` | *Cultural LFM-1b*<br>`10.5281/zenodo.3477842` | v1 (`2019-10-09`)<br>`CC-BY-4.0` | `2026-12-14T17:26:24Z` | `1.885.718` | `cc8f3f5755668f1766b11a74018f64c1`<br>**EŞLEŞTİ (`MATCH`)** |
| `events.tar.gz` | *Cultural LFM-1b*<br>`10.5281/zenodo.3477842` | v1 (`2019-10-09`)<br>`CC-BY-4.0` | `2026-12-14T17:34:36Z` | `2.816.111.467` | `0a7a8096933c6d58721791c9aae5752f`<br>**EŞLEŞTİ (`MATCH`)** |

Toplam indirilen sıkıştırılmış ham veri boyutu **`2.819.790.422` bayt (`2.689,17 MiB` / `2,82 GB`)** olup `.gitignore` kuralları ile GitHub deposundan hariç tutulmuştur.

---

## 2. Ham Dosyaların Gerçek Yapısı ve Veri Kalitesi Denetimi

İşleme öncesinde ve `88` adet `4.000.000` satırlık akışsal yığın (chunk) boyunca dört dosyanın tamamı denetlenmiştir:

1. **`LFM-1b_social/LFM-1b_users.txt` (`3.816.278` bayt, `120.322` kullanıcı):**
   - Sütunlar: `user_id` (`int64`), `country` (`str`), `age` (`int64`), `gender` (`str`), `playcount` (`int64`), `registered_unixtime` (`int64`).
   - Kimlik aralığı: `384` – `50.967.444`; yinelenen `user_id`: `0`. Meta-veri eksik/nöbetçi değerleri: boş ülke `65.136`, `age = -1` `74.202`, profil `playcount <= 0` `29`.
2. **`LFM-1b_social/LFM-1b_social_ties.txt` (`1.372.662` bayt, `78.989` satır):**
   - Sütunlar: `user1_id` (`int64`), `user2_id` (`int64`).
   - Geçersiz (`<= 0`) kimlik: `0`; öz-döngü (`user1_id == user2_id`): `0`; yinelenen satır: `0`; ters yönlü çift (`(v, u)`): `0`.
   - **Yönlülük Tespiti:** Dosya her yönsüz Last.fm arkadaşlık bağını **tek satırlık kanonik yönsüz kenar** olarak saklamaktadır (`78.989` benzersiz yönsüz bağ, `11.792` benzersiz kullanıcı). HetRec 2011 ile tam metodolojik tutarlılık için komşuluk matrisi oluşturulurken her bağ açıkça `(u, v)` ve `(v, u)` olarak simetrikleştirilmiştir.
3. **`users.tsv` (`1.885.718` bayt, `55.190` kullanıcı):**
   - Aynı 6 sütun şemasına sahiptir; tüm `55.190` kullanıcı ana `LFM-1b_users.txt` tablosunun `%100,00` alt kümesidir (`0` yinelenen kimlik, `0` boş ülke).
4. **`events.tar.gz` $ightarrow$ `events.tsv` (`13.860.791.375` bayt açık boyut, `351.469.333` ham dinleme olayı):**
   - Sütunlar: `user_id`, `artist_id`, `album_id`, `track_id`, `timestamp` (tamamı `int64`).
   - **Eksik ve Geçersiz Kayıt Denetimi:** `351.469.333` satırın tamamında `5` sütunun hiçbirinde **tek bir eksik (`NaN`/boş) değer yoktur (`0`)**; geçersiz kimlik (`user_id <= 0` veya `artist_id <= 0`): **`0`**; negatif `album_id` / `track_id` / `timestamp <= 0`: **`0`**; ardışık tam 5'li kopya satır: **`0`**.
   - **Kimlik Aralıkları ve Küresel Kapsam:** `user_id ∈ [384, 50.900.118]`, `artist_id ∈ [1, 3.181.446]`, `timestamp ∈ [36, 1.409.615.768]`; küresel olarak **`55.143` benzersiz kullanıcı** ve **`337.840` benzersiz sanatçı** gözlemlenmiştir.

---

## 3. Kullanıcı Kimliği Eşleştirme ve Faz 7 Bulgularıyla Karşılaştırma

Kullanıcı eşleştirmesi satır sırası veya yaklaşık benzerlik kullanılmadan yalnızca **doğrulanmış orijinal LFM-1b tamsayı `user_id`** anahtarı üzerinden yapılmıştır:

| Eşleştirme Düzeyi | Dinleme Geçmişi Kullanıcısı | Sosyal Ağ Kullanıcısı | Eşleşen Kullanıcı | Eşleşmeyen Dinleme Kullanıcısı | Eşleşmeyen Sosyal Kullanıcı |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Meta-Veri Tablosu (`users.tsv` $\cap$ Sosyal Ağ)** | `55.190` | `11.792` | **`10.389`** | `44.801` | `1.403` |
| **Gerçek Olay Akışı (`events.tsv` $\cap$ Sosyal Ağ)** | `55.143` | `11.792` | **`10.388`** | `44.755` | `1.404` |

> **Faz 7 Tahmini ile Ham Veri Hesaplaması Arasındaki Şeffaf Fark Açıklaması:** Faz 7'de `users.tsv` üzerinden `55.190` kullanıcı ve `10.389` eşleşen sosyal kullanıcı tespit edilmişti. `351.469.333` satırlık gerçek `events.tsv` akışı tarandığında, `users.tsv` içindeki `47` kullanıcının (eşleşen sosyal kohort içinden **yalnızca `1` kullanıcının**: `user_id = 37766230`) Spotify akustik özellik eşleşmesi sonrasında `events.tsv` içinde hiç dinleme olayı kalmadığı saptanmıştır. Dolayısıyla olay düzeyinde gerçek eşleşen kullanıcı sayısı zorlama yapılmadan **`10.388`** olarak kaydedilmiştir.

---

## 4. K1 Etkileşim Filtrelemesi (`min_interactions >= 5`) ve Matris İstatistikleri

Aynı kullanıcı–sanatçı çiftine ait tekrarlı dinleme olayları tam olay sayımıyla `weight = play_count(u, a)` olarak toplulaştırılmış, ardından HetRec 2011 ile birebir aynı **`min_interactions >= 5` benzersiz sanatçı** kuralı uygulanmıştır:

- **Filtreleme Öncesi (Olay Eşleşen Sosyal Kohort):** `10.388` kullanıcı (`+1` sıfır olaylı meta-veri kullanıcısı = `10.389`), `91.120.788` ham dinleme olayı, **`3.973.729` tekil `(kullanıcı, sanatçı)` etkileşimi**, `192.234` benzersiz sanatçı.
- **K1 Filtresiyle Dışlananlar:** `1–4` arası benzersiz sanatçısı bulunan **`19` kullanıcı** (`47` tekil etkileşim) dışlanmıştır.
- **Filtreleme Sonrası Nihai Deney Popülasyonu (`U_active`):**
  - **Aktif Kullanıcı Sayısı:** **`10.369`** (`10.389` meta-veri eşleşmesinin **`%99.8075`**'i; `10.388` olay eşleşmesinin **`%99.8171`**'i).
  - **Toplam Ham Dinleme Olayı:** **`91.107.911`**
  - **Toplam Tekil `(Kullanıcı, Sanatçı)` Etkileşimi:** **`3.973.682`**
  - **Toplam Benzersiz Sanatçı Sayısı:** **`192.231`**
  - **Tam Kullanıcı–Sanatçı Matrisi Boyutu ve Seyrekliği:** `10.369 × 192.231` | Yoğunluk: `%0.199358` | **Seyreklik: `%99.800642`**.

| Dağılım Ölçütü (`N = 10.369` Aktif Kullanıcı) | Min | P10 | P25 | Medyan | Ortalama | Std. Sapma | P75 | P90 | P99 | Maks |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Kullanıcı Başına Benzersiz Sanatçı** | `5` | `78` | `147` | `272` | `383,23` | `428,21` | `479` | `790,2` | `1.832,3` | `13.354` |
| **Kullanıcı Başına Ham Dinleme Olayı** | `7` | `1.516,4` | `4.076` | `7.362` | `8.786,57` | `11.116,18` | `9.940` | `12.497,8` | `58.109,9` | `254.275` |
| **Etkileşim Başına `play_count` (`N = 3.973.682`)** | `1` | `1` | `1` | `4` | `22,93` | `125,98` | `14` | `47` | `305` | `97.461` |

![Faz 8 Kullanıcı Filtreleme, Bölme ve Sosyal Ağ Özeti](figures/fig01_lfm1b_phase08_distributions_and_splits.png)

### Sanatçı Kimliği ve `log1p(play_count)` Dönüşümü
- `Zenodo 3477842` paketinde sanatçı metin isimleri (`LFM-1b_artists.txt`) yer almadığından **hiçbir sanatçı adı uydurulmamıştır** (`artist_names_available = false`, `artist_name = ""`); tüm tablolarda orijinal tamsayı `original_artistID` korunmuştur.
- Etkileşim ağırlıkları yüksek çarpıklık (`maks = 97.461`, `medyan = 4`) nedeniyle HetRec 2011 ile birebir aynı $	ext{log1p}(	ext{play\_count}) = \ln(1 + 	ext{play\_count})$ dönüşümüyle ölçeklenmiştir (`outer_train` üzerinde sıfır-dışı değer aralığı: `[0,693147, 11,487218]`, ortalama `1,944185`).

---

## 5. Sosyal Ağ Filtrelemesi ve Komşuluk Matrisi İstatistikleri

Yalnızca her iki uç noktası da nihai `10.369` aktif kullanıcı kümesinde yer alan arkadaşlık bağları korunmuş, simetrik ikili komşuluk matrisi $A$ ve satır-normalize arkadaşlık matrisi $	ilde{A}$ oluşturulmuştur:

| Sosyal Ağ Ölçütü | Doğrulanmış Değer |
| :--- | ---: |
| Orijinal Sosyal Ağ Yönsüz Bağ Sayısı (`Zenodo 5585638`) | `78.989` |
| `users.tsv` Kimlik Eşleşmesi Sonrası Geçerli Yönsüz Bağ | `65.884` |
| **K1 Etkileşim Filtrelemesi Sonrası Nihai Yönsüz Bağ (`U_active = 10.369`)** | **`65.802`** (`131.604` simetrik yönlü kayıt) |
| K1 Filtresinde Düşen Bağ / Kaldırılan Öz-Döngü (`self-links`) | `82` / `0` (köşegen toplamı = `0,0`) |
| Aktif Arkadaşı Bulunan Kullanıcı / Gözlenen Bağı Kalmayan (`derece = 0`) Kullanıcı | **`10.117`** / **`252`** |
| Derece Dağılımı (Min / Medyan / Ortalama / Maks) | `0` / `4.0` / **`12.6921`** / `226` |
| Ağ Yoğunluğu ($2|E| / (|U|(|U|-1))$) | **`0.001224`** (`%0,122404`) |
| Bağlı Bileşen Sayısı ve Dev Bağlı Bileşen (Giant Component) | `776` bileşen · **`8.662` kullanıcı (`%83.54`)** |
| C3 Alt-Grupları (`1–3` / `4–15` / `16+` / `Sinyalsiz`) | `4.782` / `3.305` / `2.030` / `252` |

*(Metodolojik Not: Kohort içinde gözlenen aktif arkadaşı bulunmayan `252` kullanıcının durumu, bu kullanıcıların gerçekte hiç arkadaşı olmadığının kanıtı değildir; 2-adımlı BFS sosyal taramasının ve ülke/parça filtresinin kısmi kapsamasından kaynaklanmaktadır.)*

---

## 6. Eğitim / Doğrulama / Test Ayrımları ve Warm/Cold-Start Yapısı

LFM-1b `original_userID` değerleri `50.900.118`'e ulaştığından, dış ve iç kullanıcı bazlı RNG tohum aralıklarının kesinlikle çakışmaması için dış ayrımda `seed_u = 42 + original_userID`, yalnızca `outer_train` üzerinde yapılan iç doğrulama ayrımında ise `seed_u_val = 100.000.042 + original_userID` kullanılmıştır (`0` küresel RNG, `0` veri sızıntısı):

| Bölme ve Değerlendirme İstatistiği | Dış Ayrım (`Outer Train / Outer Test`) | İç Doğrulama Ayrımı (`Subtrain / Validation`) |
| :--- | ---: | ---: |
| **Eğitim Etkileşimi Sayısı** | **`3.178.952`** (`%80.0002`) | **`2.543.173`** (`%80.0004` of `outer_train`) |
| **Holdout (Test / Val) Etkileşimi Sayısı** | **`794.730`** (`%19.9998`) | **`635.779`** (`%19.9996` of `outer_train`) |
| **Eğitim Aday Sanatçı Sözlüğü Boyutu (`CSR` Sütun)** | **`|I_train| = 175.883`** (`36.42 MB` CSR) | **`|I_subtrain| = 160.574`** (`29.14 MB` CSR) |
| **Eğitim Matrisi Seyrekliği** | **`%99.825690`** | **`%99.847256`** |
| **Warm-Start Holdout Etkileşimleri** | **`777.050`** (**`%97.7753`**, `79.884` sanatçı) | **`619.202`** (**`%97.3926`**) |
| **Cold-Start Holdout Etkileşimleri (Ayrı Raporlanan)** | **`17.680`** (**`%2.2247`**, `16.348` sanatçı) | **`16.577`** (**`%2.6074`**) |
| **Uygun Değerlendirme Kullanıcısı Sayısı (`≥1` Warm Öğe)** | **`U_eval = 10.369 / 10.369` (`%100,00`)** | **`U_val = 10.368 / 10.369`** (`1` kullanıcı hariç) |
| **Kullanıcı Başına Ortalama / Medyan Warm İlgili Sanatçı** | **`74.9397`** / **`54.0`** | **`59.7224`** / — |
| **Teorik Maksimum Warm `Precision@10` Üst Sınırı** | **`0.982072`** (`462` kullanıcı `< 10` warm öğe) | — |
| **Eğitim–Holdout ve Val–OuterTest Çakışan Çift Sayısı** | **`0`** | **`0`** |

---

## 7. Gerçek Kaynak Kullanımı (Bellek, Süre ve Disk)

Faz 7'de `1,32 – 2,18 GB` olarak tahmin edilen tepe RAM gereksinimi gerçek çalışmada doğrulanmış ve tahminin alt sınırında kalmıştır:

- **Toplam İşleme Süresi:** **`311.65` saniye** (`351.469.333` satırlık `events.tar.gz` akışsal tarama ve toplulaştırma aşaması: **`86.76` saniye**; bölme: `7.15` s; matris ve eşlemeler: `8.54` s; 16 artifact diske yazma: `167.96` s).
- **Gerçek Ölçülen İşletim Sistemi Tepe Fiziksel Belleği (Win32 `PeakWorkingSetSize` RSS):** **`1316.88 MB` (`~1.29 GiB`)** *(Python `tracemalloc` tepe yığını: `1219.88 MB`)*.
- **Disk Kullanımı:** Ham arşivler (`data/lfm1b/raw/`): **`2689.17 MiB`** (`2.819.795.056` bayt) · İşlenmiş 16 artifact (`data/lfm1b/processed/`): **`369.43 MiB`** (`387.377.490` bayt).

---

## 8. Otomatik Veri Kalitesi ve Yeniden Üretilebilirlik Kontrolleri (10/10 Başarılı)

1. **Kullanıcı eşleme bütünlüğü (`0 .. 10.368` bijektif indeks ve `%100` sosyal kimlik uyumu):** Doğrulandı (`PASSED`).
2. **Sanatçı eşleme bütünlüğü (orijinal `artist_id` korunumu, `0` uydurulmuş sanatçı adı):** Doğrulandı (`PASSED`).
3. **Tekrarlı etkileşim toplulaştırması (`0` yinelenen `(user, artist)` çifti, pozitif `play_count`):** Doğrulandı (`PASSED`).
4. **Arkadaşlık bağı geçerliliği (tüm uçlar aktif kohortta, tam yönsüz simetri, satır-stokastik $	ilde{A}$):** Doğrulandı (`PASSED`).
5. **Öz-döngü (`self-link`) temizliği (`A` ve $	ilde{A}$ köşegen toplamı = `0,0`):** Doğrulandı (`PASSED`).
6. **Eğitim / doğrulama / test ayrıklığı (`outer_train ∩ outer_test = ∅`, `subtrain ∩ val = ∅`, `val ∩ outer_test = ∅`):** Doğrulandı (`PASSED`).
7. **Veri sızıntısızlığı (`I_train` yalnızca `outer_train`'den, `I_subtrain` yalnızca `subtrain`'den üretildi):** Doğrulandı (`PASSED`).
8. **Seyrek CSR matris boyutları ve tam `log1p(play_count)` eşdeğerliği:** Doğrulandı (`PASSED`).
9. **Etkileşim sayısı korunumu (`3.178.952 + 794.730 = 3.973.682`; `2.543.173 + 635.779 = 3.178.952`):** Doğrulandı (`PASSED`).
10. **Aynı rastgele tohumla `%100` yeniden üretilebilirlik:** Tam `351.469.333` satırlık boru hattı iki kez bağımsız olarak çalıştırılmış ve üretilen tüm CSV ayrım/eşleme dosyalarının **SHA-256 özetlerinin bit-düzeyinde `%100` özdeş olduğu** doğrulanmıştır (`PASSED`).

---

## 9. Sınırlılıklar ve Faz 9 Hazırlık Değerlendirmesi

- **Sınırlılıklar:** (1) Sanatçı metin adları kaynak pakette bulunmadığından analizler tamsayı `artist_id` üzerinden yürütülmektedir; (2) *Cultural LFM-1b* ülke bilgisi bulunan kullanıcıları ve Spotify eşleşmeli parçaları, *Last.fm Social Connections* ise 2-adımlı BFS sosyal taramasını temsil etmektedir; (3) Kohort içinde aktif arkadaşı kalmayan `252` kullanıcı eksik sosyal kapsama sahip olabileceğinden gerçek sıfır-arkadaşlı kullanıcı olarak yorumlanmamalıdır.
- **Faz 9 Hazırlık Kararı:** **EVET — İkinci veri seti (`LFM-1b`) tüm bütünlük, sızıntısızlık ve yeniden üretilebilirlik kontrollerinden geçmiş olup, mevcut Faz 3–5 öneri ve değerlendirme modülleriyle (`Popularity`, `TruncatedSVD`, `Socially Enhanced MF`) birebir uyumlu şemada Faz 9 deneyleri için tamamen hazırdır.**
