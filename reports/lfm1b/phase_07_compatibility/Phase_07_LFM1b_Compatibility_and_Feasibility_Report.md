# Aşama 7 — İkinci Veri Seti (LFM-1b ve Sosyal Ağ Verisi) Uyumluluk ve Fizibilite Raporu

**Proje:** Socially Enhanced Music Recommendation Using Matrix Factorization  
**Kurum / Ders:** Gazi Üniversitesi — Teknoloji Fakültesi — Bilgisayar Mühendisliği Bölümü — *Sosyal Ağ Analizi ve Güvenliği*  
**Öğrenci:** Yavuz Selim Yılmaz  
**Aşama:** Faz 7 — İkinci Veri Seti Uyumluluk, Kimlik Eşleştirme, Lisans ve Hesaplama Fizibilitesi İncelemesi  
**Durum:** Tamamlandı — **Faz 8 Veri İndirme / Ön İşleme Öncesi Kullanıcı ve ChatGPT Onayı Bekleniyor**  
**İnceleme Tarihi:** 2026-12-14  
**GitHub Repository:** https://github.com/yilmazyavuzselim/Socially-Enhanced-Music-Recommendation  
**Temel Araştırma Sorusu:** *"Kullanıcıların dinleme geçmişine sosyal arkadaşlık bilgisinin eklenmesi müzik öneri performansını iyileştirir mi?"*

> **Çalışma Sınırı ve Faz 7 Durdurma Kuralı Notu:** Bu aşamada büyük boyutlu ham etkileşim arşivi (`2,82 GB`) diske indirilmemiş, hiçbir öneri modeli eğitilmemiş ve birinci veri seti olan **Last.fm HetRec 2011** (Aşama 1–6) kodları veya sonuçları üzerinde hiçbir değişiklik yapılmamıştır. Tüm uyumluluk bulguları resmî HTTP uç noktaları, MD5 sağlama toplamları, hafif kullanıcı/kenar indeksleri ve ilk `2–64 KB` HTTP `Range` akış başlıkları üzerinden **%100 gerçek verilerle** doğrulanmıştır.

---

## 1. Yönetici Özeti ve Temel Uyumluluk Kararı

Ders kapsamında çalışmanın en az iki veri seti üzerinde değerlendirilmesi gereksinimi doğrultusunda önerilen ikinci veri seti **LFM-1b** (`cp.jku.at/datasets/LFM-1b/`) ve ilişkili sosyal arkadaşlık verisi **Last.fm Social Connections** (`zenodo.org/records/5585638`) sistematik olarak incelenmiştir.

1. **Kritik Erişilebilirlik Bulgusu (JKU Ana Sayfası):** Johannes Kepler University (JKU) Linz tarafından barındırılan orijinal `https://www.cp.jku.at/datasets/LFM-1b/` sayfası canlı olarak incelendiğinde, tam `1,08 milyar` dinleme olayını içeren `LFM-1b.zip` arşivinin **lisans kısıtları nedeniyle artık doğrudan indirilemediği** (*"The dataset is not available for download anymore due to license issues"*; `LFM-1b.zip` $\rightarrow$ `HTTP 404`, `drive.jku.at` $\rightarrow$ `HTTP 403`) tespit edilmiştir.
2. **Resmî Açık Erişimli (`CC-BY-4.0`) Çözüm:** Aynı araştırma grubunun (Markus Schedl, Dominik Kowald, Tomislav Đuričić, Eva Zangerle ve Elisabeth Lex) CERN **Zenodo** üzerinde yayımladığı açık erişimli (`CC-BY-4.0`) tüm LFM-1b veri depoları taranmış ve kimlik düzeyinde karşılaştırılmıştır.
3. **Doğrulanmış Tam Uyumlu Eşleşme (`Zenodo 3477842` $\cap$ `Zenodo 5585638`):**
   - **Dinleme Geçmişi Kaynağı:** *Culture-Aware Music Recommendation Dataset / Cultural LFM-1b* (**Zenodo `3477842`**, DOI: `10.5281/zenodo.3477842`, `CC-BY-4.0`, `55.190` LFM-1b kullanıcısı, `351.469.333` ham dinleme olayı, `events.tar.gz` = `2,816 GB`).
   - **Sosyal Ağ Kaynağı:** *Last.fm Social Connections* (**Zenodo `5585638`**, DOI: `10.5281/zenodo.5585638`, `CC-BY-4.0`, `11.792` LFM-1b kullanıcısı arasında `78.989` yönsüz arkadaşlık bağı, `LFM-1b_social.zip` = `1,79 MB`).
   - **Birebir Kimlik ve Ağ Örtüşmesi:** Her iki kaynak da **aynı orijinal LFM-1b tamsayı `user_id` uzayını (`%100,00` eşleşme)** kullanmaktadır. Kesişim kümesinde **`10.389` eşleşen sosyal ağ kullanıcısı** (yayınlanmış sosyal ağın **`%88,10`**'u), en az bir aktif arkadaşı bulunan **`10.144` bağlı kullanıcı** ve **`65.884` geçerli yönsüz arkadaşlık bağı** (tüm sosyal bağların **`%83,41`**'i) yer almaktadır. Bu ölçek, ilk veri setimiz olan HetRec 2011'den (`1.877` aktif kullanıcı, `12.609` bağ) **kullanıcı sayısında `5,53` kat, arkadaşlık bağında `5,23` kat daha büyüktür**.

---

## 2. On Maddelik Zorunlu Teknik Doğrulama Bulguları

### 2.1. LFM-1b Dinleme Geçmişi Verisine Erişim ve İndirilebilirlik
- **Orijinal JKU Sunucusu (`cp.jku.at`):** Canlı HTTP denetiminde sayfa açıkça veri setinin lisans sorunları nedeniyle kaldırıldığını bildirmektedir. Eski arşiv bağlantıları (`LFM-1b.zip`, `LFM-1b_LEs.mat`, `LFM-1b_artists.txt`) `HTTP 404 Not Found`, `tduricic/homophily-lastfm` deposunda referans verilen eski `drive.jku.at` paylaşım bağlantısı ise `HTTP 403 Forbidden` döndürmektedir.
- **Zenodo Açık Erişim Arşivleri:** Buna karşılık CERN Zenodo üzerindeki `Zenodo 3477842` (`events.tar.gz` ve `users.tsv`), `Zenodo 3784765` (`LFM-BeyMS.zip`), `Zenodo 3475975` (`LFM User Groups`) ve `Zenodo 5585638` (`LFM-1b_social.zip`) kayıtlarının tamamı aktif (`HTTP 200` / `206 Partial Content`), doğrudan indirilebilir ve MD5 sağlama toplamlarıyla doğrulanabilir durumdadır.

### 2.2. Gerçek Dosya Yapıları ve Sütun Şemaları
Büyük arşivler indirilmeden `64 KB` HTTP `Range` akış başlığıyla gerçek dosya içerikleri doğrulanmıştır:

| Kaynak ve Dosya | Boyut | Doğrulanan Sütun Şeması ve Ayırıcı | İçerik ve Metodolojik Rol |
| :--- | :--- | :--- | :--- |
| **Zenodo 5585638**<br>`LFM-1b_social_ties.txt` | `1,37 MB`<br>(`78.990` satır) | Sekme (`\t`) ayrılmış başlık:<br>`user1_id \t user2_id` | `78.989` tekil yönsüz arkadaşlık bağı (`0` öz-döngü, `0` kopya). Her yönsüz bağ **tek satır** olarak saklanmıştır; komşuluk matrisi oluşturulurken açıkça `(u,v)` ve `(v,u)` olarak simetrikleştirilmelidir. |
| **Zenodo 5585638**<br>`LFM-1b_users.txt` | `3,82 MB`<br>(`120.323` satır) | Sekme (`\t`) ayrılmış başlık:<br>`user_id \t country \t age \t gender \t playcount \t registered_unixtime` | Orijinal LFM-1b'deki tüm **`120.322`** kullanıcının ana kimlik referans tablosu. *(Yalnızca toplam profil dinleme sayısını içerir; sanatçı bazlı etkileşim içermez.)* |
| **Zenodo 3477842**<br>`users.tsv` | `1,89 MB`<br>(`55.191` satır) | Sekme (`\t`) ayrılmış başlık:<br>`user_id \t country \t age \t gender \t playcount \t registered_unixtime` | Ülke bilgisi bulunan **`55.190`** LFM-1b kullanıcısı (`LFM-1b_users.txt` ile `%100,00` kimlik ve meta-veri uyumu). |
| **Zenodo 3477842**<br>`events.tar.gz` $\rightarrow$ `events.tsv` | `2,82 GB` sıkışık<br>(`13,86 GB` açık) | Sekme (`\t`) ayrılmış başlık:<br>`user_id \t artist_id \t album_id \t track_id \t timestamp`<br>Örnek: `31435741 \t 21 \t 31 \t 53 \t 1370977938` | **`351.469.333`** ham dinleme olayı. `(user_id, artist_id)` bazında olay sayımı yapılarak gerçek tamsayı `play_count(u, a)` ve $\ln(1 + \text{play\_count})$ etkileşim ağırlığı doğrudan elde edilir. |

### 2.3. Kullanıcı Kimliklerinin (`user_id`) Birebir Uyumu
- `Zenodo 5585638` sosyal ağındaki **`11.792` benzersiz kullanıcının tamamı (`11.792 / 11.792 = %100,00`)** orijinal `LFM-1b_users.txt` ana tablosunda mevcuttur (`0` yetim kimlik; kimlik aralığı `384` – `50.967.444`).
- `Zenodo 3477842` (`users.tsv`) içindeki **`55.190` kullanıcının tamamı (`55.190 / 55.190 = %100,00`)** aynı orijinal LFM-1b `user_id` anahtarlarını ve aynı kayıt zaman damgalarını taşımaktadır (ör. `user_id = 384, UK, 35, m, 1035849600`). Ayrıca `events.tsv` başlığındaki ilk kullanıcı (`31435741`), `Zenodo 3475975` ve `Zenodo 3784765` olay dosyalarındaki ilk kullanıcıyla birebir aynıdır. Kimlik eşleşmesi sıfır varsayımla doğrulanmıştır.

### 2.4. Sanatçı Kimliklerinin (`artist_id`) Tutarlılığı ve Kullanılabilirliği
- `Zenodo 3477842` içindeki `events.tsv` dosyasında her dinleme olayı orijinal LFM-1b pozitif tamsayı `artist_id` sütununa sahiptir.
- **Şeffaf Sınırlılık Notu:** JKU ana sunucusundan `LFM-1b_artists.txt` kaldırıldığı için `Zenodo 3477842` paketinde tamsayı `artist_id` değerlerini metin tabanlı sanatçı adlarına (`"Lady Gaga"` vb.) çeviren sözlük dosyası yer almamaktadır.
- **Metodolojik Etkisi:** Üç öneri algoritmamız (*Popularity*, `TruncatedSVD`, *Social MF*) ve tüm değerlendirme metriklerimiz (`Precision@10`, `Recall@10`, `NDCG@10`, `Hit Rate@10`, benzersiz önerilen sanatçı sayısı ve katalog kapsamı) yalnızca ayrık sanatçı kimlikleri (`artist_id` $\leftrightarrow$ `artist_idx`) üzerinde çalışmaktadır. Dolayısıyla metin isimlerinin bulunmaması deneysel doğruluğu **hiçbir biçimde etkilemez**; izlenebilirlik için `artist_name` alanı deterministik olarak `LFM1b_Artist_<artist_id>` biçiminde etiketlenecektir.

### 2.5 & 2.6. Eşleşen Kullanıcı Sayısı, Geçerli Arkadaşlık Bağları ve Aday Karşılaştırması
Zenodo üzerinde açık erişimli olarak bulunan tüm LFM-1b etkileşim alt kümeleri `Zenodo 5585638` sosyal ağıyla kesiştirilmiş ve aşağıdaki kesin sonuçlar elde edilmiştir:

| Açık Erişimli LFM-1b Aday Veri Seti | Toplam Kullanıcı | `LFM-1b` Kimlik Uyumu | Sosyal Ağda Bulunan Kullanıcı | Bağlı Sosyal Kullanıcı ($\text{derece} \ge 1$) | Korunan Yönsüz Arkadaşlık Bağı | Ham `play_count` Üretilebilir mi? | Uygunluk Kararı |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :--- |
| **Cultural LFM-1b (`Zenodo 3477842`)** | **55.190** | **%100,00** | **10.389 (%88,10)** | **10.144** | **65.884 (%83,41)** | **Evet** | **SEÇİLEN BİRİNCİL KAYNAK** |
| *LFM-BeyMS `dataset/` (`Zenodo 3784765`)* | 4.148 | %100,00 | 804 (%6,82) | 302 | 289 (%0,37) | Evet | Reddedildi (çok seyrek sosyal ağ) |
| *LFM User Groups (`Zenodo 3475975`)* | 3.000 | %100,00 | 558 (%4,73) | 160 | 127 (%0,16) | Evet | Reddedildi (yalnızca 127 bağ) |
| *FairRecSys / Inconsistency (`6123879` / `7428435`)* | 3.000 | %100,00 | 558 (%4,73) | 160 | 127 (%0,16) | Hayır (`[1, 1000]` ölçekli) | Reddedildi (ölçeklenmiş + 127 bağ) |
| *DP Implicit (`Zenodo 11549340`)* | 2.999 | %100,00 | 558 (%4,73) | 160 | 127 (%0,16) | Hayır (ikili eşiklenmiş) | Reddedildi (ikili ağırlık + 127 bağ) |

![LFM-1b Aday Veri Setleri ve Sosyal Ağ Topolojisi](figures/fig01_lfm1b_candidates_and_social_topology.png)

**Neden Küçük Rastgele Alt Kümeler (`3.000` veya `4.148` Kullanıcı) Bilimsel Olarak Yetersizdir?** `120.322` kullanıcı içinden sosyal komşuluk gözetilmeden rastgele `3.000` kullanıcı seçildiğinde (`p ≈ 0,025`), bir kenarın iki ucunun da örneklemde kalma olasılığı $p^2 \approx 0,00062$ düzeyine düşmekte ve `78.989` arkadaşlık bağından yalnızca `127` tanesi kalmaktadır. Buna karşılık **`Zenodo 3477842` (`55.190` kullanıcı)** sosyal ağın **`%88,10`'unu (`10.389` kullanıcı)** ve arkadaşlık bağlarının **`%83,41`'ini (`65.884` yönsüz bağ)** eksiksiz korumaktadır.

### 2.7. Eşleşen Popülasyonun Temsil Gücü ve Topolojik Yapısı
`Zenodo 3477842` $\cap$ `Zenodo 5585638` kesişimindeki **`10.389` eşleşen kullanıcının** ağ özellikleri anlamlı ve güçlü bir sosyal öneri deneyi için son derece uygundur:
- **Bağlı Kullanıcılar (`10.144` kullanıcı, $\text{derece} \ge 1$):** Kullanıcı başına yönsüz arkadaş sayısı ortalaması **`12,99`** (HetRec 2011'deki `13,44` ile yüksek yapısal benzerlik), medyanı `4`, `%90` yüzdelik dilimi `36`, maksimumu `226`'dır.
- **Dev Bağlı Bileşen (Giant Connected Component):** `10.144` bağlı kullanıcının **`8.689`'u (`%85,66`)** tek bir dev bağlı bileşen içinde yer almaktadır.
- **C3 Arkadaş Sayısı Alt-Grupları (`N = 10.389`):**
  - `1–3 arkadaş`: **`4.797` kullanıcı (`%46,17`)**
  - `4–15 arkadaş`: **`3.315` kullanıcı (`%31,91`)**
  - `16+ arkadaş`: **`2.032` kullanıcı (`%19,56`)**
  - `Kullanılabilir sosyal sinyali olmayan (0 aktif arkadaş)`: **`245` kullanıcı (`%2,36`)** — `Zenodo 5585638` içinde yer alıp arkadaşları ülke/Spotify filtresi dışında kalan bu `245` kullanıcı, C2 güvenli geri dönüş (*graceful fallback to MF*) kuralının doğal kontrol alt grubunu oluşturmaktadır.

### 2.8. Lisans ve Akademik Araştırma Kullanım Koşulları
- Hem **`Zenodo 5585638`** (Đuričić vd., 2021) hem de **`Zenodo 3477842`** (Zangerle, 2019), CERN Zenodo üzerinde **`Creative Commons Attribution 4.0 International (CC-BY-4.0)`** açık lisansıyla (`access_right: open`) yayımlanmıştır.
- Bu lisans; akademik araştırmalarda indirme, işleme, türetilmiş istatistik/model sonuçları yayımlama ve yeniden üretilebilir betikler paylaşma hakkını kaynaklara uygun akademik atıf yapılması koşuluyla açıkça tanımaktadır. Boyut ve veri yönetimi kuralları gereği ham arşivler GitHub deposuna yüklenmeyecektir.

### 2.9. Depolama, Bellek, İşleme Süresi ve Bilimsel Kohort (Alt-Küme) Stratejisi

#### A. Neden `44.801` Taranmamış (Uncrawled) Kullanıcı Yerine `10.389` Eşleşen Sosyal Kohort (`U_matched`) Kullanılmalıdır?
`Zenodo 5585638` oluşturulurken Đuričić vd. (2021) `120.322` kullanıcının tamamını taramamış, LFM-1b tohum düğümlerinden başlayan **2-adımlı BFS (Breadth-First Search)** örneklemesiyle **`11.792` kullanıcılık** sosyal ağı toplamıştır. Dolayısıyla `Zenodo 3477842` içindeki kalan `44.801` kullanıcının sosyal dosyada görünmemesi, bu kullanıcıların Last.fm'de arkadaşı olmadığı anlamına **gelmez**; sosyal komşuluklarının hiç sorgulanmadığı (*unobserved / missing social graph*) anlamına gelir. Taranmamış `44.801` kullanıcıyı değerlendirmeye katmak, kullanıcıların `%81`'inde sosyal skoru yapay olarak sıfırlayarak *Social MF* yöntemini yapay biçimde saf MF'ye indirgeyecektir.

Buna karşılık **`U_matched = Users(Zenodo 3477842) ∩ SocialNodes(Zenodo 5585638)` (`10.389` kullanıcı, `65.884` arkadaşlık bağı)** kohortu:
1. Test performansından tamamen bağımsız, **%100 deterministik ve rastgele örnekleme gerektirmeyen** bir tanıma sahiptir;
2. Yayınlanmış LFM-1b sosyal ağının `%88,10`'unu hiçbir keyfî küçültme yapmadan tam ölçekte korur;
3. Her üç öneri yöntemi (*Popularity*, *MF*, *Social MF*) için birebir aynı kullanıcı evrenini sunar.

#### B. Akışsal (Streaming) Ön İşleme ve Bellek Bütçesi
`events.tar.gz` (`2,816 GB`) diske `13,86 GB` olarak açılmadan Python `tarfile.open(..., mode="r|gz")` ile **tek geçişli akışsal (streaming)** biçimde okunacaktır:
- Yalnızca `user_id ∈ U_matched` (`10.389` elemanlı `set`, `< 1 MB` RAM) koşulunu sağlayan satırlar bellekte `(user_id, artist_id) -> play_count` sözlüğünde toplanacaktır.
- Tahmini çalışma süresi ve bellek gereksinimi (`src/lfm1b/compatibility.py` ile hesaplanmıştır):

| Kaynak Kalemi | Orta Senaryo (`180.000` Sanatçı, `4,5M` Etkileşim) | Üst Sınır Senaryosu (`300.000` Sanatçı, `7,5M` Etkileşim) | Açıklama |
| :--- | ---: | ---: | :--- |
| İndirilecek Sıkıştırılmış Ham Veri | `2,82 GB` | `2,82 GB` | `events.tar.gz` + `users.tsv` + `LFM-1b_social.zip` |
| Seyrek Etkileşim Matrisi (`CSR float64`) | `54,04 MB` | `90,04 MB` | `log1p(play_count)` ağırlıklı `R_train` |
| Arkadaşlık Matrisleri (`A` + `A_tilde` CSR) | `3,25 MB` | `3,25 MB` | `10.389 × 10.389`, `131.768` simetrik kayıt |
| `TruncatedSVD` Faktörleri ($k_{\max}=100$) | `152,31 MB` | `248,31 MB` | $U_k \Sigma_k$ ve $V_k^T$ yoğun faktör matrisleri |
| Yığın (Batch=256) Skorlama Tamponu | `1.105,92 MB` | `1.843,20 MB` | MF + NormMF + NormSocial (`3 × 256 × |I_train| × 8B`) |
| **Toplam Tepe Çalışma Belleği (RAM)** | **`1.315,52 MB` (`~1,32 GB`)** | **`2.184,80 MB` (`~2,18 GB`)** | Standart yerel PC ve Colab CPU (`12,7 GB` RAM) içinde çok güvenli |
| *Kaçınılan Tam Yoğun Matris Belleği* | *`14.960,16 MB` (`~14,96 GB`)* | *`24.933,60 MB` (`~24,93 GB`)* | `batch_size = 256` sayesinde hiç oluşturulmaz |

### 2.10. Üç Öneri Yönteminin Adil Uygulanabilirliği ve HetRec 2011 ile Metodolojik Uyum

| Metodolojik Bileşen | 1. Veri Seti: HetRec 2011 (Tamamlandı) | 2. Veri Seti: LFM-1b (`Zenodo 3477842 ∩ 5585638` — Önerilen Faz 8–9) | Uyum Durumu |
| :--- | :--- | :--- | :--- |
| **Aktif Kullanıcı Eşiği (K1)** | `min_interactions >= 5` benzersiz sanatçı (`1.877` kullanıcı) | `min_interactions >= 5` benzersiz sanatçı (`10.389` eşleşen kullanıcı içinden) | **Birebir Aynı** |
| **Etkileşim Ağırlığı** | `log1p(weight)` (toplam dinleme sayısı) | `log1p(play_count)` (`events.tsv` üzerinden toplam olay sayısı) | **Birebir Aynı** |
| **Dış Eğitim / Test Ayrımı (C1)** | Kullanıcı bazlı `%80 / %20`, `seed_u = 42 + userID` | Kullanıcı bazlı `%80 / %20`, `seed_u = 42 + userID` | **Birebir Aynı** |
| **İç Doğrulama Ayrımı (K3)** | `outer_train` üzerinde `%80 / %20`, `seed_val = 10042 + userID` | `outer_train` üzerinde `%80 / %20`, `seed_val = 10042 + userID` | **Birebir Aynı** |
| **Aday Sözlüğü ve Cold-Start (K2)** | Yalnızca `outer_train` sanatçıları; warm birincil + cold ayrı rapor | Yalnızca `outer_train` sanatçıları; warm birincil + cold ayrı rapor | **Birebir Aynı** |
| **Arkadaşlık Temsili (K5)** | Yönsüz simetrik `A`, satır-normalize `A_tilde`, sıfır köşegen | Tek satırlı bağlardan açıkça simetrikleştirilmiş `A` ve satır-normalize `A_tilde` | **Birebir Aynı** |
| **Yöntem 1 (Popularity — K4)** | `unique_listeners_train` $\rightarrow$ $\sum \text{log1p}$ $\rightarrow$ `artist_idx` | `unique_listeners_train` $\rightarrow$ $\sum \text{log1p}$ $\rightarrow$ `artist_idx` | **Birebir Aynı** |
| **Yöntem 2 (`TruncatedSVD`)** | `k ∈ {16, 32, 50, 64, 100}`, `random_state=42`, doğrulama `NDCG@10` | `k ∈ {16, 32, 50, 64, 100}`, `random_state=42`, doğrulama `NDCG@10` | **Birebir Aynı** |
| **Yöntem 3 (Social MF — K5/C2)** | Dondurulmuş MF + `(A_tilde @ R_train)` skor birleştirme, `14` aday $\alpha$ | Dondurulmuş MF + `(A_tilde @ R_train)` skor birleştirme, `14` aday $\alpha$ | **Birebir Aynı** |
| **Değerlendirme ve İstatistik** | `P@10`, `R@10`, `NDCG@10`, `HR@10`, Kapsam, Bootstrap, Wilcoxon, C3 | `P@10`, `R@10`, `NDCG@10`, `HR@10`, Kapsam, Bootstrap, Wilcoxon, C3 | **Birebir Aynı** |

---

## 3. Bilimsel Sınırlılıklar ve Genellenebilirlik Çerçevesi

1. **Aynı Platform Kökeni (Last.fm):** Hem HetRec 2011 hem de LFM-1b, Last.fm platformundan türetilmiştir. Dolayısıyla iki veri seti arasındaki karşılaştırma, farklı müzik platformlarına (Spotify, Apple Music vb.) evrensel genelleme kanıtı olarak değil, **farklı dönem ve ölçekteki iki ayrı Last.fm veri kümesi arasında bulguların tutarlılık analizi** olarak yorumlanacaktır.
2. **Ülke ve Spotify Parça Eşleşmesi Filtresi (`Zenodo 3477842`):** *Cultural LFM-1b* veri seti, orijinal LFM-1b'de ülke bilgisi bulunan kullanıcıları ve Spotify akustik özellikleriyle eşleşen parçaları kapsamaktadır; ayrıca `Zenodo 5585638` sosyal ağı 2-adımlı BFS örneklemesine dayanmaktadır.
3. **HetRec 2011 `50` Sanatçı Tavanına Kıyasla Doğal Uzun Geçmiş Farkı:** HetRec 2011'de kullanıcıların `%96,67`'si en çok dinlenen `50` sanatçıyla sınırlandırılmışken, LFM-1b ham dinleme olaylarından toplulaştırıldığı için kullanıcı başına çok daha geniş bir sanatçı geçmişi ve daha büyük bir `%20` test ilgili kümesi ($|T_u|$) barındıracaktır. Bu yapısal fark Aşama 10 veri setleri arası karşılaştırmada ham metrik büyüklükleri yorumlanırken açıkça dikkate alınacaktır.

---

## 4. Faz 8'e Geçiş İçin Onay Bekleyen Karar Noktaları (STOP GATE)

Bölüm 13 onay kapısı kuralı uyarınca çalışma bu noktada durdurulmuştur. Aşağıdaki üç karar onaylandığında **Faz 8 (İkinci Veri Setinin İndirilmesi, Akışsal Ön İşlemesi ve Bölünmesi)** başlatılacaktır:

1. **Veri Kaynağı Eşleşmesi Onayı:** Orijinal JKU `LFM-1b.zip` bağlantısının lisans nedeniyle kapalı olması sebebiyle, aynı yazar grubunun resmi açık erişimli (`CC-BY-4.0`) **`Zenodo 3477842` (*Cultural LFM-1b*) + `Zenodo 5585638` (*Last.fm Social Connections*)** ikilisinin ikinci veri seti olarak kullanılması.
2. **Deterministik Sosyal Kohort Onayı:** Taranmamış kullanıcı gürültüsü katmadan ve keyfî küçültme yapmadan, iki kaynağın tam kesişimi olan **`U_matched = 10.389` LFM-1b sosyal ağ kullanıcısı (`65.884` yönsüz arkadaşlık bağı; K1 `min_interactions >= 5` filtresi uygulanarak)** üzerinde deneylerin yürütülmesi.
3. **Aday Sanatçı Sözlüğü Politikası Onayı:** HetRec 2011 (Karar K2) ile tam tutarlılık için dış eğitim verisinde görülen tüm sanatçıların (`min_train_listeners >= 1`) `I_train` sözlüğünde korunması (yalnızca gerçek `|I_train|` boyutu bellek/çalışma süresinde beklenmedik bir darboğaz yaratırsa raporlanarak değerlendirilmesi).
