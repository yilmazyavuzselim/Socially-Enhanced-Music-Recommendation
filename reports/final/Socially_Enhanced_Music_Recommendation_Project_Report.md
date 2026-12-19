# Sosyal Ağ Bilgisini Kullanarak Müzik Öneri Sistemlerinin İyileştirilmesi: Matris Faktörizasyonu ve Sosyal Tercihlerin İki Veri Kümesi Üzerinde Karşılaştırmalı Analizi

**Kurum:** Gazi Üniversitesi — Teknoloji Fakültesi — Bilgisayar Mühendisliği Bölümü  
**Ders:** BMT5241 — Sosyal Ağ Analizi ve Güvenliği  
**Hazırlayan:** Yavuz Selim Yılmaz (`26833301026`)  
**GitHub Deposu:** https://github.com/yilmazyavuzselim/Socially-Enhanced-Music-Recommendation  

---

## Özet

Bu çalışmada, kullanıcıların geçmiş müzik dinleme kayıtlarına ek olarak çevrim içi arkadaşlık ağından elde edilen sosyal tercih bilgisinin Top-10 müzik öneri başarımını artırıp artırmadığı iki farklı ölçekteki Last.fm veri kümesi üzerinde deneysel olarak incelenmiştir. Araştırmada üç öneri yaklaşımı ortak ve veri sızıntısından arındırılmış bir protokol altında karşılaştırılmıştır: (1) Popülerlik Tabanlı Öneri (Popularity-Based Recommendation), (2) log1p dönüşümlü seyrek kullanıcı–sanatçı matrisi üzerinde Tekil Değer Ayrışımı uygulayan Matris Faktörizasyonu (TruncatedSVD) ve (3) eğitilmiş aynı Matris Faktörizasyonu modelini hiç değiştirmeden aktif arkadaşların eğitim dinleme tercihleriyle sıralama aşamasında birleştiren Sosyal Ağ Destekli Matris Faktörizasyonu (Socially Enhanced Matrix Factorization). Hiperparametreler dış test verisine erişilmeksizin yalnızca iç doğrulama kümesinde seçilmiş; birincil değerlendirme warm-start test etkileşimleri üzerinde Precision@10, Recall@10, NDCG@10 (birincil karar ölçütü), Hit Rate@10 ve katalog kapsamı (catalog coverage) metrikleriyle yürütülmüştür.

İlk veri kümesi olan Last.fm HetRec 2011 (1.875 değerlendirme kullanıcısı, 15.304 aday sanatçı, kullanıcı başına 50 sanatçı profil sınırı; seçilen k* = 16, α* = 0,75) üzerinde Matris Faktörizasyonu popülerlik taban çizgisine kıyasla NDCG@10 değerini 0,081573'ten 0,210075'e (+%157,53) taşımış; sosyal skor birleştirmesi ise standart Matris Faktörizasyonuna göre NDCG@10'u 0,218773'e (+0,008698; +%4,14; %95 bootstrap güven aralığı [+0,005798, +0,011660]; Wilcoxon p = 4,8441×10⁻⁸; Cohen's dz = 0,1354) ve önerilen tekil sanatçı sayısını 264'ten 615'e (+%132,95) yükseltmiştir. İkinci veri kümesi olan LFM-1b (351,47 milyon ham dinleme olayından hazırlanan 10.369 değerlendirme kullanıcısı, 175.883 aday sanatçı, 65.802 arkadaşlık kenarı; seçilen k* = 64, α* = 0,95) üzerinde ise kişisel Matris Faktörizasyonu popülerlik yaklaşımına göre NDCG@10'u 0,108585'ten 0,427694'e (+%293,88) çıkarmış; ancak sosyal skor birleştirmesi 0,427097 (-0,000597; -%0,14; %95 GA [-0,001126, -0,000091]; Wilcoxon p = 0,0350; Cohen's dz = -0,0220) ile ihmal edilebilir düzeyde negatif bir fark üretmiştir. Bulgular, kişisel dinleme geçmişinin her iki veri kümesinde de ana başarım kaynağı olduğunu; sıralama aşamasındaki doğrusal sosyal birleştirmenin ise sınırlı kullanıcı profillerine sahip HetRec 2011'de mütevazı fakat anlamlı bir katkı sağlarken, geniş etkileşim geçmişli LFM-1b'de pratik bir performans artışı üretmediğini göstermektedir.

**Anahtar Kelimeler: **Müzik Öneri Sistemleri, Matris Faktörizasyonu (TruncatedSVD), İşbirlikçi Filtreleme (Collaborative Filtering), Sosyal Ağ Analizi, Skor Birleştirme (Score Fusion), Last.fm HetRec 2011, LFM-1b, Top-N Sıralama Değerlendirmesi.


## 1. Giriş

Çevrim içi müzik platformları milyonlarca kayıt ve yüz binlerce sanatçıdan oluşan katalogları kullanıcılara anlık olarak sunmaktadır. Ancak seçenek evreninin bu ölçüde büyümesi, dinleyicilerin kendi zevklerine hitap eden yeni sanatçıları bulmasını zorlaştıran bilgi aşırı yüklenmesi (information overload) sorununu doğurur [1], [13]. Müzik öneri sistemleri (music recommender systems), her kullanıcının geçmiş etkileşimlerinden hareketle aday sanatçı kataloğunu kişiselleştirilmiş bir öncelik sırasına dizerek hem dinleyici memnuniyetini desteklemekte hem de popüler ana akım dışında kalan uzun kuyruk (long-tail) sanatçılarının görünürlüğünü artırmaktadır [1], [17].

Müzik alanında kullanıcı geri bildirimleri çoğunlukla açık puanlama (explicit rating) biçiminde değil, bir sanatçının zaman içinde kaç kez dinlendiğini gösteren örtük geri bildirim (implicit feedback / play count) biçiminde toplanır [2], [17]. İşbirlikçi filtreleme (collaborative filtering) ailesinin temel yöntemlerinden biri olan Matris Faktörizasyonu (Matrix Factorization — MF), yüksek boyutlu ve büyük bölümü gözlemlenmemiş kullanıcı–sanatçı etkileşim matrisini düşük boyutlu gizil faktör (latent factor) uzayında temsil ederek birlikte dinleme örüntülerinden tahmin üretir [1]. Bununla birlikte gerçek müzik veri kümelerinde matris seyrekliğinin (sparsity) %99,7'nin üzerinde seyretmesi ve dinleme sayılarının birkaç popüler sanatçıda aşırı yoğunlaşan sağa çarpık yapısı, yalnızca bireysel geçmişe dayanan modellerin özellikle dar profilli kullanıcılarda sıralama ayrım gücünü kısıtlar.

Sosyal ağ analizi (social network analysis) bakış açısıyla, platform üzerindeki kullanıcılar arası arkadaşlık bağlantıları bireysel dinleme matrisini destekleyebilecek ikincil bir bilgi kaynağıdır. Sosyal ağlarda benzer beğenilere sahip bireylerin birbirleriyle bağlantı kurma eğilimini ifade eden homofili (homophily) olgusu nedeniyle, bir kullanıcının arkadaş çevresinde yoğun biçimde dinlenen sanatçıların hedef kullanıcı için de anlamlı adaylar içermesi beklenir [3], [4], [20]. Nitekim bu projenin ilk keşifsel aşamasında Last.fm HetRec 2011 sosyal ağı incelendiğinde, bağlı arkadaş çiftleri arasındaki betimsel sanatçı Jaccard benzerliğinin (0,1026; ortalama 8,75 ortak sanatçı) rastgele arkadaş olmayan kullanıcı çiftlerine (0,0237; ortalama 2,16 ortak sanatçı) kıyasla 4,33 kat daha yüksek olduğu gözlenmiştir.

Son yıllarda sosyal öneri literatürü çok katmanlı Graf Evrişim Ağları (Graph Convolutional Networks — GCN), polinom spektral filtreler ve öz-denetimli kontrastif öğrenme mimarileri üzerine yoğunlaşmıştır [5], [7]–[11]. Ancak hem kişisel etkileşim grafını hem de sosyal ağ grafını uçtan uca ortak eğiten derin modellerde, elde edilen başarım farkının ne kadarının temsil öğrenme kapasitesinden, ne kadarının ise doğrudan arkadaşlık bilgisinden geldiğini ayırt etmek kolay değildir. Üstelik sosyal ağdaki her arkadaşlık bağı müzik zevki uyumu taşımadığından, seçici olmayan sosyal bilgi aktarımı özellikle zengin kişisel geçmişe sahip kullanıcılarda sıralama gürültüsü (social noise) yaratabilmektedir [8], [14], [15]. Bu çalışma, temel Matris Faktörizasyonu modelini sabit tutarak sosyal arkadaşlık bilgisinin sıralama aşamasındaki saf ilave katkısını iki farklı ölçekteki Last.fm veri kümesi üzerinde sınamakta ve sosyal bilginin hangi koşullarda faydalı, hangi koşullarda ise sınırlı kaldığını deneysel olarak ortaya koymaktadır.


## 2. Araştırma Sorusu ve Çalışmanın Amacı

Çalışmanın temel amacı, kullanıcıların geçmiş dinleme davranışlarından öğrenilen Matris Faktörizasyonu skorlarına arkadaşlık ağından elde edilen sosyal tercih skorlarının eklenmesinin Top-10 müzik öneri performansını anlamlı biçimde iyileştirip iyileştirmediğini kontrollü ve tekrarlanabilir bir deney düzeniyle ölçmektir. Araştırmanın merkezindeki soru aşağıdaki biçimde tanımlanmıştır:


> `Araştırma Sorusu: "Kullanıcıların arkadaşlık ilişkilerinden elde edilen sosyal bilgi, yalnızca kullanıcıların geçmiş müzik dinleme davranışlarına dayanan öneri sistemlerine kıyasla öneri performansını artırıyor mu?"`  **(AS-1)**

Bu araştırma sorusunu karıştırıcı değişkenlerden (confounding factors) arındırarak yanıtlayabilmek için çalışma üç temel tasarım ilkesi üzerine kurulmuştur:

- **Kademeli Üç Yöntemli Karşılaştırma: **Kişiselleştirme içermeyen Popülerlik Tabanlı Öneri (Yöntem 1) genel popülerlik eğiliminin taban başarımını ölçer. Yalnızca kullanıcı–sanatçı dinleme matrisiyle eğitilen TruncatedSVD Matris Faktörizasyonu (Yöntem 2) bireysel dinleme geçmişinin katkısını nicelleştirir. Sosyal Ağ Destekli Matris Faktörizasyonu (Yöntem 3) ise yeni bir gizil faktör modeli eğitmek yerine Yöntem 2'nin dondurulmuş skorlarını koruyup arkadaş tercihlerini sıralama aşamasında ekleyerek sosyal bilginin marjinal etkisini doğrudan izole eder.
- **İki Farklı Ölçekli Veri Kümesinde Doğrulama: **Tek bir küçük veri kümesinden elde edilen bulguların yapısal kırılganlığını aşmak amacıyla aynı araştırma sorusu ve aynı üç yöntem hem orta ölçekli Last.fm HetRec 2011 (1.875 değerlendirme kullanıcısı, 15.304 aday sanatçı) [16] hem de büyük ölçekli LFM-1b (10.369 değerlendirme kullanıcısı, 175.883 aday sanatçı, 351,47 milyon ham dinleme olayından türetilmiş etkileşim matrisi) [17]–[19] üzerinde birebir aynı deney protokolüyle değerlendirilmiştir.
- **İstatistiksel Anlamlılık ve Pratik Etki Büyüklüğü Ayrımı: **Özellikle N = 10.369 gibi geniş örneklemlerde çok küçük ortalama farklar dahi düşük p-değerleri üretebildiğinden, kullanıcı bazlı eşleştirilmiş analizlerde yalnızca Wilcoxon işaretli sıra testi p-değeri ve 10.000 tekrarlı bootstrap %95 güven aralığı değil, standartlaştırılmış etki büyüklükleri (Cohen's dz ve rank-biserial r) ile iyileşen, aynı kalan ve kötüleşen kullanıcı oranları birlikte raporlanmıştır.

## 3. İlgili Çalışmalar ve Literatür İncelemesi

Çalışmanın kavramsal çerçevesi, dönem başında Kitchenham ve Charters [6] kılavuzuna uygun olarak kar topu (snowballing) tekniğiyle yürütülen Sistematik Literatür Taraması (SLR) bulgularına dayanmaktadır. Taramada Lu ve Chen'in [7] Last.fm HetRec 2011 üzerinde değerlendirilen SocialJGCF makalesi başlangıç noktası olarak alınmış; geriye doğru atıf takibiyle matris faktörizasyonu ve sosyal sıralama klasikleri [1]–[5], ileriye doğru taramayla ise 2024–2026 döneminde yayımlanan güncel sosyal öneri çalışmaları [8]–[15] incelenmiştir.

İşbirlikçi filtrelemenin temelini oluşturan Matris Faktörizasyonu yaklaşımlarında Koren vd. [1], seyrek etkileşim matrislerinin düşük ranklı kullanıcı ve öğe vektörlerinin iç çarpımıyla temsil edilmesinin komşuluk yöntemlerine kıyasla daha yüksek genelleme sağladığını göstermiştir. Örtük geri bildirim senaryolarında puan hatası yerine sıralama başarımının hedeflenmesi gerektiğini ortaya koyan Rendle vd. [2] BPR ölçütünü tanımlamış; Jamali ve Ester [3] (SocialMF) güven yayılımını gizil faktör düzenlileştirmesine katarken, Zhao vd. [4] (SBPR) arkadaşların tükettiği öğelerin görülmemiş öğelere kıyasla daha yüksek sıralama önceliği taşıdığı varsayımını kurumsallaştırmıştır. Graf tabanlı dönemde He vd. [5] (LightGCN), doğrusal olmayan dönüşümleri kaldırarak komşuluk toplama işleminin işbirlikçi filtrelemedeki esas taşıyıcı mekanizma olduğunu göstermiştir.

Güncel sosyal öneri literatürü (2024–2026) bizim deneysel tasarımımızı doğrudan ilgilendiren üç kritik bulgu sunmaktadır. İlk olarak, kişisel etkileşim sinyali ile sosyal ağ sinyalini ayrı kanallarda hesaplayıp karar aşamasında doğrusal olarak kaynaştıran mimariler güçlü sonuçlar üretmektedir: Lu ve Chen [7] (SocialJGCF) ile Duan vd. [9] (SSGCL), etkileşim ve sosyal grafları bağımsız işleyip son katmanda ağırlıklı toplamla birleştirmiştir. Sheng ve Wei [11] (HS-SocialRec) ile Li vd. [10] (SHLKR) ablasyon analizlerinde en belirleyici iki bilgi kaynağının bireysel etkileşim geçmişi ve birinci derece sosyal komşuluk olduğunu doğrulamıştır. İkinci olarak, sosyal ağ bağlantıları homojen değildir: Duan vd. [8] (SVE-CF), Last.fm üzerinde her arkadaşın benzer müzik zevki taşımadığını göstererek gürültülü komşuların elenmesiyle NDCG@10'da %4,90 iyileşme elde etmiş; Li vd. [14] (PDDSR) farklı ölçekli puan kanalları birleştirilirken kullanıcı bazlı ölçek kalibrasyonunun zorunlu olduğunu vurgulamış; Tian vd. [15] (HR-DCDN) ise çok katmanlı sosyal yayılımın bireysel tercih özgüllüğünü seyrelttiğini (aşırı yumuşama) raporlamıştır. Üçüncü olarak, Aly vd. [13] (RAG-Rec) hafif işbirlikçi sıralayıcıların yüksek hesaplama maliyetli modellere karşı rekabetçiliğini, Lu vd. [12] ise çevrim dışı model eğitimi ile hızlı çevrim içi skorlama ayrımının ölçeklenebilirlik avantajını ortaya koymuştur. Ayrıca LFM-1b sosyal ağını yayımlayan Đuričić vd. [20], Last.fm arkadaşlık ağında müzik çeşitliliği açısından homofili gözlenmekle birlikte kullanıcıların keşif eğilimlerinin bireysel profil derinliğine göre belirgin biçimde farklılaştığını göstermiştir. Tablo 1, incelenen çalışmaları ve projemizle olan metodolojik bağlarını özetlemektedir.


**Tablo 1. Projede İncelenen Temel Literatür Çalışmalarının Karşılaştırmalı Özeti**

| Kaynak | Yöntem / Mimari | Veri Kümeleri | Metrikler | Temel Bulgu ve Çalışmamızla İlişkisi |
| --- | --- | --- | --- | --- |
| Koren vd., 2009 [1] | Matris Faktörizasyonu (SVD) | Netflix Prize | RMSE | Düşük ranklı kullanıcı–öğe gizil faktör temsilinin kuramsal temeli (Yöntem 2). |
| Jamali ve Ester, 2010 [3] | SocialMF (Güven Yayılımlı MF) | Epinions | RMSE | Sosyal komşuluk bilgisinin özellikle dar/seyrek profilli kullanıcılarda fayda sağladığını gösterir. |
| Zhao vd., 2014 [4] | SBPR (Sosyal Sıralama) | Epinions, Ciao, Delicious | AUC, NDCG | Arkadaşların etkileşimde bulunduğu öğelerin Top-N aday sıralamasındaki rolünü temellendirir. |
| He vd., 2020 [5] | LightGCN (Doğrusal Graf CF) | Gowalla, Yelp2018, Amazon | Recall@20, NDCG@20 | Ağırlıklı komşuluk toplama işleminin karmaşık doğrusal olmayan katmanlardan daha etkili olduğunu kanıtlar. |
| Đuričić vd., 2021 [20] | LFM-1b Sosyal Homofili Analizi | Last.fm LFM-1b Sosyal Ağı | Çeşitlilik, Homofili | LFM-1b arkadaşlık ağını tanıtarak sosyal benzerlik ile bireysel dinleme çeşitliliği ilişkisini inceler. |
| Lu ve Chen, 2024 [7] | SocialJGCF (Polinom Graf CF) | Last.fm HetRec 2011, Epinions | P@10, R@10, NDCG@10 | SLR çekirdek makalesi; etkileşim ve sosyal kanalların doğrusal ağırlıklı birleştirilmesini destekler. |
| Duan vd., 2024 [8] | SVE-CF (Görünüm Seçici GCN) | Last.fm, Yelp, Douban | P@10, R@10, NDCG@10 | Last.fm'de NDCG@10 +%4,90; her arkadaşlık bağının ortak zevk taşımadığını (sosyal gürültü) gösterir. |
| Duan vd., 2024 [9] | SSGCL (Ayrık Sosyal Kontrastif) | Last.fm, Yelp, Douban-book | Recall, NDCG@10/20 | Kişisel ve sosyal sinyalleri ayrı işleyip karar aşamasında birleştirmenin gürültüyü sınırladığını doğrular. |
| Sheng ve Wei, 2025 [11] | HS-SocialRec (Zor Negatif GCN) | Last.fm, Ciao, Douban | P@10, R@10, NDCG@10 | Sosyal ağ yoğunluğu etkileşim yoğunluğundan yüksek olduğunda sosyal bilginin katkısının arttığını gösterir. |
| Li vd., 2026 [14] | PDDSR (Yanlılık/Gürültü Giderme) | Ciao, Epinions | MAE, RMSE | Farklı kaynaklardan gelen skorlar birleştirilirken kullanıcı bazlı ölçek kalibrasyonu gereğini ortaya koyar. |
| Tian vd., 2026 [15] | HR-DCDN (Kontrollü Difüzyon) | Ciao, Epinions | RMSE, MAE | Çok adımlı yayılımın kişisel zevki bastırma riskine karşı 1-adımlı doğrudan arkadaş ortalamasını destekler. |
| Bu Çalışma (2026) | Popülerlik vs. TruncatedSVD vs. Dondurulmuş MF + Sosyal Skor Birleştirme | Last.fm HetRec 2011 (N=1.875) ve LFM-1b (N=10.369) | P@10, R@10, NDCG@10, HR@10, Kapsam | Modeli yeniden eğitmeden sosyal katkıyı izole eder: HetRec'te +%4,14 NDCG@10, LFM-1b'de -%0,14 (pratik nötrlük). |

*Not: Tabloda yalnızca çalışma kapsamında gerçek metni ve üst verisi doğrulanmış akademik yayınlar yer almaktadır.*


## 4. Kullanılan Veri Kümeleri

Sosyal arkadaşlık bilgisinin öneri başarımına etkisinin yalnızca tek bir veri kümesinin örnekleme yapısına bağlı kalmaması için deneyler aynı platformdan (Last.fm) derlenmiş ancak kullanıcı ölçeği, katalog büyüklüğü, profil derinliği ve sosyal ağ örneklemesi bakımından birbirinden belirgin biçimde ayrılan iki açık akademik veri kümesi üzerinde yürütülmüştür. Her iki veri kümesinin de Last.fm kaynaklı olması, yöntemlerin aynı müzik dinleme ekosistemi içinde farklı veri rejimleri altında karşılaştırılmasını sağlamakta; buna karşılık sonuçların Last.fm dışındaki farklı müzik veya sosyal medya platformlarına doğrudan genellenemeyeceği başlangıçtan itibaren dikkate alınmaktadır.


### 4.1. Birinci Veri Kümesi: Last.fm HetRec 2011

İlk veri kümesi, ACM RecSys 2011 kapsamındaki HetRec çalıştayında Cantador vd. [16] tarafından yayımlanan hetrec2011-lastfm-2k paketidir (resmî kaynak: https://grouplens.org/datasets/hetrec-2011/). Paketin resmî readme.txt belgesine göre kullanıcı kimlikleri anonimleştirilmiş olup veri seti ticari olmayan akademik araştırma kullanımı (non-commercial use) için açık olarak sunulmaktadır. Paketteki altı dosyadan çalışmamızın problem tanımıyla doğrudan ilgili üç çekirdek tablo kullanılmış; kullanıcı etiketleme geçmişini içeren tags.dat, user_taggedartists.dat ve user_taggedartists-timestamps.dat dosyaları içerik/etiket tabanlı ek öznitelik karıştırmamak amacıyla kapsam dışı bırakılmıştır:

- **artists.dat: **17.632 sanatçının benzersiz kimlik (id) ve metinsel sanatçı adı (name) kataloğunu içerir.
- **user_artists.dat: **1.892 kullanıcı ile 17.632 sanatçı arasındaki 92.834 tekil dinleme kaydını ve ham dinleme sayılarını (weight) içerir (matris seyrekliği %99,7217). Ham dinleme sayıları 1 ile 352.698 arasında değişmekte olup çarpıklık katsayısı 43,27'dir. Veri kümesinin en kritik yapısal özelliği, derleme sırasında kullanıcı başına en çok dinlenen ilk 50 sanatçının alınmış olması nedeniyle kullanıcıların %96,67'sinin (1.829 / 1.892) tam olarak 50 sanatçı kaydına sahip olmasıdır.
- **user_friends.dat: **Kullanıcılar arasındaki 25.434 yönlü satırdan oluşan, %100 çift yönlü (simetrik), öz-döngüsüz (0 self-loop) 12.717 tekil yönsüz arkadaşlık bağını içerir (kullanıcı başına ortalama 13,44 arkadaş).
En az 5 sanatçı etkileşimine sahip kullanıcıları koruyan K1 ön işleme kuralı sonrasında 1.877 aktif kullanıcı (%99,21 koruma), 92.801 etkileşim ve aktif kullanıcılar arasında 12.609 yönsüz arkadaşlık bağı elde edilmiştir. Kullanıcı bazlı %80 / %20 deterministik dış ayrım sonucunda 74.239 dış eğitim (outer_train; 15.304 aday sanatçı) ve 18.562 dış test (outer_test) etkileşimi oluşmuştur. Dış test etkileşimlerinin 16.127'si (%86,88) eğitim sözlüğünde yer alan warm-start sanatçılara, 2.435'i (%13,12; 2.313 sanatçı) ise eğitimde hiç görülmemiş cold-start sanatçılara aittir. Tüm test etkileşimleri cold-start sanatçılara denk gelen 2 aktif kullanıcı (original_userID = 745 ve 1847) üç yöntemde de aynı biçimde dışlanarak birincil değerlendirme kümesi N = 1.875 warm-start kullanıcısı olarak belirlenmiştir.


### 4.2. İkinci Veri Kümesi: Last.fm LFM-1b (Cultural LFM-1b ve Sosyal Bağlantılar)

İkinci veri kümesi, Schedl [17] tarafından tanıtılan milyar ölçekli LFM-1b ekosistemine dayanmaktadır (orijinal proje sayfası: https://www.cp.jku.at/datasets/LFM-1b/). Ön uyumluluk incelememizde (Faz 7), Johannes Kepler University Linz sunucusundaki orijinal LFM-1b.zip arşivinin lisans kısıtları nedeniyle erişime kapatıldığı (HTTP 404/403) saptanmış; bunun üzerine aynı araştırma grubunun CERN Zenodo üzerinde Creative Commons Attribution 4.0 International (CC-BY-4.0) açık lisansıyla yayımladığı resmî veri kayıtları MD5 ve SHA-256 sağlama toplamlarıyla doğrulanarak birleştirilmiştir:

- **Dinleme Geçmişi Kaynağı — Cultural LFM-1b (Zenodo 3477842, CC-BY-4.0) [18]: **Zangerle tarafından yayımlanan bu paket (yaklaşık 2,82 GB sıkıştırılmış boyut; 2.819.790.422 bayt), ülke bilgisi bulunan 55.190 LFM-1b kullanıcısına ait toplam 351.469.333 ham dinleme olayını (events.tar.gz içindeki 13,86 GB boyutlu events.tsv dosyasında user_id, artist_id, album_id, track_id, timestamp sütunlarıyla) içermektedir.
- **Sosyal Ağ Kaynağı — Last.fm Social Connections (Zenodo 5585638, CC-BY-4.0) [19], [20]: **Đuričić vd. tarafından yayımlanan LFM-1b_social.zip paketi, tüm 120.322 LFM-1b kullanıcısının ana kimlik tablosunu (LFM-1b_users.txt) ve 2-adımlı genişlik öncelikli taramayla (BFS) toplanmış 11.792 kullanıcı arasındaki 78.989 tekil yönsüz arkadaşlık bağını (LFM-1b_social_ties.txt; öz-döngüsüz ve kopyasız kanonik tek satır formatında) içermektedir.
Kimlik eşleştirme denetiminde iki kaynağın birebir aynı LFM-1b tamsayı user_id uzayını paylaştığı (%100,00 kimlik uyumu) doğrulanmıştır. Üst veri tablolarında (users.tsv ∩ LFM-1b_social_ties.txt) 10.389 kullanıcı kesişmiş; 351.469.333 ham dinleme olayı diske 13,86 GB çıkarılmadan 4 milyon satırlık yığınlarla akışsal (streaming) olarak tarandığında 1 eşleşen kullanıcının (user_id = 37766230) olay akışında hiç kaydı bulunmadığı saptanarak 10.388 etkileşimli eşleşen kullanıcı elde edilmiştir. HetRec 2011 ile aynı K1 (en az 5 benzersiz sanatçı) filtresi uygulandığında 19 düşük etkileşimli kullanıcı elenmiş ve nihai aktif popülasyon N = 10.369 kullanıcı, 192.231 benzersiz sanatçı, 3.973.682 tekil kullanıcı–sanatçı etkileşimi (%99,8006 seyreklik; kullanıcı başına ortalama 383,23, medyan 272 sanatçı) ve aktif kullanıcılar arasında 65.802 yönsüz arkadaşlık kenarı (ortalama derece 12,69, medyan 4) olarak oluşmuştur. Aktif popülasyondaki 252 kullanıcının (%2,43) aktif kohort içinde gözlenen arkadaşlık bağı kalmamıştır; bu durum BFS ve ülke filtrelemesinden kaynaklanan kısmi sosyal ağ kapsamını yansıtmakta olup söz konusu kullanıcıların gerçek dünyada arkadaşsız olduğu anlamına gelmemektedir. Ayrıca Cultural LFM-1b paketinde metinsel sanatçı isim tablosu yer almadığından hiçbir sanatçı adı uydurulmamış, tüm işlemlerde orijinal tamsayı artist_id değerleri korunmuştur.


**Tablo 2. Çalışmada Kullanılan İki Last.fm Veri Kümesinin Doğrulanmış Yapısal ve Bölünme İstatistikleri**

| Veri Kümesi Özelliği | Last.fm HetRec 2011 [16] | Last.fm LFM-1b [17]–[19] | Metodolojik Karşılaştırma |
| --- | --- | --- | --- |
| Resmî Kaynak ve Lisans | GroupLens / HetRec'11 (Ticari olmayan akademik kullanım) | Zenodo 3477842 & 5585638 (CC-BY-4.0 Açık Lisans) | Her iki kaynak da Last.fm kökenli ve akademik kullanıma açıktır. |
| Ham Girdi Ölçeği | 92.834 toplulaştırılmış çift | 351.469.333 ham dinleme olayı (~2,82 GB) | LFM-1b akışsal (streaming) yığınlarla bellekte toplulaştırılmıştır. |
| Sosyal Eşleşen / K1 Aktif Kullanıcı | 1.892 ham → 1.877 aktif (min ≥ 5) | 10.388 olay-eşleşen → 10.369 aktif (min ≥ 5) | LFM-1b 5,52 kat daha geniş aktif kullanıcı popülasyonuna sahiptir. |
| Toplam Tekil Sanatçı ve Etkileşim | 17.630 sanatçı / 92.801 etkileşim | 192.231 sanatçı / 3.973.682 etkileşim | LFM-1b 42,8 kat daha fazla kullanıcı–sanatçı etkileşimi içerir. |
| Kullanıcı Başına Sanatçı Geçmişi | Ort. 49,44 (%96,67'si 50 sanatçı tavanlı) | Ort. 383,23 (medyan 272; üst sınır yok) | HetRec sağdan kırpılmış, LFM-1b ise derin etkileşim profillidir. |
| Sanatçı Üst Verisi (İsimler) | Mevcut (artists.dat metin adları) | Mevcut değil (orijinal artist_id korundu) | LFM-1b'de hiçbir yapay sanatçı adı üretilmemiştir. |
| Dış Eğitim (outer_train) ve Katalog | 74.239 etkileşim / 15.304 aday sanatçı | 3.178.952 etkileşim / 175.883 aday sanatçı | Aday sanatçı evreni LFM-1b'de 11,49 kat daha büyüktür. |
| Dış Test (outer_test) Toplam | 18.562 etkileşim (%20,00) | 794.730 etkileşim (%20,00) | Her iki kümede seed_u = 42 + userID ile sıfır çakışma sağlanmıştır. |
| Warm-Start / Cold-Start Test Ayrımı | 16.127 warm (%86,88) / 2.435 cold (%13,12) | 777.050 warm (%97,7753) / 17.680 cold (%2,2247) | LFM-1b'de geniş eğitim kapsamı cold-start oranını %2,22'ye düşürmüştür. |
| Birincil Değerlendirme Kullanıcısı | N = 1.875 warm kullanıcı (ort. 8,60 öğe) | N = 10.369 warm kullanıcı (ort. 74,94 öğe) | LFM-1b'de aktif kullanıcıların %100'ü en az 1 warm test öğesine sahiptir. |
| Aktif Yönsüz Arkadaşlık Kenarı | 12.609 kenar (ort. derece 13,44; 2 sinyalsiz) | 65.802 kenar (ort. derece 12,69; 252 sinyalsiz) | Sinyalsiz kullanıcılar her iki kümede C2 kuralıyla saf MF'ye döner. |

## 5. Yöntem ve Sistem Mimarisi

İki veri kümesi üzerinde kurgulanan genel sistem mimarisi Şekil 1'de gösterilmiştir. Mimari; ham etkileşim ve arkadaşlık kayıtlarını aynı matematiksel temsile dönüştüren ön işleme katmanı, kademeli karmaşıklığa sahip üç öneri katmanı ve kullanıcı bazlı eşleştirilmiş değerlendirme katmanından oluşmaktadır.


![Şekil 1. İki Veri Kümesi (HetRec 2011 ve LFM-1b) Üzerinde Uygulanan Genel Sistem Mimarisi](figures/sekil_01_sistem_mimarisi.png)

*Şekil 1. İki Veri Kümesi (HetRec 2011 ve LFM-1b) Üzerinde Uygulanan Genel Sistem Mimarisi*


### 5.1. Etkileşim Ağırlık Dönüşümü ve Satır-Normalize Sosyal Ağ Temsili

Her iki veri kümesinde de ham dinleme sayıları (w_{u,i} = play_count) birkaç uç kullanıcı–sanatçı çiftinde yüz binlere ulaşan ağır kuyruklu bir dağılım sergilediğinden, doğrusal tekil değer ayrışımının aşırı uç değerler tarafından bozulmasını önlemek amacıyla yalnızca ilgili eğitim bölmesindeki etkileşimlere doğal logaritmik sıkıştırma uygulanmıştır:


> `r_train(u, i) = ln(1 + w_{u,i}),     (u, i) ∈ E_train`  **(1)**

Gözlemlenmemiş çiftler sıfır kabul edilerek |U_aktif| × |I_train| boyutlu seyrek sıkıştırılmış satır (Compressed Sparse Row — CSR) etkileşim matrisi R_train oluşturulmuştur. Bellek verimliliği açısından tam yoğun matrisler hiçbir aşamada bellekte tutulmamıştır; örneğin LFM-1b dış eğitim matrisi 10.369 × 175.883 boyutunda olup yoğun float64 formatında 13,91 GB yer gerektirecekken CSR yapısında yalnızca 36,42 MB bellek kullanmaktadır.

Sosyal ağ tarafında, aktif kullanıcılar arasındaki yönsüz arkadaşlık grafı G = (U_aktif, E_sosyal) öz-döngülerden arındırılmış simetrik ikili komşuluk matrisi A ∈ {0, 1}^{|U|×|U|} ile temsil edilmiştir. Arkadaş sayısı yüksek kullanıcıların toplam sosyal skor ölçeğini yapay biçimde şişirmesini engellemek amacıyla A matrisi her kullanıcının aktif arkadaş sayısına (d_u = |F(u)|) bölünerek satır-normalize arkadaşlık matrisi Ã üretilmiştir:


> `Ã(u, v) = 1 / |F(u)|  (eğer v ∈ F(u) ve |F(u)| > 0 ise);   aksi hâlde 0`  **(2)**


### 5.2. Karşılaştırılan Üç Öneri Yaklaşımı

Üç öneri yönteminin çalışma ilkeleri ve aralarındaki mimari sınır Şekil 3'te karşılaştırmalı olarak özetlenmiştir. Tüm yöntemlerde hedef kullanıcı u için aday sanatçı kümesi, eğitim sözlüğünden kullanıcının eğitimde zaten dinlemiş olduğu sanatçıların çıkarılmasıyla tanımlanır: C_u = I_train \ I_u^train.


![Şekil 3. Karşılaştırılan Üç Öneri Yaklaşımının Çalışma Mantığı ve Mimari Ayrımı](figures/sekil_03_uc_yontemin_calisma_mantigi.png)

*Şekil 3. Karşılaştırılan Üç Öneri Yaklaşımının Çalışma Mantığı ve Mimari Ayrımı*


#### 5.2.1. Yöntem 1 — Popülerlik Tabanlı Öneri (Popularity-Based Recommendation)

Kişiselleştirme içermeyen temel referans yöntemidir. Eğitim kümesindeki her sanatçı i ∈ I_train için önce tekil dinleyici sayısı L(i) = |{u : (u, i) ∈ E_train}|, ardından toplam logaritmik dinleme ağırlığı S(i) = Σ_u r_train(u, i) hesaplanır. Sanatçılar azalan L(i), eşitlik durumunda azalan S(i) ve son eşitlik bozucu olarak artan artist_idx sırasına dizilir. Her değerlendirme kullanıcısına C_u içindeki ilk 10 sanatçı önerilir.


#### 5.2.2. Yöntem 2 — Matris Faktörizasyonu (scikit-learn TruncatedSVD)

Kişisel işbirlikçi filtreleme yaklaşımı olarak scikit-learn kütüphanesindeki [21] randomize Tekil Değer Ayrışımı (TruncatedSVD; n_components = k, algorithm = 'randomized', n_iter = 5, random_state = 42) kullanılmıştır. Seyrek R_train matrisi rank-k yaklaşıklamasıyla ayrıştırılır:


> `R_train ≈ U_k · Σ_k · V_k^T = W · H,     s_MF(u, i) = W(u, :) · H(:, i)`  **(3)**

Burada W = U_k Σ_k ∈ R^{|U|×k} kullanıcı gizil temsil matrisini, H = V_k^T ∈ R^{k×|I|} ise sanatçı gizil temsil matrisini ifade eder. Metodolojik şeffaflık açısından vurgulanmalıdır ki TruncatedSVD, gözlemlenmemiş tüm hücreleri sıfır kabul ederek ağırlıksız Frobenius normunu minimize eden klasik bir doğrusal ayrışımdır; Hu vd. tarzı güven ağırlıklı örtük geri bildirim ALS/WRMF algoritması veya ikili sıralama kayıplı BPR modeli değildir. LFM-1b gibi geniş kataloglu veri kümesinde 10.369 × 175.883 boyutlu yoğun skor matrisi oluşturulmamış; skorlar 128 kullanıcılık yığınlar (batches) hâlinde hesaplanıp O(|I|) karmaşıklıklı argpartition seçimiyle deterministik Top-10 listelerine dönüştürülmüştür.


#### 5.2.3. Yöntem 3 — Sosyal Ağ Destekli Matris Faktörizasyonu (Socially Enhanced MF)

Bu çalışmadaki üçüncü yaklaşım, sosyal ağ üzerinde sıfırdan eğitilen bir Graf Sinir Ağı (GNN), derin öğrenme modeli veya ortak sosyal düzenlileştirmeli (joint social regularization) yeni bir Matris Faktörizasyonu modeli değildir. Bunun yerine Yöntem 2'de eğitilmiş TruncatedSVD modeli tamamen dondurulmuş (frozen) olarak korunur ve aktif arkadaşların yalnızca eğitim verisindeki dinleme tercihlerinden hesaplanan sosyal skorlar sıralama aşamasında (post-processing score fusion) bu skorlarla birleştirilir (Şekil 4). Bu tasarımın temel bilimsel üstünlüğü, gizil faktör uzayını sabit tutarak gözlenen başarım farkını doğrudan sosyal bilgiye atfedebilmesidir.


![Şekil 4. Sosyal Ağ Destekli Matris Faktörizasyonu (Social MF) Aday Skor Birleştirme Diyagramı](figures/sekil_04_social_mf_skor_birlestirme.png)

*Şekil 4. Sosyal Ağ Destekli Matris Faktörizasyonu (Social MF) Aday Skor Birleştirme Diyagramı*

Kullanıcı u ve aday sanatçı i ∈ C_u için ham sosyal tercih skoru, satır-normalize arkadaşlık matrisi ile eğitim etkileşim matrisinin çarpımından elde edilir:


> `s_Soc(u, i) = (Ã · R_train)(u, i) = (1 / |F(u)|) · Σ_{v ∈ F(u)} r_train(v, i)`  **(4)**

Kişisel SVD skorları negatif değerler içerebildiği ve sosyal skorlarla farklı sayısal aralıkta bulunduğu için birleştirme öncesinde yalnızca ilgili kullanıcının aday kümesi C_u üzerinde güvenli normalizasyon uygulanır [14]:


> `MF_norm(u, i) = (s_MF(u,i) − s_min(u)) / (s_max(u) − s_min(u))  [s_max > s_min];   aksi hâlde 0,5`  **(5)**


> `Soc_norm(u, i) = s_Soc(u, i) / g_max(u)  [g_max(u) = max_{j ∈ C_u} s_Soc(u,j) > 0];   aksi hâlde 0,0`  **(6)**

Nihai sıralama skoru, kişisel tercih ağırlığı α ∈ [0, 1] ile iki normalize kanalın dışbükey (convex) birleşimi olarak hesaplanır ve azalan FinalScore (eşitlikte artan artist_idx) ile Top-10 öneri listesi üretilir:


> `FinalScore(u, i) = α · MF_norm(u, i) + (1 − α) · Soc_norm(u, i)`  **(7)**

Denklem (6) ve (7) iki kritik matematiksel güvence sağlar: (i) α = 1,0 seçildiğinde sıralama saf TruncatedSVD sıralamasıyla birebir aynıdır (doğrulama kontrolü); (ii) aktif arkadaşı bulunmayan veya arkadaşları aday kümesinde hiçbir sanatçıyı dinlememiş kullanıcılarda (g_max(u) = 0; HetRec'te 2, LFM-1b'de 252 kullanıcı) Soc_norm(u, i) = 0 olduğundan, α > 0 için sistem herhangi bir sıfıra bölme hatası üretmeden otomatik olarak %100 saf MF sıralamasına geri döner (graceful fallback).


## 6. Deneysel Tasarım ve Değerlendirme Metrikleri

Her iki veri kümesinde de veri sızıntısını (data leakage) kesin olarak önleyen iki kademeli deterministik bölünme protokolü uygulanmıştır (Şekil 2). Küresel rastgele sayı üreteci yerine her kullanıcının orijinal kimliğine bağlı yerel tohum (seed_u = 42 + original_userID) kullanılarak her kullanıcının etkileşimleri yaklaşık %80 dış eğitim (outer_train) ve %20 dış test (outer_test) olarak ayrılmıştır. Ardından dış test kümesine hiç dokunulmadan outer_train kendi içinde ikinci bir yerel tohumla (HetRec'te 10042 + userID, LFM-1b'de 100000042 + userID) %80 alt-eğitim (subtrain) ve %20 iç doğrulama (validation) kümelerine bölünmüştür.


![Şekil 2. Veri Hazırlama, Deterministik Bölünme ve Sızıntısız İki Kademeli Deney Akış Şeması](figures/sekil_02_veri_hazirlama_ve_deney_akisi.png)

*Şekil 2. Veri Hazırlama, Deterministik Bölünme ve Sızıntısız İki Kademeli Deney Akış Şeması*

Hiperparametre araması yalnızca iç doğrulama (subtrain → validation) üzerinde yürütülmüştür: önce k ∈ {16, 32, 50, 64, 100} adayları arasından doğrulama makro NDCG@10 değerini maksimize eden gizil boyut k* (eşitlikte daha küçük k), ardından k* sabitlenerek α ∈ {0,0, 0,1, 0,2, 0,3, 0,4, 0,5, 0,6, 0,7, 0,75, 0,8, 0,85, 0,9, 0,95, 1,0} (14 aday) arasından doğrulama NDCG@10 değerini maksimize eden α* (eşitlikte daha az sosyal müdahale anlamına gelen daha yüksek α) seçilmiştir. Seçilen (k*, α*) çifti kilitlendikten sonra modeller tam outer_train üzerinde yeniden eğitilmiş ve outer_test üzerinde yalnızca bir kez değerlendirilmiştir.


### 6.1. Sıralama ve Çeşitlilik Değerlendirme Metrikleri (K = 10)

Birincil değerlendirme, eğitim sözlüğünde yer alan warm-start test etkileşimleri (R_u = T_u ∩ I_train) açısından |R_u| ≥ 1 koşulunu sağlayan tüm kullanıcılar (U_eval) üzerinde K = 10 kesme noktasında makro ortalama ile hesaplanmıştır. Eğitimde hiç görülmemiş cold-start test sanatçıları hiçbir işbirlikçi yöntem tarafından önerilemeyeceğinden birincil metriklere sessizce dahil edilmemiş, sayıları ve oranları ayrı raporlanmıştır. Kullanıcı u için önerilen sıralı liste L_u = (i_1, ..., i_10) ve isabet göstergesi rel_k = I(i_k ∈ R_u) olmak üzere kullanılan altı metrik şunlardır:

- **Precision@10 (Kesinlik): **Önerilen 10 sanatçı içinde gerçekten kullanıcının warm test kümesinde yer alanların oranıdır: P@10(u) = (1/10) Σ_{k=1}^{10} rel_k.
- **Recall@10 (Duyarlılık): **Kullanıcının tüm warm test sanatçılarının kaçta kaçının ilk 10 öneride yakalandığını ölçer: R@10(u) = (1/|R_u|) Σ_{k=1}^{10} rel_k. Kullanıcı başına ilgili öğe sayısı |R_u| büyüdükçe (örneğin LFM-1b'de ortalama 74,94 sanatçı) 10 elemanlı bir listenin kapsayabileceği maksimum oran doğal olarak küçülür.
- **NDCG@10 (Normalize İndirgenmiş Kümülatif Kazanç — Birincil Karar Metriği): **İsabetlerin listenin üst sıralarında yer almasını logaritmik indirimle ödüllendiren sıralama duyarlı temel metriktir: DCG@10(u) = Σ_{k=1}^{10} rel_k / log_2(k + 1), IDCG@10(u) = Σ_{k=1}^{min(10, |R_u|)} 1 / log_2(k + 1) ve NDCG@10(u) = DCG@10(u) / IDCG@10(u).
- **Hit Rate@10 (İsabet Oranı): **İlk 10 önerisinde en az bir doğru sanatçı yakalanan kullanıcıların yüzdesidir: HR@10(u) = I(Σ_{k=1}^{10} rel_k ≥ 1).
- **Önerilen Benzersiz Sanatçı Sayısı (Unique Recommended Artists) ve Katalog Kapsamı (Catalog Coverage): **Tüm değerlendirme kullanıcılarına üretilen Top-10 listelerinin birleşimindeki tekil sanatçı sayısını (|∪_{u ∈ U_eval} L_u|) ve bunun aday eğitim kataloğuna oranını (|∪ L_u| / |I_train| × 100) ölçerek sistemin popülerlik daralmasına karşı çeşitlilik kapasitesini gösterir.

### 6.2. Kullanıcı Bazlı Eşleştirilmiş İstatistiksel Analiz Protokolü

Social MF ile standart MF arasındaki fark her kullanıcı u ∈ U_eval üzerinde eşleştirilmiş fark Δ_u = M_SocialMF(u) − M_MF(u) üzerinden test edilmiştir. Sıralama metrikleri sıfır yığılmalı ve çarpık dağılabildiğinden parametrik normallik varsayımına dayanmayan dört tamamlayıcı araç kullanılmıştır: (1) sabit tohumlu (seed = 42) 10.000 tekrarlı eşleştirilmiş yüzdelik bootstrap %95 güven aralığı; (2) sıfır olmayan farklar üzerinde çift yönlü Wilcoxon işaretli sıra testi (W istatistiği ve p-değeri); (3) eşleştirilmiş standartlaştırılmış etki büyüklüğü Cohen's dz = ort(Δ) / std(Δ) ve sıra tabanlı etki büyüklüğü rank-biserial korelasyonu r = (R^+ − R^−) / (R^+ + R^−); (4) iyileşen (Δ_u > 0), aynı kalan (Δ_u = 0) ve kötüleşen (Δ_u < 0) kullanıcı sayıları.

Çoklu karşılaştırma şeffaflığı açısından belirtilmelidir ki deney protokolümüzde hiperparametre seçimi ve ana araştırma hipotezi başlangıçtan itibaren tek bir birincil metrik olan NDCG@10 üzerine tanımlanmış; Precision@10, Recall@10 ve Hit Rate@10 ise ikincil destekleyici metrikler olarak raporlanmıştır. Raporlanan p-değerlerine Bonferroni veya Holm-Bonferroni gibi ek bir çoklu hipotez düzeltmesi uygulanmamış, ham çift yönlü p-değerleri etki büyüklükleriyle birlikte doğrudan verilmiştir.


## 7. Deneysel Sonuçlar

Bu bölümde sunulan tüm metrikler, GitHub deposundaki doğrulanmış Faz 6 (HetRec 2011) ve Faz 9 (LFM-1b) JSON sonuç dosyalarından hiçbir yeniden yuvarlama veya tahmin yapılmaksızın birebir aktarılmıştır. Kaynak dosyalar arasında herhangi bir sayısal tutarsızlık bulunmamaktadır.


### 7.1. Birinci Veri Kümesi Sonuçları: Last.fm HetRec 2011

HetRec 2011 iç doğrulama kümesinde (subtrain: 59.391 etkileşim; val: U_val = 1.872 warm kullanıcı) gizil boyut adayları değerlendirildiğinde en yüksek doğrulama NDCG@10 değerine k* = 16 boyutunda ulaşılmış (k = 16: 0,153615; k = 32: 0,137074; k = 50: 0,130926; k = 64: 0,127649; k = 100: 0,119241), 50 sanatçı tavanlı seyrek matriste daha yüksek boyutların aşırı öğrenmeye (overfitting) yol açtığı görülmüştür. Sabit k* = 16 ile yürütülen 14 noktalı sosyal birleştirme aramasında (Şekil 5B) doğrulama NDCG@10 eğrisi tek tepeli (unimodal) bir yapı sergileyerek α = 0,00 saf sosyal noktada 0,127037, α = 1,00 saf MF noktasında 0,153615 ve α* = 0,75 (%75 kişisel MF + %25 sosyal tercih) noktasında 0,165066 zirvesini üretmiştir.


**Tablo 3. Last.fm HetRec 2011 Nihai Dış Test Warm-Start Performans Sonuçları (N = 1.875, |I_train| = 15.304, Top-10)**

| Öneri Yöntemi | Precision@10 | Recall@10 | NDCG@10 | Hit Rate@10 | Benzersiz Sanatçı | Katalog Kapsamı |
| --- | --- | --- | --- | --- | --- | --- |
| Popülerlik Tabanlı (Yöntem 1) | 0,069173 | 0,075586 | 0,081573 | %39,0933 (733) | 26 | %0,1699 |
| Matris Faktörizasyonu — SVD (k*=16) | 0,163787 | 0,180869 | 0,210075 | %73,5467 (1.379) | 264 | %1,7250 |
| Sosyal Ağ Destekli MF (k*=16, α*=0,75) | 0,168533 | 0,187766 | 0,218773 | %74,6133 (1.399) | 615 | %4,0186 |
| MF vs. Popülerlik Farkı (%) | +0,094613 (+%136,78) | +0,105284 (+%139,29) | +0,128502 (+%157,53) | +34,45 pp (+%88,13) | +238 (+%915,38) | +1,5551 pp |
| Social MF vs. MF Farkı (%) | +0,004747 (+%2,90) | +0,006896 (+%3,81) | +0,008698 (+%4,14) | +1,07 pp (+%1,45) | +351 (+%132,95) | +2,2935 pp |

*Not: Tüm metrikler aynı N = 1.875 warm-start değerlendirme kullanıcısı üzerinde hesaplanmıştır; cold-start test etkileşimleri (2.435 kayıt, %13,12) birincil metriklerin dışındadır.*


![Şekil 5. Last.fm HetRec 2011 Dış Test Warm-Start Temel Metrikleri (Sol) ve İç Doğrulama α Seçim Eğrisi (Sağ)](figures/sekil_05_hetrec2011_sonuclari.png)

*Şekil 5. Last.fm HetRec 2011 Dış Test Warm-Start Temel Metrikleri (Sol) ve İç Doğrulama α Seçim Eğrisi (Sağ)*

Tablo 3 ve Şekil 5 incelendiğinde, HetRec 2011 üzerinde kişisel dinleme geçmişini kullanan TruncatedSVD (k* = 16) modelinin popülerlik taban çizgisine göre NDCG@10 değerini %157,53 oranında artırdığı (0,081573 → 0,210075) ve en az bir isabet yakalanan kullanıcı oranını %39,09'dan %73,55'e (+34,45 yüzde puan; +646 kullanıcı) çıkardığı görülmektedir. Dondurulmuş aynı SVD modeline sıralama aşamasında arkadaş tercihlerinin eklenmesi (Social MF, α* = 0,75) ise dört sıralama metriğinin tamamında ek iyileşme sağlamıştır: Precision@10 +%2,90 (0,163787 → 0,168533), Recall@10 +%3,81 (0,180869 → 0,187766), NDCG@10 +%4,14 (0,210075 → 0,218773) ve Hit Rate@10 +1,07 yüzde puan (%73,5467 → %74,6133; +20 ek kullanıcı). Eşleştirilmiş kullanıcı analizinde +0,008698'lik ortalama NDCG@10 artışı istatistiksel olarak yüksek anlamlılığa sahiptir (%95 bootstrap GA [+0,005798, +0,011660]; Wilcoxon W = 310.537,0; p = 4,8441×10⁻⁸). Bununla birlikte standartlaştırılmış etki büyüklükleri (Cohen's dz = 0,1354; rank-biserial r = 0,1796) bu kazancın pratik açıdan mütevazı ölçekte olduğunu ve her kullanıcıya fayda sağlamadığını göstermektedir: 1.875 kullanıcının 679'unda (%36,21) NDCG@10 yükselmiş, 645'inde (%34,40) değişmemiş ve 551'inde (%29,39) arkadaş zevki uyumsuzluğu nedeniyle gerilemiştir. Sosyal bilginin dikkat çekici bir yan katkısı ise katalog kapsamında gerçekleşmiş; önerilen benzersiz sanatçı sayısı 264'ten 615'e (+%132,95; kapsam %1,7250 → %4,0186) genişlemiştir.


### 7.2. İkinci Veri Kümesi Sonuçları: Last.fm LFM-1b

LFM-1b iç doğrulama aşamasında (subtrain: 2.543.173 etkileşim, 160.574 aday sanatçı; val: U_val = 10.368 warm kullanıcı, 619.202 warm etkileşim) gizil boyut arttıkça doğrulama başarımı düzenli biçimde yükselmiş (k = 16: 0,207996; k = 32: 0,227895; k = 50: 0,234656) ve k* = 64 noktasında zirveye ulaşmıştır (NDCG@10 = 0,236895; k = 100 için 0,236877). Sabit k* = 64 modeli üzerinde 14 aday α değeri denendiğinde (Şekil 6B), saf sosyal sıralama (α = 0,00) doğrulamada yalnızca 0,077515 NDCG@10 üretebilmiş; α büyüdükçe başarım monoton biçimde yükselerek α* = 0,95 (%95 kişisel MF + %5 sosyal tercih) noktasında 0,236993 ile saf MF'nin (α = 1,00: 0,236895) yalnızca +0,000098 üzerine çıkmıştır. Protokol gereği dış test görülmeden α* = 0,95 kilitlenmiş ve tam outer_train (3.178.952 etkileşim, 175.883 aday sanatçı) üzerinde nihai dış test değerlendirmesi tek seferde çalıştırılmıştır.


**Tablo 4. Last.fm LFM-1b Nihai Dış Test Warm-Start Performans Sonuçları (N = 10.369, |I_train| = 175.883, Top-10)**

| Öneri Yöntemi | Precision@10 | Recall@10 | NDCG@10 | Hit Rate@10 | Benzersiz Sanatçı | Katalog Kapsamı |
| --- | --- | --- | --- | --- | --- | --- |
| Popülerlik Tabanlı (Yöntem 1) | 0,102401 | 0,017726 | 0,108585 | %52,6087 (5.455) | 53 | %0,0301 |
| Matris Faktörizasyonu — SVD (k*=64) | 0,387154 | 0,072797 | 0,427694 | %91,9857 (9.538) | 1.719 | %0,9774 |
| Sosyal Ağ Destekli MF (k*=64, α*=0,95) | 0,386546 | 0,072901 | 0,427097 | %91,9182 (9.531) | 1.707 | %0,9705 |
| MF vs. Popülerlik Farkı (%) | +0,284753 (+%278,08) | +0,055070 (+%310,67) | +0,319110 (+%293,88) | +39,38 pp (+%74,85) | +1.666 (+%3.143,40) | +0,9473 pp |
| Social MF vs. MF Farkı (%) | -0,000608 (-%0,16) | +0,000104 (+%0,14) | -0,000597 (-%0,14) | -0,07 pp (-%0,07) | -12 (-%0,70) | -0,0069 pp |

*Not: Birincil değerlendirme N = 10.369 aktif kullanıcının tamamını kapsar (777.050 warm test etkileşimi, %97,7753; 17.680 cold-start etkileşimi ayrı raporlanmıştır).*


![Şekil 6. Last.fm LFM-1b Dış Test Warm-Start Temel Metrikleri (Sol) ve İç Doğrulama α Seçim Eğrisi (Sağ)](figures/sekil_06_lfm1b_sonuclari.png)

*Şekil 6. Last.fm LFM-1b Dış Test Warm-Start Temel Metrikleri (Sol) ve İç Doğrulama α Seçim Eğrisi (Sağ)*

Tablo 4 ve Şekil 6, LFM-1b üzerinde kişisel dinleme geçmişine dayalı Matris Faktörizasyonunun (k* = 64) çok güçlü bir başarım sıçraması ürettiğini göstermektedir: Popülerlik taban çizgisine kıyasla Precision@10 değeri 0,102401'den 0,387154'e (+%278,08), NDCG@10 değeri 0,108585'ten 0,427694'e (+%293,88; Cohen's dz = +1,2665; 9.035 kullanıcıda iyileşme) ve Hit Rate@10 oranı %52,61'den %91,99'a (+39,38 yüzde puan) yükselmiştir. Kullanıcı başına ortalama 74,94 warm test sanatçısı bulunduğu için 10 elemanlı öneri listesinde yaklaşık 3,87 doğru sanatçı yakalanmasına rağmen Recall@10 metriğinin sayısal ölçeği doğal olarak 0,0728 düzeyinde kalmaktadır.

Buna karşılık sosyal skor birleştirmesinin LFM-1b üzerindeki etkisi HetRec 2011'den tamamen farklı bir tablo ortaya koymuştur. İç doğrulamada saf MF'ye göre mikroskobik bir üstünlük (+0,000098) göstererek seçilen α* = 0,95 ağırlığı, nihai dış testte bu küçük avantajı koruyamamış; Recall@10'da +0,000104 (+%0,14; p = 0,6607) gibi sıfırdan ayırt edilemez pozitif bir değişim görülürken NDCG@10'da -0,000597 (-%0,14; 0,427694 → 0,427097), Precision@10'da -0,000608 (-%0,16; p = 0,1563) ve Hit Rate@10'da -0,07 yüzde puan (%91,99 → %91,92; p = 0,4126) fark oluşmuştur. NDCG@10 farkı N = 10.369 örneklem büyüklüğü nedeniyle çift yönlü Wilcoxon testinde p = 0,0350 (%95 bootstrap GA [-0,001126, -0,000091]) ile nominal anlamlılık eşiğinin hemen altında görünse de etki büyüklüğü Cohen's dz = -0,0220 ve rank-biserial r = -0,0353 ile pratik açıdan sıfıra yakındır (medyan NDCG@10 ise MF'de 0,422575 iken Social MF'de 0,422851'dir). Kullanıcıların yarıdan fazlasında (5.621 kullanıcı; %54,21) NDCG@10 hiç değişmemiş, 2.281 kullanıcıda (%22,00) iyileşme ve 2.467 kullanıcıda (%23,79) küçük gerileme gözlenmiştir. Dolayısıyla LFM-1b üzerinde sosyal skor birleştirmesinin pratik bir performans artışı sağladığı kesinlikle iddia edilemez.


### 7.3. Eşleştirilmiş İstatistiksel Özet ve Arkadaş Sayısı Alt-Grupları (C3)

İki veri kümesinde elde edilen kullanıcı bazlı eşleştirilmiş istatistiksel test sonuçları Tablo 5'te, aktif arkadaş sayısına göre tanımlanan C3 alt-grup bulguları ise Tablo 6'da bir arada sunulmuştur.


**Tablo 5. İki Veri Kümesinde Kullanıcı Bazlı Eşleştirilmiş İstatistiksel Analiz Özeti (Social MF − Standart MF)**

| Veri Kümesi ve Metrik | Ortalama Fark (Göreli %) | %95 Bootstrap GA (10.000 Tekrar) | Wilcoxon p-Değeri | Cohen's dz / Rank-Biserial r | İyileşen / Aynı / Kötüleşen |
| --- | --- | --- | --- | --- | --- |
| HetRec 2011 — NDCG@10 (Birincil) | +0,008698 (+%4,14) | [+0,005798, +0,011660] | 4,8441×10⁻⁸ | +0,1354 / +0,1796 | 679 / 645 / 551 (N=1.875) |
| HetRec 2011 — Precision@10 (İkincil) | +0,004747 (+%2,90) | [+0,001920, +0,007573] | 8,7992×10⁻⁴ | +0,0758 / +0,1598 | 316 / 1.319 / 240 |
| HetRec 2011 — Recall@10 (İkincil) | +0,006896 (+%3,81) | [+0,003436, +0,010365] | 1,1944×10⁻⁴ | +0,0901 / +0,1877 | 316 / 1.319 / 240 |
| LFM-1b — NDCG@10 (Birincil) | -0,000597 (-%0,14) | [-0,001126, -0,000091] | 0,0350 | -0,0220 / -0,0353 | 2.281 / 5.621 / 2.467 (N=10.369) |
| LFM-1b — Precision@10 (İkincil) | -0,000608 (-%0,16) | [-0,001321, +0,000097] | 0,1563 | -0,0166 / -0,0440 | 628 / 9.063 / 678 |
| LFM-1b — Recall@10 (İkincil) | +0,000104 (+%0,14) | [-0,000111, +0,000319] | 0,6607 | +0,0094 / -0,0140 | 628 / 9.063 / 678 |
| LFM-1b — Hit Rate@10 (İkincil) | -0,000675 (-0,07 pp) | [-0,002315, +0,000964] | 0,4126 | -0,0080 / -0,0959 | 33 / 10.296 / 40 |

*Not: NDCG@10 birincil karar metriğidir; diğer metrikler ikincil destekleyici sonuçlardır ve çoklu karşılaştırma düzeltmesi uygulanmamıştır.*


**Tablo 6. Her İki Veri Kümesinde C3 Aktif Arkadaş Sayısı Alt-Gruplarının Betimsel NDCG@10 Karşılaştırması**

| C3 Arkadaş Alt-Grubu | HetRec Kullanıcı | HetRec MF → Social MF (Fark %) | LFM-1b Kullanıcı | LFM-1b MF → Social MF (Fark %) |
| --- | --- | --- | --- | --- |
| 1–3 aktif arkadaş | 593 (%31,63) | 0,151182 → 0,155652 (+%2,96) | 4.782 (%46,12) | 0,412466 → 0,412177 (-%0,07) |
| 4–15 aktif arkadaş | 777 (%41,44) | 0,200414 → 0,211568 (+%5,57) | 3.305 (%31,87) | 0,431654 → 0,430954 (-%0,16) |
| 16+ aktif arkadaş | 503 (%26,83) | 0,294379 → 0,304302 (+%3,37) | 2.030 (%19,58) | 0,458971 → 0,457742 (-%0,27) |
| Sosyal sinyalsiz (MF'ye dönüş) | 2 (%0,11) | 0,222378 → 0,222378 (%0,00) | 252 (%2,43) | 0,412777 → 0,412777 (%0,00) |

*Not: Alt-gruplar arası mutlak başarım farkları betimseldir; sinyalsiz kullanıcılarda (2 ve 252 kişi) 0,000000 farkla %100 saf MF geri dönüşü doğrulanmıştır.*


## 8. İki Veri Kümesinin Karşılaştırmalı Analizi ve Tartışma

Bu araştırmanın en öğretici bilimsel çıktısı, birebir aynı öneri algoritmaları ve aynı sızıntısız değerlendirme protokolü uygulandığında sosyal arkadaşlık bilgisinin iki Last.fm veri kümesinde birbirinden farklı etki üretmesidir. Tablo 7 ile Şekil 7, Şekil 8 ve Şekil 9 bu iki deneysel rejimi doğrudan karşılaştırmaktadır.


**Tablo 7. Last.fm HetRec 2011 ve LFM-1b Deneylerinin Bütünleşik Karşılaştırma Özeti**

| Karşılaştırma Boyutu | HetRec 2011 | LFM-1b |
| --- | --- | --- |
| Değerlendirilen warm-start kullanıcı (U_eval) | 1.875 | 10.369 |
| Aday eğitim sanatçı kataloğu (|I_train|) | 15.304 | 175.883 |
| Kullanıcı başına ortalama sanatçı geçmişi | 49,44 (50 sanatçı tavanlı) | 383,23 (üst sınırsız) |
| Seçilen TruncatedSVD gizil boyutu (k*) | 16 | 64 |
| Seçilen sosyal ağırlık (1 − α*) | %25 (α* = 0,75) | %5 (α* = 0,95) |
| Popülerlik NDCG@10 | 0,081573 | 0,108585 |
| Standart MF NDCG@10 (Popülerliğe göre kazanç) | 0,210075 (+%157,53) | 0,427694 (+%293,88) |
| Social MF NDCG@10 | 0,218773 | 0,427097 |
| Social MF'nin MF'ye göre göreli NDCG@10 farkı | +%4,14 (+0,008698) | -%0,14 (-0,000597) |
| Eşleştirilmiş etki büyüklüğü (Cohen's dz) | +0,1354 (Mütevazı pozitif) | -0,0220 (İhmal edilebilir) |
| Önerilen tekil sanatçı değişimi (MF → Social MF) | 264 → 615 (+%132,95) | 1.719 → 1.707 (-%0,70) |

![Şekil 7. İki Veri Kümesinde Üç Öneri Yönteminin NDCG@10 (Sol) ve Hit Rate@10 (Sağ) Karşılaştırması](figures/sekil_07_iki_veri_seti_ndcg_karsilastirmasi.png)

*Şekil 7. İki Veri Kümesinde Üç Öneri Yönteminin NDCG@10 (Sol) ve Hit Rate@10 (Sağ) Karşılaştırması*

İlk olarak, her iki veri kümesinde ortak ve değişmeyen temel bulgu, kullanıcının kendi geçmiş dinleme davranışlarını modelleyen Matris Faktörizasyonunun genel popülerlik yaklaşımına kıyasla ezici bir üstünlük sağlamasıdır (Şekil 7). Popülerlikten kişisel MF modeline geçişte NDCG@10 metriği HetRec 2011'de +%157,53, LFM-1b'de ise +%293,88 artış göstermiştir. Bu durum, müzik önerisinde birincil tahmin gücünün bireysel dinleme geçmişindeki birlikte-tüketim örüntülerinden geldiğini her iki ölçekte de doğrulamaktadır.


![Şekil 8. Sosyal Bilginin Standart MF'ye Göre Göreli Değişimi (Sol) ve Eşleştirilmiş %95 Bootstrap Güven Aralıkları (Sağ)](figures/sekil_08_sosyal_bilginin_goreli_degisimi.png)

*Şekil 8. Sosyal Bilginin Standart MF'ye Göre Göreli Değişimi (Sol) ve Eşleştirilmiş %95 Bootstrap Güven Aralıkları (Sağ)*

İkinci olarak, sosyal arkadaşlık bilgisinin ilave katkısı veri kümesinin yapısına göre belirgin biçimde farklılaşmıştır (Şekil 8). HetRec 2011'de %25 sosyal ağırlıkla (α* = 0,75) tüm sıralama metriklerinde tutarlı ve istatistiksel olarak güçlü bir artış (+%4,14 NDCG@10) ve iki katını aşan katalog çeşitliliği (+%132,95) elde edilirken; LFM-1b'de iç doğrulama sosyal ağırlığı %5'e (α* = 0,95) çekmiş ve nihai dış testte NDCG@10 açısından -%0,14 (Cohen's dz = -0,0220) gibi pratik açıdan nötr / çok küçük negatif bir sonuç gözlenmiştir. Bu farklılığı yorumlamak için birkaç olası yapısal etken birlikte değerlendirilebilir:

- **Kullanıcı Etkileşim Geçmişinin Derinliği ve Kişisel Model Doygunluğu: **HetRec 2011'de kullanıcı profilleri en çok dinlenen 50 sanatçıyla sınırlandırıldığından (eğitimde ~40 sanatçı), kişisel SVD modeli (k* = 16; NDCG@10 = 0,2101) tek başına sınırlı bilgiye sahiptir ve arkadaş çevresinin dinleme ortalaması anlamlı bir tamamlayıcı sinyal taşır [3]. LFM-1b'de ise kullanıcı başına ortalama 383,23 sanatçı bulunmakta ve 64 boyutlu kişisel SVD tek başına %91,99 Hit Rate@10 ile 0,4277 NDCG@10 düzeyine ulaşarak doğrusal komşuluk ortalamasına çok dar bir iyileştirme payı bırakmaktadır.
- **Aday Katalog Genişliği ve Saf Sosyal Sinyalin Seçiciliği: **HetRec 2011'in 15.304 sanatçılık kataloğunda saf sosyal sıralama (α = 0,00) doğrulamada saf MF başarımının %82,7'sine (0,1270 / 0,1536) ulaşabilirken, LFM-1b'nin 11,5 kat daha geniş kataloğunda (160.574 alt-eğitim / 175.883 dış eğitim sanatçısı) saf sosyal sıralama saf MF'nin yalnızca %32,7'si (0,0775 / 0,2369) düzeyinde kalmıştır. Çok geniş katalogda eşit ağırlıklı arkadaş ortalamasını aday maksimumuna bölmek (Denklem 6), α* = 0,95 seviyesinde bile tek bir popüler arkadaş sanatçısına tam +0,05 ek puan vererek sınırda yarışan kişisel MF adaylarının sırasını hafifçe bozabilmektedir.
- **Örnekleme Yöntemi ve Sosyal Ağ Kapsamı Farklılıkları: **HetRec 2011 yoğun biçimde bağlı (%100 karşılıklı, ortalama 13,44 arkadaş, yalnızca 2 izole kullanıcı) küçük bir topluluk örneklemidir. LFM-1b çalışma kohortu ise 2-adımlı BFS sosyal taraması ile ülke/Spotify eşleşmeli Cultural LFM-1b alt kümesinin kesişiminden oluşmakta olup medyan arkadaş sayısı 4'tür ve 252 kullanıcıda gözlenen aktif arkadaş bulunmamaktadır.

![Şekil 9. İki Veri Kümesinde Kullanıcı Bazlı NDCG@10 Değişim Dağılımı (Sol) ve C3 Alt-Grup Göreli Farkları (Sağ)](figures/sekil_09_kullanici_etki_dagilimi.png)

*Şekil 9. İki Veri Kümesinde Kullanıcı Bazlı NDCG@10 Değişim Dağılımı (Sol) ve C3 Alt-Grup Göreli Farkları (Sağ)*

 Metodolojik ihtiyat gereği altı çizilmelidir ki bu deneyler, HetRec 2011 ile LFM-1b arasındaki sonuç farkının doğrudan ve tek başına kullanıcı profili derinliğinden kaynaklandığını nedensel olarak kanıtlamaz. İki veri kümesinin toplama dönemi, kullanıcı örnekleme yanlılığı, katalog büyüklüğü ve sosyal ağ tamlığı aynı anda değiştiği için yukarıdaki unsurlar nedensel kanıt değil, gözlenen ampirik ayrışmayı açıklayan akla yatkın yapısal farklılıklardır. Ayrıca Şekil 9A'da görüldüğü üzere sosyal bilginin pozitif katkı sağladığı HetRec 2011'de bile kullanıcıların %29,39'unda (551 kişi) sıralama gerilemesi yaşanması, Duan vd. [8] ve Li vd. [14] tarafından vurgulanan 'arkadaşlık bağlarının her zaman ortak müzik zevki taşımadığı' bulgusuyla birebir örtüşmektedir.


## 9. Çalışmanın Sınırlılıkları

Araştırma bulgularının akademik dürüstlükle değerlendirilmesi için çalışmanın kapsam ve yöntem sınırları aşağıda açıkça belirtilmiştir:

- **Platform Temsili ve Genellenebilirlik Sınırı: **Değerlendirilen her iki veri kümesi de (HetRec 2011 ve LFM-1b) Last.fm platformundan elde edilmiştir. Dolayısıyla sonuçlar iki farklı ölçekteki Last.fm veri kümesi üzerinde karşılaştırmalı kanıt sunmakla birlikte Spotify, Apple Music veya YouTube Music gibi algoritmik akış platformlarına ya da farklı sosyal ağ yapılarına genellenemez.
- **TruncatedSVD Modelinin Örtük Geri Bildirim Sınırı: **Temel işbirlikçi model olarak kullanılan TruncatedSVD, gözlemlenmemiş etkileşimleri sıfır kabul eden ağırlıksız bir Frobenius ayrışımıdır; örtük geri bildirim için özel olarak geliştirilmiş güven ağırlıklı ALS/WRMF veya ikili sıralama kayıplı BPR [2] algoritmalarının yerini tutmaz.
- **Tek Küresel α* Katsayısı ve Eşit Ağırlıklı Arkadaş Ortalaması: **Yöntem 3, tüm aktif arkadaşlara eşit ağırlık (1/|F(u)|) vermekte ve veri kümesindeki tüm kullanıcılar için tek bir küresel α* katsayısı kullanmaktadır. Arkadaşla müzik zevki benzerliğini ölçen seçici ağırlıklandırma veya kullanıcının kendi etkileşim sayısına bağlı uyarlanabilir α_u mekanizması kullanılmamıştır.
- **LFM-1b Sanatçı İsimlerinin Eksikliği ve Kısmi Sosyal Kapsam: **Cultural LFM-1b paketinde sanatçı isim sözlüğü yer almadığından niteliksel sanatçı/tür incelemesi yapılamamış, yalnızca orijinal artist_id kimlikleri kullanılmıştır. Ayrıca LFM-1b'deki 252 sosyal sinyalsiz kullanıcı kısmi ağ taramasının sonucudur.
- **Warm-Start Değerlendirme Kapsamı ve Gözlemsel Ağ Bağımlılığı: **Eğitimde hiç görülmemiş cold-start sanatçılar (HetRec'te %13,12; LFM-1b'de %2,22) içerik özniteliği kullanmayan bu modellerce önerilemediğinden birincil metriklerin dışında tutulmuştur. Son olarak sosyal ağdaki kullanıcılar ortak komşuluklar paylaştığı için eşleştirilmiş kullanıcı gözlemleri tam bağımsız (i.i.d.) değildir ve gözlemsel veriden sosyal etki yönünde nedensellik çıkarımı yapılamaz.

## 10. Sonuç ve Gelecek Çalışmalar

Bu projede, kullanıcıların arkadaşlık ilişkilerinden elde edilen sosyal bilginin geçmiş dinleme davranışlarına dayalı müzik önerilerini iyileştirip iyileştirmediği sorusu Last.fm HetRec 2011 (N = 1.875) ve LFM-1b (N = 10.369) veri kümeleri üzerinde aynı üç yöntem ve sızıntısız deney protokolüyle incelenmiştir. Elde edilen bulgular, araştırma sorusunun yanıtının koşulsuz bir 'evet' veya 'hayır' olmadığını; sosyal bilginin katkısının veri kümesinin yapısına ve kişisel etkileşim modelinin doygunluk düzeyine bağlı olduğunu göstermiştir:

1. Her iki veri kümesinde de öneri başarımını belirleyen ana unsur kişisel dinleme geçmişidir: TruncatedSVD modeli, popülerlik taban çizgisine kıyasla NDCG@10 metriğini HetRec 2011'de +%157,53 (0,081573 → 0,210075), LFM-1b'de ise +%293,88 (0,108585 → 0,427694) artırmıştır.

2. Kullanıcı profillerinin 50 sanatçıyla sınırlı olduğu HetRec 2011 veri kümesinde, eğitilmiş MF modelini değiştirmeden sıralama aşamasında %25 ağırlıkla (α* = 0,75) sosyal tercih eklenmesi NDCG@10 değerini 0,218773'e (+%4,14; p = 4,8441×10⁻⁸; Cohen's dz = 0,1354) ve önerilen benzersiz sanatçı sayısını 264'ten 615'e (+%132,95) taşımıştır. Buna karşılık kullanıcı başına ortalama 383 sanatçılık zengin geçmişe ve 175.883 sanatçılık geniş kataloğa sahip LFM-1b veri kümesinde kişisel MF modeli (k* = 64) zaten yüksek bir doğruluğa ulaşmış; doğrulamada seçilen %5 sosyal ağırlık (α* = 0,95) nihai testte NDCG@10 bakımından -%0,14 (0,427694 → 0,427097; Cohen's dz = -0,0220) gibi ihmal edilebilir bir fark üreterek pratik bir kazanç sağlamamıştır.

Gelecek çalışmalarda dört somut araştırma yönü öne çıkmaktadır: (i) aynı iki veri kümesi protokolünün örtük geri bildirime özelleşmiş ALS/WRMF ve BPR [2] modelleri üzerinde sınanması; (ii) tüm arkadaşlara eşit ağırlık vermek yerine eğitim dinleme geçmişi benzerliğine dayalı gürültü filtrelemeli komşu ağırlıklandırması uygulanması [8], [14]; (iii) kullanıcının kendi etkileşim sayısına göre dar profillerde sosyal ağırlığı artıran, derin profillerde ise α_u → 1,0 yakınsaması sağlayan uyarlanabilir birleştirme tasarlanması ve (iv) LFM-1b akustik/kültürel parça özniteliklerinin [18] cold-start sanatçı önerisi için hibrit biçimde sisteme dahil edilmesi.


## 11. Kaynaklar

- [1] Y. Koren, R. Bell, and C. Volinsky, "Matrix factorization techniques for recommender systems," Computer, vol. 42, no. 8, pp. 30–37, Aug. 2009, doi: 10.1109/MC.2009.263.
- [2] S. Rendle, C. Freudenthaler, Z. Gantner, and L. Schmidt-Thieme, "BPR: Bayesian personalized ranking from implicit feedback," arXiv preprint arXiv:1205.2618, 2012. [Online]. Available: https://arxiv.org/abs/1205.2618
- [3] M. Jamali and M. Ester, "A matrix factorization technique with trust propagation for recommendation in social networks," in Proc. 4th ACM Conf. Recommender Systems (RecSys), Barcelona, Spain, 2010, pp. 135–142, doi: 10.1145/1864708.1864736.
- [4] T. Zhao, J. McAuley, and I. King, "Leveraging social connections to improve personalized ranking for collaborative filtering," in Proc. 23rd ACM Int. Conf. Information and Knowledge Management (CIKM), Shanghai, China, 2014, pp. 261–270, doi: 10.1145/2661829.2661998.
- [5] X. He, K. Deng, X. Wang, Y. Li, Y. Zhang, and M. Wang, "LightGCN: Simplifying and powering graph convolution network for recommendation," in Proc. 43rd Int. ACM SIGIR Conf. Research and Development in Information Retrieval, 2020, pp. 639–648, doi: 10.1145/3397271.3401063.
- [6] B. Kitchenham and S. Charters, "Guidelines for performing systematic literature reviews in software engineering," Keele Univ. and Univ. of Durham, Joint Tech. Rep. EBSE-2007-01, 2007.
- [7] H. Lu and Z. Chen, "SocialJGCF: Social recommendation with Jacobi polynomial-based graph collaborative filtering," Applied Sciences, vol. 14, no. 24, Art. no. 12070, Dec. 2024, doi: 10.3390/app142412070.
- [8] Y. Duan, Y. Tu, Y. Lu, and X. Wang, "Improving graph collaborative filtering with view explorer for social recommendation," Journal of Intelligent Information Systems, vol. 62, pp. 1703–1724, 2024, doi: 10.1007/s10844-024-00865-w.
- [9] Z. Duan, C. Wang, and W. Zhong, "SSGCL: Simple social recommendation with graph contrastive learning," Mathematics, vol. 12, no. 7, Art. no. 1107, 2024, doi: 10.3390/math12071107.
- [10] M. Li, J. Li, L. Yang, and Q. Ding, "Self-supervised hypergraph learning for knowledge-aware social recommendation," Electronics, vol. 13, no. 7, Art. no. 1306, 2024, doi: 10.3390/electronics13071306.
- [11] Z. Sheng and L. Wei, "HS-SocialRec: A study on boosting social recommendations with hard negative sampling in LightGCN," Information, vol. 16, no. 5, Art. no. 422, 2025, doi: 10.3390/info16050422.
- [12] M. Lu, J. Chen, R. Chen, and X. Meng, "A recommender system for social networks using link prediction, clustering and genetic algorithm," Egyptian Informatics Journal, vol. 32, Art. no. 100784, 2025, doi: 10.1016/j.eij.2025.100784.
- [13] A. Aly, A. Ibrahim, and R. Kashef, "RAG-Rec: Retrieval augmented generation for robust personalized recommendation systems," Procedia Computer Science, vol. 275, pp. 1–8, 2026.
- [14] J. Li, S. Li, H. Zeng, and S. Zhuo, "Preference-guided debiasing and denoising social recommendation," Information, vol. 17, no. 5, Art. no. 473, 2026, doi: 10.3390/info17050473.
- [15] Y. Tian, T. Xu, Y. Hao, G. Yang, H. Qi, and Q. Zhao, "Dual-channel controllable diffusion network based on hybrid representations," Mathematics, vol. 14, no. 7, Art. no. 1144, 2026, doi: 10.3390/math14071144.
- [16] I. Cantador, P. Brusilovsky, and T. Kuflik, "2nd Workshop on Information Heterogeneity and Fusion in Recommender Systems (HetRec 2011)," in Proc. 5th ACM Conf. Recommender Systems (RecSys), Chicago, IL, USA, 2011, pp. 387–388. [Online]. Available: https://grouplens.org/datasets/hetrec-2011/
- [17] M. Schedl, "The LFM-1b dataset for music retrieval and recommendation," in Proc. ACM Int. Conf. Multimedia Retrieval (ICMR), New York, NY, USA, 2016, pp. 103–110, doi: 10.1145/2911996.2912004. [Online]. Available: https://www.cp.jku.at/datasets/LFM-1b/
- [18] E. Zangerle, "Culture-Aware Music Recommendation Dataset," Zenodo, Dataset v1, Oct. 9, 2019, doi: 10.5281/zenodo.3477842. [Online]. Available: https://zenodo.org/records/3477842
- [19] T. Duricic, D. Kowald, M. Schedl, and E. Lex, "Last.fm Social Connections," Zenodo, Dataset v1, Oct. 20, 2021, doi: 10.5281/zenodo.5585638. [Online]. Available: https://zenodo.org/records/5585638
- [20] T. Duricic, D. Kowald, M. Schedl, and E. Lex, "My friends also prefer diverse music," in Proc. IEEE/ACM Int. Conf. Advances in Social Networks Analysis and Mining (ASONAM), Nov. 2021, pp. 447–454, doi: 10.1145/3487351.3492706.
- [21] F. Pedregosa et al., "Scikit-learn: Machine learning in Python," Journal of Machine Learning Research, vol. 12, pp. 2825–2830, 2011.
