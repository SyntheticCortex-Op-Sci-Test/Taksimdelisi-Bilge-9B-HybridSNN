# Bilge-9B’yi eğitmeden SNN’e taşımak: hibritten tam SNN’e iki gün

**Baran Akyol**, AI Research Engineer · [syntheticcortex.dev](https://syntheticcortex.dev) · [LinkedIn](https://www.linkedin.com/in/baranakyol) · 1 Ocak 2027

> Sayfa numaraları [PDF](Bilge-9B-SNN_2-Gun_Rapor_TR_Baran-Akyol.pdf) içindir; 1. günün raporu da onun içinde.

## Amaç

Bu çalışmada amaç doğruluğu artırmak değil. Hazır bir dil modelinin ağırlıklarını alıp **hiç eğitmeden** darbeli bir sinir ağına (SNN) taşımak ve bildiklerini ne kadar koruduğunu görmek.

Transformer’da bütün nöronlar her kelimede çalışır, birbirine sayı gönderir ve milyarlarca çarpma yapılır. İnsan beyninde böyle değildir: nöronlar elektriksel darbelerle haberleşir, gerekmeyen nöron susar, bilgiyi darbenin zamanı da taşır. SNN bunu taklit eder.

SNN’den beklenen asıl kazanç **enerji**. Çarpmanın yerini toplama alır ve her nöron her an çalışmaz. Beyin yaklaşık 20 watt’la çalışıyor, bugünkü dil modelleri ise büyük ekran kartları istiyor. Nöromorfik çipler yaygınlaştıkça bu yol, modelleri telefonda, robotta ve internetsiz küçük cihazlarda çalıştırmaya yarayabilir. Çalışmanın araştırma değeri burada; bu da daha ilk adım.

Taşıdığımız model, TÜBİTAK BİLGEM’in 9 milyar parametreli Türkçe ağırlıklı modeli [Bilge-9B-base](https://huggingface.co/BILGEM-AI/Bilge-9B-base). Fikirler önce aynı mimarideki, yaklaşık 15 kat küçük bir modelde denendi, sonra Bilge’de ölçüldü. Raporda **“küçük model”** hep Qwen3-0.6B’dir; ne olduğu ve neden ondan başladığımız 7. sayfada.

## İki günün özeti

- **1. gün (31 Aralık 2026): hibrit SNN.** Ağırlıklar darbeyle okunmaya başladı; softmax, normalizasyon, kapı, Q·K, kelime tablosu ve çıktı katmanı klasik kaldı. Tam rapor bu belgenin içinde, **19. sayfadan** başlıyor. Ona getirilen düzeltmeler ve eklenen iki test **17. sayfada**.
- **2. gün (1 Ocak 2027): tam SNN.** Bu belgenin yeni içeriği. Klasik kalan her parçaya darbeli bir karşılık bulundu, en önemlisi Q·K’nın dalga (faz ve genlik) olarak hesaplanması. Laboratuvar notları **6. sayfada**, matematiği **11. sayfada**.

“Tam SNN” burada şu demek: model çalışırken **değişen iki sinyal hiç çarpılmıyor**. Kalan işlemler toplama, ikinin katıyla kaydırma, karşılaştırma ve önceden hazırlanmış sabit tabloya bakmak.

## Transformer, 1. gün ve 2. gün yan yana

| Parça | Transformer | 1. gün: hibrit SNN | 2. gün: tam SNN |
| --- | --- | --- | --- |
| Nöronlar arası sinyal | 16 bit sayı | zamana yayılmış ±1 darbe | aynı |
| Ağırlıkların okunması | çarpma, 16 bit | toplama, 8 bit | aynı |
| Etkisi küçük nöron | çalışır | etki eşiğinin altındaysa susar; yerine 64 boyutlu doğrusal telafi (dinlenme akımı) gelir | aynı; telafi de darbeli |
| Kapıdan uzak nöron | sonuna kadar hesaplanır | hata bütçeli erken durma: son darbeleri beklemez | aynı |
| Q·K puanı | çarpma ve toplama | klasik | **faz-genlik iç çarpımı:** fazlar çıkarılır, log2 genlikler toplanır, kosinüs tablodan okunur |
| Kelimenin sırası (RoPE) | Q ve K’yı döndüren çarpmalar | klasik | faza sabit bir sayı eklemek |
| Softmax | üstel alma ve bölme | klasik | **ikili gecikme kodu:** geride kalan kelime geç ateşler, etkisi 2<sup>−τ</sup> |
| V’nin aktarımı | pay ile çarpma | V darbeli, pay çarpması klasik | V darbeleri τ kadar gecikmeli bırakılır |
| Uzak kelime | okunur | seçmeli kuralla susar | **iki aşamalı frekans elemesi:** en güçlü 16 frekansta çok geride kalan kelimenin kalan 48 frekansı okunmaz |
| Normalizasyon (RMSNorm) | karekök ve bölme | klasik | **enerjiyle eşik ölçekleme:** kare toplamı darbelerle bulunur, bölme yerine ateşleme eşiği değişir |
| SiLU kapısı ve kapı × sinyal | üstel alma ve iki çarpma | klasik | iki yollu gecikme ve **log2 toplama** |
| Kelime tablosu ve çıktı katmanı | 16 bit, çarpma | 16 bit, çarpma | 8 bit, darbeli |
| İlk token | her seferinde hesaplanır | her seferinde hesaplanır | bir kez hesaplanıp sabitlenir |
| Son kelimenin seçimi | softmax ve örnekleme | softmax ve örnekleme | en yüksek yük; istenirse eşik halkası içinde gürültülü seçim |

### Yeni adlar ne demek?

- **Faz-genlik iç çarpımı.** Q ve K, 64 ayrı frekansta birer dalga gibi yazılır: dalganın boyu genlik, başlangıç noktası fazdır. Aynı fazdaki dalgalar birbirini güçlendirir, ters fazdakiler söndürür. Bu etkileşimin toplamı matematikte Q·K’nın kendisidir; yeniden eğitim gerekmez.
- **İkili gecikme kodu.** En yüksek puanlı kelime önce ateşler. Ondan `ln 2 ≈ 0,69` puan geride kalmak payı yarıya indirir, bu da bir adım geç ateşlemek demektir.
- **İki aşamalı frekans elemesi.** Bir kelimenin ilgisiz olduğu, dalgaların en güçlü 16 frekansından anlaşılır. Öyleyse kalan 48 frekansına hiç bakılmaz. Metin uzadıkça daha çok kelime elenir.
- **Enerjiyle eşik ölçekleme.** Normalizasyon, sinyali büyüklüğüne böler. Burada sinyal bölünmez; büyüklük (kareler toplamı) tek bir nöronda toplanır ve herkesin ateşleme eşiğini o kadar yükseltir. Sonuç aynıdır, bölme yoktur.
- **log2 toplama.** İki sayının log2’sini toplamak, onları çarpmakla aynıdır. Kapı ile sinyalin çarpımı bu yolla toplamaya döner.
- **Hata bütçeli erken durma** ve **etki eşiği** 1. günden geliyor: 29. ve 28. sayfalar.

## En önemli sonuçlar: Bilge-9B

Üç model ilk kez **aynı düzenekte** ölçüldü: aynı metinler, aynı sorular, aynı koşu. Karşılaştırma noktası, aynı ağırlıkların düz 8 bit transformer hâlidir.

![Bilge-9B: 8 bit transformer, 1. gün hibrit ve 2. gün tam SNN](charts/fig7_tr.svg)

| Ölçü | 8 bit transformer | 1. gün: hibrit | 2. gün: tam SNN |
| --- | --- | --- | --- |
| Korunan cevap, 385 soru | 385 | 381 | **383** |
| Bunların Türkçe olanı, 135 | 135 | 131 | **134** |
| Kalite kaybı, 256 token | 0 | %3,8 (±0,8) | **%3,7 (±0,8)** |
| Kalite kaybı, 2.048 token | 0 | %3,1 (±0,9) | **%3,5 (±0,7)** |
| TurkishMMLU, 900 zor soru (iki yazımla) | 448 / 442 | 439 / 437 | **448 / 423** |
| Toplama, çarpma başına (katmanlar) | | 1,20 | **1,21** |
| İşlem enerjisi, katmanlar (hesap) | 100 | 40 | **40** |
| Darbeyle çalışan parametre | | %87 | **%100** |

Kalite kaybı, perplexity’deki artıştır; düşük olan iyidir. 8 bit model orijinale çok yakındır: 1. günün ölçümünde orijinalin bildiği 269 yeni sorunun 268’ini korudu (23. sayfa). Orijinal Bilge bu düzenekte ayrıca ölçülmedi.

**Kısaca:** klasik kalan bütün parçalar darbeye geçti. Bilinen cevaplar ve %60 enerji kazancı yerinde kaldı, Türkçede üç cevap daha korundu. Zor sınavda 1. günle arasında fark gösterilemedi; yazımlardan birinde 8 bit modelin 19 soru gerisinde kaldı.

**Bu sonuçlar dört sınırla okunmalı**
- Enerji bir pil ölçümü değil, işlem sayısından hesap. Bellek ve tablo okumaları dahil değil.
- Gerçek bir SNN çipinde henüz çalıştırılmadı.
- Gerçek zaman döngüsü (her darbenin adım adım işlenmesi) yalnızca küçük modelde doğrulandı.
- Dil modelini tümüyle darbeli yapan başka çalışmalar da var. Alana katkımız ve ayrıldığımız yerler 14. sayfada.

## Avantajlar

Düzeyler, etkinin büyüklüğüne ve kanıtına göre bizim değerlendirmemizdir. “Küçük”, Qwen3-0.6B demektir. Son sütun, 2. günde 1. güne göre ne değiştiğini gösterir: ▲ iyileşti, ＝ korundu, ▼ geriledi, ★ yeni.

### Yüksek

| Avantaj | Sayı | Tür | 2. gün |
| --- | --- | --- | --- |
| Çalışırken değişen iki sinyal hiç çarpılmıyor | Darbeyle çalışan parametre %87’den %100’e; softmax, normalizasyon, kapı ve Q·K dahil | yöntem | ★ |
| İşlem enerjisi düşük | 8 bit transformer’a göre %60, aynı nöronları susturan 8 bit modele göre %55, orijinale göre yaklaşık %92 az | hesap | ＝ |
| Her darbe 8 bitlik bir tam sayı ekliyor | Bilge’de adım ağırlığa katlanınca kayıp %3,7’den %3,8’e, yani değişmedi; küçük modelde %6,5’e çıktı (17. sayfa) | ölçüldü | ★ |
| 8 bit sinyalli transformer’dan daha az kayıp | %3,7’ye karşı %11,9 (basit bir 8 bit yöntemiyle) | ölçüldü | ★ |
| Bilinen cevaplar korunuyor | Bilge’de 8 bit modelin bildiği 385 cevabın 383’ü (%99,5) | ölçüldü | ＝ |
| Türkçe bilgi korunuyor | 135 Türkçe cevabın 134’ü (%99,3); 1. günün hibriti aynı ölçümde 131 | ölçüldü | ▲ |
| Eğitim ve metin gerekmiyor | Hazırlıkta rastgele tokenlar; 2. günün küçük model ayarında ayrıca modelin kendi yazdığı metin | yöntem | ＝ |
| Bilgi darbenin zamanında taşınıyor | Darbelerin zamanı karışınca model çöküyor (küçük: kayıp 2,35’ten 16,5’e; 1. gün Bilge’de uyum %86’dan %9’a) | ölçüldü | ＝ |
| Darbe döngüsü kanıtlandı | Adım adım çalışan döngü ile formül arasında puan farkı 0 (küçük, 88 token) | ölçüldü | ▲ bütün parçalar dahil |
| Model küçük | 18,1 GB’tan 9,7 GB’a (1. günde 10,8 GB); kelime tablosu ve çıktı da 8 bite indi | ölçüldü | ▲ |

### Orta

| Avantaj | Sayı | Tür | 2. gün |
| --- | --- | --- | --- |
| Üstel alma, bölme ve karekök kalktı | Softmax, RMSNorm ve SiLU’nun hepsi eşik, gecikme ve tabloyla yapılıyor | yöntem | ★ |
| Q·K ucuzladı | Küçük modelde başlık ve kelime başına 267 toplamadan 151’e, 2.048 tokende 105’e | ölçüldü | ★ |
| Metin uzadıkça eleme artıyor | Küçük modelde sonuna kadar okunan kelime: 200 tokende %71, 2.048 tokende %40 | ölçüldü | ★ |
| Kelimenin sırası bedavaya geliyor | RoPE döndürmesi faza bir sayı eklemeye indi | yöntem | ★ |
| Nöronlar susuyor | Bilge’de her kelimede %19, yaklaşık 98 bin nöron | ölçüldü | ＝ |
| Kapıdan uzak nöron erken bırakıyor | Bilge’de toplama 1,63’ten 1,21’e, %26 az | ölçüldü | ＝ |
| Ek toplama istemeyen iyileştirme yolu var | Faz saati 1.024’ten 4.096 adıma, eşik tabloları inceltilince küçük modelde sapma 0,050’den 0,030’a | ölçüldü | ★ |
| Değişen sinapsa gerek kalmadı | K’nın fazı ve genliği, V’nin darbeleri bellekte bekler; bağlantılar sabittir | yöntem | ★ |
| Düz 8 bite yakın hız | Bilge, ekran kartında: 82,8 ms’ye karşı 74,5 ms; küçük model, bilgisayarda: 46,8 ms’ye karşı 41,0 ms | ölçüldü | ▼ 1,05 kattan 1,11-1,14 kata |

### Düşük

| Avantaj | Sayı | Tür | 2. gün |
| --- | --- | --- | --- |
| Rastgele cevap softmax’sız mümkün | Eşik halkası ve küçük gürültüyle çeşitlilik %0’dan %75’e, metin dağılmadan (küçük, 4 istem) | ölçüldü | ★ |
| Az zaman adımı yetiyor | Küçük modelde en çok 14-20 adım | ölçüldü | ＝ |
| Fazı bulmak ucuz | 10 adımlık döndürme, yalnızca kaydırma ve toplama; toplam işin %0,3’ü (küçük) | ölçüldü | ★ |
| İlk token bedava | Bir kez hesaplanıp saklanıyor | yöntem | ★ |
| Paket çok küçük (küçük model) | 1,50 GB’tan 0,64 GB’a | ölçüldü | ▲ |
| Sınırı aşan sinyal düzeltildi | 1. günden kalan 16 bitlik sınır ilk kelimenin sinyalini %42 kesiyordu | ölçüldü | ▲ |

1\. günün bütün avantajları: 20. sayfa.

## Dezavantajlar

Burada yalnızca **bizim mimarimizin getirdiği** bedeller var; her dil modelinde bulunan sorunlar yazılmadı.

| Dezavantaj | Ölçüsü | Neden? | 2. gün |
| --- | --- | --- | --- |
| Kalite 8 bit transformer’ın biraz gerisinde | Bilge’de %3,7; tek bir metinde en çok %8,6 | Darbe adımları ve tablolar yuvarlama getirir | ＝ |
| Kelime seçimi bazen ayrılıyor | Aynı token %88 | Yakın puanlı kelimelerde küçük oynama seçimi değiştirir | ＝ |
| Zor sınavda sorunun yazımına duyarlı | TurkishMMLU yönergeli yazımda 442’ye karşı 423; yönergesiz yazımda 448’e 448 | Yakın puanlı şıklarda küçük oynama seçimi değiştiriyor; neden özellikle bu yazımda olduğu bilinmiyor | yeni ölçüldü |
| Erken durma uzun metinde hata biriktiriyor | Kayıp %3,5; erken durma kapalıyken %2,1 | Beklenmeyen son darbelerin hatası toplanıyor | ＝ 1. günde %3,1, fark oynama payında |
| Düz 8 bitten biraz yavaş | 1,11-1,14 kat | Çok sayıda küçük ek işlem; bu donanımlar darbe için tasarlanmadı | ▼ |
| Ağırlıklar daha çok okunuyor | Katmanlarda 1,21, çıktı katmanında 2,06 kat | Bir değer birden çok darbe gönderir; bellek pahalıysa enerji kazancı erir | ＝ |
| Zaman ince ölçülmeli | 4.096 adımlı faz saati | Kalite, zamanın hassaslığından geliyor; çipte gecikme veya hassas saat ister | ▼ yeni bedel |
| Bütün katmanı dinleyen nöronlar var | Katman başına enerji nöronu ve kelime yarışı | Ölçek ve öndeki kelime, herkes ateşlemeden bilinemez | ▼ yeni bedel |
| Nörondan tablo okuması istiyor | Kosinüs ve 2’nin kesirli üsleri | Basit ateşleyen nöron yetmez, programlanabilir çip gerekir | ▼ yeni bedel |
| Yuvarlamaya duyarlı | Küçük modelde milyonda bir oynama, kelimelerin %12-16’sını değiştirebiliyor | Sınırdaki bir eşik bütün başlığı etkiler; kalite aynı düzeyde kalır, metin farklılaşır | yeni ölçüldü |

---

# 2. gün laboratuvar notları

İlk kez okuyanlar için: darbenin nasıl sayı taşıdığı 1. günde anlatıldı (27. sayfa). Buradaki her şey onun üstüne kuruldu.

## Kurallar

Ölçütler testlerden önce yazıldı:

- **Bir parça “geçti” demek için:** kalite kaybı en fazla %5, modelin bildiği cevapların en az %95’i korunuyor.
- **Bir kural “işe yarıyor” demek için:** aynı kuralın rastgele karşılığından, ölçüm oynamasını aşacak kadar iyi olmalı.
- **Ayar** küçük modelde ve sınav dışındaki metinlerle seçildi. Bilge’de hiçbir ayar değiştirilmedi.
- Tutmayan denemeler de yazıldı.

Parantez içindeki ± değerleri ortalamanın iki standart hatasıdır.

## Benchmark: Bilge-9B

İki T4 ekran kartı. Kısa metin 24 parça × 256 token, uzun metin 6 parça × 2.048 token (ikinci yarısı puanlandı). “Yeni” ve “eski” sorular, 1. gündeki iki soru setidir (23. sayfa). Baştaki tablonun ayrıntıları:

| Ölçü | 8 bit | 1. gün hibrit | Tam SNN, erken durma açık | Tam SNN, erken durma kapalı |
| --- | --- | --- | --- | --- |
| Perplexity, kısa / uzun | 23,47 / 15,39 | | | |
| Kayıp, kısa metin | 0 | %3,8 (±0,8) | %3,7 (±0,8) | %3,2 (±0,5) |
| En kötü kısa metin | | %9,6 | %8,6 | %5,9 |
| Kayıp, uzun metin | 0 | %3,1 (±0,9) | %3,5 (±0,7) | %2,1 (±0,6) |
| Aynı token, kısa / uzun | | %88 / %89 | %88 / %88 | %89 / %90 |
| Yeni sorular, korunan | 268 | 268 | 267 | 267 |
| Eski sorular, korunan | 117 | 113 | 116 | 117 |
| Türkçe olanlar, yeni / eski | 76 / 59 | 76 / 55 | 76 / 58 | 76 / 59 |
| TurkishMMLU, yönergesiz / yönergeli | 448 / 442 | 439 / 437 | 448 / 423 | 437 / 425 |
| Toplama, çarpma başına (katmanlar) | | 1,20 | 1,21 | 1,63 |
| Aynısı, çıktı katmanı | | klasik | 2,06 | 2,06 |
| İşlem enerjisi, katmanlar (hesap) | 1 | 0,40 | 0,40 | 0,54 |
| Açık nöron | %100 | %81 | %81 | %81 |

Çıktı katmanı da sayılınca enerji, 8 bit transformer’ın yaklaşık 0,42’si olur.

### TurkishMMLU nasıl okunmalı?

900 soru, beş örnekli, iki ayrı yazımla soruldu: yönergesiz ve başında “doğru cevabını ver” yönergesi olan (1. gündeki yazım). Rastgele cevap %20’dir. Aralıklar, aynı sorulardaki farkın %95 aralığıdır.

| 8 bit modele göre fark, puan | Yönergesiz | Yönergeli | İkisi birlikte |
| --- | --- | --- | --- |
| 1. gün hibrit | −1,0 [−2,9; +0,9] | −0,6 [−2,7; +1,5] | −0,8 [−2,5; +0,9] |
| **Tam SNN, 2. gün** | **0,0 [−1,9; +1,9]** | **−2,1 [−4,3; 0,0]** | **−1,1 [−2,7; +0,6]** |

- Tam SNN ile hibrit arasında fark gösterilemedi: −0,3 puan [−1,7; +1,2].
- Yönergeli yazımda sınırda bir düşüş var. Yalnızca iyi çıkan yazımı vermek yanıltıcı olurdu, bu yüzden ikisi de burada.
- Toplam puan yakın olsa da cevaplar birebir aynı değil: tam SNN, 8 bit modelin doğrularının %91,3’ünü (yönergesiz) ve %86,9’unu (yönergeli) korudu. Hibritte bu oranlar %90,8 ve %88,9.

### Üretim hızı, Bilge-9B

| Model | Token başına | Düz 8 bite göre |
| --- | --- | --- |
| Düz 8 bit transformer | 74,5 ms | 1 |
| **Tam SNN, 2. gün** | **82,8 ms** | **1,11 kat** |

İki T4 ekran kartı, 12 ölçümün ortancası, aynı kod düzeni; erken durma kapalı, çünkü ekran kartında iş azaltmıyor. 1. günde yayımlanan paket hızlı ayarında token başına yaklaşık 600 ms istiyordu; farkın çoğu yeni yazılan koddan geliyor.

### İndirilebilir paket

Tam SNN, [SClabs-Bilge.FullSNN](https://huggingface.co/ScortexLabs/SClabs-Bilge.FullSNN) adıyla Hugging Face’te. Yukarıdaki tablolar araştırma koduyla ölçüldü; aynı soruları ve metinleri indirilen paketin kendisiyle de tekrarladık:

| Paket, 9,7 GB | Varsayılan | Erken durma kapalı | Hızlı mod |
| --- | --- | --- | --- |
| Korunan cevap, 385 soru | 382 | 383 | 383 |
| Türkçe olanlar, 135 | 133 | 135 | 135 |
| Kayıp, kısa / uzun metin | %3,2 / %3,2 | %3,1 / %2,5 | %2,6 / %2,5 |
| Token başına süre | 1,02 s | 0,80 s | 0,22 s |

Küçük farklar, tam eşikte kalan değerlerin öbür yana yuvarlanmasından gelir. TurkishMMLU paketle tekrarlanmadı. Hızlı mod yaklaşık 19 GB ekran kartı belleği ister.

## Küçük modelden Bilge’ye

**Küçük model**, Alibaba’nın açık modeli Qwen3-0.6B’dir: 0,6 milyar parametre, 28 katman, 1,5 GB. Bilge ile aynı mimariyi kullanır, yani attention, normalizasyon ve kapı aynı biçimde çalışır; Bilge yaklaşık 15 kat büyüğüdür. Dizüstü bilgisayarda çalıştığı için bir fikri dakikalar içinde sınamaya yarar. Zayıf yanı Türkçesi: 79 Türkçe sorunun 46’sını biliyor, Bilge 76’sını.

İzlediğimiz yol:

1. Her fikir küçük modelde tek başına denendi, tutmayanlar burada elendi.
2. Tutanlar birleştirildi, ayar burada seçildi.
3. Gerçek zaman döngüsü burada doğrulandı.
4. Aynı motor, **hiçbir ayarı değiştirilmeden** Bilge’ye taşındı.
5. Aynı sınav iki modelde de yapıldı:

| Tam SNN, erken durma açık | Küçük model (0,6B) | Bilge (9B) |
| --- | --- | --- |
| Kalite kaybı, kısa metin | %2,0 (±1,1) | %3,7 (±0,8) |
| Kalite kaybı, uzun metin | %1,9 (±0,8) | %3,5 (±0,7) |
| Korunan cevap | 263/274 (%96,0) | **383/385 (%99,5)** |
| Türkçe olanlar | 54/61 (%88,5) | **134/135 (%99,3)** |
| Toplama, çarpma başına | 1,45 | **1,21** |
| 8 bite göre enerji (hesap) | %52 az | **%60 az** |
| Susan nöron | %13 | **%19** |

**Büyüğe geçince ne oldu?** Bilgi daha iyi korundu, en belirgin fark Türkçede: küçük model Türkçe cevapları kıl payı bildiği için küçük bir oynama cevabı deviriyordu, Bilge’de bu neredeyse kayboldu. Enerji kazancı da büyüdü, çünkü Bilge’de daha çok nöron susuyor ve uzak nöronlar daha erken bırakıyor. Bedeli, perplexity kaybının biraz artması.

Küçük modelin 1. gündeki süreleri 26. sayfada.

## Tutan denemeler, sırasıyla

Aşağıdaki sayılar küçük modelden. Her satırda yalnızca o parça değişti.

| Deneme | Kalite kaybı | Bilinen cevap | Karar |
| --- | --- | --- | --- |
| Softmax → ikili gecikme kodu, bölmesiz | %1,6 (±1,6) | %100 (70 soru) | ✅ |
| SiLU → iki yollu gecikme | %1,4 (±1,3) | %97,1 | ✅ |
| Bunlar + enerjiyle eşik ölçekleme | %3,2 (±1,1) | %98,6 | ✅ |
| Son kelimeyi en yüksek yükle seçmek | 0 | %100 | ✅ |
| Hepsi, 1. günün darbeleriyle birlikte | %3,6 (±2,0) | %100 | ✅ |
| Q·K → faz-genlik iç çarpımı, 1.024 adımlı saat | %2,9 (±0,9), 24 metin | 212/217 | ✅ |
| İki aşamalı frekans elemesi | yukarıdakinin içinde | | ✅ toplama 267 → 151 |
| Faz saati ve tabloları inceltmek | %2,5 (±0,9), 24 metin | 214/216 | ✅ ek toplama yok |

### Fazın saati ne kadar ince olmalı?

![Faz saati inceldikçe sapma çarpmalı hesabın düzeyine iniyor](charts/fig9_tr.svg)

Sapma, modelin tahmininin düz 8 bit modelden ne kadar ayrıldığıdır (KL, düşük olan iyidir). 1.024 adımda faz yöntemi, darbeli çarpmayla aynı düzeye iniyor. Fazlar kelimeler arasında karıştırılınca sapma 9,8’e çıkıyor ve model çöküyor: ilişkiyi gerçekten faz taşıyor.

### İki aşamalı eleme ne kadar cesur olabilir?

| Sınır (öndekinden geride kalma) | Kelime ve başlık başına toplama | Kalite kaybı |
| --- | --- | --- |
| Eleme yok | 192 | %1,8 |
| **9 puan (seçilen)** | **151** | değişmedi (ayrı metinlerde ölçüldü) |
| 7 puan | 116 | %3,9 |
| 5 puan | 84 | %19 |
| 3 puan | 65 | %120 |

### Enerji ile doğruluk arasındaki seçim

Erken durma açılınca küçük modelde Türkçe cevaplar 42, 38 ve 40 arasında oynadı (kapalı, yarı, tam). Düzenli bir düşüş yok: küçük model Türkçe cevapları kıl payı biliyor (doğru cevap ortanca 1,2 puan önde, diğer sorularda 3,7). Bilge’de öndelik daha büyük olduğu için aynı kural 135 Türkçe cevaptan yalnızca birini değiştirdi.

## Tutmayan fikirler ve nedenleri

| Fikir | Ne oldu? | Neden tutmadı? |
| --- | --- | --- |
| Q ve K’yı tamamen çıkarmak | Model çöktü | Hangi kelimeye bakılacağı bilgisi yok oluyor |
| Q ve K yerine 64 boyutlu kelime haritası | Bütün katmanlarda çöktü; başlıkların %10’unda bile kayıp %5,6 | Gerçek Q ve K bile 64 boyuttan hesaplanınca kayıp %280; bilgi bu boyuta sığmıyor |
| Nöronların manifoldu | Rastgele arkadaştan iyi değil | 28 katmanın yalnızca 2’sinde belirgin yüzey var; arkadaşlık metne göre değişiyor |
| Kelimelerin manifoldu | Hata 0,335; rastgele yolla 0,316 | Yüzey var, ama yakınlık iki yönlü, dikkat tek yönlü: arayan ile aranan aynı şey değil |
| Halka kuralı (yakın grupların yarışı), nöron seçiminde ve attention’da | Fark gösterilemedi | Odak değişimi seçimlerin en fazla %1’inde oluyor; model birkaç kelimeyi farklı güçlerle karıştırmak istiyor |
| Normalizasyonu tamamen atmak | Attention girişinde tek başına kalktı (%1,0), her şeyle birlikte %6,8 | İlk kelimenin sinyali tipiğin 200-500 katı; MLP girişinde hata katlanarak büyüyor |
| Ateşleme sıklığını saymak | En iyi hâli %20 kayıp | Bilgi kaç kez ateşlediğinde değil, ne zaman ateşlediğinde |
| Tek kazanan kelime | Çöktü | Aynı neden: karışım gerekiyor |
| SiLU yerine ReLU | Çöktü | Kapının eksi tarafı da bilgi taşıyor |
| Erken durma kararını 8 adım öncesinden vermek | Sapma 0,042’den 0,046’ya | Karar için gereken darbeler henüz gelmemiş oluyor |

İki ders çıktı. Halka kuralının “öndekine yakın olanlar” kısmı nöronlarda değil, **son kelimenin seçiminde** işe yaradı. Manifoldun tutmaması da aramayı “yakınlık”tan, arayan ve aranan dalgayı ayrı tutan **faz etkileşimine** yöneltti.

## Yaptığımız hatalar

- **Kısayol ile gerçek döngü önce tutmadı.** Aynı modelde kelimelerin %20’si farklı çıktı. Nedenini iki kez yanlış tahmin ettik. Asıl neden, iki adımın tam ortasında kalan değerlerin (örneğin 1,5) farklı yuvarlanmasıydı. Bütün nöronlara ikinin katlarıyla çakışmayan küçük bir sabit akım ekledik; fark sıfıra indi.
- **16 bitlik sınır.** 1. günden kalan sınır, ilk kelimenin dev sinyalini %42 kesiyordu.
- **İki ayarın sayısını karıştırdık.** “%51 az enerji” ile “213 doğru cevap” küçük modelde ayrı ayarlardandı. Düzeltildi; tablolarda her sayı kendi ayarıyla duruyor.
- **Türkçe ayrı sayılmamıştı.** Küçük modelin ilk sınavında genel koruma %96,3 iken Türkçede %83’tü (39/47).
- **İlk hız ölçümü 4 kat yavaş çıktı,** çünkü kod topluca işliyordu ve hız için yazılmamıştı.

---

# Matematik

Semboller: `s(t) ∈ {−1, 0, +1}` darbe, `B` zaman adımı sayısı, `b` ölçek, `τ` gecikme, `H` katman genişliği. Temel zaman kodu (27. sayfa):

```math
V(0)=\frac{x}{2^B},\qquad s(t)=\begin{cases}\operatorname{sgn}V & |V|\ge \tfrac23\\ 0 & \text{yoksa}\end{cases},\qquad V\leftarrow 2\,(V-s),\qquad n=\sum_t 2^{B-t}s(t)=\mathrm{yuvarla}(x)
```

Son adımda eşik 1/2’dir. Güçlü sinyal erken ateşler; `t` adım geç gelen darbenin etkisi yarılanır.

## 1. Normalizasyon: enerjiyle eşik ölçekleme

RMSNorm `x = γ·h/b` hesaplar, `b = √(Σh²/H)`. Kareyi, her nöronun kendi darbesiyle kendi yükünü okuması verir:

```math
\sum_j h_j^2\;\approx\;\sum_j\sum_t 2^{B-t}\,s_j(t)\,a\,h_j,\qquad \log_2 b=\frac1r\,\mathrm{yuvarla}\!\left(\frac r2\log_2\frac{\sum_j h_j^2}{H}\right)
```

`a` sabit darbe adımıdır. log2, yükün hangi sabit eşiği aştığından okunur. Sonra bölmek yerine eşik değişir:

```math
\left|\frac{h_j\gamma_j}{b\,s_j}\right|\ge\tfrac23\;\Longleftrightarrow\;\left|h_j\,2^{-k_j}\right|\ge\tfrac23\,b,\qquad s_j=|\gamma_j|\,2^{k_j}
```

Darbe adımı `s_j`, `γ_j`’nin ikinin katı olarak seçildiği için okuma yalnızca kaydırmadır. Ayar: `r = 256`.

## 2. Q ve K’nın dalgaya çevrilmesi

Modelin her attention başlığında 128 sayı, 64 çift hâlinde durur. Her çift `(x_f, x_{f+64})` bir dalgadır:

```math
A_f=\sqrt{x_f^2+x_{f+64}^2},\qquad \varphi_f=\operatorname{atan2}(x_{f+64},\,x_f)
```

Bunu darbeyle bulmak için nöron çifti adım adım döndürülür. Her adımda verdiği ±1 darbe dönüş yönüdür:

```math
s_i=\operatorname{sgn}(b_i),\quad a_{i+1}=a_i+s_i2^{-i}b_i,\quad b_{i+1}=b_i-s_i2^{-i}a_i,\qquad \varphi=\sum_i s_i\arctan 2^{-i},\quad A=\frac{a_{\mathrm{son}}}{1{,}6468}
```

Yalnızca kaydırma ve toplama var; faz, darbelerin sabit sinapslarla toplamıdır. Bu, CORDIC adıyla 1959’dan beri bilinen yöntemdir. Normalizasyon log2’de çıkarmaya döner ve genlik log2 olarak saklanır:

```math
\alpha_f=\frac1R\,\mathrm{yuvarla}\big(R(\log_2A_f-\log_2 b-\log_2\sigma)\big),\qquad \theta_f=\mathrm{yuvarla}\!\left(\frac{P\,\varphi_f}{2\pi}+p\,\omega_f\right)\bmod P
```

`σ` sabit darbe adımı, `p` kelimenin sırası, `ω_f` frekansın sabiti. Yani RoPE döndürmesi faza `p·ω_f` eklemekten ibarettir. Ayar: `P = 4096`, `R = 128`.

## 3. Faz-genlik iç çarpımı

```math
q_i\cdot k_j=\sum_{f=1}^{64}A^q_fA^k_f\cos(\varphi^q_f-\varphi^k_f)=\sum_{f=1}^{64}2^{\,\alpha^q_f+\alpha^k_f}\,C\big[(\theta^q_f-\theta^k_f)\bmod P\big]
```

`C` sabit kosinüs tablosudur. Her frekansta bir çıkarma, bir toplama, bir tablo okuması ve kaydırma, bir de birikime ekleme yapılır: 64 frekans için 192 toplama. Bu bir yaklaşıklık değil, kosinüs fark formülüdür; yaklaşıklık yalnızca `P` ve `R` yuvarlamalarından gelir.

**Aynı sonucun ikinci yolu**, dalgaları üst üste bindirip enerjiyi okumaktır:

```math
q\cdot k=\tfrac12\big(|q+k|^2-|q|^2-|k|^2\big)
```

Küçük modelde çarpmayla birebir aynı sonucu verdi, ama daha pahalı (431 toplama), bu yüzden seçilmedi.

## 4. İki aşamalı frekans elemesi

`F₁`, Q’nun genliği en büyük 16 frekansı olsun (güçlü olan erken ateşlediği için zaten önce gelir). Önce yalnızca bunların puanı toplanır:

```math
S^{(1)}_{ij}=\sum_{f\in F_1(i)}2^{\alpha^q_f+\alpha^k_f}C[\cdot],\qquad \text{devam}\;\Longleftrightarrow\;\max_m S^{(1)}_{im}-S^{(1)}_{ij}\le W+m_0
```

`W` susma penceresi, `m₀ = 2` paydır. Koşulu sağlamayan kelimenin kalan 48 frekansı okunmaz.

## 5. Softmax: ikili gecikme kodu

```math
\Delta_{ij}=\max_m S_{im}-S_{ij},\qquad \tau_{ij}=\mathrm{yuvarla}\!\left(\frac{p_1\Delta_{ij}}{\ln2}\right),\qquad e^{-\Delta}=2^{-\Delta/\ln 2}\approx2^{-\tau/p_1}
```

`W = 8` puandan geride kalan kelime susar. Paylar toplamı da ikinin katına yuvarlanır ve çıkış nöronunun eşiğini ölçekler, bölme olmaz:

```math
Z_i=2^{\,\mathrm{yuvarla}\left(p_2\log_2\sum_j2^{-\tau_{ij}/p_1}\right)/p_2},\qquad o_i=\frac1{Z_i}\sum_j2^{-\tau_{ij}/p_1}v_j
```

Ayar: `p₁ = 4`, `p₂ = 128`.

## 6. V’nin gecikmeli darbeleri

V’nin darbeleri bellekte bekler. Kelime `τ` kadar geç ateşlerse darbeler de o kadar geç bırakılır:

```math
2^{-\tau/p_1}v_j=\sum_t 2^{\,B-t-\tau/p_1}\,s_{v_j}(t)
```

Bağlantı sabittir; bir darbe, ancak kelimesi de ateşlediyse geçer. `p₁ = 4` olduğu için dört ayrı dal kullanılır ve dallar sabit `2^{-ρ/4}` ağırlıklarıyla birleşir.

## 7. Kapı: iki yollu gecikme ve log2 toplama

SiLU’nun sigmoid’i, yükü 0 olan bir rakiple iki kişilik softmax’tır:

```math
\mathrm{SiLU}(g)=g\,\frac{e^g}{e^g+e^0}\approx g\,2^{-d/r},\qquad \tau=\mathrm{yuvarla}\!\left(\tfrac{r|g|}{\ln2}\right),\qquad d=\begin{cases}\kappa(\tau)&g\ge0\\ \tau+\kappa(\tau)&g<0\end{cases}
```

`κ(τ) = yuvarla(r·log2(1 + 2^{−τ/r}))` sabit tablodur. Kapı ile sinyalin çarpımı log2’de toplamadır:

```math
\log_2|y|=\log_2|g|-\frac dr+\log_2|u|,\qquad \operatorname{sgn}y=\operatorname{sgn}g\cdot\operatorname{sgn}u
```

Nöron yalnızca `log2|g| − d/r` kendi sabit eşiğini aşarsa ateşler; aşmazsa sinyal ve çıkış ağırlıkları hiç okunmaz (etki eşiği, 28. sayfa). Ayar: `r = 32`.

## 8. Hata bütçeli erken durma

1\. günün kuralı yeni kapıyla kullanıldı (29. sayfa). Son `b` darbe beklenmezse nöronun yükündeki tipik hata yaklaşık `2^b` katına çıkar. Ayrılan hata bütçesi sabit olduğundan karar bir karşılaştırmadır (bütçe tipik hatayı tutar, en kötü durumu garanti etmez):

```math
b_g=\max\Big\{b\le5:\;2^{b}\Big(2^{-d/r}+0{,}1\Big)\le \frac{\varepsilon}{\bar u_i\,\nu_i}\Big\}
```

`ū_i` nöronun tipik etkisi, `ν_i` giriş darbelerinin o nörondaki yuvarlama gürültüsü, `ε` katmanın hata bütçesidir. Hepsi önceden hesaplanır.

## 9. Son kelime: eşik halkası

Öndekine oranı en az `a` olan kelimeler birinci halkadır. İçlerinden biri, yüke Gumbel gürültüsü eklenerek seçilir:

```math
\mathcal R=\{j:\;z_j\ge\max_m z_m+\ln a\},\qquad j^\ast=\arg\max_{j\in\mathcal R}(z_j+G_j)
```

`a → 0` iken bu, softmax örneklemesinin aynısıdır; `a = 1` iken hep en güçlü kelimedir.

## 10. Enerji hesabı

45 nm’de toplama 0,1 pJ, 8 bit çarpma ve toplama 0,3 pJ alındı (30. sayfa):

```math
\frac{E_{\mathrm{SNN}}}{E_{8\,\mathrm{bit}}}=\frac{0{,}1\,N_{\mathrm{toplama}}}{0{,}3\,N_{\mathrm{carpma}}}=\frac{1{,}21}{3}\approx0{,}40
```

Sayıma ağırlık okuyan darbeler, Q·K, V aktarımı ve dinlenme akımı girer. Bellek ve tablo okumaları, karşılaştırmalar ve enerji nöronu girmez; son ikisi küçük modelde toplam toplamanın %1’inin altında.

---

# Kanıt: gerçek zaman döngüsü

Büyük testler, darbelerin sonucunu doğrudan veren formülle yapıldı. Formülün doğru olduğunu göstermek için küçük model ikinci bir kodla, her darbe zaman adımı adım işlenerek çalıştırıldı. Bu kodda yalnızca toplama, kaydırma, karşılaştırma ve sabit tablo var.

| Kontrol | Sonuç |
| --- | --- |
| Türkçe metin, 48 token, 28 katman | Aynı token %100, puan farkı 0 |
| İngilizce metin, 40 token, 28 katman | Aynı token %100, puan farkı 0 |
| Darbelerin yalnızca zamanı karışık | Kayıp 2,35’ten 16,54’e, model çöktü |
| Motorun bütün adımları çok ince seçilince | Düz 8 bit modelle aynı (sapma 0,0000) |

Kontrol çift hassasiyette ve 1.024 adımlı saatle yapıldı. Bilge’de ve 4.096 adımlı saatle tekrarlanmadı. 1. günün döngü kontrolü: 23. sayfa.

---

# Özgünlük ve literatürdeki yeri

Hazır bir dil modelini eğitmeden ve tümüyle darbeli çalıştırmak genç bir alan: bulduğumuz çalışmaların neredeyse hepsi 2025 ve 2026’dan. Bu alanın içinde, **modelin öğrenilmiş dikkatini dalga olarak okumak** taramamızda karşılığına rastlamadığımız bir köşe. Az çalışılmış bir yerde olduğumuz izlenimini edindik.

### Alana katkımız

1. **Dikkat, çarpma yapmadan faz farkıyla hesaplanabiliyor ve bunun için eğitim gerekmiyor.** Hazır modelin Q ve K’sını faz ve log2 genlik olarak okuduk. Dalga kullanan attention çalışmaları modeli eğitiyor; eğitimsiz SNN dönüşümlerinde ise Q·K’nın faz olarak ele alındığını görmedik. Bu iki kolu birleştiriyoruz.
2. **Kelime sırası bedavaya geliyor.** Modelin konum bilgisi (RoPE) ayrı bir işlem olmaktan çıkıp faza eklenen sabit bir gecikmeye dönüşüyor.
3. **İlgisiz kelime yarıda bırakılabiliyor.** En güçlü frekanslar önce geldiği için karar erken verilebiliyor ve kazanç metin uzadıkça büyüyor: küçük modelde 267 toplamadan 105’e.
4. **Normalizasyon bölme değil, ortak bir ateşleme eşiği.** Aynı zaman kodunun içinde kalıyor, ayrı bir bölme devresi istemiyor.
5. **Türkçe ağırlıklı, 9 milyar parametreli bir modelde uçtan uca ölçüm.** Türkçe bilgi ayrı sayıldı; tutmayan fikirler de nedenleriyle yazıldı.

### Bizden önce yapılanlar

Dil modelini tümüyle darbeli yapan başka çalışmalar var ve bizden önce yayımlandılar. Yöntemimizi onlardan bağımsız geliştirdik: LAS’ı 1. günün taramasında, CSND ve NEXUS’u 2. günün yöntemi kurulduktan sonra gördük. Daha büyük modellere çıktılar ve doğrulukta bazıları bizden iyi. Ayrıldığımız yer, **dikkatin nasıl hesaplandığı**:

| Çalışma | Ne yapıyor? | Ayrıldığımız yer |
| --- | --- | --- |
| [LAS](https://arxiv.org/abs/2505.09659) (2025) | OPT-66B’ye kadar modelleri kayıpsız, tümüyle darbeli yapıyor | Doğrusal olmayan işlemler için özel nöronlar kullanıyor; biz dikkati faz farkından okuyoruz |
| [CSND](https://arxiv.org/abs/2612.16361) (Aralık 2026) | Qwen3.5’i 27B’ye kadar çeviriyor, doğruluk 8 adımda orijinale 0,12 puan yakın | Softmax ve normalizasyonu ayarlanmış nöron gruplarıyla yaklaşıklıyor; biz gecikme ve ortak eşik kullanıyoruz |
| [NEXUS](https://arxiv.org/abs/2601.21279) (2026) | LLaMA-2 70B’ye kadar bit düzeyinde aynı sonuç | Kayan noktalı aritmetiği nöron kapılarıyla kuruyor; biz bilgiyi darbenin zamanında ve fazında taşıyoruz |
| [Plug-and-Play Spiking Operators](https://arxiv.org/abs/2605.20289) (2026) | Softmax, SiLU ve normalizasyonu eğitimsiz darbeye çeviriyor | Bölme ve üstel almayı nöron gruplarıyla yapıyor; bizde bu işlemler yok |
| [Eğitimsiz dönüşüm, MBE nöronu](https://arxiv.org/abs/2508.07710) (2025) | ViT, RoBERTa ve GPT-2’yi eğitmeden çeviriyor | Daha küçük modeller, farklı nöron |
| [FAS](https://arxiv.org/abs/2502.04405) (2025) | Hızlı dönüşüm | İnce ayar (eğitim) istiyor; bizde eğitim yok |

### Dayandığımız bilinen fikirler

- **Faz ve genlikle hesap:** ritmik darbelerle çağrışımlı bellek ([Frady ve Sommer, 2019](https://arxiv.org/abs/1901.07718)) ve fazı darbe zamanıyla taşıyan ağlar ([Spiking Phasor Networks, 2022](https://arxiv.org/abs/2204.00507)). Attention’da dalga girişimi: [Q-Interference](https://arxiv.org/abs/2608.17288) ve [Holographic Transformer](https://arxiv.org/abs/2509.19331), ikisi de eğitimle.
- **Attention’ı alıcı ve verici olarak görmek:** [Attention is a radio head](https://arxiv.org/abs/2611.13146). Qwen3-0.6B’nin dalga gibi çalıştığına dair kanıtlar: [Transformers Are Wave Transformers](https://arxiv.org/abs/2612.24689).
- **İkinin katlarıyla softmax:** [SpikingLM](https://proceedings.mlr.press/v306/liang26ae.html), [Sorbet](https://arxiv.org/abs/2409.15298). **Zaman kodu:** [TMN](https://arxiv.org/abs/2408.17245). **Log2’de toplama** (logaritmik sayı sistemi), **CORDIC** ve **min-p seçimi** bilinen yöntemlerdir.

Katkımız bu parçaların tek tek kendisi değil, hazır bir modelde eğitimsiz olarak bir araya gelmesi. “İlk” demiyoruz: taramamız yaklaşık 20 yayını kapsadı, çoğunun yalnızca özeti okundu ve öteki yöntemleri aynı modelde koşturmadık.

### Araştırma değeri

Bizim değerlendirmemizle bu sürüm, 1. günkü hibritten daha yüksek bir araştırma değerine sahip (32. sayfa), çünkü artık sınanabilir bir önerisi var: **attention, çarpma yapmadan faz farkıyla hesaplanabilir ve bunun için modeli yeniden eğitmek gerekmez.** Yayın düzeyine çıkması için eksikler: LAS veya CSND ile aynı modelde karşılaştırma, başka modellerde tekrar, gerçek donanımda enerji ölçümü.

---

# SNN çipleri ve çipsiz çalıştırmak

**Bu modelden çipte ne beklenir?** SNN çipleri (nöromorfik çipler) yalnızca darbe geldiğinde çalışır ve ağırlıkları nöronun yanında tutar. 2. günün sürümü onlara daha yakın: bölme, üstel alma ve değişen iki sinyalin çarpımı kalmadı, bağlantılar sabit, susan nöron iş üretmiyor.

**Engeller**

- **Bellek.** Bilge yaklaşık 10 GB istiyor. Örneğin Akida AKD1000’de 8 MB, Loihi 2’de yaklaşık 25 MB bellek var. Bellek açısından tek kartta yetebilecek örnek, 96 GB’lık 48 çipli SpiNNaker2 kartı.
- **Nöron türü.** Faz saati, log2 genlik ve küçük tablolar programlanabilir nöron ister; yalnızca basit ateşleme yapan çipler yetmez.
- **Toplu dinleme.** Enerji nöronu ve kelime yarışı bütün katmanı bekler.

Çipte bugüne kadarki en yakın örnek, Loihi 2’de çalışan 1,3 milyar parametreli ve ağırlıklarının yaklaşık %90’ı budanmış bir dil modeli ([UC Santa Cruz, Aralık 2026](https://news.ucsc.edu/2026/12/worlds-most-energy-efficient-llm-uses-brain-inspired-chips/)). Bilge bunun yaklaşık 7 katı.

**SNN’i çip olmadan çalıştırmak.** Synthetic Cortex’te, SNN’leri nöromorfik çip beklemeden sıradan donanımda çalıştıracak yapılar üzerinde de çalışıyoruz. Bu iki günde bunun ilk parçaları çıktı: darbe döngüsünü aynı sonucu veren bir formülle atlamak, tam sayılı hızlı çekirdekler (küçük modelde düz 8 bitin 1,14 katı süre) ve susan nöronun ağırlıklarını hiç okumamak. Açık problem, darbeli çalışmanın seyrekliğini sıradan işlemcide gerçek bir hız kazancına çevirmek.

---

# Sınırlar ve sıradaki işler

- Bilge’de gerçek zaman döngüsü çalıştırılmadı, çip ölçümü yok.
- Soru setlerinin bir kısmı Bilge için kolay; zor sınav TurkishMMLU’dur.
- Uzun metin 6, kısa metin 24 parçayla ölçüldü.
- Ayarlar küçük modelde elle arandı; daha iyi bir denge bulunabilir.
- Çalışma henüz bağımsız hakem değerlendirmesinden geçmedi.

**Sırada:** erken durmanın uzun metindeki kaybını azaltmak, LAS veya CSND ile karşılaştırma, çip üreticileriyle deneme.

## Tekrar üretme

Kod, GitHub deposunun `src/` klasöründe: `bilge_dalga.py` (motor), `bilge_son_sinav.py` (sınav), `elestiri_testi.py` (eklenen iki test), `bilge_hizli.py` (hız), `kanit_dalga.py` (gerçek döngü), `dalga.py`, `dalga2.py`, `dalga3.py` (küçük modelde aramalar). Her sayının ham çıktısı `results/day2/KANITLAR.md` dosyasında listeli. Depo: [GitHub](https://github.com/SyntheticCortex-Op-Sci-Test/Taksimdelisi-Bilge-9B-HybridSNN).

## Hakkımda

**Baran Akyol**, AI Research Engineer. Beyinden ilham alan yapay zekâ üzerine çalışıyorum. [syntheticcortex.dev](https://syntheticcortex.dev) · [linkedin.com/in/baranakyol](https://www.linkedin.com/in/baranakyol)

**[Synthetic Cortex](https://syntheticcortex.dev)**, yerel yapay zekâ modellerine dış beyin katmanları ekler. Üstüne kurulan ilk uygulama [Generation Network](https://generationnetwork.app), kendi cihazında çalışır.

Built with Bilge: https://bilge.gov.tr/license. Orijinal model TÜBİTAK BİLGEM’e aittir. Bu bağımsız bir çalışmadır; TÜBİTAK veya TÜBİTAK BİLGEM tarafından onaylanmamış, sınanmamış veya desteklenmemiştir.

---

# 1. gün raporunu okumadan önce: düzeltmeler ve eklenen testler

Bu belgenin devamındaki 1. gün raporu, 31 Aralık 2026’da yayımlandığı hâliyle duruyor. Yayından sonra raporu, **Synthetic Cortex Science Code** ile çalışan **Claude**’a eleştirel bir gözle incelettik. Science Code, Claude’a bağlanan ve akıl yürütme sırasını düzenleyen kendi aracımız. Bu inceleme formüllerde ve aritmetikte hata bulmadı, ama iki eksik test ve bazı sorunlu ifadeler gösterdi. Kendi kontrolümüzde ayrıca bir ölçüm hatası bulduk. Hepsini burada topladık; 2. günün notları bu düzeltmelerle yazıldı. **İki gün çeliştiğinde 2. günün sayısı geçerlidir.**

> **Bu bir hakem değerlendirmesi değildir ve onun yerine geçmez.** Yapay zekâ araçlarını yalnızca kendi eksiklerimizi ve hatalarımızı bulmak için kullanıyoruz. Gösterdikleri noktaları kendi testlerimizle sınadık. Çalışma henüz bağımsız uzmanların hakem değerlendirmesinden geçmedi; eleştirilere ve tekrar denemelerine açığız.

### Gerçek hatalar

| Ad | 1. günde ne yazıyordu? | Doğrusu |
| --- | --- | --- |
| **TurkishMMLU puanlaması** | Orijinal 419, 8 bit 406, SNN 409 | Puanlar 16 bitte yuvarlandığı için 900 sorunun yaklaşık 430’unda en üstteki şıklar eşit çıkmış ve öndeki harf seçilmişti. Sayılar gerçekte olduğundan düşük. Eşitlikler paylaştırılınca hibrit ile orijinal arasındaki fark yine gösterilemiyor: −0,4 puan [−2,0; +1,1]. 2. günde orijinal dışındaki modeller 32 bit puanlarla yeniden ölçüldü (6. sayfa) |
| **Dinleme penceresinin adı** | “Hata sınırı” | Hata **bütçesi**: kural tipik hatayı sınırlar, en kötü durumu değil. Tek tek nöronlarda hata bütçeyi aşabilir |
| **Attention kuralının yeri** | Yüksek avantajlar arasında | Zor sınavda 18 doğru kaybettirdi; eşit puanlar paylaştırılınca 14 (−1,6 puan [−3,3; +0,1]). 32 bit puanla tekrarlanmadı. Avantaj değil, bedeli olabilecek bir seçenek |

### Yanlış olmayan, ama yanlış anlaşılabilecek ifadeler

| Ad | Nasıl anlaşılabilir? | Kastedilen |
| --- | --- | --- |
| **Zaman denetimi** | “Kuantize modelden farklı olduğumuzun kanıtı” | Yalnızca bilginin darbenin zamanında taşındığını gösterir. Darbeler bir tam sayıyı taşır; sonuç, sinyali tam sayıya yuvarlayan bir modelle aynıdır. Fark hesabın nasıl yapıldığındadır, ne bulduğunda değil |
| **%60 enerji** | “Bütün modelin enerjisi” | Yalnızca katmanlardaki ağırlık hesabı. 1. günde klasik kalan çıktı katmanı eklenince oran 0,40 değil, yaklaşık 0,44-0,56 olur (çıktının 8 veya 16 bit sayılmasına göre). 2. günde çıktı katmanı da darbeli ve hesaba dahil |
| **“Fark ölçüm oynamasının içinde”** | “İki model eşdeğer” | Yalnızca farkın gösterilemediği. 2. günde farklar %95 aralığıyla yazıldı |
| **%99,6 koruma** | “Bilginin tamamı korunuyor” | Bu soru seti Bilge için kolay, modelleri birbirinden ayırmıyor. Zor sınavdaki koruma ayrıca yazıldı |
| **“Orijinalden hızlı”** | “SNN hızlandırıyor” | Hız 8 bitten geliyor ve yalnızca küçük modelde ölçüldü |
| **“Kelimeler okunmadan geçiliyor”** | “Hiç dokunulmuyor” | 1. günde yalnızca V atlanıyor, K okunuyordu. 2. günde K’nın dörtte üçü de atlanabiliyor |

### Eksik olan ve eklenen iki test

İki test de baştaki sınavdan **başka** 24 kısa metinle yapıldı. Tam SNN’in kaybı Bilge’de bu metinlerde de %3,7 çıktı; küçük modelde %2,0 yerine %3,6 oldu.

**1. Tam sayı toplama testi (adım katlama).** 1. günde her darbe, 8 bitlik ağırlığı kayan noktalı bir adımla çarpılmış olarak ekliyordu; oysa enerji hesabı tam sayı toplama varsayıyordu. Testte adım ağırlığın içine katlandı ve ölçekler ikinin katına yuvarlandı. Böylece her darbe 8 bitlik bir tam sayı ekliyor.

| Bilge-9B | Kayıp, 24 kısa metin | Kayıp, 6 uzun metin | 8 bitin bildiği 385 cevaptan korunan |
| --- | --- | --- | --- |
| Tam SNN, 2. gün | %3,7 (±1,0) | %3,5 | 383 |
| **Aynısı, tam sayı toplamayla** | **%3,8 (±1,1)** | **%3,8** | **382** |

**Sonuç: Bilge’de geçti.** Kalite neredeyse aynı kaldı (Türkçe cevaplar 134’ten 132’ye indi), yani enerji hesabının tam sayı toplama varsayımı 2. günün sürümü için geçerli. Ayrıca grup ölçekleri de ikinin katı olduğundan ağırlık okurken sabit çarpma kalmıyor.

**Küçük modelde geçmedi:** kayıp %3,6’dan %6,5’e çıktı ve %5 sınırını aştı; korunan cevap 274’te 263’ten 261’e, Türkçe olanlar 61’de 54’ten 50’ye indi. Olası neden, zaten 8 bite yuvarlanmış ağırlıkların ikinci kez yuvarlanması. Orijinal ağırlıktan doğrudan katlamak denenmedi. Büyük model bu yuvarlamaya daha dayanıklı çıktı.

**2. Eşit susmalı 8 bit kıyası.** 1. günün karşılaştırma modelinde yalnızca ağırlıklar 8 bitti ve hiçbir nöron susmuyordu. Testte sinyalleri de 8 bit olan, aynı nöronları susturan bir transformer kuruldu.

| Bilge-9B | Kayıp, kısa | Kayıp, uzun | Korunan cevap, 385 | İşlem enerjisi (hesap) |
| --- | --- | --- | --- | --- |
| 8 bit ağırlık ve 8 bit sinyal | %11,9 (±1,7) | %17,7 | 378 | 100 |
| Aynısı, nöronların %20’si susuyor | %11,1 (±1,6) | %15,9 | 374 | 89 |
| **Tam SNN, 2. gün** | **%3,7 (±1,0)** | **%3,5** | **383** | **40** |

**Sonuç: kazanç küçülüyor, ama sürüyor.** Aynı nöronları susturan 8 bit modele göre enerji kazancı %60 değil **%55**. Buna karşılık SNN, sinyalleri de 8 bit olan modelden belirgin biçimde daha az kalite kaybediyor; çünkü güçlü sinyale daha çok zaman adımı ayırabiliyor.

Sınırı: 8 bit sinyal için basit bir yöntem kullandık (kanal başına sabit adım, token başına tek ölçek). Daha gelişmiş 8 bit yöntemleri bu farkı azaltabilir. Küçük modelde de bu fark görülmedi: kısa metinde 8 bit sinyalli model %4,0, tam SNN %3,6 kaybetti; ikisi de 274 cevaptan 263’ünü korudu.
