# Bilge-9B’yi eğitmeden zaman kodlu hibrit SNN’ye çevirmek

**Baran Akyol** · 31 Aralık 2026

> **Düzeltme (1 Ocak 2027).** Bu rapordaki TurkishMMLU sayıları (orijinal 419, 8 bit 406, SNN 409, attention kuralıyla 391) gerçekte olduğundan düşük: puanlar 16 bite yuvarlandığı için 900 sorunun yaklaşık 430’unda en üstteki şıklar eşit çıkmış ve öndeki harf seçilmişti. 32 bit puanlarla 8 bit model 448, hibrit 439 doğru yapıyor (yönergeli yazımda 442 ve 437); orijinal yeniden ölçülmedi. Bütün düzeltmeler: [2. gün raporu](RAPOR_GUN2_TR.md#1-gün-raporunu-okumadan-önce-düzeltmeler-ve-eklenen-testler). Aşağıdaki metin yayımlandığı hâliyle duruyor.

## En önemli sonuçlar

TÜBİTAK BİLGEM’in 9 milyar parametreli dil modeli [Bilge-9B-base](https://huggingface.co/BILGEM-AI/Bilge-9B-base), yeniden eğitilmeden hibrit bir SNN’ye çevrildi ve sorulan bilgileri neredeyse eksiksiz korudu. SNN (spiking neural network, darbeli sinir ağı), bilgiyi tek seferde sayılarla değil, zamana yayılmış +1 ve −1 darbelerle taşıyan ağdır.

![Orijinal Bilge ile SNN: 269 sorunun 268’i korundu, teorik enerji %92 azaldı](charts/fig1_tr.svg)

| Soru | Bilge-9B’deki sonuç | Tür |
| --- | --- | --- |
| Bildiklerini koruyor mu? | Orijinalin bildiği 271 yeni sorunun 271’i adaylar arasından, 269 sorunun %99,6’sı serbest cevapta korundu | ölçüldü |
| Zor sınavda ne oldu? | TurkishMMLU, 900 soru: orijinal 419, SNN 409 doğru. Fark 1,1 puan, ölçüm oynamasının içinde (±2,4) | ölçüldü |
| Dil kalitesi ne kadar düştü? | Perplexity %4,0 arttı (±1,7; düşük olan iyidir) | ölçüldü |
| Bilgiyi gerçekten zaman mı taşıyor? | Evet. Darbelerin yalnızca zamanı karıştırılınca orijinalle aynı tokeni seçme oranı %86’dan %9’a düştü | ölçüldü, 94 token |
| Ağırlık hesabının enerjisi ne oldu? | Aynı modelin 8 bit transformer hâline göre %60, 16 bit orijinale göre yaklaşık %92 daha az | teorik |
| Modelin ne kadarı darbeyle çalışıyor? | Parametrelerin yaklaşık %87’si (9,03 milyarın 7,85 milyarı) | hesap |
| Boyut ne oldu? | 18,06 GB’tan 10,79 GB’a indi; kazanç 8 bit ağırlıktan geliyor | ölçüldü |
| Eğitim veya metin gerekti mi? | Hayır. Hazırlıkta yalnızca modelin kendi kelime tablosundan rastgele tokenlar kullanıldı | yöntem |

Bu sonuçlar dört sınırla birlikte okunmalı:

- **%60 bir pil ölçümü değil.** İşlem sayısından hesaplandı ve bellek okumalarını saymıyor.
- **Ağ hibrit.** Softmax, normalizasyon, MLP kapısı, embedding ve çıktı katmanı klasik hesapla çalışıyor.
- **Normal bilgisayarda hız avantajı yok.** Küçük modelde SNN, 8 bit transformer’dan yaklaşık %5 yavaş çıktı.
- **Zor soruların çoğunu Bilge’nin kendisi de yanlış yapıyor.** 900 soruluk TurkishMMLU sınavında orijinal 481, SNN 491 yanlış yaptı. SNN’in yanlışlarının 426’sı (%87) orijinalin de yanlış yaptığı sorular.

## Neyi farklı yaptık

Farkımız tek bir buluş değil, bir birleşim: zaman kodlu darbeleri, metinsiz hazırlığı ve yakınlığa bağlı dinlemeyi 9 milyar parametreli Türkçe bir modelde birlikte çalıştırdık. Taradığımız yayınlarda bu birleşime rastlamadık. Tek tek parçaların çoğunun öncülü var; bunlar “Araştırma değeri” bölümünde açıkça yazılı.

- **Metinsiz hazırlık.** Eşikler, darbe adımları ve dinlenme akımı gerçek metinle değil, modelin kelime tablosundan rastgele tokenlarla hesaplandı. Bilge’de hazırlık iki T4 GPU’da yaklaşık 4 dakika sürdü (model indirme hariç).
- **Yakınlığa bağlı dinleme.** Nöron, erken gelen güçlü darbelerden ateşleme noktasına ne kadar yakın olduğunu anlar. Uzaksa son zayıf darbeleri beklemez. Bilge’de toplama sayısı, çarpma sayısının 1,61 katından 1,20 katına indi.
- **Dinlenme akımı.** Kapalı nöronlar sıfır sayılmaz. Toplam etkileri girdinin 64 koordinatından tahmin edilip çıktıya eklenir.
- **Attention’da susan kelimeler.** Önceki her kelime bir nöron gibi davranır, geride kalan kelime bilgisini göndermez. Bilge’de 256 tokenlık metinde kelimelerin %86’sı sustu, ek kayıp görülmedi.
- **Zaman denetimi.** Darbelerin sayısını koruyup yalnızca zamanını karıştırdık. Model bozulduğu için bilginin gerçekten zamanda taşındığını biliyoruz.
- **Başarısızlıkların kaydı.** Tutmayan fikirler ve kendi ölçüm hatalarımız da raporda.

## Avantajlar ve dezavantajlar

En güçlü yanı, eğitimsiz çeviriden sonra bilginin korunması ve teorik enerji kazancıdır. En zayıf yanı, sıradan donanımda 8 bit transformer’a karşı üstünlüğünün olmamasıdır.

Yüksek, orta ve düşük düzeyler, etkinin büyüklüğüne ve kanıtına göre bizim değerlendirmemizdir. “Küçük” yazan sayılar Qwen3-0.6B’den, diğerleri Bilge-9B’den gelir.

### Avantajlar: yüksek

| Avantaj | Sayı | Nereden? | Tür |
| --- | --- | --- | --- |
| Ağırlık hesabı çok daha az enerji istiyor | 8 bit transformer’a göre %60, 16 bit orijinale göre yaklaşık %92 az (küçük: 8 bite göre %51) | SNN; orijinale göre olanın büyük kısmı 8 bit | teorik |
| Bilinen cevaplar korunuyor | 271 sorunun 271’i aday, 269’un 268’i serbest (küçük: %99,1 / %97,7); 900 zor soruda fark 1,1 puan, ölçüm oynamasının içinde | SNN | ölçüldü |
| Eğitim ve metin gerekmiyor | Hazırlık yaklaşık 4 dakika, yalnızca rastgele token | yöntem | ölçüldü |
| Bilgiyi gerçekten zaman taşıyor | Zaman karışınca uyum %86’dan %9’a (küçük: %92’den %0’a) | SNN | ölçüldü, 94 token |
| Attention’da kelimelerin çoğu susuyor | 256 tokende %86, 1.024 tokende %94,5, 2.048 tokende %96,5; zor sınavda 900 soruda 18 doğru daha az | SNN | ölçüldü |
| Model küçülüyor | 18,06 GB’tan 10,79 GB’a, %40 | 8 bit | ölçüldü |

### Avantajlar: orta

| Avantaj | Sayı | Nereden? | Tür |
| --- | --- | --- | --- |
| Uzak nöron erken bırakıyor | Toplama/çarpma oranı 1,61’den 1,20’ye, yaklaşık %25 az (küçük: 1,72’den 1,44’e, %16) | SNN + yakınlık kuralı | işlem sayımı |
| Bazı nöronlar hiç çalışmıyor | Kelime başına %19’u kapalı (küçük: %13) | SNN | ölçüldü |
| Darbeye geçmenin kaybı küçüldü | Küçük: yaklaşık %17’den %1’e | SNN | ölçüldü |
| Bilgisayarda orijinalden hızlı | Küçük: 1,33 kat (113,0 ms’den 84,8 ms’ye) | 8 bit | ölçüldü |
| Attention’da bilgi taşıma da darbeli | Softmax hariç; kural açıkken Q·K de darbeli | SNN | – |
| Kelime karşılaştırması ucuzluyor | 1.024 tokende geç darbeleri kelimelerin %11,7’si dinliyor, Q·K işi 0,63 kat | SNN + yakınlık kuralı | işlem sayımı |
| Orijinale göre bellekten daha az ağırlık okunuyor | Yaklaşık %40 az | 8 bit | hesap |
| Cevap koruma düzeltildi | Küçük: %85’ten %96’ya | 64’lük 8 bit grup, etki eşiği, ortanca adım | ölçüldü |
| Büyük model darbeye daha dayanıklı | Enerji oranı 0,40; küçükte 0,49 | – | teorik |

### Avantajlar: düşük

| Avantaj | Sayı | Tür |
| --- | --- | --- |
| Az darbe yetiyor | Değer başına 0,8–2,2 darbe, ortalama yaklaşık 10 adım | ölçüldü |
| Döngüsüz kısayol (ilk sürüm) | Küçük: 15,5 saniyeden 4,3 saniyeye | ölçüldü |
| Dinlenme akımı | Küçük, nöronların %25’i açıkken: perplexity 57,0’dan 30,3’e | ölçüldü |
| Hassas katmanları korumak, aynı işle | Küçük: perplexity 21,3’ten 18,1’e | ölçüldü |
| Yakınlığa bağlı sönme kaliteyi düşürmüyor | +%1,7, sönme yokken de +%1,7; herkese eşit sönmede +%3,5 | ölçüldü |
| Uzun metinde kayıp büyümüyor | 2.048 tokende +%2,3 (küçük: +%2,1), attention kuralı kapalı | ölçüldü, 4 parça |
| K değerleri 8 bite sığıyor | En büyük 64, sınır 127; çalışma belleği ileride yarıya inebilir | ölçüldü |
| İlk darbeli Bilge | Perplexity 24,1’den 26,2’ye, nöronların %58’i sessiz | ölçüldü |
| Dil nöronları bulundu (SNN’den bağımsız) | İngilizce nöronların %1’i kapanınca 100 cümlenin 30’u Türkçe devam etti, rastgelede 0 | ölçüldü |

### Yolda bulunan, sistemde kullanılmayan kazançlar

| Kazanç (küçük modeller) | Neden kullanılmıyor? |
| --- | --- |
| Katmana göre sert kısma: MLP işlemi %45 az | Perplexity 16,0’dan 24,6’ya çıktı |
| Katmana göre yumuşak kısma: MLP işlemi %20 az | Cevapları daha iyi koruyan ortak etki eşiğiyle değiştirildi |
| 64 bölgeye yakınlıkla nöron açma: MLP 1,68 kat hızlı | Perplexity 16,0’dan 25,7’ye çıktı ve metin istiyordu |
| Tek prompta özel yol: 1,7 kat hızlı, MLP belleği 7 kat az | Yalnızca o promptta çalışıyor; kazanç budamadan geliyor |

### Nerede avantajlı?

| Yer | Avantaj |
| --- | --- |
| Darbeli veya bellek içi hesap yapan donanım | En yüksek beklenti: çarpmaların yerini toplama alıyor (teorik) |
| Uzun metin işleyen sunucu | Önceki kelimelerin çoğu okunmadan geçilebiliyor |
| Normal bilgisayar | Orijinalden hızlı ve yaklaşık %40 daha küçük |

### Dezavantajlar

| Dezavantaj | Ölçüsü |
| --- | --- |
| Kalite 8 bit transformer’ın gerisinde | Bilge’de perplexity +%4,0; 8 bit transformer’da −%0,4 |
| Kelime seçimi orijinalden daha sık ayrılıyor | Aynı tokeni seçme %84; 8 bit transformer’da %92 |
| Bilgisayarda 8 bit transformer’dan yavaş | Küçük modelde 84,8 ms’ye karşı 80,5 ms |
| Ağırlıklar daha çok okunuyor | Bilge’de 1,20 kat; bellek pahalıysa enerji kazancı erir |
| Ağ tam SNN değil | Softmax, normalizasyon ve çıktı katmanı klasik |
| Attention kuralı küçük modelde bedava değil | 2.048 tokenlık metinde kayıp %2,1’den %5,5’e çıktı |
| Parametre sayısı azalmadı | 4 bit sürümler daha küçük, yaklaşık 5 GB |
| Yalnızca Python ile çalışıyor | Paket transformers ile açılıyor; LM Studio ve Ollama’da açılmaz |

## Testler ve benchmarklar

Bilge-9B’de seçilen SNN ayarı yeni soruları 8 bit transformer kadar korudu, ama dil kalitesinde yaklaşık dört puan geride kaldı. 900 soruluk zor sınavda ise 8 bit transformer’la aynı düzeyde kaldı.

**Ölçülerin anlamı**

- **Perplexity:** Modelin gerçek metne ne kadar şaşırdığı; düşük olan iyidir. Tablolarda orijinal modele göre değişimi yazıyor. ± değeri iki standart hatadır.
- **Aynı token:** Orijinal modelle aynı sonraki kelime parçasını seçme oranı.
- **Koruma (aday / serbest):** Orijinalin doğru bildiği soruların kaçını yeni model de biliyor? “Aday”da cevap aynı türden seçenekler arasından seçilir, “serbest”te seçenek verilmez.
- **Enerji:** Aynı modelin 8 bit transformer hâlindeki ağırlık hesabına oran. Teoriktir.

### Bilge-9B

İki T4 GPU’da, 16 parça × 256 tokenlık Türkçe Vikipedi metniyle ölçüldü. Orijinal perplexity 24,15. Orijinal model eski setin 120 sorusundan 119’unu (serbest 116), yeni setin 271 sorusundan 271’ini (serbest 269) biliyor.

| Model | Perplexity | Aynı token | Eski sorular | Yeni sorular | Açık nöron | Enerji |
| --- | --- | --- | --- | --- | --- | --- |
| Orijinal Bilge (16 bit) | 24,15 | %100 | 119 / 116 soru | 271 / 269 soru | %100 | 5 |
| 8 bit transformer | −%0,4 (±0,7) | %92 | %100 / %100 | %100 / %99,6 | %100 | 1 |
| **SNN, seçilen ayar** | **+%4,0 (±1,7)** | **%84** | **%97,5 / %97,4** | **%100 / %99,6** | **%81** | **0,40** |
| SNN + attention kuralı | +%3,8 (±1,3) | %84 | %97,5 / %97,4 | %100 / %99,6 | %81 | 0,40 |
| SNN, daha az açık nöron | +%11,2 (±2,2) | %78 | %96,6 / %96,6 | %100 / %99,3 | %60 | 0,37 |
| SNN, en az açık nöron | +%36,9 (±5,2) | %66 | %97,5 / %94,0 | %100 / %99,3 | %38 | 0,32 |

Nöronları %60’a indirmek enerjiye az katkı veriyor, kaybı ise neredeyse üçe katlıyor. Bu yüzden %81 açık ayar daha dengeli.

![Daha çok nöron kapatmak az enerji kazandırıyor, kaybı 9 katına çıkarıyor](charts/fig2_tr.svg)

| Denetim | Sonuç |
| --- | --- |
| Gerçek zaman döngüsü (94 token) | Orijinalle aynı token %87; döngüsüz kısayolda %86 |
| Darbelerin yalnızca zamanı karışık | Aynı token %86’dan %9’a düştü |
| Attention kuralı, 1.024 token, 4 parça, yalnızca attention çevrili | Kelimelerin %94,5’i sustu; kayıp %0,1, en kötü parçada %3,2 |
| Yakınlığa bağlı sönme, 8 parça | +%1,7; sönme yokken +%1,7, herkese eşit sönmede +%3,5 |

![Aynı darbelerin yalnızca zamanı karışınca model çöküyor](charts/fig3_tr.svg)

### Bilge-9B, TurkishMMLU ve uzun metin

**Bu sorular Bilge’nin kendisi için de zor.** Orijinal model 900 sorunun 481’ini, yani yarısından fazlasını yanlış yapıyor. SNN 491 yanlış yapıyor ve bunların 426’sı (%87) orijinalin de yanlış yaptığı sorular. SNN’in hatalarının büyük kısmı dönüşümden değil, soruların zorluğundan geliyor.

![Zor sınavda SNN orijinale çok yakın: 419’a karşı 409 doğru](charts/fig6_tr.svg)

| TurkishMMLU, 900 soru | Doğru | Orijinale göre | Aynı şıkkı seçme | Yanlışlardan orijinalin de yanlışı |
| --- | --- | --- | --- | --- |
| Orijinal Bilge | 419 (%46,6) | | | |
| 8 bit transformer | 406 (%45,1) | −1,4 puan (±2,2) | %80,9 | %89 |
| **SNN, seçilen ayar** | **409 (%45,4)** | **−1,1 puan (±2,4)** | **%75,3** | **%87** |
| SNN + attention kuralı | 391 (%43,4) | −3,1 puan (±2,6) | %72,1 | %84 |

SNN’in orijinalden farkı ölçüm oynamasının içindedir; 8 bit transformer’dan da 3 soru fazla bildi, bu fark da anlamlı değildir. Attention kuralı açılınca 18 doğru daha az geliyor. Bu yüzden indirilen modelde kural kapalı gelir. Rastgele cevap %20 getirirdi.

| Uzun metin, 2.048 token, 4 parça | Perplexity | Aynı token |
| --- | --- | --- |
| 8 bit transformer | −%0,5 (±1,2) | %93 |
| **SNN, seçilen ayar** | **+%2,3 (±0,6)** | **%84** |
| SNN + attention kuralı | +%3,5 (±1,0) | %83 |

Kural açıkken 2.048 tokenlık metinde kelimelerin %96,5’i sustu.

### Küçük model (Qwen3-0.6B)

Bütün fikirler önce Bilge ile aynı mimarideki bu modelde denendi. Orijinal, eski setten 74 (serbest 62), yeni setten 227 (serbest 217) soru biliyor. Ölçüm 8 parça × 256 token.

![Küçük model: sınav puanı düşmedi, uzun metinde attention kuralı kaybı artırdı](charts/fig4_tr.svg)

| Model | Perplexity | Eski sorular | Yeni sorular | Enerji |
| --- | --- | --- | --- | --- |
| 8 bit transformer | +%0,6 | %94,6 / %90,3 | %99,6 / %99,5 | 1 |
| **SNN, seçilen ayar** | **+%4,1 (±1,1)** | **%93,2 / %91,9** | **%99,1 / %97,7** | **0,49** |
| SNN + attention kuralı | +%4,6 (±1,6) | %89,2 / %85,5 | %97,4 / %96,3 | 0,49 |

[TurkishMMLU](https://arxiv.org/abs/2407.12402), lise müfredatından beş şıklı sorulardan oluşan bir sınavdır. 900 soru, beş örnekli olarak soruldu.

| Model | Doğru | Orijinale göre | Aynı şıkkı seçme |
| --- | --- | --- | --- |
| Orijinal | 252 (%28,0) |  |  |
| 8 bit transformer | 253 (%28,1) | +0,1 puan (±0,8) | %96,6 |
| SNN | 258 (%28,7) | +0,7 puan (±1,7) | %88,1 |

Bu sınavda puan düşmedi, ama sonuç bilginin korunduğunu kanıtlamaz. Küçük model 900 sorunun 581’inde D şıkkını seçti, yani çoğunlukla tahmin yaptı. Rastgele cevap %20, her soruya E demek %23,9 getirirdi.

| Uzun metin, 2.048 token, 3 parça | Perplexity | Aynı token |
| --- | --- | --- |
| 8 bit transformer | +%0,5 (±0,5) | %97 |
| SNN | +%2,1 (±1,3) | %90 |
| SNN + attention kuralı | +%5,5 (±1,6) | %87 |

### Bilgisayarda süre

Küçük modelde, CPU üzerinde, MLP ve attention için token başına ölçüldü. Hız kazancı 8 bitten geliyor; SNN aynı 8 bit çekirdekten yaklaşık %5 yavaş.

| Model | Süre | Orijinale göre |
| --- | --- | --- |
| Orijinal (32 bit) | 113,0 ms | 1 |
| 8 bit transformer | 80,5 ms | 1,40 kat hızlı |
| Zaman kodlu SNN (döngüsüz kısayolla) | 84,8 ms | 1,33 kat hızlı |

## Yöntem: transformer’dan SNN’ye geçişin matematiği

Çeviri, ağırlıkların ne öğrendiğini değiştirmez; bir sayının ağırlıkla nasıl çarpıldığını ve hangi nöronun bu işe katıldığını değiştirir. Bilge-9B, [Qwen3](https://arxiv.org/abs/2505.09388) mimarisindedir: L = 36 katman, gizli boyut H = 4.096, katman başına M = 14.336 MLP nöronu.

| Parça | Transformer’da | SNN’de | Matematiksel fark |
| --- | --- | --- | --- |
| Ağırlık çarpımı | Sinyal tek seferde ağırlıkla çarpılır | Sinyal, zamana yayılmış ±1 darbelerle gelir | Çarpma yerine işaretli toplama ve ikiye katlama |
| MLP nöronları | Hepsi her tokende çalışır | Yalnızca beklenen etkisi eşiği geçenler çalışır | Seçim + kapalıların yerine dinlenme akımı |
| Sinyalin ince basamakları | Her nöron için hesaplanır | Yalnızca ateşleme noktasına yakın nöron bekler | Hata sınırına bağlı erken durma |
| Attention toplamı | Bütün önceki kelimeler toplanır | Öne çıkan kelimeler + kalanların ortalaması | Seyrek toplam |
| Softmax, RMSNorm, SiLU kapısı, embedding, çıktı katmanı | Klasik | Klasik | Fark yok; ağ bu yüzden hibrit |

![Bütün ağırlıklar darbeyle okunuyor, karar noktaları klasik kalıyor](charts/fig5_tr.svg)

Attention kuralı açıldığında Q·K karşılaştırması da darbelerle yapılır; softmax yine klasik kalır.

### 1. Başlangıç noktası: bir transformer katmanı

Bir katman, gelen h vektörünü önce attention’dan, sonra MLP’den geçirir. γ normalizasyonu, ⊙ eleman eleman çarpmayı gösterir:

```math
\begin{aligned}
x &= \mathrm{RMSNorm}(h), \qquad q = W_Q x,\; k = W_K x,\; v = W_V x \\
\alpha_{ij} &= \mathrm{softmax}_j\!\left(\frac{q_i \cdot k_j}{\sqrt{d}}\right), \qquad h \leftarrow h + W_O \sum_{j \le i} \alpha_{ij} v_j \\
x' &= \mathrm{RMSNorm}(h), \qquad y = \mathrm{SiLU}(G x') \odot (U x'), \qquad h \leftarrow h + D\, y
\end{aligned}
```

W\_Q, W\_K, W\_V, W\_O, G, U ve D ağırlık matrisleridir. Parametrelerin %87’si bu yedi matristedir ve SNN’de hepsi darbeyle çalışır.

### 2. Sayıdan darbeye: zaman kodu

**Transformer’da** bir nöronun girdisi tek adımlı bir iç çarpımdır; x sürekli bir sayıdır:

```math
z_i = \sum_j w_{ij}\, x_j
```

**SNN’de** gönderen nöron, sinyali bir darbe adımına (s) böler ve zar potansiyeli V olarak yükler. Potansiyel eşiği geçince +1 veya −1 darbe (d) yollar, kalan yük her adımda ikiye katlanır:

```math
\begin{aligned}
V_j(0) &= \frac{x_j}{s_j\, 2^{B}}, \qquad
d_j(t) = \begin{cases} \mathrm{sign}\,V_j(t), & |V_j(t)| \ge \theta_t \\ 0, & \text{aksi hâlde} \end{cases} \\
V_j(t+1) &= 2\,\bigl(V_j(t) - d_j(t)\bigr), \qquad \theta_t = \tfrac{2}{3}\;(t<B), \quad \theta_B = \tfrac{1}{2}
\end{aligned}
```

B, en büyük sinyalde bile |V(0)| ≤ 1 olacak şekilde seçilir ve en çok 15’tir, yani bir değer en çok 16 adımda gönderilir. Bilge’de ortalama yaklaşık 10 adım ölçüldü.

Alan nöron darbeleri biriktirir. Erken darbenin etkisi büyüktür ve her adımda yarıya iner:

```math
U_i \leftarrow U_i + 2^{\,B-t} \sum_j w_{ij}\, s_j\, d_j(t)
```

d yalnızca −1, 0 veya +1 olduğu için içerideki çarpma bir toplama, çıkarma veya hiç işlem yapmamaya dönüşür. Güçlü sinyal erken, zayıf sinyal geç ateşler; bilgi darbenin zamanındadır.

**Döngünün sonunda ne elde edilir?** Yineleme açılırsa sinyal, darbelerin ağırlıklı toplamı artı küçük bir kalandır:

```math
\frac{x_j}{s_j} = \sum_{t=0}^{B} 2^{\,B-t} d_j(t) + \varepsilon_j, \qquad \varepsilon_j = V_j(B) - d_j(B), \qquad |\varepsilon_j| \le \tfrac{1}{2}
```

Sınırın nedeni şudur: |V| < 2/3 ise darbe yoktur ve yeni değer 4/3’ü aşamaz; |V| ≥ 2/3 ise darbe sonrası değer en çok 2/3 olur. Potansiyel 4/3’ü hiç aşmadığı için son adımdaki kalan en çok 1/2’dir. Yani alan nöron, sinyalin en yakın tam sayıya yuvarlanmış hâlini alır:

```math
U_i = \sum_j w_{ij}\, s_j\, n_j, \qquad n_j = \mathrm{yuvarla}\!\left(\frac{x_j}{s_j}\right)
```

Eşitliği 300.000 rastgele değerde kodla da sınadık, fark çıkmadı. 2/3 eşiği, son adım dışında bir nöronun art arda iki kez ateşlemesini de önler; bu yüzden darbe az kalır. Bilge’de değer başına ortalama 1,55 (attention girişi), 2,15 (MLP girişi) ve 0,83 (MLP çıkışı) darbe ölçtük.

Gönderen nöronun kodu (`zaman.py`):

```python
def ates(v, B):                          # gerçek zaman döngüsü
    v = v / 2 ** B
    for t in range(B + 1):
        th = 2 / 3 if t < B else 0.5
        s = (v >= th).float() - (v <= -th).float()
        v = 2 * (v - s)
        yield t, s
```

Alan nöron (sadeleştirilmiş; `Ws` = 8 bit ağırlık × darbe adımı):

```python
for t, d in ates(ham, B):
    U = U + 2.0 ** (B - t) * (d @ Ws.T)
```

**Döngüsüz kısayol.** Sonuç önceden bilindiği için GPU ve CPU’da adım adım beklemek gerekmez; n doğrudan hesaplanır. Bilge testlerinin çoğu bu kısayolla yapıldı, döngü ise ayrı bir denetimde gerçekten çalıştırıldı. Bu eşdeğerliğin öbür yüzü, zaman kodunun matematikte bit bit hesaba yakın olmasıdır.

### 3. Darbe adımı: her darbenin çıktıya etkisi eşit

**Transformer’da** böyle bir büyüklük yoktur. **SNN’de** adım s küçük seçilirse darbe sayısı, büyük seçilirse hata artar. Adım kadar aralıklı yuvarlamanın hata varyansı s²/12’dir. Her kanala eşit hata payı verip toplamı sinyal enerjisinin ρ katına sabitledik.

Giriş kanalı j için, W o girişi okuyan matrisler olmak üzere:

```math
b_j^2 = \sum_{W} \frac{\lVert W_{:,j}\rVert^2}{\lVert W\rVert_F^2}, \qquad
E = \underset{\text{token}}{\mathrm{ortanca}} \sum_j (x_j b_j)^2, \qquad
s_j = \frac{1}{b_j}\sqrt{\frac{12\,\rho\,E}{H}}
```

MLP çıkışındaki i. nöron için aynı kural, nöronun çıktıya yazdığı sütunun boyuyla yazılır:

```math
s_i = \frac{1}{\lVert D_{:,i}\rVert}\sqrt{\frac{12\,\rho\,E_l}{M}}, \qquad E_l = \underset{\text{token}}{\mathrm{ortanca}}\, \lVert D\,y\rVert^2
```

Kullanılan paylar: attention girişi 0,001, MLP girişi 0,0001, MLP çıkışı 0,003. V ve attention çıkışında adım, kanalın ortanca büyüklüğünün onda biridir. Ortalama yerine ortanca kullanmak şarttı: bir katmandaki birkaç dev sinyal ortalama enerjiyi 117.668 kat şişiriyordu.

```python
b  = sum(W.pow(2).sum(0) / W.pow(2).sum() for W in agirliklar).sqrt()
en = (x * b).pow(2).sum(1).median()              # x: rastgele tokenlardan gelen sinyal
adim = torch.sqrt(12 * ro * en / len(b)) / b
```

### 4. Nöron seçimi ve dinlenme akımı

**Transformer’da** 14.336 nöronun hepsi her tokende hesaplanır. **SNN’de** bir nöron, çıktıya beklenen etkisi eşiği geçerse açılır. g kapı uyarısı, τ nöronun tipik gücüdür:

```math
\text{açık}_i \iff |\mathrm{SiLU}(g_i)|\,\tau_i\,\lVert D_{:,i}\rVert \;\ge\; \kappa\sqrt{\frac{12\,E_l}{M}}, \qquad \tau_i = \underset{\text{rastgele token}}{\mathrm{ortalama}} |u_i|
```

Tek bir κ bütün katmanlarda geçerlidir. Rastgele tokenlarda nöronların ortalama %80’i açık kalacak şekilde seçilir; gerçek Türkçe metinde Bilge’de %81 açık kaldı. Hassas katmanlar bu kuralla kendiliğinden daha çok nöron açar.

Kapalı nöronları sıfır saymak çıktıyı kaydırır. Toplam etkileri, girdinin 64 koordinatından (c) doğrusal olarak tahmin edilip eklenir:

```math
\begin{aligned}
h &\leftarrow h + D\,(s \odot n) + e(x), \qquad e(x) = \bar{o} + \bigl(c(x) - \bar{c}\bigr)\,W_{64} \\
W_{64} &= \left(\tfrac{1}{N} C^\top C + \lambda I\right)^{-1} \tfrac{1}{N}\, C^\top (K - \bar{o})
\end{aligned}
```

Burada K, kapalı nöronların rastgele tokenlardaki toplam çıktısı, C ortalaması çıkarılmış koordinatlardır. İkisi de kapalı biçimde çözülür, eğitim yoktur.

```python
e = o2 + (x @ P[:, :64] - k0[:64]) @ W          # dinlenme akımı
q = g.abs() * ag >= esik                         # hangi nöron açık
n = yuv(u * g * q / s)                           # açık nöronun darbe sayısı
```

Koddaki `g`, SiLU uygulanmış kapı değeridir; `ag` ise τ ile sütun boyunun çarpımıdır.

### 5. Yakınlığa bağlı dinleme penceresi

**Transformer’da** her nöron, girdinin bütün basamaklarını kullanır; erken durma diye bir şey yoktur. **SNN’de** güçlü darbeler önce geldiği için nöron, son 5 adım gelmeden ateşleme noktasına ne kadar yakın olduğunu bilir. Bu yakınlık σ(g) ile ölçülür.

Son b darbeyi dinlememenin hatası her adımda ikiye katlanır. Nöron, hatası izin verilen sınırı (δ) aşmayacak en büyük b kadar erken bırakır:

```math
\begin{aligned}
b_i &= \left\lfloor \log_2 \frac{\delta_l}{\tau_i \lVert D_{:,i}\rVert \,\bigl(\sigma(g_i^{(5)}) + 0{,}1\bigr)\, \nu_i} \right\rfloor_{[0,\,5]} \\
\delta_l &= \tfrac{1}{2}\sqrt{\frac{\rho E_l}{M}}, \qquad \nu_i = \sqrt{\sum_j \frac{G_{ij}^2\, s_j^2}{12}}
\end{aligned}
```

ν, girişteki yuvarlamanın o nörondaki gürültüsüdür. δ, nöronun kendi darbe yuvarlama hatasının yarısıdır; yani erken bırakmanın hatası zaten var olan hatanın altında tutulur. Uzak nöronda σ(g) küçüktür, b büyür ve nöron erken susar.

Formül kapı dalı (G) içindir. Sinyal dalında (U) aynı kural, duyarlılık olarak kapının kendi değerini |SiLU(g)| kullanır: kapısı neredeyse kapalı olan nöron, sinyalinin ince basamaklarını beklemez.

```python
gK = kismi(n, 5) * xs @ G.T                      # son 5 adım gelmeden önceki yük
bg = sec(ag * (torch.sigmoid(gK) + 0.1) * nG)    # kaç son adım atlanabilir
```

Etkisi Bilge’de toplama sayısını 1,61’den 1,20’ye, teorik enerjiyi 0,54’ten 0,40’a indirmek oldu.

### 6. Attention’da uzak kelimenin susması

**Transformer’da** her kelime, önceki bütün kelimelerin V bilgisini olasılığıyla çarpıp toplar. **SNN’de** önceki her kelime bir nörondur: sinapsı kendi K vektörü, girdisi zamanla gelen Q darbeleridir.

```math
U_{ij} \leftarrow U_{ij} + 2^{\,B-t} \sum_c \frac{k_{jc}\, s_c\, d_{ic}(t)}{\sqrt{d}}
```

Son üç adım gelmeden, yükü en öndekinden w = 5 birimden fazla geride kalan kelime dinlemeyi bırakır. Dinlemeyi bitirenlerden de yalnızca öne çıkanlar (S kümesi) V gönderir:

```math
\begin{aligned}
S_i &= \{\, j : \alpha_{ij} \ge e^{-w} \max_k \alpha_{ik} \,\} \\
o_i &= \sum_{j \in S_i} \alpha_{ij} v_j + \Bigl(1 - \sum_{j \in S_i} \alpha_{ij}\Bigr)\, \frac{1}{i}\sum_{j=1}^{i} v_j
\end{aligned}
```

e⁻⁵ ≈ 0,007 olduğu için susan bir kelimenin payı öndekinin binde yedisinden azdır. Susanların toplam payı önceki V’lerin ortalamasıyla temsil edilir; bu ortalama fikri [SparQ](https://arxiv.org/abs/2312.04985) çalışmasında da vardır. Softmax’ın kendisi klasik kalır.

```python
kal = dinle & (A >= A.amax(-1, keepdim=True) * math.exp(-5.0))
o = (A * kal) @ v + (1 - (A * kal).sum(-1, keepdim=True)) * ort    # sadeleştirilmiş
```

### 7. 8 bit ağırlık

Hem karşılaştırma modelinde hem SNN’de aynı 8 bit ağırlıklar kullanılır. Her nöronun ağırlıkları 64’lük gruplara ayrılır ve her grup kendi ölçeğini alır:

```math
\hat{w} = o_g \cdot \mathrm{yuvarla}\!\left(\frac{w}{o_g}\right), \qquad o_g = \frac{\max_{w \in g} |w|}{127}
```

Nöron başına tek ölçek kullanıldığında birkaç büyük ağırlık küçükleri siliyordu. Küçük modelde cevap koruma bu yüzden %92’de kalmıştı; 64’lük grupla %96’ya çıktı.

### 8. Sönme (denendi, seçilen ayarda kapalı)

Geç darbelerin etkisini, nöronun uzaklığına göre ayrıca söndüren bir terim de sınandı. r nöronun yakınlık sırasıdır (0 ile 1 arası), sönme yalnızca son dört adıma uygulanır:

```math
U_i \leftarrow U_i + \lambda_i^{\max(0,\; t-B+4)}\; 2^{\,B-t} \sum_j w_{ij} s_j d_j(t), \qquad \lambda_i = 0{,}7 + 0{,}3\, r_i
```

Bilge’de yakınlığa göre sönme kaliteyi düşürmedi (+%1,7, sönme yokken de +%1,7). Herkese eşit sönme +%3,5 verdi; fark ölçüm oynamasının içinde kaldığı için üstünlük iddia etmiyoruz.

### 9. Enerji hesabı

Transformer’da her ağırlık bir 8 bit çarpma (0,2 pJ) ve bir 32 bit toplama (0,1 pJ) ister. SNN’de her darbe, bağlandığı ağırlık başına yalnızca bir toplama ister:

```math
\frac{E_{\text{SNN}}}{E_{\text{8 bit}}} = \frac{0{,}1\, N_{\text{toplama}} + 0{,}3\, N_{\text{akım}}}{0{,}3\, N_{\text{ağırlık}}} \approx \frac{0{,}1 \times 1{,}20}{0{,}3} = 0{,}40
```

İşlem enerjileri 45 nm üretim teknolojisi için yaygın kullanılan değerlerdir; ana kaynağı [Horowitz 2014](https://doi.org/10.1109/ISSCC.2014.6757323), 32 bit toplama ve bellek değerleri [Han ve ark. 2015](https://arxiv.org/abs/1506.02626) tablosunda da yer alır.

Bu oran belleği saymaz. Aynı tabloda çip dışı bellekten 32 bit okumak 640 pJ’dür, yani bir toplamanın 6.400 katı. Ağırlıklar oradan geliyorsa toplam enerjiyi bellek belirler ve 1,20 kat okuma, 8 bit transformer’a karşı kazancı siler. Kazanç, ağırlığın hesapla aynı yerde durduğu donanımda anlamlıdır.

**Orijinal 16 bit modele göre.** 45 nm’de 16 bit kayan noktalı bir çarpma ve toplama 1,5 pJ’dür ([SpikingBrain](https://arxiv.org/abs/2509.05276) aynı değeri kullanıyor). Ağırlık başına enerji orijinalde 1,5 pJ, 8 bit transformer’da 0,3 pJ, SNN’de 0,12 pJ olur. SNN orijinale göre %92 daha az enerji ister; bunun büyük kısmı 8 bitten, kalan 2,5 kat SNN’den gelir.

Orijinale kıyasla bellekten okunan ağırlık da azalır: ağırlık başına 16 bit yerine 8 × 1,20 = 9,6 bit, yani yaklaşık %40 daha az. Bu da bir hesaptır. Orijinal Bilge bf16 biçimindedir; 1,5 pJ değeri fp16 için verilmiştir, bu yüzden oran yaklaşıktır.

## Adım adım süreç

Çalışma 30 Aralık 2026 akşamı başladı, 31 Aralık sabahı Bilge-9B’nin son testleriyle bu noktaya geldi. Her fikir önce küçük modelde denendi, tutanlar Bilge’ye taşındı. Test metni aşamalar arasında değiştiği için perplexity değerleri yalnızca aynı maddenin içinde karşılaştırılabilir.

### Küçük modellerde

1. **İlk soru (OPT-125M).** Küçük bir modelin nöronlarını eğitmeden SNN’ye taşıyıp cümle kurdurabilir miyiz? Ağırlıklar sinaps oldu, nöronlar 32 adım boyunca yük biriktirip ateşledi. Yalnızca MLP darbeliyken model, orijinalle aynı sonraki tokeni %95 oranında seçti.
2. **Tek prompta özel yol.** Yalnızca o promptta çalışan nöronları tutunca süre 36 ms’den 21 ms’ye indi. Ama aynı yolun SNN hâli 37 ms sürdü: hız SNN’den değil, budamadan geliyordu.
3. **Qwen3-0.6B’ye geçiş.** Bilge ile aynı mimaride olduğu için bu model seçildi. Türkçe metinde en çok çalışan %90 nöron tutulunca perplexity 28,3’ten 31,8’e, rastgele %90 tutulunca 84,5’e çıktı.
4. **Yakınlığa bağlı sızıntı.** Attention’da nöronun yükü, ilgili kelimeler uzaksa daha hızlı söndü. Güçlü sönmede yakınlık 41,7, herkese eşit sönme 47,6 verdi. Sönme hiç yokken 26,0’dı: yakınlık doğru bilgiyi taşıyordu, ama sönmenin kendisi kalite katmıyordu.
5. **Zaman döngüsünü kaldırmak.** Darbe sayısı tek formülle hesaplanınca süre 15,5 saniyeden 4,3 saniyeye indi. Bedeli, “bu SNN değil, kuantizasyon” eleştirisiydi.
6. **Metinsiz nöron seçimi.** Nöronun gücü ağırlık boyundan tahmin edilince perplexity 80,1 oldu. Rastgele tokenlarla ölçülünce 25,7’ye indi. Eksik olan nöronun yeri değil, tipik gücüymüş.
7. **Dinlenme akımı.** Nöronların yalnızca %25’i açıkken kapalıları sıfır saymak 57,0, etkilerini tahmin etmek 30,3 verdi.
8. **Katman hassasiyeti.** İlk katmanlar sonrakilerden 10–20 kat hassas çıktı. Aynı işi hassasiyete göre dağıtmak perplexity’yi 21,3’ten 18,1’e indirdi. Sonra bunun yerini tek bir ortak etki eşiği aldı.
9. **Darbe adımını düzeltmek.** Birkaç dev sinyal adımı kabalaştırıyordu. Ortanca enerjiye geçince darbenin kaybı yaklaşık %17’den %1’e indi.
10. **Cevap testi.** Ortalama kayıp yalnızca %3,9 iken model “Türkiye’nin en kalabalık şehri” sorusunda İstanbul’u unuttu. 120 soruluk test kuruldu; bilinen cevapların yalnızca %85’inin korunduğu görüldü. 64’lük 8 bit gruplar, etki eşiği ve ortanca tabanlı attention adımıyla koruma %96’ya çıktı.
11. **Zaman kodu.** Tam sayılar korunup ±1 darbeler hâlinde zamana yayıldı. Darbelerin zamanı karıştırılınca uyum %92’den %0’a düştü. “SNN değil” eleştirisinin cevabı bu oldu.
12. **Dinleme penceresi.** Uzak nöronlar son darbeleri beklemeyince toplama sayısı, çarpma sayısının 1,72 katından 1,44 katına indi. Yeni sorularda koruma düşmedi.
13. **Attention’da susan kelimeler.** 1.024 tokenlık metinde kelimelerin yaklaşık %94’ü V göndermeden durabildi. Kısa sorularda ise birkaç cevap kaybettirdi.

### Bilge-9B’de

1. **İlk darbeli Bilge (30 Aralık akşamı).** Yalnızca MLP, 32 adımla darbeli yapıldı: perplexity 24,1’den 26,2’ye çıktı, nöronların %58’i sustu. Bilge darbeye küçük modelden daha dayanıklı göründü.
2. **Son sistemin koşusu (31 Aralık, 02.21–04.43).** Bütün parçalar birlikte çalıştırıldı. Sonuçlar “Testler ve benchmarklar” bölümünde.
3. **Küçük modelle farkı.** Bilge’de teorik enerji oranı 0,40 (küçük modelde 0,49) ve attention kuralı kısa metinde ek kayıp getirmedi.
4. **Dil gösterisi.** Bilge’nin orijinal ağırlıklarında İngilizceye özel nöronların %1’i kapatılınca 100 İngilizce cümle başının 30’u Türkçe devam etti, %3’ü kapatılınca 38’i. Rastgele nöronlarda bu sayı 0’dı. Birçok çıktı karışık veya tekrarlı; nöronlar Vikipedi metniyle bulundu ve test SNN hâlinde yapılmadı.
5. **Büyük sınav (31 Aralık, 08.57).** 900 soruluk TurkishMMLU ve 2.048 tokenlık metin testi Bilge’de yaklaşık 6 saat sürdü. SNN 409, orijinal 419 doğru yaptı.
6. **İndirilebilir model (31 Aralık öğlen).** Ağırlıklar gerçek 8 bit dosyaya yazıldı: 18,06 GB’tan 10,79 GB’a. İlk denemelerde cümle yazma ve iki GPU’ya bölme hatalı çıktı, ikisi de düzeltildi. Paket, 269 bilinen sorunun 268’ini bildi.

## Tutmayan fikirler ve yapılan hatalar

En pahalı ders, ortalama kaybın bilgi kaybını gizleyebilmesiydi. Bu yüzden sonraki her değişiklik soru testiyle de sınandı.

| Tutmayan fikir | Sonuç (küçük model) |
| --- | --- |
| Nöronu yalnızca merkez nörona yakınlığıyla açmak | Perplexity 16,0’dan 25,6–52,3’e; nöronlar birbirine yeterince yakın değil (ortalama en yakın benzerlik 0,60) |
| Ağırlıklardan nöron blokları kurmak | Perplexity 1.951–3.182, model çöktü |
| Güçlü sızıntıyı tek formülle hesaplamak | Döngüde 41,7 olan perplexity formülle 901 oldu |
| Nöronların %10’unu kalıcı silmek | Kayıp %29–35, cevap koruma yaklaşık %73, parametre yalnızca %3,5 az |
| Attention kuralını yumuşatmak | Kayıp yine %4,6; kısa sorulardaki düşüş düzelmedi |

| Ölçüm hatası | Nasıl fark edildi, ne değişti |
| --- | --- |
| Ortalama kayba güvenmek | %3,9 kayıpta cevapların %15’i bozulmuştu; cevap testi kural oldu |
| “Bozan 8 bit değil” demek | İki cümleye bakılmıştı; test 8 bitin de cevapların %8’ini götürdüğünü gösterdi |
| Eşikte ortalama ve en büyük değeri kullanmak | Dev sinyaller sonucu bozuyordu; ortancaya geçildi |
| Yanlış etiketli deney | “%80 açık” satırı aslında %70’ti; her orana ayrı kayıt verildi |
| Küçük soru seti | 120 soruluk set birkaç puan oynuyordu; ayarda hiç kullanılmayan 271 soru eklendi |
| Kısayol ile döngünün ayrışması | Çok büyük sinyallerin kesilmesi ve tam buçukların yuvarlanması farklıydı; ikisi eşitlendi |
| Üç cümleden sonuç çıkarmak | Dil değişimi 100 cümle ve rastgele nöron kontrolüyle yeniden ölçüldü |

## Araştırma değeri

Eğitimsiz ANN-SNN dönüşümü ve üstel ağırlıklı darbe kodu bizden önce vardı. Katkımız, bunları metinsiz hazırlık ve yakınlığa bağlı erken durmayla birleştirmek ve 9 milyar parametreli Türkçe bir modelde kontrollü olarak ölçmektir.

### Önceki çalışmalar ve farkımız

| Çalışma | Ne yaptı? | Bize göre durumu |
| --- | --- | --- |
| [FS dönüşümü, 2020](https://arxiv.org/abs/2002.00860) | Darbenin yalnızca sayısını değil zamanını da kullandı; görüntüde nöron başına ortalama iki darbe | Zaman kodunun temeli |
| [CSS / TMN, 2024](https://arxiv.org/abs/2408.17245) | Potansiyeli her adımda ikiye katlayan, +1/−1 darbeli nöron; görüntü modelleri ve RoBERTa | Zaman kodumuzun en yakın öncülü. Onlar 1/2 eşiği, biz 2/3 eşiği ve erken bırakma kullanıyoruz |
| [SpikedAttention, 2024](https://papers.nips.cc/paper_files/paper/2024/hash/7c9341ad0263428b5057d92f4d88dfa0-Abstract-Conference.html) | Transformer’ı eğitimsiz çevirdi, softmax’ı da darbeye taşıdı | Darbe oranı bizden yüksek; denenen modeller daha küçük (Swin, BERT) |
| [LAS, 2025](https://arxiv.org/abs/2505.09659) | Büyük dil modellerinde kayıpsız dönüşüm bildirdi, OPT-66B’ye kadar | Bizden daha tam bir SNN ve kayıpsız; aynı şartlarda kıyaslamadık |
| [FAS, 2025](https://arxiv.org/abs/2502.04405) | Önce ince ayar, sonra kalibrasyonla dönüşüm | Biz eğitim yapmıyoruz |
| [SpikeLLM, 2024](https://arxiv.org/abs/2407.04752) | 7–70 milyar parametreli modeller; önemli kanalları kalibrasyon verisiyle seçti | Biz gerçek metin kullanmıyoruz |
| [SDLLM, 2026](https://arxiv.org/abs/2604.16475) | Matris çarpımını seyrek toplamayla değiştirdi, iki yönlü darbe kullandı | Hedefte en yakın çalışma; seyreklik için hafif bir ince ayar yapıyor |
| [Kirin, 2026](https://arxiv.org/abs/2602.08817) | Tam sayı ile darbeyi karıştıran dönüşüm; %84,66’ya varan enerji kazancı bildirdi | Hibrit fikrinde yakın; kıyas noktası farklı olduğu için yüzdeler doğrudan karşılaştırılamaz |
| [SpikingBrain, 2025](https://arxiv.org/abs/2509.05276) | 7 ve 76 milyar parametreli modelleri ek eğitimle dönüştürdü | Biz eğitimsiziz; onlar uzun metin için mimariyi de değiştiriyor |
| [BiSpikCLM, 2026](https://arxiv.org/abs/2605.13859) | Softmax’ı kaldırdı, damıtmayla eğitti | Daha tam bir SNN, ama eğitim istiyor |
| [Plug-and-Play Spiking Operators, 2026](https://arxiv.org/abs/2605.20289) | Softmax, SiLU ve normalizasyonu ince ayarsız darbeye çevirdi | Bizde klasik kalan parçalar için doğal sonraki adım |

SNN dışındaki öncüller de var:

- [SparQ](https://arxiv.org/abs/2312.04985), attention’da seçici okuma ve ortalama V fikrini eğitimsiz kullandı.
- [FPTQ](https://arxiv.org/abs/2308.15987), 8 bit kalibrasyonunda kelime tablosundan rastgele tokenların işe yaradığını gösterdi.
- [Deja Vu](https://arxiv.org/abs/2310.17157), her girdide yalnızca bazı nöronların gerektiğini gösterdi.
- [Bit-Pragmatic](https://arxiv.org/abs/1610.06920), çarpmayı yalnızca sıfır olmayan bitlerle yapan donanımı önerdi; zaman kodumuz matematikte buna yakındır.
- [Dile özel nöronlar](https://arxiv.org/abs/2402.16438), dil değiştirme gösterimizin öncülüdür.

### Bizim katkımız

1. **Metinsiz SNN hazırlığı.** Rastgele token fikrini 8 bit ölçeğinden öteye taşıdık: nöron eşikleri, darbe adımları ve dinlenme akımı da böyle bulunuyor.
2. **Hata sınırlı dinleme penceresi.** Kapılı (SiLU) MLP’de nöron, ateşleme noktasına yakınlığına göre ne kadar dinleyeceğine karar veriyor. Bilge’de toplamaları yaklaşık dörtte bir azalttı.
3. **Zamanın gerçekten bilgi taşıdığının denetimi.** Aynı darbeler, karışık zaman: Bilge’de uyum %86’dan %9’a düştü.
4. **Türkçe açık bir modelde uygulama.** Hugging Face’te Bilge için yaptığımız aramada çıkan ilk 20 modelin hiçbirinin adında SNN geçmiyordu.
5. **Olumsuz sonuçlar.** Tutmayan yollar sayılarıyla kayıtlı.

### Bugünkü düzeyi

Çalışma bugün bir teknik rapor veya atölye bildirisi düzeyindedir; bu bizim değerlendirmemizdir. Güçlü bir konferans makalesi için iki şey eksik: LAS, SpikeLLM ve Kirin ile aynı şartlarda kıyas ve belleği de sayan bir enerji ölçümü. Kaynak taramamız kısaydı, benzer bir çalışmayı kaçırmış olabiliriz.

## Başka alanlardaki değeri

Yöntem bugün en çok, ağırlığın hesapla aynı yerde durduğu donanımda ve gerçek veriyi paylaşamayan kurumlarda anlam kazanır. Tablodaki faydaların çoğu henüz yerinde ölçülmedi.

| Alan | Olası değeri | Bugünkü kanıt |
| --- | --- | --- |
| Nöromorfik ve bellek içi hesap yapan çipler | Çarpma yerine toplama burada gerçek enerji kazancına dönüşebilir | Teorik; donanımda denenmedi |
| Uzun metin işleyen sunucular | Önceki kelimelerin çoğunun V bilgisi okunmadan geçilebilir, bellek trafiği azalabilir | Sessiz kelime oranı ölçüldü, hız ölçülmedi |
| Sağlık, hukuk ve kamu gibi gizli verili alanlar | Dönüşüm gerçek metin istemediği için veri paylaşmadan yapılabilir | Yöntemin özelliği |
| Yorumlanabilirlik | Her kelimede hangi nöronun ne zaman ateşlediği kaydedilebilir | Kod bunu üretiyor; görsel gösterim yapılmadı |
| Türkçe yapay zekâ | Aynı mimarideki başka açık modellere de uygulanabilir | İki modelde denendi (0,6 ve 9 milyar parametre) |
| Sıradan kullanıcı bilgisayarı | Orijinalden yaklaşık %40 daha az bellek | Hesap; hız için 8 bit veya 4 bit sürümler daha pratik |
| Eğitim ve sinirbilim | Yakınlık, zamanlama ve ateşleme fikirlerini gerçek bir dil modelinde gösterir | Kavramsal |

## Sınırlar ve sıradaki işler

Sonuçlar umut verici, ama küçük testlere ve teorik bir enerji hesabına dayanıyor.

- **Test boyutu:** Bilge’de kalite 16 metin parçasıyla, uzun metin küçük modelde 3 parçayla ölçüldü.
- **Ayar seçimi:** Ayarlar küçük modelde eski 120 soruyla seçildi. Güvenilir karşılaştırma, ayarda kullanılmayan 271 soruluk settir.
- **Mimari:** Yalnızca Qwen3 mimarisi ve öncesinde OPT-125M denendi.
- **Model türü:** Bilge-9B-base sohbet etmez, verilen metni sürdürür. Sohbet sürümünde test yapılmadı.
- **Hız:** İki T4 GPU’da token başına 1,05 saniye, erken bırakma kapalıyken 0,63 saniye sürüyor. GPU’da 8 bit transformer’la kıyas yapılmadı.

Sıradaki işler:

- LAS, SpikeLLM ve Kirin ile aynı şartlarda kıyaslamak
- llama.cpp’nin 8 bit sürümüyle hız karşılaştırması yapmak
- Softmax, normalizasyon ve SiLU kapısını darbeye çevirmek
- Enerjiyi belleği de sayan bir simülatörde veya gerçek donanımda ölçmek
- Dil gösterisini SNN hâlinde tekrarlamak
- BİLGEM’i çalışmadan haberdar etmek

## Tekrar üretme ve lisans

Sonuçlar tek bir ayarla üretildi. Kod ve ham sonuçlar [GitHub’da](https://github.com/SyntheticCortex-Op-Sci-Test/Taksimdelisi-Bilge-9B-HybridSNN). Ayarın alanları sırasıyla açık nöron oranı, MLP çıkış payı, giriş payları (attention/MLP) ve dinleme penceresidir.

```bash
S=e0.8:0.003:0.001/0.0001:0:1:0:0.5
python katman.py --model $M --veri $C --R 64 --kayit $H --yalniz_hazirlik        # metinsiz hazırlık
python zaman.py  --model $M --veri $C --hazirlik $H --soru --deney int8 $S         # kalite ve cevap testi
python zaman.py  --model $M --veri $C --hazirlik $H --test 1 --denetim --deney e0.8:0.003:0.001/0.0001   # gerçek döngü, karışık zaman
python zaman.py  --model $M --veri $C --hazirlik $H --dikkat 5:1:3:0.1 --deney $S  # attention kuralı
python tmmlu.py  --model $M --veri $C --hazirlik $H --hangi orijinal,int8,snn      # TurkishMMLU
```

| Dosya | Görevi |
| --- | --- |
| `zaman.py` | Zaman kodu, dinleme penceresi, enerji sayımı |
| `dikkat.py` | Attention’da uzak kelimenin susması |
| `snn_bilge.py` | Etki eşiği, dinlenme akımı, darbe adımı, 8 bit ağırlık |
| `katman.py` | Rastgele tokenlarla metinsiz hazırlık |
| `soru.py`, `tmmlu.py` | Cevap testi ve TurkishMMLU |

Built with Bilge — https://bilge.gov.tr/license. Bu çalışma TÜBİTAK veya TÜBİTAK BİLGEM tarafından onaylanmış ya da desteklenmiş değildir.

## Kaynakça

1. Stöckl, Maass (2020). [Optimized spiking neurons classify images with high accuracy through temporal coding with two spikes](https://arxiv.org/abs/2002.00860)
2. Gu ve ark. (2024). [TMN: A Lightweight Neuron Model for Efficient Nonlinear Spike Representation](https://arxiv.org/abs/2408.17245); önceki sürümünün adı Canonic Signed Spike Coding
3. Hwang ve ark. (2024). [SpikedAttention: Training-Free and Fully Spike-Driven Transformer-to-SNN Conversion](https://papers.nips.cc/paper_files/paper/2024/hash/7c9341ad0263428b5057d92f4d88dfa0-Abstract-Conference.html)
4. Chen ve ark. (2025). [LAS: Loss-less ANN-SNN Conversion for Fully Spike-Driven Large Language Models](https://arxiv.org/abs/2505.09659)
5. Chen ve ark. (2025). [FAS: Fast ANN-SNN Conversion for Spiking Large Language Models](https://arxiv.org/abs/2502.04405)
6. Xing ve ark. (2024). [SpikeLLM](https://arxiv.org/abs/2407.04752)
7. Xu ve ark. (2026). [Spike-driven Large Language Model (SDLLM)](https://arxiv.org/abs/2604.16475)
8. Wang ve ark. (2026). [Kirin: Improving ANN efficiency with SNN Hybridization](https://arxiv.org/abs/2602.08817)
9. Pan ve ark. (2025). [SpikingBrain: Spiking Brain-inspired Large Models](https://arxiv.org/abs/2509.05276)
10. Guo ve ark. (2026). [BiSpikCLM](https://arxiv.org/abs/2605.13859)
11. Yuan ve ark. (2026). [Plug-and-Play Spiking Operators](https://arxiv.org/abs/2605.20289)
12. Ribar ve ark. (2023). [SparQ Attention](https://arxiv.org/abs/2312.04985)
13. Li ve ark. (2023). [FPTQ: Fine-grained Post-Training Quantization](https://arxiv.org/abs/2308.15987)
14. Liu ve ark. (2023). [Deja Vu: Contextual Sparsity for Efficient LLMs at Inference Time](https://arxiv.org/abs/2310.17157)
15. Albericio ve ark. (2016). [Bit-pragmatic Deep Neural Network Computing](https://arxiv.org/abs/1610.06920)
16. Tang ve ark. (2024). [Language-Specific Neurons](https://arxiv.org/abs/2402.16438)
17. Yüksel ve ark. (2024). [TurkishMMLU](https://arxiv.org/abs/2407.12402)
18. Yang ve ark. (2025). [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388)
19. Horowitz (2014). [Computing’s energy problem (and what we can do about it)](https://doi.org/10.1109/ISSCC.2014.6757323)
20. Han ve ark. (2015). [Learning both Weights and Connections for Efficient Neural Networks](https://arxiv.org/abs/1506.02626)
21. TÜBİTAK BİLGEM (2026). [Bilge-9B-base](https://huggingface.co/BILGEM-AI/Bilge-9B-base) ve [Bilge lisansı](https://bilge.gov.tr/license)
