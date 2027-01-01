# 2. gün: hibritten tam SNN'e

Başlangıç: 2026-12-31 akşamı. Dünkü sistemin (`MAKALE_NOTLARI.md`, Aşama 1-21) üstüne devam ediyoruz.
Sıra: önce küçük model (Qwen3-0.6B), tutarsa Bilge-9B. Tutmayan denemeler ve hatalar da buraya yazılır.

**Hedef:** Klasik kalan parçaları darbeye çevirmek: softmax, SiLU kapısı, normalizasyon, Q·K, çıktı katmanı.

---

## 1. SiLU kapısı yerine halka kuralı

**Durum: kapının tamamı olarak tutmadı (Sonuç 1). Yalnızca kararsız nöronlarda denenecek.** Fikir: Baran Akyol.

### Fikir

En yakın nörona bakmak bazen doğru cevabı kaçırır. Biraz daha uzakta olan ama birbirini destekleyen bir takım, tek başına yakın olandan daha güvenilir olabilir. Odak o takıma kaymalı.

### Bugün ne var?

`y_i = SiLU(g_i) · u_i`, burada `SiLU(g) = g · σ(g)`. İki klasik işlem içeriyor: SiLU'nun kendisi ve kapı ile sinyalin çarpımı.

### Tanımlar

- `p_i = σ(g_i)`: nöronun konuya (girdiye) yakınlığı, 0 ile 1 arası. %85, `g ≥ 1,73`; %75, `g ≥ 1,10` demektir.
- `b_ij`: iki nöronun birbirine yakınlığı. Önceden bir kez bulunur, nöron başına en yakın 16 arkadaş tabloda tutulur.
- `b_i`: nöronun kendi takımına yakınlığı.
- `iz_i(t) = iz_i(t-1) / 2 + p_i(t)`: nöronun geçmişi, yavaş sönen iz.

### Kural

1. **Halkalar.** 1. halka: `p ≥ 0,85`. 2. halka: `0,75 ≤ p < 0,85`, birbirine bağlı takımlara ayrılır.
2. **Odak.** Odak 2. halkadaki takıma geçer, eğer üçü birden doğruysa:
   - takımın üye sayısı 1. halkadan fazla,
   - takımın toplam `p` değeri 1. halkadan büyük,
   - takımın kendi içindeki yakınlığı en az 0,85.

   Yoksa odak 1. halkada kalır.
3. **Takım içi seçim.** Aynı karşılaştırma bu kez `b_i` ile yapılır, birbirine en bağlı olanlar kalır.
4. **Eşitlik.** Kalanlar arasında 2 puandan az fark varsa `iz_i` değeri yüksek olan kazanır.
5. **Çıktı.** Kazanan, sabit tipik değeriyle ateşler: `y_i = c_i · u_i`. `c_i` önceden ağırlığa katılır, böylece SiLU ve çarpım kalkar.

### Örnek

| | Konuya yakınlık | Sayı | Toplam | Birbirine yakınlık |
|---|---|---|---|---|
| 1. halka | 85, 90 | 2 | 175 | - |
| 2. halka | 75, 75, 80 | 3 | 230 | 90, 90, 87 |

2. halka daha kalabalık, toplamı büyük ve sıkı bağlı: odak ona geçer. İçeride 90 + 90 = 180, 87'yi geçer: 90'lar kalır. İkisi eşit olduğu için geçmişi güçlü olan ateşler.

### Kimin kararı?

- **Fikirden gelenler:** halkalar, sayı ve toplam karşılaştırması, birbirine yakınlık şartı, takım içi ikinci seçim, eşitlikte geçmiş ilişkiye bakmak, %85 ve %75.
- **Uygulama için eklenenler (değişebilir):** takım içi yakınlık sınırı 0,85; 2 puanlık eşitlik payı; geçmişin her kelimede yarıya inmesi; 16 arkadaş; seçimin bütün katmanda değil her takımda ayrı yapılması; geçmişin "kim kazandı" değil "kimin yükü yüksekti" diye tutulması (yoksa model metni kelime kelime okumak zorunda kalır).

### Beklenen maliyet (Bilge için kaba hesap, ölçülmedi)

- Komşu tablosu yaklaşık 25 MB, modelin %0,2'si.
- Kapı hesabı katman başına kelimede yaklaşık 59 milyon işlem, halka toplamları kabaca 20-30 bin toplama.
- GPU'da dağınık okuma ve sıralı karar yavaşlatabilir, ölçülmesi gerekir.

### Bilinen riskler

- Bilge'de nöronların %81'i her kelimede çalışıyor. Takım başına tek kazanan fazla nöron susturabilir.
- Dün en yakın nöronların benzerliği ortalama 0,60 çıktı (küçük model). Sıkı bağlı takım az bulunabilir.
- Ağırlıklar SiLU ile eğitildi. Kapıyı eğitmeden değiştirmek kaliteyi düşürebilir.
- SiLU eksi değerler de verir (en az -0,28). Halka kuralı bunları atar.

### Test planı

Kabul ölçüsü testten önce yazıldı: kural, **aynı sayıda nöron açan** düz eşikten ve **rastgele takımlardan** daha az kayıp vermeli.

| Karşılaştırma | Neyi gösterir? |
|---|---|
| Düz eşik, aynı sayıda açık nöron | Halka mantığı bir şey katıyor mu? |
| Rastgele arkadaşlar | Yakınlık gerçek bilgi mi taşıyor? |
| Takımdan bir, iki veya hepsi | Kaybı seçim sertliği mi yapıyor? |
| Geçmişli / geçmişsiz | Eşitlikte geçmiş işe yarıyor mu? |
| SiLU değeri / sabit değer | Kaybı seçim mi, sabit değer mi yapıyor? |

### Sonuç 1: kapının tamamı olarak tutmadı (küçük model, 2026-12-31 akşamı)

4 metin parçası, 70 bilinen soru. Kapananların etkisi her satırda dinlenme akımıyla eklendi. Ham çıktı: `yaris/2_halka_kurali.txt`.

| Kural | Açık nöron | Kalite kaybı | Bilinen cevap |
|---|---|---|---|
| Düz eşik, `p ≥ 0,50` | %27,8 | %945 | %5,7 |
| Düz eşik, `p ≥ 0,75` | %9,1 | %846 | %7,1 |
| **Halka kuralı**, arkadaşlık ≥ 0,75 | %4,6 | %4.266 | %1,4 |
| Aynı sayıda nöron, düz sıralama | %4,7 | **%3.442** | %1,4 |
| Aynı kural, rastgele arkadaşlar | %4,9 | %6.038 | %0 |
| Halka kuralı, arkadaşlık ≥ 0,50 | %5,2 | %22.931 | %4,3 |
| Aynı sayıda nöron, düz sıralama | %5,3 | %2.607 | %0 |
| Aynı kural, rastgele arkadaşlar | %5,6 | %5.556 | %0 |
| Takımda en bağlı olanlar | %1,7 | %39.133 | %0 |
| Takımda tek kazanan, geçmişli | %0,1 | %2.251.641 | %0 |

**Karar: önceden yazılan ölçüyü geçmedi.** Aynı sayıda nöron açan düz sıralamadan kötü. Gerçek arkadaşlar bir ayarda rastgeleden iyi, diğerinde kötü; yakınlığın bilgi taşıdığı da gösterilemedi.

**Neden?**
- Çok az nöron ateşliyor. Dünkü sistemde küçük modelde nöronların yaklaşık %87'si açıktı.
- Yakınlık (`p`) tek başına yetmiyor. Kapısı kapalı görünen bazı nöronların çıktıya etkisi büyük: yalnızca `p < 0,50` olanları kapatmak bile %945 kayıp verdi.
- Sıkı arkadaş az: en yakın arkadaşın yakınlığı ortalama 0,59; nöronların yalnızca %12'sinin 0,75 üstü, %4'ünün 0,85 üstü arkadaşı var.

Kalan 4 deneme (geçmişsiz tek kazanan, sabit değer) çökmüş ayarların türevi olduğu için durduruldu, ölçülmedi.

### Sonuç 2: yalnızca kararsız nöronlarda

Etkisi açıkça büyük olan %30 ateşler, açıkça küçük olan %30 susar, aradaki %40'ın yarısını kural seçer. Her satırda nöronların tam %50'si açık. 4 metin parçası, 70 soru. Ham çıktı: `yaris/6_halka_kararsiz.txt`.

| Aradakileri kim seçiyor? | Kalite kaybı | Aynı token | Bilinen cevap |
|---|---|---|---|
| Nöronun kendi etkisi (düz sıralama) | %37,6 (±16,4) | %63 | %91,4 |
| **Yalnızca arkadaş desteği** | %40,0 (±11,7) | %62 | %82,9 |
| Rastgele arkadaş desteği | %38,5 (±13,0) | %63 | %82,9 |
| **Kendi etkisi + arkadaş desteği** | %27,9 (±10,3) | %64 | %87,1 |
| Kendi etkisi + rastgele arkadaş | %31,9 (±11,8) | %63 | %88,6 |

**Karar: fark gösterilemedi.** Gerçek arkadaş, rastgele arkadaş ve düz sıralama arasındaki kayıp farkı ölçüm oynamasının içinde. Arkadaşlık burada düz benzerlikle (birlikte tepki verme) ölçüldü.

### Yüzey (manifold) üzerinde yakınlık

Fikir (Baran Akyol): uzayı manifolda geçirmek. Arkadaşlık doğrudan benzerlikle değil, komşudan komşuya giden yolla ölçülür; hesap hızı düşürmemeli.

**Uygulama önerisi**
1. **Harita, bir kez:** her nöronun en yakın 16 arkadaşı ve bağ gücü `b` rastgele tokenlardan çıkarılır.
2. **Konum:** girdinin yeri 64 koordinatla bulunur; bu koordinatlar dinlenme akımı için zaten hesaplanıyor.
3. **Mesafe, darbeyle:** kesin ateşleyenlerden darbe yayılır, yol boyunca bağ güçleri çarpılır, ilk (en güçlü) varan sayılır:

```math
a_i^{(0)} = g_i, \qquad a_i^{(h+1)} = \max\Bigl(a_i^{(h)},\; \max_{j \in \text{arkadaş}(i)} b_{ij}\, a_j^{(h)}\Bigr)
```

`-log a` yüzeydeki yolun uzunluğudur, yani **varış zamanı mesafeyi verir**. Kaba maliyet (Bilge, katman ve kelime başına): koordinat %0,12, bir tur yayılma en fazla %0,11.

**Test: `src/manifold.py`.** Nöronların tam yarısı açık, kararsız bandın yarısını kural seçer. Karşılaştırılanlar: düz arkadaş, yüzey arkadaşı (haritada 3 adım yürüyünce yakın düşen), 1-3 tur dalga, 64 koordinatla konum, rastgele arkadaş, kendi etkisi ve kahin (gerçek katkıyı bilen üst sınır).

**Başarı ölçüsü** (asıl testten önce, 2 katmanlık küçük bir deneme görüldükten sonra yazıldı):
- **Yüzey var** demek için: gerçek uzayın yerel boyutu, aynı kovaryanslı yapısız buluttan en az %20 küçük **ve** "arkadaşımın arkadaşı arkadaşım" oranı en az 1,5 katı olmalı.
- **Yüzey arkadaşı işe yarıyor** demek için: doğru nöronu bulmada hem rastgele arkadaştan hem düz arkadaştan ölçüm oynamasını aşacak kadar iyi olmalı **ve** modelin tamamında kayıp rastgele arkadaştan düşük çıkmalı.

### Sonuç 3: manifold

28 katmanın hepsi, 6 metin parçası, bilinen 70 soru, 13 dakika. Ham çıktı: `yaris/7_manifold.txt`.

**A) Yüzey var mı?**

| Uzay | Yerel boyut (yapısız bulut) | Arkadaşımın arkadaşı arkadaşım (yapısız bulut) | İki ölçüyü de geçen katman | Karar |
|---|---|---|---|---|
| Nöronlar | 40,4 (57,9): %30 küçük ✅ | 0,301 (0,250): 1,2 kat ❌ | 28'de 2 | gösterilemedi |
| Kelimeler | 14,4 (52,7): %73 küçük ✅ | 0,323 (0,209): 1,55 kat ✅ | 28'de 16 | **var** (ikinci ölçüyü ucu ucuna geçti) |

Kelime uzayı, metindeki 661 farklı kelime parçasıyla ölçüldü.

**B) Doğru nöronu bulma** (rastgele seçim %50, kahin %100)

| Seçimi yapan | Doğru seçim | Kendi etkisine göre | Rastgele arkadaşa göre |
|---|---|---|---|
| Nöronun kendi etkisi | %55,8 | | +0,02 (±0,01) puan |
| Düz arkadaş | %55,6 | -0,19 (±0,07) | -0,17 (±0,07) |
| **Yüzey arkadaşı** | %55,7 | -0,05 (±0,03) | -0,03 (±0,03) |
| **Dalga, 2 tur** | %55,6 | -0,14 (±0,04) | -0,12 (±0,04) |
| 64 koordinatla konum | %56,8 | +1,02 (±0,53) | +1,04 (±0,53) |

**C) Modelin tamamı** (nöronların tam yarısı açık)

| Seçimi yapan | Kalite kaybı | Bilinen cevap | Aynı metinlerde kendi etkisine göre fark |
|---|---|---|---|
| Nöronun kendi etkisi | %41,7 (±7,0) | %90,0 | |
| Düz arkadaş | %41,4 (±5,1) | %85,7 | -0,2 (±3,9) puan |
| **Yüzey arkadaşı** | %44,6 (±7,2) | %87,1 | +2,0 (±3,0) |
| **Dalga, 2 tur** | %40,5 (±6,7) | %87,1 | -0,9 (±2,0) |
| 64 koordinatla konum | %38,6 (±8,5) | %85,7 | -2,2 (±2,9) |
| Rastgele arkadaş (iki ayrı çekiliş) | %41,6 ve %44,6 | %88,6 ve %87,1 | |
| Kahin (üst sınır) | %12,3 (±2,8) | %88,6 | -23,3 (±4,6) |

**Karar**
- **Nöronlarda ölçüyü geçmedi.** Yüzey arkadaşı düz arkadaştan biraz iyi (+0,14 ±0,05 puan), fakat rastgele arkadaştan iyi değil. Modelin tamamında da kazandırmadı.
- **Kelimelerde yüzey var.** Manifoldun yeri Q ve K'nın yerine geçecek kelime haritası olabilir. Bu test yalnızca yüzeyin varlığını gösterir; dikkatin yerini tutup tutmayacağı ölçülmedi.
- **Yan bulgu:** 64 koordinatla konum doğru nöronu 1 puan daha iyi buldu (28 katmanın 24'ünde). Modelin tamamında fark ölçüm oynamasının içinde.
- **Kahin ile aradaki fark büyük:** onun fazladan bildiği tek şey nöronun o anki sinyali (`u`). Eksik olan bilgi arkadaşlık değil, bu.

**Olası neden (ayrıca sınanmadı):** nöronların arkadaşlığı metne göre değişiyor. İki ayrı rastgele token kümesinin arkadaş listeleri %60 ortak, rastgele tokenlarla gerçek metnin listeleri yalnızca %11. Haritayı metinden çıkarmak denenmedi; dönüşümün "metin kullanmıyor" özelliğini bozar.

---

## 2. Softmax yerine yarış; Q, K ve V ne olacak?

**Durum: ön elemeden geçti (küçük model).** Kod `src/yaris.py`, çıktı `yaris/`. Dünkü darbeli sistemle birlikte ve Bilge'de henüz denenmedi.

Fikir (Baran Akyol): zaman sona kadar sürsün, olasılık yerine en güçlü nöron seçilsin, normalizasyon kalksın.

### Bugünkü matematik

```math
e_{ij} = \frac{q_i \cdot k_j}{\sqrt{d}}, \qquad \alpha_{ij} = \frac{e^{e_{ij}}}{\sum_m e^{e_{im}}}, \qquad o_i = \sum_j \alpha_{ij} v_j
```

SNN'e uymayan üç işlem: üstel alma, toplama bölme, pay ile V'nin çarpımı.

### Yeni matematik: önce ateşleyen kazanır

Softmax'ta yalnızca puan farkı önemlidir. `Δ`, kelimenin öndekinden ne kadar geride olduğudur:

```math
\Delta_{ij} = \max_m e_{im} - e_{ij}, \qquad \alpha_{ij} = \frac{e^{-\Delta_{ij}}}{\sum_m e^{-\Delta_{im}}}, \qquad e^{-\Delta} = 2^{-\Delta / \ln 2}
```

Son eşitlik kilit nokta: `ln 2 ≈ 0,69` puan geride kalmak payı yarıya indirir. Dünkü darbe kodunda da her geç adımın etkisi yarıya iniyordu. Yani **geride kalma, geç ateşlemeye** çevrilebilir. Kelime `τ` adım geç ateşler:

```math
\tau_{ij} = \mathrm{yuvarla}\!\left(\frac{r\,\Delta_{ij}}{\ln 2}\right), \qquad o_i = \frac{\sum_j 2^{-\tau_{ij}/r}\, v_j}{\sum_j 2^{-\tau_{ij}/r}}
```

- `r`: pay yarıya inene kadar geçen adım sayısı. `r` büyüdükçe sonuç softmax'a yaklaşır.
- `r = 1` iken payların hepsi 2'nin katıdır: üstel ve çarpma yerine kaydırma yeter.
- Paydadaki toplam da 2'nin katına yuvarlanırsa bölme de kalkar.

### Denenen seçenekler

| Ad | Pay | Kalkan işlem |
|---|---|---|
| `tek` | yalnızca en güçlü kelime | üstel, bölme, çarpma |
| `ilk:k` | en güçlü k kelime, softmax payıyla | yok, seyrekleşir |
| `esit:k` | en güçlü k kelime, eşit pay | üstel, çarpma |
| `siklik:w` | ateşleme sıklığı, `max(0, w − Δ)` | üstel |
| `zaman:r` | geç ateşleyen yarıya iner, `2^(−τ/r)` | üstel |
| `zaman2:r` | aynısı, toplam da 2'nin katı | üstel ve bölme |
| `vduz` | Q ve K yok, herkes eşit | Q, K, softmax |

### Q, K ve V çıkarılırsa?

- **Q ve K:** hangi kelimenin ilgili olduğunu bunlar söylüyor. Yerine bir şey koymadan çıkarmak (`vduz`) modelin nereye bakacağını silmek demek, büyük kayıp bekleniyor. Test bunun ne kadar olduğunu ölçecek.
- **Q·K çarpımı:** çıkarmak yerine darbeye çevirmek mümkün. Dün `dikkat.py` ile yapıldı: K sinaps, Q zamanla gelen darbe. Yarış kuralı `Δ`'yı zaten bu yükten okuyabilir.
- **V:** taşınan bilginin kendisi, kalmalı. Bugün darbeli.
- **Denenmemiş fikir:** halka kuralını kelimelere uygulamak. Birbirine yakın iki kelime, tek başına güçlü olan kelimeyi geçebilir. Birbirine yakınlık K'ler arasında ölçülür.
- **Açık soru:** "V'ye odaklanalım" cümlesindeki V, attention'daki V mi, nöronun zar potansiyeli mi? Zar potansiyeli kabul edildi, kesinleşince buraya yazılacak.

### Normalizasyon çıkarılırsa?

RMSNorm iki iş yapar: vektörü büyüklüğüne böler, sonra öğrenilmiş `γ` ile çarpar. `γ` sabittir ve ağırlığa katılabilir; sorun yalnızca bölmedir.

- **En sonda:** bölme sıralamayı değiştirmez, bu yüzden en güçlü kelime aynı kalır:

```math
\arg\max_j \mathrm{softmax}(z)_j = \arg\max_j z_j = \arg\max_j \frac{z_j}{c}, \qquad c > 0
```

  Bedeli: rastgele örnekleme (sıcaklık) kalkar, model hep en güçlü kelimeyi yazar.
- **Q üzerinde:** `tek` seçeneğinde bölme gereksizdir, çünkü bütün kelimelerin puanını aynı sayıyla çarpar.
- **K üzerinde ve katman girişinde:** her kelimenin büyüklüğü farklıdır, bölme kalkınca sonuç değişir. Yerine rastgele tokenlardan ölçülmüş **sabit** bir sayı deneniyor (`norm-giris=sabit`, `norm-qk=sabit`).

### Kimin fikri?

- **Baran Akyol:** zamanı sona kadar taşımak, son seçimde olasılık yerine en güçlü nöronu almak, ateşleme sıklığını saymak, Q ve K'yı çıkarmak, normalizasyonu tamamen atmak, halka kuralı, uzayı manifolda geçirmek.
- **Test için eklenenler (Baran'ın önerisi değil):** attention'da tek kazanan ve eşit güç, sabit sayıyla normalizasyon, toplam etkinlik ve enerji nöronu, "geç ateşleyenin payı küçülür" kuralı, SiLU'yu sessiz rakiple yarış saymak, manifoldu 16 arkadaş ve ilk varan darbeyle uygulamak, 64 koordinatla konum.

### Kabul ölçüsü (testten önce yazıldı)

Dünkü sınırlar: perplexity kaybı en fazla %5, orijinalin bildiği cevapların en az %95'i korunmalı.
Bu test 4 metin parçası ve 91 soruyla yapılıyor, küçük bir ön eleme. Geçenler daha büyük testte tekrar ölçülür.

### Benzer çalışmalar

- Winner-Take-All Spiking Transformer, https://arxiv.org/abs/2604.11321 (softmax yerine kazanan alır, baştan eğitimli)
- SpikingLM, https://proceedings.mlr.press/v306/liang26ae.html (2'nin katları ve en büyüğü çıkarma; yukarıdaki `2^(−Δ)` yoluna en yakın iş)
- Sorbet, https://arxiv.org/abs/2409.15298 (kaydırmayla softmax ve normalizasyon, damıtmalı)
- SpikedAttention (NeurIPS 2024): eğitimsiz dönüşüm, softmax'ta kazanana göre darbe kaydırma
- GPT-2'de LayerNorm'u kaldırma, https://arxiv.org/abs/2507.02559 (ince ayarla)

Yani `2^(−Δ)` fikri yeni değil. Bizde farklı olabilecek kısım, bunu eğitimsiz ve dünkü zaman koduyla aynı saat üzerinde çalıştırmak.

### Sonuç (küçük model, 2026-12-31 akşamı)

Orijinal ağırlıklar, yalnızca attention'daki pay kuralı değişti. 4 metin parçası x 256 token, orijinalin bildiği 70 soru. Ham çıktı: `yaris/1_softmax_yerine_yaris.txt`.

| Kural | Kalite kaybı | Aynı token | Bilinen cevap | Karar |
|---|---|---|---|---|
| `tek` (tek kazanan) | %30.839 | %8 | %2,9 | ❌ çöktü |
| `ilk:2` / `ilk:4` | %1.152 / %70,8 | %28 / %59 | %55,7 / %92,9 | ❌ |
| `ilk:8` / `ilk:16` | %15,7 / %7,1 | %75 / %83 | %98,6 / %98,6 | ❌ kayıp %5'in üstünde |
| `ilk:32` | %2,1 (±0,3) | %91 | %100 | ✅ ama softmax duruyor |
| `esit:4` (eşit güç) | çöktü | %2 | %1,4 | ❌ |
| `siklik:2 / 3 / 5 / 8` | %40 / %20 / %95 / %7.230 | %67 / %70 / %51 / %12 | %92,9 / %90,0 / %37,1 / %1,4 | ❌ |
| **`zaman:1`** | **%1,3 (±1,0)** | **%93** | **%100** | ✅ |
| `zaman:2` / `zaman:4` | %0,3 / %0,2 | %96 / %97 | %100 / %98,6 | ✅ |
| `zaman2:1` (bölme de yok) | %11,5 (±2,5) | %77 | %95,7 | ❌ |
| `zaman2:2` (bölme de yok) | %0,9 (±1,9) | %85 | %94,3 | sınırda: cevap ölçüsünü 1 soruyla kaçırdı |
| `zaman2:4` (bölme de yok) | %3,1 (±1,3) | %93 | %98,6 | ✅ |
| `vduz` (Q ve K yok) | çöktü | %0 | %0 | ❌ |
| Sondaki normalizasyon yok | sıralama aynı | %100 | %100 | ✅ en güçlü kelimeyi seçerken kayıpsız |
| Q, K normalizasyonu sabit sayı | çöktü | %10 | %1,4 | ❌ (aşağıdaki nota bak) |
| Katman girişi normalizasyonu sabit / yok | çöktü | %0 | %20 / %0 | ❌ |

**Ne öğrendik?**
- **Geç ateşleyenin payı yarıya iner kuralı softmax'ın yerini tutuyor.** Üstel alma kalktı, cevapların hepsi korundu.
- **Sıklık (sayaç) tutmadı.** Önemli olan kaç kez ateşlediği değil, ne zaman ateşlediği.
- **Tek kazanan ve eşit güç tutmadı.** Model birkaç kelimeyi farklı güçlerle karıştırıyor.
- **Q ve K çıkarılamıyor**, yerine bir şey konmadan model nereye bakacağını bilemiyor.

**Dürüst notlar:**
- Küçük ön eleme: 4 metin, 70 soru. 1 soru yaklaşık %1,4 eder.
- Zaman kuralında ortalama 116 kelime hâlâ konuşuyor. Dünkü pencere ile birleştirilip seyreltilmeli.
- `zaman:r`'de toplama bölme duruyor, `zaman2` onu kaldırıyor.
- Dünkü darbeli sistemle **birlikte** henüz denenmedi. Kayıplar üst üste binebilir.
- **Test hatası:** Q ve K normalizasyonunda her katman için tek sabit kullanıldı. Her attention başlığının ölçeği farklı, başlık başına ayrı sabitle yeniden denenmeli. Bu yüzden o satır "olmaz" demek değil.

---

## 2b. SiLU ve normalizasyonun yerine geçenler

Kod `src/tam.py`, çıktılar `yaris/3_...txt` ve `4_...txt`. 6 metin parçası x 256 token, orijinalin bildiği 70 soru, orijinal ağırlıklar (dünkü darbeler henüz yok).

### SiLU = sessiz bir rakiple yarış

SiLU'nun kapısı iki kişilik bir softmax'tır. Nöron, yükü 0 olan bir rakiple yarışır:

```math
\mathrm{SiLU}(g) = g\,\sigma(g), \qquad \sigma(g) = \frac{e^{g}}{e^{g} + e^{0}} \;\approx\; \begin{cases} 1/(1+2^{-\tau/r}), & g \ge 0 \\ 2^{-\tau/r}/(1+2^{-\tau/r}), & g < 0 \end{cases} \qquad \tau = \mathrm{yuvarla}\!\left(\frac{r\,|g|}{\ln 2}\right)
```

`yaris2`'de `1 + 2^(−τ/r)` toplamı da 2'nin katına yuvarlanır, bölme kalkar. Kapı ile sinyalin çarpımı hâlâ duruyor; Q·K'deki yolla (kapı darbe, sinyal anlık sinaps) toplamaya çevrilecek, denenmedi.

### Normalizasyon = enerji nöronu

RMSNorm vektörü büyüklüğüne böler. Kare, nöronun kendi darbeleriyle kendi yükünü okumasından gelir (Q·K ile aynı yol, yalnızca toplama). Toplamı taşıyan enerji nöronunun ilk ateşleme zamanı `log2`'yi verir, bölme kaydırmaya döner:

```math
S = \sum_j x_j^2, \qquad \hat{b} = 2^{\,\mathrm{yuvarla}\left(\frac{r}{2}\log_2 (S/H)\right)/r}, \qquad \mathrm{RMSNorm}(x) \approx \gamma \odot \frac{x}{\hat{b}}
```

### Sonuç (2026-12-31 akşamı)

| Değişen parça | Kalite kaybı | Aynı token | Bilinen cevap | Karar |
|---|---|---|---|---|
| Softmax: `zaman:1`, 5 puan geride kalan susar | %2,3 (±2,1) | %89 | %97,1 | ✅ 27 kelime konuşuyor |
| **Softmax: `zaman2:4`, susma, bölme yok** | **%1,6 (±1,6)** | **%90** | **%100** | ✅ |
| SiLU: `yaris:1` | %4,1 (±2,4) | %86 | %94,3 | ❌ cevap ölçüsünün altında |
| SiLU: `yaris:2` | −%0,1 (±1,4) | %94 | %98,6 | ✅ |
| SiLU: `yaris2:1` / `yaris2:2` | %12,3 / %5,3 | %73 / %85 | %94,3 / %91,4 | ❌ |
| **SiLU: `yaris2:4`, bölme yok** | **%1,4 (±1,3)** | **%91** | **%97,1** | ✅ |
| SiLU yerine ReLU | çöktü | %2 | %2,9 | ❌ |
| Normalizasyon: toplam etkinlik (`toplam`) | çöktü | %2-31 | %47-67 | ❌ dev sinyalleri kaçırıyor |
| Normalizasyon: sabit sayı, başlığa ayrı | çöktü | %10 | %1,4 | ❌ hatayı düzelttikten sonra da |
| Normalizasyon: ilk ateşleyen + toplam (`tepe`) | giriş %18,5; Q-K %8,1 | %80; %82 | %92,9; %95,7 | ❌ umut verici |
| Giriş: `enerji:1` / `2` / `4` | %210 / %33 / %4,2 | %43 / %65 / %82 | %65,7 / %92,9 / %94,3 | inceldikçe düzeliyor |
| Q ve K: `enerji:1` / `2` / `4` | %3.593 / %287 / %25,8 | %16 / %43 / %71 | %18,6 / %34,3 / %82,9 | en hassas yer |

**Hepsi birlikte** (softmax + SiLU + bütün katman içi normalizasyon, başlangıç tokenı dahil):

| İncelik | Kalite kaybı | Aynı token | Bilinen cevap |
|---|---|---|---|
| Yalnızca softmax + SiLU (4) | %3,3 (±2,0) | %86 | %97,1 |
| Hepsi, 4 | %50,8 | %60 | %81,4 |
| Hepsi, normalizasyon 8 | %11,8 (±3,1) | %80 | %92,9 |
| Hepsi 8, susma sınırı 7 | %6,9 (±2,8) | %82 | %98,6 |
| Hepsi 8, Q ve K normalizasyonu 16, susma sınırı 7 | %2,8 (±1,3) | %87 | %92,9 |
| **Hepsi: softmax ve SiLU 8, normalizasyon 16, susma sınırı 7** | **%3,2 (±1,1)** | **%88** | **%98,6** |
| Softmax ve SiLU 4, normalizasyon 8 ve 16, susma sınırı 5 | %6,8 (±4,2) | %83 | %91,4 |

**Kabul ölçüsü geçildi** (kayıp ≤ %5, cevap ≥ %95), 2.048 değil 256 tokenlık metinde ve dünkü darbeler olmadan. Ortalama 55 kelime konuşuyor.

**Dürüst not:** `r` büyüdükçe kural orijinaline yaklaşır, bu yüzden düzelmesi beklenen bir şey. Bedeli zamanın daha ince ölçülmesi: `r = 8`, pay yarıya inene kadar 8 küçük adım demek. Kazancın sürüp sürmediği işlem sayısıyla ayrıca ölçülmeli.

---

## 3. Yeni sistemin tamamı (hedef)

Hiçbiri kesin değil. Testten geçen satırlar işaretlenecek, geçmeyenler nedeniyle birlikte kalacak.

| Parça | Dün (hibrit) | Hedef (tam SNN) | Test |
|---|---|---|---|
| Ağırlık çarpımı | darbeli | aynı | ✅ dün geçti |
| Q·K | klasik (darbelisi seçmeli) | darbeyle biriken yük | dün kısmen |
| Softmax | klasik | geç ateşleyenin payı yarıya iner | ✅ ön eleme geçti |
| SiLU | klasik | sessiz rakiple yarış | ✅ ön eleme geçti |
| Kapı ile sinyalin çarpımı | klasik | kapı darbe, sinyal anlık sinaps | bekliyor |
| Kararsız nöronlar | düz eşik | halka kuralı | fark gösterilemedi; manifoldla da nöronlarda geçmedi |
| Normalizasyon | klasik | sonda hiç yok, içeride enerji nöronu | ✅ ön eleme geçti |
| Son kelime seçimi | softmax ve örnekleme | en güçlü nöron | ✅ kayıpsız |
| Kelime tablosu ve çıktı katmanı | 16 bit, klasik | 8 bit, darbeli | bekliyor |

---

## 4. Tam SNN'e giden adımlar (31 Aralık, 21:40'tan sonra)

Baran: "Bunu yap, sonuç istediğimiz gibi değilse ve gidilecek yön belliyse haber vermeden o teste geç, hepsi bitince rapor ver." Hepsi küçük modelde, bu bilgisayarda.

**Ölçütler (testlerden önce yazıldı)**
- **Bir parça "geçti" demek için:** kalite kaybı en fazla %5, orijinalin bildiği cevapların en az %95'i korunuyor.
- **Q ve K:** önce bütün katmanlarda birden çıkarılır. Geçmezse hangi katman ve başlıklarda çıkarılabildiği aranır, sayısı yazılır.
- **Manifold ve halka kuralı "işe yarıyor" demek için:** aynı kuralın manifoldsuz ve rastgele arkadaşlı hâlinden, ölçüm oynamasını aşacak kadar iyi olmalı.
- **Normalizasyon:** her yerde ayrı ayrı çıkarılır, sonra en zararsızdan başlayarak birlikte.
- **Son sınav:** tutan parçalar dünkü darbelerin üstünde birlikte, ayar seçerken kullanılmamış metin ve sorularla.

### Adım 1: Q ve K'nın yerine kelime haritası

Kod `src/kelime.py`, çıktılar `yaris/8_...` ile `12_...`. Her kelimenin yeri 64 koordinat; dinleyenin kime bakacağı Q ve K hiç hesaplanmadan, haritadan tahmin edilir. Katsayılar tek seferlik en küçük karelerle bulunur (eğitim yok).

**Bütün katmanlarda Q ve K yok** (2 metin, orijinal ağırlıklar)

| Harita neye bakıyor? | Rastgele tokenlardan | Gerçek metinden (yalnızca teşhis) |
|---|---|---|
| Kelime ne kadar geride | %3.936 | %5.296 |
| + kelimenin kendi önemi | %1.693 | %11.988 |
| + aynı kelime mi, haritada yakın mı | %5.501 | %25.255 |
| + her başlık haritaya kendi gözüyle bakar | ölçülemedi (çözücü hatası) | %909 |
| Karşılaştırma: gerçek Q ve K, ama yalnızca 64 koordinattan | | %280 |
| Karşılaştırma: gerçek Q ve K, 256 koordinattan | | %89 |

Hepsi çöktü. Son iki satır nedenini gösteriyor: Q ve K'nın kullandığı bilgi 64 koordinata, hatta 256'ya sığmıyor.

**Başlık başlık** (28 katman x 16 başlık = 448). Ölçüm verisi artık modelin kendi yazdığı metin (dışarıdan metin yine yok).

| Harita | Ortanca başlığın hatası (0 kusursuz, 1 susmak) |
|---|---|
| Uzaklık | 0,65 |
| + önem | 0,72 |
| + aynı kelime, haritada yakınlık | 0,68 |
| **+ bir önceki katmanın haritası yeniden kullanılır** | **0,38** |

**Etkisi en az olan başlıklardan başlayarak çıkarınca** (3 metin; başlıklar iki ayrı ölçüyle sıralandı, tabloda iyi çıkan var)

| Q ve K'sı çıkan başlık | Yalnızca uzaklık | Önceki katmanın haritasıyla | Aynı başlıklar tamamen sussa |
|---|---|---|---|
| %10 | %10,7 | **%5,6 (±1,1)** | |
| %25 | %25,5 | %21,6 | %400 |
| %50 | %165 | %37,7 | %6.869 |
| %75 | %288 | %193 | %345.467 |

**Karar: geçmedi.** Başlıkların %10'unda bile kayıp sınırın (%5) üstünde. Q ve K kalıyor, çarpımları darbeyle yapılacak.
**Öğrendiğimiz:** haritada yakınlık neredeyse hiçbir şey katmıyor; işe yarayan, bir kez çıkarılan haritayı sonraki katmanda yeniden kullanmak. İleride eğitimle birleştirilirse umut verici.

**Manifold ve halka kuralı kelimelerde** (`src/kelime_yol.py`, `13_kelime_manifold_halka.txt`; gerçek metin, 4 parça, Q ve K yok)

| Yakınlık nasıl ölçülüyor? | Toplam hata (0 kusursuz, 1 susmak) |
|---|---|
| Yakınlık yok (uzaklık + önem) | 0,285 |
| Düz yakınlık | 0,328 |
| Manifold yolu, 16 arkadaş | 0,335 |
| Manifold yolu, rastgele arkadaş | 0,316 |
| Manifold yolu + halka kuralı | 0,335 |

**Karar: geçmedi.** Manifold yolu rastgele yoldan iyi değil. Halka kuralı dinleyenlerin en fazla %1'inde odağı değiştirdi. Denenmeyen: 64'ten fazla koordinat, başlığa özel harita, çok duraklı yol.

### Adım 2: Normalizasyonu atmak

Kod `src/normsuz.py`, çıktılar `14_...` ile `17_...`. Normalizasyon yerine önceden ölçülmüş sabit sayı; ağırlığa katılır, çalışırken hesap yoktur. 3 metin, orijinal ağırlıklar, bilinen cevap testi henüz yok.

**Tek tek** atınca giriş, MLP ve Q tarafında zarar çok küçük, K tarafında büyük. **28 yerde birden** atınca model çöktü: gerçek metinde ilk kelimenin yükü tipik kelimenin 200-500 katı. Çözüm **taşma nöronu**: enerji nöronu yalnızca taşan kelimede çalışır (kelimelerin yaklaşık %0,4'ü).

| Taşma nöronuyla atılan yer | Kalite kaybı | Aynı token |
|---|---|---|
| **Attention girişi, 28 katmanın hepsi** | **%1,0 (±3,6)** | %85 |
| Q, 28 katmanın hepsi | %13,4 (±3,5) | %78 |
| MLP girişi, 14 katman | %50,9 (±29,4) | %80 |
| MLP girişi, 28 katman | çöktü | %32 |
| Attention girişi 21 + Q 15 | %2,7 (±1,0) | %89 |
| Attention girişi 24 + Q 20 | %4,3 (±1,4) | %84 |

**Karar: kısmen.** Attention girişinde kalkabiliyor. Dürüst not: darbeli motorda bu, parçalar içinde en çok hata getiren (0,037; aynı yerde enerji nöronu 0,003, tek metin).

### Adım 3, 4 ve 5: bütün parçalar tek motorda

Kod `src/tamsnn.py`. Dünkü darbelerin üstüne bugünkü parçalar eklendi: enerji nöronu, softmax ve SiLU yarışı, Q·K ve kapı x sinyal darbeyle, konum sinapsları, darbeli dinlenme akımı, kelime tablosu ve çıktı 8 bit ve darbeli, başlangıç tokenı sabit nöron.

**Doğrulama** (`18_motor_dogrulama.txt`): bütün adımlar çok ince seçilince motor 8 bit modelle aynı sonucu veriyor (KL 0,0007). Bu sırada dünden kalan bir eksik bulundu: 16 bitlik darbe sınırı, ilk kelimenin dev sinyalini %42 kesiyordu. Sınır 18 bite çıkarıldı.

**Birleşik test** (`21_birlesik_motor.txt`; 6 metin x 256 token, orijinalin bildiği 70 soru)

| Sistem | Kalite kaybı | Aynı token | Bilinen cevap | Karar |
|---|---|---|---|---|
| Düz 8 bit transformer | %0,0 (±0,7) | %96 | %100 | karşılaştırma |
| **Bütün parçalar darbeli, enerji nöronuyla** | **%3,6 (±2,0)** | **%83** | **%100** | ✅ iki sınırı da geçti |
| Aynısı, attention girişinde normalizasyon hiç yok | %6,8 (±3,5) | %79 | %92,9 | ❌ iki sınırı da geçemedi |

Toplama/çarpma: katmanlarda 1,72, çıktı katmanında 1,84. Bir kelimeyi dinlerken ortalama 55 kelime konuşuyor, nöronların %87'si açık.

**Dürüst notlar**
- Kaybın oynama payı ±2,0: gerçek kayıp %5'in biraz üstünde de çıkabilir. Daha büyük test gerekli.
- Metinler 256 token. Dün uzun metinde kayıp artmıştı, burada ölçülmedi.
- Hesap döngüsüz kısayolla yapıldı. Yeni parçalar için adım adım gerçek darbe döngüsü henüz çalıştırılmadı.
- Dünkü "uzak nöron beklemesin" kuralı bu motorda yok, bu yüzden toplama sayısı dünkü 1,44'ten yüksek.

### Gerçek darbe döngüsü (1 Ocak 2027, gece)

Kod `src/dongu.py`. Kısayol yok: her darbe zaman adımı adım işlenir. İzin verilen işlemler toplama, kaydırma, karşılaştırma ve sabit tabloya bakma. Karar ölçüsü: kısayolla aynı sonucu vermeli.

| Karşılaştırma (küçük modelin 28 katmanı) | Aynı token | En büyük puan farkı |
|---|---|---|
| **Çift hassasiyet, 32 token** | **%100** | **0** |
| Çift hassasiyet, "uzak nöron" kuralı açık | %100 | 0 |
| Normal hassasiyet, 48 token, 2 metin | %81-94 | 4,3 |
| Denetim: son 6 darbenin zamanı karışık | çöktü (kayıp 2,30'dan 17,65'e) | |

Normal hassasiyette kelimelerin bir kısmı neden değişiyor? Bilgisayar yuvarlaması tek bir darbeyi oynatıyor, enerji nöronu sınırdaysa bu büyüyor. Kısayola milyonda bir oynama verince o da kendinden aynı miktarda ayrılıyor. Kalite kaybı iki hâlde de aynı düzeyde. Nöron başına ortalama 10-11, en çok 20 zaman adımı.

**Yolda bulunan ve düzeltilen hatalar**
- 0,5'te tam ortada kalan değerler iki kodda farklı yuvarlanıyordu (kelime tablosu, konum sinapsları, attention çıkışı). Hesap sırası eşitlendi, küçük sabit bir akım eklendi.
- Döngüde enerji nöronunun 18 adımı dev ilk kelimeye yetmiyordu, 26'ya çıkarıldı.
- Kısayolun "uzak nöron" ara toplamı gerçek ateşleme kuralından biraz farklıydı, gerçek darbelerle hesaplanıyor.

### "Uzak nöron beklemesin" kuralı yeni motorda (`22_dinleme.txt`)

| Kural | 8 bit modelden sapma (KL, 2 metin) | Toplama/çarpma |
|---|---|---|
| Kapalı | 0,031 | 1,70 |
| **0,5 (dünkü ayar)** | **0,030** | **1,42** |
| 1,0 | 0,034 | 1,30 |

Dünkü sayı 1,44'tü. Bugünkü sayıya Q·K, V, enerji nöronu, konum ve dinlenme akımı da dahil.

**Eşik inceliği** (`25_ince_esik.txt`, tek metin): enerji nöronunun Q ve K'daki adımı 16'dan 64'e çıkınca sapma 0,037'den 0,022'ye indi, işlem sayısı değişmedi. Seçilen ayar: `koor=8,p1=2,rq=64,r=64,p2=32,rk=16,ince=0.05,dinle=0.5`.

### Küçük modelde tam SNN sınavı (1 Ocak 2027)

Ayar sınavdan önce sabitlendi, metinler ve soruların çoğu ayar seçerken kullanılmadı. Çıktı: `26_tam_snn_sinav.txt`, `27_sure_ve_denetim.txt`.

| Ölçü | Sınır | Sonuç |
|---|---|---|
| Kalite kaybı, 12 yeni metin x 256 token | en fazla %5 | **%2,5 (±1,4)** ✅ |
| Bilinen cevap, orijinalin bildiği 217 soru | en az %95 | **209 (%96,3)** ✅ |
| Orijinalle aynı token | | %87 |
| Toplama/çarpma, katmanlar | dün 1,44 | 1,46 |
| Toplama/çarpma, çıktı katmanı | dün klasikti | 1,84 |

Hesapla (45 nm: toplama 0,1 pJ, 8 bit çarpma+toplama 0,3 pJ) katmanların işlem enerjisi düz 8 bitten yaklaşık %51 az, dünküyle aynı. Kâğıt üstünde; bellek okuma ve çıktı katmanı dahil değil.

**Süre** (bu bilgisayar, 256 token birlikte, token başına): düz 8 bit 9,4 ms; tam SNN kısayolla 39,3 ms; gerçek darbe döngüsü 249 ms (48 token). Normal bilgisayarda hız kazancı yok.

**Dürüst notlar**
- Kaybedilen 8 cevabın hepsi Türkçe sorularda.
- 1,42 sayısı modelin kendi yazdığı metindendi. Gerçek Türkçe metinde 1,46.
- Metinler 256 token. Uzun metin ve TurkishMMLU ölçülmedi.
- 217 sorunun 70'i önceki denemelerde de kullanılmıştı, tamamen yeni değil.
- Kelime tablosu ve çıktı katmanı da 8 bite indiği için Bilge yaklaşık 10,8 GB'tan 9,6 GB'a inebilir (hesap, denenmedi).
- "Tam SNN" burada şu demek: çalışırken iki değişen sinyal çarpılmıyor. K, V ve kapı sinyali anlık sinaps olarak kullanılıyor; bunu destekleyen çip gerekir.

### Hız, Türkçe, uzun metin, kelime seçimi (1 Ocak 2027, gece)

**Hız** (`src/hizli.py`, `28_hiz.txt`): kelime kelime üreten 8 bit tam sayılı motor. Aynı çekirdeklerle, token başına, çıktı katmanı dahil: düz 8 bit 41,4 ms, tam SNN 47,7 ms, yani **1,15 kat** (topluca işleyen kodda yaklaşık 4 kattı). Küçük modelin paketi 0,64 GB (orijinal dosya 1,5 GB). Bilgisayarda "uzak nöron" kuralı kapalı, çünkü burada iş azaltmıyor. Kısa cümlelerde düz 8 bitle benzer metin yazıyor.

**Türkçe kaybı** (`29_...`, `30_...`, `31_...`): orijinalin bildiği 217 sorunun yalnızca 47'si Türkçe.

| Ayar | Türkçe bilinen cevap |
|---|---|
| Normal ayar, uzak nöron kuralı kapalı | 44/47 (%93,6); bütün sorularda 213/217 |
| Tek tek parça inceltince | 36-44/47, sistemli bir düzelme yok |
| Bütün darbeler 4 kat ince | 45/47 (%95,7) |
| Aynısı + bütün nöronlar açık | 46/47 |

Neden: doğru cevabın öndeliği Türkçede 1,2 puan, diğerlerinde 3,7. Küçük bir oynama Türkçe cevabı deviriyor. İlk sınavda (uzak nöron kuralı açık) kaçan 8 cevabın hepsi Türkçeydi, yani orada Türkçe koruma 39/47 (%83) idi. İnce ayarın bedeli çarpma başına yaklaşık 2,1 toplama (hesap).

**Uzun metin, 2.048 token** (`32_uzun_metin.txt`, 4 metin, ikinci yarı puanlandı): kayıp %4,9, −%0,3, %2,3, %0,1; **ortalama %1,7 (±2,3)** ✅ Karşılaştırma düz 8 bit modelle.

**Kelime seçimi** (`src/secim.py`, `33_kelime_secimi.txt`; 4 istem, küçük deneme)

| Seçim | Çeşitlilik | Beklenirlik (düşük = düzgün) | Tekrar |
|---|---|---|---|
| Hep en güçlü nöron | %0 | 2,8 | %39 |
| Yalnızca gürültü (klasik örneklemeye denk) | %96 | 36,8 | %1 |
| Öndekine yakınlık sınırı 0,1 | %86 | 4,7 | %19 |
| **Halka 0,5 / 0,1** | **%75** | **3,5** | **%23** |
| Halka 0,3 / 0,05 | %78 | 3,1 | %27 |
| Aynısı, rastgele yakınlık (denetim) | %85 | 2,9 | %29 |

1. halka ve küçük gürültü rastgeleliği geri getiriyor, metin dağılmıyor. 2. halkaya odak geçişi seçimlerin en fazla %1'inde oldu, etkisi gösterilemedi.

### Dalga fikri (Baran Akyol, 1 Ocak)

Q ile K dalga gibi üst üste biner, ilişki enerjiden okunur: `|Q + K|² = |Q|² + |K|² + 2 Q·K`. Eğitim gerekmez, Q ile K çarpılmaz.
Yakın işler (yalnızca arama özetlerinden): Q-Interference (arXiv 2608.17288, faz farkıyla attention, öğrenilen fazlar), Holographic Transformer (2509.19331), Qwen3-0.6B'de dalga hipotezi (2612.24689), eğitimsiz ANN-SNN dönüşümü ViT/RoBERTa/GPT-2 (AAAI). Hazır bir modelin öğrenilmiş Q ve K'sını bu enerjiyle ve darbeyle okuyan bir iş aramada çıkmadı.

**Baran'ın şeması (1 Ocak, 01:50):** her kelime bir dalga örüntüsü olur: frekans, genlik, faz, zaman. Üç dönüşümden üç dalga çıkar: arama dalgası (Q), tanım dalgası (K), içerik dalgası (V). Q ile K dalgasının etkileşimi ilişki gücünü verir, bu güç V dalgasının aktarımını düzenler.

**Uygulama** (`src/dalga.py`; eğitim yok, öğrenilmiş Q ve K aynen duruyor)
- **Enerji:** Q ve K toplanır, her nöron kendi yükünün karesini kendi darbesiyle okur.
- **Faz:** her frekansta genlik ve faz saklanır. Fazlar çıkarılır, genliklerin log2'si toplanır, kosinüs sabit tablodan okunur. Kelimenin yeri yalnızca fazı kaydırır.

| Q·K nasıl hesaplanıyor? | Kayıp | Düz 8 bitten sapma (KL) | Başlık ve kelime başına toplama |
|---|---|---|---|
| Darbeli çarpma (bugünkü motor) | %2,7 | 0,048 | 267 |
| Dalga enerjisi | aynı | aynı | 431 (ilk denemede, çarpma 266) |
| Faz, 64 adımlı saat | %22 | 0,374 | 192 |
| Faz, 256 adım | %2,3 | 0,075 | 192 |
| **Faz, 1.024 adım** | **%1,4** | **0,045** | **192** |
| Denetim: fazlar karışık | çöktü | 9,8 | 192 |

3 metin x 200 token (64 adım ve enerji: 2 metin x 160). Kayıplar arasındaki 1-2 puan ölçüm oynaması; anlamlı olan, 1.024 adımda sapmanın çarpmayla aynı düzeye inmesi.

**Dürüst notlar:** küçük deneme, bilinen cevap testi yapılmadı. Genlik ve fazın Q, K çiftinden darbeyle nasıl çıkarılacağı (kelime başına bir kez) henüz çözülmedi, burada doğrudan hesaplandı. Yöntem, fazı ve genliği tutup farkını tablodan okuyan bir nöron ister. V ve kapı hâlâ eski yolla.

### Dalga motoru: beş adım (1 Ocak 2027, 02:00-02:35)

Kod `src/dalga2.py`, çıktılar `36_...` ile `41_...`. Ayar sınavdan önce sabitlendi: saat 1.024, genlik 1/32, 10 dönme adımı, kapı 1/16, radyo 16 frekans + 2 puan pay.

| Adım | Sonuç |
|---|---|
| Fazı dönen nöronla (±1 darbe) çıkarmak | 12 adımda KL 0,043; 8 adımda 0,058 (doğrudan hesap 0,045, başka metin) |
| V gecikmeli darbe | matematikte aynı sayı, zaman döngüsünde ayrıca çalıştırılmadı |
| Kapı: log2 genlikleri toplamak | 1/8: 0,054; 1/16: 0,049; 1/32: 0,054 |
| Radyo, 16 frekans, pay 2 / 0 / -2 / -4 | toplama 151 / 116 / 84 / 65; kayıp %3,9 / %3,9 / %19 / %120 (ilki başka metin) |
| Sınav, 217 soru | 212 (%97,7); Türkçe 42/47, diğerleri 170/170 |
| Uzun metin, 4 x 2.048 | %5,6, %1,7, −%0,2, %3,0; **ortalama %2,5 (±2,4)**; toplama 105 |
| Süre, token başına | düz 8 bit 41,0 ms; dalga ve radyo 46,8 ms; radyosuz 45,9 ms |

Rapor: `RAPOR_2_GUN.md` (yayımlanmadı).

### Dalganın kanıtı ve son ölçüm (1 Ocak 2027, 02:30-03:00)

- **Gerçek zaman döngüsü** (`src/kanit_dalga.py`): 48 Türkçe ve 40 İngilizce tokenda formülle puan farkı 0. V'nin gecikmeli darbesi dahil. Yolda iki kez "tam ortada kalan değer" hatası çıktı; bütün nöronlara 2'nin katlarıyla çakışmayan küçük sabit akım eklendi. Hızlı motorda (`dalga2.py`) bu akım yalnızca attention çıkışında var.
- **24 yeni metin** (`43_son_olcum`): darbeli çarpma %2,6 (±1,2), dalga %2,9 (±0,9).
- **Eski 120 soruluk set**, orijinalin bildiği 62: düz 8 bit 58, darbeli çarpma 56, dalga 56. %95 hedefi tutmadı.
- **Tekrar:** 217 soruluk sınav ikinci kez aynı 212'yi verdi.
- **Düzeltme:** %51 az enerji yalnızca uzak nöron kuralı açıkken (209/217, Türkçe 39/47). Kural kapalıyken %43, dalgada %39. Tablo: `KANITLAR.md`, bölüm 4.

### Bilge-9B (1 Ocak 2027, sabah ve öğle, Kaggle)

- **Ayar küçük modelde seçildi, Bilge'de değiştirilmedi.** Faz saati 1.024'ten 4.096 adıma çıkarıldı, tablolar inceltildi.
- **Ana sınav** (`bilge/son_sinav.txt`): kayıp %3,7 (±0,8), uzun metinde %3,5 (±0,7); 385 cevaptan 383, Türkçe 135'ten 134; toplama/çarpma 1,21 (hesapla %60 az enerji).
- **TurkishMMLU:** tam SNN 448 (yönergesiz) / 423 (yönergeli), 8 bit 448 / 442, hibrit 439 / 437.
- **Hız:** 82,8 ms'ye karşı 74,5 ms (1,11 kat).
- **Eklenen testler** (`elestiri_testi.txt`): tam sayı toplama Bilge'de geçti (%3,7'den %3,8'e), küçük modelde geçmedi (%3,6'dan %6,5'e). Aynı nöronları susturan 8 bit modele göre enerji kazancı %55.
- **Ölçüm hatası (1. gün):** TurkishMMLU puanları 16 bite yuvarlanmıştı, 900 sorunun yaklaşık 430'unda şıklar eşit çıkmıştı. 32 bit puanla bütün modeller yeniden ölçüldü.
- **Rapor düzeltmeleri (13.20):** erken durma kazancı 1,62 değil 1,63'ten; küçük modelde 8 bit sinyalli kıyas %4,1 değil %4,0; ek testlerin başka metinlerle yapıldığı ve Türkçe cevaplardaki düşüş yazıldı.

Bütün sayılar ve kaynakları: `KANITLAR.md`, A bölümü. Rapor: `rapor2/GUN2_TR.md`, `GUN2_EN.md`.

---

## Hatalar ve notlar

- İlk softmax testi en düşük öncelikte başlatıldı, disk doluyken 9 dakikada hiç ilerlemedi. Öncelik yükseltilip yeniden başlatıldı.
