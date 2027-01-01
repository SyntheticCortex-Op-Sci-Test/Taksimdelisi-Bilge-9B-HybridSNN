# Kanıtlar: Bilge-9B ve küçük modelde tam SNN

**Baran Akyol** · 1 Ocak 2027

Her iddia için: sayı, nasıl elde edildiği, ham çıktısı ve sınırı. **Ölçüldü** = programın çıktısı. **Hesap** = ölçülen sayılardan türetildi.

- **A bölümü:** Bilge-9B ve küçük modelin son ayarı. 2. gün raporundaki sayılar buradan. Ham çıktılar `bilge/` ve `yaris/` içinde.
- **B bölümü:** küçük modelde son ayardan önceki ölçümler. Sayıları A bölümüyle karıştırılmamalı.

# A. Son ayar

Ayar iki modelde de aynı: `P=4096, R=128, r=256, rq=512, rs=256, p1=4, p2=128, rk=32, pencere=8, ince=0.03`; erken durma açıkken `pen=0.5`, kapalıyken `pen=0`.

## A1. Bilge-9B, ana sınav (iki T4, 32 bit puan)

Kaynak: `bilge/son_sinav.txt` ve `.json`; kod `src/bilge_son_sinav.py`.

| Ölçü | 8 bit | Hibrit | Tam SNN, erken durma açık | Tam SNN, kapalı |
|---|---|---|---|---|
| Kayıp, 24 x 256 token | perplexity 23,47 | %3,8 (±0,8), en kötü %9,6 | %3,7 (±0,8), en kötü %8,6 | %3,2 (±0,5), en kötü %5,9 |
| Kayıp, 6 x 2.048 token | perplexity 15,39 | %3,1 (±0,9) | %3,5 (±0,7) | %2,1 (±0,6) |
| Korunan cevap, yeni / eski | 268 / 117 | 268 / 113 | 267 / 116 | 267 / 117 |
| Türkçe, yeni / eski | 76 / 59 | 76 / 55 | 76 / 58 | 76 / 59 |
| Toplama / çarpma, katman / çıktı | | 1,20 / klasik | 1,21 / 2,06 | 1,63 / 2,06 |
| TurkishMMLU, yönergesiz | 448 | 439 | 448 | 437 |
| TurkishMMLU, yönergeli | 442 | 437 | 423 | 425 |

- Yönergeli satırın kaynağı: `bilge/son_sinav_yonergeli.txt`.
- Enerji (**hesap**): 1,21 / 3 = 0,40; çıktı katmanıyla 0,42. Bellek ve tablo okumaları hariç.

## A2. Bilge-9B, öteki ölçümler

| İddia | Sonuç | Tür | Kaynak |
|---|---|---|---|
| Kelime üretme süresi | 82,8 ms'ye karşı 74,5 ms (1,11 kat), erken durma kapalı | ölçüldü | `bilge/dalga_hiz.txt` |
| Her darbe 8 bitlik tam sayı ekleyebiliyor | kayıp %3,7'den %3,8'e; korunan 383'ten 382'ye, Türkçe 134'ten 132'ye | ölçüldü | `bilge/elestiri_testi.txt`, satır A |
| 8 bit sinyalli transformer | kayıp %11,9 / %17,7; korunan 378 | ölçüldü | aynı dosya, satır B1 |
| Aynısı, susan nöronlarla | kayıp %11,1 / %15,9; korunan 374 | ölçüldü | aynı dosya, satır B2 |
| Paket boyutu | 9,68 GB | ölçüldü | `bilge/paket/uretim.txt` |
| Paketin kendisi, varsayılan ayar | 382/385, Türkçe 133/135; kayıp %3,2 (±0,8) / %3,2 (±0,3); 1,02 s/token | ölçüldü | `bilge/paket/sinama.txt` |
| Paket, erken durma kapalı | 383/385, Türkçe 135/135; kayıp %3,1 (±0,6) / %2,5 (±0,3); 0,80 s/token | ölçüldü | `bilge/paket/sinama.txt` |
| Paket, hızlı mod (`unpack`) | 383/385, Türkçe 135/135; kayıp %2,6 (±0,7) / %2,5 (±0,3); 0,22 s/token | ölçüldü | `bilge/paket/hiz.txt` |
| 1. gün TurkishMMLU, eşitlikler paylaştırılınca | orijinal 420, 8 bit 416, hibrit 416, attention kuralıyla 402; hibrit − orijinal −0,4 puan [−2,0; +1,1] | hesap | `bilge/esitlik_payi.txt`, kod `src/esitlik.py` |
| 1. günün hibriti, 16 bit puanla tekrar | yönergesiz 435, yönergeli 443 | ölçüldü, **rapora alınmadı** (78-94 eşitlik vardı) | `bilge/hibrit_yeniden_16bit_puan.txt` |

İlk dalga sınavı da 16 bit puanla yapılmıştı (`bilge/dalga_sinav.txt`); bu yüzden hepsi tek düzenekte tekrarlandı.

## A3. Küçük model, son ayar

| Ölçü | Erken durma açık | Kapalı | Kaynak |
|---|---|---|---|
| Kayıp, kısa / uzun | %2,0 (±1,1) / %1,9 (±0,8) | %2,5 (±0,9) / %1,0 (±1,1) | `49_kucuk_kural_acik`, `48_kucuk_yeni_ayar` |
| Korunan cevap | 263/274, Türkçe 54/61 | yeni set 214/216, Türkçe 44/46 | `50_elestiri_testi`, `48_...` |
| Toplama / çarpma | 1,45 | 1,71 | `49_...`, `48_...` |
| Tam sayı toplama testi | **geçmedi:** kayıp %3,6'dan %6,5'e, Türkçe 54'ten 50'ye | | `50_elestiri_testi` |
| 8 bit sinyalli transformer | kayıp %4,0, korunan 263; susan nöronlarla %4,1 ve 264 | | `50_elestiri_testi` |

Ek testler ana sınavdan başka 24 metinle yapıldı; küçük modelde tam SNN'in kaybı bu yüzden %2,0 değil %3,6.

## A4. Henüz kanıtımız olmayanlar

- Gerçek zaman döngüsünün Bilge'de ve 4.096 adımlı saatle aynı sonucu verdiği.
- Gerçek bir SNN çipinde çalıştığı veya hesaplanan kadar az enerji harcadığı.
- Yöntemin ilk olduğu. Dil modelini tümüyle darbeli yapan başka çalışmalar var (LAS, CSND, NEXUS).
- TurkishMMLU'da 8 bit modelle eşdeğer olduğu: yönergeli yazımda 19 soru geride.

# B. Küçük model, son ayardan önceki ölçümler

Model: Qwen3-0.6B · Bilgisayar: i7-6700HQ, 16 GB RAM

Ham çıktılar `yaris/` klasöründe, komutlar en altta.

## 1. Ağ gerçekten darbeyle mi çalışıyor?

| İddia | Sonuç | Tür | Kaynak |
|---|---|---|---|
| Dalga motoru gerçek zaman döngüsünde formülle aynı | Türkçe 48 ve İngilizce 40 token: aynı token %100, puan farkı **0** | ölçüldü | `42_dalga_dongu_kanit` |
| Darbeli çarpma motoru da aynı | 32 token: aynı token %100, puan farkı **0** | ölçüldü | `24_dongu_cift` |
| Bilgi darbelerin zamanında | Son 6 adımın zamanı karışınca kayıp 2,35'ten 16,54'e | ölçüldü | `42_dalga_dongu_kanit` |
| Bilgi dalganın fazında | Fazlar karışınca sapma 0,045'ten 9,8'e | ölçüldü | `35_dalga_ince` |
| Kaç zaman adımı gerekiyor? | bu iki metinde en çok 14; dev sinyalli ilk kelimede 19-20 | ölçüldü | `42_...`, `23_gercek_dongu` |

Döngüde izin verilen işlemler: toplama ve çıkarma, 2'nin katıyla kaydırma, karşılaştırma, sabit tabloya bakma. Aynılık çift hassasiyette gösterildi. Normal hassasiyette bilgisayar yuvarlaması tek bir darbeyi oynatınca kelimelerin bir kısmı değişiyor, kalite kaybı aynı düzeyde kalıyor.

## 2. Bilgisini koruyor mu?

| Soru seti | Düz 8 bit | Darbeli çarpma | Dalga | Kaynak |
|---|---|---|---|---|
| Yeni set, orijinalin bildiği 217 soru | 217 | 213 (%98,2) | **212 (%97,7)** | `29_turkce_kayip`, `39_dalga_sinav` |
| Bunların Türkçe olanı, 47 | 47 | 44 (%93,6) | **42 (%89,4)** | aynı |
| Eski set, orijinalin bildiği 62 soru | 58 | 56 (%90,3) | **56 (%90,3)** | `43_son_olcum` |
| Bunların Türkçe olanı, 14 | 14 | 14 | 13 | aynı |

Hepsi uzak nöron kuralı kapalıyken ölçüldü. Dalga sınavı iki kez çalıştırıldı, aynı 5 soru kaçtı (`44_dalga_sinav_tekrar`). **Eski sette %95 hedefi tutmadı**; o sette düz 8 bit model de 62'nin 4'ünü kaçırıyor. Eski set dün dünkü ayarları seçerken kullanılmıştı, bugün kullanılmadı.

## 3. Dil kalitesi ne kadar düştü?

Kayıp, perplexity'nin düz 8 bit modele göre artışı. Parantez, ortalamanın oynama payı.

| Metin | Darbeli çarpma | Dalga | Kaynak |
|---|---|---|---|
| 24 yeni metin x 256 token | %2,6 (±1,2), en kötüsü %9,1 | **%2,9 (±0,9)**, en kötüsü %6,7 | `43_son_olcum` |
| 4 metin x 2.048 token | %1,7 (±2,3), en kötüsü %4,9 | **%2,5 (±2,4)**, en kötüsü %5,6 | `32_uzun_metin`, `40_dalga_uzun` |

Ortalama iki motorda da %5 sınırının altında, ama tek tek bazı metinler sınırı aşıyor.

## 4. İşlem ve enerji: hangi ayarın sayısı hangisi?

Bu tablo önemli: **en düşük işlem ile en iyi cevap aynı ayarda elde edilmedi.**

| Ayar | Toplama / çarpma, katmanlar | İşlem enerjisi, düz 8 bite göre | Bilinen cevap | Türkçe |
|---|---|---|---|---|
| Darbeli çarpma, uzak nöron kuralı **açık** | 1,46 (ölçüldü) | %51 az (hesap) | 209/217 | 39/47 |
| Darbeli çarpma, kural **kapalı** | 1,72 (ölçüldü) | %43 az (hesap) | 213/217 | 44/47 |
| Dalga, kural kapalı | 1,84 (ölçüldü, 48 token) | %39 az (hesap) | 212/217 | 42/47 |

- Enerji hesabı: 45 nm'de toplama 0,1 pJ, 8 bit çarpma ve toplama 0,3 pJ. **Bellek okuma, çıktı katmanı ve nöronun kendi güncellemesi dahil değil. Çipte ölçülmedi.**
- Dalganın 1,84'ünde kapalı nöronların sinyal ağırlıkları da sayıldı. İlk iki satırda sayılmadı. Aynı sayımla yaklaşık 1,78 eder (hesap).
- Dalga, yalnızca Q·K kısmındaki toplamayı azaltıyor: 267'den 151'e, uzun metinde 105'e. **Bu kısım kısa metinde toplam işin yaklaşık %1-2'si**, yani toplam kazanç küçük. Asıl getirisi Q ile K'nın çarpılmaması.

## 5. Hız ve boyut

| İddia | Sonuç | Tür | Kaynak |
|---|---|---|---|
| Kelime üretme süresi, aynı çekirdeklerle | düz 8 bit 41,0 ms; dalga 46,8 ms (**1,14 kat yavaş**) | ölçüldü | `41_dalga_hiz` |
| Darbeli çarpma | düz 8 bit 41,4 ms; 47,7 ms (1,15 kat yavaş) | ölçüldü | `28_hiz` |
| Gerçek zaman döngüsü, taklit | 249 ms, topluca işlerken | ölçüldü | `27_sure_ve_denetim` |
| Küçük modelin boyutu | 1,50 GB'tan **0,64 GB'a**; kazanç 8 bitten, SNN'den değil | ölçüldü | paket klasörü |
| Bilge-9B'nin boyutu | 10,8 GB'tan yaklaşık 9,6 GB'a | **hesap, denenmedi** | |

Normal bilgisayarda SNN'in hız kazancı yok.

## 6. Tutmayanlar

| Fikir | Ölçülen sonuç | Kaynak |
|---|---|---|
| Q ve K'yı çıkarmak | çöktü | `1_...` |
| Kelime haritası | bütün katmanlarda çöktü; başlıkların %10'unda kayıp %5,6 | `8_...`, `12_...` |
| Manifold, nöronlarda | 28 katmanın 2'sinde yüzey; rastgele arkadaştan iyi değil | `7_manifold` |
| Manifold, kelimelerde | hata 0,335; rastgele yolla 0,316 | `13_...` |
| Halka kuralı, nöron ve attention'da | fark gösterilemedi | `2_...`, `6_...`, `13_...` |
| Normalizasyonu tamamen atmak | her şey birleşince kayıp %6,8, bilinen cevap %92,9 | `21_...` |
| Ateşleme sıklığını saymak | en iyi hâli %20 kayıp | `1_...` |

## 7. O sırada kanıtımız olmayanlar

- Bilge-9B'de çalıştığı. (Sonra ölçüldü: A1.)
- Gerçek bir SNN çipinde çalıştığı veya hesaplanan kadar az enerji harcadığı.
- Türkçe cevapların %95'ini koruduğu: **koruyamıyor**.
- Yöntemin ilk olduğu: taramamız kısa sürdü, böyle bir iddiamız yok.

## Tekrar üretme

`src/` klasöründe, `C` ölçüm klasörü (`~/.cache/snn-deneme`):

```bash
python kanit_dalga.py $C 48 cikti.json                       # 1: gerçek zaman döngüsü, dalga
python dongu.py --cift --uz 32 --parca 1 --model $C/qwen3-0.6b --veri $C --hazirlik $C/hazirlik06_r64.pt   # 1: darbeli çarpma
DALGA=vek=1 python soru_hizli.py $C hepsi duz snn            # 2: 217 soru
python son_olcum.py $C 256 24 90 cikti.json                  # 2 ve 3: 24 metin ve eski soru seti
DALGA=vek=1 python uzun_hizli.py $C 2048 4 4                 # 3: uzun metin
python hiz_testi.py $C                                       # 5: süre
```
