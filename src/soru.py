"""Correct answer test: how many of the questions known by the original does the SNN also know? The answer is chosen by first token among candidates of the same kind;
the 'serbest' (open) column asks whether the model's first choice is the right answer when no candidates are given. Questions are used for measuring only."""
import argparse, json, os, time, torch
from snn_bilge import SNN
UL = """Fransa Paris|France Paris|Almanya Berlin|Germany Berlin|İtalya Roma|Italy Rome|İspanya Madrid|Spain Madrid|Japonya Tokyo|Japan Tokyo|Rusya Moskova|Russia Moscow
Çin Pekin|China Beijing|İngiltere Londra|England London|Yunanistan Atina|Greece Athens|Mısır Kahire|Egypt Cairo|İran Tahran|Iran Tehran|Irak Bağdat|Iraq Baghdad
Suriye Şam|Syria Damascus|Avusturya Viyana|Austria Vienna|Polonya Varşova|Poland Warsaw|Portekiz Lizbon|Portugal Lisbon|Macaristan Budapeşte|Hungary Budapest
Bulgaristan Sofya|Bulgaria Sofia|Romanya Bükreş|Romania Bucharest|Ukrayna Kiev|Ukraine Kyiv|Norveç Oslo|Norway Oslo|İsveç Stockholm|Sweden Stockholm
Finlandiya Helsinki|Finland Helsinki|Danimarka Kopenhag|Denmark Copenhagen|Hollanda Amsterdam|Netherlands Amsterdam|Belçika Brüksel|Belgium Brussels
Küba Havana|Cuba Havana|Kanada Ottawa|Canada Ottawa|Türkiye Ankara|Turkey Ankara|Azerbaycan Bakü|Azerbaijan Baku|Gürcistan Tiflis|Georgia Tbilisi|Hindistan Delhi|India Delhi"""
c = [x.split() for x in UL.replace("\n", "|").split("|")]; TR, EN = c[::2], c[1::2]
ZIT = {"tr": "sıcak soğuk|büyük küçük|uzun kısa|açık kapalı|gece gündüz|iyi kötü|hızlı yavaş|zengin fakir|genç yaşlı|ağır hafif|güzel çirkin|doğru yanlış|erken geç|dolu boş|siyah beyaz|temiz kirli",
       "en": "hot cold|big small|long short|open closed|night day|good bad|fast slow|rich poor|young old|heavy light|beautiful ugly|true false|early late|full empty|black white|clean dirty"}
def sorular():
    S = [("başkent tr", f"Soru: Fransa'nın başkenti neresidir? Cevap: Paris\nSoru: {u} ülkesinin başkenti neresidir? Cevap:", b, [y for _, y in TR]) for u, b in TR[1:]]
    S += [("başkent en", f"Q: What is the capital of France? A: Paris\nQ: What is the capital of {u}? A:", b, [y for _, y in EN]) for u, b in EN[1:]]
    for d, kal in (("tr", "Zıt anlamlısı: {o} - {p}\nZıt anlamlısı: {u} -"), ("en", "Opposite: {o} - {p}\nOpposite: {u} -")):
        z = [x.split() for x in ZIT[d].split("|")]; S += [("zıt " + d, kal.format(o=z[0][0], p=z[0][1], u=u), b, [y for _, y in z]) for u, b in z[1:]]
    say = {"tr": "sıfır bir iki üç dört beş altı yedi sekiz dokuz on".split(), "en": "zero one two three four five six seven eight nine ten".split()}
    for d, k in (("tr", "bir + bir = iki\n{} + {} ="), ("en", "one + one = two\n{} + {} =")):
        S += [("toplama " + d, k.format(say[d][i], say[d][j]), say[d][i + j], say[d]) for i in range(1, 6) for j in range(i, 6) if (i, j) != (1, 1) and i + j <= 10]
    return S
CIFT = {"dil tr": ("{} - dili:", "Fransa Fransızca|Almanya Almanca|İtalya İtalyanca|İspanya İspanyolca|Japonya Japonca|Rusya Rusça|Çin Çince|Yunanistan Yunanca|İran Farsça|Bulgaristan Bulgarca|Portekiz Portekizce|Polonya Lehçe|İsveç İsveççe|Türkiye Türkçe|Mısır Arapça|İngiltere İngilizce"),
 "dil en": ("{} - language:", "France French|Germany German|Italy Italian|Spain Spanish|Japan Japanese|Russia Russian|China Chinese|Greece Greek|Poland Polish|Sweden Swedish|Turkey Turkish|Egypt Arabic|Brazil Portuguese|Mexico Spanish|Austria German|Norway Norwegian|Denmark Danish|Finland Finnish|Hungary Hungarian|Netherlands Dutch"),
 "kıta tr": ("{} - kıtası:", "Fransa Avrupa|Japonya Asya|Mısır Afrika|Almanya Avrupa|Çin Asya|Nijerya Afrika|İtalya Avrupa|Hindistan Asya|Kenya Afrika|İspanya Avrupa|Fas Afrika|Pakistan Asya|Norveç Avrupa|Etiyopya Afrika|Vietnam Asya|Brezilya Amerika|Kanada Amerika|Meksika Amerika"),
 "kıta en": ("{} - continent:", "France Europe|Japan Asia|Egypt Africa|Germany Europe|China Asia|Nigeria Africa|Italy Europe|India Asia|Kenya Africa|Spain Europe|Morocco Africa|Pakistan Asia|Norway Europe|Ethiopia Africa|Vietnam Asia|Thailand Asia|Ghana Africa|Poland Europe"),
 "çeviri tr": ("Türkçe: {} - İngilizce:", "kırmızı red|mavi blue|yeşil green|sarı yellow|siyah black|beyaz white|su water|ev house|kitap book|köpek dog|kedi cat|güneş sun|ay moon|el hand|göz eye|ağaç tree|balık fish|ekmek bread|kapı door|masa table|okul school|deniz sea|yol road|gece night|gün day|anne mother|baba father|kuş bird|at horse|süt milk"),
 "çeviri en": ("English: {} - Turkish:", "red kırmızı|blue mavi|green yeşil|yellow sarı|black siyah|white beyaz|water su|house ev|book kitap|dog köpek|cat kedi|sun güneş|hand el|eye göz|tree ağaç|fish balık|bread ekmek|door kapı|table masa|school okul|sea deniz|road yol|night gece|day gün|mother anne|father baba|bird kuş|horse at|milk süt"),
 "geçmiş en": ("Verb: {} - past:", "go went|see saw|take took|give gave|come came|eat ate|write wrote|run ran|speak spoke|break broke|buy bought|think thought|find found|make made|say said|know knew|begin began|drink drank|fly flew|grow grew|leave left|lose lost|sit sat|win won|teach taught|bring brought|feel felt|hold held|keep kept|meet met"),
 "tür tr": ("{} - türü:", "elma meyve|köpek hayvan|kırmızı renk|muz meyve|kedi hayvan|mavi renk|aslan hayvan|yeşil renk|armut meyve|at hayvan|sarı renk|portakal meyve|kaplan hayvan|mor renk|üzüm meyve|inek hayvan|kiraz meyve|turuncu renk"),
 "tür en": ("{} - type:", "apple fruit|dog animal|red color|banana fruit|cat animal|blue color|lion animal|green color|pear fruit|horse animal|yellow color|orange fruit|tiger animal|purple color|grape fruit|cow animal|cherry fruit|pink color"),
 "sonraki en": ("After {} comes", "Monday Tuesday|Tuesday Wednesday|Wednesday Thursday|Thursday Friday|Friday Saturday|Saturday Sunday|Sunday Monday|January February|February March|March April|April May|May June|June July|July August|August September|September October|October November|November December|December January"),
 "sonraki tr": ("{} gününden sonraki gün:", "Pazartesi Salı|Salı Çarşamba|Çarşamba Perşembe|Perşembe Cuma|Cuma Cumartesi|Cumartesi Pazar|Pazar Pazartesi")}
def yeni_sorular():
    """A second question set never used while choosing settings: in every type the first two pairs are given as examples."""
    S = []
    for ad, (kal, l) in CIFT.items():
        z = [x.split() for x in l.split("|")]; bas = "".join(kal.format(u) + f" {b}\n" for u, b in z[:2]); S += [(ad, bas + kal.format(u), b, list(dict.fromkeys(y for _, y in z))) for u, b in z[2:]]
    say = lambda i, j, op: f"3 + 4 = 7\n9 - 5 = 4\n{i} {op} {j} ="
    S += [("işlem", say(i, j, "+"), str(i + j), [str(k) for k in range(10)]) for i in range(1, 9) for j in range(1, 10 - i) if (i, j) != (3, 4)] + [("işlem", say(i, j, "-"), str(i - j), [str(k) for k in range(10)]) for i in range(2, 10) for j in range(1, i) if (i, j) != (9, 5)]
    return S
def sinav(m, kural=None, hangi=None, S=None, yer=250):
    """hangi: ask only the questions the original knows (the others are not needed for the retention rate). Questions run together as pieces that do not see each other."""
    S = S or sorular(); s, sira, bos = [(q[0], False, False) for q in S], [], m.c["bos_token_id"]
    def kos(sira):
        ids, blok, son = [bos], [-1], []
        for i, t in sira: ids += t; blok += [i] * len(t); son.append(len(ids) - 1)
        for (i, _), z in zip(sira, m.kos(torch.tensor(ids), kapi=kural, blok=torch.tensor(blok), son=son)):
            tur, ist, dog, aday = S[i]; ilk = lambda y: m.kodla((" " if not y.isdigit() else "") + y)[0]; k = ilk(dog); ad = {ilk(y) for y in aday if y.lower() not in ist.split("\n")[-1].lower().split()} | {k}
            s[i] = (tur, max(ad, key=lambda k_: float(z[k_])) == k, int(z.argmax()) == k)
    for i, q in enumerate(S):
        if hangi and not hangi[i]: continue
        t = m.kodla(q[1] + (" " if q[2].isdigit() else ""))
        if sira and sum(len(x[1]) for x in sira) + len(t) > yer: kos(sira); sira = []
        sira.append((i, t))
    if sira: kos(sira)
    return s
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--hazirlik", required=True); ap.add_argument("--is_parcacigi", type=int, default=6)
    ap.add_argument("--deney", nargs="+", default=["1:0:1", "1:0.003:0", "0.8:0:0", "0.8:0.003:1"], help="bütçe (e0.7: ortak etki eşiği, %70 açık):gürültü payı:int8"); ap.add_argument("--yeni", action="store_true"); ap.add_argument("--attention", choices=["agirlik", "darbe"]); a = ap.parse_args(); torch.set_num_threads(a.is_parcacigi)
    m = SNN(a.model)
    if a.yeni: json.dump(sinav(m, S=yeni_sorular()), open(a.hazirlik + ".orijinal_yeni.json", "w", encoding="utf-8")); raise SystemExit("yeni setin orijinal cevapları kaydedildi")
    t = time.time(); yol = a.hazirlik + ".orijinal_cevap.json"      # the answers of the original are computed once
    if os.path.exists(yol): R = json.load(open(yol, encoding="utf-8"))
    else: R = sinav(m); json.dump(R, open(yol, "w", encoding="utf-8"))
    n = len(R); print(f"{n} soru, {time.time() - t:.0f}s | orijinal doğru: aday {sum(x[1] for x in R)}, serbest {sum(x[2] for x in R)}", flush=True)
    m.hazirla(a.hazirlik, adet=3); bitler = [d.split(':')[2] for d in a.deney]; yed = {k: v.clone() for k, v in m.w.items() if ".mlp." in k} if '1' in bitler and '0' in bitler[bitler.index('1'):] else {}; bit = False
    if a.attention: m.etki_esigi(0.8); m.attention_darbeli(darbe=a.attention == 'darbe')
    for d in a.deney:
        b, ro, q = d.replace("e", "-").split(":")
        if (q == "1") != bit:
            if q == "1": m.sekiz_bit()
            else: [m.w[k].copy_(v) for k, v in yed.items()]
            bit = q == "1"
        fl = m.etki_esigi(-float(b)) if float(b) < 0 else [1.0] * m.L if float(b) >= 1 else m.dagit(float(b)); S = sinav(m, m.kural(fl, float(ro)) if float(b) < 1 or float(ro) else None)
        kor = [sum(x[j] and y[j] for x, y in zip(R, S)) / max(1, sum(x[j] for x in R)) for j in (1, 2)]
        dl = {k: [sum(x[1] for x in q_ if x[0].endswith(k)) for q_ in (R, S)] for k in ("tr", "en")}
        print((f"katman açık: {' '.join(f'{100 * q:.0f}' for q in m.acik[fl[0]])}\n" if float(b) < 0 else "") + f"iş %{100 * m.is_(fl):3.0f} {'darbeli ' if float(ro) else 'darbesiz'} {'8 bit' if bit else '32 bit'} | doğru: aday {sum(x[1] for x in S)}, serbest {sum(x[2] for x in S)} | orijinalin bildiğini koruma: aday %{100 * kor[0]:.0f}, serbest %{100 * kor[1]:.0f} | tr {dl['tr'][0]}→{dl['tr'][1]}, en {dl['en'][0]}→{dl['en'][1]}", flush=True)
