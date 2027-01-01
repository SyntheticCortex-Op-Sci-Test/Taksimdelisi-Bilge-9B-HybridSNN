"""Modeli bir kez yükleyip bellekte tutan işçi: klasöre bırakılan küçük deneme dosyalarını sırayla çalıştırır. Diskten tekrar tekrar okumayı önler.
Orijinalin tahminleri (metinler ve sorular) 8 bite inmeden önce bir kez hesaplanıp saklanır."""
import contextlib, glob, importlib, math, os, sys, time, traceback, torch
import torch.nn.functional as F
import tamsnn, dongu
from bilge_yol import wiki, parcala
from soru import sinav, yeni_sorular
torch.set_grad_enabled(False); torch.set_num_threads(4); C, IS = sys.argv[1], sys.argv[2]; t0 = time.time()
m = dongu.Dongu(C + "/qwen3-0.6b"); m.kpencere = None; T = parcala(m, wiki("wikimedia/wikipedia", "20231101.tr", "train", 200000, 248, C), 256, 30); S = yeni_sorular(); y = C + "/orijinal_tam06.pt"
if os.path.exists(y): ORJ = torch.load(y, weights_only=True)
else:
    ORJ = dict(k=[], z=[])
    for p in T: q = m.kos(p)[1:]; ORJ["k"].append(F.cross_entropy(q[:-1], p[2:]).item()); ORJ["z"].append(q.argmax(-1))
    ORJ["bil"] = [bool(x[2]) for x in sinav(m, S=S)]; torch.save(ORJ, y)
m.kur(C + "/hazirlik06_r64.pt"); m.snn = True; print(f"hazır {time.time() - t0:.0f}s, orijinal {sum(ORJ['bil'])}/{len(S)} soru biliyor", flush=True)
def olc(ayar, metinler, soru_adim=0, ad=None):
    """ayar metni ile kalite: kayıp, aynı token, bilinen cevap, işlem sayısı"""
    t = time.time(); m.ayarla(tamsnn.oku_ayar(ayar)); m.say_ = {}; tamsnn.SAY[0] = True; k, u = [], 0
    for i in metinler: q = m.kos(T[i]); k.append(F.cross_entropy(q[:-1], T[i][2:]).item() - ORJ["k"][i]); u += (q.argmax(-1) == ORJ["z"][i]).float().mean().item() / len(metinler)
    o = m.dokum(); m.say_ = None; tamsnn.SAY[0] = False; f = torch.tensor(k); r = dict(kayip=100 * (math.exp(f.mean()) - 1), hata=200 * f.std().item() / len(f) ** .5 if len(f) > 1 else 0, uyum=100 * u, sayim=o, farklar=k); s = ""
    if soru_adim: b, q = ORJ["bil"][::soru_adim], S[::soru_adim]; r["bilinen"] = sum(b); r["koruma"] = 100 * sum(x[2] for x, d in zip(sinav(m, S=q, hangi=b), b) if d) / sum(b); s = f" | bilinen cevap %{r['koruma']:.1f} ({sum(b)} soru)"
    print(f"{ad or ayar} | kayıp %{r['kayip']:.1f} (±{r['hata']:.1f}) | aynı token %{r['uyum']:.0f}{s} | toplama/çarpma {o['katman'] / o['carpma_katman']:.2f}, çıktı {o['cikti'] / o['carpma_cikti']:.2f} | {time.time() - t:.0f}s", flush=True); return r
son = time.time(); HZ = [None]
while time.time() - son < 5400:                                                  # 90 dakika iş gelmezse kapanır
    for f in sorted(glob.glob(IS + "/*.py")):
        c = f[:-3] + ".cikti"; kod = open(f, encoding="utf-8").read(); os.rename(f, f[:-3] + ".bitti")
        with open(c + "_", "w", encoding="utf-8") as g, contextlib.redirect_stdout(g):
            try: importlib.reload(tamsnn); importlib.reload(dongu); m.__class__ = dongu.Dongu; exec(kod, dict(globals()))
            except SystemExit: pass
            except Exception: traceback.print_exc(file=g)
        os.rename(c + "_", c); son = time.time()
    time.sleep(0.3)
