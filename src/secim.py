"""Son kelimenin seçimi: rastgelelik halka kuralıyla geri geliyor mu? Fikir: Baran Akyol (halka, takım, odak geçişi); gürültü eklemek ve "öndekine oranla sınır" (min-p) bilinen yöntemler.
Softmax yok. Kelime nöronlarının yükü z. Öndekine yakınlık p = 2^(-(öndeki - z) / ln2): geç kalma süresi.
  en        en güçlü nöron (hep aynı cevap)
  gurultu   her nöronun yüküne gürültü eklenir, en güçlü kazanır (Gumbel gürültüsüyle klasik örneklemenin birebir aynısı)
  halka     1. halka p >= a, 2. halka b <= p < a.  2. halka sayıca, toplamca ve kendi içinde yakınlıkça üstünse odak ona geçer. Kazanan halkanın içinde gürültüyle seçilir
  rhalka    denetim: iç yakınlık rastgele kelimelerden
Ölçü: çeşitlilik (aynı istemden çıkan metinler ne kadar farklı), tutarlılık (düz 8 bit modelin metne verdiği perplexity; düşük = beklenir metin), tekrar oranı"""
import sys, time, math
import numpy as np
from tokenizers import Tokenizer
import hizli
C = sys.argv[1]; tok = Tokenizer.from_file(C + "/qwen3-0.6b/tokenizer.json"); H = hizli.Hizli(C + "/hizli06", 256); kod = lambda s: tok.encode(s, add_special_tokens=False).ids; E, Es = H.E; G = np.random.default_rng(0); L2 = math.log(2); gecis = [0, 0]
def yon(ids): v = (E[ids].reshape(len(ids), -1, 64) * Es[ids][..., None]).reshape(len(ids), -1); return v / np.linalg.norm(v, axis=1, keepdims=True)
def halka(a, b, rast=False):
    def sec(z):
        o = z.max(); r1, r2 = np.where(z >= o + math.log(a))[0], np.where((z < o + math.log(a)) & (z >= o + math.log(b)))[0]; gecis[1] += 1; p = lambda r: np.exp(z[r] - o)
        if len(r2) > len(r1) and p(r2).sum() > p(r1).sum():
            ic = lambda r: (lambda v: (v @ v.T).mean())(yon(G.integers(0, 150000, len(r)) if rast else r)) if len(r) > 1 else 0.0
            if ic(r2) > (ic(r1) if len(r1) > 1 else 0.3): r1 = r2; gecis[0] += 1
        return int(r1[np.argmax(z[r1] + G.gumbel(size=len(r1)))])
    return sec
gur = lambda z: int(np.argmax(z + G.gumbel(size=z.size)))
def esik(b):                                                                     # yalnızca öndekine yakın olanlar, halka kuralı olmadan
    def sec(z): r = np.where(z >= z.max() + math.log(b))[0]; return int(r[np.argmax(z[r] + G.gumbel(size=len(r)))])
    return sec
I = ["Türkiye'nin en güzel şehri", "Bir zamanlar küçük bir köyde", "The best way to learn a new language is", "Yapay zekâ gelecekte"]; Y = [("en", None), ("gurultu", gur), ("yakin 0,1", esik(.1)), ("halka 0,85/0,75", halka(.85, .75)), ("halka 0,5/0,1", halka(.5, .1)), ("halka 0,3/0,05", halka(.3, .05)), ("rhalka 0,3/0,05", halka(.3, .05, True))]
def beklenirlik(ist, y):                                                         # düz 8 bit model bu metni ne kadar beklenir buluyor
    H.sifirla(True); k = []; z = None
    for i, x in enumerate(ist + y):
        if i >= len(ist): d = z.astype(np.float64); k.append(float(d.max() + np.log(np.exp(d - d.max()).sum()) - d[x]))
        z = H.adim(x, i >= len(ist) - 1)
    return float(np.mean(k))
for ad, s in Y:
    t = time.time(); gecis[:] = [0, 0]; fark, bek, tek, orn = [], [], [], []
    for i in I:
        ist = kod(i); M = [H.yaz(ist, 24, False, s)[0] for _ in range(1 if ad == "en" else 3)]; orn.append(M); bek += [beklenirlik(ist, y) for y in M[:2]]; tek += [1 - len(set(zip(y, y[1:]))) / (len(y) - 1) for y in M]
        fark += [1 - len(set(a) & set(b)) / len(set(a) | set(b)) for j, a in enumerate(M) for b in M[j + 1:]]
    print(f"{ad:16s} | çeşitlilik %{100 * np.mean(fark) if fark else 0:3.0f} | beklenirlik (perplexity) {math.exp(np.mean(bek)):6.1f} | tekrar %{100 * np.mean(tek):3.0f}" + (f" | odak geçişi %{100 * gecis[0] / gecis[1]:.0f}" if gecis[1] else "") + f" | {time.time() - t:.0f}s", flush=True)
    for M in (orn[0], orn[1]): print("      ", " // ".join(repr(tok.decode(y)) for y in M[:2])[:260], flush=True)
