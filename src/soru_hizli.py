"""Bilinen cevap testi, hızlı ve az bellekli motorla (hizli.py). Aynı türdeki soruların ortak başı bir kez okunur.
python soru_hizli.py KLASOR tr|en|hepsi  ayar1 ayar2 ...    ayar: duz | snn | ad=değer,...  (r rq p1 p2 pen rk rs çalışma ayarları; giris mlp cikis kapi kat: darbe adımını böl; esik=0: hepsi açık, dinlenme akımı yok)"""
import sys, time, copy, math
import numpy as np, torch
from tokenizers import Tokenizer
import hizli
from soru import yeni_sorular
C, dil = sys.argv[1], sys.argv[2]; tok = Tokenizer.from_file(C + "/qwen3-0.6b/tokenizer.json"); kod = lambda s: tok.encode(s, add_special_tokens=False).ids; import os
if os.environ.get("DALGA3"): import dalga3; H = dalga3.Dalga3(C + "/hizli06"); H.ayar3(os.environ["DALGA3"])
elif os.environ.get("DALGA"): import dalga2; H = dalga2.Dalga2(C + "/hizli06"); H.ayar(os.environ["DALGA"])
else: H = hizli.Hizli(C + "/hizli06")
S = yeni_sorular(); BIL = torch.load(C + "/orijinal_tam06.pt", weights_only=True)["bil"]
is_tr = lambda ad: ad.endswith(" tr"); tum = dil.endswith("+"); dil = dil.rstrip("+"); sec = [i for i, s in enumerate(S) if (BIL[i] or tum) and (dil == "hepsi" or is_tr(s[0]) == (dil == "tr") and s[0] != "işlem")]; K0, A0 = [dict(k) for k in H.K], dict(H.A)
def ayarla(s):
    H.A, H.K = dict(A0), [dict(k) for k in K0]
    if s in ("duz", "snn"): return
    for x in s.split(","):
        a, v = x.split("="); v = float(v)
        if a in H.A and a not in ("esik",): H.A[a] = int(v) if v == int(v) and a != "pen" else v; continue
        for k in H.K:
            if a in ("giris", "hepsi"): k["gas"], k["sa"] = k["gas"] * np.float32(v), k["sa"] / np.float32(v)
            if a in ("mlp", "hepsi"): k["gms"], k["sm"] = k["gms"] * np.float32(v), k["sm"] / np.float32(v)
            if a in ("cikis", "hepsi"): k["ady"] = k["ady"] / np.float32(v)
            if a in ("kapi", "hepsi"): k["adk"] = k["adk"] / np.float32(v)
            if a in ("dikkat", "hepsi"): k["vo"] = k["vo"] / np.float32(v)
            if a == "esik" and v == 0: k["es"], k["o2"], k["k0"] = 0.0, np.zeros_like(k["o2"]), k["k0"]; k["sc"] = np.full_like(k["sc"], 1e9)
        if a == "rk": r = int(v); H.tab = np.array([round(r * math.log2(1 + 2 ** (-t / r))) for t in range(40 * r)])
    r = H.A["rk"]; H.tab = np.array([round(r * math.log2(1 + 2 ** (-t / r))) for t in range(40 * r)])
def kos(duz):
    R, bas = {}, None
    for i in sec:
        ad, q, d, _ = S[i]; t = kod(q + (" " if d.isdigit() else "")); c = kod((" " if not d.isdigit() else "") + d)[0]; ortak = 0
        if bas is not None:
            while ortak < min(len(bas), len(t) - 1) and bas[ortak] == t[ortak]: ortak += 1
        if bas is None: H.sifirla(duz)
        H.t = 1 + ortak                                                          # ortak baş bellekte duruyor, yalnızca devamı okunur
        for j, x in enumerate(t[ortak:]): z = H.adim(x, ortak + j == len(t) - 1)
        bas = t; z = z.astype(np.float64); y = np.delete(z, c); R[i] = (int(z.argmax()) == c, float(z[c] - y.max()), int(z.argmax()))
    return R
D = {}
for s in sys.argv[3:]:
    ayarla(s); t = time.time(); R = D[s] = kos(s == "duz"); g = lambda f: (sum(R[i][0] for i in sec if f(S[i][0])), sum(1 for i in sec if f(S[i][0]))); a, b = g(is_tr), g(lambda x: not is_tr(x)); y = f"{s:34s} | " + (f"Türkçe {a[0]}/{a[1]} (%{100 * a[0] / a[1]:.1f}) " if a[1] else "") + (f"| İngilizce ve işlem {b[0]}/{b[1]} (%{100 * b[0] / b[1]:.1f}) " if b[1] else "") + f"| {time.time() - t:.0f}s"; o = "" if "duz" not in D or s == "duz" else f" | öndelikteki oynama (düz 8 bite göre, puan) {np.sqrt(np.mean([(R[i][1] - D['duz'][i][1]) ** 2 for i in sec])):.2f}, ortalama kayma {np.mean([R[i][1] - D['duz'][i][1] for i in sec]):+.2f}"; k = f" | orijinalin bildiklerinden {sum(R[i][0] for i in sec if BIL[i])}/{sum(BIL[i] for i in sec)}, bilmediklerinden {sum(R[i][0] for i in sec if not BIL[i])}/{sum(not BIL[i] for i in sec)}" if tum else ""; print(y + k + o, flush=True)
if "duz" in D and "snn" in D:
    n = lambda f: np.median([D["duz"][i][1] for i in sec if f(S[i][0])]) if any(f(S[i][0]) for i in sec) else 0; print(f"düz 8 bitte doğru cevabın öndeliği (ortanca puan farkı): Türkçe {n(is_tr):.2f}, diğerleri {n(lambda x: not is_tr(x)):.2f}")
    for i in sec:
        if not D["snn"][i][0]: print(f"  kaçan [{S[i][0]}] {S[i][1].splitlines()[-1]!r} doğru {S[i][2]!r}, SNN {tok.decode([D['snn'][i][2]])!r} | öndelik düz {D['duz'][i][1]:+.2f}, SNN {D['snn'][i][1]:+.2f}")
