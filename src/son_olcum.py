"""Son ölçüm: ayar sabit. Düz 8 bit, darbeli çarpma (hizli.py) ve dalga (dalga2.py) aynı metinlerde; metin başına kayıp ve oynama payı. Sonra 120 soruluk eski set."""
import json, math, sys, time
import numpy as np
from tokenizers import Tokenizer
import hizli; from dalga2 import Dalga2, ESKI
from soru import sorular
C, N, adet, bas, cik = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]; tok = Tokenizer.from_file(C + "/qwen3-0.6b/tokenizer.json"); ids = tok.encode(open(C + "/20231101.tr_train_200000_248.txt", encoding="utf-8").read(), add_special_tokens=False).ids; H = Dalga2(C + "/hizli06", N + 8); H.ayar(""); kod = lambda s: tok.encode(s, add_special_tokens=False).ids
def sec(ad):
    if ad == "dalga": H.sifirla(False)
    else: H.sifirla(ad == "duz")
    if ad == "carpma": hizli.dikkat, hizli.mlp = ESKI; hizli.Hizli.sifirla(H, False)
AD = ("duz", "carpma", "dalga"); K = {a: [] for a in AD}; U = {a: [] for a in AD}; R = dict(N=N, bas=bas, ayar="saat 1024, genlik 1/32, 10 dönme, kapı 1/16, radyo 16 frekans + 2 puan"); t0 = time.time()
for i in range(adet):
    p = ids[(bas + i) * N:(bas + i + 1) * N]; Z = {}
    for a in AD:
        sec(a); k, z = [], []
        for j, x in enumerate(p[:-1]): y = H.adim(x); m = y.max(); k.append(float(m + np.log(np.exp((y - m).astype(np.float64)).sum()) - y[p[j + 1]])); z.append(int(y.argmax()))
        K[a].append(float(np.mean(k))); Z[a] = np.array(z); U[a].append(float((Z[a] == Z["duz"]).mean()))
    if i % 6 == 5 or i == adet - 1: print(f"{i + 1} metin | " + " | ".join(f"{a} kayıp %{100 * (math.exp(f.mean()) - 1):.1f} (±{200 * f.std(ddof=1) / len(f) ** .5:.1f}), en kötü %{100 * (math.exp(f.max()) - 1):.1f}, aynı token %{100 * np.mean(U[a]):.0f}" for a in AD[1:] for f in [np.array(K[a]) - np.array(K["duz"])]) + f" | {time.time() - t0:.0f}s", flush=True)
R["kayip_nat"] = K; R["ayni_token"] = U; S = sorular(); B = json.load(open(C + "/hazirlik06_r64.pt.orijinal_cevap.json", encoding="utf-8")); R["eski_set"] = {}
for a in AD:
    d = []; t = time.time()
    for (tur, q, dog, _), b in zip(S, B):
        if not b[2]: continue
        sec(a); s = kod(q + (" " if dog.isdigit() else "")); c = kod((" " if not dog.isdigit() else "") + dog)[0]
        for j, x in enumerate(s): y = H.adim(x, j == len(s) - 1)
        d.append((tur, int(y.argmax()) == c))
    tr = [x for x in d if x[0].endswith("tr")]; R["eski_set"][a] = dict(bilinen=len(d), korunan=sum(x[1] for x in d), turkce=len(tr), turkce_korunan=sum(x[1] for x in tr)); print(f"eski 120 soru, orijinalin bildiği {len(d)}: {a} {sum(x[1] for x in d)}/{len(d)}, Türkçe {sum(x[1] for x in tr)}/{len(tr)} | {time.time() - t:.0f}s", flush=True)
json.dump(R, open(cik, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
