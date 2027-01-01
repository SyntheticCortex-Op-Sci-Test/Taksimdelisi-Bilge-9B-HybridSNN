"""Uzun metin (2.048 token), kelime kelime ve konuşma belleğiyle: tam SNN ile düz 8 bit. Yalnızca ikinci yarı puanlanır."""
import sys, time, math, json
import numpy as np
from tokenizers import Tokenizer
import hizli
C, N, adet, bas = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); tok = Tokenizer.from_file(C + "/qwen3-0.6b/tokenizer.json"); ids = tok.encode(open(C + "/20231101.tr_train_200000_248.txt", encoding="utf-8").read(), add_special_tokens=False).ids; 
import os
if os.environ.get("DALGA"): import dalga2; H = dalga2.Dalga2(C + "/hizli06", N + 8); H.ayar(os.environ["DALGA"])
else: H = hizli.Hizli(C + "/hizli06", N + 8)
DUZ = {int(k): float(v) for k, v in (x.split(":") for x in os.environ.get("DUZ", "").split(",") if x)}; R = []; print(f"{len(ids)} token metin var", flush=True)
def oku(p, duz):
    H.sifirla(duz); k, z, t = [], [], time.time()
    for i, x in enumerate(p[:-1]):
        y = H.adim(x, i >= N // 2)
        if y is not None: y = y.astype(np.float64); m = y.max(); k.append(float(m + np.log(np.exp(y - m).sum()) - y[p[i + 1]])); z.append(int(y.argmax()))
    return np.array(k), np.array(z), 1000 * (time.time() - t) / len(p)
for i in range(bas, bas + adet):
    p = ids[i * N:(i + 1) * N]; b, zb, tb = oku(p, False); a, za, ta = (np.full(1, math.log(DUZ[i + 1])), zb * 0 - 1, 0) if i + 1 in DUZ else oku(p, True); R.append(float(b.mean() - a.mean())); print(f"metin {i + 1}: düz 8 bit perplexity {math.exp(a.mean()):.2f}, tam SNN {math.exp(b.mean()):.2f} | kayıp %{100 * (math.exp(R[-1]) - 1):.1f} | aynı token %{100 * (za == zb).mean():.0f} | ms/token {ta:.0f} / {tb:.0f}" + (" | " + H.rapor() if hasattr(H, "rapor") else ""), flush=True)
f = np.array(R); print(f"ORTALAMA kayıp %{100 * (math.exp(f.mean()) - 1):.1f} (±{200 * f.std(ddof=1) / len(f) ** .5:.1f})" if len(f) > 1 else "")
