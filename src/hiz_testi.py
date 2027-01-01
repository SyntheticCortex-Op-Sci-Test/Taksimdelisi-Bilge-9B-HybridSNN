"""Tam SNN'in hızlı hâli: doğruluk (tamsnn.py ile aynı mı) ve süre (aynı çekirdeklerle düz 8 bit transformer'a karşı), kelime kelime üretim."""
import sys, time; t0 = time.time()
import numpy as np, torch
from tokenizers import Tokenizer
import hizli
C = sys.argv[1]; print(f"kütüphaneler {time.time() - t0:.0f}s", flush=True); t = time.time(); H = hizli.Hizli(C + "/hizli06"); tok = Tokenizer.from_file(C + "/qwen3-0.6b/tokenizer.json"); O = torch.load(C + "/hizli06_ornek.pt", weights_only=True); p = O["p"].tolist(); print(f"paket açıldı {time.time() - t:.0f}s", flush=True)
for duz in (True, False):
    t = time.time(); H.sifirla(duz); H.adim(5); print(f"derleme {time.time() - t:.0f}s", flush=True); H.sifirla(duz); Z = torch.stack([torch.from_numpy(H.adim(k)) for k in p[1:]]); r = O["duz" if duz else "snn"].float(); q = r.log_softmax(-1); ce = lambda z: float(torch.nn.functional.cross_entropy(z[:-1], O["p"][2:]))
    print(f"{'düz 8 bit' if duz else 'TAM SNN':10s} doğruluk: metin hâli kayıp {ce(r):.3f}, kelime kelime {ce(Z):.3f} | aynı token %{100 * float((Z.argmax(-1) == r.argmax(-1)).float().mean()):.0f} | KL {float((q.exp() * (q - Z.log_softmax(-1))).sum(-1).mean()):.1e}", flush=True)
I = ["Türkiye'nin en kalabalık şehri", "The capital of Turkey is", "Bugün hava çok güzel, bu yüzden"]; S = {True: [], False: []}
for tur in range(2):                                                             # sırayla ölç: bilgisayarın anlık yükü ikisine de eşit düşsün
    for s in I:
        for duz in (True, False):
            y, ms = H.yaz(tok.encode(s, add_special_tokens=False).ids, 24, duz); S[duz].append(ms)
            if tur == 0: print(f"  {'düz 8 bit' if duz else 'TAM SNN':10s} {s!r} -> {tok.decode(y)!r}", flush=True)
a, b = np.median(S[True]), np.median(S[False]); print(f"SÜRE, token başına (ortanca, {len(S[True])} ölçüm): düz 8 bit {a:.1f} ms | tam SNN {b:.1f} ms | oran {b / a:.2f}")
