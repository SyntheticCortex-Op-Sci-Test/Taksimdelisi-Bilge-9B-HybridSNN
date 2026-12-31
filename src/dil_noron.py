"""Finds neurons that work a lot on Turkish and little on English, closes them and measures the effect on unseen text. No training.
  python dil_noron.py --model FOLDER --veri FOLDER
Controls: English neurons, generally important neurons, the same number of random neurons per layer; plus a German test."""
import argparse, json, math, os, time
import torch
import torch.nn.functional as F
from bilge_yol import Qwen3, wiki, parcala

ISTEM = {"tr": ["Türkiye'nin başkenti", "Bugün hava çok güzel, bu yüzden", "İnsan kalbinin görevi"],
         "en": ["The capital of Turkey is", "The weather is very nice today, so", "The function of the human heart is"]}

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--veri", default=".")
ap.add_argument("--kal", type=int, default=60); ap.add_argument("--test", type=int, default=20)
ap.add_argument("--uzunluk", type=int, default=256); ap.add_argument("--oran", default="0.5,1,3")
ap.add_argument("--uret", type=int, default=25)
a = ap.parse_args()
t0 = time.time(); m = Qwen3(a.model); print(f"{m.L} katman x {m.M} nöron, yükleme {time.time() - t0:.0f}s", flush=True)
al = lambda d, bas, n: parcala(m, wiki("wikimedia/wikipedia", f"20231101.{d}", "train", bas, max(100, n * 8), a.veri), a.uzunluk, n)
kal = {d: al(d, 1000, a.kal) for d in ("tr", "en")}
test = {d: al(d, 200000, a.test) for d in ("tr", "en", "de")}

# importance = mean |activation| x length of the output weight, summing to 1 inside a layer
boy = [m.w[f"model.layers.{l}.mlp.down_proj.weight"].float().norm(dim=0) for l in range(m.L)]
onem = {}
for d in kal:
    top = [torch.zeros(m.M, device=c) for c in m.cih]
    def kaydet(l, x): top[l] += x[1:].float().abs().sum(0); return x
    for p in kal[d]: m.calistir(p, kaydet)
    onem[d] = torch.stack([(t * b / (t * b).sum()).cpu() for t, b in zip(top, boy)])
fark = onem["tr"] - onem["en"]
puan = {"türkçe": fark, "ingilizce": -fark, "genel": onem["tr"] + onem["en"]}
g = torch.Generator().manual_seed(0)

def maske(ad, k):
    if ad != "rastgele":
        return torch.zeros(m.L * m.M, dtype=torch.bool).index_fill_(0, puan[ad].flatten().topk(k).indices, True).view(m.L, m.M)
    say = maske("türkçe", k).sum(1)
    q = torch.zeros(m.L, m.M, dtype=torch.bool)
    for l in range(m.L): q[l, torch.randperm(m.M, generator=g)[:say[l]]] = True
    return q

def kapat(q):
    if q is None: return lambda l, x: x
    q = [r.to(c) for r, c in zip(q, m.cih)]
    def f(l, x): y = x.masked_fill(q[l], 0); y[0] = x[0]; return y
    return f

def ppl(d, q):
    f, k = kapat(q), 0.0
    for p in test[d]:
        z = m.calistir(p, f); k += F.cross_entropy(z[1:-1], p[2:].to(z.device)).item() / len(test[d])
    return math.exp(k)

taban = {d: ppl(d, None) for d in test}
print("taban ppl  " + "  ".join(f"{d} {v:.1f}" for d, v in taban.items()), flush=True)
sonuc = {"taban": taban}; oranlar = [float(o) for o in a.oran.split(",")]
for o in oranlar:
    k = int(m.L * m.M * o / 100)
    for ad in ("türkçe", "ingilizce", "genel", "rastgele"):
        s = {d: ppl(d, maske(ad, k)) for d in test}; sonuc[f"{o}|{ad}"] = s
        print(f"kapatılan %{o:<4g}{ad:10s}| " + " | ".join(f"{d} ppl {v:9.1f} (x{v / taban[d]:.2f})" for d, v in s.items()), flush=True)
json.dump(sonuc, open(os.path.join(a.veri, "sonuc_" + os.path.basename(os.path.normpath(a.model)) + ".json"), "w", encoding="utf-8"), ensure_ascii=False)

if a.uret:
    b = m.c["bos_token_id"]
    for o in oranlar[1:] or oranlar:
        k = int(m.L * m.M * o / 100)
        for ad, q in (("hiçbiri", None), ("türkçe", maske("türkçe", k)), ("ingilizce", maske("ingilizce", k))):
            print(f"\n== kapatılan %{o:g}: {ad}")
            for d in ISTEM:
                for s in ISTEM[d]:
                    ids = torch.tensor([b] + m.kodla(s)); f = kapat(q)
                    for _ in range(a.uret): ids = torch.cat([ids, m.calistir(ids, f)[-1].argmax().cpu()[None]])
                    print(f"  [{d}] {m.tok.decode(ids[1:].tolist())!r}", flush=True)
