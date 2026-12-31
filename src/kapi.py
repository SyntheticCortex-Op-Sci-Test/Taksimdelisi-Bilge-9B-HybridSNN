"""Skipping neurons by looking at the gate: the gate is computed first; no up/down work is done for neurons whose gate is closed.
Score = |SiLU(gate)| * typical |up| * |down column|. The layer threshold is chosen to leave the wanted share open on calibration text."""
import argparse, math, time
import torch
import torch.nn.functional as F
from bilge_yol import wiki, parcala
from hibrit_snn import Hibrit

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--veri", default="."); ap.add_argument("--kal", type=int, default=8)
ap.add_argument("--test", type=int, default=2); ap.add_argument("--uzunluk", type=int, default=256); ap.add_argument("--is_parcacigi", type=int, default=4)
ap.add_argument("--oran", default="0.7,0.5,0.3,0.2,0.1"); a = ap.parse_args()
torch.set_num_threads(a.is_parcacigi)
m = Hibrit(a.model)
al = lambda b, r, n: parcala(m, wiki("wikimedia/wikipedia", "20231101.tr", "train", b, max(r, n * 8), a.veri), a.uzunluk, n)
kal, test = al(1000, 200, a.kal), al(200000, 100, a.test)
m.kalibre(kal)

up = [0.0] * m.L; oranlar = [float(o) for o in a.oran.split(",")]
def topla(l, x, g, u, y): up[l] = up[l] + u[1:].float().abs().mean(0) / len(kal); return y
for p in kal: m.kos(p, kapi=topla)
c = [u * m.w[f"model.layers.{l}.mlp.down_proj.weight"].float().norm(dim=0) for l, u in enumerate(up)]
puan = [[] for _ in range(m.L)]
def topla2(l, x, g, u, y): puan[l].append((g[1::8].float().abs() * c[l]).flatten()); return y
for p in kal: m.kos(p, kapi=topla2)
puan = [torch.cat(q).sort(descending=True).values for q in puan]
esik = {o: [q[int(o * len(q)) - 1] for q in puan] for o in oranlar}

ref = [m.kos(p) for p in test]; acik = []
def olc(**kw):
    k = u = 0
    for p, r in zip(test, ref):
        z = m.kos(p, **kw); k += F.cross_entropy(z[1:-1], p[2:].to(z.device)).item() / len(test)
        u += (z[1:].argmax(-1) == r[1:].argmax(-1)).float().mean().item() / len(test)
    return f"ppl {math.exp(k):7.1f} uyum %{100 * u:.0f}"
def sec(o, rast=False):
    g0 = torch.Generator().manual_seed(0)
    def f(l, x, g, u, y):
        q = (torch.rand(y.shape, generator=g0).to(y.device) < o) if rast else g.float().abs() * c[l] >= esik[o][l]
        q[0] = True; acik.append(q[1:].float().mean().item()); return y * q
    return f
snn = dict(mod="snn", siz="yakin", alt=0.99, atis=0.5, hizli=True)
print(f"transformer, hepsi açık   | {olc()}\nhibrit SNN, hepsi açık     | {olc(**snn)}", flush=True)
for o in oranlar:
    acik.clear(); s = olc(kapi=sec(o)); gercek = sum(acik) / len(acik)
    print(f"açık nöron %{100 * gercek:4.0f} | transformer {s} | hibrit SNN {olc(kapi=sec(o), **snn)}", flush=True)
print(f"kontrol: rastgele %50 açık | transformer {olc(kapi=sec(0.5, True))}", flush=True)

# --- real time: token by token as in sentence generation, MLP only
if True:
    giris = [None] * m.L
    def al_x(l, x, g, u, y): giris[l] = x[100:116].clone(); return y
    m.kos(test[0], kapi=al_x)
    W = [(m.w[f"model.layers.{l}.mlp.gate_proj.weight"], m.w[f"model.layers.{l}.mlp.up_proj.weight"],
          m.w[f"model.layers.{l}.mlp.down_proj.weight"], m.w[f"model.layers.{l}.mlp.down_proj.weight"].T.contiguous()) for l in range(m.L)]
    def tam(l, x): G, U, D, _ = W[l]; return D @ (F.silu(G @ x) * (U @ x))
    def atla(l, x, e):
        G, U, _, DT = W[l]; g = F.silu(G @ x); i = (g.abs() * c[l] >= e[l]).nonzero()[:, 0]
        return (g[i] * (U.index_select(0, i) @ x)) @ DT.index_select(0, i)
    def sure(f):
        en = []
        for _ in range(4):
            t = time.perf_counter()
            for l in range(m.L):
                for x in giris[l]: f(l, x)
            for g_ in range(torch.cuda.device_count()): torch.cuda.synchronize(g_)
            en.append(1000 * (time.perf_counter() - t) / 16)
        return min(en)
    t0 = sure(tam); print(f"MLP süresi/token: tam {t0:.1f} ms")
    for o in oranlar:
        fark = max((tam(l, giris[l][0]) - atla(l, giris[l][0], [0.0] * m.L)).abs().max().item() for l in (0, m.L - 1))
        t1 = sure(lambda l, x: atla(l, x, esik[o])); print(f"  açık %{100 * o:3.0f}: {t1:.1f} ms ({t0 / t1:.2f}x hız), atlamasız kontrol farkı {fark:.0e}", flush=True)
