"""Choosing neurons without text, from the weights only. Test text is used only to measure the result.
sabit : the same list for everyone, by |gate|*|up|*|down| lengths
blok  : neurons with similar gate weights are gathered in K blocks; blocks close to the input open (no copying, side by side)
özet  : the gate matrix is estimated with a rank-r SVD summary; neurons with an open estimated gate are chosen
sınır : all gates are really computed"""
import argparse, math, time
import torch
import torch.nn.functional as F
from bilge_yol import wiki, parcala
from hibrit_snn import Hibrit

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--veri", default="."); ap.add_argument("--test", type=int, default=3)
ap.add_argument("--uzunluk", type=int, default=256); ap.add_argument("--is_parcacigi", type=int, default=6)
ap.add_argument("--oran", default="0.5,0.3"); ap.add_argument("--blok", default="64,256"); ap.add_argument("--ozet", default="64,256"); a = ap.parse_args()
torch.set_num_threads(a.is_parcacigi); m = Hibrit(a.model); Y = a.uzunluk // 2
test = parcala(m, wiki("wikimedia/wikipedia", "20231101.tr", "train", 200000, max(100, a.test * 8), a.veri), a.uzunluk, a.test)
W = [[m.w[f"model.layers.{l}.mlp.{q}_proj.weight"].float() for q in ("gate", "up", "down")] for l in range(m.L)]
boy = [U.norm(dim=1) * D.norm(dim=0) for G, U, D in W]
t = time.time(); blok, ozet = {}, {}
for K in [int(k) for k in a.blok.split(",")]:
    blok[K] = []
    for l, (G, U, D) in enumerate(W):
        z = F.normalize(G, dim=1); g = torch.Generator().manual_seed(0); c = z[torch.randperm(m.M, generator=g)[:K].to(z.device)]
        for _ in range(12): h = F.one_hot((z @ c.T).argmax(1), K).float(); c = F.normalize(h.T @ z, dim=1)
        ait = (z @ c.T).argmax(1); h = F.one_hot(ait, K).float(); say = h.sum(0).clamp(min=1)
        blok[K].append((ait, (h.T @ (G * boy[l][:, None])) / say[:, None], h.sum(0)))    # block centre, weighted by impact
for l, (G, U, D) in enumerate(W):
    u, s, v = torch.linalg.svd(G, full_matrices=False)
    for r in [int(r) for r in a.ozet.split(",")]: ozet.setdefault(r, []).append((u[:, :r] * s[:r], v[:r]))
print(f"hazırlık {time.time() - t:.0f}s, metin kullanılmadı", flush=True)

def ustler(o, f): return torch.zeros_like(o, dtype=torch.bool).scatter_(-1, o.topk(int(f * m.M), -1).indices, True)
def blok_sec(l, x, K, f):
    ait, c, n = blok[K][l]; sira = (x @ c.T).argsort(1, descending=True)
    ac = n[sira].cumsum(1) <= f * m.M; ac = torch.zeros_like(ac).scatter_(1, sira, ac); return ac[:, ait]
ref = [m.kos(p) for p in test]; pay = []
def olc(sec=None):
    k = u = 0; pay.clear()
    def kapi(l, x, g, uu, y):
        q = sec(l, x.float(), g.float()).clone(); q[:Y] = True; pay.append(q[Y:].float().mean().item()); return y * q
    for p, r in zip(test, ref):
        z = m.kos(p, kapi=kapi if sec else None); k += F.cross_entropy(z[Y:-1], p[Y + 1:].to(z.device)).item() / len(test)
        u += (z[Y:].argmax(-1) == r[Y:].argmax(-1)).float().mean().item() / len(test)
    return f"ppl {math.exp(k):7.1f} uyum %{100 * u:.0f}" + (f" (gerçek açık %{100 * sum(pay) / len(pay):.0f})" if pay else "")
print("hepsi açık        |", olc(), flush=True)
for f in [float(o) for o in a.oran.split(",")]:
    p = f"açık %{100 * f:.0f} "
    print(p, "sabit     |", olc(lambda l, x, g: ustler((W[l][0].norm(dim=1) * boy[l])[None], f).expand(len(x), -1)), flush=True)
    for K in blok: print(p, f"{K:3d} blok  |", olc(lambda l, x, g: blok_sec(l, x, K, f)), flush=True)
    for r in ozet: print(p, f"özet {r:3d}  |", olc(lambda l, x, g: ustler(F.silu((x @ ozet[r][l][1].T) @ ozet[r][l][0].T).abs() * boy[l], f)), flush=True)
    print(p, "sınır     |", olc(lambda l, x, g: ustler(g.abs() * boy[l], f)), flush=True)
