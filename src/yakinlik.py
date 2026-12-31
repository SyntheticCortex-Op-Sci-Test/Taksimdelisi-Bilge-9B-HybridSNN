"""Choosing neurons without computing the gates: the ready neuron list of the region closest to the input opens.
bölge : the activation space is split into C regions (cosine k-means); the list of each region is extracted beforehand.
istem : the list is extracted once from the first half of the text and stays fixed in the second half (topic path).
C=1 means the same list for everyone (control). Measurements use only the second half of the text."""
import argparse, math, time
import torch
import torch.nn.functional as F
from bilge_yol import wiki, parcala
from hibrit_snn import Hibrit

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--veri", default="."); ap.add_argument("--kal", type=int, default=20)
ap.add_argument("--test", type=int, default=3); ap.add_argument("--uzunluk", type=int, default=256); ap.add_argument("--is_parcacigi", type=int, default=6)
ap.add_argument("--bolge", default="1,16,64"); ap.add_argument("--oran", default="0.5,0.3"); a = ap.parse_args()
torch.set_num_threads(a.is_parcacigi); m = Hibrit(a.model)
al = lambda b, r, n: parcala(m, wiki("wikimedia/wikipedia", "20231101.tr", "train", b, max(r, n * 8), a.veri), a.uzunluk, n)
kal, test = al(1000, 200, a.kal), al(200000, 100, a.test); Y = a.uzunluk // 2

# --- concept proximity: cosine of mean middle-layer states with the overall mean removed
orta = m.L // 2; tut = {}
def yaz(l, x, g, u, y):
    if l == orta: tut["x"] = x[1:].float().mean(0)
    return y
def nokta(s): m.kos(torch.tensor([m.c["bos_token_id"]] + m.kodla(s)), kapi=yaz); return tut["x"]
kav = ["Osmanlı Devleti 1299 yılında kuruldu.", "Tarih, geçmişteki olayları inceler.", "Fatih Sultan Mehmet İstanbul'u fethetti.",
       "Futbol maçı berabere bitti.", "Çorbaya biraz tuz ekleyin."]
n = torch.stack([nokta(s) for s in kav]); n = F.normalize(n - n.mean(0), dim=-1)
print(f"'{kav[0]}' cümlesine yakınlık (katman {orta}):"); [print(f"   {float(n[0] @ n[i]):+.2f}  {kav[i]}") for i in range(1, len(kav))]

# --- regions
X, A = [[] for _ in range(m.L)], [[] for _ in range(m.L)]
def topla(l, x, g, u, y): X[l].append(x[1:].float()); A[l].append(y[1:].float().abs().half()); return y
for p in kal: m.kos(p, kapi=topla)
X, A = [torch.cat(x) for x in X], [torch.cat(x) for x in A]
boy = [m.w[f"model.layers.{l}.mlp.down_proj.weight"].float().norm(dim=0) for l in range(m.L)]
ort = [x.mean(0) for x in X]
def bolgele(C):
    mer, onem = [], []
    for l in range(m.L):
        z = F.normalize(X[l] - ort[l], dim=-1); g = torch.Generator().manual_seed(0)
        c = z[torch.randperm(len(z), generator=g)[:C].to(z.device)]
        for _ in range(8 if C > 1 else 1):
            h = F.one_hot((z @ c.T).argmax(1), C).float(); c = F.normalize(h.T @ z, dim=-1)
        h = F.one_hot((z @ c.T).argmax(1), C).float()
        gen = A[l].float().mean(0); top = h.T @ A[l].float()
        mer.append(c); onem.append((top + 8 * gen) / (h.sum(0)[:, None] + 8) * boy[l])   # pull a region with few samples towards the overall mean
    return mer, onem
def ustler(o, f): return torch.zeros_like(o, dtype=torch.bool).scatter_(-1, o.topk(int(f * m.M), -1).indices, True)

ref = [m.kos(p) for p in test]
def olc(kapi, **kw):
    k = u = 0
    for p, r in zip(test, ref):
        z = m.kos(p, kapi=kapi, **kw); k += F.cross_entropy(z[Y:-1], p[Y + 1:].to(z.device)).item() / len(test)
        u += (z[Y:].argmax(-1) == r[Y:].argmax(-1)).float().mean().item() / len(test)
    return f"ppl {math.exp(k):6.1f} uyum %{100 * u:.0f}"
snn = dict(mod="snn", siz="yakin", alt=0.99, atis=0.5, hizli=True); m.kalibre(kal[:12])
print(f"hepsi açık                 | transformer {olc(None)} | hibrit SNN {olc(None, **snn)}", flush=True)
def uygula(q, y):
    q = q.clone(); q[:Y] = True; return y * q
C_L = [int(c) for c in a.bolge.split(",")]; bol = {C: bolgele(C) for C in C_L}
for f in [float(x) for x in a.oran.split(",")]:
    for C in C_L:
        mer, onem = bol[C]; lis = [ustler(o, f) for o in onem]
        k = lambda l, x, g, u, y: uygula(lis[l][(F.normalize(x.float() - ort[l], dim=-1) @ mer[l].T).argmax(1)], y)
        print(f"açık %{100 * f:.0f}  {C:3d} bölge           | transformer {olc(k)}" + (f" | hibrit SNN {olc(k, **snn)}" if C == C_L[-1] else ""), flush=True)
    gen = bol[1][1] if 1 in bol else bolgele(1)[1]
    k = lambda l, x, g, u, y: uygula(ustler((y[1:Y].float().abs().mean(0) * boy[l] + 0.5 * gen[l][0])[None], f).expand(len(y), -1), y)
    print(f"açık %{100 * f:.0f}  istemin kendi yolu | transformer {olc(k)}", flush=True)
    k = lambda l, x, g, u, y: uygula(ustler(g.float().abs() * u.float().abs().mean(0) * boy[l], f), y)
    print(f"açık %{100 * f:.0f}  bütün kapılar hesaplanırsa (sınır) | transformer {olc(k)}", flush=True)

# --- real time: lists packed beforehand, token by token
W = [[m.w[f"model.layers.{l}.mlp.{q}_proj.weight"] for q in ("gate", "up", "down")] for l in range(m.L)]
def sure(P, mer):
    en = []
    for _ in range(4):
        t = time.perf_counter()
        for l in range(m.L):
            G, U, D = P[l]
            for x in X[l][:16].to(G.dtype):
                if mer is not None: (mer[l] @ F.normalize(x.float() - ort[l], dim=0)).argmax().item()
                D @ (F.silu(G @ x) * (U @ x))
        en.append(1000 * (time.perf_counter() - t) / 16)
    return min(en)
t0 = sure(W, None); print(f"MLP süresi/token: tam {t0:.1f} ms")
C = C_L[-1]
for f in [float(x) for x in a.oran.split(",")]:
    i = [o[0].topk(int(f * m.M)).indices for o in bol[C][1]]
    P = [(G[j].clone(), U[j].clone(), D[:, j].contiguous().clone()) for (G, U, D), j in zip(W, i)]
    t1 = sure(P, bol[C][0]); print(f"  %{100 * f:.0f} açık, {C} bölgeye yakınlık dahil: {t1:.1f} ms ({t0 / t1:.2f}x hız)", flush=True)
