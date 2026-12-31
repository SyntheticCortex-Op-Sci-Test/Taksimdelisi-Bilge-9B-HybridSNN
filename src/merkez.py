"""Central neurons + proximity: only the gates of K central neurons are computed; the gates of the others are set by looking
at the nearest centres in the meaning space. No text is used: the space is built from random tokens of the model's own vocabulary.
Proximity = how much the gates of two neurons respond to the same inputs together (correlation); computed once and kept in a table.
  yakınN : weighted contribution of the nearest N centres (--komsu 1,8,64);  hepsi : all centres
  değer=hesap : the gate value of an opened neuron is really computed;  değer=yakınlık : it is taken from the centres too"""
import argparse, math, time
import torch
import torch.nn.functional as F
from bilge_yol import wiki, parcala
from hibrit_snn import Hibrit

ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--veri", default=".")
ap.add_argument("--adet", type=int, default=6); ap.add_argument("--test", type=int, default=3); ap.add_argument("--oran", type=float, default=0.5)
ap.add_argument("--merkez", default="1024"); ap.add_argument("--komsu", default="32,64,128"); ap.add_argument("--is_parcacigi", type=int, default=6)
a = ap.parse_args(); torch.set_num_threads(a.is_parcacigi); m = Hibrit(a.model); Y = 128; f = a.oran
KL = [int(k) for k in a.merkez.split(",")]; NL = [int(k) for k in a.komsu.split(",")]; g0 = torch.Generator().manual_seed(0)
test = parcala(m, wiki("wikimedia/wikipedia", "20231101.tr", "train", 200000, max(100, a.test * 8), a.veri), 256, a.test)
G = [m.w[f"model.layers.{l}.mlp.gate_proj.weight"].float() for l in range(m.L)]
dn = [m.w[f"model.layers.{l}.mlp.down_proj.weight"].float().norm(dim=0) for l in range(m.L)]
X, tip = [[] for _ in range(m.L)], [0.0] * m.L
def topla(l, x, g, u, y): X[l].append(x[1:].float()); tip[l] = tip[l] + u[1:].float().abs().mean(0) / (2 * a.adet); return y
ust = min(m.c["vocab_size"], m.tok.get_vocab_size())
for i in range(2 * a.adet): m.kos(torch.cat([torch.tensor([m.c["bos_token_id"]]), torch.randint(0, ust, (255,), generator=g0)]), kapi=topla, tek=i % 2 == 0)

t = time.time(); T, benz = {k: [] for k in KL}, []
for l in range(m.L):
    Z = torch.cat(X[l]) @ G[l].T; X[l] = None; mu = Z.mean(0); Z = Z - mu; S = Z.T @ Z / len(Z); s = S.diagonal().sqrt()
    # choosing centres: at each step the neuron explained least so far (weighted by its impact)
    art, sec, B = S.diagonal().clone(), [], torch.zeros(m.M, max(KL), device=S.device); ag = (tip[l] * dn[l]) ** 2
    for k in range(max(KL)):
        i = int((art * ag).argmax()); sec.append(i)
        b = (S[:, i] - B[:, :k] @ B[i, :k]) / art[i].clamp(min=1e-9).sqrt(); B[:, k] = b; art = (art - b * b).clamp(min=0); art[sec] = 0
    R = (S / (s[:, None] * s)).fill_diagonal_(0); benz.append(R.abs().amax(1))
    for K in KL:
        c = torch.tensor(sec[:K], device=S.device); rid, d, tab = 0.03, S.diagonal(), {}
        r_ = (S[:, c].abs() / s[c]).topk(max(NL), -1).indices
        for n in NL:
            r = r_[:, :n]; w = []
            for p in range(0, m.M, 512):                       # best prediction weights from n neighbours
                q = c[r[p:p + 512]]; A = S[q[:, :, None], q[:, None, :]] + rid * torch.diag_embed(d[q])
                w.append(torch.linalg.solve(A, S[torch.arange(p, min(p + 512, m.M), device=q.device)[:, None], q]))
            tab[n] = (r, torch.cat(w))
        T[K].append((c, mu, tab))
b = torch.cat(benz); print(f"yakınlık tablosu {time.time() - t:.0f}s, metin yok. En yakın komşu benzerliği: ortanca {b.median():.2f}, nöronların %{100 * (b > 0.7).float().mean():.0f}'inde > 0.7", flush=True)

def ustler(o): return torch.zeros_like(o, dtype=torch.bool).scatter_(-1, o.topk(int(f * m.M), -1).indices, True)
def tahmin(l, x, K, n):
    c, mu, tab = T[K][l]; z = x @ G[l][c].T - mu[c]; r, w = tab[n]
    h = torch.stack([(q[r] * w).sum(-1) for q in z]) + mu; h[:, c] = z + mu[c]; return h
ref = [m.kos(p) for p in test]
def olc(fn=None):
    k = u = 0
    def kapi(l, x, g, uu, y): z = fn(l, x.float(), g.float(), uu.float(), y.float()).to(y.dtype); z[:Y] = y[:Y]; return z
    for p, r in zip(test, ref):
        z = m.kos(p, kapi=kapi if fn else None); k += F.cross_entropy(z[Y:-1], p[Y + 1:].to(z.device)).item() / len(test)
        u += (z[Y:].argmax(-1) == r[Y:].argmax(-1)).float().mean().item() / len(test)
    return f"ppl {math.exp(k):7.1f} uyum %{100 * u:.0f}"
print("hepsi açık                                |", olc())
print(f"%{100 * f:.0f} açık, 3072 kapının hepsi hesaplanır   |", olc(lambda l, x, g, u, y: y * ustler(g.abs() * tip[l] * dn[l])), flush=True)
H = G[0].shape[1]; tam = 3 * m.M * H
for K in KL:
    for n in NL:
        def fn(l, x, g, u, y): return y * ustler(F.silu(tahmin(l, x, K, n)).abs() * tip[l] * dn[l])
        is_ = K * H + m.M * n + f * m.M * 3 * H
        print(f"%{100 * f:.0f} açık, {K:4d} merkez, {n:3d} komşu, değer=hesap    |", olc(fn), f"| MLP işi %{100 * is_ / tam:.0f}", flush=True)
    n = NL[-1]
    def fn2(l, x, g, u, y): q = F.silu(tahmin(l, x, K, n)); return q * u * ustler(q.abs() * tip[l] * dn[l])
    is_ = K * H + m.M * n + f * m.M * 2 * H
    print(f"%{100 * f:.0f} açık, {K:4d} merkez, {n:3d} komşu, değer=yakınlık |", olc(fn2), f"| MLP işi %{100 * is_ / tam:.0f}", flush=True)
