"""Opening neurons by coordinates: R main axes of the meaning space are extracted, and a table stores where each neuron lies on them.
The position of the input is found with R multiplications; neurons close to it open, without computing all gates. No text:
the axes are built from random tokens of the model's own vocabulary, weighted by the impact of the neurons."""
import argparse, math, time
import torch
import torch.nn.functional as F
from bilge_yol import wiki, parcala
from hibrit_snn import Hibrit

ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--veri", default=".")
ap.add_argument("--adet", type=int, default=6); ap.add_argument("--test", type=int, default=3); ap.add_argument("--is_parcacigi", type=int, default=6)
ap.add_argument("--deney", nargs="+", default=["0.5:32", "0.5:64", "0.5:128", "0.5:256", "0.35:128", "0.35:256"], help="açık oran:eksen")
a = ap.parse_args(); torch.set_num_threads(a.is_parcacigi); m = Hibrit(a.model); Y = 128
D = [(float(o), int(r)) for o, r in (d.split(":") for d in a.deney)]; RM = max(r for _, r in D); g0 = torch.Generator().manual_seed(0)
test = parcala(m, wiki("wikimedia/wikipedia", "20231101.tr", "train", 200000, max(100, a.test * 8), a.veri), 256, a.test)
G = [m.w[f"model.layers.{l}.mlp.gate_proj.weight"].float() for l in range(m.L)]
dn = [m.w[f"model.layers.{l}.mlp.down_proj.weight"].float().norm(dim=0) for l in range(m.L)]
X, tip = [[] for _ in range(m.L)], [0.0] * m.L
def topla(l, x, g, u, y): X[l].append(x[1:].float()); tip[l] = tip[l] + u[1:].float().abs().mean(0) / (2 * a.adet); return y
ust = min(m.c["vocab_size"], m.tok.get_vocab_size())
for i in range(2 * a.adet): m.kos(torch.cat([torch.tensor([m.c["bos_token_id"]]), torch.randint(0, ust, (255,), generator=g0)]), kapi=topla, tek=i % 2 == 0)
t = time.time(); E = []; torch.manual_seed(0)
for l in range(m.L):
    Z = torch.cat(X[l]) @ G[l].T; X[l] = None; mu = Z.mean(0); ag = tip[l] * dn[l]
    _, s, V = torch.svd_lowrank((Z - mu) * ag, q=RM + 16, niter=3)
    E.append((G[l].T @ (V * ag[:, None]), V / ag[:, None], mu, (s[:RM] ** 2).sum() / ((Z - mu) * ag).pow(2).sum()))
print(f"eksenler {time.time() - t:.0f}s, metin yok; {RM} eksen kapı değişiminin ortalama %{100 * sum(float(e[3]) for e in E) / m.L:.0f}'ini açıklıyor", flush=True)

def ustler(o, f): return torch.zeros_like(o, dtype=torch.bool).scatter_(-1, o.topk(int(f * m.M), -1).indices, True)
def yer(l, x, r): P, V, mu, _ = E[l]; return ((x @ P[:, :r]) - mu @ (P_mu[l][:, :r])) @ V[:, :r].T + mu
P_mu = [V * (tip[l] * dn[l])[:, None] ** 2 for l, (P, V, mu, _) in enumerate(E)]     # position of mu on the axes (constant)
ref = [m.kos(p) for p in test]
def olc(fn=None):
    k = u = 0
    def kapi(l, x, g, uu, y): z = fn(l, x.float(), g.float(), uu.float(), y.float()).to(y.dtype); z[:Y] = y[:Y]; return z
    for p, r in zip(test, ref):
        z = m.kos(p, kapi=kapi if fn else None); k += F.cross_entropy(z[Y:-1], p[Y + 1:].to(z.device)).item() / len(test)
        u += (z[Y:].argmax(-1) == r[Y:].argmax(-1)).float().mean().item() / len(test)
    return f"ppl {math.exp(k):7.1f} uyum %{100 * u:.0f}"
H = G[0].shape[1]; print("hepsi açık                          |", olc(), "| MLP işi %100")
for f in sorted({f for f, _ in D}, reverse=True):
    print(f"%{100 * f:.0f} açık, bütün kapılar hesaplanır  |", olc(lambda l, x, g, u, y: y * ustler(g.abs() * tip[l] * dn[l], f)), f"| MLP işi %{100 * (1 + 2 * f) / 3:.0f}", flush=True)
for f, r in D:
    print(f"%{100 * f:.0f} açık, {r:3d} eksen                  |", olc(lambda l, x, g, u, y: y * ustler(F.silu(yer(l, x, r)).abs() * tip[l] * dn[l], f)),
          f"| MLP işi %{100 * (r * (H + m.M) + 3 * f * m.M * H) / (3 * m.M * H):.0f}", flush=True)
