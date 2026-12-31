"""Resting current: neurons that do not open are not set to zero; their total effect is predicted. No text (vocabulary table).
selection : kapı = all gates are computed;  eksen = from R coordinates (eksen.py)
current   : yok = none | sabit = mean total effect of the closed neurons | eksen = linear prediction from R coordinates of the input"""
import argparse, math, time
import torch
import torch.nn.functional as F
from bilge_yol import wiki, parcala
from hibrit_snn import Hibrit

ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--veri", default=".")
ap.add_argument("--adet", type=int, default=8); ap.add_argument("--test", type=int, default=3); ap.add_argument("--is_parcacigi", type=int, default=6)
ap.add_argument("--R", type=int, default=256); ap.add_argument("--rid", type=float, default=0.1); ap.add_argument("--oran", default="0.5,0.25"); ap.add_argument("--secim", default="kapı,eksen")
a = ap.parse_args(); torch.set_num_threads(a.is_parcacigi); m = Hibrit(a.model); Y, R = 128, a.R; g0 = torch.Generator().manual_seed(0)
test = parcala(m, wiki("wikimedia/wikipedia", "20231101.tr", "train", 200000, max(100, a.test * 8), a.veri), 256, a.test)
w = lambda l, q: m.w[f"model.layers.{l}.mlp.{q}_proj.weight"].float()
dn = [w(l, "down").norm(dim=0) for l in range(m.L)]
X, tip = [[] for _ in range(m.L)], [0.0] * m.L
def topla(l, x, g, u, y): X[l].append(x[1:].float()); tip[l] = tip[l] + u[1:].float().abs().mean(0) / (2 * a.adet); return y
ust = min(m.c["vocab_size"], m.tok.get_vocab_size())
for i in range(2 * a.adet): m.kos(torch.cat([torch.tensor([m.c["bos_token_id"]]), torch.randint(0, ust, (255,), generator=g0)]), kapi=topla, tek=i % 2 == 0)
def ustler(o, f): return torch.zeros_like(o, dtype=torch.bool).scatter_(-1, o.topk(int(f * m.M), -1).indices, True)
OR, SE = [float(f) for f in a.oran.split(",")], a.secim.split(",")
t = time.time(); E, B, acik = [], {}, {}; torch.manual_seed(0)
for l in range(m.L):
    x = torch.cat(X[l]); X[l] = None; Z = x @ w(l, "gate").T; mu, ag, D_ = Z.mean(0), tip[l] * dn[l], w(l, "down")
    _, _, V = torch.svd_lowrank((Z - mu) * ag, q=R + 16, niter=3); V = V[:, :R]
    E.append((w(l, "gate").T @ (V * ag[:, None]), (mu * ag) @ V, V / ag[:, None], mu, ag))
    P, k0, V_, _, _ = E[l]; c = x @ P - k0; y = F.silu(Z) * (x @ w(l, "up").T); C = c - c.mean(0); n = len(c)
    K = C.T @ C / n; K = torch.linalg.inv(K + a.rid * K.diagonal().mean() * torch.eye(R, device=K.device))
    top = (y @ D_.T).pow(2).sum()
    for s in SE:
        puan = F.silu(Z if s == "kapı" else c @ V_.T + mu).abs() * ag
        for f in OR:
            H_ = (y * ~ustler(puan, f)) @ D_.T; o = H_.mean(0); W = K @ (C.T @ (H_ - o) / n)     # total effect of the closed neurons -> coordinates
            B[s, f, l] = (o, o - c.mean(0) @ W, W)
            for ad, k in (("yok", H_), ("sabit", H_ - o), ("eksen", H_ - o - C @ W)): acik[s, f, ad] = acik.get((s, f, ad), 0) + float(k.pow(2).sum() / top) / m.L
print(f"hazırlık {time.time() - t:.0f}s, {2 * a.adet * 255} rastgele token, metin yok", flush=True)
def yap(s, f, akim):
    def kapi(l, x, g, u, y):
        x = x.float(); P, k0, V_, mu, ag = E[l]; c = x @ P - k0
        q = ustler(F.silu(c @ V_.T + mu).abs() * ag if s == "eksen" else g.float().abs() * ag, f); q[:Y] = True
        if akim != "yok":
            o, o2, W = B[s, f, l]; e = o.expand(len(x), -1) if akim == "sabit" else o2 + c @ W; e = e.clone(); e[:Y] = 0; ek[l] = e
        return y * q
    return kapi
ek = {}; F_lin = F.linear; kat = {id(m.w[f"model.layers.{l}.mlp.down_proj.weight"]): l for l in range(m.L)}
def linear(x, W, b=None):           # adds the resting current to the output of down
    z = F_lin(x, W, b); l = kat.get(id(W)); return z + ek.pop(l).to(z.dtype) if l is not None and l in ek else z
import hibrit_snn; hibrit_snn.F = type("F_", (), {k: staticmethod(getattr(F, k)) for k in ("silu", "normalize", "cross_entropy")}); hibrit_snn.F.linear = staticmethod(linear)
ref = [m.kos(p) for p in test]
def olc(kapi=None):
    k = u = 0
    for p, r in zip(test, ref):
        z = m.kos(p, kapi=kapi); k += F.cross_entropy(z[Y:-1], p[Y + 1:].to(z.device)).item() / len(test)
        u += (z[Y:].argmax(-1) == r[Y:].argmax(-1)).float().mean().item() / len(test)
    return f"ppl {math.exp(k):7.1f} uyum %{100 * u:.0f}"
H = w(0, "gate").shape[1]; T3 = 3 * m.M * H; print("hepsi açık |", olc(), flush=True)
for f in OR:
    for s in SE:
        for ak in ("yok", "sabit", "eksen"):
            i = ((1 + 2 * f) / 3 if s == "kapı" else R * (H + m.M) / T3 + f) + (R * H * (2 if s == "kapı" else 1) / T3 if ak == "eksen" else 0)
            print(f"%{100 * f:.0f} açık, seçim {s:5s}, akım {ak:5s} | {olc(yap(s, f, ak))} | MLP işi %{100 * i:.0f} | hazırlıkta açıklanmayan %{100 * acik[s, f, ak]:.0f}", flush=True)
