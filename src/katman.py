"""Share of open neurons per layer: how sensitive is each layer to closing neurons? No text (vocabulary table).
Each layer is trimmed alone and the shift of the output (KL) is measured on a random token sequence; the total work budget
is spread so that the shift is smallest. Selection: all gates; closed neurons get a resting current from coordinates (dinlenme.py)."""
import argparse, math, time
import torch
import torch.nn.functional as F
from bilge_yol import wiki, parcala
from hibrit_snn import Hibrit

ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--veri", default=".")
ap.add_argument("--adet", type=int, default=6); ap.add_argument("--test", type=int, default=3); ap.add_argument("--is_parcacigi", type=int, default=6)
ap.add_argument("--kayit", default=""); ap.add_argument("--yalniz_hazirlik", action="store_true"); ap.add_argument("--R", type=int, default=256); ap.add_argument("--rid", type=float, default=0.1); ap.add_argument("--oran", default="0.5,0.25,0.1"); ap.add_argument("--secim", default="kapı")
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
def yap(s, fl, akim="eksen", Y=Y):
    def kapi(l, x, g, u, y):
        f = fl[l]
        if f >= 1: return y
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
H = w(0, "gate").shape[1]; SEV = [1.0] + OR
def is_(fl): return sum(1.0 if f >= 1 else (1 + 2 * f) / 3 + 2 * R * H / (3 * m.M * H) for f in fl) / m.L
t = time.time(); dizi = torch.cat([torch.tensor([m.c["bos_token_id"]]), torch.randint(0, ust, (127,), generator=g0)])
r0 = m.kos(dizi)[1:].log_softmax(-1); kay = torch.zeros(m.L, len(SEV))
for l in range(m.L):
    for j, f in enumerate(SEV[1:], 1):
        z = m.kos(dizi, kapi=yap("kapı", [f if k == l else 1.0 for k in range(m.L)], Y=1))[1:].log_softmax(-1)
        kay[l, j] = F.kl_div(z, r0, log_target=True, reduction="batchmean").item()
print(f"hassasiyet {time.time() - t:.0f}s. %25 açıkken çıktı kayması, katman katman:"); print("  " + " ".join(f"{l}:{kay[l, SEV.index(0.25)]:.3f}" for l in range(m.L)), flush=True)
if a.kayit:                         # the preparation is done once; the other scripts read it from here
    torch.save({"E": E, "B": {(f, l): B["kapı", f, l] for f in OR for l in range(m.L)}, "kay": kay, "SEV": SEV, "R": R}, a.kayit)
def dagit(hedef):                   # Lagrange: the level with the smallest shift + lam * work
    alt, ust_ = 0.0, 1e3; isl = torch.tensor([is_([f] * m.L) for f in SEV])
    for _ in range(60):
        lam = (alt + ust_) / 2; fl = [SEV[int(i)] for i in (kay + lam * isl).argmin(1)]
        if is_(fl) > hedef: alt = lam
        else: ust_ = lam
    return [SEV[int(i)] for i in (kay + ust_ * isl).argmin(1)]
if a.yalniz_hazirlik: raise SystemExit("hazırlık kaydedildi")
print("hepsi açık               |", olc(), "| MLP işi %100", flush=True)
for f in (0.5, 0.25):
    es = [f] * m.L; fl = dagit(is_(es)); ks = [fl[i] for i in torch.randperm(m.L, generator=g0)]
    for ad, q in (("eşit", es), ("hassasiyete göre", fl), ("rastgele dağıtılmış", ks)):
        print(f"{ad:20s} | {olc(yap('kapı', q))} | MLP işi %{100 * is_(q):.0f}", flush=True)
    print("   dağılım: " + " ".join(f"{100 * q:.0f}" for q in fl), flush=True)
fl = dagit(0.80); print(f"{'hassas, bütçe %80':20s} | {olc(yap('kapı', fl))} | MLP işi %{100 * is_(fl):.0f}\n   dağılım: " + " ".join(f"{100 * q:.0f}" for q in fl))
