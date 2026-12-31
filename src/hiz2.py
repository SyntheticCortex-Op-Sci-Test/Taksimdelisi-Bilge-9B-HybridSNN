"""Real timing race: the transformer MLP (torch/MKL and the same kernel) against the hybrid SNN MLP. Real text inputs, token by token."""
import argparse, time, math
import numpy as np, torch
import torch.nn.functional as F
from snn_bilge import SNN
from bilge_yol import wiki, parcala
from cekirdek_hizli import mlp, akim, int8, set_num_threads
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--veri", default="."); ap.add_argument("--hazirlik", required=True)
ap.add_argument("--n", type=int, default=4); ap.add_argument("--tip", default="float32,int8"); a = ap.parse_args()
torch.set_num_threads(a.n); set_num_threads(a.n); m = SNN(a.model); m.hazirla(a.hazirlik, adet=2)
p = parcala(m, wiki("wikimedia/wikipedia", "20231101.tr", "train", 200000, 100, a.veri), 256, 1)[0]; X = [None] * m.L
def al(l, x, g, u, y): X[l] = x[100:112].float().clone(); return y
m.kos(p, kapi=al); T = 12
w = lambda l, q: m.w[f"model.layers.{l}.mlp.{q}_proj.weight"]; H = m.c["hidden_size"]; bir = np.ones(m.M, np.float32); tam = np.zeros((a.n, H), np.float32)
def sure(f):
    en = []
    for _ in range(6):
        t = time.perf_counter()
        for i in range(T):
            for l in range(m.L): f(l, i)
        en.append(1000 * (time.perf_counter() - t) / T)
    return min(en)
W3 = [(w(l, "gate"), w(l, "up"), w(l, "down")) for l in range(m.L)]
def tor(l, i): G, U, D = W3[l]; x = X[l][i]; return D @ (F.silu(G @ x) * (U @ x))
t0 = sure(tor); print(f"torch float32 transformer: {t0:.1f} ms/token (yalnız MLP, {a.n} iş parçacığı)", flush=True)
NX = [x.numpy() for x in X]; ag = [m.E[l][4].numpy() for l in range(m.L)]
P = [(np.ascontiguousarray(m.E[l][0].T.numpy()), m.E[l][1].numpy()) for l in range(m.L)]
for tip in a.tip.split(","):
    K = []
    for l in range(m.L):
        A = [np.ascontiguousarray(z.numpy()) for z in (W3[l][0], W3[l][1], W3[l][2].T)]
        K.append([(z, bir) for z in A] if tip == "float32" else [int8(z) for z in A])
    PQ = [int8(q) if tip == 'int8' else (q, np.ones(len(q), np.float32)) for q, _ in P]
    def kos(fl, ro):
        ad = [(m.adim(l, ro).numpy().astype(np.float32) if ro else -bir) for l in range(m.L)]; es = [-1.0 if f >= 1 else m.esik[f, l] for l, f in enumerate(fl)]
        bg = [None if f >= 1 else (m.B[f, l][1].numpy(), *(lambda z: int8(z) if tip == 'int8' else (z, np.ones(len(z), np.float32)))(np.ascontiguousarray(m.B[f, l][2].numpy()))) for l, f in enumerate(fl)]; n = [0, 0]
        def f(l, i):
            (G, sg), (U, su), (D, sd) = K[l]; x = NX[l][i]; c, k = mlp(G, U, D, sg, su, sd, x, ag[l], es[l], ad[l], tam); n[0] += k; n[1] += m.M
            if bg[l] is not None: c += akim(*PQ[l], P[l][1], bg[l][1], bg[l][2], bg[l][0], x)
            return c
        f(0, 0); return f, n
    f, _ = kos([1.0] * m.L, 0); h = max(abs(f(l, 0) - tor(l, 0).numpy()).max() / abs(tor(l, 0).numpy()).max() for l in range(m.L)); tb = sure(f)
    print(f"[{tip}] aynı çekirdek, transformer (hepsi açık): {tb:.1f} ms | torch ile en büyük bağıl fark {h:.1e}", flush=True)
    for b, ro in ((1.0, 0.003), (0.8, 0), (0.8, 0.003), (0.72, 0.003), (0.55, 0.003)):
        fl = [1.0] * m.L if b >= 1 else m.dagit(b); f, n = kos(fl, ro); n[:] = [0, 0]; t = sure(f)
        print(f"[{tip}] iş %{100 * m.is_(fl):3.0f} {'darbeli ' if ro else 'darbesiz'}: {t:5.1f} ms | {tb / t:.2f}x (aynı çekirdeğe göre) | {t0 / t:.2f}x (torch float32'ye göre) | çalışan nöron %{100 * n[0] / n[1]:.0f}", flush=True)
