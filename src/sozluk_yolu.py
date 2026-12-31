"""Without text: the typical strength of the neurons and the regions come from the model's own vocabulary table.
sozluk : random tokens one by one (not seeing each other); dizi : random tokens side by side (a meaningless sequence)
olcek  : weight length only, taking the normalization scale into account. Test text only measures the result."""
import argparse, math
import torch
import torch.nn.functional as F
from bilge_yol import wiki, parcala
from hibrit_snn import Hibrit

ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--veri", default=".")
ap.add_argument("--adet", type=int, default=12); ap.add_argument("--test", type=int, default=3); ap.add_argument("--bolge", type=int, default=64)
ap.add_argument("--kaynak", default="olcek,sozluk,dizi"); ap.add_argument("--oran", default="0.5"); ap.add_argument("--is_parcacigi", type=int, default=6)
a = ap.parse_args(); torch.set_num_threads(a.is_parcacigi); m = Hibrit(a.model); Y = 128
test = parcala(m, wiki("wikimedia/wikipedia", "20231101.tr", "train", 200000, max(100, a.test * 8), a.veri), 256, a.test)
w = lambda l, q: m.w[f"model.layers.{l}.mlp.{q}_proj.weight"].float()
dn = [w(l, "down").norm(dim=0) for l in range(m.L)]; ref = [m.kos(p) for p in test]; g = torch.Generator().manual_seed(0)
def ustler(o, f): return torch.zeros_like(o, dtype=torch.bool).scatter_(-1, o.topk(int(f * m.M), -1).indices, True)
def olc(sec=None):
    k = u = 0
    def kapi(l, x, gg, uu, y):
        q = sec(l, x.float(), gg.float()).clone(); q[:Y] = True; return y * q
    for p, r in zip(test, ref):
        z = m.kos(p, kapi=kapi if sec else None); k += F.cross_entropy(z[Y:-1], p[Y + 1:].to(z.device)).item() / len(test)
        u += (z[Y:].argmax(-1) == r[Y:].argmax(-1)).float().mean().item() / len(test)
    return f"ppl {math.exp(k):7.1f} uyum %{100 * u:.0f}"
print("hepsi açık |", olc(), flush=True)
for kay in a.kaynak.split(","):
    if kay == "olcek":
        tip = [(w(l, "up") * m.w[f"model.layers.{l}.post_attention_layernorm.weight"].float()).norm(dim=1) for l in range(m.L)]
    else:
        X, A, tip = [[] for _ in range(m.L)], [[] for _ in range(m.L)], [0.0] * m.L
        def topla(l, x, gg, uu, y):
            X[l].append(x[1:].float()); A[l].append(y[1:].float().abs().half()); tip[l] = tip[l] + uu[1:].float().abs().mean(0); return y
        ust = min(m.c["vocab_size"], m.tok.get_vocab_size())
        for _ in range(a.adet): m.kos(torch.cat([torch.tensor([m.c["bos_token_id"]]), torch.randint(0, ust, (255,), generator=g)]), kapi=topla, tek=kay == "sozluk")
        mer, onem, ort = [], [], []
        for l in range(m.L):
            x, y = torch.cat(X[l]), torch.cat(A[l]).float(); o = x.mean(0); z = F.normalize(x - o, dim=-1)
            c = z[torch.randperm(len(z), generator=g)[:a.bolge].to(z.device)]
            for _ in range(8): h = F.one_hot((z @ c.T).argmax(1), a.bolge).float(); c = F.normalize(h.T @ z, dim=-1)
            h = F.one_hot((z @ c.T).argmax(1), a.bolge).float()
            mer.append(c); ort.append(o); onem.append((h.T @ y + 8 * y.mean(0)) / (h.sum(0)[:, None] + 8) * dn[l]); X[l] = A[l] = None
    for f in [float(q) for q in a.oran.split(",")]:
        print(f"açık %{100 * f:.0f} {kay:7s} bütün kapılar + tipik güç |", olc(lambda l, x, gg: ustler(gg.abs() * tip[l] * dn[l], f)), flush=True)
        if kay != "olcek":
            lis = [ustler(o, f) for o in onem]
            print(f"açık %{100 * f:.0f} {kay:7s} {a.bolge} bölgeye yakınlık       |", olc(lambda l, x, gg: lis[l][(F.normalize(x - ort[l], dim=-1) @ mer[l].T).argmax(1)]), flush=True)
