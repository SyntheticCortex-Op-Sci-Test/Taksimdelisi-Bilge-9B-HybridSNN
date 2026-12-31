"""Not listening to far words in attention: no training, no text.
Every earlier word is a neuron; its synapse is its own K vector (integers), its input is the +1/-1 spikes of Q arriving over time.
  charge_j(t) = charge_j(t-1) + effect(t) * sum_c( K_jc * s_c(t) )
Strong spikes come first. A word whose charge falls `pencere` behind the leader stops listening: it takes no late spikes and does not send its V.
exp(-pencere) = the largest share that word could get relative to the leader. The total share of the silent words is represented by the mean of the earlier V values (resting current).
The Q and K steps are computed only from the q_norm / k_norm weights, so that the rounding noise of the score is `ince`."""
import math, torch
from zaman import Zaman, yuv, darbe, kismi

class Dikkat(Zaman):
    kpencere = None; ince = 0.05; erken = 0; akim = True; qk = False; say = {}
    def adimlar(self, l):
        g = lambda q: self.w[f"model.layers.{l}.self_attn.{q}_norm.weight"].float().pow(2).sum(); c = 6 * self.ince ** 2 * self.hd; return torch.sqrt(c / g("k")), torch.sqrt(c / g("q"))      # Q step, K step
    def art(self, k, v): self.say[k] = self.say.get(k, 0) + float(v)
    def karsilastir(self, l, q, k):
        self.on = None
        if not self.qk: return super().karsilastir(l, q, k)
        sq, sk = self.adimlar(l); q, k = q.float(), k.float(); n, m = yuv(q / sq), yuv(k / sk); K = (m * sk).transpose(1, 2) / self.hd ** 0.5; ilk = kismi(n, self.erken)
        self.on = (ilk * sq) @ K; self.dq = (darbe(ilk).float().sum(-1), darbe(n).float().sum(-1)); self.art("kmax", m[:, 1:].abs().max() / self.L); self.art("kasan", (m[:, 1:].abs() > 127).float().mean() / self.L); return (n * sq) @ K
    def birlestir(self, l, A, v):
        if self.kpencere is None: return A @ v
        n = A.shape[-1]; ust = torch.ones(n, n, dtype=torch.bool, device=A.device).tril()
        if self.blok is not None: bl = self.blok.to(A.device); ust = ust & ((bl[:, None] == bl[None]) | (bl[None] == -1))      # separate pieces do not see each other
        dinle = ust.expand_as(A)
        if self.on is not None and self.erken:                            # early decision: from the first spikes only, with a margin for rounding
            e = self.on.masked_fill(~ust, -math.inf); pay = 2 * self.ince * 2 ** self.erken / 2 ** 0.5; dinle = e >= e.amax(-1, keepdim=True) - self.kpencere - pay
        kal = dinle & (A >= A.amax(-1, keepdim=True) * math.exp(-self.kpencere)); kal[..., 0] = True; o = (A * kal) @ v; at = 1 - (A * kal).sum(-1, keepdim=True)
        if self.akim:
            g = ust.float(); g[:, 0] = 0; ort = (g / g.sum(1, keepdim=True).clamp(min=1)) @ v; at[:, 0] = 0; o = o + at * ort
        else: o = o / (1 - at)
        if n > 1:
            y = max(1, n // 2); c = ust[y:].sum() * A.shape[0]                 # only the second half of the text is counted: long context
            self.art("cift", 1 / self.L); self.art("kalan", kal[:, y:].sum() / c / self.L); self.art("dinle", dinle[:, y:].sum() / c / self.L); self.art("pay", at[:, y:].mean() / self.L)
            if self.on is not None:
                a, b = self.dq; s = ust[y:].sum(-1); self.art("qk", ((a[:, y:] * s + (b - a)[:, y:] * dinle[:, y:].sum(-1)).sum() / (c * self.hd)) / self.L)
        return o

if __name__ == "__main__":
    import argparse, time; import torch.nn.functional as F
    from bilge_yol import wiki, parcala
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--veri", default="."); ap.add_argument("--is_parcacigi", type=int, default=6)
    ap.add_argument("--uzunluk", type=int, default=1024); ap.add_argument("--test", type=int, default=2); ap.add_argument("--deney", nargs="+", required=True, help="pencere:akım(1/0):erken (-1 = Q·K darbesiz):ince"); a = ap.parse_args()
    torch.set_num_threads(a.is_parcacigi); m = Dikkat(a.model); N = a.uzunluk; son = list(range(N // 2, N))
    test = parcala(m, wiki("wikimedia/wikipedia", "20231101.tr", "train", 200000, 248, a.veri), N, a.test); t0 = []; ref = []
    for p in test: z = m.kos(p, son=son); t0.append(F.cross_entropy(z, p[N // 2 + 1:].to(z.device)).item()); ref.append(z.argmax(-1))
    print(f"orijinal ppl {math.exp(sum(t0) / len(t0)):.2f}, {len(test)} parça x {N} token, son yarısı ölçülüyor", flush=True)
    for d in a.deney:
        w, ak, e, inc = (d.split(":") + ["1", "-1", "0.05"][len(d.split(":")) - 1:])[:4]; m.kpencere, m.akim, m.qk, m.erken, m.ince, m.say, t = float(w), ak == "1", int(e) >= 0, max(0, int(e)), float(inc), {}, time.time(); k = []; u = 0
        for p, r in zip(test, ref): z = m.kos(p, son=son); k.append(F.cross_entropy(z, p[N // 2 + 1:].to(z.device)).item()); u += (z.argmax(-1) == r).float().mean().item() / len(test)
        f = torch.tensor(k) - torch.tensor(t0); s = m.say; c = s["cift"]
        print(f"{d:16s} | kayıp %{100 * (math.exp(f.mean()) - 1):5.1f} (en kötü %{100 * (math.exp(f.max()) - 1):.1f}) uyum %{100 * u:.0f} | V gönderen kelime %{100 * s['kalan'] / c:.1f}, kesilenlerin payı %{100 * s['pay'] / c:.1f}"
              + (f" | geç darbeleri dinleyen %{100 * s['dinle'] / c:.1f} | Q·K toplama/çarpma {s['qk'] / c:.2f} | K en büyük {s['kmax'] / c:.0f}, 127'yi aşan %{100 * s['kasan'] / c:.2f}" if m.qk else "") + f" | {time.time() - t:.0f}s", flush=True)
