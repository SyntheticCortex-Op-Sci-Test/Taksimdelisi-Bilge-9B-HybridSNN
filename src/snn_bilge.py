"""The combined hybrid SNN (spiking MLP; attention and normalization stay transformer). No training, no text.
  1 A neuron whose gate input passes the threshold opens (a threshold per layer).   2 An open neuron sends round(value / step) spikes;
  step_i is chosen so that every spike has the same effect on the output, and the count is a 16-bit graded spike
  (the 8-bit limit cut rare but very large signals and broke the model).   3 Neurons that do not open are represented by a resting current.
Applied to the whole text; only the fixed start token (position 0) is computed in full, and its state can be kept in the cache."""
import math, torch
import torch.nn.functional as F
import hibrit_snn
from hibrit_snn import Hibrit

class SNN(Hibrit):
    SINIR = 32767
    def hazirla(self, yol, adet=4):
        """yol: output of katman.py --kayit. Thresholds and spike steps are measured with random tokens from the vocabulary."""
        d = torch.load(yol, weights_only=True); self.E, self.B, self.kay, self.SEV, self.R = d["E"], d["B"], d["kay"], d["SEV"], d["R"]
        g0, ust = torch.Generator().manual_seed(1), min(self.c["vocab_size"], self.tok.get_vocab_size())
        self.dn = [self.w[f"model.layers.{l}.mlp.down_proj.weight"].float().norm(dim=0) for l in range(self.L)]
        pu, en = [[] for _ in range(self.L)], [[] for _ in range(self.L)]; self.X = [[] for _ in range(self.L)]
        def topla(l, x, g, u, y):
            self.X[l].append(x[1:].float()); pu[l].append((g[1:].float().abs() * self.E[l][4]).flatten())
            en[l].append(F.linear(y[1:].float(), self.w[f"model.layers.{l}.mlp.down_proj.weight"].float()).pow(2).sum(1)); return y
        for i in range(2 * adet): self.kos(torch.cat([torch.tensor([self.c["bos_token_id"]]), torch.randint(0, ust, (255,), generator=g0)]), kapi=topla, tek=i % 2 == 0)
        self.enerji = [torch.cat(e).median().item() for e in en]; self.sisme = [torch.cat(e).mean().item() / torch.cat(e).median().item() for e in en]    # median: a few giant signals inflate the mean
        self.esik = {}
        for l in range(self.L):
            q = torch.cat(pu[l]).sort(descending=True).values
            for f in self.SEV[1:]: self.esik[f, l] = float(q[int(f * len(q))])
        self.ek = {}; kat = {id(self.w[f"model.layers.{l}.mlp.down_proj.weight"]): l for l in range(self.L)}; ek = self.ek
        def linear(x, W, b=None):
            z = F.linear(x, W, b); l = kat.get(id(W)); return z + ek.pop(l).to(z.dtype) if l is not None and l in ek else z
        hibrit_snn.F = type("F_", (), {"silu": staticmethod(F.silu), "normalize": staticmethod(F.normalize), "linear": staticmethod(linear)})
    def etki_esigi(self, hedef, R=64, rid=0.1):
        """Shared impact threshold: a neuron closes if its expected effect (|gate| * typical strength * output length) is below kappa times the spike step of the layer.
        One kappa holds for all layers; it is chosen so that the mean open share equals `hedef`. More neurons open as the input gets stronger."""
        w = lambda l, q: self.w[f"model.layers.{l}.mlp.{q}_proj.weight"].float(); del_ = [math.sqrt(12 * self.enerji[l] / self.M) for l in range(self.L)]
        if not hasattr(self, "puan"): self.puan = [(F.silu(torch.cat(self.X[l]) @ w(l, "gate").T).abs() * self.E[l][4] / del_[l]) for l in range(self.L)]
        n_ = -float(hedef); self.acik = getattr(self, 'acik', {})     # every open share has its own key
        if n_ in self.acik: return [n_] * self.L
        orn = [p[::6].float() for p in self.puan]; a, b = 0.0, 5.0
        for _ in range(25):
            k = (a + b) / 2; f = sum((p >= k).float().mean().item() for p in orn) / self.L
            if f > hedef: a = k
            else: b = k
        self.acik[n_] = [(p >= k).float().mean().item() for p in orn]
        for l in range(self.L):
            x = torch.cat(self.X[l]); y = F.silu(x @ w(l, "gate").T) * (x @ w(l, "up").T); K_ = (y * (self.puan[l] < k)) @ w(l, "down").T
            P, k0 = self.E[l][0][:, :R], self.E[l][1][:R]; c = x @ P - k0; C = c - c.mean(0); o = K_.mean(0); A = C.T @ C / len(c)
            W = torch.linalg.solve(A + rid * A.diagonal().mean() * torch.eye(R, device=A.device), C.T @ (K_ - o) / len(c))
            self.B[n_, l] = (o, o - c.mean(0) @ W, W); self.esik[n_, l] = k * del_[l]
        return [n_] * self.L
    def sekiz_bit(self, grup=64):
        """Rounds the MLP weights to 8 bits (in place, to measure quality). The weights of each neuron get a separate scale per piece of `grup`;
        a single scale per neuron erased the small weights because of a few large ones and broke known answers."""
        for l in range(self.L):
            for q in ("gate", "up", "down"):
                W = self.w[f"model.layers.{l}.mlp.{q}_proj.weight"]; Z = (W.T if q == "down" else W).float().reshape(self.M, -1, grup)
                o = Z.abs().amax(-1, keepdim=True).clamp(min=1e-12) / 127; Z = ((Z / o).round() * o).reshape(self.M, -1); W.copy_(Z.T if q == "down" else Z)
    def attention_darbeli(self, grup=64, ince=0.1, darbe=True, agirlik=True):
        """Q, K, V and output weights are 8-bit; V and the attention output are graded spikes.
        Step = ince * typical (median) size of the channel; choosing it from the largest value made the step too coarse."""
        g0, ust, kay = torch.Generator().manual_seed(2), min(self.c["vocab_size"], self.tok.get_vocab_size()), {}
        for i in range(4): self.kos(torch.cat([torch.tensor([self.c["bos_token_id"]]), torch.randint(0, ust, (255,), generator=g0)]), kayit=kay, tek=i % 2 == 0)
        self.vadim = [[torch.stack(kay[f"{l}.{z}t"]).mean(0).clamp(min=1e-6) * ince for z in "vo"] for l in range(self.L)] if darbe else None
        for l in range(self.L):
            for q in "qkvo" if agirlik else "":
                W = self.w[f"model.layers.{l}.self_attn.{q}_proj.weight"]; Z = W.float().reshape(W.shape[0], -1, grup); o = Z.abs().amax(-1, keepdim=True).clamp(min=1e-12) / 127; W.copy_(((Z / o).round() * o).reshape(W.shape))
    def is_(self, fl):
        H = self.c["hidden_size"]; return sum((1 + 2 * self.acik[f][l]) / 3 + 2 * 64 / (3 * self.M) if f < 0 else 1.0 if f >= 1 else (1 + 2 * f) / 3 + 2 * self.R / (3 * self.M) for l, f in enumerate(fl)) / self.L
    def dagit(self, hedef):
        alt, ust, isl = 0.0, 1e3, torch.tensor([self.is_([f] * self.L) for f in self.SEV])
        for _ in range(60):
            lam = (alt + ust) / 2; fl = [self.SEV[int(i)] for i in (self.kay + lam * isl).argmin(1)]
            if self.is_(fl) > hedef: alt = lam
            else: ust = lam
        return [self.SEV[int(i)] for i in (self.kay + ust * isl).argmin(1)]
    def adim(self, l, ro): return math.sqrt(12 * ro * self.enerji[l] / self.M) / self.dn[l]    # equal effect per spike; ro = share of rounding noise
    def kural(self, fl, ro=0.0, ist=None):
        def kapi(l, x, g, u, y):
            f = fl[l]; z = y.float()
            if f < 1:
                P, k0, _, _, ag = self.E[l]; o2, W = self.B[f, l][1:]; r_ = len(W); e = o2 + (x.float() @ P[:, :r_] - k0[:r_]) @ W; e[0] = 0; self.ek[l] = e
                q = g.float().abs() * ag >= self.esik[f, l]; q[0] = True; z = z * q
            if ro:
                s = self.adim(l, ro); z = (z / s).round().clamp(-self.SINIR, self.SINIR)
                if ist is not None: ist["darbe"] = ist.get("darbe", 0) + z[1:].abs().mean().item() / self.L; ist["susan"] = ist.get("susan", 0) + (z[1:] == 0).float().mean().item() / self.L; ist["n"] = ist.get("n", 0) + 1 / self.L; ist["buyuk"] = max(ist.get("buyuk", 0), z[1:].abs().max().item()); ist["asan"] = ist.get("asan", 0) + (z[1:].abs() > 127).float().mean().item() / self.L
                z = z * s
            elif ist is not None: ist["susan"] = ist.get("susan", 0) + (z[1:] == 0).float().mean().item() / self.L; ist["n"] = ist.get("n", 0) + 1 / self.L
            z = z.to(y.dtype); z[0] = y[0]; return z
        return kapi

if __name__ == "__main__":
    import argparse
    from bilge_yol import wiki, parcala
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--veri", default="."); ap.add_argument("--hazirlik", required=True)
    ap.add_argument("--test", type=int, default=3); ap.add_argument("--bas", type=int, default=0); ap.add_argument("--is_parcacigi", type=int, default=6)
    ap.add_argument("--deney", nargs="+", default=["1:0.003", "0.8:0", "0.8:0.003", "0.8:0.01", "0.72:0", "0.72:0.003"], help="iş bütçesi:gürültü payı (0 = darbesiz)"); ap.add_argument("--int8", action="store_true"); ap.add_argument("--attention", action="store_true")
    a = ap.parse_args(); torch.set_num_threads(a.is_parcacigi); m = SNN(a.model)
    test = parcala(m, wiki("wikimedia/wikipedia", "20231101.tr", "train", 200000, max(100, (a.bas + a.test) * 8), a.veri), 256, a.bas + a.test)[a.bas:]
    ref = [m.kos(p) for p in test]; kay = lambda z, p: F.cross_entropy(z[1:-1], p[2:].to(z.device)).item()
    t = [kay(r, p) for r, p in zip(ref, test)]; print(f"tam model | ppl {math.exp(sum(t) / len(t)):.2f} | {len(test)} metin parçası", flush=True)
    m.hazirla(a.hazirlik); print('ortalama/ortanca sinyal gücü: ' + ' '.join(f'{x:.0f}' for x in m.sisme), flush=True)
    if a.int8: m.sekiz_bit(); print('MLP ağırlıkları 8 bit')
    etki = {d: m.etki_esigi(float(d.split(':')[0][1:])) for d in a.deney if d[0] == 'e'}
    if a.attention: m.attention_darbeli(); print('attention 8 bit + darbeli')
    for d in a.deney:
        b, ro = map(float, d.replace('e', '').split(":")); fl = etki[d] if d in etki else [1.0] * m.L if b >= 1 else m.dagit(b); ist, k, u = {}, [], 0
        for p, r in zip(test, ref):
            z = m.kos(p, kapi=m.kural(fl, ro, ist)); k.append(kay(z, p)); u += (z[1:].argmax(-1) == r[1:].argmax(-1)).float().mean().item() / len(test)
        f = torch.tensor(k) - torch.tensor(t); h = 2 * f.std().item() / math.sqrt(len(f)) if len(f) > 1 else 0
        print(f"iş %{100 * m.is_(fl):3.0f} {'darbeli ro=' + str(ro) if ro else 'darbesiz':17s} | ppl {math.exp(sum(k) / len(k)):6.2f} | kayıp %{100 * (math.exp(f.mean()) - 1):.1f} (±{100 * h:.1f}) | uyum %{100 * u:.0f} | çalışmayan nöron %{100 * ist['susan'] / ist['n']:.0f}"
              + (f" | nöron başına darbe {ist['darbe'] / ist['n']:.2f}, en büyük {ist['buyuk']:.0f}, 127'yi aşan %{100 * ist['asan'] / ist['n']:.3f}" if ro else ""), flush=True)
