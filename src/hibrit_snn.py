"""Hybrid SNN: the risky parts (normalization, Q-K comparison, softmax) stay transformer, information is carried by spikes.

  Charge_i(t) = leak_i * Charge_i(t-1) + sum_j( Weight_ij * Spike_j(t) );  if |Charge| >= 1, a +-1 spike is sent and 1 is subtracted.
  In attention Weight_ij = softmax probability (sums to 1). In the MLP and V it is the learned weight / channel scale.
  leak_i = low + (1-low) * proximity_i; proximity = sum_j probability_ij * similarity(i,j), scaled to 0-1 inside a layer and head.
"""
import argparse, math, time
import torch
import torch.nn.functional as F
from bilge_yol import Qwen3, wiki, parcala


def lif(akim, T, siz=1.0, atis=1.0, her_adim=None):
    V = c = None
    for t in range(T):
        I = akim(t)
        if V is None: V, c = torch.zeros_like(I), torch.zeros_like(I)
        V.mul_(siz).add_(I)
        s = (V >= atis).to(V.dtype) - (V <= -atis).to(V.dtype)
        V.sub_(s); c.add_(s)
        if her_adim is not None: her_adim.append(s)
    return c / T


def formul(I, T, siz=None):
    """Loop-free counterpart of lif(..., atis=0.5); I is the mean input over time.
    Without leak: number of spikes = round(T*I). With leak: firing rate = ln(1/siz) / ln((u+0.5)/(u-0.5)), u = I/(1-siz);
    if u <= 0.5 the charge can never reach the threshold and the neuron stays silent. So the silence limit (1-siz)/2 grows as proximity falls."""
    b = I.abs()
    if siz is not None:
        siz = siz.clamp(max=0.99999); u = b / (1 - siz)
        f = -siz.log() / ((u + 0.5) / (u - 0.5).clamp(min=1e-9)).log()
        b = torch.where(u > 0.5, f, torch.zeros_like(b))
    return I.sign() * (T * b + 0.5).floor().clamp(max=T) / T


class Hibrit(Qwen3):
    olcek = None; yuvarla = staticmethod(torch.round)

    def karsilastir(self, l, q, k): return (q @ k.transpose(1, 2) / self.hd ** 0.5).float()
    def birlestir(self, l, A, v): return A @ v

    def kos(self, ids, mod="ann", T=32, siz="yok", alt=0.9, atis=1.0, mlp=True, hizli=False, kayit=None, ist=None, kapi=None, tek=False, blok=None, son=None):
        """tek: tokens do not see each other; each one is processed at position 1 with only the start token and itself.
        blok: piece number of each token; pieces do not see each other, and the shared head marked -1 (start token, example questions if any) is visible to all (same as running them separately).
        son: word scores are computed only for these positions."""
        w, c, n, g = self.w, self.c, len(ids), torch.Generator().manual_seed(0); self.blok = blok
        E = w["model.embed_tokens.weight"]; h = E[ids.to(E.device)]
        kon = torch.arange(n).clamp(max=1) if tek else torch.arange(n)
        if blok is not None: bas = int((blok == -1).sum()); kon = torch.tensor([i if i < bas else bas + int((blok[bas:i] == blok[i]).sum()) for i in range(n)])
        aci = kon[:, None] * self.frek[None]; aci = torch.cat([aci, aci], -1)
        kh, qh = c["num_key_value_heads"], c["num_attention_heads"]
        don = lambda x: torch.cat([-x[..., self.hd // 2:], x[..., :self.hd // 2]], -1)
        for l in range(self.L):
            p, d = f"model.layers.{l}.", self.cih[l]; h = h.to(d)
            co, si = aci.cos().to(d, self.tip), aci.sin().to(d, self.tip)
            x = self.rms(p + "input_layernorm", h)
            q, k, v = (F.linear(x, w[p + f"self_attn.{a}_proj.weight"]).view(n, -1, self.hd) for a in "qkv")
            q, k = self.rms(p + "self_attn.q_norm", q).transpose(0, 1), self.rms(p + "self_attn.k_norm", k).transpose(0, 1)
            q, k = q * co + don(q) * si, k * co + don(k) * si
            k, v = (t.repeat_interleave(qh // kh, 0) for t in (k, v.transpose(0, 1)))
            # --- transformer: relation map
            A = self.karsilastir(l, q, k)
            A = A.masked_fill(torch.ones(n, n, dtype=torch.bool, device=d).triu(1), -math.inf)
            if tek:
                gor = torch.eye(n, dtype=torch.bool, device=d); gor[:, 0] = True; A = A.masked_fill(~gor, -math.inf)
            if blok is not None:
                gor = ((blok[:, None] == blok[None]) | (blok[None] == -1)).to(d); A = A.masked_fill(~gor, -math.inf)
            A = A.softmax(-1)
            v = v.float()
            if mod == "ann":
                va = getattr(self, "vadim", None)                          # attention spikes: one step per channel, 16-bit graded
                if va: v = self.yuvarla(v / va[l][0]).clamp(-32767, 32767) * va[l][0]
                o = self.birlestir(l, A, v)
                if va: o = self.yuvarla(o / va[l][1]).clamp(-32767, 32767) * va[l][1]
                if kayit is not None:
                    kayit.setdefault(f"{l}.v", []).append(v.abs().amax(1, keepdim=True)); kayit.setdefault(f"{l}.o", []).append(o.abs().amax(1, keepdim=True)); kayit.setdefault(f"{l}.vt", []).append(v[:, 1:].abs().median(1, keepdim=True).values); kayit.setdefault(f"{l}.ot", []).append(o[:, 1:].abs().median(1, keepdim=True).values)
            else:
                e = self.olcek[f"{l}.v"]
                lam = 1.0
                if siz != "yok":
                    y = F.normalize(x.float(), dim=-1); b = (y @ y.T).clamp(min=0)
                    b[:, 0] = 0; b.fill_diagonal_(0)                       # the start token and the word itself are not counted
                    yak = (A * b).sum(-1); yak = yak / yak.amax(1, keepdim=True).clamp(min=1e-6)
                    lam = alt + (1 - alt) * yak
                    if siz == "sabit": lam = lam[:, 1:].mean(1, keepdim=True).expand(-1, n).clone()
                    if siz == "karisik": lam = torch.cat([lam[:, :1], lam[:, 1:][:, torch.randperm(n - 1, generator=g).to(d)]], 1)
                    lam[:, 0] = 1.0
                    if ist is not None: ist.setdefault("siz", []).append(lam[:, 1:].mean().item())
                    lam = lam[..., None]
                if hizli:
                    o = formul(A @ formul(v / e, T), T, None if siz == "yok" else lam) * e
                else:
                  sv = []; lif(lambda t: v / e, T, 1.0, atis, sv)            # V neurons produce spikes
                  o = lif(lambda t: A @ sv[t], T, lam, atis) * e             # probability = synapse weight
                  if ist is not None: ist.setdefault("spk", []).append(torch.stack(sv).abs().mean().item() * T)
            h = h + F.linear(o.to(self.tip).transpose(0, 1).reshape(n, -1), w[p + "self_attn.o_proj.weight"])
            x = self.rms(p + "post_attention_layernorm", h)
            g1, u1 = F.silu(F.linear(x, w[p + "mlp.gate_proj.weight"])), F.linear(x, w[p + "mlp.up_proj.weight"])
            a = g1 * u1
            if kapi is not None: a = kapi(l, x, g1, u1, a)
            if mod == "ann":
                if kayit is not None:
                    y = a.float().abs(); kayit.setdefault(f"{l}.a", []).append(torch.stack([y[0], y[1:].amax(0)]))
            elif mlp:
                e = self.olcek[f"{l}.a"]; e = torch.cat([e[:1], e[1:].expand(n - 1, -1)])
                a = ((formul(a.float() / e, T) if hizli else lif(lambda t: a.float() / e, T, 1.0, atis)) * e).to(self.tip)
            h = h + F.linear(a, w[p + "mlp.down_proj.weight"])
        h = h if son is None else h[son]
        return F.linear(self.rms("model.norm", h), w.get("lm_head.weight", E)).float()

    def kalibre(self, parcalar, pay=1.2):
        kayit = {}
        for q in parcalar: self.kos(q, kayit=kayit)
        self.olcek = {}
        for k, v in kayit.items():
            m = torch.stack(v).amax(0) * pay
            self.olcek[k] = torch.where(m > 0, m, m[m > 0].median())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--veri", default="."); ap.add_argument("--kal", type=int, default=12)
    ap.add_argument("--test", type=int, default=2); ap.add_argument("--uzunluk", type=int, default=256)
    ap.add_argument("--is_parcacigi", type=int, default=0); ap.add_argument("--deney", nargs="+", required=True, help="siz:alt:T:atis:mlp:hizli")
    a = ap.parse_args()
    if a.is_parcacigi: torch.set_num_threads(a.is_parcacigi)
    m = Hibrit(a.model)
    al = lambda b, r, n: parcala(m, wiki("wikimedia/wikipedia", "20231101.tr", "train", b, max(r, n * 8), a.veri), a.uzunluk, n)
    m.kalibre(al(1000, 200, a.kal)); test = al(200000, 100, a.test)
    m.kos(test[0]); t = time.time(); ref = [m.kos(p) for p in test]; print(f"transformer süresi {time.time() - t:.1f}s"); kl = lambda z, p: F.cross_entropy(z[1:-1], p[2:].to(z.device)).item() / len(test)
    print(f"transformer ppl {math.exp(sum(kl(z, p) for z, p in zip(ref, test))):.1f}", flush=True)
    for s in a.deney:
        siz, alt, T, atis, mlp, hz = s.split(":"); t = time.time(); ist = {}; k = u = 0
        for p, r in zip(test, ref):
            z = m.kos(p, "snn", int(T), siz, float(alt), float(atis), mlp == "1", hz == "1", ist=ist)
            k += kl(z, p); u += (z[1:].argmax(-1) == r[1:].argmax(-1)).float().mean().item() / len(test)
        ort = f"ort sızıntı {sum(ist['siz']) / len(ist['siz']):.4f}" if "siz" in ist else "sızıntı yok (1.0)"
        print(f"{siz:8s} alt={alt:5s} T={T:3s} atış={atis} mlp={mlp} | ppl {math.exp(min(k, 50)):9.1f} uyum %{100 * u:.0f} | {ort} | {'FORMÜL' if hz == '1' else 'döngü '} {time.time() - t:.1f}s", flush=True)
