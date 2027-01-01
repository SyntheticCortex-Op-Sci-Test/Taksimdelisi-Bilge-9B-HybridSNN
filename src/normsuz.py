"""Normalizasyonu atmak (2_GUN.md, bölüm 4). Fikir: Baran Akyol. Eğitim yok; ölçüm verisi modelin kendi yazdığı metin (kelime.py: kendi_metni).
  sabit   normalizasyon yok: büyüklük, önceden ölçülmüş tek bir sayıdır ve ağırlığın içine katılır; çalışırken hiçbir şey hesaplanmaz
  taşma   gerçek metinde ilk kelimenin yükü tipiğin yüzlerce katı olabiliyor: yalnızca taşan kelimede enerji nöronu çalışır (--tasma 40)
  pay     enerji yeniden hesaplanmaz: en son hesaplanan enerji nöronunun değeri kullanılır (oran önceden ölçülmüş sabit)
Yerler: a = attention girişi, m = MLP girişi, q ve k = attention içi. Başlangıç tokenı her zaman sabittir, bir kez hesaplanıp saklanır."""
import argparse, json, math, time, torch
import torch.nn.functional as F
from bilge_yol import wiki, parcala
from hibrit_snn import Hibrit
from kelime import kendi_metni
from soru import sinav, yeni_sorular
torch.set_grad_enabled(False); YER = dict(a="input_layernorm", m="post_attention_layernorm", q="self_attn.q_norm", k="self_attn.k_norm")

class Normsuz(Hibrit):
    kural = {}; c_ = {}; tasma = 0; tas = []; b_ = None; son_ = None; say = None
    def yer(self, ad): p = ad.split("."); return None if p[1] != "layers" else (int(p[2]), {"input_layernorm": "a", "post_attention_layernorm": "m", "q_norm": "q", "k_norm": "k"}[p[-1]])
    def rms(self, ad, x):
        s = self.yer(ad); k = self.kural.get(s)
        if self.b_ is not None and s: self.b_[s] = x.float().pow(2).mean(-1).clamp(min=1e-12).sqrt()
        if k is None:
            if s and s[1] in "am": self.son_ = (s, x.float().pow(2).mean(-1, keepdim=True).sqrt())
            if self.say is not None and s: self.say.add(s)
            return super().rms(ad, x)
        b = self.c_[s][..., None] if k == "sabit" else self.son_[1] * (self.c_[s] / self.c_[self.son_[0]])
        if self.tasma and s[1] in "am":                                           # taşma nöronu: en güçlü kanal tipik büyüklüğün `tasma` katını aşarsa enerji nöronu o kelime için çalışır
            f = x[1:].float().abs().amax(-1, keepdim=True) > self.tasma * self.c_[s]; self.tas.append(float(f.float().mean())); b = b.expand(len(x), 1).clone(); b[1:] = torch.where(f, x[1:].float().pow(2).mean(-1, keepdim=True).sqrt(), b[1:])
        y = (x.float() / b).to(x.dtype) * self.w[ad + ".weight"]; y[0] = super().rms(ad, x[:1])[0]; return y
    def kalibre(self, P):
        D = {}
        for p in P:
            self.b_ = {}; self.kos(p)
            for s, b in self.b_.items(): D.setdefault(s, []).append(b[1:].log())
        self.b_ = None; self.c_ = {s: torch.cat(v).mean(0).exp() for s, v in D.items()}; self.oyn = {s: float(torch.cat(v).std(0).mean()) for s, v in D.items()}      # oynama: tokenlar arası log büyüklük farkı
    def ileri(self, ids, h=None, l0=0, sakla=None):
        """kos'un sade hâli; istenen katmandan başlar (tek yer değiştiren denemelerde öncesi yeniden hesaplanmaz)"""
        w, n = self.w, len(ids); E = w["model.embed_tokens.weight"]; h = E[ids] if h is None else h; a = torch.arange(n)[:, None] * self.frek[None]; a = torch.cat([a, a], -1); co, si = a.cos(), a.sin(); d = lambda x: torch.cat([-x[..., self.hd // 2:], x[..., :self.hd // 2]], -1); y = self.c["num_attention_heads"] // self.c["num_key_value_heads"]
        for l in range(l0, self.L):
            if sakla is not None: sakla.append((h, self.son_))
            p = f"model.layers.{l}."; x = self.rms(p + "input_layernorm", h); q, k, v = (F.linear(x, w[p + f"self_attn.{z}_proj.weight"]).view(n, -1, self.hd) for z in "qkv"); q, k = self.rms(p + "self_attn.q_norm", q).transpose(0, 1), self.rms(p + "self_attn.k_norm", k).transpose(0, 1); q, k = q * co + d(q) * si, k * co + d(k) * si
            o = F.scaled_dot_product_attention(q[None], k.repeat_interleave(y, 0)[None], v.transpose(0, 1).repeat_interleave(y, 0)[None], is_causal=True)[0]; h = h + F.linear(o.transpose(0, 1).reshape(n, -1), w[p + "self_attn.o_proj.weight"]); x = self.rms(p + "post_attention_layernorm", h); h = h + F.linear(F.silu(F.linear(x, w[p + "mlp.gate_proj.weight"])) * F.linear(x, w[p + "mlp.up_proj.weight"]), w[p + "mlp.down_proj.weight"])
        return F.linear(self.rms("model.norm", h[1:]), w.get("lm_head.weight", E)).float().log_softmax(-1)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--mod", choices=["tek", "birlikte"], required=True); ap.add_argument("--model", required=True); ap.add_argument("--veri", default="."); ap.add_argument("--uz", type=int, default=160); ap.add_argument("--parca", type=int, default=4); ap.add_argument("--deney", nargs="+", default=[]); ap.add_argument("--soru_adim", type=int, default=3); ap.add_argument("--tasma", type=float, default=0); a = ap.parse_args(); torch.set_num_threads(4); t0 = time.time()
    m = Normsuz(a.model); KM = list(kendi_metni(m, a.veri + "/kendi_metni06.pt")); m.kalibre(KM[:4]); yol = a.veri + "/normsuz06.json"
    if a.mod == "tek":
        p = KM[6][:a.uz]; sk = []; r = m.ileri(p, sakla=sk); P = r.exp(); R = {}; kl = lambda z: float((P * (r - z)).sum(-1).mean())
        for l in range(m.L):
            for y in "amqk":
                for ku in ("sabit", "pay") if y in "am" and (l or y == "m") else ("sabit",):
                    m.kural = {(l, y): ku}; h, m.son_ = sk[l]; R[f"{l}{y}:{ku}"] = kl(m.ileri(p, h, l))
        json.dump(R, open(yol, "w"), indent=1); print(f"{time.time() - t0:.0f}s\nTek tek atınca modelin tahminindeki sapma (KL, küçük iyi); oynama = büyüklüğün tokenlar arasında yüzde kaç değiştiği")
        for y, ad in (("a", "attention girişi"), ("m", "MLP girişi"), ("q", "Q"), ("k", "K")):
            for ku in ("sabit", "pay"):
                v = [R.get(f"{l}{y}:{ku}") for l in range(m.L)]
                if any(x is not None for x in v): print(f"  {ad:17s} {ku:5s} " + " ".join("  -  " if x is None else f"{x:5.3f}" for x in v))
            print(f"  {'':17s} oyn.% " + " ".join(f"{100 * m.oyn[l, y]:5.0f}" for l in range(m.L)))
        raise SystemExit
    m.tasma = a.tasma; R = json.load(open(yol)); T = parcala(m, wiki("wikimedia/wikipedia", "20231101.tr", "train", 200000, 248, a.veri), 256, a.parca); S = yeni_sorular()[::a.soru_adim] if a.soru_adim else []
    def metin():
        k, z = [], []
        for p in T: y = m.kos(p); k.append(F.cross_entropy(y[:-1], p[1:]).item()); z.append(y.argmax(-1))
        return k, z
    m.kural = {}; k0, z0 = metin(); bil = [x[2] for x in sinav(m, S=S)] if S else []; print(f"orijinal perplexity {math.exp(sum(k0) / len(k0)):.2f}, bilinen {sum(bil)}/{len(S)} | {time.time() - t0:.0f}s", flush=True)
    for d in a.deney:                                                            # tür[-yerler]:kaç yer, örn. sabit-aq:40   (tür: sabit, pay veya iyi = ikisinden az zararlı olan)
        tur, n = d.split(":"); n = int(n); en = {}; tur, *yl = tur.split("-"); yl = yl[0] if yl else "amqk"
        for s, v in R.items():
            y, ku = s.split(":")
            if tur in (ku, "iyi") and y[-1] in yl and v < en.get(y, (9e9,))[0]: en[y] = (v, ku)
        sec = sorted(en.items(), key=lambda x: x[1][0])[:n]; m.kural = {(int(y[:-1]), y[-1]): ku for y, (_, ku) in sec}; t = time.time(); m.say, m.tas = set(), []; k, z = metin(); f = torch.tensor(k) - torch.tensor(k0); u = sum((x == y).float().mean().item() for x, y in zip(z, z0)) / len(z)
        kor = f" | bilinen cevap %{100 * sum(x[2] for x, b in zip(sinav(m, S=S, hangi=bil), bil) if b) / sum(bil):5.1f}" if S else ""; say = {q: sum(1 for x in m.kural if x[1] == q) for q in "amqk"}
        print(f"  {d:12s} | 112 yerin {len(sec):3d}'inde normalizasyon yok (giriş {say['a']}, MLP {say['m']}, Q {say['q']}, K {say['k']}; hiç hesapsız {sum(v == 'sabit' for v in m.kural.values())}) | kayıp %{100 * (math.exp(min(20, f.mean())) - 1):8.1f} (±{200 * f.std().item() / len(f) ** 0.5:.1f}) | aynı token %{100 * u:3.0f}{kor} | taşan kelime %{100 * sum(m.tas) / max(1, len(m.tas)):.2f} | {time.time() - t:.0f}s", flush=True)
