"""End-to-end sentence generation (CPU, with KV cache): transformer float32 / transformer 8-bit / hybrid SNN 8-bit (MLP and attention)."""
import argparse, sys, time
import numpy as np, torch
import torch.nn.functional as F
from zaman import Zaman as SNN
from cekirdek_hizli import mlp_g, carp_g, int8_g, akim, int8, set_num_threads
sys.stdout.reconfigure(encoding="utf-8")
ap = argparse.ArgumentParser(); ap.add_argument("istem", nargs="*", default=["The capital of Turkey is", "Türkiye'nin en kalabalık şehri", "The human heart pumps", "Bugün hava çok güzel, bu yüzden"]); ap.add_argument("--model", required=True)
ap.add_argument("--hazirlik", required=True); ap.add_argument("--butce", type=float, default=0.8); ap.add_argument("--uzunluk", type=int, default=30); ap.add_argument("--n", type=int, default=4)
a = ap.parse_args(); torch.set_num_threads(a.n); set_num_threads(a.n); m = SNN(a.model); m.hazir(a.hazirlik, [f"e{a.butce}"], agirlik=False); w, c = m.w, m.c
wl = lambda l, q: w[f"model.layers.{l}.mlp.{q}_proj.weight"]; H, kh, qh = c["hidden_size"], c["num_key_value_heads"], c["num_attention_heads"]
K = [[int8_g(np.ascontiguousarray(z.numpy())) for z in (wl(l, "gate"), wl(l, "up"), wl(l, "down").T)] for l in range(m.L)]; tam = np.zeros((a.n, H), np.float32); bir = np.ones(m.M, np.float32)
va, m.vadim = m.vadim, None
Q = [{q: int8_g(np.ascontiguousarray(w[f"model.layers.{l}.self_attn.{q}_proj.weight"].numpy())) for q in "qkvo"} for l in range(m.L)]
m.giris_darbeli((0.001, 0.0001)); gir, m.xa = m.xa, None; fl = [-a.butce] * m.L; ag = [m.E[l][4].numpy() for l in range(m.L)]; ad = [m.adim(l, 0.003).numpy().astype(np.float32) for l in range(m.L)]
bg = [None if f >= 1 else (*int8(np.ascontiguousarray(m.E[l][0].T.numpy())), m.E[l][1].numpy(), *int8(np.ascontiguousarray(m.B[f, l][2].numpy())), m.B[f, l][1].numpy()) for l, f in enumerate(fl)]
def mlp_(mod, l, x, ilk):
    if mod == "ann" or ilk: return F.linear(F.silu(F.linear(x, wl(l, "gate"))) * F.linear(x, wl(l, "up")), wl(l, "down"))
    (G, sg), (U, su), (D, sd) = K[l]; y = x.numpy(); snn = mod in ("snn", "zaman")
    r = mlp_g(G, U, D, sg, su, sd, y, ag[l], m.esik[fl[l], l] if snn and fl[l] < 1 else -1.0, ad[l] if snn else -bir, tam)
    if snn and bg[l] is not None: r += akim(*bg[l], y)
    return torch.from_numpy(r)
don = lambda x: torch.cat([-x[..., m.hd // 2:], x[..., :m.hd // 2]], -1)
def uret(istem, mod):
    ids = [c["bos_token_id"]] + m.kodla(istem); n0 = len(ids); KV = [None] * m.L; s = dict(mlp=0.0, att=0.0, son=0.0); E = w["model.embed_tokens.weight"]; i = 0
    while len(ids) < n0 + a.uzunluk:
        h = E[ids[i]]; q_ = i * m.frek; q_ = torch.cat([q_, q_]); co, si = q_.cos(), q_.sin(); say = i > 1
        for l in range(m.L):
            t = time.perf_counter(); p = f"model.layers.{l}."; x = m.rms(p + "input_layernorm", h); darbeli = mod in ("snn", "zaman") and i > 0
            if mod == "zaman" and i > 0: x = (x / gir["a", l]).round() * gir["a", l]        # loop-free shortcut of the time code
            bit = mod != "ann" and i > 0; car = (lambda z, y: torch.from_numpy(carp_g(*Q[l][z], y.numpy()))) if bit else (lambda z, y: F.linear(y, w[p + f"self_attn.{z}_proj.weight"]))
            q, k, v = (car(z, x).view(-1, 1, m.hd) for z in "qkv")
            q, k = m.rms(p + "self_attn.q_norm", q), m.rms(p + "self_attn.k_norm", k); q, k = q * co + don(q) * si, k * co + don(k) * si
            if darbeli: s_ = va[l][0][::qh // kh]; v = (v / s_).round().clamp(-32767, 32767) * s_
            KV[l] = (k, v) if KV[l] is None else (torch.cat([KV[l][0], k], 1), torch.cat([KV[l][1], v], 1)); k, v = (z.repeat_interleave(qh // kh, 0) for z in KV[l])
            o = F.scaled_dot_product_attention(q[None], k[None], v[None])[0]
            if darbeli: o = (o / va[l][1]).round().clamp(-32767, 32767) * va[l][1]
            h = h + car("o", o.reshape(-1).contiguous())
            t2 = time.perf_counter(); x = m.rms(p + "post_attention_layernorm", h)
            if mod == "zaman" and i > 0: x = (x / gir["m", l]).round() * gir["m", l]
            h = h + mlp_(mod, l, x, i == 0); t3 = time.perf_counter()
            if say: s["att"] += t2 - t; s["mlp"] += t3 - t2
        i += 1
        if i == len(ids):
            t = time.perf_counter(); ids.append(int(F.linear(m.rms("model.norm", h), w.get("lm_head.weight", E)).argmax())); s["son"] += time.perf_counter() - t
    ad_, so = len(ids) - 3, a.uzunluk; return m.tok.decode(ids[n0:]), 1000 * s["mlp"] / ad_, 1000 * s["att"] / ad_, 1000 * s["son"] / so
uret(a.istem[0], "zaman"); top = {}
for s in a.istem:
    print(f"\n{s!r}")
    for mod, ad_ in (("ann", "transformer float32"), ("int8", "transformer 8 bit"), ("snn", "hibrit SNN 8 bit"), ("zaman", "zaman kodlu SNN")):
        y, *z = uret(s, mod); top.setdefault(ad_, []).append(z); print(f"  {ad_:20s}: {y!r}", flush=True)
print("\nms/token (ortalama)      MLP  attention  MLP+attention  çıktı katmanı")
for k, v in top.items(): v = np.mean(v, 0); print(f"  {k:20s} {v[0]:6.1f} {v[1]:10.1f} {v[0] + v[1]:14.1f} {v[2]:14.1f}")
