"""When the neurons of one language are closed, does the model switch to the other? Unseen Wikipedia sentence starts, greedy generation."""
import argparse, json, os, re, time
import torch
import torch.nn.functional as F
from bilge_yol import Qwen3, wiki, parcala

TR = set("ve bir bu için ile olarak da de olan en çok daha gibi sonra kadar ise ancak ya tarafından olduğu yılında arasında o ne her içinde üzerinde ilk iki göre veya hem ama değil var sadece".split())
EN = set("the of and to in is was a for as by with on that it from at an are his were which be he this had has also not or their its but they first been who have she her you i".split())

def dil(s):
    k = re.findall(r"[^\W\d_]+", s.replace("İ", "i").lower())
    t = sum(w in TR or bool(re.search("[ığşçöü]", w)) for w in k); e = sum(w in EN for w in k)
    return "tr" if t >= 2 and t > 1.5 * e else "en" if e >= 2 and e > 1.5 * t else "belirsiz"

def ileri(m, ids, kapali):
    """Runs prompts of the same length together; scores of the last position. Neurons at position 0 are not closed."""
    w, c = m.w, m.c; B, n = ids.shape; E = w["model.embed_tokens.weight"]; h = E[ids.to(E.device)]
    a = torch.arange(n)[:, None] * m.frek[None]; a = torch.cat([a, a], -1)
    kh, qh = c["num_key_value_heads"], c["num_attention_heads"]
    don = lambda x: torch.cat([-x[..., m.hd // 2:], x[..., :m.hd // 2]], -1)
    for l in range(m.L):
        p, d = f"model.layers.{l}.", m.cih[l]; h = h.to(d); co, si = a.cos().to(d, m.tip), a.sin().to(d, m.tip)
        x = m.rms(p + "input_layernorm", h)
        q, k, v = (F.linear(x, w[p + f"self_attn.{z}_proj.weight"]).view(B, n, -1, m.hd) for z in "qkv")
        q, k = m.rms(p + "self_attn.q_norm", q).transpose(1, 2), m.rms(p + "self_attn.k_norm", k).transpose(1, 2)
        q, k = q * co + don(q) * si, k * co + don(k) * si
        k, v = (t.repeat_interleave(qh // kh, 1) for t in (k, v.transpose(1, 2)))
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, n, -1)
        h = h + F.linear(o, w[p + "self_attn.o_proj.weight"])
        x = m.rms(p + "post_attention_layernorm", h)
        y = F.silu(F.linear(x, w[p + "mlp.gate_proj.weight"])) * F.linear(x, w[p + "mlp.up_proj.weight"])
        if kapali is not None: y[:, 1:] = y[:, 1:].masked_fill(kapali[l], 0)
        h = h + F.linear(y, w[p + "mlp.down_proj.weight"])
    return F.linear(m.rms("model.norm", h[:, -1]), w.get("lm_head.weight", E)).float()

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--veri", default=".")
    ap.add_argument("--kal", type=int, default=60); ap.add_argument("--cumle", type=int, default=100); ap.add_argument("--uret", type=int, default=24)
    ap.add_argument("--oran", default="1,3"); a = ap.parse_args(); m = Qwen3(a.model)
    al = lambda d, b, r: wiki("wikimedia/wikipedia", f"20231101.{d}", "train", b, r, a.veri)
    onem = {}
    for d in ("tr", "en"):      # same selection as in dil_noron.py
        top = [torch.zeros(m.M, device=c) for c in m.cih]
        def kaydet(l, x): top[l] += x[1:].float().abs().sum(0); return x
        for p in parcala(m, al(d, 1000, max(100, a.kal * 8)), 256, a.kal): m.calistir(p, kaydet)
        t = [t * m.w[f"model.layers.{l}.mlp.down_proj.weight"].float().norm(dim=0) for l, t in enumerate(top)]
        onem[d] = torch.stack([(x / x.sum()).cpu() for x in t])
    fark, g = onem["tr"] - onem["en"], torch.Generator().manual_seed(0)
    torch.save(fark, os.path.join(a.veri, "dil_haritasi_" + os.path.basename(os.path.normpath(a.model)) + ".pt"))      # [layer, neuron]: + Turkish, - English
    def maske(ad, o):
        k = int(m.L * m.M * o / 100)
        q = lambda p: torch.zeros(m.L * m.M, dtype=torch.bool).index_fill_(0, p.flatten().topk(k).indices, True).view(m.L, m.M)
        if ad != "rastgele": return q(fark if ad == "türkçe" else -fark)
        s = q(-fark).sum(1); r = torch.zeros(m.L, m.M, dtype=torch.bool)
        for l in range(m.L): r[l, torch.randperm(m.M, generator=g)[:s[l]]] = True
        return r
    ist, gercek = {}, {}
    for d in ("tr", "en"):      # 12 tokens from the second sentence of each article; its real continuation tests the language detector
        ist[d], gercek[d] = [], []
        for s in al(d, 300000, a.cumle * 4).split("\n\n"):
            b = s.split(". ", 1)
            if len(ist[d]) < a.cumle and len(b) == 2 and dil(b[1][:200]) == d:
                i = m.kodla(b[1])
                if len(i) >= 12 + a.uret: ist[d].append([m.c["bos_token_id"]] + i[:12]); gercek[d].append(m.tok.decode(i[12:12 + a.uret]))
        s = [dil(x) for x in gercek[d]]; print(f"dil ölçeri, gerçek {d} metin: {len(s)} cümle, tr {s.count('tr')} en {s.count('en')} belirsiz {s.count('belirsiz')}", flush=True)
    kayit = {}
    for ad, o in [("hiçbiri", 0)] + [(x, float(y)) for y in a.oran.split(",") for x in ("türkçe", "ingilizce", "rastgele")]:
        q = None if ad == "hiçbiri" else [r.to(c) for r, c in zip(maske(ad, o), m.cih)]; t0 = time.time(); sat = []
        for d in ("en", "tr"):
            ids = torch.tensor(ist[d]); n = ids.shape[1]
            for _ in range(a.uret): ids = torch.cat([ids, ileri(m, ids, q).argmax(-1).cpu()[:, None]], 1)
            c = [m.tok.decode(x) for x in ids[:, n:].tolist()]; s = [dil(x) for x in c]
            kayit[f"{ad}|{o}|{d}"] = [(m.tok.decode(x), y, z) for x, y, z in zip(ids[:, 1:n].tolist(), c, s)]
            sat.append(f"{d} istem → tr {s.count('tr'):3d} en {s.count('en'):3d} belirsiz {s.count('belirsiz'):3d}")
        print(f"kapatılan %{o:<3g} {ad:10s}| " + " | ".join(sat) + f" ({time.time() - t0:.0f}s)", flush=True)
    json.dump(kayit, open(os.path.join(a.veri, "dil_degistirme_" + os.path.basename(os.path.normpath(a.model)) + ".json"), "w", encoding="utf-8"), ensure_ascii=False, indent=0)
