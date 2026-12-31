"""Finding a language-specific path and measuring a spiking MLP in a Qwen3-type model (Bilge-9B, Qwen3-0.6B). No training.

  python bilge_yol.py --model FOLDER --parca yol     # shared Turkish path, tested on unseen text
  python bilge_yol.py --model FOLDER --parca snn     # turn the MLP output neurons into spikes

The path keeps the same number of MLP neurons in every layer, so the result can be saved as a
standard Qwen3 model with a smaller intermediate_size.
The fixed token at the start of the text (position 0) does not depend on the prompt; it is assumed to come from the KV cache and is not pruned.
"""
import argparse, glob, json, os, time, urllib.request
import torch
import torch.nn.functional as F
from safetensors import safe_open
from tokenizers import Tokenizer

torch.set_grad_enabled(False)


class Qwen3:
    def __init__(self, klasor):
        self.c = c = json.load(open(os.path.join(klasor, "config.json"), encoding="utf-8"))
        self.tok = Tokenizer.from_file(os.path.join(klasor, "tokenizer.json"))
        self.L, self.M = c["num_hidden_layers"], c["intermediate_size"]
        g = torch.cuda.device_count() if torch.cuda.is_available() else 0
        self.tip = torch.bfloat16 if g else torch.float32
        self.cih = [f"cuda:{l * g // self.L}" if g else "cpu" for l in range(self.L)]
        self.w = {}
        for f in sorted(glob.glob(os.path.join(klasor, "*.safetensors"))):
            with safe_open(f, "pt") as s:
                for k in s.keys():
                    p = k.split(".")
                    d = self.cih[int(p[2])] if p[1] == "layers" else self.cih[0] if "embed" in k and not c["tie_word_embeddings"] else self.cih[-1]
                    self.w[k] = s.get_tensor(k).to(d, self.tip)
        th = c.get("rope_theta") or c["rope_parameters"]["rope_theta"]
        self.hd = c["head_dim"]
        self.frek = 1.0 / th ** (torch.arange(0, self.hd, 2).float() / self.hd)

    def kodla(self, s):
        return self.tok.encode(s, add_special_tokens=False).ids

    def rms(self, ad, x):
        y = x.float()
        return (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.c["rms_norm_eps"])).to(x.dtype) * self.w[ad + ".weight"]

    def calistir(self, ids, mlp):
        """mlp(l, a): a = SiLU(gate) * up, [token, neuron]; returns the modified a."""
        w, c, n = self.w, self.c, len(ids)
        E = w["model.embed_tokens.weight"]
        h = E[ids.to(E.device)]
        aci = torch.arange(n)[:, None] * self.frek[None]
        aci = torch.cat([aci, aci], -1)
        kh, qh = c["num_key_value_heads"], c["num_attention_heads"]
        don = lambda x: torch.cat([-x[..., self.hd // 2:], x[..., :self.hd // 2]], -1)
        for l in range(self.L):
            p, d = f"model.layers.{l}.", self.cih[l]
            h = h.to(d)
            co, si = aci.cos().to(d, self.tip), aci.sin().to(d, self.tip)
            x = self.rms(p + "input_layernorm", h)
            q, k, v = (F.linear(x, w[p + f"self_attn.{a}_proj.weight"]).view(n, -1, self.hd) for a in "qkv")
            q, k = self.rms(p + "self_attn.q_norm", q).transpose(0, 1), self.rms(p + "self_attn.k_norm", k).transpose(0, 1)
            q, k = q * co + don(q) * si, k * co + don(k) * si
            k, v = (t.repeat_interleave(qh // kh, 0) for t in (k, v.transpose(0, 1)))
            o = F.scaled_dot_product_attention(q[None], k[None], v[None], is_causal=True)[0]
            h = h + F.linear(o.transpose(0, 1).reshape(n, -1), w[p + "self_attn.o_proj.weight"])
            x = self.rms(p + "post_attention_layernorm", h)
            a = F.silu(F.linear(x, w[p + "mlp.gate_proj.weight"])) * F.linear(x, w[p + "mlp.up_proj.weight"])
            h = h + F.linear(mlp(l, a), w[p + "mlp.down_proj.weight"])
        h = self.rms("model.norm", h)
        return F.linear(h, w.get("lm_head.weight", E)).float()


def wiki(ad, ayar, bolum, bas, adet, klasor):
    """Downloads the text once, then reads it from disk."""
    yol = os.path.join(klasor, f"{ayar}_{bolum}_{bas}_{adet}.txt")
    if not os.path.exists(yol):
        t = []
        for o in range(bas, bas + adet, 50):
            u = (f"https://datasets-server.huggingface.co/rows?dataset={ad.replace('/', '%2F')}&config={ayar}"
                 f"&split={bolum}&offset={o}&length=50")
            for dene in range(6):
                try:
                    r = json.load(urllib.request.urlopen(u, timeout=60)); break
                except Exception as e:
                    if dene == 5: raise
                    time.sleep(5)
            t += [x["row"]["text"][:1500] for x in r["rows"]]
        with open(yol, "w", encoding="utf-8") as f: f.write("\n\n".join(t))
    with open(yol, encoding="utf-8") as f: return f.read()


def parcala(m, metin, uzunluk, adet):
    ids, b = m.kodla(metin), m.c["bos_token_id"]
    assert len(ids) >= uzunluk * adet, (len(ids), uzunluk * adet)
    return [torch.tensor([b] + ids[i * uzunluk:(i + 1) * uzunluk]) for i in range(adet)]


def olc(m, parcalar, ref, mlp):
    kayip, uyum, n = 0.0, 0.0, len(parcalar)
    for p, r in zip(parcalar, ref):
        z = m.calistir(p, mlp)
        kayip += F.cross_entropy(z[1:-1], p[2:].to(z.device)).item() / n
        uyum += (z[1:].argmax(-1).cpu() == r).float().mean().item() / n
    return 2.718281828 ** kayip, 100 * uyum


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--parca", choices=["yol", "snn"], required=True)
    ap.add_argument("--veri", default="."); ap.add_argument("--kal", type=int, default=24); ap.add_argument("--test", type=int, default=4)
    ap.add_argument("--uzunluk", type=int, default=256); ap.add_argument("--is_parcacigi", type=int, default=0)
    a = ap.parse_args()
    if a.is_parcacigi: torch.set_num_threads(a.is_parcacigi)
    t0 = time.time(); m = Qwen3(a.model)
    print(f"{m.L} katman x {m.M} nöron, yükleme {time.time() - t0:.0f}s", flush=True)
    tr = lambda bas, adet: wiki("wikimedia/wikipedia", "20231101.tr", "train", bas, adet, a.veri)
    kal = parcala(m, tr(1000, max(200, a.kal * 8)), a.uzunluk, a.kal)
    testler = {"tr": parcala(m, tr(200000, max(100, a.test * 8)), a.uzunluk, a.test),
               "en": parcala(m, wiki("Salesforce/wikitext", "wikitext-2-raw-v1", "test", 0, max(300, a.test * 25), a.veri), a.uzunluk, a.test)}
    ayni = lambda l, x: x
    ref = {k: [m.calistir(p, ayni)[1:].argmax(-1).cpu() for p in v] for k, v in testler.items()}
    for k in testler: print(f"tam model        {k}: ppl {olc(m, testler[k], ref[k], ayni)[0]:.1f}", flush=True)

    # neuron importance on Turkish text = mean |activation| x length of the output weight
    top = [torch.zeros(m.M, device=d) for d in m.cih]; maks = [torch.zeros(2, m.M, device=d) for d in m.cih]
    def kaydet(l, x):
        y = x.float().abs(); top[l] += y[1:].sum(0)
        maks[l] = torch.maximum(maks[l], torch.stack([y[0], y[1:].amax(0)])); return x
    for p in kal: m.calistir(p, kaydet)

    if a.parca == "yol":
        onem = [t * m.w[f"model.layers.{l}.mlp.down_proj.weight"].float().norm(dim=0) for l, t in enumerate(top)]
        g = torch.Generator().manual_seed(0)
        maskeler = {}
        for oran in (0.9, 0.75, 0.5, 0.25):
            k = int(m.M * oran)
            secim = {"türkçe yolu": [o.topk(k).indices for o in onem],
                     "rastgele": [torch.randperm(m.M, generator=g)[:k].to(o.device) for o in onem]}
            for ad, idx in secim.items():
                mk = [torch.zeros(m.M, device=o.device, dtype=torch.bool).index_fill_(0, i, True) for o, i in zip(onem, idx)]
                def buda(l, x):
                    y = x * mk[l]; y[0] = x[0]; return y
                s = {t: olc(m, testler[t], ref[t], buda) for t in testler}
                print(f"nöronların %{100 * oran:<3.0f} {ad:12s} | tr ppl {s['tr'][0]:9.1f} uyum %{s['tr'][1]:.0f} | en ppl {s['en'][0]:9.1f} uyum %{s['en'][1]:.0f}", flush=True)
                if ad != "rastgele": maskeler[str(oran)] = torch.stack([q.cpu() for q in mk])
        torch.save(maskeler, os.path.join(a.veri, "turkce_yolu.pt"))
    else:
        for T in (8, 32, 128):
            say = {"d": 0.0, "s": 0.0, "n": 0}
            def darbe(l, x):
                e = maks[l] * 1.5
                e = torch.where(e > 0, e, e[1][e[1] > 0].median())
                e = torch.cat([e[:1], e[1:].expand(len(x) - 1, -1)])
                y, V, c = x.float(), torch.zeros_like(e), torch.zeros_like(e)
                for _ in range(T):
                    V += y
                    s = (V >= e / 2).float() - (V <= -e / 2).float()
                    V.addcmul_(s, e, value=-1); c += s
                    say["d"] += s.abs().sum().item()
                say["s"] += (c == 0).sum().item(); say["n"] += c.numel()
                return (c * e / T).to(x.dtype)
            t = time.time(); r = olc(m, testler["tr"], ref["tr"], darbe)
            print(f"darbeli MLP T={T:<3d} | tr ppl {r[0]:7.1f} uyum %{r[1]:.0f} | nöron başına darbe {say['d'] / say['n']:.3f}, susan nöron %{100 * say['s'] / say['n']:.0f} ({time.time() - t:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
