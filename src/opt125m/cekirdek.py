"""OPT-125M's own forward pass + its training-free SNN counterpart.

Modes
  ann    : original transformer
  kopya  : weights are copied as they are, the threshold of every neuron is 1 (no calibration)
  mlp    : 36,864 MLP neurons spike, attention is original
  tam    : MLP + Q/K/V neurons + the signals entering them spike
No weights are trained in any mode. Softmax, the Q.K product and LayerNorm are numerical in every mode.
"""
import math, os, warnings
warnings.filterwarnings("ignore")
import torch
import torch.nn.functional as F
from tokenizers import ByteLevelBPETokenizer

VERI = os.environ.get("SNN_VERI", os.path.join(os.path.expanduser("~"), ".cache", "snn-deneme"))
KATMAN, BOYUT, KAFA, MLP = 12, 768, 12, 3072


def darbe_isaretsiz(akim_fn, T, esik):
    """Integrate-and-fire: collect potential, send 1 spike when it passes the threshold, subtract the threshold."""
    I = akim_fn(0)
    V = (esik * 0.5).expand_as(I).clone()
    sayac = torch.zeros_like(I)
    for t in range(T):
        V += I if t == 0 else akim_fn(t)
        s = (V >= esik).to(V.dtype)
        V.addcmul_(s, esik, value=-1)
        sayac += s
    return sayac


def darbe_isaretli(x, T, esik):
    """A neuron that can send +1 / -1 spikes. Returns the spikes of every step: [T, ...]"""
    V = torch.zeros_like(x)
    cikis = []
    for _ in range(T):
        V = V + x
        s = (V >= esik / 2).float() - (V <= -esik / 2).float()
        V = V - s * esik
        cikis.append(s)
    return torch.stack(cikis)


class Model:
    def __init__(self):
        sd = torch.load(os.path.join(VERI, "pytorch_model.bin"), weights_only=True, map_location="cpu")
        self.w = {k.replace("model.decoder.", ""): v.float() for k, v in sd.items() if k != "lm_head.weight"}
        self.tok = ByteLevelBPETokenizer(os.path.join(VERI, "vocab.json"), os.path.join(VERI, "merges.txt"))
        self.esik = None

    def kodla(self, metin):
        return torch.tensor([2] + self.tok.encode(metin).ids)

    def coz(self, ids):
        return self.tok.decode([int(i) for i in ids if int(i) > 3])

    def lin(self, ad, x):
        return F.linear(x, self.w[ad + ".weight"], self.w[ad + ".bias"])

    def norm(self, ad, x):
        return F.layer_norm(x, (BOYUT,), self.w[ad + ".weight"], self.w[ad + ".bias"])

    def attention(self, q, k, v):
        n = q.shape[0]
        q, k, v = (a.view(n, KAFA, -1).transpose(0, 1) for a in (q, k, v))
        o = F.scaled_dot_product_attention(q[None], k[None], v[None], is_causal=True)[0]
        return o.transpose(0, 1).reshape(n, BOYUT)

    def calistir(self, ids, mod="ann", T=32, maske=None, dolgu=None, kayit=None, ist=None, son=False):
        """maske: [12,3072] neurons defined in the SNN. dolgu: constant value of an undefined neuron (0 if missing)."""
        n = len(ids)
        h = self.w["embed_tokens.weight"][ids] + self.w["embed_positions.weight"][torch.arange(n) + 2]
        for l in range(KATMAN):
            p = f"layers.{l}."
            x = self.norm(p + "self_attn_layer_norm", h)
            h = h + self.lin(p + "self_attn.out_proj", self._attn(p, l, x, mod, T, kayit, ist))
            x = self.norm(p + "final_layer_norm", h)
            a = self._mlp(p, l, x, mod, T, kayit, ist)
            if maske is not None:
                bos = torch.zeros(()) if dolgu is None else torch.cat([dolgu[l][:1], dolgu[l][1:].expand(n - 1, -1)])
                a = torch.where(maske[l], a, bos)
            if kayit is not None and "a" in kayit:
                if a.requires_grad: a.retain_grad()
                kayit["a"].append(a); kayit["ln"].append(h)
            h = h + self.lin(p + "fc2", a)
        if son: h = h[-1:]
        h = self.norm("final_layer_norm", h)
        return h @ self.w["embed_tokens.weight"].T

    def _giris_darbe(self, x, T, esik, ist):
        s = darbe_isaretli(x, T, esik)
        if ist is not None: ist["giris_darbe"] = ist.get("giris_darbe", 0) + s.abs().sum().item()
        return s

    def _attn(self, p, l, x, mod, T, kayit, ist):
        ad = p + "self_attn."
        if mod != "tam":
            qkv = [self.lin(ad + c + "_proj", x) for c in "qkv"]
            if kayit is not None and "maks" in kayit:
                self._maks(kayit, f"{l}.x1", x)
                for c, y in zip("qkv", qkv): self._maks(kayit, f"{l}.{c}", y)
            return self.attention(*qkv)
        ex = self._esik(f"{l}.x1", len(x))
        s = self._giris_darbe(x, T, ex, ist)
        W = torch.cat([self.w[ad + c + "_proj.weight"] for c in "qkv"])
        b = torch.cat([self.w[ad + c + "_proj.bias"] for c in "qkv"])
        es = torch.cat([self._esik(f"{l}.{c}", len(x)) for c in "qkv"], 1)
        V, say = torch.zeros_like(es), torch.zeros_like(es)
        for t in range(T):
            V += F.linear(s[t] * ex, W, b)
            d = (V >= es / 2).to(V.dtype) - (V <= -es / 2).to(V.dtype)
            V.addcmul_(d, es, value=-1)
            say += d
        cik = (say * es / T).chunk(3, 1)
        return self.attention(*cik)

    def _mlp(self, p, l, x, mod, T, kayit, ist):
        if mod == "ann":
            a = F.relu(self.lin(p + "fc1", x))
            if kayit is not None and "maks" in kayit:
                self._maks(kayit, f"{l}.x2", x); self._maks(kayit, f"{l}.a", a)
                kayit["top"][l] += torch.stack([a[0] * (len(a) - 1), a[1:].sum(0)])
            if ist is not None: ist["relu_aktif"] = ist.get("relu_aktif", 0) + (a > 0).sum().item()
            return a
        if mod == "tam":
            es, ex = self._esik(f"{l}.a", len(x)), self._esik(f"{l}.x2", len(x))
            s = self._giris_darbe(x, T, ex, ist)
            say = darbe_isaretsiz(lambda t: self.lin(p + "fc1", s[t] * ex), T, es)
        else:
            es = torch.ones(MLP) if mod == "kopya" else self._esik(f"{l}.a", len(x))
            I = self.lin(p + "fc1", x)
            say = darbe_isaretsiz(lambda t: I, T, es)
        if ist is not None:
            ist["mlp_darbe"] = ist.get("mlp_darbe", 0) + say.sum().item()
            ist["mlp_atesleyen"] = ist.get("mlp_atesleyen", 0) + (say > 0).sum().item()
        return say * es / T

    @staticmethod
    def _maks(kayit, ad, x):
        # Row 0: the </s> position. No token comes before it, so it is a constant that does not depend on the prompt, but
        # its values can reach 238 times those of other positions; a shared threshold saturates.
        m = torch.stack([x[0].abs(), x[1:].abs().amax(0)])
        kayit["maks"][ad] = torch.maximum(kayit["maks"][ad], m) if ad in kayit["maks"] else m

    def _esik(self, ad, n):
        e = self.esik[ad]
        return torch.cat([e[:1], e[1:].expand(n - 1, -1)])

    def kalibre(self, parcalar, pay=1.5):
        """Not training: measures the largest value of every neuron on a few texts and uses it as the threshold."""
        kayit = {"maks": {}, "top": torch.zeros(KATMAN, 2, MLP)}
        for ids in parcalar: self.calistir(ids, kayit=kayit, son=True)
        self.esik = {}
        for ad, m in kayit["maks"].items():
            m = torch.stack([m[0], m[1] * pay])
            self.esik[ad] = torch.where(m > 0, m, m[1][m[1] > 0].median())
        self.ortalama = kayit["top"] / sum(len(i) - 1 for i in parcalar)

    def uret(self, ids, n=20, **kw):
        ids = ids.clone()
        for _ in range(n):
            y = self.calistir(ids, son=True, **kw)[0].argmax()
            ids = torch.cat([ids, y[None]])
        return ids

    def devre(self, ids):
        """Neuron importance for predicting the last token = |activation x gradient|. No weights are updated."""
        self.w["embed_tokens.weight"].requires_grad_(True)
        try:
            kayit = {"a": [], "ln": []}
            with torch.enable_grad():
                z = self.calistir(ids, kayit=kayit, son=True)[0]
                (z.max() - z.mean()).backward()
        finally:
            self.w["embed_tokens.weight"].requires_grad_(False)
            self.w["embed_tokens.weight"].grad = None
        a = torch.stack([k.detach() for k in kayit["a"]])
        g = torch.stack([k.grad for k in kayit["a"]])
        return (a * g).abs().sum(1), a, [k.detach() for k in kayit["ln"]]

    def baglantilar(self, onem, a, ln, k=200, adet=15):
        """Direct synapses between the chosen neurons (last position, through the residual)."""
        sec = torch.zeros(KATMAN * MLP, dtype=torch.bool)
        sec[onem.flatten().topk(k).indices] = True
        sec = sec.view(KATMAN, MLP)
        kenar = []
        for l2 in range(1, KATMAN):
            hedef = sec[l2].nonzero()[:, 0]
            if not len(hedef): continue
            h = ln[l2][-1]
            sig = (h.var(unbiased=False) + 1e-5).sqrt()
            W1 = self.w[f"layers.{l2}.fc1.weight"][hedef] * self.w[f"layers.{l2}.final_layer_norm.weight"] / sig
            for l1 in range(l2):
                kay = sec[l1].nonzero()[:, 0]
                if not len(kay): continue
                W2 = self.w[f"layers.{l1}.fc2.weight"][:, kay]
                w = W1 @ (W2 - W2.mean(0))
                etki = w * a[l1, -1, kay]
                for v, i in zip(*etki.flatten().abs().topk(min(adet, etki.numel()))):
                    j, m = divmod(int(i), len(kay))
                    kenar.append((float(etki[j, m]), float(w[j, m]), l1, int(kay[m]), l2, int(hedef[j])))
        return sec, sorted(kenar, key=lambda e: -abs(e[0]))[:adet]


def maske_yap(onem, k):
    m = torch.zeros(KATMAN * MLP, dtype=torch.bool)
    m[onem.flatten().topk(k).indices] = True
    return m.view(KATMAN, MLP)


def hazir_model(pay=1.5):
    m = Model()
    m.kalibre(parcala(m.kodla(metin("validation")), 32, 250), pay)   # short piece: so that positions at the start of a sentence are seen too
    return m


def metin(ad):
    with open(os.path.join(VERI, ad + ".txt"), encoding="utf-8") as f: return f.read()


def parcala(ids, uzunluk, adet, bas=0):
    ids = ids[1:]
    return [torch.cat([torch.tensor([2]), ids[bas + i * uzunluk: bas + (i + 1) * uzunluk]]) for i in range(adet)]


torch.set_grad_enabled(False)
