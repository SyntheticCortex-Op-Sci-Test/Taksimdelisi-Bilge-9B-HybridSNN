"""Time-coded hybrid SNN: the integers of snn_bilge.py (the gains of quantization) are kept, but carried over time by +1/-1 spikes
instead of all at once. No training, no text.
  Sender:    V(0) = signal / 2^B;   if |V| >= 2/3, spike s = sign(V);   V <- 2 (V - s)        (threshold 1/2 at the last step)
  Receiver:  U <- U + effect(t) * sum_j( w_ij s_j(t) );   effect(t+1) = effect(t) / 2
A strong signal fires early, a weak one late; the effect of a late spike is halved every step. After B+1 steps U equals the integer computation.
Proximity: the charge of the receiving neuron in the first steps tells how close the input is to its gate point. A far neuron stops listening."""
import hashlib, json, math, os, time, torch
import torch.nn.functional as F
import hibrit_snn
from snn_bilge import SNN

def yuv(x): r = x.trunc(); return r + x.sign() * ((x - r).abs() >= 0.5)      # exact halves away from zero: identical to the firing rule of the neuron
def bitler(n):                      # signed spikes that do not fire in two neighbouring steps (NAF): plus and minus masks
    a = n.abs().int(); p, e = ((3 * a) & ~a) >> 1, (a & ~(3 * a)) >> 1; k = n < 0; return torch.where(k, e, p), torch.where(k, p, e)
def topla(x):                       # number of 1 bits
    x = x - ((x >> 1) & 0x55555555); x = (x & 0x33333333) + ((x >> 2) & 0x33333333); x = (x + (x >> 4)) & 0x0F0F0F0F; return ((x * 0x01010101) & 0xFFFFFFFF) >> 24
def darbe(n): p, e = bitler(n); return topla((p | e).long())
def kismi(n, b): p, e = bitler(n); return ((p >> b << b) - (e >> b << b)).float()      # what has been collected before the last b steps
def ates(v, B):                     # the real time loop
    v = v / 2 ** B
    for t in range(B + 1):
        th = 2 / 3 if t < B else 0.5; s = (v >= th).float() - (v <= -th).float(); v = 2 * (v - s); yield t, s

class Zaman(SNN):
    yuvarla = staticmethod(yuv); xa = kaydet = None; karis = None; dongu = False; sizinti = None; ist = {}
    def rms(self, ad, h):
        x = super().rms(ad, h); t = "a" if ad.endswith("input_layernorm") else "m" if ad.endswith("post_attention_layernorm") else None
        if t is None: return x
        l = int(ad.split(".")[2])
        if self.kaydet is not None: self.kaydet.setdefault((t, l), []).append(x[1:].float())
        if self.xa:
            s = self.xa[t, l].to(x.device); ham = x[1:].float() / s; n = yuv(ham); self.n = n; self.xs = s
            if self.karis is not None:                                    # check: same spikes, shuffled timing
                p, e = bitler(n); n = sum((((p >> i) & 1) - ((e >> i) & 1)).float() * 2.0 ** int(self.karis[i]) for i in range(len(self.karis)))
            x = torch.cat([x[:1], (n * s).to(x.dtype)]); self.canli = (id(x), ham, s, l, t); self.tut = x
            if t == "a": self.ekle("a", darbe(n).float().sum(1).mean() * sum(self.w[f"model.layers.{l}.self_attn.{q}_proj.weight"].shape[0] for q in "qkv"))
            self.ekle("xd_" + t, darbe(n).float().mean() / self.L); self.ekle("xs_" + t, (n == 0).float().mean() / self.L)
        return x
    def ekle(self, k, v): self.ist[k] = self.ist.get(k, 0) + float(v)
    def giris_darbeli(self, ro):
        """The inputs of attention and the MLP are spikes too: the step makes the effect of every input channel on the output equal (the same rule as for down)."""
        if not hasattr(self, "xh"):
            g0, ust = torch.Generator().manual_seed(3), min(self.c["vocab_size"], self.tok.get_vocab_size()); self.kaydet = {}
            for i in range(4): self.kos(torch.cat([torch.tensor([self.c["bos_token_id"]]), torch.randint(0, ust, (255,), generator=g0)]), tek=i % 2 == 0)
            self.xh, self.kaydet = {k: torch.cat(v) for k, v in self.kaydet.items()}, None
        roa, rom = ro if isinstance(ro, tuple) else (ro, ro); self.xa = {}
        for (t, l), x in self.xh.items():
            ad = [f"model.layers.{l}.self_attn.{q}_proj.weight" for q in "qkv"] if t == "a" else [f"model.layers.{l}.mlp.{q}_proj.weight" for q in ("gate", "up")]
            b = sum(self.w[a].float().pow(2).sum(0) / self.w[a].float().pow(2).sum() for a in ad).sqrt(); en = (x * b).pow(2).sum(1).median()
            self.xa[t, l] = torch.sqrt(12 * (roa if t == "a" else rom) * en / len(b)) / b.clamp(min=1e-6)
    def hazir(self, yol, oranlar, agirlik=True):
        """The whole preparation; writes the result to disk so that later runs open in seconds."""
        yol2 = yol + ".zaman.pt"; ad = ("E", "B", "kay", "SEV", "R", "dn", "enerji", "esik", "acik", "vadim", "xh")
        if os.path.exists(yol2):
            d = torch.load(yol2, weights_only=True)
            if all(-float(o[1:]) in d["acik"] for o in oranlar if o[0] == "e"):
                for k in ad: setattr(self, k, d[k])
                self.ek = {}; [f() for f in (self.sekiz_bit, self.att8) if agirlik]; self.ekle_baglan(); return
        self.hazirla(yol); self.sekiz_bit(); [self.etki_esigi(float(o[1:])) for o in oranlar if o[0] == "e"]; self.attention_darbeli(); self.giris_darbeli(0.001); self.xa = None
        self.puan = self.X = None; torch.save({k: getattr(self, k) for k in ad}, yol2)
    def att8(self, grup=64):
        for l in range(self.L):
            for q in "qkvo": W = self.w[f"model.layers.{l}.self_attn.{q}_proj.weight"]; Z = W.float().reshape(W.shape[0], -1, grup); o = Z.abs().amax(-1, keepdim=True).clamp(min=1e-12) / 127; W.copy_(((Z / o).round() * o).reshape(W.shape))
    def ekle_baglan(self):
        kat, ek = {id(self.w[f"model.layers.{l}.mlp.down_proj.weight"]): l for l in range(self.L)}, self.ek
        def linear(x, W, b=None): z = F.linear(x, W, b); l = kat.get(id(W)); return z + ek.pop(l).to(z.dtype) if l is not None and l in ek else z
        hibrit_snn.F = type("F_", (), {"silu": staticmethod(F.silu), "normalize": staticmethod(F.normalize), "linear": staticmethod(linear)})
    def pencere(self, l, x, ro, pen, karis=False, K=5):
        """Proximity -> how long to listen. The charge K steps before the end tells how close the neuron is to its gate point. A neuron whose error hardly
        reaches the output (far) does not wait for late spikes; a near one listens to the end. Allowed error = pen * the neuron's own spike rounding error."""
        w = lambda q: self.w[f"model.layers.{l}.mlp.{q}_proj.weight"].float(); G, Up = w("gate"), w("up"); dl = pen * math.sqrt(ro * self.enerji[l] / self.M)
        gur = lambda W: (W.pow(2) @ self.xs.pow(2) / 12).sqrt(); nG, nU = gur(G), gur(Up); ag = self.E[l][4]; X = [kismi(self.n, b) * self.xs for b in range(K + 1)]; gK = X[K] @ G.T
        sec = lambda h: torch.log2(dl / h.clamp(min=1e-12)).floor().clamp(0, K).long(); turev = torch.sigmoid(gK) + 0.1
        bg = sec(ag * turev * nG)
        if karis: bg = bg[:, torch.randperm(self.M, generator=torch.Generator().manual_seed(l))]
        g = gK.clone()
        for b in range(K): g = torch.where(bg == b, X[b] @ G.T, g)
        k = F.silu(g); bu = sec(k.abs() * self.dn[l] * nU)
        if karis: bu = bu[:, torch.randperm(self.M, generator=torch.Generator().manual_seed(l + 99))]
        u = X[K] @ Up.T
        for b in range(K): u = torch.where(bu == b, X[b] @ Up.T, u)
        p, e = bitler(self.n); m = p | e; Dy = darbe(kismi(self.n, K)).float().sum(1); Db = [((m >> b) & 1).float().sum(1) for b in range(K)]
        return k, u, bg, bu, Dy, Db
    def baglan(self):
        """After hazirla(): counts the spikes of the output layer; with dongu=True all weight multiplications are really done step by step."""
        eski = hibrit_snn.F.linear; self.canli = (None,) * 5; kat = {id(self.w[f"model.layers.{l}.self_attn.o_proj.weight"]): l for l in range(self.L)}
        gu = {id(self.w[f"model.layers.{l}.mlp.{q}_proj.weight"]) for l in range(self.L) for q in ("gate", "up")}
        dn = {id(self.w[f"model.layers.{l}.mlp.down_proj.weight"]): l for l in range(self.L)}
        def linear(x, W, b=None):
            l = kat.get(id(W)); ham = s = None
            if l is not None and self.vadim: s = self.vadim[l][1].reshape(-1); ham = x[1:].float() / s; self.ekle("o", darbe(yuv(ham)).float().sum(1).mean() * W.shape[0])
            elif id(x) == self.canli[0]: ham, s = self.canli[1:3]
            elif id(W) in dn and getattr(self, "cik", None) is not None: ham, s = self.cik
            if self.sizinti and not self.dongu and id(W) in gu:            # loop-free counterpart of the leak: only the last 4 steps are summed separately
                lam = self.sizinti(x, self.canli[3]); n = yuv(ham); Ws = W.float() * s; U = kismi(n, 4) @ Ws.T
                for b_ in range(4): U = U + (kismi(n, b_) - kismi(n, b_ + 1)) @ Ws.T * lam ** (4 - b_)
                return torch.cat([F.linear(x[:1], W), U.to(x.dtype)])
            if not self.dongu or ham is None: return eski(x, W, b)
            B = max(1, math.ceil(math.log2(max(1.0, float(ham.abs().max()))))); U = 0; Ws = (W.float() * s)
            lam = self.sizinti(x, self.canli[3]) if self.sizinti and id(W) in gu else None
            for t, d in ates(ham, B):
                g = 2.0 ** (B - t) * (d @ Ws.T); y = 4 - (B - t); U = U + (g * lam ** y if lam is not None and y > 0 else g); self.ekle("adim", 1); self.ekle("cagri", t == 0)
            dog = torch.cat([F.linear(x[:1], W), U.to(x.dtype)])
            if lam is None: r = F.linear(x, W)[1:]; k = "fark_" + ("cikis" if id(W) in dn else "attention" if kat.get(id(W)) is not None else "giris"); self.ist[k] = max(self.ist.get(k, 0), float((dog[1:] - r).abs().max() / r.abs().max()))
            l = dn.get(id(W)); return dog + self.ek.pop(l).to(dog.dtype) if l is not None and l in self.ek else dog
        hibrit_snn.F.linear = staticmethod(linear)
    def kural(self, fl, ro=0.0, kes=0, pay=1.0, koor=False, pen=0, karis=False):
        """kes: how many steps before the end 'is this neuron far?' is decided. koor: 64 coordinate neurons also listen to late spikes and predict the remaining effect."""
        H = self.c["hidden_size"]
        def kapi(l, x, g, u, y):
            f = fl[l]; z = y.float(); q = torch.ones_like(z, dtype=torch.bool); d = darbe(self.n).float() if self.xa else None; dinle = None; R = 0
            if pen: k_, u_, bg, bu, Dy, Db = self.pencere(l, x, ro, pen, karis); g = torch.cat([g[:1], k_.to(g.dtype)]); z = torch.cat([z[:1], k_ * u_])
            if f < 1:
                P, k0, V_, _, ag = self.E[l]; o2, W = self.B[f, l][1:]; R = len(W); e = o2 + (x.float() @ P[:, :R] - k0[:R]) @ W; e[0] = 0; self.ek[l] = e; q = g.float().abs() * ag >= self.esik[f, l]
                if kes and self.xa:
                    xk = kismi(self.n, kes) * self.xs; gk = xk @ self.w[f"model.layers.{l}.mlp.gate_proj.weight"].float().T
                    if koor: gk = gk + ((x[1:].float() - xk) @ P) @ V_.T
                    dinle = F.silu(gk).abs() * ag >= pay * self.esik[f, l]; self.ekle("yanlis", (q[1:] & ~dinle).float().mean() / self.L); q[1:] &= dinle; erken = darbe(kismi(self.n, kes)).float().sum(1)
                q[0] = True; z = z * q
            s = self.adim(l, ro); ham = z / s; n = yuv(ham).clamp(-self.SINIR, self.SINIR); z = (n * s).to(y.dtype); z[0] = y[0]; self.cik = (ham[1:].clamp(-self.SINIR, self.SINIR), s)      # at most 16 steps
            if d is not None:
                D = d.sum(1); ac = q[1:].float().sum(1)
                self.ekle("g", (erken * self.M + (D - erken) * dinle.float().sum(1)).mean() + (R * (H + self.M) / 3 if koor else 0) if dinle is not None else (Dy * self.M + sum(D_ * (bg <= b).float().sum(1) for b, D_ in enumerate(Db))).mean() if pen else D.mean() * self.M)
                self.ekle("u", (Dy * ac + sum(D_ * ((bu <= b) & q[1:]).float().sum(1) for b, D_ in enumerate(Db))).mean() if pen else (D * ac).mean()); self.ekle("d", darbe(n[1:]).float().sum(1).mean() * H); self.ekle("carp", 2 * R * H if R else 0)
                self.ekle("acik", ac.mean() / self.M / self.L); self.ekle("yd", darbe(n[1:]).float().mean() / self.L); self.ekle("k", 1 / self.L)
            return z
        return kapi
    def yogun(self):                # weight multiplications per token of the 8-bit transformer
        return sum(v.numel() for k, v in self.w.items() if k.startswith("model.layers.") and v.dim() == 2)
    def hesap(self):                # addition / multiplication ratio and arithmetic energy (45 nm: 8-bit multiply+add 0.3 pJ, 32-bit add 0.1 pJ)
        i, k = self.ist, max(self.ist.get("k", 1), 1e-9); A = sum(i.get(a, 0) for a in "aogud") / k; D = self.yogun(); return A / D, (0.1 * A + 0.3 * i.get("carp", 0) / k) / (0.3 * D)

if __name__ == "__main__":
    import argparse
    from bilge_yol import wiki, parcala
    from soru import sinav, yeni_sorular
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--veri", default="."); ap.add_argument("--hazirlik", required=True); ap.add_argument("--is_parcacigi", type=int, default=6)
    ap.add_argument("--test", type=int, default=4); ap.add_argument("--bas", type=int, default=24); ap.add_argument("--uzunluk", type=int, default=256); ap.add_argument("--soru", action="store_true"); ap.add_argument("--denetim", action="store_true"); ap.add_argument("--dikkat", default="", help="attention'da uzak kelimeyi susturma, pencere:akım:erken:ince, örn. 5:1:3:0.1"); ap.add_argument("--sizinti", default="", help="yakınlığa bağlı sızıntı denemesi, en uzaktaki nöronun sızıntısı:tür, örn. 0.7:yakinlik,0.7:sabit,0.7:karisik")
    ap.add_argument("--deney", nargs="+", default=["e0.8:0.003:0:0:1:0"], help="açık oran:çıkış gürültü payı:giriş gürültü payı:kes:pay:koordinat:pencere (eksi = karışık denetim)")
    a = ap.parse_args(); torch.set_num_threads(a.is_parcacigi); bas = time.time()
    if a.dikkat: from dikkat import Dikkat as Sinif
    else: Sinif = Zaman
    m = Sinif(a.model)
    test = parcala(m, wiki("wikimedia/wikipedia", "20231101.tr", "train", 200000, max(100, (a.bas + a.test) * 8 * max(1, a.uzunluk // 512)), a.veri), a.uzunluk, a.bas + a.test)[a.bas:]
    ry = a.hazirlik + ".orijinal_metin2.json"; on = json.load(open(ry)) if os.path.exists(ry) else {}; ref, t0 = [], []
    def gec(p, kp=None):                                                 # on long text only the second half is scored (long context, little memory)
        n = len(p); son = list(range(1 if n <= 1100 else n // 2, n - 1)); z = m.kos(p, kapi=kp, son=son); return z.argmax(-1).cpu(), F.cross_entropy(z, p[son[0] + 1:].to(z.device), reduction="none").cpu()
    for p in test:                                                       # predictions and loss of the original are computed once
        h = hashlib.md5(p.numpy().tobytes()).hexdigest()
        if h not in on: y, k = gec(p); on[h] = [y.tolist(), k.tolist()]
        ref.append(torch.tensor(on[h][0])); t0.append(sum(on[h][1]) / len(on[h][1]))
    json.dump(on, open(ry, "w"))
    print(f"tam model ppl {math.exp(sum(t0) / len(t0)):.2f}, {len(test)} parça", flush=True)
    R = Y = None; YS = yeni_sorular()
    if a.soru:                                                           # answers of the original, once, before the weights are reduced to 8 bits
        for ad, S in (("cevap", None), ("yeni", YS)):
            yol = a.hazirlik + f".orijinal_{ad}.json"
            if not os.path.exists(yol): json.dump(sinav(m, S=S), open(yol, "w", encoding="utf-8"))
        R, Y = (json.load(open(a.hazirlik + f".orijinal_{ad}.json", encoding="utf-8")) for ad in ("cevap", "yeni"))
        print("orijinalin bildiği (aday/serbest): " + ", ".join(f"{ad} set {sum(x[1] for x in r)}/{sum(x[2] for x in r)}, {len(r)} soru" for ad, r in (("eski", R), ("yeni", Y))), flush=True)
    acik = sorted({d.split(":")[0] for d in a.deney}); m.hazir(a.hazirlik, acik); etki = {k: [-float(k[1:])] * m.L if k[0] == "e" else [1.0] * m.L for k in acik}; m.baglan(); print(f"hazırlık {time.time() - bas:.0f}s", flush=True)
    def olc(kp, met=test, re=ref, baz=t0):
        m.ist = {}; k, u = [], 0
        for p, r in zip(met, re): y, q = gec(p, kp); k.append(q.mean().item()); u += (y == r[:len(y)]).float().mean().item() / len(met)
        f = torch.tensor(k) - torch.tensor(baz); h = 2 * f.std().item() / math.sqrt(len(f)) if len(f) > 1 else 0
        return f"kayıp %{100 * (math.exp(f.mean()) - 1):5.1f} (±{100 * h:.1f}) uyum %{100 * u:.0f}"
    def cevap(kp):                                                       # old set: used for settings; new set: never used
        s = ""
        for ad, r, S in (("eski", R, None), ("yeni", Y, YS)):
            z = sinav(m, kp, [x[1] or x[2] for x in r], S); s += f" | {ad} set koruma " + " / ".join(f"%{100 * sum(x[j] and y[j] for x, y in zip(r, z)) / max(1, sum(x[j] for x in r)):.1f}" for j in (1, 2))
        return s
    va = m.vadim
    def dikkat_ac(ac):
        if a.dikkat: w_, ak, er, inc = a.dikkat.split(":"); m.kpencere, m.akim, m.qk, m.erken, m.ince, m.say = (float(w_) if ac else None), ak == "1", ac, int(er), float(inc), {}
    for d in a.deney:
        if d == "int8":                                                  # plain transformer with the same 8-bit weights: the real competitor
            m.vadim, t, kp = None, time.time(), None; dikkat_ac(False); print(f"{d:28s} | {olc(None)}" + (cevap(None) if a.soru else "") + f" | {time.time() - t:.0f}s", flush=True); m.vadim = va; continue
        f, ro, rx, kes, pay, ko, pen = (d.split(":") + ["0", "1", "0", "0"][len(d.split(":")) - 3:])[:7]; m.xa = None; t = time.time(); dikkat_ac(True)
        rx = tuple(map(float, (rx + "/" + rx).split("/")[:2]))              # attention input / MLP input
        if rx[0]: m.giris_darbeli(rx)
        kp = m.kural(etki[f], float(ro), int(kes), float(pay), ko == "1", abs(float(pen)), float(pen) < 0); s = olc(kp); i = m.ist; k = max(i.get("k", 1), 1e-9); s = f"{d:28s} | {s}"
        if m.xa: A, En = m.hesap(); s += f" | darbe/değer giriş a {i['xd_a'] / k:.2f} m {i['xd_m'] / k:.2f} çıkış {i['yd'] / k:.2f} | sıfır giriş %{50 * (i['xs_a'] + i['xs_m']) / k:.0f} | açık %{100 * i['acik'] / k:.0f} yanlış kapanan %{100 * i.get('yanlis', 0) / k:.2f} | toplama/çarpma {A:.2f} enerji {En:.2f}"
        if a.dikkat: y = m.say; s += f" | attention: V gönderen kelime %{100 * y['kalan'] / y['cift']:.1f}, geç darbe dinleyen %{100 * y['dinle'] / y['cift']:.1f}, Q·K toplama/çarpma {y['qk'] / y['cift']:.2f}"
        if a.soru:
            s += cevap(kp)
        print(s + f" | {time.time() - t:.0f}s", flush=True)
    if a.denetim:
        ilk = on[hashlib.md5(test[0].numpy().tobytes()).hexdigest()][1][:94]; met, re, baz = [test[0][:96]], [ref[0][:96]], [sum(ilk) / len(ilk)]; m.kos(met[0], kapi=kp); t = time.time(); print("döngüsüz        ", olc(kp, met, re, baz), f"| {time.time() - t:.1f}s", flush=True)
        t = time.time(); m.dongu = True; print("GERÇEK DÖNGÜ    ", olc(kp, met, re, baz), f"| en büyük bağıl fark " + str({k: f'{v:.0e}' for k, v in m.ist.items() if k[:5] == 'fark_'}) + f" ortalama adım {m.ist['adim'] / m.ist['cagri']:.1f} | {time.time() - t:.1f}s (karşılaştırma dahil)", flush=True); m.dongu = False
        pr = torch.arange(16); pr[:6] = torch.tensor([3, 5, 0, 4, 1, 2]); m.karis = pr; print("zamanı karışık  ", olc(kp, met, re, baz), flush=True); m.karis = None
    for sz in filter(None, a.sizinti.split(",")):                        # proximity rank between 0 and 1; leak = low + (1 - low) * proximity
        alt, ad = sz.split(":"); alt = float(alt)
        def siz(x, l):
            gk = (kismi(m.n, 2) * m.xs) @ m.w[f"model.layers.{l}.mlp.gate_proj.weight"].float().T; y = (F.silu(gk).abs() * m.E[l][4]).argsort(1).argsort(1).float() / m.M; y = alt + (1 - alt) * y
            return y if ad == "yakinlik" else torch.full_like(y, (1 + alt) / 2) if ad == "sabit" else y[:, torch.randperm(m.M, generator=torch.Generator().manual_seed(l))]
        t = time.time(); m.sizinti = siz; print(f"sızıntı {alt} {ad:9s}", olc(kp) + (cevap(kp) if a.soru else ""), f"| {time.time() - t:.0f}s", flush=True); m.sizinti = None
