"""Dalga motoru, ekran kartında (Bilge-9B). Yayımlanmış 8 bit paketi okur; eğitim yok, dışarıdan metin yok. Şema: Baran Akyol.
Formüller dalga2.py / kanit_dalga.py ile aynıdır (kısayol). Başlangıç tokenı hesaplanmaz: önceden bulunan sabit K0 ve V0 belleğe konur.
  duz     aynı 8 bit ağırlıklarla düz transformer (karşılaştırma)
  pen     uzak nöron kuralı (0 kapalı, 0.5 dünkü şiddet)"""
import json, math, os, time
import torch
import torch.nn.functional as F
from safetensors import safe_open
from tokenizers import Tokenizer
torch.set_grad_enabled(False); L2 = math.log(2); SABIT = 0.6180339887 * 2.0 ** -10; AD = 13; KZ = math.prod(math.sqrt(1 + 4.0 ** -i) for i in range(14)); KB = 5
AYAR = dict(r=64, rq=64, rs=16, P=1024, R=32, M=16, pay=2.0, p1=2, p2=32, pencere=7.0, rk=16, koor=8, ince=0.05, roc=1e-4, pen=0.0, donme=1)
yuv = lambda x: torch.floor((x + SABIT).abs() + 0.5) * torch.sign(x + SABIT)
def basamak(n):                                                                          # tam sayının darbe sayısı
    a = n.abs().long(); x = (3 * a) ^ a; c = torch.zeros_like(a)
    for i in range(24): c += (x >> i) & 1
    return c.float()
def sekiz_(W, g=64):
    for i in range(0, len(W), 4096): Z = W[i:i + 4096].float().view(-1, W.shape[1] // g, g); o = Z.abs().amax(-1, keepdim=True).clamp(min=1e-12) / 127; W[i:i + 4096] = ((Z / o).round() * o).view(-1, W.shape[1]).to(W.dtype)

class BilgeDalga:
    def __init__(self, yol, tip=None):
        self.c = c = json.load(open(yol + "/config.json")); g = torch.cuda.device_count(); self.tip = tip or (torch.float16 if g else torch.float32); self.L, self.H, self.M, self.qh, self.kh, self.hd = (c[k] for k in ("num_hidden_layers", "hidden_size", "intermediate_size", "num_attention_heads", "num_key_value_heads", "head_dim"))
        self.cih = [f"cuda:{l * g // self.L}" if g else "cpu" for l in range(self.L)]; self.tok = Tokenizer.from_file(yol + "/tokenizer.json"); T = {}; son = self.cih[-1]; f = sorted(x for x in os.listdir(yol) if x.endswith(".safetensors")); self.K = [dict() for _ in range(self.L)]
        for x in f:
            with safe_open(f"{yol}/{x}", "pt") as s:
                for k in s.keys():
                    p = k.split("."); d = self.cih[int(p[2])] if p[1] == "layers" else self.cih[0] if "embed" in k else son
                    if k.endswith("_proj.weight"): W = s.get_tensor(k).to(d); o = s.get_tensor(k[:-6] + "scale").to(d); self.K[int(p[2])]["W" + p[-2][0]] = (W.view(len(W), -1, 64).float() * o.float()[..., None]).view(W.shape).to(self.tip); del W, o
                    elif k.endswith(".scale"): continue
                    elif p[1] == "layers": self.K[int(p[2])][p[-1] if p[3] == "snn" else {"input_layernorm": "ga", "post_attention_layernorm": "gm", "q_norm": "gq", "k_norm": "gk"}[p[-2]]] = s.get_tensor(k).to(d).float()
                    else: T[k] = s.get_tensor(k).to(d, self.tip if "norm" not in k else torch.float32)
        for K in self.K: K["Wd"] = K["Wd"].T.contiguous()                                # pakette nöron başına satır; burada çıkış başına
        self.E = T["model.embed_tokens.weight"]; sekiz_(self.E); self.Lh = T.get("lm_head.weight"); self.Lh = self.E if self.Lh is None else self.Lh; sekiz_(self.Lh) if self.Lh is not self.E else None; self.gs = T["model.norm.weight"]; th = c.get("rope_theta", 1000000); self.frek = 1.0 / th ** (torch.arange(0, self.hd, 2).double() / self.hd); self.A = dict(AYAR); self.say = None; self.al = None; self.hazirla(); self.kur({})
    def kodla(self, s): return self.tok.encode(s, add_special_tokens=False).ids
    def lin(self, W, x, s=1.0): return (((x / s).to(self.tip)) @ W.T).float() * s          # s: 16 bitte taşma olmasın
    # ---------- hazırlık: yalnızca rastgele tokenlar
    def hazirla(self):
        c = self.c; self.K0 = None; g = torch.Generator().manual_seed(41); ust = min(c["vocab_size"], self.tok.get_vocab_size()); self.al = {}
        h = self.E[torch.tensor([c["bos_token_id"]], device=self.E.device)].float(); K0, V0 = [], []
        for l, K in enumerate(self.K):                                                   # başlangıç tokenı bir kez, darbesiz
            h = h.to(self.cih[l]); x = self.rms(h, K["ga"]); q, k, v = (self.lin(K["W" + z], x).view(-1, self.hd) for z in "qkv"); k = self.rms(k, K["gk"]); K0.append(k); V0.append(v); h = h + self.lin(K["Wo"], v.repeat_interleave(self.qh // self.kh, 0).reshape(1, -1), 64.0); x = self.rms(h, K["gm"]); h = h + self.lin(K["Wd"], F.silu(self.lin(K["Wg"], x)) * self.lin(K["Wu"], x), 64.0)
        self.K0, self.V0, self.h0 = K0, V0, h
        for _ in range(4): self.ileri(torch.randint(0, ust, (255,), generator=g), duz=True, son=[0])
        self.std = [torch.cat(self.al[l]).std(0) for l in range(self.L)]; x = torch.cat(self.al["son"]); self.cb = (sum(e.float().pow(2).sum(0) for e in self.Lh.split(16384))).sqrt(); self.cen = (x * self.cb).pow(2).sum(1).median(); self.al = None
    @staticmethod
    def rms(x, g): return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * g
    def kur(self, a):
        """Ayar değişince sabitler yeniden hesaplanır"""
        self.A = A = {**AYAR, **a}; ok = lambda s, g: g.abs().clamp(min=1e-6) * 2.0 ** (s / g.abs().clamp(min=1e-6)).log2().round(); c = 6 * A["ince"] ** 2 * self.hd; self.N = []
        for l, K in enumerate(self.K):
            n = {}; n["sa"], n["sm"] = ok(K["att_in"], K["ga"]), ok(K["mlp_in"], K["gm"]); n["ta"], n["tm"] = K["ga"] / n["sa"], K["gm"] / n["sm"]; n["sq"], n["sk"] = math.sqrt(c / float(K["gk"].pow(2).sum())), math.sqrt(c / float(K["gq"].pow(2).sum())); va = K["v_step"]; n["va"] = va; w = va.repeat_interleave(self.qh // self.kh, 0); n["vo"] = w * 2.0 ** (K["o_step"] / w).log2().round(); n["sc"] = self.std[l] / A["koor"]; n["bir"] = n["sq"] * n["sk"] / self.hd ** 0.5
            if A["pen"]: dl = K["tolerance"] * A["pen"] / 0.5; or_ = (n["sm"] / K["mlp_in"]).pow(2).mean().sqrt(); n["tG"], n["tU"] = dl / (K["impact"] * K["gate_noise"] * or_).clamp(min=1e-12), dl / (K["column"] * K["up_noise"] * or_).clamp(min=1e-12)
            f0, a0 = self.dalgala(self.K0[l][:, None] / n["sk"], 0.0, 0.0); n["K0"] = self.vektor(f0, a0); n["V0"] = yuv(self.V0[l][:, None] / va) * va; self.N.append(n)
        self.ss = ok(torch.sqrt(12 * A["roc"] * self.cen / self.H) / self.cb.clamp(min=1e-9), self.gs); self.ts = self.gs / self.ss
    # ---------- parçalar
    def guc(self, x, r): return (r / 2 * x.double().pow(2).mean(-1, keepdim=True).clamp(min=1e-18).log2()).round().float() / r      # enerji nöronu: log2 b
    def dalgala(self, z, lb, konum):
        m = self.hd // 2; a, b = z[..., :m], z[..., m:]; P, R = self.A["P"], self.A["R"]
        if self.A["donme"]:
            t = a < 0; a, b = torch.where(t, -a, a), torch.where(t, -b, b); f = torch.where(t, math.pi, 0.0)
            for i in range(AD): s = torch.where(b >= 0, 1.0, -1.0); a, b = a + s * b * 2.0 ** -i, b - s * a * 2.0 ** -i; f = f + s * math.atan(2.0 ** -i)
            A = a / KZ
        else: f, A = torch.atan2(b, a), torch.hypot(a, b)
        l = A.clamp(min=1e-30).log2() - lb; return (f * P / (2 * math.pi) + konum).round() % P, torch.where(l < -1, torch.full_like(l, -99.0), (l * R).round() / R)
    def vektor(self, f, a): A = torch.where(a < -50, torch.zeros_like(a), 2.0 ** a); t = f * 2 * math.pi / self.A["P"]; return torch.cat([A * t.cos(), A * t.sin()], -1)
    def ek(self, k, v):
        if self.say is not None: self.say[k] = self.say.get(k, 0.0) + float(v)
    def ara(self, v):
        """gerçek ateşleme kuralıyla son KB adımın ara toplamları"""
        v = v + SABIT; B = max(KB, math.ceil(math.log2(max(1.0, float(v.abs().max()))))); V = v * 2.0 ** -B; top = torch.zeros_like(v); w, D = {}, {KB: 0.0}
        for b in range(B, -1, -1):
            th = 2 / 3 if b else 0.5; s = (V >= th).float() - (V <= -th).float(); V = (V - s) * 2; top = top + s * 2.0 ** b
            if self.say is not None: D[min(b, KB)] = D.get(min(b, KB), 0.0) + s.abs().sum(-1)
            if b <= KB: w[b] = top
        return w, D
    def katman(self, l, h, konum, gor, KV, duz, yaz):
        K, A, n = self.K[l], self.A, len(h); N = self.N[l] if not duz else None; qh, kh, hd = self.qh, self.kh, self.hd; ka = qh // kh; bas = lambda y: y.view(n, -1, hd).transpose(0, 1)
        if duz: x = self.rms(h, K["ga"])
        else: u = h * N["ta"] * 2.0 ** -self.guc(h, A["r"]); nx = yuv(u); x = nx * N["sa"]; self.ek("a_giris", basamak(nx).sum() * (qh + 2 * kh) * hd) if self.say is not None else None
        q, k, v = (bas(self.lin(K["W" + z], x)) for z in "qkv")
        if duz:
            a = (konum * 2 * math.pi)[:, None] if konum.dim() == 1 else konum * 2 * math.pi; a = torch.cat([a, a], -1); co, si = a.cos().float(), a.sin().float(); d = lambda x: torch.cat([-x[..., hd // 2:], x[..., :hd // 2]], -1); q, k = self.rms(q, K["gq"]), self.rms(k, K["gk"]); q, k = q * co + d(q) * si, k * co + d(k) * si
            ok, ov = KV[l] if KV[l] is not None else (self.K0[l][:, None], self.V0[l][:, None]); k, v = torch.cat([ok, k], 1), torch.cat([ov, v], 1)
            if yaz: KV[l] = (k, v)
            S = torch.baddbmm(torch.zeros((), device=h.device), q, k.repeat_interleave(ka, 0).transpose(1, 2)) / hd ** 0.5; S = S if gor is None else S.masked_fill(~gor, -math.inf); o = S.softmax(-1) @ v.repeat_interleave(ka, 0)
        else:
            km = (konum * A["P"]).float(); fq, aq = self.dalgala(q * K["gq"], self.guc(q, A["rq"]) + math.log2(N["sq"]), km); fk, ak = self.dalgala(k * K["gk"], self.guc(k, A["rq"]) + math.log2(N["sk"]), km); k = self.vektor(fk, ak); v = yuv(v / N["va"]) * N["va"]; q = self.vektor(fq, aq); ok, ov = KV[l] if KV[l] is not None else (N["K0"], N["V0"]); k, v = torch.cat([ok, k], 1), torch.cat([ov, v], 1)
            if yaz: KV[l] = (k, v)
            k, v = k.repeat_interleave(ka, 0), v.repeat_interleave(ka, 0); mk = torch.zeros_like(aq).scatter_(-1, aq.topk(A["M"], -1).indices, 1.0); mk = torch.cat([mk, mk], -1); kT = k.transpose(1, 2); S = (q * mk) @ kT; S = S if gor is None else S.masked_fill(~gor, -math.inf); kal = S >= S.amax(-1, keepdim=True) - (A["pencere"] + A["pay"]) / N["bir"]; kal[..., 0] = True; S = (S + (q * (1 - mk)) @ kT).masked_fill(~kal, -math.inf)
            if self.say is not None: w = (gor.float().sum() if gor is not None else S.shape[-1] * n) * qh; self.ek("qk", 3 * (A["M"] * w + (hd // 2 - A["M"]) * (kal & (gor if gor is not None else True)).float().sum())); self.ek("cift", w / qh)
            D = (S.amax(-1, keepdim=True) - S) * N["bir"]; p = torch.where(D < A["pencere"], 2.0 ** (-(D * A["p1"] / L2).round() / A["p1"]), torch.zeros_like(D)); top = 2.0 ** ((p.sum(-1, keepdim=True).log2() * A["p2"]).round() / A["p2"]); no = yuv((p @ v) / (top * N["vo"])); o = no * N["vo"]; self.ek("v", (p > 0).float().sum() * hd * 2) if self.say is not None else None; self.ek("a_cikis", basamak(no).sum() * self.H) if self.say is not None else None
        h = h + self.lin(K["Wo"], o.transpose(0, 1).reshape(n, -1), 64.0)
        if duz:
            x = self.rms(h, K["gm"]); self.al.setdefault(l, []).append(x @ K["rest_read"] - K["rest_center"]) if self.al is not None else None
            return h + self.lin(K["Wd"], F.silu(self.lin(K["Wg"], x)) * self.lin(K["Wu"], x), 64.0)
        u = h * N["tm"] * 2.0 ** -self.guc(h, A["r"]); r = A["rk"]
        def kapi(g): t = (g.abs() * r / L2 + 0.5).floor(); k2 = (r * (1 + 2.0 ** (-t / r)).log2()).round(); return torch.where(g >= 0, k2, t + k2)
        if A["pen"]:
            w, D = self.ara(u); sm = N["sm"]; g = self.lin(K["Wg"], w[KB] * sm); bg = (N["tG"] / (2.0 ** (-kapi(g) / r) + 0.1)).log2().floor().clamp(0, KB); P = [(w[b] - w[b + 1]) * sm for b in range(KB)]; x = w[0] * sm
            for b in range(KB - 1, -1, -1): g = g + self.lin(K["Wg"], P[b]) * (bg <= b)
        else: nx = yuv(u); x = nx * N["sm"]; g = self.lin(K["Wg"], x)
        d = kapi(g); lk = (g.abs().clamp(min=1e-30).log2() * r).round() / r - d / r; kk = 2.0 ** lk; ac = (kk * K["impact"] >= K["threshold"]) & (d <= 30 * r)
        if A["pen"]:
            bu = (N["tU"] / kk.clamp(min=1e-20)).log2().floor().clamp(0, KB); s = self.lin(K["Wu"], w[KB] * sm)
            for b in range(KB - 1, -1, -1): s = s + self.lin(K["Wu"], P[b]) * (bu <= b)
        else: s = self.lin(K["Wu"], x)
        y = 2.0 ** (lk + (s.abs().clamp(min=1e-30).log2() * r).round() / r); ny = yuv(torch.where((g > 0) == (s > 0), y, -y) * ac / K["mlp_out"]) * ac
        if self.say is not None:
            f = lambda z: z.float().sum(-1); self.ek("mlp_cikis", basamak(ny).sum() * self.H); self.ek("acik", ac.float().mean() / self.L * n)
            if A["pen"]: self.ek("kapi", (D[KB] * self.M + sum(D[b] * f(bg <= b) for b in range(KB))).sum()); self.ek("sinyal", (D[KB] * f(ac) + sum(D[b] * f((bu <= b) & ac) for b in range(KB))).sum())
            else: dx = basamak(nx).sum(-1); self.ek("kapi", dx.sum() * self.M); self.ek("sinyal", (dx * f(ac)).sum())
        c = yuv((x @ K["rest_read"] - K["rest_center"]) / N["sc"]) * N["sc"]; return h + self.lin(K["Wd"], ny * K["mlp_out"], 64.0) + c @ K["rest_write"] + K["rest_bias"]
    def katman_hibrit(self, l, h, konum, gor, KV, yaz):
        """1. günün hibriti (yayımlanan paket): ağırlıklar darbeyle; normalizasyon, Q·K, softmax ve SiLU klasik; uzak nöron kuralı açık"""
        K, n = self.K[l], len(h); qh, kh, hd = self.qh, self.kh, self.hd; ka = qh // kh; bas = lambda y: y.view(n, -1, hd).transpose(0, 1); y0 = lambda x: torch.floor(x.abs() + 0.5) * x.sign()
        nx = y0(self.rms(h, K["ga"]) / K["att_in"]); q, k, v = (bas(self.lin(K["W" + z], nx * K["att_in"])) for z in "qkv"); a = (konum * 2 * math.pi)[:, None] if konum.dim() == 1 else konum * 2 * math.pi; a = torch.cat([a, a], -1); co, si = a.cos().float(), a.sin().float(); d = lambda x: torch.cat([-x[..., hd // 2:], x[..., :hd // 2]], -1); q, k = self.rms(q, K["gq"]), self.rms(k, K["gk"]); q, k = q * co + d(q) * si, k * co + d(k) * si; v = y0(v / K["v_step"]) * K["v_step"]
        ok, ov = KV[l] if KV[l] is not None else (self.K0[l][:, None], self.V0[l][:, None]); k, v = torch.cat([ok, k], 1), torch.cat([ov, v], 1)
        if yaz: KV[l] = (k, v)
        S = (q @ k.repeat_interleave(ka, 0).transpose(1, 2)) / hd ** 0.5; S = S if gor is None else S.masked_fill(~gor, -math.inf); o = S.softmax(-1) @ v.repeat_interleave(ka, 0); no = y0(o / K["o_step"]); h = h + self.lin(K["Wo"], (no * K["o_step"]).transpose(0, 1).reshape(n, -1), 64.0)
        u = self.rms(h, K["gm"]) / K["mlp_in"]; s_ = globals()["SABIT"]; globals()["SABIT"] = 0.0
        try: w, D = self.ara(u)
        finally: globals()["SABIT"] = s_
        sm = K["mlp_in"]; g = self.lin(K["Wg"], w[KB] * sm); bg = (K["tolerance"] / (K["impact"] * (torch.sigmoid(g) + 0.1) * K["gate_noise"]).clamp(min=1e-12)).log2().floor().clamp(0, KB); P = [(w[b] - w[b + 1]) * sm for b in range(KB)]; x = w[0] * sm
        for b in range(KB - 1, -1, -1): g = g + self.lin(K["Wg"], P[b]) * (bg <= b)
        kk = F.silu(g); ac = kk.abs() * K["impact"] >= K["threshold"]; bu = (K["tolerance"] / (kk.abs() * K["column"] * K["up_noise"]).clamp(min=1e-12)).log2().floor().clamp(0, KB); s = self.lin(K["Wu"], w[KB] * sm)
        for b in range(KB - 1, -1, -1): s = s + self.lin(K["Wu"], P[b]) * (bu <= b)
        ny = y0(kk * s * ac / K["mlp_out"])
        if self.say is not None:
            f = lambda z: z.float().sum(-1); self.ek("a_giris", basamak(nx).sum() * (qh + 2 * kh) * hd); self.ek("a_cikis", basamak(no).sum() * self.H); self.ek("mlp_cikis", basamak(ny).sum() * self.H); self.ek("acik", ac.float().mean() / self.L * n); self.ek("kapi", (D[KB] * self.M + sum(D[b] * f(bg <= b) for b in range(KB))).sum()); self.ek("sinyal", (D[KB] * f(ac) + sum(D[b] * f((bu <= b) & ac) for b in range(KB))).sum())
        return h + self.lin(K["Wd"], ny * K["mlp_out"], 64.0) + (x @ K["rest_read"] - K["rest_center"]) @ K["rest_write"] + K["rest_bias"]
    def ileri(self, ids, kon=None, gor=None, KV=None, duz=False, son=None, yaz=False):
        """ids: başlangıç tokenı hariç.  gor [n, önceki + n]: kim kimi dinler (yoksa hepsi, öncekiler)"""
        KV = KV if KV is not None else [None] * self.L; n = len(ids); t = KV[0][0].shape[1] if KV[0] is not None else 1; kon = torch.arange(t, t + n) if kon is None else kon; h = self.E[ids.to(self.E.device)].float(); konum = (kon.double()[:, None] * self.frek / (2 * math.pi)) % 1.0
        if gor is None and n > 1: gor = torch.ones(n, t + n, dtype=torch.bool).tril(t)
        for l in range(self.L):
            d = self.cih[l]
            if l == 0 or d != self.cih[l - 1]: h, kn, gr = h.to(d), konum.to(d), gor.to(d) if gor is not None else None
            h = self.katman_hibrit(l, h, kn, gr, KV, yaz) if duz == "hibrit" else self.katman(l, h, kn, gr, KV, duz, yaz)
        h = h if son is None else h[son]; self.ek("n", n)
        if duz: x = self.rms(h, self.gs); self.al.setdefault("son", []).append(self.rms(h, self.gs)) if self.al is not None else None
        else: nx = yuv(h * self.ts * 2.0 ** -self.guc(h, self.A["rs"])); x = nx * self.ss; self.ek("cikti_token", len(h)); self.ek("cikti", basamak(nx).sum() * len(self.Lh)) if self.say is not None else None
        return torch.cat([x.float() @ W.float().T for W in self.Lh.split(16384)], -1)      # 32 bit: 16 bitte yakın puanlar eşit çıkıyordu
    def oran(self):
        s = {k: v / self.say["n"] for k, v in self.say.items()}; W = self.L * (self.H * (self.qh + 2 * self.kh) * self.hd + self.qh * self.hd * self.H + 3 * self.M * self.H) + self.L * self.qh * self.hd * 2 * s["cift"] / self.L; d = {k: s[k] / W for k in ("a_giris", "a_cikis", "kapi", "sinyal", "mlp_cikis", "qk", "v")}; return dict(toplam=sum(d.values()) + 64 * self.L * self.H * 3.5 / W, acik=s["acik"], cikti=self.say["cikti"] / self.say["cikti_token"] / self.Lh.numel(), **d)
    # ---------- sınavlar
    def parcali(self, sira, KV=None, duz=False):
        """Birbirini görmeyen parçalar (sorular) birlikte koşar; her biri yalnızca ortak başı ve kendini görür. Son kelimelerin puanlarını verir"""
        t = KV[0][0].shape[1] if KV is not None else 1; ids, bl, kon, son = [], [], [], []
        for j, p in enumerate(sira): ids += p; bl += [j] * len(p); kon += range(t, t + len(p)); son.append(len(ids) - 1)
        b = torch.tensor(bl); gor = torch.cat([torch.ones(len(ids), t, dtype=torch.bool), (b[:, None] == b[None]).tril()], 1); return self.ileri(torch.tensor(ids), torch.tensor(kon), gor, KV, duz, son)
    def sorular(self, S, duz, yer=250):
        """[doğru mu, öndelik]: serbest cevap, ilk token"""
        R, sira, no = [None] * len(S), [], []
        def kos():
            for i, z in zip(no, self.parcali(sira, None, duz)):
                d = S[i][2]; c = self.kodla((" " if not d.isdigit() else "") + d)[0]; y = float(z[c]); z = z.clone(); z[c] = -math.inf; R[i] = (y > float(z.max()), y - float(z.max()), int(z.argmax()))
        for i, (_, q, d, _) in enumerate(S):
            p = self.kodla(q + (" " if d.isdigit() else ""))
            if sira and sum(map(len, sira)) + len(p) > yer: kos(); sira, no = [], []
            sira.append(p); no.append(i)
        kos(); return R
    def metin(self, P_, duz, son_yari=False):
        k, z = [], []
        for p in P_: p = torch.tensor(p); n = len(p); i = torch.arange(n // 2 if son_yari else 0, n - 1); y = self.ileri(p[:-1], duz=duz, son=i.tolist()).cpu(); k.append(F.cross_entropy(y, p[i + 1]).item()); z.append(y.argmax(-1))
        return k, z
    def yaz_(self, ids, n, duz):
        KV = [None] * self.L; z = self.ileri(torch.tensor(ids), KV=KV, duz=duz, son=[len(ids) - 1], yaz=True); c = [int(z[0].argmax())]; t = time.time()
        for _ in range(n - 1): z = self.ileri(torch.tensor(c[-1:]), KV=KV, duz=duz, yaz=True); c.append(int(z[0].argmax()))
        return c, 1000 * (time.time() - t) / (n - 1)
