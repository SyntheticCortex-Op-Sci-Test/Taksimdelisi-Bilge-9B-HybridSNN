"""Tam SNN, 2. gün (2_GUN.md, bölüm 4). Eğitim yok, dışarıdan metin yok. Ağırlıklar 8 bit, bütün sinyaller +1/-1 darbe.
Dünkü zaman kodu (zaman.py): V(0) = sinyal / 2^B;  |V| >= 2/3 ise darbe;  V <- 2 (V - s);  alan U <- U + 2^(B-t) w s.
Bugün eklenenler; çalışırken iki değişen sinyal hiç çarpılmaz, yalnızca toplama, kaydırma ve karşılaştırma kalır:
  kelime tablosu   kelimenin nöronu bir kez ateşler, 8 bit sinapsları akımı verir
  normalizasyon    enerji nöronu: her nöron kendi darbesiyle kendi yükünü okur (toplam x^2); çıkan değer bölme yapmaz, ateşleme EŞİĞİNİ ayarlar
  konum            Q ve K, konuma bağlı sabit 8 bit sinapslarla döner (kosinüs, sinüs)
  Q·K              Q darbeleri, o anki K yükünü toplar
  softmax          kelimeler yarışır: öndekinden D puan geride kalan, D p1/ln2 adım geç ateşler ve etkisi 2^-(adım/p1) olur
  pay x V          kelimenin ateşlemesi o anki V'yi (geç kaldıkça yarılanarak) toplar; toplam pay, çıkışın eşiğini ayarlar
  SiLU             kapı, yükü 0 olan sessiz rakiple yarışır; gecikme kapının eşiğini ayarlar.  Etkisi eşiğe ulaşmayan kapı hiç ateşlemez
  uzak nöron       ilk darbelerden kapı noktasına uzak olduğu anlaşılan nöron, geç (etkisi küçük) darbeleri beklemez (dinle)
  kapı x sinyal    kapının darbeleri o anki sinyali toplar
  dinlenme akımı   susanların yerine 64 koordinat nöronu, onlar da darbeli
  başlangıç tokeni bir kez hesaplanmış sabit: her başlıkta sabit sinapslı (K0) ve sabit çıkışlı (V0) bir dinlenme nöronu
  çıktı            darbeler 8 bit kelime tablosundan geçer, yükü en yüksek kelime nöronu kazanır"""
import argparse, json, math, os, time, torch
import torch.nn.functional as F
from bilge_yol import wiki, parcala
from dikkat import Dikkat
from hibrit_snn import Hibrit
from kelime import kendi_metni
from soru import sinav, yeni_sorular
from zaman import yuv, darbe, kismi
torch.set_grad_enabled(False); L2 = math.log(2)
AYAR = dict(r=16, rq=16, rs=16, kare=1, p1=8, p2=8, pen=7.0, rk=8, kb=2, esik=1, don=128, koor=32, roa=1e-3, rom=1e-4, ro=3e-3, roc=1e-4, ince=0.1, bit=18, vk=1.0, incelt=1.0, na=0, nq=0, tasma=40, dinle=0)

def ara(v, KB):
    """Darbe döngüsünün son KB adımı: b. adıma kadar birikenler ve her adımda gelen darbeler (gerçek ateşleme kuralıyla)"""
    B = max(KB, math.ceil(math.log2(max(1.0, float(v.abs().max()))))); V = v * 2.0 ** -B; top = torch.zeros_like(v); say = torch.zeros(len(v)); w, D = {}, {}
    for b in range(B, -1, -1):
        th = 2 / 3 if b else 0.5; s = (V >= th).float() - (V <= -th).float(); V = (V - s) * 2; top = top + s * 2.0 ** b
        if b > KB - 1: say = say + s.abs().sum(1)
        else: D[b] = s.abs().sum(1)
        w[b] = top
    return w, say, D
def iki(x, r): return 2.0 ** ((x.clamp(min=1e-30).log2() * r).round() / r)              # 2'nin 1/r'lik katına yuvarla: ateşleme zamanı
def sekiz(W, g=64):                                                                     # 8 bit, 64'lük gruplara ayrı ölçek
    Z = W.reshape(W.shape[0], -1, g); o = Z.abs().amax(-1, keepdim=True).clamp(min=1e-12) / 127; return ((Z / o).round() * o).reshape(W.shape)
SAY = [False]; SABIT = 2.0 ** -10
def adet(n): return darbe(n).float() if SAY[0] else torch.zeros(()).expand(n.shape)       # sayım yalnızca istenince (yavaş)

class TamSNN(Dikkat):
    snn = False; A = AYAR; al_ = None; say_ = None
    # ---------- hazırlık: orijinal modelden bir kez alınan sabitler
    def rms(self, ad, x):
        if self.al_ is not None: self.al_.setdefault(ad, []).append(x[1:].float().pow(2).mean(-1).clamp(min=1e-12).sqrt())
        y = super().rms(ad, x)
        if self.al_ is not None and ad == "model.norm": self.al_.setdefault("cikti", []).append(y[1:].float())
        return y
    def karsilastir(self, l, q, k):
        if self.al_ is not None: self.K0[l] = k[::2, 0].float().clone()
        return super().karsilastir(l, q, k)
    def birlestir(self, l, A, v):
        if self.al_ is not None: self.V0[l] = v[::2, 0].float().clone()
        return super().birlestir(l, A, v)
    def kur(self, yol, acik="e0.8"):
        y2 = yol + ".tamsnn.pt"; self.H = self.c["hidden_size"]; self.qh, self.kh = self.c["num_attention_heads"], self.c["num_key_value_heads"]
        if os.path.exists(y2): d = torch.load(y2, weights_only=True)
        else:
            self.al_, self.K0, self.V0 = {}, {}, {}; self.xa = None                    # ölçüm verisi: modelin kendi yazdığı metin
            for p in kendi_metni(self, os.path.join(os.path.dirname(yol), "kendi_metni06.pt"))[:4]: Hibrit.kos(self, p)
            d = dict(K0=self.K0, V0=self.V0, c={k: torch.cat(v).log().mean(0).exp() for k, v in self.al_.items() if k != "cikti"}, x=torch.cat(self.al_["cikti"])); self.al_ = None; torch.save(d, y2)
        nq = os.path.join(os.path.dirname(yol), "normsuz06.json"); nq = json.load(open(nq)) if os.path.exists(nq) else {}; self.qsira = sorted((l for l in range(self.L) if f"{l}q:sabit" in nq), key=lambda l: nq[f"{l}q:sabit"])      # Q normalizasyonu en zararsız atılan katmanlar (normsuz.py)
        self.K0, self.V0, self.cb = d["K0"], d["V0"], d["c"]; self.acikad = -float(acik[1:]); self.hazir(yol, [acik]); E = self.w["model.embed_tokens.weight"]
        for i in range(0, len(E), 8192): E[i:i + 8192] = sekiz(E[i:i + 8192])
        b = torch.stack([e.pow(2).sum(0) for e in E.split(16384)]).sum(0).sqrt(); self.cb_ = b; self.cen = (d["x"] * b).pow(2).sum(1).median(); self.ayarla({})
    def ayarla(self, a):
        """Ayarlara bağlı bütün sabitler (eşikler, darbe adımları) burada bir kez hesaplanır"""
        self.A = A = {**AYAR, **a}; self.qyok = set(self.qsira[:A["nq"]]); w = lambda l, q: self.w[f"model.layers.{l}.{q}.weight"].float(); self.giris_darbeli((A["roa"], A["rom"])); self.K = []; f = A["incelt"]; self.ince = A["ince"]
        def okuma(s, g): g = g.abs().clamp(min=1e-6); return g * 2.0 ** (s * f / g).log2().round()              # okuma katsayısı ikinin katı: adım = |gama| 2^k
        for l in range(self.L):
            ga, gm, gq, gk = (w(l, q) for q in ("input_layernorm", "post_attention_layernorm", "self_attn.q_norm", "self_attn.k_norm")); sq, sk = (float(z) * f for z in self.adimlar(l)); va, vo = (z.float() * f * A["vk"] for z in self.vadim[l]); va = va[::2, 0]
            P, k0, _, _, ag = self.E[l]; o2, W = self.B[self.acikad, l][1:]; P = P[:, :64].float(); c = self.xh["m", l].float() @ P - k0[:64]; sd = self.adim(l, A["ro"]) * f; es = self.esik[self.acikad, l]
            self.K.append(dict(sa=okuma(self.xa["a", l], ga), sm=okuma(self.xa["m", l], gm), ga=ga, gm=gm, gq=gq, gk=gk, sq=sq, sk=sk, va=va, vo=va.repeat_interleave(2, 0) * 2.0 ** (vo[:, 0] / va.repeat_interleave(2, 0)).log2().round(), P=sekiz(P.T).T, k0=k0[:64].float(), o2=o2.float(), W=sekiz(W.float()), sc=c.std(0) / max(A["koor"], 1) * f, ag=ag.float(), es=es, sd=sd, sg=2 * es / ag.float().clamp(min=1e-9) / 2 ** A["kb"] * f))
            if A["dinle"]:
                K = self.K[-1]; dl = A["dinle"] * math.sqrt(A["ro"] * self.enerji[l] / self.M); gur = lambda q: (w(l, "mlp." + q).pow(2) @ K["sm"].pow(2) / 12).sqrt(); K["tG"] = dl / (K["ag"] * gur("gate_proj")).clamp(min=1e-12); K["tU"] = dl / (self.dn[l] * gur("up_proj")).clamp(min=1e-12)
        s = torch.sqrt(12 * A["roc"] * self.cen / self.H) / self.cb_.clamp(min=1e-6); self.son_g = self.w["model.norm.weight"].float(); self.son_s = okuma(s, self.son_g); self.xa = None
    # ---------- parçalar
    def ekle_(self, k, v):
        if self.say_ is not None: self.say_[k] = self.say_.get(k, 0.0) + float(v)
    def guc(self, x, r, c, pay=1.0):
        """Büyüklük b: kendi darbeleriyle okunan toplam x^2, sonra 2'nin 1/r'lik katı.  c = tipik büyüklük (darbe adımı için sabit)"""
        if self.A["kare"]: a = c * 2.0 ** -5; n = yuv(x / a); self.ekle_("enerji", adet(n).sum() / len(x) * pay); E = (n * a * x).mean(-1, keepdim=True)
        else: E = x.pow(2).mean(-1, keepdim=True)
        return iki(E.clamp(min=1e-18), r / 2).sqrt() if r else E.clamp(min=1e-18).sqrt()
    def oku(self, ad, h, g, s, r):
        """Zar yükünü darbeye çevir: enerji nöronu eşiği ayarlar (b), okuma katsayısı ikinin katıdır"""
        if self.A["na"] and ad.endswith("input_layernorm"):                       # normalizasyon yok: eşik sabit; yalnızca taşan kelimede enerji nöronu çalışır
            c = self.cb[ad]; f = h.abs().amax(-1) > self.A["tasma"] * c; b = torch.full((len(h), 1), float(c)); self.ekle_("tasan", f.float().mean())
            if f.any(): b[f] = self.guc(h[f], r, c, pay=f.float().mean())
        else: b = self.guc(h, r, self.cb[ad])
        v = h * (g / s) / b; self.ham = v; n = yuv(v); return n, n * s      # g / s ikinin katı: yalnızca kaydırma
    def kapi(self, g, r):
        """Sessiz rakiple yarış: kapının gecikmesi (1/r adım) -> katsayı 2^-(gecikme/r)"""
        if not r: return torch.sigmoid(g)
        t = (g.abs() * r / L2).round(); k = (r * (1 + 2.0 ** (-t / r)).log2()).round(); return 2.0 ** (-torch.where(g >= 0, k, t + k) / r)
    def dinleme(self, l, n, s, G, U, K, A, KB=5):
        """Dünkü dinleme penceresi. Bütün kararlar, nöronun yükünü önceden bilinen sabit eşiklerle karşılaştırmaktır; son KB adımın darbeleri yalnızca gerekene gider"""
        w, Dy, D = ara(self.ham, KB); g = (w[KB] * s) @ G; ek = self.ekle_; f = lambda x: x.float().sum(1)
        kal = K["tG"] / (self.kapi(g, A["rk"]) + 0.1); bg = kal.log2().floor().clamp(0, KB); P = [(w[b] - w[b + 1]) * s for b in range(KB)]
        for b in range(KB - 1, -1, -1): g = g + (P[b] @ G) * (bg <= b)
        ek("kapi_giris", (Dy * self.M + sum(D[b] * f(bg <= b) for b in range(KB))).mean()); k = g * self.kapi(g, A["rk"]); ac = k.abs() * K["ag"] >= K["es"] if A["esik"] else torch.ones_like(k, dtype=torch.bool); bu = (K["tU"] / k.abs().clamp(min=1e-12)).log2().floor().clamp(0, KB); u = (w[KB] * s) @ U
        for b in range(KB - 1, -1, -1): u = u + (P[b] @ U) * (bu <= b)
        ek("sinyal_giris", (Dy * f(ac) + sum(D[b] * f((bu <= b) & ac) for b in range(KB))).mean()); return k, u, ac
    def kos(self, ids, mod="ann", kapi=None, blok=None, son=None, **kw):
        if not self.snn: return super().kos(ids, mod, kapi=kapi, blok=blok, son=son, **kw)
        A, w, n, hd, qh, kh = self.A, self.w, len(ids) - 1, self.hd, self.qh, self.kh; SIN = 2.0 ** A["bit"] / A["incelt"]; E = w["model.embed_tokens.weight"]; h = E[ids[1:]].float(); ek = self.ekle_
        kon = torch.arange(1, n + 1); gor = torch.ones(n, n + 1, dtype=torch.bool).tril(1)
        if blok is not None:
            bas = int((blok == -1).sum()); kon = torch.tensor([i if i < bas else bas + int((blok[bas:i] == blok[i]).sum()) for i in range(1, n + 1)]); gor &= (blok[1:, None] == blok[None]) | (blok[None] == -1)
        a = kon[:, None] * self.frek[None]; a = torch.cat([a, a], -1); co, si = a.cos(), a.sin()
        if A["don"]: co, si = ((f * A["don"]).round().clamp(-127, 127) / A["don"] for f in (co, si))
        ters = lambda x: torch.cat([-x[..., hd // 2:], x[..., :hd // 2]], -1); cift = gor[:, 1:].float().sum() / n; ek("n", 1); ek("cift", cift)
        for l in range(self.L):
            p, K = f"model.layers.{l}.", self.K[l]; lin = lambda x, q: x @ w[p + q + ".weight"].float().T
            # attention: Q, K, V
            nx, x = self.oku(p + "input_layernorm", h, K["ga"], K["sa"], A["r"]); dx = adet(nx).sum(1); ek("a_giris", dx.mean() * (qh + 2 * kh) * hd)
            q, k, v = (lin(x, f"self_attn.{z}_proj").view(n, -1, hd).transpose(0, 1) for z in "qkv"); y = []
            for z, g, s, ad in ((q, K["gq"], K["sq"], "q"), (k, K["gk"], K["sk"], "k")):
                c = self.cb[p + f"self_attn.{ad}_norm"][:, None]; b = c[:, None] if ad == "q" and l in self.qyok else self.guc(z.transpose(0, 1), A["rq"], c).transpose(0, 1); z = z * g / b
                if A["don"]: m = yuv(z * 2 / s); ek("donme", 2 * adet(m).sum() / n); y.append(yuv((m * co + ters(m) * si) / 2 + SABIT))      # küçük sabit akım: hiçbir değer iki adımın tam ortasında kalmaz
                else: y.append(yuv((z * co + ters(z) * si) / s))
            nq, nk = y; k0 = yuv(self.K0[l].float() / K["sk"]); nk = torch.cat([k0[:, None], nk], 1).repeat_interleave(qh // kh, 0); S = (nq @ nk.transpose(1, 2)) * (K["sq"] * K["sk"] / hd ** 0.5); dq = adet(nq).sum(-1); ek("qk", (dq * gor.float().sum(-1)).sum() / n)
            # kelimelerin yarışı
            S = S.masked_fill(~gor, -math.inf); D = S.amax(-1, keepdim=True) - S
            if A["p1"]: t = (D * A["p1"] / L2).round(); pay = 2.0 ** (-t / A["p1"])
            else: pay = (-D).exp()
            if A["pen"]: pay = pay * (D < A["pen"])
            pay = pay * gor; top = pay.sum(-1, keepdim=True); top = iki(top, A["p2"]) if A["p2"] else top; ko = (pay > 0).float().sum(-1); ek("konusan", ko.mean()); ek("v", ko.sum() * hd / n)
            v = torch.cat([yuv(self.V0[l].float() / K["va"])[:, None], yuv(v / K["va"][:, None])], 1).clamp(-SIN, SIN) * K["va"][:, None]; o = pay @ v.repeat_interleave(qh // kh, 0) / top; no = yuv(o / K["vo"][:, None] + SABIT).clamp(-SIN, SIN); ek("a_cikis", adet(no).sum() / n * self.H); h = h + lin((no * K["vo"][:, None]).transpose(0, 1).reshape(n, -1), "self_attn.o_proj")
            # MLP: kapı ve sinyal
            nx, x = self.oku(p + "post_attention_layernorm", h, K["gm"], K["sm"], A["r"]); dx = adet(nx).sum(1); ek("giris_darbe", dx.mean() / self.H)
            if A["dinle"]: k, u, ac = self.dinleme(l, nx, K["sm"], w[p + "mlp.gate_proj.weight"].float().T, w[p + "mlp.up_proj.weight"].float().T, K, A)
            else:
                g, u = lin(x, "mlp.gate_proj"), lin(x, "mlp.up_proj"); k = g * self.kapi(g, A["rk"]); ek("kapi_giris", dx.mean() * self.M); ac = k.abs() * K["ag"] >= K["es"] if A["esik"] else torch.ones_like(k, dtype=torch.bool); ek("sinyal_giris", (dx * ac.float().sum(1)).mean())
            ek("acik", ac.float().mean())
            if A["kb"] >= 0: m = yuv(k / K["sg"]) * ac; ek("carpim", adet(m).sum() / n); y = m * K["sg"] * u
            else: y = k * ac * u
            ny = yuv(y / K["sd"]).clamp(-SIN, SIN); ek("mlp_cikis", adet(ny).sum() / n * self.H); ek("cikis_darbe", adet(ny).mean()); y = lin(ny * K["sd"], "mlp.down_proj")
            if A["esik"]:
                c = x @ K["P"] - K["k0"]
                if A["koor"]: m = yuv(c / K["sc"]); c = m * K["sc"]; ek("dinlenme", (dx * 64).mean() + adet(m).sum() / n * self.H)
                y = y + K["o2"] + c @ K["W"]
            h = h + y
        nx, x = self.oku("model.norm", h if son is None else h[[i - 1 for i in son]], self.son_g, self.son_s, A["rs"]); ek("cikti", adet(nx).sum(1).mean() * len(E)); return x @ E.float().T
    def dokum(self):
        """Token başına toplama sayısı; karşılaştırma: aynı modelin 8 bit transformer çarpmaları"""
        s = self.say_; n = s["n"]; g = lambda k: s.get(k, 0) / n; T = {k: g(k) for k in ("a_giris", "a_cikis", "kapi_giris", "sinyal_giris", "mlp_cikis", "dinlenme", "enerji", "donme", "qk", "v", "carpim")}; W = self.yogun(); qk = self.L * self.qh * self.hd * 2 * g("cift")
        return dict(toplama=T, katman=sum(T.values()), cikti=g("cikti"), carpma_katman=W + qk, carpma_cikti=self.w["model.embed_tokens.weight"].numel(), konusan=g("konusan") / self.L, acik=g("acik") / self.L, giris_darbe=g("giris_darbe") / self.L, cikis_darbe=g("cikis_darbe") / self.L)

def oku_ayar(s): return {k: float(v) if "." in v or "e" in v else int(v) for k, v in (x.split("=") for x in s.split(",") if "=" in x)}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--veri", default="."); ap.add_argument("--hazirlik", required=True); ap.add_argument("--bas", type=int, default=0); ap.add_argument("--parca", type=int, default=4); ap.add_argument("--uzunluk", type=int, default=256); ap.add_argument("--soru_adim", type=int, default=0); ap.add_argument("--eski_soru", action="store_true"); ap.add_argument("--cikti", default=""); ap.add_argument("--is_parcacigi", type=int, default=4)
    ap.add_argument("--deney", nargs="+", required=True, help="ayar=değer,...  (AYAR sözlüğü);  int8 = düz 8 bit transformer"); a = ap.parse_args(); torch.set_num_threads(a.is_parcacigi); t0 = time.time()
    m = TamSNN(a.model); m.kpencere = None; T = parcala(m, wiki("wikimedia/wikipedia", "20231101.tr", "train", 200000, 248, a.veri), a.uzunluk, a.bas + a.parca)[a.bas:]; S = [] if not a.soru_adim else (yeni_sorular() if not a.eski_soru else None); S = S[::a.soru_adim] if S else S
    def metin():
        k, z = [], []
        for p in T: y = m.kos(p); y = y if m.snn else y[1:]; k.append(F.cross_entropy(y[:-1], p[2:]).item()); z.append(y.argmax(-1))
        return k, z
    k0, z0 = metin(); so = a.soru_adim > 0; bil = [x[2] for x in sinav(m, S=S)] if so else []; m.kur(a.hazirlik); print(f"orijinal perplexity {math.exp(sum(k0) / len(k0)):.2f}" + (f", bilinen {sum(bil)}/{len(bil)}" if so else "") + f" | hazırlık {time.time() - t0:.0f}s", flush=True); R = {}
    for d in a.deney:
        t = time.time(); m.snn = d != "int8"; m.say_ = {}; SAY[0] = True; m.vadim = m.vadim_ = getattr(m, "vadim_", m.vadim)
        if not m.snn: m.vadim = None
        if m.snn: m.ayarla(oku_ayar(d))
        k, z = metin(); f = torch.tensor(k) - torch.tensor(k0); u = sum((x == y).float().mean().item() for x, y in zip(z, z0)) / len(z); o = m.dokum() if m.snn else None; m.say_ = None; SAY[0] = False
        r = R[d] = dict(kayip=100 * (math.exp(min(20, f.mean())) - 1), hata=200 * f.std().item() / len(f) ** 0.5 if len(f) > 1 else 0, uyum=100 * u); s = ""
        if so: r["koruma"] = 100 * sum(x[2] for x, b in zip(sinav(m, S=S, hangi=bil), bil) if b) / sum(bil); s = f" | bilinen cevap %{r['koruma']:5.1f}"
        if o: r["sayim"] = o; s += f" | toplama/çarpma katman {o['katman'] / o['carpma_katman']:.2f}, çıktı {o['cikti'] / o['carpma_cikti']:.2f} | konuşan {o['konusan']:.0f}, açık %{100 * o['acik']:.0f}, darbe {o['giris_darbe']:.2f}/{o['cikis_darbe']:.2f}"
        print(f"  {d:60s} | kayıp %{r['kayip']:7.1f} (±{r['hata']:.1f}) | aynı token %{100 * u:3.0f}{s} | {time.time() - t:.0f}s", flush=True)
    if a.cikti: json.dump(R, open(a.cikti, "w"), indent=1)
