"""Tam SNN'in gerçek darbe döngüsü: tamsnn.py'deki kısayol kullanılmaz, her darbe zaman adımı adım işlenir. Amaç: kısayolun aynı sonucu verdiğini kanıtlamak.
Çalışırken izin verilen işlemler:  toplama/çıkarma,  kaydırma (2^b),  karşılaştırma,  sabit tabloya bakma.  İki değişen sinyal hiç çarpılmaz;
bir darbe yalnızca -1, 0, +1'dir ve önündeki yükü (sabit ağırlık veya o anki sinyal) ekler, çıkarır ya da hiç dokunmaz."""
import argparse, math, time, torch
import torch.nn.functional as F
from bilge_yol import wiki, parcala
from tamsnn import SABIT, TamSNN, oku_ayar
torch.set_grad_enabled(False); L2 = math.log(2)

def atesle(V, esik, son=0, ust=18):
    """Zar yükü V, eşik ölçüsü esik (enerji nöronunun ayarladığı).  |V| >= 2/3 esik ise darbe, yükten esik düşülür, kalan yük ikiye katlanır.  (b, darbe) verir; darbenin etkisi 2^b"""
    B = min(ust, max(1, math.ceil(math.log2(max(1.0, float((V.abs() / esik).max())))))); V = V * 2.0 ** -B; Dongu.sayac.append(B + 1)
    for b in range(B, -1, -1):
        th = esik * (2 / 3 if b else 0.5); s = (V >= th).float() - (V <= -th).float(); V = (V - s * esik) * 2; yield (Dongu.karis(b) if Dongu.karis else b), s
        if b == son: return

class Dongu(TamSNN):
    sayac, karis = [], None
    def tablo(self, r, a=-60, z=60): k = torch.arange(int(a * r), int(z * r) + 1).float(); return 2.0 ** (k / r), 2.0 ** ((k[1:] - 0.5) / r)      # değerler ve aralarındaki eşikler (sabit)
    def enerji_b(self, V, r, c):
        """Enerji nöronu: her nöron kendi darbesiyle kendi yükünü ekler (toplam V^2); hangi eşiğe ulaştığı b'yi verir"""
        a = c * 2.0 ** -5; E = 0
        for b, s in atesle(V, a, ust=26): E = E + torch.where(s > 0, V, torch.where(s < 0, -V, torch.zeros(()))).sum(-1, keepdim=True) * 2.0 ** b
        E = E * a / V.shape[-1]; k, _ = self.tablo(r); return k[torch.bucketize(E, 2.0 ** ((torch.arange(-60 * r + 1, 60 * r + 1).float() - 0.5) * 2 / r), right=True)]
    def kos_dongu(self, ids, verilen=None):
        A, w, n, hd, qh, kh = self.A, self.w, len(ids) - 1, self.hd, self.qh, self.kh; y = qh // kh; E = w["model.embed_tokens.weight"]; h = E[ids[1:]].float(); gor = torch.ones(n, n + 1, dtype=torch.bool).tril(1); kon = torch.arange(1, n + 1); a = kon[:, None] * self.frek[None]; a = torch.cat([a, a], -1); co, si = ((f * A["don"]).round().clamp(-127, 127) / A["don"] for f in (a.cos(), a.sin())); ters = lambda x: torch.cat([-x[..., hd // 2:], x[..., :hd // 2]], -1); self.iz = []
        for l in range(self.L):
            p, K = f"model.layers.{l}.", self.K[l]; W = lambda q: w[p + q + ".weight"].float().T
            if verilen is not None: h = verilen[l]                                     # denetim: her katman kısayolla aynı girdiyi alır
            # attention girişi: h darbeye çevrilir (kaydırma + enerji nöronunun ayarladığı eşik), darbeler sabit ağırlıkları toplar
            b_ = self.enerji_b(h, A["r"], self.cb[p + "input_layernorm"]); Q = Ke = V = 0; sa = K["sa"]
            for b, s in atesle(h * (K["ga"] / sa), b_): e = 2.0 ** b; Q = Q + e * (s @ (sa[:, None] * W("self_attn.q_proj"))); Ke = Ke + e * (s @ (sa[:, None] * W("self_attn.k_proj"))); V = V + e * (s @ (sa[:, None] * W("self_attn.v_proj")))
            Q, Ke, V = (z.view(n, -1, hd).transpose(0, 1) for z in (Q, Ke, V)); D = []
            for z, g, sz, ad in ((Q, K["gq"], K["sq"], "q"), (Ke, K["gk"], K["sk"], "k")):
                bz = self.enerji_b(z, A["rq"], self.cb[p + f"self_attn.{ad}_norm"][:, None, None]); R = 0
                for b, s in atesle(z * g, bz * (sz / 2)): R = R + 2.0 ** (b - 1) * (s * co + ters(s) * si)          # her darbe iki sabit konum sinapsını sürer
                D.append(R)
            nk = 0
            for b, s in atesle(D[1] + SABIT, torch.ones(())): nk = nk + 2.0 ** b * s
            k0 = 0
            for b, s in atesle(self.K0[l].float(), torch.tensor(K["sk"])): k0 = k0 + 2.0 ** b * s
            nk = torch.cat([k0[:, None], nk], 1).repeat_interleave(y, 0).transpose(1, 2); S = 0
            for b, s in atesle(D[0] + SABIT, torch.ones(())): S = S + 2.0 ** b * (s @ nk)                                 # Q darbesi, o anki K yükünü ekler veya çıkarır
            # V tam sayıya (darbeyle), sonra kelimelerin yarışı: eşik öndekinden aşağı iner, eşiğe değen kelime ateşler ve V'sini ekler
            nv = 0
            for b, s in atesle(torch.cat([self.V0[l].float()[:, None], V], 1), K["va"][:, None]): nv = nv + 2.0 ** b * s
            nv = nv.repeat_interleave(y, 0); bir = hd ** 0.5 / (K["sq"] * K["sk"]); S = S.masked_fill(~gor, -math.inf); lider = S.amax(-1, keepdim=True); r = A["p1"]; T = int(A["pen"] * r / L2) + 1; dal = torch.zeros(r, qh, n, hd); say = torch.zeros(r, qh, n, 1); bitti = ~gor.expand_as(S)
            for t in range(T + 1): at = (S >= lider - (t + 0.5) * L2 / r * bir) & (S > lider - A["pen"] * bir) & ~bitti; bitti = bitti | at; at = at.float(); dal[t % r] += 2.0 ** -(t // r) * (at @ nv); say[t % r] += 2.0 ** -(t // r) * at.sum(-1, keepdim=True)
            kes = 2.0 ** (-torch.arange(r).float() / r); O = (dal * kes[:, None, None, None]).sum(0); top = (say * kes[:, None, None, None]).sum(0); dg, es = self.tablo(A["p2"]); top = dg[torch.bucketize(top, es, right=True)]; X = 0                    # dallar ana gövdeye sabit sinapsla bağlı
            va = K["va"].repeat_interleave(y, 0)[:, None]; vo = K["vo"][:, None]
            for b, s in atesle(O + top * (vo / va * SABIT), top * (vo / va)): X = X + 2.0 ** b * ((s * vo).transpose(0, 1).reshape(n, -1) @ W("self_attn.o_proj"))
            h = h + X
            # MLP: uzak nöron geç darbeleri dinlemez; bütün kararlar sabit eşiklerle karşılaştırma
            b_ = self.enerji_b(h, A["r"], self.cb[p + "post_attention_layernorm"]); sm = K["sm"]; G, U, P = sm[:, None] * W("mlp.gate_proj"), sm[:, None] * W("mlp.up_proj"), sm[:, None] * K["P"]; d = [(b, s) for b, s in atesle(h * (K["gm"] / sm), b_)]; r = A["rk"]; KB = 5; tb, te = torch.arange(0, 4096), (torch.arange(1, 4096).float() - 0.5) * L2 / r; ek = (r * (1 + 2.0 ** (-tb / r)).log2()).round(); us = lambda g: (lambda t: 2.0 ** (torch.where(g >= 0, ek[t], t + ek[t]) / r))(torch.bucketize(g.abs(), te, right=True))
            g = u = c = 0
            if A["dinle"]:
                for b, s in d: g = g + 2.0 ** b * (s @ G) if b >= KB else g
                pay = 1 / us(g if torch.is_tensor(g) else torch.zeros(n, self.M)); bg = sum(((pay + 0.1) * 2.0 ** b <= K["tG"]).float() for b in range(1, KB + 1))
                for b, s in d: g = g + 2.0 ** b * (s @ G) * (bg <= b) if b < KB else g
            else:
                for b, s in d: g = g + 2.0 ** b * (s @ G)
            ge = us(g); ac = g.abs() >= K["es"] / K["ag"] * ge; bu = sum((g.abs() * 2.0 ** b <= K["tU"] * ge).float() for b in range(1, KB + 1)) if A["dinle"] else torch.zeros_like(g)
            for b, s in d: u = u + 2.0 ** b * (s @ U) * ((bu <= b) if b < KB else 1.0); c = c + 2.0 ** b * (s @ P)
            Y = 0
            for b, s in atesle(g * ac, K["sg"] * ge): Y = Y + 2.0 ** b * torch.where(s > 0, u, torch.where(s < 0, -u, torch.zeros(())))      # kapının darbesi, o anki sinyali ekler veya çıkarır
            X = 0
            for b, s in atesle(Y, K["sd"] / K["sg"]): X = X + 2.0 ** b * ((s * K["sd"]) @ W("mlp.down_proj"))
            for b, s in atesle(c - K["k0"], K["sc"]): X = X + 2.0 ** b * ((s * K["sc"]) @ K["W"])
            h = h + X + K["o2"]; self.iz.append(h.clone())
        b_ = self.enerji_b(h, A["rs"], self.cb["model.norm"]); Z = 0
        for b, s in atesle(h * (self.son_g / self.son_s), b_): Z = Z + 2.0 ** b * ((s * self.son_s) @ E.float().T)
        return Z

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--veri", default="."); ap.add_argument("--hazirlik", required=True); ap.add_argument("--uz", type=int, default=48); ap.add_argument("--parca", type=int, default=2); ap.add_argument("--ayar", default="ince=0.05,koor=8,dinle=0.5,p1=2"); ap.add_argument("--cift", action="store_true", help="çift hassasiyet: yuvarlama hatası iki kodu ayırmasın"); a = ap.parse_args(); torch.set_num_threads(4)
    if a.cift: torch.set_default_dtype(torch.float64); torch.Tensor.float = lambda x: x.double(); CIFT = True
    m = Dongu(a.model); m.kpencere = None; T = [p[:a.uz + 1] for p in parcala(m, wiki("wikimedia/wikipedia", "20231101.tr", "train", 200000, 248, a.veri), 256, 6 + a.parca)[6:]]; m.kur(a.hazirlik); m.snn = True; m.ayarla(oku_ayar(a.ayar)); ce = lambda z, p: F.cross_entropy(z[:-1], p[2:]).item()
    for i, p in enumerate(T):
        t = time.time(); z = m.kos(p); t1 = time.time() - t; Dongu.sayac.clear(); t = time.time(); y = m.kos_dongu(p); t2 = time.time() - t; q = z.log_softmax(-1); d = (z - y).abs()
        print(f"metin {i + 1} ({a.uz} kelime parçası): kısayol kayıp {ce(z, p):.4f} {t1:.0f}s | GERÇEK DÖNGÜ kayıp {ce(y, p):.4f} {t2:.0f}s | aynı token %{100 * (z.argmax(-1) == y.argmax(-1)).float().mean():.1f} | sapma (KL) {float((q.exp() * (q - y.log_softmax(-1))).sum(-1).mean()):.2e} | en büyük puan farkı {float(d.max()):.2e} (puanlar {float(z.abs().max()):.0f}'a kadar) | zaman adımı ortalama {sum(Dongu.sayac) / len(Dongu.sayac):.1f}, en çok {max(Dongu.sayac)}", flush=True)
    if a.cift: raise SystemExit
    Dongu.karis = lambda b: {0: 3, 1: 0, 2: 4, 3: 1, 4: 5, 5: 2}.get(b, b); y = m.kos_dongu(T[0]); print(f"denetim, son 6 adımın sırası karışık: kayıp {ce(y, T[0]):.2f} (doğru sırayla {ce(m.kos(T[0]), T[0]):.2f})"); Dongu.karis = None
