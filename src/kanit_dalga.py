"""Dalga motorunun kanıtı: aynı küçük model iki ayrı yoldan hesaplanır, çift hassasiyetle.
  kisa   formüllerle (log2, üs, matris çarpımı)
  dongu  zaman adımı adım: yalnızca toplama/çıkarma, 2'nin katıyla kaydırma, karşılaştırma ve önceden hazırlanmış sabit tablolar. Değişen iki sinyal hiç çarpılmaz; darbe (-1, 0, +1) önündeki yükü ekler, çıkarır ya da dokunmaz
Ayrıca gerçek darbeler sayılır (token başına toplama)."""
import json, math, sys, time
import numpy as np
from tokenizers import Tokenizer
import hizli
L2 = math.log(2); SABIT = 0.6180339887 * 2.0 ** -10; AD = 10; ACI = np.array([math.atan(2.0 ** -i) for i in range(AD)]); KZ = float(np.prod([math.sqrt(1 + 4.0 ** -i) for i in range(14)])); P, R, RK, M1, PAY = 1024, 32, 16, 16, 2.0
yuv = lambda x: np.floor(np.abs(x + SABIT) + 0.5) * np.sign(x + SABIT)                   # her nöronda küçük sabit akım (eşiğin yaklaşık 1/1657'si; 2'nin katlarıyla çakışmasın diye): değerler iki adımın tam ortasında kalmaz
ekle = lambda s, x: np.where(s > 0, x, np.where(s < 0, -x, 0.0))                          # darbe kapısı: çarpma değil, ekle / çıkar / dokunma
class Kanit:
    karis = None
    def __init__(self, yol):
        H = hizli.Hizli(yol, 4); self.H, self.A, self.W = H, H.A, H.W; self.K = [{k: (np.asarray(v, np.float64) if not isinstance(v, float) else v) for k, v in K.items()} for K in H.K]; self.sg = [np.asarray(z, np.float64) for z in (H.sgs, H.ss)]; self.frek = H.frek.astype(np.float64); self.say = {}
        self.cosT = np.cos(2 * np.pi * np.arange(P) / P); self.C = np.array([[2.0 ** (f / R) * c for c in self.cosT] for f in range(R)]); r = self.A["rk"]; self.tab = np.array([round(r * math.log2(1 + 2 ** (-t / r))) for t in range(40 * r)])
    def ac(self, l, q): w, s = self.W[l][q]; return (w.reshape(len(w), -1, 64) * s[..., None].astype(np.float64)).reshape(w.shape)
    def art(self, k, v): self.say[k] = self.say.get(k, 0.0) + float(v)
    # ---- darbe döngüsü
    def atesle(self, V, esik, ad=None, kat=1):
        B = max(1, math.ceil(math.log2(max(1.0, float((np.abs(V) / esik).max()))))); self.B = max(getattr(self, "B", 0), B + 1); V = (V + SABIT * esik) * 2.0 ** -B
        for b in range(B, -1, -1):
            th = esik * (2 / 3 if b else 0.5); s = (V >= th).astype(np.float64) - (V <= -th); V = (V - s * esik) * 2
            if ad: self.art(ad, np.abs(s).sum() * kat)
            yield (self.karis(b) if self.karis else b), s
    def esik_bul(self, E, r):                                                            # hangi sabit eşiğe ulaştı -> üs (1/r'lik adım)
        k = np.arange(-60 * r, 60 * r + 1); return k[np.searchsorted(2.0 ** ((k[1:] - 0.5) / r), E, side="right")]
    def enerji(self, x, r, c, dongu):                                                    # -> log2 b, 1/r'lik tam sayı adım
        a = c / 32
        if not dongu: E = (yuv(x / a) * a * x).sum(-1, keepdims=True) / x.shape[-1]; return np.rint(r / 2 * np.log2(E))
        E = 0.0
        for b, s in self.atesle(x, a, "enerji"): E = E + ekle(s, x).sum(-1, keepdims=True) * 2.0 ** b
        k = np.arange(-60 * r, 60 * r + 1); return k[np.searchsorted(2.0 ** ((k[1:] - 0.5) * 2 / r), E * a / x.shape[-1], side="right")].astype(np.float64)
    def dalgala(self, q, g, kb, rb, olcek, konum, dongu):
        """(yük, kapı sabiti) -> faz adımı, log2 genlik adımı (1/R); -10^6 = sessiz"""
        m = q.shape[-1] // 2; z = q * g; a, b = z[..., :m].copy(), z[..., m:].copy(); t = a < 0; a, b = np.where(t, -a, a), np.where(t, -b, b); f = np.where(t, P / 2, 0.0); alfa = ACI * P / (2 * np.pi)
        for i in range(AD):                                                              # dönen nöron: iki yolda da adım adım, darbe s = +-1
            s = np.where(b >= 0, 1.0, -1.0); a, b = a + ekle(s, b) * 2.0 ** -i, b - ekle(s, a) * 2.0 ** -i; f = f + s * alfa[i]
        self.art("donen", 3 * AD * a.size) if dongu else None
        if not dongu: l = np.log2(np.maximum(a, 1e-300) / KZ) - kb / rb - math.log2(olcek); amp = np.where(l < -1, -10 ** 6, np.rint(l * R))
        else:
            k = np.arange(-40 * R, 40 * R + 1); T = (2.0 ** ((k[1:] - 0.5) / R)) * (KZ * olcek); amp = np.empty(a.shape); kb = np.broadcast_to(kb, a.shape[:-1] + (1,))      # eşikler, enerji nöronunun üssü kadar kaydırılmış sabit tablo
            for u in np.unique(kb): j = kb[..., 0] == u; amp[j] = np.where(a[j] < 0.5 * KZ * olcek * 2.0 ** (u / rb), -10 ** 6, k[np.searchsorted(T * 2.0 ** (u / rb), a[j], side="right")])
        return np.where(amp < -10 ** 5, 0, np.rint(f + konum) % P), amp
    def puan(self, fq, aq, fk, ak, bir, dongu):
        """Q dalgası x K dalgaları (bir başlık, [n, m] ve [n+1, m]) -> puan [n, n+1]; radyo: önce en güçlü 16 frekans"""
        n, m = fq.shape; S = np.full((n, n + 1), -np.inf); kal = np.zeros((n, n + 1), bool)
        for i in range(n):
            w = i + 2; o = np.argsort(-aq[i], kind="stable"); A = aq[i] + ak[:w]; D = ((fq[i] - fk[:w]) % P).astype(np.int64); ses = A > -10 ** 5
            if dongu: A_ = np.where(ses, A, 0).astype(np.int64); T = np.where(ses, self.C[A_ % R, D] * 2.0 ** (A_ // R), 0.0)      # sabit tablo + kaydırma
            else: T = np.where(ses, 2.0 ** (np.where(ses, A, 0) / R) * np.cos(2 * np.pi * (fq[i] - fk[:w]) / P), 0.0)
            s = T[:, o[:M1]].sum(1); k = s >= s.max() - (self.A["pen"] + PAY) / bir; k[0] = True; s = np.where(k, s + T[:, o[M1:]].sum(1), -np.inf); S[i, :w] = s; kal[i, :w] = k
            if dongu: self.art("qk", 3 * (M1 * w + (m - M1) * k.sum())); self.art("cift", w)
        return S
    def kos(self, ids, dongu):
        A, H = self.A, self.H; n = len(ids) - 1; hd, qh, kh = H.hd, H.qh, H.kh; m = hd // 2; e, s = H.E; h = (e[ids[1:]].reshape(n, -1, 64) * s[ids[1:]][..., None].astype(np.float64)).reshape(n, -1); konum = np.arange(1, n + 1)[:, None] * self.frek * P / (2 * np.pi); self.art("n", n) if dongu else None; iz = []
        def ileti(V, esik, W, ad, olcek=1.0):                                            # yük -> darbe -> sabit ağırlıklar
            if not dongu: return (yuv(V / esik) * olcek) @ W.T
            U = 0.0
            for b, s in self.atesle(V, esik, ad, W.shape[0]): U = U + 2.0 ** b * ((s * olcek) @ W.T)
            return U
        for l in range(H.L):
            K = self.K[l]; b = 2.0 ** (self.enerji(h, A["r"], K["ca"], dongu) / A["r"]); W = np.concatenate([self.ac(l, z) for z in "qkv"]); U = ileti(h * K["gas"], b, W, "a_giris", K["sa"]); i1, i2 = qh * hd, (qh + kh) * hd; al = lambda z: z.reshape(n, -1, hd).transpose(1, 0, 2); q, k, v = al(U[:, :i1]), al(U[:, i1:i2]), al(U[:, i2:])
            fq, aq = self.dalgala(q, K["gq"], self.enerji(q, A["rq"], K["cq"][:, None, None], dongu), A["rq"], K["sq"], konum, dongu); fk, ak = self.dalgala(k, K["gk"], self.enerji(k, A["rq"], K["ck"][:, None, None], dongu), A["rq"], K["sk"], konum, dongu); f0, a0 = self.dalgala(K["K0n"][:, None], np.ones(hd), 0.0, 1, 1.0, 0.0, dongu)
            fk, ak = np.concatenate([f0, fk], 1), np.concatenate([a0, ak], 1); bir = K["sq"] * K["sk"] / math.sqrt(hd); V = np.concatenate([K["V0"][:, None], v], 1); va, vo = K["va"][:, None], K["vo"][:, None]; p1, p2 = A["p1"], A["p2"]; o = np.zeros((qh, n, hd))
            Vs = [(b_, s_) for b_, s_ in self.atesle(V, va)] if dongu else yuv(V / va)     # V'nin darbeleri: bellekte bekler, kelimesi ateşleyince bırakılır
            for i in range(qh):
                j = i // (qh // kh); S = self.puan(fq[i], aq[i], fk[j], ak[j], bir, dongu); en = S.max(-1, keepdims=True)
                if not dongu: D = (en - S) * bir; p = np.where(D < A["pen"], 2.0 ** (-np.rint(np.where(np.isfinite(D), D, 0) * p1 / L2) / p1), 0.0); top = p.sum(-1, keepdims=True); O = p @ Vs[j]; ku = np.rint(np.log2(top) * p2); no = yuv(O / (2.0 ** (ku / p2) * vo[i] / va[j]))
                else:
                    dal = np.zeros((p1, n, hd)); sayi = np.zeros((p1, n, 1)); bitti = ~np.isfinite(S)
                    for t in range(int(A["pen"] * p1 / L2) + 2):                          # eşik iner; değen kelime ateşler, V darbeleri t adım gecikmeyle (etkisi yarılanmış) gelir
                        at = (S >= en - (t + 0.5) * L2 / p1 / bir) & (S > en - A["pen"] / bir) & ~bitti; bitti |= at; at = at.astype(np.float64); sayi[t % p1] += at.sum(-1, keepdims=True) * 2.0 ** -(t // p1)
                        if at.any():
                            for b_, s_ in Vs: dal[t % p1] += 2.0 ** (b_ - t // p1) * (at @ s_[j]); self.art("v", (at @ np.abs(s_[j])).sum())      # iki darbe birlikte: kelime ateşledi VE V darbesi var
                    ds = 2.0 ** (-np.arange(p1) / p1); O = sum(ds[z] * dal[z] for z in range(p1)); ku = self.esik_bul(sum(ds[z] * sayi[z] for z in range(p1)), p2); es = 2.0 ** (ku / p2) * vo[i] / va[j]; no = 0.0
                    for b_, s_ in self.atesle(O, es, "a_cikis", H.H): no = no + 2.0 ** b_ * s_
                o[i] = no * vo[i]
            h = h + o.transpose(1, 0, 2).reshape(n, -1) @ self.ac(l, "o").T
            b = 2.0 ** (self.enerji(h, A["r"], K["cm"], dongu) / A["r"]); W = np.concatenate([self.ac(l, "g"), self.ac(l, "u"), self.ac(l, "P")]); U = ileti(h * K["gms"], b, W, "mlp_giris", K["sm"]); g, u, c = U[:, :H.M], U[:, H.M:2 * H.M], U[:, 2 * H.M:]; r = A["rk"]
            if not dongu:
                t = np.floor(np.abs(g) * r / L2 + 0.5).astype(np.int64); ek = self.tab[np.minimum(t, len(self.tab) - 1)]; d = np.where(g >= 0, ek, t + ek); lk = np.rint(np.log2(np.maximum(np.abs(g), 1e-300)) * RK) - d; ac = (d <= 30 * r) & (2.0 ** (lk / RK) * K["ag"] >= K["es"]); y = np.where(ac, 2.0 ** ((lk + np.rint(np.log2(np.maximum(np.abs(u), 1e-300)) * RK)) / RK), 0.0); ny = yuv(y * np.where((g > 0) == (u > 0), 1.0, -1.0) / K["ady"]); X = (ny * K["ady"]) @ self.ac(l, "d")
            else:
                t = np.searchsorted((np.arange(1, 40 * r) - 0.5) * L2 / r, np.abs(g), side="right"); ek = self.tab[t]; d = np.where(g >= 0, ek, t + ek); lk = self.esik_bul(np.abs(g), RK) - d; esk = np.ceil(np.log2(K["es"] / K["ag"]) * RK - 1e-9); ac = (d <= 30 * r) & (lk >= esk); top = lk + self.esik_bul(np.abs(u), RK); ust = 2.0 ** (np.arange(RK) / RK); y = np.where(ac, ust[top % RK] * 2.0 ** (top // RK), 0.0); y = np.where((g > 0) == (u > 0), y, -y); self.art("kapi", ac.sum()); self.art("acik", ac.mean() / H.L); Wd = self.ac(l, "d").T; X = 0.0
                for b_, s_ in self.atesle(y, np.broadcast_to(K["ady"], y.shape), "mlp_cikis", H.H): X = X + 2.0 ** b_ * ((s_ * K["ady"]) @ Wd.T)
            X = X + ileti(c - K["k0"], K["sc"], self.ac(l, "R").T, "dinlenme", K["sc"]) + K["o2"]; h = h + X; iz.append(h)
        b = 2.0 ** (self.enerji(h, A["rs"], H.cs, dongu) / A["rs"]); gs, ss = self.sg; Z = []
        for i in range(0, len(e), 16384): Z.append(ileti(h * gs, b, (e[i:i + 16384].reshape(-1, H.H // 64, 64) * s[i:i + 16384][..., None].astype(np.float64)).reshape(-1, H.H), "cikti", ss))
        self.iz = iz; return np.concatenate(Z, 1)

if __name__ == "__main__":
    C, n = sys.argv[1], int(sys.argv[2]); tok = Tokenizer.from_file(C + "/qwen3-0.6b/tokenizer.json"); X = Kanit(C + "/hizli06"); ids0 = tok.encode(open(C + "/20231101.tr_train_200000_248.txt", encoding="utf-8").read(), add_special_tokens=False).ids; R_ = []
    M = {"Türkçe ansiklopedi": ids0[70 * 256:70 * 256 + n], "İngilizce": tok.encode("The human heart is a muscular organ that pumps blood through the body. It has four chambers, and it beats about one hundred thousand times every day, sending oxygen to every cell and carrying waste away.").ids[:n]}
    lp = lambda z: z - z.max(-1, keepdims=True) - np.log(np.exp(z - z.max(-1, keepdims=True)).sum(-1, keepdims=True)); ce = lambda z, p: float(-np.mean([lp(z)[i, p[i + 2]] for i in range(len(p) - 2)]))
    for ad, p in M.items():
        p = np.array([0] + list(p)); t = time.time(); a = X.kos(p, False); t1 = time.time() - t; X.say = {}; t = time.time(); b = X.kos(p, True); t2 = time.time() - t; A_ = X.iz; q = lp(a)
        s = dict(metin=ad, token=len(p) - 1, ayni_token=100 * float((a.argmax(-1) == b.argmax(-1)).mean()), en_buyuk_puan_farki=float(np.abs(a - b).max()), en_buyuk_puan=float(np.abs(a).max()), kl=float((np.exp(q) * (q - lp(b))).sum(-1).mean()), kayip_formul=ce(a, p), kayip_dongu=ce(b, p), en_cok_zaman_adimi=X.B, sure_formul=t1, sure_dongu=t2, sayim={k: v / X.say["n"] for k, v in X.say.items()}); R_.append(s)
        print(f"{ad} ({s['token']} token): aynı token %{s['ayni_token']:.1f} | en büyük puan farkı {s['en_buyuk_puan_farki']:.1e} (puanlar {s['en_buyuk_puan']:.0f}'a kadar) | KL {s['kl']:.1e} | kayıp formül {s['kayip_formul']:.4f}, döngü {s['kayip_dongu']:.4f} | en çok {X.B} zaman adımı | {t1:.0f}s / {t2:.0f}s", flush=True)
    X.karis = lambda b: {0: 3, 1: 0, 2: 4, 3: 1, 4: 5, 5: 2}.get(b, b); z = X.kos(p, True); X.karis = None; k = ce(z, p); R_.append(dict(denetim="son 6 darbe adımının zamanı karışık", kayip=k, dogru_sira=s["kayip_dongu"])); print(f"denetim, darbe zamanları karışık: kayıp {k:.2f} (doğru sırayla {s['kayip_dongu']:.2f})"); json.dump(R_, open(sys.argv[3], "w", encoding="utf-8"), indent=1, ensure_ascii=False)
