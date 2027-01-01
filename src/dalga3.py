"""Dalga motoru + uzak nöron kuralı + tam işlem sayımı. Amaç: Türkçe cevapları korurken işlemi azaltmak.
  pen       uzak nöron kuralı (dünkü): kapı noktasına uzak nöron son 5 adımın darbelerini beklemez; izin verilen hata = pen x çıkış darbe adımının gürültüsü (0 = kapalı)
  penu      aynı kural sinyal tarafında (verilmezse pen)
  giris mlp dikkat cikis   o parçanın darbe adımını böler (2 = iki kat ince, 0.5 = iki kat kaba);  esk  etki eşiğini çarpar"""
import math, sys, time, json
import numpy as np
import hizli
from hizli import L2, SABIT, _nokta_g, carp_g, guc, njit, prange, yuv
from dalga2 import Dalga2, dikkat_v
import os; KB = int(os.environ.get('KB', 5))      # uzak nöron en fazla kaç son adımı beklemeyebilir
@njit(fastmath=True)
def oku(h, gs, s, r, c, X, D):
    """zar yükü -> darbe; X[b]: son b adım gelmeden önceki birikim, D[b]: b. adımda gelen darbe sayısı (D[KB]: daha önce gelenler)"""
    b0 = np.float32(1) / np.float32(guc(h, r, c)); D[:] = 0
    for j in range(h.size):
        v = h[j] * gs[j] * b0 + SABIT; B = KB
        while abs(v) > 2.0 ** B: B += 1
        V = v * 2.0 ** -B; top = 0.0
        for b in range(B, -1, -1):
            th = 2 / 3 if b else 0.5
            s_ = 1.0 if V >= th else -1.0 if V <= -th else 0.0
            V = (V - s_) * 2
            if s_ != 0: top += s_ * 2.0 ** b; D[min(b, KB)] += 1
            if b <= KB: X[b, j] = top * s[j]
@njit(parallel=True, fastmath=True)
def gurultu(G, sg, s2):
    y = np.empty(G.shape[0], np.float32)
    for i in prange(G.shape[0]):
        t = 0.0
        for q in range(sg.shape[1]):
            for j in range(64): a = G[i, q * 64 + j] * sg[i, q]; t += a * a * s2[q * 64 + j]
        y[i] = math.sqrt(t / 12)
    return y
@njit(fastmath=True)
def basamak(n):
    a = abs(int(n)); x = (3 * a) ^ a; c = 0
    while x: c += x & 1; x >>= 1
    return c
@njit(parallel=True, fastmath=True)
def mlp(G, U, D, sg, su, sd, X, ag, es, ady, tab, r, R, tG, tU, tampon, say):
    """say[t, :]: 0 açık, 1 çıkış darbesi, sonra kapıyı ve sinyali kaçıncı adıma kadar dinleyenlerin sayısı"""
    M, H = G.shape; nt = tampon.shape[0]; rl = np.float32(r) / L2
    for t in prange(nt):
        b = tampon[t]; b[:] = 0; sy = say[t]
        for i in range(t * M // nt, (t + 1) * M // nt):
            if tG[i] > 0:
                g = _nokta_g(G[i], sg[i], X[KB]); d = int(abs(g) * rl + np.float32(0.5)); k2 = tab[min(d, tab.size - 1)]; d = k2 if g >= 0 else d + k2; w = tG[i] / (2.0 ** (-d / r) + 0.1); q = 0
                while q < KB and w >= 2.0 ** (q + 1): q += 1
                if q < KB: g = _nokta_g(G[i], sg[i], X[q])
            else: q = 0; g = _nokta_g(G[i], sg[i], X[0])
            sy[2 + q] += 1; d = int(abs(g) * rl + np.float32(0.5)); k2 = tab[min(d, tab.size - 1)]; d = k2 if g >= 0 else d + k2
            if d > 30 * r or g == 0: continue
            lk = np.rint(math.log2(abs(g)) * R) / R - d / r; k = 2.0 ** lk
            if k * ag[i] < es: continue
            q = 0
            if tU[i] > 0:
                w = tU[i] / k
                while q < KB and w >= 2.0 ** (q + 1): q += 1
            sy[0] += 1; sy[3 + KB + q] += 1; u = _nokta_g(U[i], su[i], X[q])
            if u == 0: continue
            y = 2.0 ** (lk + np.rint(math.log2(abs(u)) * R) / R); n = np.floor(y / ady[i] + 0.5)
            if n == 0: continue
            sy[1] += basamak(n); a = np.float32(n * ady[i] * (1.0 if (g > 0) == (u > 0) else -1.0)); w_ = D[i]
            for z in range(sd.shape[1]):
                v = a * sd[i, z]; p = z * 64
                for j in range(64): b[p + j] += v * w_[p + j]
    c = np.zeros(H, np.float32)
    for t in range(nt):
        for j in range(H): c[j] += tampon[t, j]
    return c
@njit(fastmath=True)
def say_o(o, vo):
    c = 0
    for i in range(o.shape[0]):
        for j in range(o.shape[1]): c += basamak(np.rint(o[i, j] / vo[i, j]))
    return c

class Dalga3(Dalga2):
    def __init__(self, yol, uzunluk=512, n=4):
        super().__init__(yol, uzunluk, n); self.K0 = [dict(k) for k in self.K]; self.nt = n; self.XB = np.zeros((KB + 1, self.H), np.float32); self.dn = [np.sqrt(((d.reshape(len(d), -1, 64) * s[..., None]) ** 2).sum((1, 2))).astype(np.float32) for d, s in (W["d"] for W in self.W)]; self.ayar3("")
    def ayar3(self, s):
        a = dict(kq=0, kk=0, kv=0, pen=0.0, penu=None, giris=1, mlp=1, dikkat=1, cikis=1, esk=1); a.update({k: float(v) for k, v in (x.split("=") for x in s.split(",") if "=" in x)}); self.ayar(""); self.M = len(self.W[0]["g"][0]); self.K = [dict(k) for k in self.K0];      # dalga2'de M radyonun frekans sayısıydı, burada nöron sayısı
        a["penu"] = a["pen"] if a["penu"] is None else a["penu"]; f = np.float32
        for l, k in enumerate(self.K):
            dl = k["ady"][0] * self.dn[l][0] / math.sqrt(12); k["gas"], k["sa"], k["gms"], k["sm"], k["vo"], k["ady"] = k["gas"] * f(a["giris"]), k["sa"] / f(a["giris"]), k["gms"] * f(a["mlp"]), k["sm"] / f(a["mlp"]), k["vo"] / f(a["dikkat"]), k["ady"] / f(a["cikis"]); k["es"] = k["es"] * a["esk"]; W = self.W[l]; s2 = k["sm"] ** 2
            k["tG"] = (a["pen"] * dl / (k["ag"] * gurultu(*W["g"], s2))).astype(f) if a["pen"] else np.zeros(self.M, f); k["tU"] = (a["penu"] * dl / (self.dn[l] * gurultu(*W["u"], s2))).astype(f) if a["penu"] else np.zeros(self.M, f)
        self.T = {}; self.kac = {"q": int(a["kq"]), "k": int(a["kk"]), "v": int(a["kv"])}      # kq: Q son kaç adımı dinlemez
    def art(self, k, v): self.T[k] = self.T.get(k, 0.0) + float(v)
    def adim(self, tok, cikti=True):
        if self.duz: return super().adim(tok, cikti)
        A, t, o, X = self.A, self.t, self.o, self.XB; e, s = self.E; h = (e[tok].reshape(-1, 64) * s[tok][:, None]).reshape(-1).astype(np.float32); D = np.zeros(KB + 1); H, M, hd = self.H, self.M, self.hd; konum = t * self.frek.astype(np.float64) * self.P / (2 * np.pi); qk0 = self.say[:, 0].sum(); ko0 = self.say[:, 5].sum(); nt = len(self.tampon)
        for l in range(self.L):
            K, W = self.K[l], self.W[l]; oku(h, K["gas"], K["sa"], A["r"], K["ca"], X, D); q, k, v = (carp_g(*W[z], X[self.kac[z]]).reshape(-1, hd) for z in "qkv"); [self.art("a_giris", D[self.kac[z]:].sum() * n_ * hd) for z, n_ in (("q", self.qh), ("k", self.kh), ("v", self.kh))]
            dikkat_v(q, k, v, konum, K["gq"], K["gk"], K["cq"], K["ck"], K["sq"], K["sk"], K["va"], K["vo"], A["rq"], A["p1"], A["p2"], A["pen"], self.KB[l], self.VB[l], t, o, self.P, self.R, self.adim_, self.M_, self.pay, self.say); self.art("a_cikis", say_o(o, K["vo"]) * H); h = h + carp_g(*W["o"], o.reshape(-1))
            oku(h, K["gms"], K["sm"], A["r"], K["cm"], X, D); sy = np.zeros((nt, 2 * KB + 4)); c = mlp(W["g"][0], W["u"][0], W["d"][0], W["g"][1], W["u"][1], W["d"][1], X, K["ag"], K["es"], K["ady"], self.tab, A["rk"], self.Rk, K["tG"], K["tU"], self.tampon, sy); sy = sy.sum(0); f = lambda z: D[KB] * z.sum() + sum(D[b] * z[:b + 1].sum() for b in range(KB))
            self.art("kapi", f(sy[2:3 + KB])); self.art("sinyal", f(sy[3 + KB:4 + 2 * KB])); self.art("mlp_cikis", sy[1] * H); self.art("dinlenme", D.sum() * 64 + 64 * 1.5 * H); self.art("acik", sy[0] / M / self.L); h = h + c; hizli.akim(*W["P"], K["k0"], K["sc"], *W["R"], K["o2"], X[0], h)
        self.art("qk", self.say[:, 0].sum() - qk0); self.art("v", (self.say[:, 5].sum() - ko0) * hd * 2); self.art("n", 1); self.art("cift", t + 1); self.t += 1
        if not cikti: return None
        oku(h, self.sgs, self.ss, A["rs"], self.cs, X, D); return carp_g(*self.E, X[0])
    @property
    def M_(self): return self.__dict__.get("Mr", 16)
    def oran(self):
        T = {k: v / self.T["n"] for k, v in self.T.items()}; W = self.L * (self.H * (self.qh + 2 * self.kh) * self.hd + self.qh * self.hd * self.H + 3 * self.M * self.H) + self.L * self.qh * self.hd * 2 * T["cift"]; d = {k: T[k] / W for k in ("a_giris", "a_cikis", "kapi", "sinyal", "mlp_cikis", "dinlenme", "qk", "v")}; return sum(d.values()), d, T["acik"]

if __name__ == "__main__":                                                                 # ayar araması: sınav soruları kullanılmaz, yalnızca ayrı metinler
    from tokenizers import Tokenizer
    C, N, adet, bas = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); tok = Tokenizer.from_file(C + "/qwen3-0.6b/tokenizer.json"); ids = tok.encode(open(C + "/20231101.tr_train_200000_248.txt", encoding="utf-8").read(), add_special_tokens=False).ids; H = Dalga3(C + "/hizli06", N + 8); P_ = [ids[(bas + 3 * i) * 256:(bas + 3 * i) * 256 + N] for i in range(adet)]
    def oku_(duz):
        Z, k = [], []
        for p in P_:
            H.sifirla(duz)
            for j, x in enumerate(p[:-1]): z = H.adim(x).astype(np.float64); z -= z.max(); z -= np.log(np.exp(z).sum()); Z.append(z.astype(np.float32)); k.append(-z[p[j + 1]])
        return Z, np.array(k)
    z0, k0 = oku_(True); print(f"{len(k0)} token, düz 8 bit perplexity {math.exp(k0.mean()):.1f}", flush=True)
    for s in sys.argv[5:]:
        H.ayar3(s); t = time.time(); z, k = oku_(False); w, d, ac = H.oran(); print(f"{s:44s} | sapma {np.mean([float((np.exp(b) * (b - a)).sum()) for a, b in zip(z, z0)]):.4f} | kayıp %{100 * (math.exp((k - k0).mean()) - 1):5.1f} | toplama/çarpma {w:.2f} ({' '.join(f'{x} {y:.3f}' for x, y in d.items())}) | açık %{100 * ac:.0f} | {time.time() - t:.0f}s", flush=True)
