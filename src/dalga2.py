"""Dalga motoru: Q·K, kapı ve normalizasyon genlik-faz olarak. Şema: Baran Akyol. Eğitim yok, öğrenilmiş ağırlıklar aynen.
  dönen nöron   (a, b) çiftini adım adım döndürür: s = işaret(b) darbesi;  a += s b / 2^i;  b -= s a / 2^i;  faz += s atan(2^-i).  Sonda b = 0, a = sabit x genlik.  Yalnızca kaydırma, toplama, sabit sinaps
  genlik        log2 olarak tutulur (ateşleme zamanı);  normalizasyon = enerji nöronunun log2'sini çıkarmak;  konum = faza sabit eklemek
  Q·K           toplam_f 2^(aq + ak) cos(fq - fk):  çıkarma, toplama, sabit kosinüs tablosu, kaydırma
  V             kelime D puan geride kalınca kendi V darbelerini o kadar gecikmeyle bırakır: 2^-gecikme, sabit bağlantı
  kapı          log2|kapı| - yarış gecikmesi + log2|sinyal|:  toplama
  radyo         önce Q'nun en güçlü M frekansı dinlenir; öndekinden pen + pay puan geride kalan kelime için gerisi dinlenmez. Yalnızca başlangıç nöronu kalırsa başlık susar (sabit çıkış)"""
import math, sys, time
import numpy as np
from tokenizers import Tokenizer
import hizli
from hizli import L2, SABIT, _nokta_g, guc, njit, prange, yuv
ACI = np.array([math.atan(2.0 ** -i) for i in range(14)], np.float64); KAZANC = float(np.prod([math.sqrt(1 + 4.0 ** -i) for i in range(14)]))

@njit(fastmath=True)
def donen(a, b, P, adim):                                                                # -> faz (P adımlı saatte), genlik
    f = 0.0
    if a < 0: a, b, f = -a, -b, math.pi
    for i in range(adim):
        s = 1.0 if b >= 0 else -1.0; h = 2.0 ** -i; a, b = a + s * b * h, b - s * a * h; f += s * ACI[i]
    return f * P / (2 * math.pi), a / KAZANC
@njit(fastmath=True)
def dalgala(q, g, olcek, konum, P, R, adim, y):                                          # q [hd] yük -> y[:m] faz adımı, y[m:] log2 genlik
    m = q.size // 2; lo = math.log2(olcek)
    for j in range(m):
        f, A = donen(float(q[j] * g[j]), float(q[j + m] * g[j + m]), P, adim); l = math.log2(A) - lo if A > 0 else -99.0
        if l < -1: y[j] = 0; y[j + m] = -99
        else: y[j] = np.rint(f + konum[j]) % P; y[j + m] = np.rint(l * R) / R
@njit(parallel=True, fastmath=True)
def dikkat(q, k, v, konum, gq, gk, cq, ck, sq, sk, va, vo, rq, p1, p2, pen, KB, VB, t, o, P, R, adim, cosT, M, pay, say):
    ka = q.shape[0] // k.shape[0]; hd = q.shape[1]; m = hd // 2; bir = sq * sk / math.sqrt(hd)
    for i in range(k.shape[0]):
        dalgala(k[i], gk, guc(k[i], rq, ck[i]) * sk, konum, P, R, adim, KB[i, t])
        for j in range(hd): VB[i, t, j] = yuv(v[i, j] / va[i, j]) * va[i, j]
    for i in prange(q.shape[0]):
        y = np.empty(hd, np.float32); S = np.zeros(t + 1); K = KB[i // ka]; V = VB[i // ka]; u = o[i]; u[:] = 0; dalgala(q[i], gq, guc(q[i], rq, cq[i]) * sq, konum, P, R, adim, y); sira = np.argsort(-y[m:]) if M < m else np.arange(m); n1 = min(M, m)
        for w in range(t + 1):
            s = 0.0
            for e in range(n1):
                j = sira[e]
                if y[j + m] > -50 and K[w, j + m] > -50: s += 2.0 ** (y[j + m] + K[w, j + m]) * cosT[int(y[j] - K[w, j]) % P]
            S[w] = s
        kalan = t + 1
        if M < m:
            es = S.max() - (pen + pay) / bir; kalan = 0
            for w in range(t + 1):
                if S[w] < es and w > 0: S[w] = -1e30; continue                           # başlangıç nöronu her zaman dinlenir
                s = S[w]; kalan += 1
                for e in range(n1, m):
                    j = sira[e]
                    if y[j + m] > -50 and K[w, j + m] > -50: s += 2.0 ** (y[j + m] + K[w, j + m]) * cosT[int(y[j] - K[w, j]) % P]
                S[w] = s
        en = S.max(); top = 0.0; pr = p1 / L2; ko = 0
        for w in range(t + 1):
            D = (en - S[w]) * bir
            if D < pen:
                p = np.float32(2.0 ** (-np.rint(D * pr) / p1)); top += p; ko += 1
                for j in range(hd): u[j] += p * V[w, j]
        ust = np.float32(2.0 ** (np.rint(np.log2(top) * p2) / p2))
        for j in range(hd): u[j] = yuv(u[j] / (ust * vo[i, j]) + SABIT) * vo[i, j]
        say[i, 0] += 3 * (n1 * (t + 1) + (m - n1) * kalan); say[i, 1] += t + 1; say[i, 2] += kalan; say[i, 3] += 1; say[i, 4] += (kalan == 1); say[i, 5] += ko
@njit(fastmath=True)
def vektor(y, P):                                                                        # (faz, log2 genlik) -> (genlik cos, genlik sin): tablo ile aynı toplamı veren hızlı kısayol
    m = y.size // 2
    for j in range(m):
        A = 2.0 ** y[j + m] if y[j + m] > -50 else 0.0; f = y[j] * 2 * math.pi / P; y[j] = A * math.cos(f); y[j + m] = A * math.sin(f)
@njit(parallel=True, fastmath=True)
def dikkat_v(q, k, v, konum, gq, gk, cq, ck, sq, sk, va, vo, rq, p1, p2, pen, KB, VB, t, o, P, R, adim, M, pay, say):
    """dikkat'in aynısı, kısayolla"""
    ka = q.shape[0] // k.shape[0]; hd = q.shape[1]; m = hd // 2; bir = np.float32(sq * sk / math.sqrt(hd))
    for i in prange(k.shape[0]):
        dalgala(k[i], gk, guc(k[i], rq, ck[i]) * sk, konum, P, R, adim, KB[i, t]); vektor(KB[i, t], P)
        for j in range(hd): VB[i, t, j] = yuv(v[i, j] / va[i, j]) * va[i, j]
    for i in prange(q.shape[0]):
        y = np.empty(hd, np.float32); S = np.zeros(t + 1, np.float32); K = KB[i // ka]; V = VB[i // ka]; u = o[i]; u[:] = 0; dalgala(q[i], gq, guc(q[i], rq, cq[i]) * sq, konum, P, R, adim, y); n1 = min(M, m); kalan = t + 1
        if M >= m:
            vektor(y, P)
            for w in range(t + 1):
                s = np.float32(0)
                for j in range(hd): s += y[j] * K[w, j]
                S[w] = s
        else:
            sira = np.argsort(-y[m:]); vektor(y, P); y1 = np.zeros(hd, np.float32); y2 = y.copy(); ix = np.empty(2 * n1, np.int64)
            for e in range(n1): ix[e] = sira[e]; ix[e + n1] = sira[e] + m
            for e in range(2 * n1): y1[e] = y[ix[e]]; y2[ix[e]] = 0
            for w in range(t + 1):
                s = np.float32(0)
                for e in range(2 * n1): s += y1[e] * K[w, ix[e]]
                S[w] = s
            es = S.max() - np.float32((pen + pay) / bir); kalan = 0
            for w in range(t + 1):
                if S[w] < es and w > 0: S[w] = -1e30; continue
                s = np.float32(0); kalan += 1
                for j in range(hd): s += y2[j] * K[w, j]
                S[w] += s
        en = S.max(); top = np.float32(0); pr = np.float32(p1 / L2); ko = 0
        for w in range(t + 1):
            D = (en - S[w]) * bir
            if D < pen:
                p = np.float32(2.0 ** (-np.rint(D * pr) / p1)); top += p; ko += 1
                for j in range(hd): u[j] += p * V[w, j]
        ust = np.float32(2.0 ** (np.rint(np.log2(top) * p2) / p2))
        for j in range(hd): u[j] = yuv(u[j] / (ust * vo[i, j]) + SABIT) * vo[i, j]
        say[i, 0] += 3 * (n1 * (t + 1) + (m - n1) * kalan); say[i, 1] += t + 1; say[i, 2] += kalan; say[i, 3] += 1; say[i, 4] += (kalan == 1); say[i, 5] += ko
@njit(parallel=True, fastmath=True)
def mlp(G, U, D, sg, su, sd, x, ag, es, ady, tab, r, R, tampon):
    M, H = G.shape; nt = tampon.shape[0]; rl = np.float32(r) / L2
    for t in prange(nt):
        b = tampon[t]; b[:] = 0
        for i in range(t * M // nt, (t + 1) * M // nt):
            g = _nokta_g(G[i], sg[i], x); d = int(abs(g) * rl + np.float32(0.5)); k2 = tab[min(d, tab.size - 1)]; d = k2 if g >= 0 else d + k2
            if d > 30 * r or g == 0: continue
            lk = np.rint(math.log2(abs(g)) * R) / R - d / r                              # kapının log2 genliği, yarış gecikmesi kadar düşük
            if 2.0 ** lk * ag[i] < es: continue
            u = _nokta_g(U[i], su[i], x)
            if u == 0: continue
            y = 2.0 ** (lk + np.rint(math.log2(abs(u)) * R) / R); n = np.floor(y / ady[i] + 0.5)
            if n == 0: continue
            a = np.float32(n * ady[i] * (1.0 if (g > 0) == (u > 0) else -1.0)); w = D[i]
            for q in range(sd.shape[1]):
                v = a * sd[i, q]; p = q * 64
                for j in range(64): b[p + j] += v * w[p + j]
    c = np.zeros(H, np.float32)
    for t in range(nt):
        for j in range(H): c[j] += tampon[t, j]
    return c

ESKI = hizli.dikkat, hizli.mlp
class Dalga2(hizli.Hizli):
    P, R, adim_, Rk, M, pay, vek = 1024, 32, 10, 16, 16, 2.0, 1
    def sifirla(self, duz):
        super().sifirla(duz); self.say = np.zeros((self.qh, 6)); self.cosT = np.cos(2 * np.pi * np.arange(self.P) / self.P); m = self.hd // 2; bos = np.zeros(m); bir = np.ones(self.hd, np.float32)
        if not duz:
            for l in range(self.L):
                for i in range(self.kh): dalgala(self.K[l]["K0n"][i], bir, 1.0, bos, self.P, self.R, self.adim_, self.KB[l, i, 0]); vektor(self.KB[l, i, 0], self.P) if self.vek else None
        def dk(q, k, v, co, si, gq, gk, cq, ck, sq, sk, va, vo, rq, p1, p2, pen, KB, VB, t, o): (lambda *a: dikkat_v(*a, self.M, self.pay, self.say) if self.vek else dikkat(*a, self.cosT, self.M, self.pay, self.say))(q, k, v, t * self.frek.astype(np.float64) * self.P / (2 * np.pi), gq, gk, cq, ck, sq, sk, va, vo, rq, p1, p2, pen, KB, VB, t, o, self.P, self.R, self.adim_)
        def ml(G, U, D, sg, su, sd, x, ag, es, adk, ady, tab, r, tampon): return mlp(G, U, D, sg, su, sd, x, ag, es, ady, tab, r, self.Rk, tampon) if self.Rk else ESKI[1](G, U, D, sg, su, sd, x, ag, es, adk, ady, tab, r, tampon)
        hizli.dikkat, hizli.mlp = dk, ml
    def ayar(self, s):
        self.P, self.R, self.adim_, self.Rk, self.M, self.pay, self.vek = 1024, 32, 10, 16, 16, 2.0, 1
        for x in s.split(","):
            if "=" in x: a, v = x.split("="); setattr(self, {"adim": "adim_"}.get(a, a), float(v) if a == "pay" else int(v))
    def rapor(self): s = self.say.sum(0); return f"toplama {s[0] / max(1, s[1]):.0f} | sonuna kadar dinlenen kelime %{100 * s[2] / max(1, s[1]):.0f} | susan başlık %{100 * s[4] / max(1, s[3]):.0f} | konuşan {s[5] / max(1, s[3]):.0f}"

if __name__ == "__main__":
    C, N, adet, bas = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); tok = Tokenizer.from_file(C + "/qwen3-0.6b/tokenizer.json"); ids = tok.encode(open(C + "/20231101.tr_train_200000_248.txt", encoding="utf-8").read(), add_special_tokens=False).ids; H = Dalga2(C + "/hizli06", N + 8); T = [ids[bas * 256 + i * N:bas * 256 + (i + 1) * N] for i in range(adet)]
    def oku(duz):
        k, Z, s = [], [], np.zeros((H.qh, 6))
        for p in T:
            H.sifirla(duz)
            for i, x in enumerate(p[:-1]): z = H.adim(x).astype(np.float64); z -= z.max(); z -= np.log(np.exp(z).sum()); k.append(-z[p[i + 1]]); Z.append(z.astype(np.float32))
            s += H.say
        H.say = s; return np.array(k), Z
    k0, z0 = oku(True); print(f"düz 8 bit perplexity {math.exp(k0.mean()):.2f}, {len(k0)} token", flush=True)
    for s in sys.argv[5:]:
        H.ayar(s); t = time.time(); k, z = oku(False); print(f"{s:34s} | kayıp %{100 * (math.exp((k - k0).mean()) - 1):6.1f} | sapma (KL) {np.mean([float((np.exp(y) * (y - x)).sum()) for x, y in zip(z, z0)]):.4f} | aynı token %{100 * np.mean([x.argmax() == y.argmax() for x, y in zip(z, z0)]):.0f} | {H.rapor()} | {time.time() - t:.0f}s", flush=True)
