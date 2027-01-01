"""Dalga ile Q·K. Fikir ve şema: Baran Akyol (arama dalgası Q, tanım dalgası K, içerik dalgası V; frekans, genlik, faz, zaman; etkileşimin gücü V'yi düzenler). Eğitim yok, öğrenilmiş Q ve K aynen kullanılır.
  enerji   Q ile K üst üste biner (toplanır), her nöron kendi yükünün karesini kendi darbesiyle okur:  Q·K = (|Q+K|^2 - |Q|^2 - |K|^2) / 2.  Tam sayılarla birebir aynı.
  faz:P:R  her frekansta genlik ve faz: Q·K = toplam 2^(aq + ak) cos(fq - fk).  Fazlar çıkarılır (P adımlı saat), genliklerin log2'si toplanır (1/R adımlı), kosinüs sabit tablodan; konum yalnızca fazı kaydırır
  rfaz     denetim: K'nın fazları kelimeler arasında karıştırılır"""
import sys, time, math
import numpy as np
from tokenizers import Tokenizer
import hizli
from hizli import njit, prange, yuv, guc, dondur, SABIT, L2

@njit(fastmath=False)
def basamak(n):                                                                          # n tam sayısının darbe (NAF) sayısı
    a = abs(int(n)); x = (3 * a) ^ a; c = 0
    while x: c += x & 1; x >>= 1
    return c
@njit(fastmath=True)
def fazla(y, P, R):                                                                      # (y_j, y_j+64) çifti -> saat adımı ve log2 genlik; genlik 0 ise -99
    n = y.size // 2
    for j in range(n):
        a, b = y[j], y[j + n]; g = math.sqrt(a * a + b * b)
        if g < 0.5: y[j] = 0; y[j + n] = -99
        else: y[j] = np.rint(math.atan2(b, a) * P / (2 * math.pi)) % P; y[j + n] = np.rint(math.log2(g) * R) / R
@njit(parallel=True, fastmath=True)
def dikkat(q, k, v, co, si, gq, gk, cq, ck, sq, sk, va, vo, rq, p1, p2, pen, KB, VB, t, o, mod, P, R, cosT, say):
    ka = q.shape[0] // k.shape[0]; hd = q.shape[1]; bir = sq * sk / math.sqrt(hd); m = hd // 2
    for i in range(k.shape[0]):
        hizli.bellek(k[i], v[i], co, si, gk, ck[i], sk, va[i], rq, KB[i, t], VB[i, t])
        if mod >= 2:
            fazla(KB[i, t], P, R)
            if mod == 3:
                for j in range(hd // 2): KB[i, t, j] = (KB[i, t, j] + (t * 7919 + j * 104729) % P) % P
    for i in prange(q.shape[0]):
        z = np.empty(hd, np.float32); y = np.empty(hd, np.float32); S = np.empty(t + 1, np.float64); th = np.float32(guc(q[i], rq, cq[i]) * sq / 2); K = KB[i // ka]; V = VB[i // ka]; u = o[i]; u[:] = 0; c = 0
        for j in range(hd): z[j] = yuv(q[i, j] * gq[j] / th)
        dondur(z, co, si, y, np.float32(0.5))
        for j in range(hd): y[j] = yuv(y[j] + SABIT)
        if mod == 1:
            Q2 = 0
            for j in range(hd): Q2 += int(y[j]) * int(y[j])
            for w in range(t + 1):
                e = 0; K2 = 0
                for j in range(hd): a = int(y[j]) + int(K[w, j]); e += a * a; K2 += int(K[w, j]) * int(K[w, j])      # |K|^2 kelime gelince bir kez hesaplanıp saklanır
                S[w] = (e - Q2 - K2) // 2
                if w % 16 == t % 16:
                    for j in range(hd): c += 1 + basamak(y[j] + K[w, j])
            say[i, 0] += c; say[i, 1] += len(range(t % 16, t + 1, 16))
        elif mod == 0:
            for w in range(t + 1):
                s = 0.0
                for j in range(hd): s += y[j] * K[w, j]
                S[w] = s
            for j in range(hd): c += basamak(y[j])
            say[i, 0] += c; say[i, 1] += 1
        else:
            fazla(y, P, R)
            for w in range(t + 1):
                s = 0.0
                for j in range(m):
                    if y[j + m] > -50 and K[w, j + m] > -50: s += 2.0 ** (y[j + m] + K[w, j + m]) * cosT[int(y[j] - K[w, j]) % P]
                S[w] = s
            say[i, 0] += 3 * m; say[i, 1] += 1
        en = S.max(); top = 0.0; pr = p1 / L2
        for w in range(t + 1):
            D = (en - S[w]) * bir
            if D < pen:
                p = np.float32(2.0 ** (-np.rint(D * pr) / p1)); top += p
                for j in range(hd): u[j] += p * V[w, j]
        ust = np.float32(2.0 ** (np.rint(np.log2(top) * p2) / p2))
        for j in range(hd): u[j] = yuv(u[j] / (ust * vo[i, j]) + SABIT) * vo[i, j]

class Dalga(hizli.Hizli):
    mod, P, R = 0, 64, 2; karis = False
    def sifirla(self, duz):
        super().sifirla(duz); self.say = np.zeros((self.qh, 2))
        if not duz and self.mod >= 2:
            for l in range(self.L):
                for i in range(self.kh): fazla(self.KB[l, i, 0], self.P, self.R)
        self.cosT = np.cos(2 * np.pi * np.arange(self.P) / self.P)
        hizli.dikkat = lambda *a: dikkat(*a, self.mod, self.P, self.R, self.cosT, self.say)

if __name__ == "__main__":
    C, N, adet = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); tok = Tokenizer.from_file(C + "/qwen3-0.6b/tokenizer.json"); ids = tok.encode(open(C + "/20231101.tr_train_200000_248.txt", encoding="utf-8").read(), add_special_tokens=False).ids; H = Dalga(C + "/hizli06", N + 8); T = [ids[40 * 256 + i * N:40 * 256 + (i + 1) * N] for i in range(adet)]; REF = {}
    def oku(duz):
        k, Z = [], []
        for p in T:
            H.sifirla(duz)
            for i, x in enumerate(p[:-1]): z = H.adim(x).astype(np.float64); z -= z.max(); z -= np.log(np.exp(z).sum()); k.append(-z[p[i + 1]]); Z.append(z.astype(np.float32))
        return np.array(k), Z
    k0, z0 = oku(True); print(f"düz 8 bit perplexity {math.exp(k0.mean()):.2f}, {len(k0)} token", flush=True); zs = None
    for s in sys.argv[4:]:
        a = s.split(":"); H.mod = {"carpma": 0, "enerji": 1, "faz": 2, "rfaz": 3}[a[0]]; t = time.time()
        if H.mod >= 2: H.P, H.R = int(a[1]), int(a[2])
        k, z = oku(False); zs = z if zs is None else zs; ay = np.mean([x.argmax() == y.argmax() for x, y in zip(z, z0)]); kl = np.mean([float((np.exp(y) * (y - x)).sum()) for x, y in zip(z, z0)]); bir = np.mean([x.argmax() == y.argmax() for x, y in zip(z, zs)])
        print(f"{s:14s} | kayıp %{100 * (math.exp((k - k0).mean()) - 1):7.1f} | sapma (KL) {kl:.4f} | aynı token %{100 * ay:.0f} | çarpmalı SNN ile aynı %{100 * bir:.0f} | başlık ve kelime başına toplama {H.say[:, 0].sum() / H.say[:, 1].sum():.0f} | {time.time() - t:.0f}s", flush=True)
