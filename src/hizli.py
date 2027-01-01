"""Tam SNN'in hızlı, kelime kelime üreten hâli (CPU, numba). tamsnn.py'nin kısayolu; ağırlıklar 8 bit tam sayı, konuşma belleği (K ve V) tutulur.
duz=True: aynı çekirdeklerle düz 8 bit transformer (adil süre karşılaştırması için). Bilgisayarda "uzak nöron beklemesin" kuralı kapalıdır: burada iş azaltmaz."""
import math, time
import numpy as np, torch
from cekirdek_hizli import _nokta_g, carp_g, int8_g, mlp_g, njit, prange, set_num_threads
L2 = np.float32(math.log(2)); SABIT = np.float32(2.0 ** -10)

@njit(fastmath=True)
def yuv(x): return np.floor(abs(x) + np.float32(0.5)) * np.sign(x)
@njit(fastmath=True)
def guc(x, r, c):                                                                        # enerji nöronu -> eşik
    a = c / np.float32(32); E = np.float32(0)
    for j in range(x.size): E += yuv(x[j] / a) * a * x[j]
    return np.float32(2.0 ** (np.rint(r / 2 * np.log2(max(E / x.size, 1e-18))) / r))
@njit(fastmath=True)
def oku(h, gs, s, r, c, x):                                                              # zar yükü -> darbe
    b = np.float32(1) / guc(h, r, c)
    for j in range(h.size): x[j] = yuv(h[j] * gs[j] * b) * s[j]
@njit(fastmath=True)
def rms(h, g, x):
    E = np.float32(0)
    for j in range(h.size): E += h[j] * h[j]
    b = np.float32(1) / np.sqrt(E / h.size + np.float32(1e-6))
    for j in range(h.size): x[j] = h[j] * g[j] * b
@njit(fastmath=True)
def dondur(z, co, si, y, bol):
    n = z.size // 2
    for j in range(n):
        a, b = z[j], z[j + n]; y[j] = (a * co[j] - b * si[j]) * bol; y[j + n] = (b * co[j + n] + a * si[j + n]) * bol
@njit(fastmath=True)
def bellek(k, v, co, si, gk, c, sk, va, rq, KB, VB):                                     # yeni kelimenin K'sı ve V'si belleğe darbe sayısı olarak yazılır
    n = k.size; z = np.empty(n, np.float32); th = np.float32(guc(k, rq, c) * sk / 2)
    for j in range(n): z[j] = yuv(k[j] * gk[j] / th)
    dondur(z, co, si, KB, np.float32(0.5))
    for j in range(n): KB[j] = yuv(KB[j] + SABIT); VB[j] = yuv(v[j] / va[j]) * va[j]
@njit(fastmath=True)
def bas(q, co, si, gq, c, sq, bir, rq, p1, p2, pen, K, V, vo, t, u):                      # bir attention başlığı: Q darbeleri, kelimelerin yarışı, V'nin toplanması
    n = q.size; z = np.empty(n, np.float32); y = np.empty(n, np.float32); S = np.empty(t + 1, np.float32); th = np.float32(guc(q, rq, c) * sq / 2); u[:] = 0
    for j in range(n): z[j] = yuv(q[j] * gq[j] / th)
    dondur(z, co, si, y, np.float32(0.5))
    for j in range(n): y[j] = yuv(y[j] + SABIT)
    en = np.float32(-1e30)
    for w in range(t + 1):
        s = np.float32(0)
        for j in range(n): s += y[j] * K[w, j]
        S[w] = s * bir; en = max(en, S[w])
    top = np.float32(0); pr = np.float32(p1) / L2
    for w in range(t + 1):
        D = en - S[w]
        if D < pen:
            p = np.float32(2.0 ** (-np.rint(D * pr) / p1)); top += p
            for j in range(n): u[j] += p * V[w, j]
    ust = np.float32(2.0 ** (np.rint(np.log2(top) * p2) / p2))
    for j in range(n): u[j] = yuv(u[j] / (ust * vo[j]) + SABIT) * vo[j]
@njit(parallel=True, fastmath=True)
def dikkat(q, k, v, co, si, gq, gk, cq, ck, sq, sk, va, vo, rq, p1, p2, pen, KB, VB, t, o):
    """q [baş, hd], k ve v [kv, hd]; KB, VB: konuşma belleği [kv, kelime, hd]; t: bu kelimenin sırası"""
    ka = q.shape[0] // k.shape[0]; bir = np.float32(sq * sk / math.sqrt(q.shape[1]))
    for i in range(k.shape[0]): bellek(k[i], v[i], co, si, gk, ck[i], sk, va[i], rq, KB[i, t], VB[i, t])
    for i in prange(q.shape[0]): bas(q[i], co, si, gq, cq[i], sq, bir, rq, p1, p2, pen, KB[i // ka], VB[i // ka], vo[i], t, o[i])
@njit(fastmath=True)
def bas_duz(q, co, si, gq, bir, K, V, t, u):
    n = q.size; z = np.empty(n, np.float32); y = np.empty(n, np.float32); S = np.empty(t + 1, np.float32); u[:] = 0; rms(q, gq, z); dondur(z, co, si, y, np.float32(1)); en = np.float32(-1e30)
    for w in range(t + 1):
        s = np.float32(0)
        for j in range(n): s += y[j] * K[w, j]
        S[w] = s * bir; en = max(en, S[w])
    top = np.float32(0)
    for w in range(t + 1):
        p = np.exp(S[w] - en); top += p
        for j in range(n): u[j] += p * V[w, j]
    for j in range(n): u[j] /= top
@njit(parallel=True, fastmath=True)
def dikkat_duz(q, k, v, co, si, gq, gk, KB, VB, t, o):
    ka = q.shape[0] // k.shape[0]; bir = np.float32(1 / math.sqrt(q.shape[1]))
    for i in range(k.shape[0]): z = np.empty(k.shape[1], np.float32); rms(k[i], gk, z); dondur(z, co, si, KB[i, t], np.float32(1)); VB[i, t] = v[i]
    for i in prange(q.shape[0]): bas_duz(q[i], co, si, gq, bir, KB[i // ka], VB[i // ka], t, o[i])
@njit(parallel=True, fastmath=True)
def mlp(G, U, D, sg, su, sd, x, ag, es, adk, ady, tab, r, tampon):
    M, H = G.shape; nt = tampon.shape[0]; rl = np.float32(r) / L2
    for t in prange(nt):
        b = tampon[t]; b[:] = 0
        for i in range(t * M // nt, (t + 1) * M // nt):
            g = _nokta_g(G[i], sg[i], x); d = int(abs(g) * rl + np.float32(0.5)); k2 = tab[min(d, tab.size - 1)]; d = k2 if g >= 0 else d + k2      # sessiz rakiple yarış
            if d > 30 * r: continue
            k = g * np.float32(2.0) ** (-np.float32(d) / r)
            if abs(k) * ag[i] < es: continue                                             # etkisi eşiğe ulaşmayan nöron: sinyal ve çıkış ağırlıklarına hiç dokunulmaz
            n = yuv(k / adk[i])
            if n == 0: continue
            n = yuv(n * adk[i] * _nokta_g(U[i], su[i], x) / ady[i])
            if n == 0: continue
            a = n * ady[i]; w = D[i]
            for q in range(sd.shape[1]):
                v = a * sd[i, q]; p = q * 64
                for j in range(64): b[p + j] += v * w[p + j]
    c = np.zeros(H, np.float32)
    for t in range(nt):
        for j in range(H): c[j] += tampon[t, j]
    return c
@njit(fastmath=True)
def akim(P, sp, k0, sc, W, sw, o2, x, h):                                                # dinlenme akımı: darbeli 64 koordinat
    for j in range(h.size): h[j] += o2[j]
    for r in range(P.shape[0]):
        n = yuv((_nokta_g(P[r], sp[r], x) - k0[r]) / sc[r])
        if n == 0: continue
        for q in range(sw.shape[1]):
            v = n * sc[r] * sw[r, q]; p = q * 64
            for j in range(64): h[p + j] += v * W[r, p + j]

def paketle(m, yol):
    """kur() ve ayarla() yapılmış TamSNN'i küçük bir klasöre yazar: 8 bit ağırlıklar + sabitler. Sonrası torch modeline ihtiyaç duymaz"""
    import json, os; os.makedirs(yol, exist_ok=True); w, A = m.w, m.A; f = lambda z: np.ascontiguousarray(torch.as_tensor(z).float().numpy()).astype(np.float32); y = lambda z, s: torch.floor((z / s).abs() + 0.5) * z.sign()
    for l, K in enumerate(m.K):
        p = f"model.layers.{l}."; D = {}
        for q in "qkvo": D["w_" + q], D["s_" + q] = int8_g(f(w[p + f"self_attn.{q}_proj.weight"]))
        for q, z in (("g", w[p + "mlp.gate_proj.weight"]), ("u", w[p + "mlp.up_proj.weight"]), ("d", w[p + "mlp.down_proj.weight"].T), ("P", K["P"].T), ("R", K["W"])): D["w_" + q], D["s_" + q] = int8_g(f(z))
        k0, v0 = m.K0[l].float(), m.V0[l].float(); D.update({k: f(z) for k, z in dict(ga=K["ga"], gm=K["gm"], gas=K["ga"] / K["sa"], sa=K["sa"], gms=K["gm"] / K["sm"], sm=K["sm"], ca=m.cb[p + "input_layernorm"], cm=m.cb[p + "post_attention_layernorm"], gq=K["gq"], gk=K["gk"], cq=m.cb[p + "self_attn.q_norm"], ck=m.cb[p + "self_attn.k_norm"], sq=K["sq"], sk=K["sk"], va=K["va"], vo=K["vo"], ag=K["ag"], es=K["es"], adk=K["sg"], ady=K["sd"], k0=K["k0"], sc=K["sc"], o2=K["o2"], K0=k0, V0=v0, K0n=y(k0, K["sk"]), V0n=y(v0, K["va"]) * K["va"]).items()}); np.savez(f"{yol}/{l:02d}.npz", **D)
    E = w["model.embed_tokens.weight"]; W, S = zip(*(int8_g(f(E[i:i + 4096])) for i in range(0, len(E), 4096))); np.savez(yol + "/son.npz", E=np.concatenate(W), s=np.concatenate(S), g=f(m.son_g), gs=f(m.son_g / m.son_s), ss=f(m.son_s), c=f(m.cb["model.norm"]), frek=f(m.frek)); json.dump(dict(A=A, L=m.L, H=m.H, M=m.M, qh=m.qh, kh=m.kh, hd=m.hd), open(yol + "/ayar.json", "w"))

class Hizli:
    def __init__(self, yol, uzunluk=512, n=4):
        import json; a = json.load(open(yol + "/ayar.json")); set_num_threads(n); self.__dict__.update({k: a[k] for k in ("A", "L", "H", "M", "qh", "kh", "hd")}); r = a["A"]["rk"]; self.tab = np.array([round(r * math.log2(1 + 2 ** (-t / r))) for t in range(40 * r)]); self.W, self.K = [], []
        for l in range(self.L): D = np.load(f"{yol}/{l:02d}.npz"); self.W.append({q: (D["w_" + q], D["s_" + q]) for q in "qkvogudPR"}); self.K.append({k: (D[k].item() if D[k].size == 1 else D[k]) for k in D.files if k[1:2] != "_"})
        D = np.load(yol + "/son.npz"); self.E = D["E"], D["s"]; self.sg, self.sgs, self.ss, self.cs, self.frek = D["g"], D["gs"], D["ss"], D["c"].item(), D["frek"]; self.KB = np.zeros((self.L, self.kh, uzunluk, self.hd), np.float32); self.VB = np.zeros_like(self.KB); self.x = np.zeros(self.H, np.float32); self.o = np.zeros((self.qh, self.hd), np.float32); self.tampon = np.zeros((n, self.H), np.float32); self.bir = np.ones(self.M, np.float32); self.sifirla(False)
    def sifirla(self, duz):
        """Konuşmayı başa al. Başlangıç tokenı hesaplanmaz: önceden bilinen sabit K0 ve V0 belleğe konur"""
        self.duz, self.t = duz, 1
        for l, K in enumerate(self.K): self.KB[l, :, 0], self.VB[l, :, 0] = (K["K0"], K["V0"]) if duz else (K["K0n"], K["V0n"])
    def adim(self, tok, cikti=True):
        A, duz, t, x, o = self.A, self.duz, self.t, self.x, self.o; e, s = self.E; h = (e[tok].reshape(-1, 64) * s[tok][:, None]).reshape(-1).astype(np.float32); a = t * self.frek; a = np.concatenate([a, a]); co, si = np.cos(a), np.sin(a)
        if not duz: co, si = (np.clip(np.rint(z * 128), -127, 127) / 128 for z in (co, si))
        co, si = co.astype(np.float32), si.astype(np.float32)
        for l in range(self.L):
            K, W = self.K[l], self.W[l]
            if duz: rms(h, K["ga"], x)
            else: oku(h, K["gas"], K["sa"], A["r"], K["ca"], x)
            q, k, v = (carp_g(*W[z], x).reshape(-1, self.hd) for z in "qkv"); dikkat_duz(q, k, v, co, si, K["gq"], K["gk"], self.KB[l], self.VB[l], t, o) if duz else dikkat(q, k, v, co, si, K["gq"], K["gk"], K["cq"], K["ck"], K["sq"], K["sk"], K["va"], K["vo"], A["rq"], A["p1"], A["p2"], A["pen"], self.KB[l], self.VB[l], t, o); h = h + carp_g(*W["o"], o.reshape(-1))
            if duz: rms(h, K["gm"], x); h = h + mlp_g(W["g"][0], W["u"][0], W["d"][0], W["g"][1], W["u"][1], W["d"][1], x, self.bir, -1.0, -self.bir, self.tampon)
            else: oku(h, K["gms"], K["sm"], A["r"], K["cm"], x); h = h + mlp(W["g"][0], W["u"][0], W["d"][0], W["g"][1], W["u"][1], W["d"][1], x, K["ag"], K["es"], K["adk"], K["ady"], self.tab, A["rk"], self.tampon); akim(*W["P"], K["k0"], K["sc"], *W["R"], K["o2"], x, h)
        self.t += 1
        if not cikti: return None
        if duz: rms(h, self.sg, x)
        else: oku(h, self.sgs, self.ss, A["rs"], self.cs, x)
        return carp_g(*self.E, x)
    def yaz(self, istem, n=40, duz=False, sec=None, dur=()):
        """istemi okur, n kelime parçası üretir; sec(puanlar) -> token (yoksa en güçlü nöron).  Döner: tokenlar, token başına ms"""
        self.sifirla(duz); z = None; ids = list(istem)
        for i, k in enumerate(ids): z = self.adim(k, i == len(ids) - 1)
        c, t = [], time.perf_counter()
        for _ in range(n):
            k = int(np.argmax(z)) if sec is None else sec(z); c.append(k)
            if k in dur: break
            z = self.adim(k)
        return c, 1000 * (time.perf_counter() - t) / max(1, len(c))
