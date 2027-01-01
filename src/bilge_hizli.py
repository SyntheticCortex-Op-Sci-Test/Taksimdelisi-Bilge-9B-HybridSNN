"""Bilge-9B'de kelime kelime üretimin hızlı hâli. Aynı formüller (bilge_dalga.py), küçük işlemler tek çekirdekte birleşsin diye derlenir; Q, K, V tek çarpımda, kapı ve sinyal tek çarpımda okunur; konuşma belleği sabit boyda.
Düz 8 bit transformer da aynı düzende çalışır (adil karşılaştırma). Uzak nöron kuralı kapalı: ekran kartında iş azaltmıyor."""
import math, sys, time, torch
import torch.nn.functional as F
import bilge_dalga as bd
from bilge_dalga import L2, SABIT, yuv
torch.set_grad_enabled(False)
def rms(x, g): return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * g
def guc(x, r): return (r / 2 * x.pow(2).mean(-1, keepdim=True).clamp(min=1e-30).log2()).round() / r
def oku(h, t, s, r): return yuv(h * t * 2.0 ** -guc(h, r)) * s
def dalga(z, lb, km, P, R):
    m = z.shape[-1] // 2; a, b = z[..., :m], z[..., m:]; l = torch.hypot(a, b).clamp(min=1e-30).log2() - lb; A = torch.where(l < -1, torch.zeros_like(l), 2.0 ** ((l * R).round() / R)); t = (torch.atan2(b, a) * P / (2 * math.pi) + km).round() * 2 * math.pi / P; return torch.cat([A * t.cos(), A * t.sin()], -1), A
def qkv_dalga(y, qh, kh, hd, gq, gk, lq, lk, va, km, rq, P, R, M):
    y = y.view(qh + 2 * kh, 1, hd); q, k, v = y[:qh], y[qh:qh + kh], y[qh + kh:]; q, A = dalga(q * gq, guc(q, rq) + lq, km, P, R); k, _ = dalga(k * gk, guc(k, rq) + lk, km, P, R); es = A.topk(M, -1).values[..., -1:]; mk = (A >= es).float(); return q, q * torch.cat([mk, mk], -1), k, yuv(v / va) * va
def dikkat_dalga(q, q1, K, V, var, bir, pen, pay, p1, p2, vo, ka):
    K, V = K.repeat_interleave(ka, 0), V.repeat_interleave(ka, 0); T = K.transpose(1, 2); S = (q1 @ T).masked_fill(~var, -math.inf); kal = (S >= S.amax(-1, keepdim=True) - (pen + pay) / bir) | (torch.arange(S.shape[-1], device=S.device) == 0); S = (q @ T).masked_fill(~(kal & var), -math.inf)
    D = (S.amax(-1, keepdim=True) - S) * bir; p = torch.where(D < pen, 2.0 ** (-(D * p1 / L2).round() / p1), torch.zeros_like(D)); top = 2.0 ** ((p.sum(-1, keepdim=True).log2() * p2).round() / p2); return (yuv((p @ V) / (top * vo)) * vo).reshape(1, -1)
def kapi_dalga(y, r, ag, es, ady):
    g, s = y.chunk(2, -1); t = (g.abs() * r / L2 + 0.5).floor(); k2 = (r * (1 + 2.0 ** (-t / r)).log2()).round(); d = torch.where(g >= 0, k2, t + k2); lk = (g.abs().clamp(min=1e-30).log2() * r).round() / r - d / r; ac = (2.0 ** lk * ag >= es) & (d <= 30 * r); w = 2.0 ** (lk + (s.abs().clamp(min=1e-30).log2() * r).round() / r); return yuv(torch.where((g > 0) == (s > 0), w, -w) * ac / ady) * ac * ady
def dinlenme(x, P, k0, sc): return yuv((x @ P - k0) / sc) * sc
def qkv_duz(y, qh, kh, hd, gq, gk, co, si):
    y = y.view(qh + 2 * kh, 1, hd); q, k, v = rms(y[:qh], gq), rms(y[qh:qh + kh], gk), y[qh + kh:]; d = lambda x: torch.cat([-x[..., hd // 2:], x[..., :hd // 2]], -1); return q * co + d(q) * si, k * co + d(k) * si, v
def dikkat_duz(q, K, V, var, ka): hd = q.shape[-1]; return (((q @ K.repeat_interleave(ka, 0).transpose(1, 2)) / hd ** 0.5).masked_fill(~var, -math.inf).softmax(-1) @ V.repeat_interleave(ka, 0)).reshape(1, -1)
def kapi_duz(y): g, s = y.chunk(2, -1); return F.silu(g) * s

class Hizli:
    def __init__(self, m, T=256, derle=True):
        self.m, self.T = m, T; c = (lambda f: torch.compile(f, fullgraph=True)) if derle else (lambda f: f); self.f = {f.__name__: c(f) for f in (rms, oku, qkv_dalga, dikkat_dalga, kapi_dalga, dinlenme, qkv_duz, dikkat_duz, kapi_duz)}
        for K in m.K:
            if "Wqkv" not in K: K["Wqkv"] = torch.cat([K.pop("Wq"), K.pop("Wk"), K.pop("Wv")]); K["Wgu"] = torch.cat([K.pop("Wg"), K.pop("Wu")])
        self.KV = [[torch.zeros(m.kh, T, m.hd, device=d) for _ in range(2)] for d in m.cih]
    def sifirla(self, duz):
        self.t, self.duz = 1, duz
        for l in range(self.m.L): a, b = (self.m.K0[l][:, None], self.m.V0[l][:, None]) if duz else (self.m.N[l]["K0"], self.m.N[l]["V0"]); self.KV[l][0][:, :1], self.KV[l][1][:, :1] = a, b
    def adim(self, tok):
        m, A, f, t = self.m, self.m.A, self.f, self.t; h = m.E[tok][None].float(); ka = m.qh // m.kh; kn = (t * m.frek / (2 * math.pi)) % 1.0; son = None
        for l, K in enumerate(m.K):
            d = m.cih[l]
            if d != son: h = h.to(d); var = torch.arange(self.T, device=d) <= t; son = d; km = (kn * A["P"]).float().to(d); a = (kn * 2 * math.pi).float().to(d); a = torch.cat([a, a]); co, si = a.cos(), a.sin()
            if self.duz:
                q, k, v = f["qkv_duz"](m.lin(K["Wqkv"], f["rms"](h, K["ga"])), m.qh, m.kh, m.hd, K["gq"], K["gk"], co, si); self.KV[l][0][:, t:t + 1], self.KV[l][1][:, t:t + 1] = k, v; h = h + m.lin(K["Wo"], f["dikkat_duz"](q, *self.KV[l], var, ka), 64.0); h = h + m.lin(K["Wd"], f["kapi_duz"](m.lin(K["Wgu"], f["rms"](h, K["gm"]))), 64.0)
            else:
                N = m.N[l]; q, q1, k, v = f["qkv_dalga"](m.lin(K["Wqkv"], f["oku"](h, N["ta"], N["sa"], A["r"])), m.qh, m.kh, m.hd, K["gq"], K["gk"], math.log2(N["sq"]), math.log2(N["sk"]), N["va"], km, A["rq"], A["P"], A["R"], A["M"]); self.KV[l][0][:, t:t + 1], self.KV[l][1][:, t:t + 1] = k, v
                h = h + m.lin(K["Wo"], f["dikkat_dalga"](q, q1, *self.KV[l], var, N["bir"], A["pencere"], A["pay"], A["p1"], A["p2"], N["vo"], ka), 64.0); x = f["oku"](h, N["tm"], N["sm"], A["r"]); h = h + m.lin(K["Wd"], f["kapi_dalga"](m.lin(K["Wgu"], x), A["rk"], K["impact"], K["threshold"], K["mlp_out"]), 64.0) + f["dinlenme"](x, K["rest_read"], K["rest_center"], N["sc"]) @ K["rest_write"] + K["rest_bias"]
        self.t += 1; x = f["rms"](h, m.gs) if self.duz else f["oku"](h, m.ts, m.ss, A["rs"]); return m.lin(m.Lh, x)
    def yaz(self, ids, n, duz):
        self.sifirla(duz)
        for i in ids: z = self.adim(i)
        c = [int(z.argmax())]; t = time.time()
        for _ in range(n - 1): c.append(int(self.adim(c[-1]).argmax()))
        return c, 1000 * (time.time() - t) / (n - 1)

if __name__ == "__main__":
    F_ = dict(P=4096, R=128, r=256, rq=512, rs=256, p1=4, p2=128, rk=32, pencere=8.0, ince=0.03, donme=0); derle = len(sys.argv) < 3; m = bd.BilgeDalga(sys.argv[1]); m.kur(F_); ids = m.kodla("Türkiye'nin başkenti Ankara'dır. Şehir, İç Anadolu Bölgesi'nde yer alır ve Cumhuriyet'in ilanından önce küçük bir Anadolu kentiydi. Bugün ülkenin en kalabalık ikinci şehridir ve Türkiye Büyük Millet Meclisi burada bulunur."); ref = {d: m.ileri(torch.tensor(ids), duz=d).cpu() for d in (True, False)}; H = Hizli(m, 256, derle); ce = lambda z: float(F.cross_entropy(z[:-1], torch.tensor(ids[1:])))
    for d in (True, False):
        t = time.time(); H.sifirla(d); z = torch.cat([H.adim(i).cpu() for i in ids]); q = ref[d].log_softmax(-1); print("düz 8 bit" if d else "dalga", f"doğruluk: topluca kayıp {ce(ref[d]):.3f}, kelime kelime {ce(z):.3f}, aynı token %{100 * float((z.argmax(-1) == ref[d].argmax(-1)).float().mean()):.0f}, KL {float((q.exp() * (q - z.log_softmax(-1))).sum(-1).mean()):.1e} | derleme dahil {time.time() - t:.0f}s", flush=True)
    I = ["Türkiye'nin başkenti", "Bugün hava çok güzel, bu yüzden", "Kanuni Sultan Süleyman", "The capital of Turkey is"]; S = {True: [], False: []}
    for tur in range(3 if derle else 1):
        for q in I:
            for d in (True, False): c, ms = H.yaz(m.kodla(q), 32 if derle else 8, d); S[d].append(ms); tur or print("düz 8 bit" if d else "dalga", repr(q), "->", repr(m.tok.decode(c)), flush=True)
    a, b = (sorted(S[d])[len(S[d]) // 2] for d in (True, False)); print(f"HIZ (ortanca, {len(S[True])} ölçüm): düz 8 bit {a:.1f} ms/token | dalga {b:.1f} ms/token | oran {b / a:.2f}")
