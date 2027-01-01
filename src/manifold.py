"""Manifold testi (2_GUN.md). Fikir: Baran Akyol. Eğitim yok; haritalar yalnızca kelime tablosundan rastgele tokenlarla çıkarılır, metin sadece ölçüm içindir.
A) Yüzey var mı?  Nokta = nöron (rastgele tokenlara verdiği tepki). Kontrol: aynı kovaryanslı, yapısız rastgele bulut.
     boyut   = yerel boyut (TwoNN: en yakın iki komşunun uzaklık oranı);  üçgen = arkadaşımın arkadaşı benim de arkadaşım mı?
     kararlı = iki ayrı rastgele token kümesinden çıkan arkadaş listeleri ne kadar aynı?
B) Arkadaşlar doğru nöronu bulmaya yardım ediyor mu?  Etkisi açıkça büyük %30 ateşler, küçük %30 susar; aradaki %40'ın yarısı seçilir.
     Gerçek katkı c = |SiLU(g) u| ||D_i||.  Seçim puanı = a log(kendi etkisi) + b destek;  a ve b rastgele tokenlardan en küçük karelerle.
     düz    : en benzer 16 arkadaşın desteği             yüzey : harita üzerinde 3 adım yürüyünce en yakın düşen 16 arkadaşın desteği
     dalgaN : darbe arkadaştan arkadaşa N tur yayılır, ilk (en güçlü) varan sayılır      rast : aynı kural, rastgele arkadaşlar
     yer    : girdinin 64 koordinatından (haritadaki yeri) nöronun sinyali tahmin edilir; koordinatlar dinlenme akımı için zaten hesaplanıyor
     *      : destek arkadaşın gerçek çıktısından (kesin ateşleyenler önce ateşlediği için bilinir); yıldızsız: yalnızca kapısından
C) Modelin tamamında aynı seçim: nöronların tam yarısı açık, kalite kaybı ve bilinen cevaplar. kahin = gerçek katkıyı bilen seçim (üst sınır)."""
import argparse, json, math, time, torch
import torch.nn.functional as F
from bilge_yol import wiki, parcala
from halka import Halka
from soru import sinav, yeni_sorular
torch.set_grad_enabled(False); K = 16

def yakin(V, k=K): s = V @ V.T; s.fill_diagonal_(-1); return s.topk(k, -1)
def boyut(b):
    d = (2 - 2 * b[:, :2]).clamp(min=1e-9).sqrt(); m = (d[:, 1] / d[:, 0]).clamp(min=1 + 1e-7).log().sort().values; n = len(m); k = int(0.9 * n); y = -torch.log1p(-(torch.arange(1, k + 1) / n)); m = m[:k]; return float((m * y).sum() / (m * m).sum())
def tablo(n): return torch.zeros(len(n), len(n), dtype=torch.bool).scatter_(1, n, True)
def ucgen(n): A = tablo(n); return float(A[n[:, :, None], n[:, None, :]].float().sum() / (len(n) * n.shape[1] * (n.shape[1] - 1)))
def ortak(n1, n2): return float(tablo(n1).gather(1, n2).float().mean())
def yapisiz(V, g): return F.normalize(torch.randn(len(V), len(V), generator=g) @ V, dim=-1)
def topla(S, n, b): return (S.T.contiguous()[n] * b[..., None]).sum(1).T
def dalga(S, n, b, tur):
    a = S.T.contiguous()
    for _ in range(tur): a = torch.maximum(a, (a[n] * b[..., None]).amax(1))
    return a.T
def nokta(Z): z = Z.T; return F.normalize(z - z.mean(-1, keepdim=True), dim=-1)
def ort(x): x = torch.tensor(x); return f"{x.mean():.3f} (±{2 * x.std() / len(x) ** 0.5:.3f})"

class Manifold(Halka):
    oran, genis = 0.5, 0.2
    def kur_harita(self):
        self.B = [b.clamp(min=0) for b in self.B]; self.dn = [self.W[l][2].float().norm(dim=0) for l in range(self.L)]; g = torch.Generator().manual_seed(21); self.Rn = [[torch.randint(0, self.M, (self.M, K), generator=g) for _ in range(self.L)] for _ in range(2)]; self.Y, self.kat, self.yr, self.x_ = {}, {}, {}, None
        self.a0, self.a1, self.orta = int((self.oran - self.genis) * self.M), int((self.oran + self.genis) * self.M), int(self.oran * self.M)
    def yuzey(self, l):
        if l not in self.Y:
            M = self.M; W = torch.zeros(M, M).scatter_(1, self.N[l], self.B[l]); W = torch.maximum(W, W.T); d = W.sum(-1, keepdim=True).clamp(min=1e-6); P = W / d; P.mul_(0.5).diagonal().add_(0.5); P = P @ P @ P; b, n = yakin(F.normalize(P / d.T.sqrt(), dim=-1)); self.Y[l] = (n, b.clamp(min=0))
        return self.Y[l]
    def yer(self, l, x):
        if l not in self.yr:
            X = self.X[l]; P, k0 = self.P[l]; c = X @ P - k0; u = X @ self.W[l][1].float().T; m, o = c.mean(0), u.mean(0); Z = c - m; S = Z.T @ Z / len(Z); W = torch.linalg.solve(S + 0.1 * S.diagonal().mean() * torch.eye(64), Z.T @ (u - o) / len(Z)); self.yr[l] = (o - m @ W, W)
        P, k0 = self.P[l]; o, W = self.yr[l]; return (o + (x @ P - k0) @ W).abs().clamp(min=1e-6).log()
    def sira(self, l, z, u):
        M = self.M; k = F.silu(z); e = (k.abs() * self.ag[l]).clamp(min=1e-9); s = e.argsort(-1, descending=True); r = torch.empty_like(s).scatter_(1, s, torch.arange(M).expand_as(s)); kesin = r < self.a0; return k, e, r, kesin, (r >= self.a0) & (r < self.a1), ((k * u).abs() * self.dn[l]).clamp(min=1e-9)
    def kaynak(self, r, kesin, c, gercek):
        if not gercek: return (1 - r.float() / self.M) * kesin
        s = c.masked_fill(~kesin, -1).argsort(-1, descending=True); q = torch.empty_like(s).scatter_(1, s, torch.arange(self.M).expand_as(s)); return (1 - q.float() / self.a0).clamp(min=0) * kesin
    def destek(self, l, ad, S):
        if ad == "yer": return self.yer(l, self.x_)
        v = ad.rstrip("*"); S = S[ad.endswith("*")]
        if v == "düz": return topla(S, self.N[l], self.B[l])
        if v == "yüzey": return topla(S, *self.yuzey(l))
        if v.startswith("dalga"): return dalga(S, self.N[l], self.B[l], int(v[5:]))
        if v.startswith("rdalga"): return dalga(S, self.Rn[0][l], self.B[l], int(v[6:]))
        return topla(S, self.Rn[int(v[4:]) - 1][l], self.B[l])
    def kaynaklar(self, adlar, r, kesin, c): return {y: self.kaynak(r, kesin, c, y) for y in {ad.endswith("*") for ad in adlar}}
    def zu(self, l, x): return x @ self.W[l][0].float().T, x @ self.W[l][1].float().T
    def uydur(self, l, adlar, dilim):
        A, Y = {v: torch.zeros(3, 3, dtype=torch.float64) for v in adlar}, {v: torch.zeros(3, dtype=torch.float64) for v in adlar}
        for x in self.X[l].split(255)[:dilim]:
            self.x_ = x; k, e, r, kesin, bant, c = self.sira(l, *self.zu(l, x)); S = self.kaynaklar(adlar, r, kesin, c); le, lc = e.log()[bant], c.log()[bant]
            for v in adlar: o = torch.stack([torch.ones_like(le), le, self.destek(l, v, S)[bant]], 1).double(); A[v] += o.T @ o; Y[v] += o.T @ lc.double()
        for v in adlar: d = A[v].diagonal().sqrt(); self.kat[l, v] = tuple((torch.linalg.solve(A[v] / d[:, None] / d + 1e-6 * torch.eye(3, dtype=torch.float64), Y[v] / d) / d).float()[1:].tolist())
    def bantsec(self, puan, bant): return torch.zeros_like(bant).scatter_(1, puan.masked_fill(~bant, -math.inf).topk(self.orta - self.a0, -1).indices, True)
    def ac(self, l, z, u, ad):
        k, e, r, kesin, bant, c = self.sira(l, z, u)
        if ad == "kendi": return r < self.orta
        if ad == "kahin": return kesin | self.bantsec(c, bant)
        a, b = self.kat[l, ad]; return kesin | self.bantsec(a * e.log() + b * self.destek(l, ad, self.kaynaklar([ad], r, kesin, c)), bant)
    def model(self, ad, n=1020):
        A = []
        for l in range(self.L):                                                  # susanların toplam etkisi: dinlenme akımı, rastgele tokenlardan
            x = self.X[l][:n]; H = []
            for y in x.split(255): self.x_ = y; z, u = self.zu(l, y); H.append((F.silu(z) * u * ~self.ac(l, z, u, ad)) @ self.W[l][2].float().T)
            H = torch.cat(H); P, k0 = self.P[l]; co = x @ P - k0; m, o = co.mean(0), H.mean(0); Z = co - m; S = Z.T @ Z / len(Z); W = torch.linalg.solve(S + 0.1 * S.diagonal().mean() * torch.eye(64), Z.T @ (H - o) / len(Z)); A.append((o - m @ W, W))
        def kapi(l, x, k, u, a):
            x = self.x_ = x.float(); q = self.ac(l, x @ self.W[l][0].float().T, u.float(), ad); P, k0 = self.P[l]; e = A[l][0] + (x @ P - k0) @ A[l][1]; e[0] = 0; self.ek[l] = e; y = a * q; y[0] = a[0]; return y
        return kapi

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--veri", default="."); ap.add_argument("--hazirlik", required=True); ap.add_argument("--is_parcacigi", type=int, default=4); ap.add_argument("--cikti", default="manifold.json")
    ap.add_argument("--adet", type=int, default=8); ap.add_argument("--katman_adim", type=int, default=1); ap.add_argument("--dilim", type=int, default=4); ap.add_argument("--olc", type=int, default=6); ap.add_argument("--son", type=int, default=6); ap.add_argument("--soru_adim", type=int, default=3)
    ap.add_argument("--deney", nargs="+", default=["kendi", "düz*", "yüzey*", "dalga2*", "yer", "rast1*", "rast2*", "kahin"]); a = ap.parse_args(); torch.set_num_threads(a.is_parcacigi); t0 = time.time()
    m = Manifold(a.model); m.hazirla(a.hazirlik, adet=a.adet); m.kur_harita(); T = parcala(m, wiki("wikimedia/wikipedia", "20231101.tr", "train", 200000, 248, a.veri), 256, a.olc + a.son); XT = [[] for _ in range(m.L)]
    def al(l, x, k, u, y): XT[l].append(x[1:].float()); return y
    for p in T[:a.olc]: m.kos(p, kapi=al)
    g = torch.Generator().manual_seed(31); R = {"A": {}, "B": {}, "C": {}}; kl = list(range(0, m.L, a.katman_adim)); O = {}; ids = torch.cat([p[1:] for p in T[:a.olc]]).tolist(); ilk = torch.tensor([i for i, x in enumerate(ids) if x not in ids[:i]]); print(f"farklı kelime parçası {len(ilk)}/{len(ids)} | hazırlık {time.time() - t0:.0f}s", flush=True)
    for l in kl:
        V = nokta(m.zu(l, m.X[l])[0]); n = m.N[l]; b2, n2 = yakin(yapisiz(V, g)); y = len(m.X[l]) // 2; h = [yakin(nokta(m.zu(l, q)[0]))[1] for q in (m.X[l][:y], m.X[l][y:], torch.cat(XT[l]))]; X_ = torch.cat(XT[l])[ilk]; X_ = F.normalize(X_ - X_.mean(0), dim=-1); b3, n3 = yakin(X_); b4, n4 = yakin(yapisiz(X_, g))
        for ad, d in dict(boyut=boyut(m.B[l]), boyut_yapisiz=boyut(b2), ucgen=ucgen(n), ucgen_yapisiz=ucgen(n2), kararli=ortak(h[0], h[1]), metinle_ortak=ortak(n, h[2]), yuzey_duz_ortak=ortak(n, m.yuzey(l)[0]), kelime_boyut=boyut(b3), kelime_boyut_yapisiz=boyut(b4), kelime_ucgen=ucgen(n3), kelime_ucgen_yapisiz=ucgen(n4)).items(): O.setdefault(ad, []).append(d)
    R["A"] = O; print(f"\nA) YÜZEY VAR MI? ({len(kl)} katman, {time.time() - t0:.0f}s)"); [print(f"  {k:22s} {ort(v)}") for k, v in O.items()]; print(flush=True)
    AD = ["düz", "düz*", "yüzey", "yüzey*", "dalga1*", "dalga2", "dalga2*", "dalga3*", "yer", "rast1", "rast1*", "rast2*", "rdalga2*"]; O = {v: [[], []] for v in ["kendi"] + AD}
    for l in kl:
        m.uydur(l, AD, a.dilim); D = {v: [0.0, 0.0] for v in O}; s = 0
        for x in torch.cat(XT[l]).split(255):
            m.x_ = x; k, e, r, kesin, bant, c = m.sira(l, *m.zu(l, x)); S = m.kaynaklar(AD, r, kesin, c); dogru = m.bantsec(c, bant); en = (c * c * bant).sum(-1); le = e.log(); s += 1
            for v in O: q = bant & (r < m.orta) if v == "kendi" else m.bantsec(m.kat[l, v][0] * le + m.kat[l, v][1] * m.destek(l, v, S), bant); D[v][0] += float((q & dogru).float().sum() / dogru.sum()); D[v][1] += float(((c * c * (bant & ~q)).sum(-1) / en).mean())
        for v in O: O[v][0].append(100 * D[v][0] / s); O[v][1].append(100 * D[v][1] / s)
    R["B"] = O; ra = (torch.tensor(O["rast1*"][0]) + torch.tensor(O["rast2*"][0])) / 2; print(f"B) DOĞRU NÖRONU BULMA (rastgele seçim %50, kahin %100; {time.time() - t0:.0f}s)"); fark = lambda v, r: (lambda d: f"{d.mean():+.2f} (±{2 * d.std() / len(d) ** 0.5:.2f})")(torch.tensor(O[v][0]) - r)
    for v in O: print(f"  {v:9s} doğru seçim %{sum(O[v][0]) / len(kl):5.2f} | kaçan enerji %{sum(O[v][1]) / len(kl):5.2f} | kendi etkisine göre {fark(v, torch.tensor(O['kendi'][0]))} | rastgele arkadaşa göre {fark(v, ra)}")
    print(flush=True); TS, S = T[a.olc:], yeni_sorular()[::a.soru_adim] if a.soru_adim else []
    for l in range(m.L):
        y = [v for v in a.deney if v not in ("kendi", "kahin") and (l, v) not in m.kat]
        if y: m.uydur(l, y, a.dilim)
    def metin(kapi=None):
        k, z = [], []
        for p in TS: y = m.kos(p, kapi=kapi); k.append(F.cross_entropy(y[:-1], p[1:]).item()); z.append(y.argmax(-1))
        return k, z
    k0, z0 = metin(); bil = [x[2] for x in sinav(m, S=S)] if S else []; C = {}; print(f"C) MODELİN TAMAMI: nöronların yarısı açık, {len(TS)} metin, {sum(bil)} bilinen soru; orijinal perplexity {math.exp(sum(k0) / len(k0)):.2f}", flush=True)
    for v in a.deney:
        t = time.time(); kp = m.model(v); k, z = metin(kp); f = torch.tensor(k) - torch.tensor(k0); u = sum((x == y).float().mean().item() for x, y in zip(z, z0)) / len(z); kor = sum(x[2] for x, b in zip(sinav(m, kp, S=S, hangi=bil), bil) if b) / max(1, sum(bil)) if S else 0; C[v] = dict(kayip=f.tolist(), uyum=100 * u, koruma=100 * kor)
        print(f"  {v:9s} kayıp %{100 * (math.exp(f.mean()) - 1):6.1f} (±{200 * f.std() / len(f) ** 0.5:.1f}) | aynı token %{100 * u:3.0f} | bilinen cevap %{100 * kor:5.1f} | {time.time() - t:.0f}s", flush=True)
    R["C"] = C; ra = [torch.tensor(C[v]["kayip"]) for v in C if v.startswith("rast")]
    if ra:
        ra = sum(ra) / len(ra); print("  aynı metinlerde fark (eksi iyi):")
        for v in C:
            if v.startswith("rast"): continue
            for ad, r in (("rastgele arkadaşa", ra), ("kendi etkisine", torch.tensor(C["kendi"]["kayip"]) if "kendi" in C else ra)): d = torch.tensor(C[v]["kayip"]) - r; print(f"    {v:9s} {ad:18s} göre %{100 * d.mean():+6.1f} (±{200 * d.std() / len(d) ** 0.5:.1f})")
    json.dump(R, open(a.cikti, "w"), indent=1); print(f"BİTTİ {time.time() - t0:.0f}s")
