"""SiLU kapısı yerine halka kuralı (2_GUN.md, bölüm 1). Fikir: Baran Akyol. Eğitim ve metin yok (yalnızca kelime tablosundan rastgele tokenlar).
  p_i = sigma(g_i)          konuya yakınlık;  1. halka p >= 0,85;  2. halka 0,75 <= p < 0,85
  b_ij                      iki nöronun birbirine yakınlığı: rastgele tokenlarda kapılarının birlikte değişmesi (korelasyon), en yakın 16 arkadaş
  odak 2. halkaya geçer     takımda sayı2 > sayı1  ve  toplam2 > toplam1  ve  2. halkanın iç yakınlığı >= sınır
  secim  hepsi | bagli (birbirine en bağlı olanlar, 2 puan pay) | tek (eşitlikte geçmişi güçlü olan) | tekp (eşitlikte p'si yüksek olan)
Kontroller:  esik:X  yalnızca p >= X;   @ayni  kuralın açtığı kadar nöron, en yüksek p'den;   @rast  aynı kural, rastgele arkadaşlarla.
Değer:  silu = açılan nöron SiLU değerini korur;  sabit = açılan nöron tipik değerini verir (çarpma kalkar).
Kapananların toplam etkisi her deneyde aynı yolla, girdinin 64 koordinatından tahmin edilir (dinlenme akımı)."""
import argparse, json, math, time, torch
import torch.nn.functional as F
import hibrit_snn
from bilge_yol import wiki, parcala
from hibrit_snn import Hibrit
from soru import sinav, yeni_sorular
torch.set_grad_enabled(False)
Y1, Y2, PAY = 0.85, 0.75, 0.02

class Halka(Hibrit):
    def hazirla(self, yol, K=16, adet=4):
        E = torch.load(yol, weights_only=True)["E"]; self.P = [(e[0][:, :64].float(), e[1][:64].float()) for e in E]; self.ag = [e[4].float() for e in E]; w = self.w; self.W = [[w[f"model.layers.{l}.mlp.{q}_proj.weight"] for q in ("gate", "up", "down")] for l in range(self.L)]
        g = torch.Generator().manual_seed(11); ust = min(self.c["vocab_size"], self.tok.get_vocab_size()); X = [[] for _ in range(self.L)]
        def topla(l, x, k, u, a): X[l].append(x[1:].float()); return a
        for i in range(adet): self.kos(torch.cat([torch.tensor([self.c["bos_token_id"]]), torch.randint(0, ust, (255,), generator=g)]), kapi=topla, tek=i % 2 == 0)
        self.X = [torch.cat(x) for x in X]; self.N, self.B = [], []
        for l in range(self.L):
            z = self.X[l] @ self.W[l][0].float().T; z = F.normalize(z - z.mean(0), dim=0); s = z.T @ z; s.fill_diagonal_(-1); b, n = s.topk(K, -1); self.N.append(n); self.B.append(b)
        b = torch.stack(self.B); print("en yakın arkadaşa yakınlık: ortalama %.2f | en az bir arkadaşı olan nöron: >=0,85 %%%.0f, >=0,75 %%%.0f, >=0,60 %%%.0f, >=0,50 %%%.0f" % (b[..., 0].mean(), *[100 * (b[..., 0] >= e).float().mean() for e in (.85, .75, .6, .5)]), flush=True)
        g = torch.Generator().manual_seed(12); self.R = [torch.randint(0, self.M, n.shape, generator=g) for n in self.N]
        self.ek = {}; kat = {id(self.W[l][2]): l for l in range(self.L)}; ek = self.ek
        def linear(x, W, b=None): z = F.linear(x, W, b); l = kat.get(id(W)); return z + ek.pop(l).to(z.dtype) if l is not None and l in ek else z
        hibrit_snn.F = type("F_", (), {"silu": staticmethod(F.silu), "normalize": staticmethod(F.normalize), "linear": staticmethod(linear)})
    def gecmis(self, p):                                                         # iz(t) = iz(t-1) / 2 + p(t); ayrı parçalar birbirini görmez
        n = len(p); t = torch.arange(n); k = (0.5 ** (t[:, None] - t[None]).clamp(min=0).float()).tril()
        if self.blok is not None and len(self.blok) == n: k = k * ((self.blok[:, None] == self.blok[None]) | (self.blok[None] == -1))
        return k @ p
    def bant(self, l, p, kural, sinir, rast):
        """Etkisi açıkça büyük olan ateşler, açıkça küçük olan susar; aradaki bantta yarısı seçilir. Her seçim aynı sayıda nöron açar.
        kendi: bandın en etkilileri;  arkadas: ateşleyen arkadaşlarının desteği en çok olanlar;  ikisi: ikisinin sıra toplamı"""
        s = kural.split(":"); f, w = float(s[1]), float(s[2]); z = torch.log(p / (1 - p).clamp(min=1e-7)).clamp(-60, 60) if self.z is None else self.z; e = F.silu(z).abs() * self.ag[l]; n = self.M; sira = e.argsort(-1, descending=True).argsort(-1)
        a0, a1, orta = int((f - w) * n), int((f + w) * n), int(f * n); kesin, bant = sira < a0, (sira >= a0) & (sira < a1)
        if s[3] == "kendi": return sira < orta
        N = self.R[l] if rast else self.N[l]; guc = 1 - sira.float() / n; des = (self.B[l] * (self.B[l] >= sinir) * (guc * (sira < orta))[:, N]).sum(-1); puan = des if s[3] == "arkadas" else des / des.amax(-1, keepdim=True).clamp(min=1e-9) + 2 * guc
        return kesin | (bant & (puan.masked_fill(~bant, -1).argsort(-1, descending=True).argsort(-1) < orta - a0))
    z = None
    def ates(self, l, p, kural, sinir, rast):
        a, *s = kural.split(":")
        if a == "bant": return self.bant(l, p, kural, sinir, rast)
        if a == "esik": return p >= float(s[0])
        N = self.R[l] if rast else self.N[l]; b = self.B[l]; r1, r2 = p >= Y1, (p >= Y2) & (p < Y1); ark = b >= sinir; pN = p[:, N]; n1, n2 = (pN >= Y1) & ark, (pN >= Y2) & (pN < Y1) & ark
        s1, s2 = n1.sum(-1) + r1, n2.sum(-1) + r2; t1, t2 = (pN * n1).sum(-1) + p * r1, (pN * n2).sum(-1) + p * r2; ic = (b * n2).sum(-1) / n2.sum(-1).clamp(min=1)
        gec = (s2 > s1) & (t2 > t1) & (ic >= sinir); q = torch.where(r1, ~gec, r2 & gec)
        if s[0] == "hepsi": return q
        qN = q[:, N] & ark; bi = (b * qN).amax(-1); q = q & (bi >= (bi[:, N] * qN).amax(-1) - PAY)
        if s[0] == "bagli": return q
        iz = p if s[0] == "tekp" else self.gecmis(p); qN = q[:, N] & ark; return q & (iz >= (iz[:, N] * qN).amax(-1))
    def kur(self, ad):
        """ad = kural[@ayni|@rast][/sinir][+sabit]"""
        d, *v = ad.split("+"); d, *si = d.split("/"); kural, *ko = d.split("@"); sinir = float(si[0]) if si else 0.75; ko = ko[0] if ko else ""; sabit = bool(v); self.ist = []
        def sec(l, p):
            q = self.ates(l, p, kural, sinir, ko == "rast")
            if ko == "ayni": o = p.sort(-1, descending=True).values.gather(-1, (q.sum(-1, keepdim=True) - 1).clamp(min=0)); q = (p >= o) & (q.sum(-1, keepdim=True) > 0)
            return q
        self.blok = None; C, A = [], []
        for l in range(self.L):                                                  # tipik açık değer ve dinlenme akımı, rastgele tokenlardan
            x = self.X[l]; G, U, D = (w.float() for w in self.W[l]); z = self.z = x @ G.T; k, u = F.silu(z), x @ U.T; q = sec(l, torch.sigmoid(z)); c = (k * q).sum(0) / q.sum(0).clamp(min=1); c = torch.where(q.sum(0) > 0, c, torch.full_like(c, 1.5)); C.append(c)
            H = (k * u - (c if sabit else k) * u * q) @ D.T; P, k0 = self.P[l]; co = x @ P - k0; m, o = co.mean(0), H.mean(0); Z = co - m; S = Z.T @ Z / len(Z); W = torch.linalg.solve(S + 0.1 * S.diagonal().mean() * torch.eye(64), Z.T @ (H - o) / len(Z)); A.append((o - m @ W, W))
        def kapi(l, x, k, u, a):
            x = x.float(); self.z = x @ self.W[l][0].float().T; q = sec(l, torch.sigmoid(self.z)); self.ist.append(q[1:].float().mean().item()); P, k0 = self.P[l]; e = A[l][0] + (x @ P - k0) @ A[l][1]; e[0] = 0; self.ek[l] = e; y = (C[l] if sabit else k) * u * q; y[0] = a[0]; return y.to(a.dtype)
        return kapi

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--veri", default="."); ap.add_argument("--hazirlik", required=True); ap.add_argument("--parca", type=int, default=4); ap.add_argument("--is_parcacigi", type=int, default=4); ap.add_argument("--soru_adim", type=int, default=3); ap.add_argument("--cikti", default="halka.json")
    ap.add_argument("--deney", nargs="+", default=["esik:0.5", "esik:0.75", "esik:0.85", "halka:hepsi", "halka:hepsi@ayni", "halka:hepsi@rast", "halka:hepsi/0.5", "halka:hepsi@ayni/0.5", "halka:hepsi@rast/0.5", "halka:bagli/0.5", "halka:tek/0.5", "halka:tekp/0.5", "halka:tek@ayni/0.5", "halka:hepsi/0.5+sabit", "esik:0.75+sabit"]); a = ap.parse_args(); torch.set_num_threads(a.is_parcacigi)
    t = time.time(); m = Halka(a.model); m.hazirla(a.hazirlik); T = parcala(m, wiki("wikimedia/wikipedia", "20231101.tr", "train", 200000, 248, a.veri), 256, a.parca); S = yeni_sorular()[::a.soru_adim]; print(f"hazırlık {time.time() - t:.0f}s", flush=True)
    def metin(kapi=None):
        k, z = [], []
        for p in T: y = m.kos(p, kapi=kapi); k.append(F.cross_entropy(y[:-1], p[1:].to(y.device)).item()); z.append(y.argmax(-1).cpu())
        return k, z
    k0, z0 = metin(); s0 = sinav(m, S=S); bil = [x[2] for x in s0]; R = {}; print(f"orijinal perplexity {math.exp(sum(k0) / len(k0)):.2f}, serbest bilinen {sum(bil)}/{len(S)}", flush=True)
    for ad in a.deney:
        t = time.time(); kp = m.kur(ad); k, z = metin(kp); ac = sum(m.ist) / len(m.ist); f = torch.tensor(k) - torch.tensor(k0); u = sum((x == y).float().mean().item() for x, y in zip(z, z0)) / len(z); s = sinav(m, kp, S=S, hangi=bil); kor = sum(x[2] for x, b in zip(s, bil) if b) / sum(bil)
        R[ad] = dict(kayip=100 * (math.exp(min(20, f.mean())) - 1), hata=200 * f.std().item() / len(f) ** 0.5, uyum=100 * u, koruma=100 * kor, acik=100 * ac)
        print(f"{ad:26s} | açık nöron %{100 * ac:5.1f} | kayıp %{R[ad]['kayip']:9.1f} (±{R[ad]['hata']:.1f}) | aynı token %{100 * u:3.0f} | bilinen cevap %{100 * kor:5.1f} | {time.time() - t:.0f}s", flush=True)
    json.dump(R, open(a.cikti, "w"), indent=1); print("BİTTİ")
