"""Q ve K'nın yerine kelime haritası (2_GUN.md, bölüm 4). Fikir: Baran Akyol. Eğitim yok; katsayılar tek seferlik en küçük karelerle bulunur.
Her kelimenin haritadaki yeri, katman girişinin 64 koordinatıdır. Dinleyen i, konuşan j; Q ve K hiç hesaplanmaz.
  konum   j ne kadar geride (uzaklık başına sabit sayı)               onem   j'nin kendi yükü (başlık başına bir nöron)
  kimlik  aynı kelime mi, bu kelimeden sonra gelen miydi              yakin  haritada yakınlık: cos(i, j) ve cos(i, j'den önceki)
  mercek  her başlık haritaya kendi gözüyle bakar: koordinat başına ağırlıklı yakınlık
  kopya   bir önceki katmanın haritası yeniden kullanılır (16 başlığın puanları);  kopya2 iki önceki;  kayik bir önceki, bir kelime kaymış
  baslangic  konuşacak bir şey yoksa başlangıç tokenına bakılır: başlık başına bir nöron (her seçenekte var)
  dusuk:R  karşılaştırma: gerçek Q ve K, ama yalnızca haritanın R koordinatından hesaplanır (haritada bilgi var mı?)"""
import argparse, json, math, os, time, torch
import torch.nn.functional as F
from bilge_yol import wiki, parcala
from hibrit_snn import Hibrit
from soru import sinav, yeni_sorular
torch.set_grad_enabled(False); R = 64
SINIR = torch.tensor([*range(16), 23, 31, 47, 63, 95, 127, 191, 255, 511])           # uzaklık kutuları
GRUP = dict(konum=(0, 25), onem=(25, 89), kimlik=(89, 95), yakin=(95, 97), mercek=(97, 225), kopya=(225, 241), kopya2=(241, 257), kayik=(257, 273)); NF = 273; KULLAN = None

class Kelime(Hibrit):
    harita = {}; al = None; dusuk = None; x_ = ids = None
    def kos(self, ids, *a, **k): self.ids = ids; return super().kos(ids, *a, **k)
    def rms(self, ad, x):
        y = super().rms(ad, x)
        if ad.endswith("input_layernorm"): self.x_, self.h_ = y, x
        return y
    def konum(self, n):
        b = self.blok
        if b is None: return torch.arange(n)
        s = int((b == -1).sum()); return torch.tensor([i if i < s else s + int((b[s:i] == b[i]).sum()) for i in range(n)])
    def ozellik(self, l, x):
        """[i, j, NF], başlangıç tokenı hariç"""
        n = len(x) - 1; m, P, s = self.pca[l]; c = (x[1:].float() - m) @ P[:, :R] / s[:R]; k = self.konum(len(x))[1:]; ilk = (k > 1).float()[:, None]; o = torch.cat([torch.zeros(1, R), c[:-1]]) * ilk; X = torch.zeros(n, n, NF)
        X.scatter_(2, torch.bucketize((k[:, None] - k[None]).clamp(min=0), SINIR)[..., None], 1.0); X[:, :, 25:89] = c[None]
        t = self.ids[1:]; ot = torch.cat([torch.tensor([-1]), t[:-1]]); ot = torch.where(k > 1, ot, torch.full_like(ot, -1)); N = lambda a: F.normalize(a, dim=-1)
        X[..., 89] = (t[:, None] == t[None]).float(); X[..., 90] = (t[:, None] == ot[None]).float(); X[..., 91] = ((ot[:, None] == t[None]) & (ot[:, None] >= 0)).float(); X[..., 92] = ((ot[:, None] == ot[None]) & (ot[:, None] >= 0)).float()
        if l == 0 or self.c0 is None or len(self.c0) != n: self.c0 = c
        c0 = self.c0; o0 = torch.cat([torch.zeros(1, R), c0[:-1]]) * ilk; X[..., 93] = N(c0) @ N(c0).T; X[..., 94] = N(c0) @ N(o0).T; X[..., 95] = N(c) @ N(c).T; X[..., 96] = N(c) @ N(o).T
        X[..., 97:161] = c[:, None] * c[None]; X[..., 161:225] = c[:, None] * o[None]
        if l and self.onceki is not None and self.onceki.shape[-1] == n + 1: y = self.onceki[:, 1:, 1:].permute(1, 2, 0) / 5; X[..., 225:241] = y; X[:, 1:, 257:273] = y[:, :-1] * (k[1:] > 1).float()[None, :, None]
        if l > 1 and self.onceki2 is not None and self.onceki2.shape[-1] == n + 1: X[..., 241:257] = self.onceki2[:, 1:, 1:].permute(1, 2, 0) / 5
        return X, c
    c0 = onceki = onceki2 = sustur = None; degis = None; den = None; hata = None
    def tahmin(self, H, X, c): f, b, u, t = H; n = len(c) + 1; S = torch.zeros(self.H, n, n); S[:, 1:, 1:] = (X[..., f] @ b).permute(2, 0, 1); S[:, 1:, 0] = (u + c @ t).T; return S
    def karsilastir(self, l, q, k):
        if self.dusuk: return self.az(l)
        S = super().karsilastir(l, q, k)
        if self.al is not None: self.al(l, self.x_, S)
        if self.den is not None: X, c = self.ozellik(l, self.x_); self.aday = {ad: self.tahmin(H[l], X, c) for ad, H in self.den.items()}
        if l in self.harita and (self.degis is None or self.degis[l].any()):
            X, c = self.ozellik(l, self.x_); y = self.tahmin(self.harita[l], X, c); S = y if self.degis is None else torch.where(self.degis[l][:, None, None], y, S)
        self.onceki2, self.onceki = self.onceki if l else None, S; return S
    def birlestir(self, l, A, v):
        """den doluysa: her haritanın o başlığın çıktısında yaptığı hata; sus = başlık hiç konuşmasa"""
        if self.den is not None:
            n = A.shape[-1]; W = self.w[f"model.layers.{l}.self_attn.o_proj.weight"].float().view(-1, self.H, self.hd); y = torch.ones(n, n, dtype=torch.bool).triu(1); h_ = self.h_[1:].float(); g_ = self.w[f"model.layers.{l}.post_attention_layernorm.weight"].float() / h_.pow(2).mean(-1, keepdim=True).sqrt(); en = (h_ * g_).var(0).sum(); olc = lambda D: torch.stack([(((D[h] @ v[h])[1:] @ W[:, h].T) * g_).pow(2).sum(-1).mean() / en for h in range(self.H)])
            for ad, S in self.aday.items(): self.hata.setdefault(ad, torch.zeros(self.L, self.H))[l] += olc(S.masked_fill(y, -math.inf).softmax(-1) - A)
            self.hata.setdefault("sus", torch.zeros(self.L, self.H))[l] += olc(A); b = torch.zeros_like(A); b[..., 0] = 1; self.hata.setdefault("yalnız başlangıç", torch.zeros(self.L, self.H))[l] += olc(b - A)
        if self.sustur is not None: v = v * ~self.sustur[l][:, None, None]
        return A @ v
    def az(self, l):                                                             # Q ve K yalnızca R koordinattan
        x = self.x_; m, P, s = self.pca[l]; P = P[:, :self.dusuk]; y = m + (x.float() - m) @ P @ P.T; y[0] = x[0]; n = len(x); a = self.konum(n)[:, None] * self.frek[None]; a = torch.cat([a, a], -1); co, si = a.cos(), a.sin(); d = lambda x: torch.cat([-x[..., self.hd // 2:], x[..., :self.hd // 2]], -1); o = []
        for z in "qk": v = Hibrit.rms(self, f"model.layers.{l}.self_attn.{z}_norm", F.linear(y, self.w[f"model.layers.{l}.self_attn.{z}_proj.weight"]).view(n, -1, self.hd)).transpose(0, 1); o.append(v * co + d(v) * si)
        return Hibrit.karsilastir(self, l, o[0], o[1].repeat_interleave(self.H // len(o[1]), 0))
    def topla(self, parcalar):
        self.H = self.c["num_attention_heads"]; D = [[] for _ in range(self.L)]; self.al = lambda l, x, S: D[l].append((self.ids, x.clone(), S.clone()))
        for p in parcalar: self.kos(p)
        self.al = None; return D
    def pca_kur(self, D, r=256):
        self.pca = []
        for d in D: X = torch.cat([x[1:].float() for _, x, _ in d]); m = X.mean(0); Z = X - m; e, V = torch.linalg.eigh(Z @ Z.T); e, V = e.flip(0)[:r].clamp(min=1e-6), V.flip(1)[:, :r]; P = Z.T @ V / e.sqrt(); self.pca.append((m, P, (e / len(X)).sqrt()))
    def gram(self, D, satir=64):
        """Her başlık için ağırlıklı en küçük kareler: önemli çiftler (orijinalin baktıkları) daha çok sayılır, satır kayması serbest"""
        nf = len(KULLAN); G = torch.zeros(self.L, self.H, nf, nf); B = torch.zeros(self.L, self.H, nf); self.D = D; ge = torch.Generator().manual_seed(3)
        for l in range(self.L):
            for no, (ids, x, S) in enumerate(D[l]):
                self.ids, self.blok, self.c0, self.onceki = ids, None, self.D0(ids), D[l - 1][no][2] if l else None; self.onceki2 = D[l - 2][no][2] if l > 1 else None; X, c = self.ozellik(l, x); X = X[..., KULLAN]; n = len(X); i, j = torch.tril_indices(n, n); se = (torch.zeros(n, dtype=torch.bool).index_fill_(0, torch.randperm(n, generator=ge)[:satir], True))[i]; i, j = i[se], j[se]; Xp = X[i, j]; A = S.masked_fill(torch.ones(n + 1, n + 1, dtype=torch.bool).triu(1), -math.inf).softmax(-1)[:, 1:, 1:]
                for h in range(self.H): w, s = self.agir(A[h])[i, j], S[h, 1:, 1:][i, j]; Xw = Xp * w[:, None]; M = torch.zeros(n, nf).index_add_(0, i, Xw); ms = torch.zeros(n).index_add_(0, i, w * s); G[l, h] += Xw.T @ Xp - M.T @ M; B[l, h] += Xw.T @ s - M.T @ ms
        self.G, self.B_ = G, B
    def agir(self, A): n = len(A); return (0.5 * A / A.sum(-1, keepdim=True).clamp(min=1e-9) + 0.5 * torch.ones(n, n).tril() / torch.arange(1, n + 1)[:, None])
    def coz(self, gruplar, katmanlar=None):
        f = torch.cat([torch.arange(*GRUP[g]) for g in gruplar]); y = {int(v): i for i, v in enumerate(KULLAN)}; fy = torch.tensor([y[int(v)] for v in f]); H = {}
        for l in range(self.L) if katmanlar is None else katmanlar:
            G = self.G[l][:, fy][:, :, fy].double(); d = G.diagonal(dim1=1, dim2=2).clamp(min=1e-6).sqrt(); g = G / d[:, :, None] / d[:, None] + 1e-3 * torch.eye(len(f), dtype=torch.float64); b = torch.stack([torch.cholesky_solve((self.B_[l][h, fy].double() / d[h])[:, None], torch.linalg.cholesky(g[h]))[:, 0] / d[h] for h in range(self.H)], 1).float()
            A1, Y1, W1 = [], [], []
            for no, (ids, x, S) in enumerate(self.D[l]):                         # başlangıç nöronu: satır kaymasına göre başlangıç tokenının puanı
                self.ids, self.blok = ids, None; self.c0 = self.D0(ids); self.onceki = self.D[l - 1][no][2] if l else None; self.onceki2 = self.D[l - 2][no][2] if l > 1 else None; X, c = self.ozellik(l, x); n = len(c); E = S[:, 1:, 1:] - (X[..., f] @ b).permute(2, 0, 1); A = S.masked_fill(torch.ones(n + 1, n + 1, dtype=torch.bool).triu(1), -math.inf).softmax(-1)
                Y1.append(torch.stack([S[h, 1:, 0] - (self.agir(A[h, 1:, 1:]) * E[h]).sum(-1) for h in range(self.H)], 1)); A1.append(torch.cat([torch.ones(n, 1), c], 1))
            A1, Y1 = torch.cat(A1), torch.cat(Y1); g = A1.T @ A1; T = torch.linalg.solve(g + 1e-2 * g.diagonal().mean() * torch.eye(R + 1), A1.T @ Y1); H[l] = (f, b, T[0], T[1:])
        return H
    def D0(self, ids):
        m, P, s = self.pca[0]; x = next(x for i, x, _ in self.D[0] if i is ids); return (x[1:].float() - m) @ P[:, :R] / s[:R]

def kendi_metni(m, yol, B=8, N=256):
    """Modelin başlangıç tokenından kendi yazdığı metin (sıcaklık 1); dışarıdan metin kullanmadan gerçek dile benzer ölçüm verisi"""
    if os.path.exists(yol): return torch.load(yol, weights_only=True)
    w, c, g = m.w, m.c, torch.Generator().manual_seed(17); kh, qh, hd = c["num_key_value_heads"], c["num_attention_heads"], m.hd; y = qh // kh; E = w["model.embed_tokens.weight"]; ids = torch.full((B, 1), c["bos_token_id"]); K, V = (torch.zeros(m.L, B, kh, N, hd) for _ in range(2)); d = lambda x: torch.cat([-x[..., hd // 2:], x[..., :hd // 2]], -1); ust = m.tok.get_vocab_size()
    for t in range(N):
        a = torch.cat([t * m.frek] * 2); co, si = a.cos(), a.sin(); h = E[ids[:, -1]]
        for l in range(m.L):
            p = f"model.layers.{l}."; x = Hibrit.rms(m, p + "input_layernorm", h); q, k, v = (F.linear(x, w[p + f"self_attn.{z}_proj.weight"]).view(B, -1, hd) for z in "qkv"); q, k = Hibrit.rms(m, p + "self_attn.q_norm", q), Hibrit.rms(m, p + "self_attn.k_norm", k); q, k = q * co + d(q) * si, k * co + d(k) * si; K[l, :, :, t], V[l, :, :, t] = k, v
            A = (q.view(B, kh, y, hd) @ K[l, :, :, :t + 1].transpose(2, 3) / hd ** 0.5).softmax(-1); h = h + F.linear((A @ V[l, :, :, :t + 1]).reshape(B, -1), w[p + "self_attn.o_proj.weight"]); x = Hibrit.rms(m, p + "post_attention_layernorm", h); h = h + F.linear(F.silu(F.linear(x, w[p + "mlp.gate_proj.weight"])) * F.linear(x, w[p + "mlp.up_proj.weight"]), w[p + "mlp.down_proj.weight"])
        z = F.linear(Hibrit.rms(m, "model.norm", h), w.get("lm_head.weight", E)).float(); z[:, ust:] = -math.inf; z[:, [i for i in (c["bos_token_id"], c.get("eos_token_id")) if isinstance(i, int)]] = -math.inf; ids = torch.cat([ids, torch.multinomial(z.softmax(-1), 1, generator=g)], 1)
    torch.save(ids[:, :N].clone(), yol); return ids[:, :N]

def metin(m, T):
    k, z = [], []
    for p in T: y = m.kos(p); k.append(F.cross_entropy(y[:-1], p[1:]).item()); z.append(y.argmax(-1))
    return k, z
def yaz(ad, k, z, k0, z0, t, ek=""):
    f = torch.tensor(k) - torch.tensor(k0); u = sum((x == y).float().mean().item() for x, y in zip(z, z0)) / len(z); r = dict(kayip=100 * (math.exp(min(20, f.mean())) - 1), hata=200 * f.std().item() / len(f) ** 0.5, uyum=100 * u)
    print(f"  {ad:44s} | kayıp %{r['kayip']:10.1f} (±{r['hata']:.1f}) | aynı token %{r['uyum']:3.0f}{ek} | {time.time() - t:.0f}s", flush=True); return r

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--harita", default="kelime_harita06.pt"); ap.add_argument("--kaynaklar", nargs="+", default=["kendi", "rastgele"]); ap.add_argument("--mod", default="hepsi"); ap.add_argument("--model", required=True); ap.add_argument("--veri", default="."); ap.add_argument("--kal", type=int, default=2); ap.add_argument("--test", type=int, default=2); ap.add_argument("--kaynak", nargs="+", default=["rastgele", "metin"]); ap.add_argument("--secenek", nargs="+", default=["konum", "konum+onem", "konum+onem+kimlik+yakin", "konum+onem+kimlik+yakin+mercek"]); ap.add_argument("--oran", type=float, nargs="+", default=[.25, .5, .75]); ap.add_argument("--dusuk", type=int, nargs="*", default=[64, 256]); ap.add_argument("--cikti", default="kelime1.json"); a = ap.parse_args(); torch.set_num_threads(4); t0 = time.time(); KULLAN = torch.cat([torch.arange(*GRUP[g]) for g in GRUP if any(g in s.split(" ")[-1].split("+") for s in a.secenek)] or [torch.arange(1)])
    m = Kelime(a.model); T = parcala(m, wiki("wikimedia/wikipedia", "20231101.tr", "train", 200000, 248, a.veri), 256, 24); g = torch.Generator().manual_seed(7); ust = min(m.c["vocab_size"], m.tok.get_vocab_size()); bos = torch.tensor([m.c["bos_token_id"]])
    if a.mod == "baslik":                                                        # başlık başlık: harita Q ve K'nın yerini nerede tutuyor?
        KM = list(kendi_metni(m, a.veri + "/kendi_metni06.pt")); De = {}; KU = {}
        for ky, P in (("kendi", KM[:a.kal]), ("rastgele", [torch.cat([bos, torch.randint(0, ust, (255,), generator=g)]) for _ in range(a.kal)])):
            if ky not in a.kaynaklar: continue
            t = time.time(); D = m.topla(P); m.pca_kur(D); m.gram(D); pc = m.pca
            for s in a.secenek: De[ky + " " + s] = (m.coz(s.split("+")), pc)
            print(f"{ky}: {time.time() - t:.0f}s", flush=True)
        E = {}
        for ad, P in (("kendi metni", KM[6:]), ("gerçek metin", T[:2])):
            m.hata = {}
            for ky in a.kaynaklar:
                m.den = {k: v[0] for k, v in De.items() if k.startswith(ky)}; m.pca = next(v[1] for k, v in De.items() if k.startswith(ky))
                for p in P: m.kos(p)
                if ky == a.kaynaklar[0]: s0 = {k: m.hata.pop(k) for k in ("sus", "yalnız başlangıç")}
            m.hata.update(s0); E[ad] = {k: v / len(P) for k, v in m.hata.items()}; s = E[ad]["sus"]; print(f"\n{ad}: başlığın çıktısındaki hata, susmaya göre (0 = kusursuz, 1 = başlık hiç yok gibi)")
            for k, v in E[ad].items(): print(f"  {k:60s} toplam {v.sum() / s.sum():6.3f} | ortanca başlık {(v / s).median():6.3f} | hatası %10'un altında olan başlık {int((v / s < .1).sum()):3d}/448")
        torch.save(dict(E=E, De=De), a.veri + "/" + a.harita); print(f"BİTTİ {time.time() - t0:.0f}s"); raise SystemExit
    if a.mod == "egri":                                                          # etkisi en az olan başlıklardan başlayarak Q ve K'yı çıkar
        Z = torch.load(a.veri + "/" + a.harita, weights_only=True); m.H = m.c["num_attention_heads"]; m.test = T[:a.test]; k0, z0 = metin(m, m.test); print(f"orijinal perplexity {math.exp(sum(k0) / len(k0)):.2f}", flush=True); C = {}
        for s in a.secenek:
            sus = s == "sus"; E = Z["E"]["kendi metni"]["sus" if sus else s]; m.harita, m.pca = (m.harita, m.pca) if sus and hasattr(m, "pca") else ({}, None) if sus else Z["De"][s]
            for o in a.oran:
                t = time.time(); q = E.flatten().argsort()[:int(o * E.numel())]; b = torch.zeros(E.numel(), dtype=torch.bool); b[q] = True; b = b.view_as(E); m.sustur, m.degis = (b, torch.zeros_like(b)) if sus else (None, b)
                C[f"{s}|{o}"] = yaz(f"{s} | başlıkların %{100 * o:.0f}'i", *metin(m, m.test), k0, z0, t)
        json.dump(C, open(a.cikti, "w"), indent=1); raise SystemExit
    k0, z0 = metin(m, T[:a.test]); print(f"orijinal perplexity {math.exp(sum(k0) / len(k0)):.2f} | {time.time() - t0:.0f}s", flush=True); C = {}
    for ky in a.kaynak:
        t = time.time(); D = m.topla([torch.cat([bos, torch.randint(0, ust, (255,), generator=g)]) for _ in range(a.kal)] if ky == "rastgele" else T[24 - a.kal:]); m.pca_kur(D); m.gram(D); print(f"\n{ky} tokenlardan çıkarılan harita, bütün katmanlarda Q ve K yok ({time.time() - t:.0f}s)", flush=True)
        for gr in [x.split("+") for x in a.secenek]: t = time.time(); m.harita = m.coz(gr); C[ky, "+".join(gr)] = yaz("+".join(gr), *metin(m, T[:a.test]), k0, z0, t)
        m.harita = {}
        for r in a.dusuk: t = time.time(); m.dusuk = r; C[ky, f"dusuk:{r}"] = yaz(f"karşılaştırma: Q ve K {r} koordinattan", *metin(m, T[:a.test]), k0, z0, t); m.dusuk = None
    json.dump({"|".join(k): v for k, v in C.items()}, open(a.cikti, "w"), indent=1); print(f"BİTTİ {time.time() - t0:.0f}s")
