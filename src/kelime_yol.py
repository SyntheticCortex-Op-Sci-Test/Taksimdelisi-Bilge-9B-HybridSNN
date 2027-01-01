"""Kelimelerde manifold ve halka kuralı işe yarıyor mu? (2_GUN.md, bölüm 4). Fikirler: Baran Akyol. Q ve K yok, ölçü: başlığın çıktısındaki hata (0 kusursuz, 1 susmak).
  yakin   düz yakınlık;   yol   manifold: dinleyenin 16 arkadaşından geçen en güçlü yol, max(b_ij, max_m b_im b_mj);   ryol   aynısı, rastgele arkadaşlarla
  halka   1. halka: öndekine yakınlık p >= 0,85;  2. halka 0,75-0,85.  2. halka sayıca, toplamca ve kendi içinde yakınlıkça üstünse odak ona geçer (iki halka yer değiştirir)
  rhalka  aynısı, iç yakınlık rastgele kelimelerden ölçülür"""
import argparse, math, time, torch
import torch.nn.functional as F
import kelime
from bilge_yol import wiki, parcala
from kelime import Kelime, kendi_metni
torch.set_grad_enabled(False)

class Yol(Kelime):
    ge = torch.Generator().manual_seed(9)
    def ozellik(self, l, x):
        X, c = super().ozellik(l, x); n = len(c); N = F.normalize(c, dim=-1); s = (N @ N.T).clamp(min=0); u = torch.ones(n, n, dtype=torch.bool).tril(); s_ = s.masked_fill(~u, 0).clone(); s_.fill_diagonal_(0); b, f = s_.topk(16, -1); r = (torch.rand(n, 16, generator=self.ge) * torch.arange(1, n + 1)[:, None]).long(); self.sim = s
        k = self.konum(n + 1)[1:]; ilk = (k > 1).float(); Y = []
        for fr in (f, r): a = torch.maximum(s, (s[fr] * b[..., None]).amax(1)); Y += [a, torch.cat([torch.zeros(n, 1), a[:, :-1]], 1) * ilk]
        return torch.cat([X[..., :97], torch.stack(Y, -1)], -1), c
    def halka(self, S, rast):
        n = S.shape[-1]; u = torch.ones(n, n, dtype=torch.bool).tril(); S = S.masked_fill(~u, -math.inf); T = S[:, 1:, 1:]; p = (T - T.amax(-1, keepdim=True)).exp(); r1, r2 = p >= .85, (p >= .75) & (p < .85); s = self.sim if not rast else self.sim[:, torch.randperm(n - 1, generator=self.ge)]
        ic = lambda r: ((r.float() @ s) * r).sum(-1) / r.sum(-1).clamp(min=1) ** 2; c1, c2 = r1.sum(-1), r2.sum(-1); gec = (c2 > c1) & ((p * r2).sum(-1) > (p * r1).sum(-1)) & (ic(r2) > ic(r1)); self.gecen.append(gec.float().mean().item()); g = gec[..., None]
        Y = torch.where(g & r2, T + math.log(1 / .8), torch.where(g & r1, T + math.log(.8), T)); S = S.clone(); S[:, 1:, 1:] = Y; return S
    gecen = []

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--veri", default="."); a = ap.parse_args(); torch.set_num_threads(4); t0 = time.time()
    kelime.GRUP = dict(konum=(0, 25), onem=(25, 89), kimlik=(89, 95), yakin=(95, 97), yol=(97, 99), ryol=(99, 101)); kelime.NF = 225; kelime.KULLAN = torch.arange(101); m = Yol(a.model); KM = list(kendi_metni(m, a.veri + "/kendi_metni06.pt")); T = parcala(m, wiki("wikimedia/wikipedia", "20231101.tr", "train", 200000, 248, a.veri), 256, 4)
    kelime.NF = 273; kelime.Kelime.ozellik.__globals__["NF"] = 273
    D = m.topla(KM[:5]); m.pca_kur(D); m.gram(D); H = {s: m.coz(s.split("+")) for s in ("konum+onem", "konum+onem+yakin", "konum+onem+yakin+yol", "konum+onem+yakin+ryol")}; print(f"hazırlık {time.time() - t0:.0f}s", flush=True)
    eski = m.tahmin
    for ad, P in (("kendi metni", KM[6:]), ("gerçek metin", T)):
        E = {}
        for p in P:                                                              # her metin ayrı ayrı: farkın oynaması görülsün
            m.hata, m.den = {}, dict(H); m.den["yol + halka"] = H["konum+onem+yakin+yol"]; m.den["yol + rhalka"] = H["konum+onem+yakin+yol"]; sira = iter(())
            def tahmin(h, X, c):
                S = eski(h, X, c); m.no = (m.no + 1) % 6; return m.halka(S, m.no == 5) if m.no >= 4 else S
            m.no = -1; m.tahmin = tahmin; m.gecen = []; m.kos(p); s = m.hata["sus"]
            for k, v in m.hata.items(): E.setdefault(k, []).append((float(v.sum() / s.sum()), float((v / s).median()), v / s))
        print(f"\n{ad} ({len(P)} parça), halka kuralı dinleyenlerin %{100 * sum(m.gecen) / len(m.gecen):.0f}'inde odağı değiştirdi")
        for k, v in E.items():
            if k in ("sus", "yalnız başlangıç"): continue
            r = torch.stack([x[2] for x in v]); t = torch.tensor([x[0] for x in v]); print(f"  {k:26s} toplam hata {t.mean():.4f} | ortanca başlık {sum(x[1] for x in v) / len(v):.3f}", end="")
            for ref in ("konum+onem+yakin", "konum+onem+yakin+ryol", "yol + rhalka"):
                q = r - torch.stack([x[2] for x in E[ref]]); d = q.mean((0, 2)); print(f" | {'düz yakına' if ref.endswith('yakin') else 'rastgele yola' if ref.endswith('ryol') else 'rastgele halkaya'} göre {d.mean():+.4f} (±{2 * d.std() / len(d) ** .5:.4f})", end="")
            print()
    print(f"BİTTİ {time.time() - t0:.0f}s")
