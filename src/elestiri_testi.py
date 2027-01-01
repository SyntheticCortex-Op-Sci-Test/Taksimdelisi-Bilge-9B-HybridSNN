"""1. gün raporuna gelen iki haklı eleştirinin testi (ayarlar değişmeden).
A) TAM SAYI TOPLAMA: darbe adımı s_j ve grup ölçeği ağırlığın içine katlanır. w~ = yuvarla(W_ij s_j / 2^e), |w~| <= 127, 64'lük gruplara 2'nin katı ölçek. Böylece her darbe 8 bitlik bir tam sayı ekler; grup ölçeği yalnızca kaydırmadır.
B) ADİL KIYAS: sinyalleri de 8 bit olan (8x8 bit çarpma) transformer; bir de aynı susma kuralıyla (kapalı nöronun sinyal ve çıkış ağırlıkları okunmaz)."""
import json, math, sys, time, torch
import torch.nn.functional as F
import bilge_dalga as bd
from sorular_ import sorular, yeni_sorular
YOL, METIN, CIK = sys.argv[1:4]; N1, N2 = int(sys.argv[4]), int(sys.argv[5]); AY = dict(P=4096, R=128, r=256, rq=512, rs=256, p1=4, p2=128, rk=32, pencere=8.0, ince=0.03, pen=0.5)
class Test(bd.BilgeDalga):
    kip = None
    def katla(self, iki=True):
        """Ağırlıkları s_j ile çarpıp yeniden 8 bite yuvarlar; iki=True: ölçek 2'nin katı"""
        en = 0.0
        def q(W, s, satir=False):                                                        # W [çıkış, giriş], s [giriş];  satir: gruplar girişin sütunu boyunca (down)
            nonlocal en; Z = W.float() * s; Z = Z.T if satir else Z; G = Z.reshape(Z.shape[0], -1, 64); o = G.abs().amax(-1, keepdim=True).clamp(min=1e-12) / 127; o = 2.0 ** o.log2().ceil() if iki else o; T = (G / o).round(); en = max(en, float(T.abs().max())); Z = (T * o).reshape(Z.shape); Z = Z.T if satir else Z; return (Z / s).to(W.dtype)
        for K, N in zip(self.K, self.N):
            for z in "qkv": K["W" + z] = q(K["W" + z], N["sa"])
            K["Wo"] = q(K["Wo"], N["vo"].reshape(-1)); K["Wg"], K["Wu"] = q(K["Wg"], N["sm"]), q(K["Wu"], N["sm"]); K["Wd"] = q(K["Wd"], K["mlp_out"], True); K["rest_read"] = q(K["rest_read"].T, N["sm"]).T; K["rest_write"] = q(K["rest_write"].T, N["sc"], True).T if False else K["rest_write"]
        for i in range(0, len(self.Lh), 8192): self.Lh[i:i + 8192] = q(self.Lh[i:i + 8192], self.ss)
        return en
    def katman(self, l, h, konum, gor, KV, duz, yaz):
        if not (duz and self.kip): return super().katman(l, h, konum, gor, KV, duz, yaz)
        K, n = self.K[l], len(h); qh, kh, hd = self.qh, self.kh, self.hd; ka = qh // kh; bas = lambda y: y.view(n, -1, hd).transpose(0, 1); q8 = lambda x, s: (lambda u: (u / (o := u.abs().amax(-1, keepdim=True).clamp(min=1e-9) / 127)).round() * o * s)(x / s)      # kanal başına sabit adım + token başına tek ölçek, 8 bit
        x = q8(self.rms(h, K["ga"]), K["att_in"]); q, k, v = (bas(self.lin(K["W" + z], x)) for z in "qkv"); a = konum * 2 * math.pi; a = torch.cat([a, a], -1); co, si = a.cos().float(), a.sin().float(); d = lambda x: torch.cat([-x[..., hd // 2:], x[..., :hd // 2]], -1); q, k = self.rms(q, K["gq"]), self.rms(k, K["gk"]); q, k = q * co + d(q) * si, k * co + d(k) * si
        ok, ov = KV[l] if KV[l] is not None else (self.K0[l][:, None], self.V0[l][:, None]); k, v = torch.cat([ok, k], 1), torch.cat([ov, v], 1); S = (q @ k.repeat_interleave(ka, 0).transpose(1, 2)) / hd ** 0.5; S = S if gor is None else S.masked_fill(~gor, -math.inf); o = (S.softmax(-1) @ v.repeat_interleave(ka, 0)).transpose(0, 1).reshape(n, -1); h = h + self.lin(K["Wo"], q8(o, K["o_step"].reshape(-1)), 64.0)
        x = q8(self.rms(h, K["gm"]), K["mlp_in"]); kk = F.silu(self.lin(K["Wg"], x)); y = kk * self.lin(K["Wu"], x)
        if self.kip == "susan": ac = kk.abs() * K["impact"] >= K["threshold"]; self.acik.append(float(ac.float().mean())); y = y * ac; h = h + (x @ K["rest_read"] - K["rest_center"]) @ K["rest_write"] + K["rest_bias"]
        return h + self.lin(K["Wd"], q8(y, K["mlp_out"]), 64.0)
t0 = time.time(); m = Test(YOL); m.kur(AY); ids = m.kodla(open(METIN, encoding="utf-8").read()); T = [ids[i * 256:(i + 1) * 256] for i in range(24, 24 + N1)]; U = [ids[60 * 256 + i * 2048:60 * 256 + (i + 1) * 2048] for i in range(N2)]; SY, SE = yeni_sorular(), sorular(); tr = [s[0].endswith(" tr") for s in SY + SE]; R = {}; m.acik = []
def olc(ad, duz, kip=None):
    t = time.time(); m.kip = kip; m.acik = []; k, z = m.metin(T, duz); u, _ = m.metin(U, duz, True) if U else ([], []); s = m.sorular(SY, duz) + m.sorular(SE, duz); R[ad] = dict(k=k, u=u, s=[x[0] for x in s], acik=sum(m.acik) / max(1, len(m.acik))); B = R["8 bit ağırlık"]; f = torch.tensor(k) - torch.tensor(B["k"]); h = 200 * f.std() / len(f) ** .5 if len(f) > 1 else 0; g = torch.tensor(u) - torch.tensor(B["u"]) if u else torch.zeros(1); kor = lambda q: f"{sum(a and b for a, b, c in zip(R[ad]['s'], B['s'], q) if c)}/{sum(b for b, c in zip(B['s'], q) if c)}"
    print(f"{ad:44s} | kısa kayıp %{100 * (math.exp(f.mean()) - 1):5.1f} (±{h:.1f}) | uzun %{100 * (math.exp(g.mean()) - 1):5.1f} | korunan cevap {kor([True] * len(tr))}, Türkçe {kor(tr)} | toplam doğru {sum(R[ad]['s'])}" + (f" | açık nöron %{100 * R[ad]['acik']:.0f}" if kip == "susan" else "") + f" | {time.time() - t:.0f}s", flush=True); json.dump(R, open(CIK, "w", encoding="utf-8"))
olc("8 bit ağırlık", True); olc("tam SNN (bugünkü)", False); olc("B1: 8 bit ağırlık + 8 bit sinyal", True, "int8"); olc("B2: aynısı + susan nöronlar", True, "susan")
e = m.katla(True); olc("A: tam SNN, adım ağırlığa katlı, 2'nin katı", False); print("en büyük ağırlık tam sayısı:", e, f"| toplam {(time.time() - t0) / 60:.0f} dk")
