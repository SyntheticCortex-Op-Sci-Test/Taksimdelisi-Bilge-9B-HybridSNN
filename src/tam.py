"""Klasik kalan parçaların SNN'e uygun karşılıkları, birer birer ve birlikte (2_GUN.md). Eğitim ve metin yok; ağırlıklar orijinal, dünkü darbeler henüz yok.
  dikkat   softmax | zaman:r | zaman2:r (yaris.py);  /5 = 5 puandan fazla geride kalan kelime susar
  silu     yaris:r   kapı, yükü sıfır olan sessiz rakiple yarışır: geride kalanın payı 2^-(adım/r); pay = kendi / (kendi + rakip)
           yaris2:r  aynısı, bölme yok: toplam 2'nin katına yuvarlanır;   relu = karşılaştırma için
  norm     toplam    büyüklük yerine toplam etkinlik (ortalama |x| * sabit): bütün nöronları dinleyen tek bastırıcı nöron, kare ve kök yok
           toplam2:r aynısı, 2'nin katına yuvarlanır: bölme yerine kaydırma, yani kendini ayarlayan eşik
           enerji:r  sum x^2, nöronun kendi darbeleriyle kendi yükünü okumasından gelir (Q·K ile aynı yol, yalnızca toplama); enerji nöronunun
                     ilk ateşleme zamanı log2'yi verir, bölme r'de bir adımlık kaydırma olur
           tepe      a * en büyük |x| (ilk ateşleyen) + b * ortalama |x|;  a ve b rastgele tokenlardan
           sabit     rastgele tokenlardan ölçülmüş sabit sayı (Q ve K'da her attention başlığına ayrı)"""
import argparse, json, math, time, torch
import torch.nn.functional as F
import hibrit_snn
from bilge_yol import wiki, parcala
from yaris import Yaris
from soru import sinav, yeni_sorular
torch.set_grad_enabled(False); L2 = math.log(2)

class Tam(Yaris):
    silu = "silu"; yer = {}
    def kapi_(self, g):
        a, *r = self.silu.split(":")
        if a == "silu": return F.silu(g)
        if a == "relu": return F.relu(g)
        r = float(r[0]); s = 2.0 ** -((g.abs() * r / L2).round() / r); t = 1 + s
        if a == "yaris2": t = 2.0 ** ((t.log2() * r).round() / r)
        return g * torch.where(g >= 0, 1 / t, s / t)
    def rms(self, ad, x):
        if self.olc is not None and x.shape[0] > 1:
            y = x[1:].float(); b = y.pow(2).mean(-1).sqrt(); self.olc.setdefault(ad, []).append((b.cpu(), (b / y.abs().mean(-1)).cpu(), (y.abs().amax(-1) / b).cpu()))
        k = self.yer.get(self.tur(ad))
        if k is None: return Yaris.__mro__[1].rms(self, ad, x)
        a, *r = k.split(":"); y = x.float()
        if a == "sabit": b = self.sabit[ad][0].to(x.device)[None, ..., None]
        elif a == "enerji": r = float(r[0]); b = 2.0 ** ((y.pow(2).mean(-1, keepdim=True).clamp(min=1e-18).log2() / 2 * r).round() / r)
        elif a == "tepe": u, v = self.uyum[ad]; g = lambda s: s.to(x.device)[None, ..., None]; b = g(u) * y.abs().amax(-1, keepdim=True) + g(v) * y.abs().mean(-1, keepdim=True)
        else:
            b = y.abs().mean(-1, keepdim=True) * self.sabit[ad][1].to(x.device)[None, ..., None]
            if a == "toplam2": r = float(r[0]); b = 2.0 ** ((b.clamp(min=1e-9).log2() * r).round() / r)
        z = (y / b.clamp(min=1e-6)).to(x.dtype) * self.w[ad + ".weight"]
        if ad != "model.norm" and self.bas: z[0] = Yaris.__mro__[1].rms(self, ad, x[:1])[0]
        return z
    bas = True
    def kalibre_norm(self):
        g = torch.Generator().manual_seed(5); ust = min(self.c["vocab_size"], self.tok.get_vocab_size()); self.olc = {}
        for i in range(6): self.kos(torch.cat([torch.tensor([self.c["bos_token_id"]]), torch.randint(0, ust, (255,), generator=g)]), tek=i % 2 == 0)
        self.sabit = {k: tuple(torch.cat([z[j] for z in v]).median(0).values for j in (0, 1)) for k, v in self.olc.items()}; self.uyum = {}
        for k, v in self.olc.items():                                            # a max/rms + b ort/rms = 1, en küçük kareler
            m_, o = torch.cat([z[2] for z in v]), 1 / torch.cat([z[1] for z in v]); mm, oo, mo, sm, so = (m_ * m_).mean(0), (o * o).mean(0), (m_ * o).mean(0), m_.mean(0), o.mean(0); d = (mm * oo - mo * mo).clamp(min=1e-9); self.uyum[k] = ((sm * oo - so * mo) / d, (so * mm - sm * mo) / d)
        self.olc = None
    def ayar(self, s):
        """dikkat=zaman:1/5,silu=yaris:1,giris=toplam2:2,qk=toplam,son=toplam,bas=0"""
        d = dict(x.split("=") for x in s.split(",") if x); k, *p = d.get("dikkat", "softmax").split("/"); self.kural, self.pencere = k, float(p[0]) if p else 12.0; self.silu = d.get("silu", "silu"); self.yer = {x: d[x] for x in ("giris", "qk", "son") if x in d}; self.bas = d.get("bas", "1") == "1"; self.say = []

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--veri", default="."); ap.add_argument("--parca", type=int, default=6); ap.add_argument("--is_parcacigi", type=int, default=4); ap.add_argument("--soru_adim", type=int, default=3); ap.add_argument("--cikti", default="tam.json"); ap.add_argument("--deney", nargs="+", required=True); a = ap.parse_args(); torch.set_num_threads(a.is_parcacigi)
    m = Tam(a.model); hibrit_snn.F = type("F_", (), {"silu": staticmethod(lambda g: m.kapi_(g)), "normalize": staticmethod(F.normalize), "linear": staticmethod(F.linear)}); m.kalibre_norm(); T = parcala(m, wiki("wikimedia/wikipedia", "20231101.tr", "train", 200000, 248, a.veri), 256, a.parca); S = yeni_sorular()[::a.soru_adim]
    def metin():
        k, z = [], []
        for p in T: y = m.kos(p); k.append(F.cross_entropy(y[:-1], p[1:].to(y.device)).item()); z.append(y.argmax(-1).cpu())
        return k, z
    m.ayar(""); k0, z0 = metin(); bil = [x[2] for x in sinav(m, S=S)]; R = {}; print(f"orijinal perplexity {math.exp(sum(k0) / len(k0)):.2f}, serbest bilinen {sum(bil)}/{len(S)}", flush=True)
    for ad in a.deney:
        m.ayar(ad); t = time.time(); k, z = metin(); f = torch.tensor(k) - torch.tensor(k0); n = sum(m.say) / max(1, len(m.say)); u = sum((x == y).float().mean().item() for x, y in zip(z, z0)) / len(z); s = sinav(m, S=S, hangi=bil); kor = sum(x[2] for x, b in zip(s, bil) if b) / sum(bil)
        R[ad] = dict(kayip=100 * (math.exp(min(20, f.mean())) - 1), hata=200 * f.std().item() / len(f) ** 0.5, uyum=100 * u, koruma=100 * kor, kelime=n); print(f"{ad:62s} | kayıp %{R[ad]['kayip']:8.1f} (±{R[ad]['hata']:.1f}) | aynı token %{100 * u:3.0f} | bilinen cevap %{100 * kor:5.1f} | V {n:5.1f} | {time.time() - t:.0f}s", flush=True)
    json.dump(R, open(a.cikti, "w"), indent=1); print("BİTTİ")
