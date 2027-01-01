"""Softmax yerine yarış: attention payları olasılıkla değil, nöronların ateşlemesiyle belirlenir. Eğitim yok.
Ağırlıklar ve diğer her şey orijinaldir; her deney yalnızca adındaki parçayı değiştirir, böylece kaybın kaynağı ayrılır.
  D_j = öndeki kelimenin puanı - j'nin puanı (geride kalma)
  tek      : yalnızca en güçlü kelime V gönderir
  ilk:k    : en güçlü k kelime, payları softmax gibi
  esit:k   : en güçlü k kelime, payları eşit
  siklik:w : pay = ateşleme sıklığı ~ max(0, w - D)   (eşiği aşan yükle doğru orantılı sayaç)
  zaman:r  : r adımda bir pay yarıya iner: pay ~ 2^-yuvarla(D r / ln2) / r   (önce ateşleyen çok, geç ateşleyen az)
  zaman2:r : aynısı, toplam pay da ikinin katına yuvarlanır (bölme yok, yalnızca kaydırma)
  vduz     : Q ve K yok, önceki bütün kelimeler eşit
  norm...  : RMSNorm'da büyüklüğe bölme yok (ham) veya rastgele tokenlardan ölçülmüş sabit bir sayıya bölme var (sabit)"""
import argparse, json, math, time, torch
import torch.nn.functional as F
from bilge_yol import wiki, parcala
from hibrit_snn import Hibrit
from soru import sinav, yeni_sorular
torch.set_grad_enabled(False)

class Yaris(Hibrit):
    kural = "softmax"; pencere = 12.0; norm = {}; sabit = None; olc = None
    def tur(self, ad): return "son" if ad == "model.norm" else "qk" if ad.endswith(("q_norm", "k_norm")) else "giris"
    def rms(self, ad, x):
        if self.olc is not None and x.shape[0] > 1: self.olc.setdefault(ad, []).append(x[1:].float().pow(2).mean(-1).sqrt().flatten())
        k = self.norm.get(self.tur(ad))
        if k is None: return super().rms(ad, x)
        y = x.float() / (self.sabit[ad] if k == "sabit" else 1.0); y = y.to(x.dtype) * self.w[ad + ".weight"]
        if ad != "model.norm": y[0] = super().rms(ad, x[:1])[0]                 # başlangıç tokenı dünkü gibi tam hesaplanır
        return y
    def birlestir(self, l, A, v):
        a, *b = self.kural.split(":"); b = float(b[0]) if b else 0
        if a == "softmax": return A @ v
        gor = A > 0; lg = A.clamp(min=1e-30).log(); D = lg.amax(-1, keepdim=True) - lg
        if a == "tek": P = F.one_hot(A.argmax(-1), A.shape[-1]).to(A.dtype)
        elif a in ("ilk", "esit"):
            k = min(int(b), A.shape[-1]); m = torch.zeros_like(A).scatter_(-1, A.topk(k, -1).indices, 1.0) * gor; P = m * A if a == "ilk" else m
        elif a == "siklik": P = (b - D).clamp(min=0) * gor
        elif a in ("zaman", "zaman2"): P = 2.0 ** -((D * b / math.log(2)).round() / b) * gor * (D < self.pencere)
        elif a == "vduz": P = torch.ones_like(A).tril() * (gor if self.blok is not None else 1.0)
        t = P.sum(-1, keepdim=True).clamp(min=1e-9)
        if a == "zaman2": t = 2.0 ** (t.log2() * b).round().div(b)
        self.say.append(float((P > 0).float().sum(-1).mean())); return (P / t) @ v
    say = []

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--veri", default="."); ap.add_argument("--parca", type=int, default=8); ap.add_argument("--is_parcacigi", type=int, default=4); ap.add_argument("--soru_adim", type=int, default=1); a = ap.parse_args(); torch.set_num_threads(a.is_parcacigi)
    m = Yaris(a.model); T = parcala(m, wiki("wikimedia/wikipedia", "20231101.tr", "train", 200000, 248, a.veri), 256, a.parca); S = yeni_sorular()[::a.soru_adim]
    g = torch.Generator().manual_seed(5); ust = min(m.c["vocab_size"], m.tok.get_vocab_size()); m.olc = {}
    for i in range(4): m.kos(torch.cat([torch.tensor([m.c["bos_token_id"]]), torch.randint(0, ust, (255,), generator=g)]))
    m.sabit = {k: torch.cat([z.cpu() for z in v]).median().item() for k, v in m.olc.items()}; m.olc = None
    def metin():
        k, z = [], []
        for p in T: y = m.kos(p); k.append(F.cross_entropy(y[:-1], p[1:].to(y.device)).item()); z.append(y.argmax(-1).cpu())
        return k, z
    k0, z0 = metin(); s0 = sinav(m, S=S); bil = [i for i, x in enumerate(s0) if x[2]]; R = {}
    print(f"orijinal perplexity {math.exp(sum(k0) / len(k0)):.2f}, serbest bilinen {len(bil)}/{len(S)}", flush=True)
    D = [("tek", {})] + [(f"ilk:{k}", {}) for k in (2, 4, 8, 16, 32)] + [("esit:4", {})] + [(f"siklik:{w}", {}) for w in (2, 3, 5, 8)] + [(f"zaman:{r}", {}) for r in (1, 2, 4)] + [("zaman2:1", {}), ("zaman2:2", {}), ("zaman2:4", {}), ("vduz", {})]
    D += [("softmax", {"son": "ham"}), ("softmax", {"qk": "sabit"}), ("softmax", {"giris": "sabit"}), ("softmax", {"giris": "ham"}), ("softmax", {"giris": "sabit", "qk": "sabit", "son": "ham"}), ("tek", {"giris": "sabit", "qk": "sabit", "son": "ham"})]
    for kural, norm in D:
        m.kural, m.norm, m.say, t = kural, norm, [], time.time(); k, z = metin(); f = torch.tensor(k) - torch.tensor(k0); n = sum(m.say) / max(1, len(m.say)); u = sum((x == y).float().mean().item() for x, y in zip(z, z0)) / len(z)
        s = sinav(m, S=S, hangi=[i in set(bil) for i in range(len(S))]); kor = sum(s[i][2] for i in bil) / len(bil); ad = kural + "".join(f" norm-{x}={y}" for x, y in norm.items())
        R[ad] = dict(kayip=100 * (math.exp(min(20, f.mean())) - 1), hata=200 * f.std().item() / len(f) ** 0.5, uyum=100 * u, koruma=100 * kor, kelime=n)
        print(f"{ad:52s} | kayıp %{R[ad]['kayip']:9.1f} (±{R[ad]['hata']:.1f}) | aynı token %{100 * u:3.0f} | bilinen cevap %{100 * kor:5.1f} | V gönderen {n:5.1f} | {time.time() - t:.0f}s", flush=True)
    json.dump(R, open("yaris.json", "w"), indent=1); print("BİTTİ")
