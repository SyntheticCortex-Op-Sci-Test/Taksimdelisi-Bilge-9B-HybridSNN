"""Her darbe adımının tek başına getirdiği hata ve işlem (tamsnn.py). Ölçü: 8 bit transformer'ın tahmininden sapma (KL). Ölçüm metni: modelin kendi yazdığı metin."""
import sys, time, torch
import tamsnn
from tamsnn import TamSNN, oku_ayar
from kelime import kendi_metni
torch.set_num_threads(4); C = sys.argv[1]; m = TamSNN(C + "/qwen3-0.6b"); P = [p[:200] for p in kendi_metni(m, C + "/kendi_metni06.pt")[4:4 + int(sys.argv[2])]]; m.kpencere = None; m.kur(C + "/hazirlik06_r64.pt"); va = m.vadim; m.vadim = None; r = [m.kos(p)[1:].log_softmax(-1) for p in P]; m.vadim = va; m.snn = True
TAM = "r=0,rq=0,rs=0,kare=0,p1=0,p2=0,pen=0,rk=0,kb=-1,esik=0,don=0,koor=0,bit=60,roa=1e-9,rom=1e-10,ro=3e-9,roc=1e-10,ince=1e-4,vk=1e-3"
for s in sys.argv[3:]:
    t = time.time(); m.say_ = {}; tamsnn.SAY[0] = True; m.ayarla(oku_ayar((TAM + "," + s[1:]) if s[0] == "+" else s)); kl = u = 0
    for p, q in zip(P, r): z = m.kos(p).log_softmax(-1); kl += float((q.exp() * (q - z)).sum(-1).mean()) / len(P); u += float((z.argmax(-1) == q.argmax(-1)).float().mean()) / len(P)
    o = m.dokum(); T = o["toplama"]; W = o["carpma_katman"]; print(f"{s:46s} sapma {kl:.4f} | aynı %{100 * u:3.0f} | toplama/çarpma {o['katman'] / W:.2f} (" + " ".join(f"{k} {v / W:.3f}" for k, v in T.items() if v / W >= .0005) + f") çıktı {o['cikti'] / o['carpma_cikti']:.2f} | {time.time() - t:.0f}s", flush=True)
