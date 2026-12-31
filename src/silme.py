"""Permanent neuron deletion: really reduces the number of parameters. No training, no text (only random tokens from the vocabulary).
  sıfır   : drop the neuron and put nothing in its place
  dinlenme: the total effect of the dropped neurons is predicted from 64 coordinates of the input (a few extra parameters)
  katlama : the work of a dropped neuron is added to the output weights of the remaining neurons it fires with (no extra parameters)
The choice uses a scale shared across layers by layer energy; sensitive layers lose fewer neurons by themselves."""
import argparse, json, math, os, time, torch
import torch.nn.functional as F
import hibrit_snn
from zaman import Zaman

class Silme(Zaman):
    def gram(self, adet, yol):
        """G = mean y yᵀ (neuron outputs), C = its relation to the input coordinates; adet * 255 random tokens."""
        if os.path.exists(yol): self.gr = torch.load(yol, weights_only=True); return
        g0, ust = torch.Generator().manual_seed(11), min(self.c["vocab_size"], self.tok.get_vocab_size()); self.gr = {}; n = adet * 255
        def kapi(l, x, g, u, y):
            z = y[1:].float(); c = torch.cat([x[1:].float() @ self.E[l][0][:, :64] - self.E[l][1][:64], torch.ones(len(z), 1)], 1)
            for k, v in (("G", z.T @ z / n), ("C", c.T @ c / n), ("Y", c.T @ z / n)): self.gr[k, l] = self.gr[k, l] + v if (k, l) in self.gr else v
            return y
        for i in range(adet): self.kos(torch.cat([torch.tensor([self.c["bos_token_id"]]), torch.randint(0, ust, (255,), generator=g0)]), kapi=kapi, tek=i % 2 == 0, son=[0])
        torch.save(self.gr, yol)
    def sec(self, oran, katla, rid=0.03):
        """The share `oran` of neurons that does the least harm on the shared scale. katla: harm is the error left after the remaining neurons have compensated."""
        z = []
        for l in range(self.L):
            G, d2 = self.gr["G", l], self.dn[l].pow(2)
            if katla: s = G.diagonal().clamp(min=1e-20).sqrt(); K = G / s[:, None] / s; K.diagonal().add_(rid); h = s.pow(2) / torch.linalg.inv(K).diagonal()
            else: h = G.diagonal()
            z.append(h * d2 / self.enerji[l])
        e = torch.cat(z).sort().values[int(oran * self.L * self.M)]; return [q >= e for q in z]
    def telafi(self, kal, tur, rid=0.03):
        T = []
        for l in range(self.L):
            k, D = kal[l], self.w[f"model.layers.{l}.mlp.down_proj.weight"].float(); G = self.gr["G", l]
            if tur == "katlama" and (~k).any():
                s = G.diagonal().clamp(min=1e-20).sqrt(); K = (G / s[:, None] / s)[k][:, k]; K.diagonal().add_(rid)
                T.append((torch.linalg.solve(K, (G / s[:, None] / s)[k][:, ~k]) * s[~k] / s[k][:, None]) @ D[:, ~k].T)
            elif tur == "dinlenme" and (~k).any():
                C = self.gr["C", l].clone(); r = 0.1 * C.diagonal()[:-1].mean(); C.diagonal()[:-1].add_(r); T.append(torch.linalg.solve(C, self.gr["Y", l][:, ~k] @ D[:, ~k].T))
            else: T.append(None)
        return T
    def silinmis(self, kal, T, tur, sonra=None):
        def kapi(l, x, g, u, y):
            z = y * kal[l]
            if sonra is not None: z = sonra(l, x, g, u, z)
            if T[l] is not None:
                e = z.float()[:, kal[l]] @ T[l] if tur == "katlama" else torch.cat([x.float() @ self.E[l][0][:, :64] - self.E[l][1][:64], torch.ones(len(x), 1)], 1) @ T[l]
                e[0] = 0; self.ek[l] = self.ek.get(l, 0) + e
            z[0] = y[0]; return z
        return kapi

if __name__ == "__main__":
    from bilge_yol import wiki, parcala
    from soru import sinav, yeni_sorular
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--veri", default="."); ap.add_argument("--hazirlik", required=True); ap.add_argument("--is_parcacigi", type=int, default=6)
    ap.add_argument("--test", type=int, default=8); ap.add_argument("--bas", type=int, default=24); ap.add_argument("--adet", type=int, default=32); ap.add_argument("--soru", action="store_true")
    ap.add_argument("--deney", nargs="+", default=["0.1:sıfır", "0.1:dinlenme", "0.1:katlama"]); a = ap.parse_args(); torch.set_num_threads(a.is_parcacigi); t = time.time(); m = Silme(a.model)
    test = parcala(m, wiki("wikimedia/wikipedia", "20231101.tr", "train", 200000, max(100, (a.bas + a.test) * 8), a.veri), 256, a.bas + a.test)[a.bas:]
    import hashlib; on = json.load(open(a.hazirlik + ".orijinal_metin.json")); on = [on[hashlib.md5(p.numpy().tobytes()).hexdigest()] for p in test]; Y = json.load(open(a.hazirlik + ".orijinal_yeni.json", encoding="utf-8")); YS = yeni_sorular()
    m.hazir(a.hazirlik, ["e0.8"]); m.vadim = None; m.gram(a.adet, a.hazirlik + f".gram{a.adet}.pt"); print(f"hazırlık {time.time() - t:.0f}s, {a.adet * 255} rastgele token", flush=True)
    P = sum(v.numel() for v in m.w.values()); H = m.c["hidden_size"]
    for d in a.deney:
        o, tur = d.split(":"); t = time.time(); kal = m.sec(float(o), tur == "katlama"); T = m.telafi(kal, tur); kp = m.silinmis(kal, T, tur); f = []; u = 0
        for p, (r, k) in zip(test, on): z = m.kos(p, kapi=kp); f.append(F.cross_entropy(z[1:-1], p[2:]).item() - sum(k) / len(k)); u += (z[1:].argmax(-1) == torch.tensor(r)[1:]).float().mean().item() / len(test)
        f = torch.tensor(f); s = ""
        if a.soru: z = sinav(m, kp, [x[1] or x[2] for x in Y], YS); s = " | yeni set koruma " + " / ".join(f"%{100 * sum(x[j] and y[j] for x, y in zip(Y, z)) / sum(x[j] for x in Y):.1f}" for j in (1, 2))
        at = sum(int((~k).sum()) for k in kal); ek = m.L * 65 * H if tur == "dinlenme" else 0
        print(f"{d:14s} | kayıp %{100 * (math.exp(f.mean()) - 1):5.1f} (±{200 * f.std().item() / math.sqrt(len(f)):.1f}) uyum %{100 * u:.0f}{s} | silinen nöron {at}, parametre {(at * 3 * H - ek) / P * 100:.1f}% az | {time.time() - t:.0f}s\n   katmanlarda silinen %: " + " ".join(f"{100 * (~k).float().mean():.0f}" for k in kal), flush=True)
