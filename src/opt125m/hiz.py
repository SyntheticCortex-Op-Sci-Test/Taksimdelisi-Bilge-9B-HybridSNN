"""If the path that was found is really built as a separate small network, what happens to speed / operations / memory?
The weights of unselected neurons are not copied. Attention is the same in every version."""
import statistics, time
from cekirdek import *
from deney import PROMPTLAR

torch.set_num_threads(4)
ATT = 4 * BOYUT * BOYUT * KATMAN          # attention matrix multiplications per token (Q,K,V,output)
SON = 50272 * BOYUT                       # output layer, last token only


class Yol:
    """Only the fc1 rows, fc2 columns and thresholds of the neurons in the mask."""
    def __init__(self, m, maske):
        self.m, self.k = m, []
        for l in range(KATMAN):
            i, p = maske[l].nonzero()[:, 0], f"layers.{l}."
            self.k.append((m.w[p + "fc1.weight"][i].clone(), m.w[p + "fc1.bias"][i].clone(),
                           m.w[p + "fc2.weight"][:, i].contiguous().clone(), m.w[p + "fc2.bias"], m.esik[f"{l}.a"][:, i].clone()))

    def calistir(self, ids, T=0, ist=None):
        """T=0: normal ReLU, T>0: spiking neuron."""
        m, n = self.m, len(ids)
        h = m.w["embed_tokens.weight"][ids] + m.w["embed_positions.weight"][torch.arange(n) + 2]
        for l, (W1, b1, W2, b2, e) in enumerate(self.k):
            p = f"layers.{l}."
            x = m.norm(p + "self_attn_layer_norm", h)
            h = h + m.lin(p + "self_attn.out_proj", m.attention(*(m.lin(p + f"self_attn.{c}_proj", x) for c in "qkv")))
            I = F.linear(m.norm(p + "final_layer_norm", h), W1, b1)
            if T:
                es = torch.cat([e[:1], e[1:].expand(n - 1, -1)])
                say = darbe_isaretsiz(lambda t: I, T, es)
                a = say * es / T
            else:
                a = F.relu(I)
            if ist is not None: ist[0] += (say.sum() if T else (a > 0).sum()).item()
            h = h + F.linear(a, W2, b2)
        return m.norm("final_layer_norm", h[-1:]) @ m.w["embed_tokens.weight"].T


def main():
    m = hazir_model()
    P = [m.kodla(p) for p in PROMPTLAR]
    ref = [m.calistir(p, son=True)[0].argmax() for p in P]
    onem = [m.devre(p)[0] for p in P]
    tok = sum(map(len, P))
    print(f"{len(P)} prompt, ortalama {tok / len(P):.1f} token, tek ileri geçiş")
    print(f"{'nöron':>6s} {'tür':>12s} | ms (ortanca) | tutan | MLP çarpma/token | darbe toplaması/token | potansiyel günc./token | MLP MB")
    for k in (KATMAN * MLP, 5000, 2000):
        yol = [Yol(m, maske_yap(o, k)) for o in onem] if k < KATMAN * MLP else [Yol(m, maske_yap(onem[0], k))] * len(P)
        # check: the physically reduced network must give the same output as the masked one
        fark = max((y.calistir(p, 32) - m.calistir(p, mod="mlp", T=32, son=True, maske=maske_yap(o, k))).abs().max().item()
                   for y, p, o in list(zip(yol, P, onem))[:4])
        for T in (0, 8, 32):
            ist = [0]
            tut = sum(int(y.calistir(p, T, ist)[0].argmax() == r) for y, p, r in zip(yol, P, ref))
            sure = []
            for _ in range(8):
                for y, p in zip(yol, P):
                    t = time.perf_counter(); y.calistir(p, T); sure.append(1000 * (time.perf_counter() - t))
            olay = ist[0] / tok * BOYUT
            carp = k * BOYUT * (1 if T else 2)
            print(f"{k:6d} {'SNN T=%d' % T if T else 'transformer':>12s} | {statistics.median(sure):12.1f} | {tut:2d}/16 | {carp / 1e6:16.2f}M | "
                  f"{olay / 1e6 if T else 0:20.2f}M | {k * T / 1e6:21.2f}M | {k * (2 * BOYUT) * 4 / 1e6:6.0f}", flush=True)
            if not T: print(f"       (sıfırları atlarsa fc2 çarpması {olay / 1e6:.2f}M; küçük ağ - maskeli ağ en büyük fark {fark:.1e})")
    print(f"Her sürümde sabit kalan: attention {ATT / 1e6:.1f}M çarpma/token, çıkış katmanı {SON / 1e6:.1f}M çarpma/tahmin")
    p = P[0]; t = time.perf_counter()
    for _ in range(5): m.calistir(p, son=True)
    t1 = time.perf_counter()
    for _ in range(5): m.devre(p)
    print(f"Yolu bulma maliyeti: {(time.perf_counter() - t1) / 5 * 1000:.0f} ms (transformer ileri geçişi {(t1 - t) / 5 * 1000:.0f} ms)")


if __name__ == "__main__":
    main()
