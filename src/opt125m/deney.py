"""Measurements. The parts are independent and can run at the same time:
   python deney.py donusum ann,kopya:8,kopya:32 | mlp | tam:8,tam:32
   python deney.py devre"""
import sys, time
from cekirdek import *

torch.set_num_threads(2)

PROMPTLAR = [
    "The capital of France is the city of", "The opposite of hot is", "Two plus two equals",
    "The sun rises in the", "Water is made of hydrogen and", "She opened the door and",
    "The president of the United States lives in the White", "My favorite color is",
    "The dog chased the cat up the", "He was born in New York", "I would like a cup of",
    "The largest planet in the solar system is", "Once upon a time there was a",
    "The doctor told the patient to", "In winter the weather is very", "Barcelona is a city in",
]


def donusum(secim):
    m = hazir_model()
    test = parcala(m.kodla(metin("test")), 512, 3, bas=10000)
    ref = [m.calistir(p) for p in test]
    for s in secim.split(","):
        mod, _, T = s.partition(":")
        for t in ([int(T)] if T else [1] if mod == "ann" else [8, 32, 128]):
            ist, kayip, uyum, kl, bas = {}, 0, 0, 0, time.time()
            for p, r in zip(test, ref):
                z = m.calistir(p, mod=mod, T=t, ist=ist)
                kayip += F.cross_entropy(z[:-1], p[1:]) / len(test)
                uyum += (z.argmax(-1) == r.argmax(-1)).float().mean() / len(test)
                kl += F.kl_div(z.log_softmax(-1), r.log_softmax(-1), log_target=True, reduction="batchmean") / len(test)
            n = sum(map(len, test)) * KATMAN * MLP
            ek = " ".join(f"{k}/noron={v / n:.3f}" for k, v in ist.items() if k != "giris_darbe")
            print(f"{mod:6s} T={t:<4d} ppl={kayip.exp():8.1f} uyum={uyum * 100:5.1f}% KL={kl:.3f} {ek} ({time.time() - bas:.0f}s)", flush=True)


def devre():
    m = hazir_model()
    P = [m.kodla(p) for p in PROMPTLAR]
    dogru = [m.calistir(p, son=True)[0].argmax() for p in P]
    onem = [m.devre(p)[0] for p in P]
    g = torch.Generator().manual_seed(0)
    tut = lambda maskeler: sum(int(m.calistir(p, mod="mlp", T=32, son=True, maske=k)[0].argmax() == d)
                               for p, d, k in zip(P, dogru, maskeler))
    print(f"SNN, bütün nöronlar: {tut([None] * len(P))}/{len(P)}")
    print("SNN'de yalnızca seçilen nöronlar tanımlı; transformer ile aynı sonraki token sayısı")
    print(f"{'nöron':>6s} {'%':>5s} | kendi devresi | başka promptun devresi | rastgele", flush=True)
    for k in (100, 500, 1000, 2000, 5000, 10000):
        kendi = [maske_yap(o, k) for o in onem]
        rast = [maske_yap(torch.rand(KATMAN, MLP, generator=g), k) for _ in P]
        print(f"{k:6d} {100 * k / (KATMAN * MLP):5.1f} | {tut(kendi):13d} | {tut(kendi[1:] + kendi[:1]):22d} | {tut(rast):8d}", flush=True)
    o = torch.stack([maske_yap(o, 500).flatten().float() for o in onem])
    ort = (o @ o.T)[~torch.eye(len(P), dtype=torch.bool)].mean() / 500
    print(f"İki farklı promptun 500'lük devreleri ortalama %{ort * 100:.0f} örtüşüyor")


if __name__ == "__main__":
    devre() if sys.argv[1] == "devre" else donusum(sys.argv[2])
