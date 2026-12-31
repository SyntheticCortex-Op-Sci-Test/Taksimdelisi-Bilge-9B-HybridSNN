"""Prompt -> find neurons/connections in the transformer -> define them in the SNN -> output layer -> sentence.

python app.py "The capital of France is the city of" --noron 5000 --T 32 --mod mlp
"""
import argparse, sys
from cekirdek import *

sys.stdout.reconfigure(encoding="utf-8")
ap = argparse.ArgumentParser()
ap.add_argument("prompt", nargs="?", default="The capital of France is the city of")
ap.add_argument("--noron", type=int, default=5000, help="SNN'de tanımlanacak MLP nöronu sayısı")
ap.add_argument("--T", type=int, default=32, help="zaman adımı")
ap.add_argument("--mod", choices=["mlp", "tam"], default="mlp")
ap.add_argument("--uzunluk", type=int, default=15, help="üretilecek token")
a = ap.parse_args()

m = hazir_model()
ids = m.kodla(a.prompt)
goster = lambda z: ", ".join(f"{m.coz([i])!r} %{100 * p:.0f}" for p, i in zip(*z.softmax(-1).topk(3)))

print(f"\n1) TRANSFORMER   prompt: {a.prompt!r}")
print("   sonraki token:", goster(m.calistir(ids, son=True)[0]))

onem, akt, ln = m.devre(ids)
print(f"\n2) TESPİT   son tokenda ateşleyen MLP nöronu: {(akt[:, -1] > 0).sum()} / {KATMAN * MLP}")
_, kenar = m.baglantilar(onem, akt, ln)
print("   en etkili bağlantılar (katman.nöron -> katman.nöron, sinaps ağırlığı, taşınan sinyal):")
for etki, w, l1, i, l2, j in kenar[:10]:
    print(f"     {l1:2d}.{i:<4d} -> {l2:2d}.{j:<4d}  w={w:+.3f}  sinyal={etki:+.3f}")

maske = maske_yap(onem, a.noron)
print(f"\n3) SNN   mod={a.mod} T={a.T}, eğitim yok")
for ad, mk in ((f"yalnızca {a.noron} nöron", maske), ("bütün nöronlar", None)):
    ist = {}
    z = m.calistir(ids, mod=a.mod, T=a.T, maske=mk, son=True, ist=ist)[0]
    print(f"   {ad:22s} sonraki token: {goster(z)}")

print("\n4) ÇIKIŞ KATMANI -> CÜMLE")
print("   transformer          :", repr(m.coz(m.uret(ids, a.uzunluk))))
print("   SNN, bütün nöronlar  :", repr(m.coz(m.uret(ids, a.uzunluk, mod=a.mod, T=a.T))))
print(f"   SNN, {a.noron} nöron{'':<9s}:", repr(m.coz(m.uret(ids, a.uzunluk, mod=a.mod, T=a.T, maske=maske))))
