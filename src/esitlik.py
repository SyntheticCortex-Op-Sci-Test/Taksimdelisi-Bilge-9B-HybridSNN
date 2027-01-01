"""1. gün TurkishMMLU puanları 16 bite yuvarlanmıştı; eşit çıkan şıklara payını vererek (k eşit şık = 1/k) sayıları ve farkları yeniden hesaplar. Model çalıştırmaz.
python esitlik.py tmmlu_cevap_Bilge-9B-base.json"""
import json, math, sys
d = json.load(open(sys.argv[1], encoding="utf-8")); g, E = d["dogru"], {}
def fark(a, b): f = [x - y for x, y in zip(E[a], E[b])]; m = sum(f) / len(f); s = math.sqrt(sum((x - m) ** 2 for x in f) / (len(f) - 1) / len(f)); print(f"{a} - {b}: {sum(f):.1f} soru, {100 * m:.1f} puan [{100 * (m - 1.96 * s):.1f}, {100 * (m + 1.96 * s):.1f}]")
for k, C in d["puan"].items():
    E[k], esit = [], 0
    for i in g: m = max(C[i]); t = [j for j in range(5) if C[i][j] == m]; esit += len(t) > 1; E[k].append((g[i] in t) / len(t))
    print(f"{k}: öndeki harfle {sum(max(range(5), key=C[i].__getitem__) == g[i] for i in g)}, eşitlik paylaştırılınca {sum(E[k]):.0f} / {len(g)} (%{100 * sum(E[k]) / len(g):.1f}), eşit çıkan soru {esit}")
fark("int8", "orijinal"); fark("snn", "orijinal"); fark("snn_dikkat", "orijinal"); fark("snn_dikkat", "snn")
