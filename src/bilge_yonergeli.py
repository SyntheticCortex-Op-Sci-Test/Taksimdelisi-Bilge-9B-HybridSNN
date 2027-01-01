"""Bilge-9B'de dalga motoru sınavı. Ayar küçük modelde seçildi, burada değiştirilmez. Her aşama bitince sonuc.json'a yazılır."""
import json, math, os, sys, time, urllib.request, torch
import bilge_dalga as bd
from sorular_ import sorular, yeni_sorular
YOL, KL, HIZLI = sys.argv[1], sys.argv[2], len(sys.argv) > 3; F = dict(P=4096, R=128, r=256, rq=512, rs=256, p1=4, p2=128, rk=32, pencere=8.0, ince=0.03); AD = {"1. gün hibrit": "hibrit", "dalga + uzak nöron kuralı": {**F, "pen": 0.5}, "dalga": F}; KISA = tuple(AD); t0 = time.time(); R = {"ayar": AD}
def yaz(): json.dump(R, open("sonuc.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
def sure(): return f"{(time.time() - t0) / 60:.1f} dk"
def metin():
    y = KL + "/wiki_tr.txt"
    if not os.path.exists(y):
        t = []
        for o in range(200000, 200250, 50):
            for d in range(8):
                try: r = json.load(urllib.request.urlopen(f"https://datasets-server.huggingface.co/rows?dataset=wikimedia%2Fwikipedia&config=20231101.tr&split=train&offset={o}&length=50", timeout=60)); break
                except Exception: time.sleep(5 * (d + 1))
            t += [x["row"]["text"][:1500] for x in r["rows"]]
        open(y, "w", encoding="utf-8").write("\n\n".join(t))
    return open(y, encoding="utf-8").read()
m = bd.BilgeDalga(YOL); print(f"model hazır: {m.L} katman, {m.H} boyut, {m.M} nöron, {m.tip} | {sure()}", flush=True)
if torch.cuda.is_available(): print("ekran kartı belleği (GB):", [round(torch.cuda.memory_allocated(i) / 1e9, 1) for i in range(torch.cuda.device_count())])
ids = m.kodla(metin()); kisa = [ids[i * 256:(i + 1) * 256] for i in range(3 if HIZLI else 24)]; uz = 512 if HIZLI else 2048; uzun = [ids[24 * 256 + i * uz:24 * 256 + (i + 1) * uz] for i in range(1 if HIZLI else 6)]; uzun = [p for p in uzun if len(p) == uz]; SY, SE = yeni_sorular(), sorular()
if HIZLI: SY, SE = SY[::6], SE[::6]
ist = ["Türkiye'nin başkenti", "Bugün hava çok güzel, bu yüzden", "Kanuni Sultan Süleyman", "The capital of Turkey is"]
def ozet(k, k0): f = torch.tensor(k) - torch.tensor(k0); return dict(kayip=100 * (math.exp(f.mean()) - 1), hata=200 * f.std().item() / len(f) ** .5 if len(f) > 1 else 0, en_kotu=100 * (math.exp(f.max()) - 1))
# TurkishMMLU: 900 soru, 5 örnekli; dersin örnekleri bir kez okunur ve bellekte tutulur
if not HIZLI:
    from tmmlu_ import DERS, indir, yaz as soru_yaz
    ham = indir("All", "test", KL); D = {d.replace("_", " "): indir(d, "dev", KL)[:5] for d in DERS}; harf = [m.kodla(" " + h)[0] for h in "ABCDE"]; Y = "Aşağıdaki çoktan seçmeli soruların doğru cevabını ver.\n\n"; R["tmmlu"] = {}; say = {}; S = []
    for i, r in enumerate(ham):
        say[r["subject"]] = say.get(r["subject"], 0) + 1
        if say[r["subject"]] <= 100: S.append((i, r))
    for ad, yon in (("düz 8 bit", Y), ("dalga + uzak nöron kuralı", Y), ("1. gün hibrit", Y), ("dalga", Y)):
        if time.time() - t0 > 5 * 3600: print("süre sınırı, atlandı:", ad); continue
        duz = ad not in AD or ("hibrit" if AD[ad] == "hibrit" else False); C = {}; t = time.time()
        if duz is False: m.kur(AD[ad])
        ad = ad + (" (yönergeli)" if yon else "")
        for d in dict.fromkeys(r["subject"] for _, r in S):
            KV = [None] * m.L; m.ileri(torch.tensor(m.kodla(yon + "".join(soru_yaz(r, True) for r in D[d]))), KV=KV, duz=duz, son=[0], yaz=True); sira, no = [], []
            def kos():
                for i, z in zip(no, m.parcali(sira, KV, duz)): C[i] = [round(float(z[h]), 4) for h in harf]
            for i, r in S:
                if r["subject"] != d: continue
                p = m.kodla(soru_yaz(r, False))
                if sira and sum(map(len, sira)) + len(p) > 700: kos(); sira, no = [], []
                sira.append(p); no.append(i)
            kos()
        R["tmmlu"][ad] = C; dg = {i: r["answer"] for i, r in S}; print(f"TurkishMMLU, {ad}: {sum(max(range(5), key=C[i].__getitem__) == dg[i] for i in C)}/{len(C)} doğru | {(time.time() - t) / 60:.0f} dk, toplam {sure()}", flush=True); yaz()
print("BİTTİ", sure())
