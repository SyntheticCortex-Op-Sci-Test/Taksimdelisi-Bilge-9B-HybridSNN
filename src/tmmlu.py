"""TurkishMMLU (900 questions, 9 subjects x 100, 5 options, 5 examples): original / 8-bit transformer / time-coded SNN on the same questions.
Choice: the highest scoring letter A-E after "Cevap:". Settings are fixed before the exam. Questions of the same subject run together as
pieces that share the examples and do not see each other."""
import argparse, json, math, os, time, urllib.request, torch
from dikkat import Dikkat
SON = "e0.8:0.003:0.001/0.0001:0:1:0:0.5"
DERS = ["Biology", "Chemistry", "Geography", "History", "Mathematics", "Philosophy", "Physics", "Religion_and_Ethics", "Turkish_Language_and_Literature"]
def indir(cfg, bolum, kl):
    yol = os.path.join(kl, f"tmmlu_{cfg}_{bolum}.json")
    if not os.path.exists(yol):
        s, i = [], 0
        while True:
            u = f"https://datasets-server.huggingface.co/rows?dataset=AYueksel/TurkishMMLU&config={cfg}&split={bolum}&offset={i}&length=100"
            for dene in range(8):
                try: d = json.load(urllib.request.urlopen(u, timeout=60)); break
                except Exception:
                    if dene == 7: raise
                    time.sleep(5 * (dene + 1))
            s += [r["row"] for r in d["rows"]]; i += 100
            if i >= d["num_rows_total"]: break
        json.dump(s, open(yol, "w", encoding="utf-8"), ensure_ascii=False)
    return json.load(open(yol, encoding="utf-8"))
def harfi(r): return r['answer'] if isinstance(r['answer'], str) else 'ABCDE'[r['answer']]      # a letter in the examples, an index in the exam
def yaz(r, cevap): return f"Soru: {r['question'].strip()}\n" + "".join(f"{h}) {c.strip()}\n" for h, c in zip("ABCDE", r["choices"])) + "Cevap:" + (f" {harfi(r)}\n\n" if cevap else "")
def sinav(m, S, D, kural, yer):
    harf = [m.kodla(" " + h)[0] for h in "ABCDE"]; assert len(set(harf)) == 5; C = {}
    for ders in dict.fromkeys(r["subject"] for _, r in S):
        bas = [m.c["bos_token_id"]] + m.kodla("Aşağıdaki çoktan seçmeli soruların doğru cevabını ver.\n\n" + "".join(yaz(r, True) for r in D[ders])); q = [(i, m.kodla(yaz(r, False))) for i, r in S if r["subject"] == ders]
        while q:
            ids, blok, son, k = list(bas), [-1] * len(bas), [], []
            while q and (not k or len(ids) + len(q[0][1]) <= len(bas) + yer): i, t = q.pop(0); ids += t; blok += [i] * len(t); son.append(len(ids) - 1); k.append(i)
            z = m.kos(torch.tensor(ids), kapi=kural, blok=torch.tensor(blok), son=son)[:, harf].cpu()
            for i, p in zip(k, z): C[i] = [round(float(x), 4) for x in p]
    return C
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--veri", default="."); ap.add_argument("--hazirlik", required=True); ap.add_argument("--is_parcacigi", type=int, default=6)
    ap.add_argument("--ders_basina", type=int, default=100); ap.add_argument("--yer", type=int, default=1600); ap.add_argument("--hangi", default="orijinal,int8,snn"); a = ap.parse_args(); torch.set_num_threads(a.is_parcacigi)
    ham = indir("All", "test", a.veri); say = {}; S = []
    for i, r in enumerate(ham):
        say[r["subject"]] = say.get(r["subject"], 0) + 1
        if say[r["subject"]] <= a.ders_basina: S.append((i, r))
    D = {}
    for d in DERS:
        D[d.replace("_", " ")] = indir(d, "dev", a.veri)[:5]
    assert set(say) <= set(D), (set(say), set(D)); m = Dikkat(a.model); dg = {i: r["answer"] for i, r in S}; R = {}; yol = os.path.join(a.veri, "tmmlu_cevap_" + os.path.basename(os.path.normpath(a.model)) + ".json")
    print(f"{len(S)} soru, 5 örnekli", flush=True); eski = json.load(open(yol))["puan"] if os.path.exists(yol) else {}      # an interrupted exam continues from the finished models
    eski = {k: {int(i): p for i, p in v.items()} for k, v in eski.items() if set(map(int, v)) == set(dg)}
    for ad in a.hangi.split(","):
        t = time.time(); kp = None
        if ad != "orijinal" and not hasattr(m, "xh"): m.hazir(a.hazirlik, ["e0.8"]); m.baglan(); va = m.vadim
        if ad == "int8": m.vadim, m.xa = None, None
        if ad.startswith("snn"): m.vadim = va; m.giris_darbeli((0.001, 0.0001)); kp = m.kural([-0.8] * m.L, 0.003, pen=0.5); m.ist = {}; m.kpencere, m.qk, m.erken, m.ince = (5.0, True, 3, 0.1) if ad == "snn_dikkat" else (None, False, 0, 0.05)
        R[ad] = C = eski[ad] if ad in eski else sinav(m, S, D, kp, a.yer); json.dump({"dogru": dg, "puan": R}, open(yol, "w")); sec = lambda C, i: max(range(5), key=C[i].__getitem__); n = len(S); d = sum(sec(C, i) == dg[i] for i, _ in S); s = f"{ad:11s} | doğru {d}/{n} = %{100 * d / n:.1f}"
        if "orijinal" in R and ad != "orijinal":
            O = R["orijinal"]; f = [(sec(C, i) == dg[i]) - (sec(O, i) == dg[i]) for i, _ in S]; o = sum(f) / n; h = 1.96 * math.sqrt(sum((x - o) ** 2 for x in f)) / n; od = [i for i, _ in S if sec(O, i) == dg[i]]
            s += f" | orijinale göre {100 * o:+.1f} puan (±{100 * h:.1f}) | aynı şıkkı seçme %{100 * sum(sec(C, i) == sec(O, i) for i, _ in S) / n:.1f} | orijinalin doğrularını koruma %{100 * sum(sec(C, i) == dg[i] for i in od) / max(1, len(od)):.1f}"
        dr = {}
        for i, r in S: dr.setdefault(r["subject"], []).append(sec(C, i) == dg[i])
        print(s + f" | {time.time() - t:.0f}s\n   " + ", ".join(f"{k} %{100 * sum(v) / len(v):.0f}" for k, v in dr.items()), flush=True)
