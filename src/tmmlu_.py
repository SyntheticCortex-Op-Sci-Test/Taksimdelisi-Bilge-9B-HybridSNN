"""TurkishMMLU (900 soru, 9 ders x 100, 5 seçenek, 5 örnekli): orijinal / 8 bit transformer / zaman kodlu SNN aynı sorularda.
Seçim: "Cevap:" sonrasında A-E harflerinden en yüksek puanlısı. Ayarlar sınavdan önce sabittir. Aynı dersin soruları, ortak örnekleri
paylaşan ve birbirini görmeyen parçalar hâlinde birlikte koşar."""
import argparse, json, math, os, time, urllib.request, torch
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
def harfi(r): return r['answer'] if isinstance(r['answer'], str) else 'ABCDE'[r['answer']]      # örneklerde harf, sınavda sıra numarası
def yaz(r, cevap): return f"Soru: {r['question'].strip()}\n" + "".join(f"{h}) {c.strip()}\n" for h, c in zip("ABCDE", r["choices"])) + "Cevap:" + (f" {harfi(r)}\n\n" if cevap else "")
