"""Sınav metinleri: Türkçe Vikipedi, sabit satırlar."""
import json, os, time, urllib.request
def metin(KL):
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
