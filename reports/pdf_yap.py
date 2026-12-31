"""Turns the Turkish and English reports into PDFs. Usage: python pdf_yap.py [output folder]
Sources: RAPOR_TR.md and REPORT_EN.md. The charts are drawn from the numbers below."""
import html, json, os, re, subprocess, sys, tempfile
from markdown_it import MarkdownIt
BURA = os.path.dirname(os.path.abspath(__file__)); CIK = sys.argv[1] if len(sys.argv) > 1 else BURA
YAZAR = "Baran Akyol"; MAVI, GRI, ACIK, INK, SOLUK, EKSEN = "#2a78d6", "#c3c2b7", "#deddd6", "#1a1a18", "#5a5a55", "#b9b8ae"
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"

def yazi(x, y, t, b=12, k=0, r=INK, a="start"): return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{b}" font-weight="{600 if k else 400}" fill="{r}" text-anchor="{a}">{html.escape(str(t))}</text>'
def kutu(x, y, w, h, r, rx=3): return f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(w, 0):.1f}" height="{h:.1f}" rx="{rx}" fill="{r}"/>'
def cizgi(x1, y1, x2, y2, r=EKSEN, w=1.25, d=""): return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{r}" stroke-width="{w}"{f" stroke-dasharray={chr(34)}{d}{chr(34)}" if d else ""}/>'
def svg(h, p): return f'<svg viewBox="0 0 760 {h}" xmlns="http://www.w3.org/2000/svg" font-family="Segoe UI, Arial, sans-serif">{"".join(p)}</svg>'
RENK = [ACIK, GRI, MAVI, "#94baea"]

def cizimler(en):
    n = lambda v, b=1: f"{v:.{b}f}" if en else f"{v:.{b}f}".replace(".", ","); y = lambda v, b=0, i="": f"{i}{n(v, b)}%" if en else f"{i}%{n(v, b)}"; T = lambda tr, e: e if en else tr
    ad = [T("Orijinal Bilge", "Original Bilge"), T("8 bit transformer", "8-bit transformer"), "SNN", T("SNN + attention kuralı", "SNN + attention rule")]; F = {}
    # 1: compared with the original Bilge
    p = [yazi(24, 28, T("Orijinal Bilge ile SNN: 269 sorunun 268’i korundu, teorik enerji %92 azaldı", "Original Bilge versus the SNN: 268 of 269 answers kept, theoretical energy down 92%"), 15, 1)]
    P = [(T("Yeni sorular", "New questions"), T("orijinalin bildiği 269 sorudan", "of 269 the original answered"), [269, 268, 268, 268], str), (T("Eski sorular", "Old questions"), T("orijinalin bildiği 116 sorudan", "of 116 the original answered"), [116, 116, 113, 113], str),
         (T("Aynı token", "Same token"), T("orijinalle aynı seçim", "same choice as original"), [100, 92, 84, 84], y), ("Perplexity", T("düşük iyi", "lower is better"), [24.15, 24.05, 25.12, 25.07], lambda v: n(v, 2)),
         (T("Teorik enerji", "Theoretical energy"), T("orijinal = 100, düşük iyi", "original = 100, lower is better"), [100, 20, 8, 8], str), (T("Boyut", "Size"), T("GB, düşük iyi", "GB, lower is better"), [18, 10.8, 10.8, 10.8], lambda v: n(v, 0 if v == 18 else 1))]
    for i, (b, a, v, f) in enumerate(P):
        x, Y = 184 + i % 3 * 198, 98 + i // 3 * 176; p += [yazi(x, Y - 36, b, 12, 1), yazi(x, Y - 19, a, 11, 0, SOLUK)]
        for j, d in enumerate(v):
            w = d / max(v) * 130; p += [kutu(x, Y + j * 26, w, 16, RENK[j]), yazi(x + w + 6, Y + j * 26 + 12, f(d))]
            if i % 3 == 0: p.append(yazi(24, Y + j * 26 + 12, ad[j], 12, j == 2))
        p.append(cizgi(x, Y - 6, x, Y + 100))
    p += [yazi(24, 402, T("Enerjiyi 100’den 20’ye 8 bit, 20’den 8’e SNN indiriyor. Yalnızca ağırlık hesabıdır, bellek okuma hariç.", "8-bit weights take the energy from 100 to 20, the SNN from 20 to 8. Weight computation only, memory reads excluded."), 11, 0, SOLUK),
          yazi(24, 420, T("Boyut kazancı 8 bitten gelir. Enerji ve boyut hesaptır, diğerleri ölçüldü.", "The size gain comes from 8-bit weights. Energy and size are calculated, the rest is measured."), 11, 0, SOLUK)]; F["fig1"] = svg(432, p)
    # 2: open neurons
    p = [yazi(24, 28, T("Daha çok nöron kapatmak az enerji kazandırıyor, kaybı 9 katına çıkarıyor", "Closing more neurons saves little energy and raises the loss ninefold"), 15, 1), yazi(40, 62, T("Teorik enerji (düşük iyi)", "Theoretical energy (lower is better)"), 12, 1), yazi(420, 62, T("Perplexity artışı (düşük iyi)", "Rise in perplexity (lower is better)"), 12, 1),
         cizgi(40, 102, 340, 102, "#8a8a83", 1.25, "4 4"), yazi(340, 96, T("8 bit transformer = 1", "8-bit transformer = 1"), 11, 0, SOLUK, "end")]
    for i, (a, e, k, h) in enumerate([(81, .40, 4.0, 1.7), (60, .37, 11.2, 2.2), (38, .32, 36.9, 5.2)]):
        q = lambda v: v / 42.1 * 150; r = MAVI if i == 0 else GRI; xe, xp = 60 + i * 92, 440 + i * 92
        p += [kutu(xe, 252 - e * 150, 44, e * 150, r), yazi(xe + 22, 245 - e * 150, n(e, 2), a="middle"), kutu(xp, 252 - q(k), 44, q(k), r), cizgi(xp + 22, 252 - q(k + h), xp + 22, 252 - q(k - h), INK), yazi(xp + 22, 245 - q(k + h), y(k, 1, "+"), a="middle")] + [yazi(x + 22, 270, T(f"%{a} açık", f"{a}% open"), 12, i == 0, a="middle") for x in (xe, xp)]
    p += [cizgi(40, 252, 340, 252), cizgi(420, 252, 720, 252), yazi(24, 298, T("Mavi, seçilen ayardır. Dikey ince çizgi iki standart hatadır.", "Blue is the selected setting. The thin vertical line is two standard errors."), 11, 0, SOLUK)]; F["fig2"] = svg(310, p)
    # 3: shuffled timing
    p = [yazi(24, 28, T("Aynı darbelerin yalnızca zamanı karışınca model çöküyor", "Shuffling only the timing of the same spikes breaks the model"), 15, 1)]
    for i, (m, v) in enumerate([("Bilge-9B", (86, 9)), ("Qwen3-0.6B", (92, 0))]):
        for j, d in enumerate(v):
            Y = 60 + i * 72 + j * 26; p += [yazi(250, Y + 14, (T("darbeler zamanında", "spikes on time"), T("zamanı karışık", "timing shuffled"))[j], 12, 0, SOLUK if j else INK, "end"), kutu(260, Y, d * 4.2, 20, GRI if j else MAVI), yazi(267 + d * 4.2, Y + 14, y(d))] + ([yazi(24, Y + 14, m, 12, 1)] if j == 0 else [])
    p += [cizgi(260, 52, 260, 188), yazi(24, 210, T("Orijinal modelle aynı tokeni seçme oranı, 94 token. Darbelerin sayısı ve işareti iki satırda da aynıdır.", "Share of tokens identical to the original model, 94 tokens. Spike count and sign are the same in both rows."), 11, 0, SOLUK)]; F["fig3"] = svg(222, p)
    # 4: small model
    p = [yazi(24, 28, T("Küçük model: sınav puanı düşmedi, uzun metinde attention kuralı kaybı artırdı", "Small model: exam score did not drop; the attention rule raised the loss on long text"), 15, 1)]; ad4 = [T("Orijinal", "Original")] + ad[1:]; Y = lambda j: 108 + j * 42
    for x, b, a in [(184, T("TurkishMMLU doğru oranı", "TurkishMMLU accuracy"), T("900 soru, yüksek iyi", "900 questions, higher is better")), (382, T("Uzun metinde perplexity", "Long-text perplexity"), T("artış, 2.048 token, düşük iyi", "rise, 2,048 tokens, lower is better")), (580, T("Token başına süre", "Time per token"), T("ms, CPU, düşük iyi", "ms, CPU, lower is better"))]: p += [yazi(x, 64, b, 12, 1), yazi(x, 82, a, 11, 0, SOLUK)]
    p += [yazi(24, Y(j) + 13, a, 12, j == 2) for j, a in enumerate(ad4)]
    for j, d in enumerate([28.0, 28.1, 28.7]): p += [kutu(184, Y(j), d * 4, 18, RENK[j]), yazi(190 + d * 4, Y(j) + 13, y(d, 1))]
    p += [cizgi(264, 100, 264, 224, INK, 1.25, "4 3"), yazi(264, 242, T("rastgele cevap %20", "random answers 20%"), 11, 0, SOLUK, "middle"), yazi(388, 121, T("karşılaştırma noktası", "reference point"), 11, 0, SOLUK), yazi(586, 247, T("ölçülmedi", "not measured"), 11, 0, SOLUK)]
    for j, d, h in [(1, .5, .5), (2, 2.1, 1.3), (3, 5.5, 1.6)]: p += [kutu(382, Y(j), d * 15, 18, RENK[j]), cizgi(382 + (d - h) * 15, Y(j) + 9, 382 + (d + h) * 15, Y(j) + 9, INK), yazi(388 + (d + h) * 15, Y(j) + 13, y(d, 1, "+"))]
    for j, d in enumerate([113.0, 80.5, 84.8]): p += [kutu(580, Y(j), d, 18, RENK[j]), yazi(586 + d, Y(j) + 13, n(d))]
    p += [cizgi(184, 98, 184, 224), cizgi(382, 98, 382, 262), cizgi(580, 98, 580, 262), yazi(24, 296, T("İnce çizgi iki standart hatadır. Küçük model sınavda çoğunlukla tahmin yaptı; sınavda attention kuralı denenmedi.", "The thin line is two standard errors. The small model mostly guessed in the exam; the attention rule was not tried there."), 11, 0, SOLUK)]; F["fig4"] = svg(308, p)
    # 6: hard exam on Bilge
    p = [yazi(24, 28, T("Zor sınavda SNN orijinale çok yakın: 419’a karşı 409 doğru", "In the hard exam the SNN is very close to the original: 409 versus 419 correct"), 15, 1)]
    for x, b, a in [(184, T("TurkishMMLU, doğru cevap", "TurkishMMLU, correct answers"), T("900 zor soru, yüksek iyi", "900 hard questions, higher is better")), (524, T("Uzun metinde perplexity", "Long-text perplexity"), T("değişim, 2.048 token, düşük iyi", "change, 2,048 tokens, lower is better"))]: p += [yazi(x, 64, b, 12, 1), yazi(x, 82, a, 11, 0, SOLUK)]
    p += [yazi(24, Y(j) + 13, a, 12, j == 2) for j, a in enumerate(ad)]
    for j, v in enumerate([419, 406, 409, 391]): p += [kutu(184, Y(j), v * .48, 18, RENK[j]), yazi(190 + v * .48, Y(j) + 13, f"{v} ({y(v / 9, 1)})")]
    p += [cizgi(184 + 180 * .48, 100, 184 + 180 * .48, 266, INK, 1.25, "4 3"), yazi(184 + 180 * .48, 282, T("rastgele cevap %20", "random answers 20%"), 11, 0, SOLUK, "middle"), yazi(530, 121, T("karşılaştırma noktası", "reference point"), 11, 0, SOLUK)]
    for j, v, h in [(1, -.5, 1.2), (2, 2.3, .6), (3, 3.5, 1.0)]: p += [kutu(524 + min(0, v) * 24, Y(j), abs(v) * 24, 18, RENK[j], 1), cizgi(524 + (v - h) * 24, Y(j) + 9, 524 + (v + h) * 24, Y(j) + 9, INK), yazi(530 + (v + h) * 24, Y(j) + 13, y(abs(v), 1, "−" if v < 0 else "+"))]
    p += [cizgi(184, 98, 184, 266), cizgi(524, 98, 524, 266), yazi(24, 306, T("Orijinal Bilge 481 soruyu yanlış yapıyor. SNN’in 491 yanlışının 426’sı (%87) orijinalin de yanlışı.", "The original Bilge gets 481 questions wrong. Of the SNN’s 491 mistakes, 426 (87%) are also mistakes of the original."), 11.5, 1), yazi(24, 324, T("İnce çizgi iki standart hatadır.", "The thin line is two standard errors."), 11, 0, SOLUK)]; F["fig6"] = svg(336, p)
    # 5: layer diagram
    ok = f'<defs><marker id="ok" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10z" fill="{EKSEN}"/></marker></defs>'; yol = lambda d: f'<path d="{d}" fill="none" stroke="{EKSEN}" stroke-width="1.25" marker-end="url(#ok)"/>'
    S = [[("RMSNorm", T("ölçek ayarı", "scaling"), "", 0), ("Q, K, V", T("ağırlıklar", "weights read"), T("darbeyle okunur", "by spikes"), 1), ("Q·K, softmax", T("hangi kelime", "which word"), T("ne kadar önemli", "matters how much"), 0), (T("V toplamı", "Sum of V"), T("uzak kelime", "far words"), T("susabilir", "may stay silent"), 1), (T("Çıkış ağırlığı", "Output weight"), T("darbeyle okunur", "read by spikes"), "", 1)],
         [("RMSNorm", T("ölçek ayarı", "scaling"), "", 0), (T("G ve U", "G and U"), T("uzak nöron son", "far neuron skips"), T("darbeyi beklemez", "the last spikes"), 1), (T("SiLU kapısı", "SiLU gate"), T("kapı ile sinyal", "gate and signal"), T("çarpılır", "are multiplied"), 0), (T("Ateşleme", "Firing"), T("etkisi küçük", "low-impact"), T("nöron susar", "neurons stay silent"), 1), (T("D ağırlığı", "Weight D"), T("darbeler ve", "spikes and"), T("dinlenme akımı", "resting current"), 1)]]
    p = [ok, yazi(28, 30, T("Bütün ağırlıklar darbeyle okunuyor, karar noktaları klasik kalıyor", "All weights are read by spikes; decision points stay classic"), 15, 1), yol("M92 56V96"), yol("M668 180V222H92V264"), yol("M668 348V384"), yazi(104, 74, T("önceki katmandan gelen h", "h from the previous layer"), 11.5, 0, SOLUK), yazi(380, 214, T("attention çıktısı h ile toplanır, MLP başlar", "attention output is added to h, then the MLP starts"), 11.5, 0, SOLUK, "middle"), yazi(656, 380, T("sonraki katmana giden h", "h to the next layer"), 11.5, 0, SOLUK, "end")]
    for i, sat in enumerate(S):
        for j, (a, b, c, d) in enumerate(sat):
            x, Y0 = 28 + j * 144, 96 + i * 168; p.append(f'<rect x="{x}" y="{Y0}" width="128" height="84" rx="8" fill="{"#e6eff9" if d else "#ffffff"}" stroke="{MAVI if d else EKSEN}" stroke-width="{2 if d else 1.25}"/>'); p += [yazi(x + 64, Y0 + 28, a, 13, 1, a="middle"), yazi(x + 64, Y0 + 50, b, 11.5, 0, INK if d else SOLUK, "middle"), yazi(x + 64, Y0 + 66, c, 11.5, 0, INK if d else SOLUK, "middle")]
            if j < 4: p.append(yol(f"M{x + 128} {Y0 + 42}H{x + 144}"))
    p += [f'<rect x="28" y="370" width="16" height="16" rx="4" fill="#e6eff9" stroke="{MAVI}" stroke-width="2"/>', yazi(52, 382, T("darbeli", "spiking")), f'<rect x="126" y="370" width="16" height="16" rx="4" fill="#fff" stroke="{EKSEN}" stroke-width="1.25"/>', yazi(150, 382, T("klasik hesap", "classic computation"))]; F["fig5"] = svg(398, p); return F

STIL = """@page{size:A4;margin:17mm 16mm 18mm;@bottom-center{content:counter(page);font:9pt 'Segoe UI';color:#777}}
body{font:10pt/1.5 'Segoe UI',Arial,sans-serif;color:#1a1a18;margin:0}h1{font-size:21pt;line-height:1.2;margin:0 0 4pt}.yazar{color:#5a5a55;margin:0 0 14pt;font-size:10.5pt}.yazar b{color:#1a1a18}
h2{font-size:15pt;margin:20pt 0 6pt;padding-top:4pt;border-top:1px solid #ddd}h3{font-size:11.5pt;margin:13pt 0 4pt}h1,h2,h3{break-after:avoid}p{margin:0 0 7pt;orphans:3;widows:3}li{margin:0 0 3pt}ul,ol{padding-left:18pt;margin:0 0 8pt}
table{border-collapse:collapse;width:100%;font-size:8.6pt;line-height:1.38;margin:4pt 0 11pt}th{text-align:left;background:#f3f2ec;font-weight:600}th,td{border:1px solid #dcdbd3;padding:3.5pt 6pt;vertical-align:top}tr{break-inside:avoid}thead{display:table-header-group}
figure{margin:8pt 0 12pt;break-inside:avoid}figure svg{width:100%;height:auto}pre{background:#f7f6f1;border:1px solid #e4e3db;border-radius:4px;padding:6pt 8pt;font:8pt/1.45 Consolas,monospace;white-space:pre-wrap;break-inside:avoid}code{font-family:Consolas,monospace;font-size:.92em}
.f{margin:7pt 0;break-inside:avoid;font-size:9.6pt}.katex-display{margin:0}a{color:#1c5cab;text-decoration:none}"""

def pdf(md, en, cikti):
    F = cizimler(en); md = re.sub(r"^- \[ \] ", "- ", md, flags=re.M)
    md = re.sub(r"^\*\*Baran Akyol\*\*.*\n", "", md, flags=re.M); md = re.sub(r"\(charts/(fig\d)_(?:en|tr)\.svg\)", r"(\1)", md)
    bas, md = re.match(r"# (.*)\n([\s\S]*)", md.strip()).groups(); md = re.sub(r"(?<![(\[])(https://bilge\.gov\.tr/license)(?!\))", r"[\1](\1)", md)
    g = MarkdownIt("commonmark").enable("table").render(md)
    g = re.sub(r'<p><img src="(fig\d)"[^>]*></p>', lambda m: f"<figure>{F[m[1]]}</figure>", g); g = re.sub(r'<pre><code class="language-math">([\s\S]*?)</code></pre>', r'<div class="f">\1</div>', g)
    if "<img" in g or g.count("<figure>") != 6: raise SystemExit(f"grafik eksik: {g.count('<figure>')}")
    tarih = "31 December 2026" if en else "31 Aralık 2026"; K = "https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min"
    s = f"""<!DOCTYPE html><html lang="{'en' if en else 'tr'}"><head><meta charset="utf-8"><title>{html.escape(bas)}</title><meta name="author" content="{YAZAR}"><link rel="stylesheet" href="{K}.css"><script src="{K}.js"></script><style>{STIL}</style></head><body><h1>{html.escape(bas)}</h1><p class="yazar"><b>{YAZAR}</b> · {tarih}</p>{g}
<script>document.querySelectorAll('.f').forEach(d=>katex.render(d.textContent,d,{{displayMode:true,throwOnError:true,strict:false}}))</script></body></html>"""
    t = tempfile.mkdtemp(); h = os.path.join(t, "r.html"); open(h, "w", encoding="utf-8").write(s)
    subprocess.run([EDGE, "--headless=new", "--disable-gpu", f"--user-data-dir={t}\\p", "--no-pdf-header-footer", "--virtual-time-budget=8000", f"--print-to-pdf={cikti}", "file:///" + h.replace("\\", "/")], capture_output=True, timeout=90); print(cikti, os.path.getsize(cikti)); return h

if __name__ == "__main__":
    pdf(open(os.path.join(BURA, "RAPOR_TR.md"), encoding="utf-8").read(), False, os.path.join(CIK, "Bilge-9B-SNN_Rapor_TR_Baran-Akyol.pdf"))
    pdf(open(os.path.join(BURA, "REPORT_EN.md"), encoding="utf-8").read(), True, os.path.join(CIK, "Bilge-9B-SNN_Report_EN_Baran-Akyol.pdf"))
