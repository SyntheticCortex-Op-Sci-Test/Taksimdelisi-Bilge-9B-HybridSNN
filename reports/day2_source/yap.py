"""İki günlük raporu tek PDF yapar: 2. gün (GUN2_*.md) + 1. gün (yayımlanmış rapor). {{s:BAŞLIK}} yerine gerçek sayfa numarası gelir: önce işaretli bir baskı alınır, işaretlerin sayfası okunur, sonra asıl baskı yapılır.
python yap.py CIKTI_KLASORU [tr|en]      sayılar: sayilar.json"""
import html, json, os, re, subprocess, sys, tempfile
BURA = os.path.dirname(os.path.abspath(__file__)); G1 = os.path.dirname(BURA); sys.path.insert(0, G1)
from markdown_it import MarkdownIt
from pypdf import PdfReader
import pdf_yap as P1
from pdf_yap import ACIK, GRI, MAVI, INK, SOLUK, EKSEN, yazi, kutu, cizgi, svg
def yeni_cizim(en, D):
    T = lambda a, b: b if en else a; s = lambda v, b=0: f"{v:.{b}f}" if en else f"{v:.{b}f}".replace(".", ","); y = lambda v, b=0: s(v, b) + "%" if en else "%" + s(v, b); R = [ACIK, GRI, "#94baea", MAVI]; ad = [T("Orijinal", "Original"), T("8 bit transformer", "8-bit transformer"), T("1. gün: hibrit", "Day 1: hybrid"), T("2. gün: tam SNN", "Day 2: full SNN")]; F = {}
    p = [yazi(24, 28, T("Her parça darbeye geçti; cevaplar ve enerji kazancı korundu", "Every part now spikes; the answers and the energy gain were kept"), 15, 1)]; R = [GRI, "#94baea", MAVI]; ad = ad[1:]
    Q = [(T("Korunan cevap", "Answers kept"), T("385 soruda", "of 385 questions"), [385, 381, 383], str, 385), (T("Türkçe olanlar", "The Turkish ones"), T("135 soruda", "of 135 questions"), [135, 131, 134], str, 135), ("TurkishMMLU", T("900 soru, iki yazım ortalaması", "900 questions, mean of two styles"), D["tmmlu"], str, 540),
         (T("Kayıp, kısa metin", "Loss, short texts"), T("256 token, düşük iyi", "256 tokens, lower is better"), [None, 3.8, 3.7], lambda v: y(v, 1), 6), (T("Kayıp, uzun metin", "Loss, long texts"), T("2.048 token, düşük iyi", "2,048 tokens, lower is better"), [None, 3.1, 3.5], lambda v: y(v, 1), 6), (T("İşlem enerjisi", "Arithmetic energy"), T("katmanlar, hesap, düşük iyi", "layers, calculated, lower is better"), [100, 40, 40], str, 100)]
    for i, (b, a, v, f, en_) in enumerate(Q):
        x, Y = 184 + i % 3 * 198, 98 + i // 3 * 150; p += [yazi(x, Y - 36, b, 12, 1), yazi(x, Y - 19, a, 11, 0, SOLUK)]
        for j, d in enumerate(v):
            if d is None: p.append(yazi(x + 6, Y + j * 26 + 12, T("karşılaştırma noktası", "reference point"), 11, 0, SOLUK))
            else: w = d / en_ * 130; p += [kutu(x, Y + j * 26, w, 16, R[j]), yazi(x + w + 6, Y + j * 26 + 12, f(d))]
            if i % 3 == 0: p.append(yazi(24, Y + j * 26 + 12, ad[j], 12, j == 2))
        p.append(cizgi(x, Y - 6, x, Y + 74))
    p += [yazi(24, 344, T("Üç model aynı metin ve sorularda, aynı koşuda ölçüldü. Enerji hesaptır, bellek okuma hariç.", "All three models were measured on the same texts and questions in the same run. Energy is calculated, without memory reads."), 11, 0, SOLUK)]; F["fig7"] = svg(356, p)
    p = [yazi(24, 28, T("Faz saati inceldikçe sapma, çarpmalı hesabın düzeyine iniyor", "A finer phase clock brings the deviation down to the level of the product"), 15, 1), yazi(24, 48, T("Düz 8 bit modelden sapma (KL), düşük iyi. Küçük model, 200 ve 160 tokenlık metinler.", "Deviation from the plain 8-bit model (KL), lower is better. Small model, texts of 200 and 160 tokens."), 11, 0, SOLUK)]
    for j, (a, v, r) in enumerate([(T("64 adım", "64 steps"), .374, GRI), (T("256 adım", "256 steps"), .075, GRI), (T("1.024 adım", "1,024 steps"), .045, MAVI), (T("darbeli çarpma", "spiking product"), .048, ACIK)]): Y = 70 + j * 30; p += [yazi(190, Y + 14, a, 12, r == MAVI, a="end"), kutu(200, Y, v * 1200, 20, r), yazi(208 + v * 1200, Y + 14, s(v, 3))]
    p.append(cizgi(200, 62, 200, 190)); F["fig9"] = svg(204, p); return F
def hazirla(md, en, F, no):
    md = re.sub(r"^- \[ \] ", "- ", md, flags=re.M); md = re.sub(r"\(charts/(fig\d)_(?:en|tr)\.svg\)", r"(\1)", md); md = re.sub(r"(?<![(\[])(https://bilge\.gov\.tr/license)(?!\))", r"[\1](\1)", md); g = MarkdownIt("commonmark").enable("table").render(md)
    g = re.sub(r'<p><img src="(fig\d)"[^>]*></p>', lambda m: f"<figure>{F[m[1]]}</figure>", g); assert "<img" not in g
    sim = lambda m: m[0] if re.search(r"\.py|\.md|/$|kaggle", m[1]) else '<span class="sm">' + re.sub(r"_\{(.*?)\}|_(\w)", lambda k: f"<sub>{k[1] or k[2]}</sub>", re.sub(r"\^\{(.*?)\}|\^([−-]?\w+)", lambda k: f"<sup>{k[1] or k[2]}</sup>", m[1])) + "</span>"
    if no == 2: g = re.sub(r"<code>([^<\n]*)</code>", sim, g)
    return re.sub(r'<pre><code class="language-math">([\s\S]*?)</code></pre>', r'<div class="f">\1</div>', g)
def belge(en, D):
    dil = "EN" if en else "TR"; g2 = open(f"{BURA}/GUN2_{dil}.md", encoding="utf-8").read()
    for k, v in D["metin"][dil].items(): g2 = g2.replace(f"@{k}@", v)
    kalan = set(re.findall(r"@[A-Z0-9]+@", g2)); print("eksik sayılar:", kalan) if kalan else None
    g1 = open(f"{G1}/{'REPORT_EN' if en else 'RAPOR_TR'}.md", encoding="utf-8").read(); g1 = re.sub(r"^(\*\*Baran Akyol\*\*|> \*\*(Düzeltme|Correction)).*\n", "", g1, flags=re.M); b1, g1 = re.match(r"# (.*)\n([\s\S]*)", g1.strip()).groups(); bas, g2 = re.match(r"# (.*)\n([\s\S]*)", g2.strip()).groups(); F = {**P1.cizimler(en), **yeni_cizim(en, D)}
    anah = re.findall(r"\{\{s:(.*?)\}\}", g2); ozel = {"GUN1": b1, "NOTLAR": "Day 2 lab notes" if en else "2. gün laboratuvar notları", "MATEMATIK": "Mathematics" if en else "Matematik", "DUZELTME": "Before reading the day 1 report: corrections and added tests" if en else "1. gün raporunu okumadan önce: düzeltmeler ve eklenen testler", "KUCUKTEN": "From the small model to Bilge" if en else "Küçük modelden Bilge’ye", "OZGUN": "Originality and place in the literature" if en else "Özgünlük ve literatürdeki yeri"}; A = {k: i for i, k in enumerate(dict.fromkeys(anah))}
    def kur(sayfa):
        x = re.sub(r"\{\{s:(.*?)\}\}", lambda m: f"[{sayfa.get(m[1], '00')}](#s{A[m[1]]})", g2); h2, h1 = hazirla(x, en, F, 2), hazirla(g1, en, F, 1); h1 = f'<h1 class="gun1">{html.escape(b1)}</h1><p class="yazar">{"Day 1 report, as published on 31 December 2026" if en else "1. gün raporu, 31 Aralık 2026’da yayımlandığı hâliyle"}</p>' + h1
        for k, i in A.items():
            ad = html.escape(ozel.get(k, k)); nerede = k == "GUN1" or (k not in ozel and not k.startswith("Benchmark: Bilge")); t = h1 if nerede else h2; n = len(re.findall(rf"<h([123])([^>]*)>{re.escape(ad)}</h\1>", t)); assert n == 1, (k, n)
            t = re.sub(rf"<h([123])([^>]*)>{re.escape(ad)}</h\1>", lambda m: f'<h{m[1]} id="s{i}"{m[2]}>{"" if sayfa else f"<i class=im>QZ{i}ZQ</i>"}{ad}</h{m[1]}>', t); h1, h2 = (t, h2) if nerede else (h1, t)
        K = "https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min"; stil = P1.STIL + ".gun1{break-before:page}hr{display:none}h1+p.yazar{margin-bottom:12pt}h1{margin-top:0}.sm{font-family:'Cambria Math',Cambria,serif;font-style:italic}.yeni{break-before:page}blockquote{margin:6pt 0 10pt;padding:7pt 11pt;border-left:3px solid #2a78d6;background:#f3f7fc}blockquote p{margin:0}h1:not(:first-child){font-size:18pt;margin-top:20pt}.im{position:absolute;font-size:2pt}td:first-child{min-width:70pt}table:not(:has(tbody tr:nth-child(10))){break-inside:avoid}"
        for k in ("NOTLAR", "MATEMATIK", "DUZELTME"): h2 = re.sub(rf'<h1 id="s{A[k]}"', f'<h1 class="yeni" id="s{A[k]}"', h2)
        s = f"""<!DOCTYPE html><html lang="{dil.lower()}"><head><meta charset="utf-8"><title>{html.escape(bas)}</title><meta name="author" content="Baran Akyol"><link rel="stylesheet" href="{K}.css"><script src="{K}.js"></script><style>{stil}</style></head><body><h1>{html.escape(bas)}</h1><p class="yazar"><b>Baran Akyol</b>, AI Research Engineer · <a href="https://syntheticcortex.dev">syntheticcortex.dev</a> · <a href="https://www.linkedin.com/in/baranakyol">linkedin.com/in/baranakyol</a> · {"1 January 2027" if en else "1 Ocak 2027"}</p>{h2}{h1}
<script>document.querySelectorAll('.f').forEach(d=>katex.render(d.textContent,d,{{displayMode:true,throwOnError:true,strict:false}}))</script></body></html>"""; return s
    def bas_(s, cik):
        t = tempfile.mkdtemp(); f = os.path.join(t, "r.html"); open(f, "w", encoding="utf-8").write(s); subprocess.run([P1.EDGE, "--headless=new", "--disable-gpu", f"--user-data-dir={t}\\p", "--no-pdf-header-footer", "--virtual-time-budget=12000", f"--print-to-pdf={cik}", "file:///" + f.replace("\\", "/")], capture_output=True, timeout=150); return PdfReader(cik)
    cik = os.path.join(sys.argv[1], f"Bilge-9B-SNN_2-Gun_Rapor_TR_Baran-Akyol.pdf" if not en else "Bilge-9B-SNN_2-Day_Report_EN_Baran-Akyol.pdf"); gec = os.path.join(tempfile.mkdtemp(), "a.pdf"); r = bas_(kur({}), gec); S = {}
    for n, p in enumerate(r.pages, 1):
        for i in re.findall(r"QZ(\d+)ZQ", re.sub(r"\s", "", p.extract_text())): S.setdefault(int(i), n)
    sayfa = {k: str(S[i]) for k, i in A.items()}; r = bas_(kur(sayfa), cik); metin = [re.sub(r"\s", "", p.extract_text()) for p in r.pages]
    hata = [(k, v) for k, v in sayfa.items() if re.sub(r"\s", "", ozel.get(k, k))[:28] not in metin[int(v) - 1]]; print(os.path.basename(cik), len(r.pages), "sayfa | yönlendirmeler:", sayfa, "| tutmayan:", hata)
if __name__ == "__main__":
    D = json.load(open(BURA + "/sayilar.json", encoding="utf-8")); [belge(d == "en", D) for d in (sys.argv[2:] or ["tr", "en"])]
