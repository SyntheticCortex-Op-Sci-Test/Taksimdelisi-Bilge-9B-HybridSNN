"""Is the package correct? The original, the SNN of the research code and the model opened from the package are compared on the same questions and text.
  python dogrula.py --asama olc   ...   # measure the original + the research SNN
  python dogrula.py --asama paket ...   # open the package and compare; writes the file PAKET_TAMAM if everything matches"""
import argparse, json, math, os, sys, time, torch
import torch.nn.functional as F
BURA = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [BURA, os.path.join(BURA, "..", "src")]
ap = argparse.ArgumentParser(); ap.add_argument("--asama", required=True); ap.add_argument("--model", required=True); ap.add_argument("--veri", default="."); ap.add_argument("--hazirlik", required=True); ap.add_argument("--paket", default=""); ap.add_argument("--gecici", required=True); ap.add_argument("--parca", type=int, default=8); ap.add_argument("--kucuk", action="store_true"); a = ap.parse_args()
torch.set_grad_enabled(False); from soru import sorular, yeni_sorular, sinav; SORU = {"eski": sorular(), "yeni": yeni_sorular()}
CUMLE = ["Türkiye'nin başkenti Ankara'dır. En kalabalık şehri ise İstanbul'dur ve iki kıtayı birbirine bağlar.", "The capital of France is Paris, and the river that runs through the city is called the Seine."]
if a.asama == "olc":
    from bilge_yol import wiki, parcala
    from dikkat import Dikkat
    m = Dikkat(a.model); K = {"parca": [p.cpu() for p in parcala(m, wiki("wikimedia/wikipedia", "20231101.tr", "train", 200000, 248, a.veri), 256, a.parca)], "cumle": [torch.tensor([m.c["bos_token_id"]] + m.kodla(s)) for s in CUMLE]}
    def olc(ad, kural=None):
        t = time.time(); K[ad, "metin"] = []; kay = []
        for p in K["parca"]: z = m.kos(p, kapi=kural); kay.append(F.cross_entropy(z[:-1], p[1:].to(z.device)).item()); K[ad, "metin"].append(z.argmax(-1).cpu())
        K[ad, "kayip"] = sum(kay) / len(kay); K[ad, "soru"] = {k: [(bool(x[1]), bool(x[2])) for x in sinav(m, kural, S=S)] for k, S in SORU.items()}; K[ad, "cumle"] = [m.kos(c, kapi=kural).cpu() for c in K["cumle"]]; print(f"{ad}: perplexity {math.exp(K[ad, 'kayip']):.2f}, {time.time() - t:.0f}s", flush=True)
    m.kpencere, m.qk, m.erken = None, False, 0; olc("orijinal"); m.hazir(a.hazirlik, ["e0.8"]); m.giris_darbeli((0.001, 0.0001)); kp = m.kural([-0.8] * m.L, 0.003, pen=0.5); olc("snn", kp)
    m.kpencere, m.qk, m.erken, m.ince = 5.0, True, 3, 0.1; K["sessiz"] = [m.kos(c, kapi=kp).cpu() for c in K["cumle"]]; torch.save(K, a.gecici); sys.exit()
import transformers; from transformers import AutoModelForCausalLM, AutoTokenizer
print("transformers", transformers.__version__, "| torch", torch.__version__); g = torch.cuda.is_available(); K = torch.load(a.gecici, weights_only=False) if a.asama == "paket" else None; t = time.time(); tip = torch.bfloat16 if g else torch.float32
def ac(tip): return AutoModelForCausalLM.from_pretrained(a.paket, trust_remote_code=True, dtype=tip, **({"device_map": "auto", **({"max_memory": {0: "500MiB", 1: "12GiB"}} if a.kucuk else {})} if g else {})).eval()
m = ac(tip); tok = AutoTokenizer.from_pretrained(a.paket, trust_remote_code=True); dv = m.get_input_embeddings().weight.device; b = {k: v for k, v in m.named_buffers()}; hata = []
print(f"açıldı {time.time() - t:.0f}s | 8 bit tensör {sum(v.dtype == torch.int8 for v in b.values())} | darbe ayarı tipi {({str(v.dtype) for k, v in b.items() if '.snn.' in k or k.endswith('.scale')})}")
if any(v.dtype != torch.float32 for k, v in b.items() if ".snn." in k or k.endswith(".scale")): hata.append("darbe ayarları float32 değil")
kos = lambda ids, **k: m(ids[None].to(dv), use_cache=False, **k).logits[0].float().cpu(); ayni = lambda x, y: 100 * float((x == y).float().mean())
kiy = lambda x, y: f"aynı token %{ayni(x.argmax(-1), y.argmax(-1)):.1f}, ortalama fark {float((x - y).abs().mean()):.3f} (genlik {float(y.abs().max()):.0f})"
def bekle(ad, x, y, en_az): print(f"  {ad:34s} {kiy(x, y)}", flush=True); ayni(x.argmax(-1), y.argmax(-1)) >= en_az or hata.append(ad)
kay_ = lambda z, p: math.exp(F.cross_entropy(z[:-1], p[1:]).item())
def uretim():
    """Sentence writing: generate() must give the same words as a cached generation loop run by hand."""
    print("3) üretim ve darbe kaydı"); S0 = m.config.bos_token_id; bas = lambda q: tok(tok.decode([S0]) + q, return_tensors="pt", add_special_tokens=False)["input_ids"].to(dv)
    m.record_spikes(); m(bas(CUMLE[0]), use_cache=False); s = m.stats; m.record_spikes(False); ort = lambda k: sum(v[k] for v in s.values()) / len(s); print(f"  açık nöron %{100 * ort('open_neurons'):.0f}, darbe/değer MLP girişi {ort('mlp_in'):.2f}, MLP çıkışı {ort('mlp_out'):.2f}"); ozet["acik_noron"] = ort("open_neurons")
    from transformers import GenerationConfig
    kendi = m.generation_config; print("  modelin kendi yazma ayarları:", {k: v for k, v in kendi.to_diff_dict().items() if k != "transformers_version"}); m.generation_config = GenerationConfig(eos_token_id=kendi.eos_token_id, pad_token_id=kendi.pad_token_id, bos_token_id=S0)
    duz = GenerationConfig(max_new_tokens=24, do_sample=False, eos_token_id=kendi.eos_token_id, pad_token_id=kendi.pad_token_id, bos_token_id=S0)      # no penalties on either side, highest scoring word
    for q in ("Türkiye'nin başkenti", "The capital of Turkey is", "Bugün hava çok güzel, bu yüzden"):
        x = bas(q); t = time.time(); y = m.generate(x, attention_mask=torch.ones_like(x), generation_config=duz); t = (time.time() - t) / max(1, y.shape[1] - x.shape[1]); e = x; r = m(e, use_cache=True)
        while e.shape[1] < y.shape[1]:
            k = r.logits[:, -1:].argmax(-1).to(dv); e = torch.cat([e, k], 1); o = r["cache"] if "cache" in r else r["past_key_values"]; r = m(k, past_key_values=o, use_cache=True)
        print("  " + repr(q), "->", repr(tok.decode(y[0][x.shape[1]:])), f"| {t:.2f} s/token", flush=True)
        if not torch.equal(e.cpu(), y.cpu()): hata.append("generate elle üretimle aynı değil: " + repr(tok.decode(e[0][x.shape[1]:])))
    m.generation_config = kendi; x = bas("Bugün hava çok güzel, bu yüzden"); torch.manual_seed(0); print("  kendi ayarlarıyla ->", repr(tok.decode(m.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=40)[0][x.shape[1]:])), flush=True)
    m.config.early_leaving = False; t = time.time(); y = m.generate(x, attention_mask=torch.ones_like(x), generation_config=duz); print(f"  hızlı mod (early_leaving=False): {(time.time() - t) / max(1, y.shape[1] - x.shape[1]):.2f} s/token", flush=True)
    if K and K["parca"]: kay = [F.cross_entropy(m(p[None].to(dv), use_cache=False).logits[0].float().cpu()[:-1], p[1:]).item() for p in K["parca"]]; print(f"  hızlı mod perplexity {math.exp(sum(kay) / len(kay)):.2f}", flush=True)
    m.config.early_leaving = True
def bitir(): print("\nSONUÇ:", "PAKET TAMAM" if not hata else "HATA: " + "; ".join(hata)); hata or open("PAKET_TAMAM", "w").write("ok"); sys.exit(bool(hata))
ozet = {}; print("katmanların yeri:", sorted({str(p.device) for p in m.parameters()}), flush=True)
if a.asama == "uret": uretim(); bitir()                                 # quick trial: only open the package and write sentences
print("1) araştırma koduyla aynı mı? (kısa cümleler: bilgi amaçlı; yalnızca doğrudan karşılaştırma CPU'da birebir olmalı)"); alt = 0 if g else 99
for i, c in enumerate(K["cumle"]):
    z = kos(c); bekle(f"cümle {i}", z, K["snn", "cumle"][i], alt); m.config.silent_words = True; bekle(f"cümle {i}, sessiz kelimeler", kos(c), K["sessiz"][i], alt); m.config.silent_words = False
    o = None; L = []
    for j in range(len(c)): r = m(c[None, j:j + 1].to(dv), past_key_values=o, use_cache=True); o = r["cache"] if "cache" in r else r["past_key_values"]; L.append(r.logits[0].float().cpu())
    bekle(f"cümle {i}, önbellekli", torch.cat(L), z, 0); m.config.early_leaving = False; d = kos(c); m.spike_loop = True; bekle(f"cümle {i}, gerçek zaman döngüsü", kos(c), d, 0); m.spike_loop, m.config.early_leaving = False, True
p = K["parca"][0][:160]; z = kos(p); o = None; L = []; t = time.time()                    # is processing one token at a time as good as processing them together?
for j in range(len(p)): r = m(p[None, j:j + 1].to(dv), past_key_values=o, use_cache=True); o = r["cache"] if "cache" in r else r["past_key_values"]; L.append(r.logits[0].float().cpu())
c_ = torch.cat(L); m.config.early_leaving = False; m.spike_loop = True; d = kos(p); m.spike_loop, m.config.early_leaving = False, True; print(f"  160 token, perplexity: topluca {kay_(z, p):.2f}, tek tek {kay_(c_, p):.2f}, gerçek döngü {kay_(d, p):.2f} | {time.time() - t:.0f}s", flush=True)
bekle("160 token, tek tek", c_, z, 80); bekle("160 token, gerçek döngü", d, z, 80)
for ad, q in (("tek tek işleme", c_), ("gerçek döngü", d)): abs(math.log(kay_(q, p) / kay_(z, p))) < 0.1 or hata.append(ad + " kalitesi")
print("2) metin ve sorular"); kay, u, us = [], [], []; t = time.time()
for p, r, s in zip(K["parca"], K["orijinal", "metin"], K["snn", "metin"]): z = kos(p); kay.append(F.cross_entropy(z[:-1], p[1:]).item()); u.append(ayni(z.argmax(-1), r)); us.append(ayni(z.argmax(-1), s))
k0, ks, k1 = K["orijinal", "kayip"], K["snn", "kayip"], sum(kay) / len(kay); art = lambda k: 100 * (math.exp(k - k0) - 1); print(f"  perplexity: orijinal {math.exp(k0):.2f} | araştırma SNN {math.exp(ks):.2f} (%{art(ks):+.1f}) | paket {math.exp(k1):.2f} (%{art(k1):+.1f}) | orijinalle aynı token %{sum(u) / len(u):.0f}, araştırmayla %{sum(us) / len(us):.0f} | {time.time() - t:.0f}s", flush=True)
if art(k1) > art(ks) + 5: hata.append("perplexity araştırma SNN'inden kötü")
S0 = m.config.bos_token_id; kod = lambda s: tok(s, add_special_tokens=False)["input_ids"]; ozet.update(perplexity_orijinal=math.exp(k0), perplexity_paket=math.exp(k1), ayni_token=sum(u) / len(u))
for ad, S in SORU.items():
    C = []; Y = [[S0] + kod(q[1] + (" " if q[2].isdigit() else "")) for q in S]; t = time.time(); N = 16
    for i in range(0, len(S), N):
        y = Y[i:i + N]; n = max(map(len, y)); ids = torch.tensor([[S0] * (n - len(x)) + x for x in y]); ms = torch.tensor([[0] * (n - len(x)) + [1] * len(x) for x in y]); z = m(ids.to(dv), attention_mask=ms.to(dv), use_cache=False, logits_to_keep=1).logits[:, -1].float().cpu()
        for (tur, ist, dog, aday), v in zip(S[i:i + N], z):
            ilk = lambda y_: kod((" " if not y_.isdigit() else "") + y_)[0]; k = ilk(dog); A = {ilk(y_) for y_ in aday if y_.lower() not in ist.split("\n")[-1].lower().split()} | {k}; C.append((max(A, key=lambda k_: float(v[k_])) == k, int(v.argmax()) == k))
    s = f"  {ad} sorular ({len(S)}):"
    for j, tur in enumerate(("aday", "serbest")):
        bil = [i for i, x in enumerate(K["orijinal", "soru"][ad]) if x[j]]; p, r = sum(C[i][j] for i in bil), sum(K["snn", "soru"][ad][i][j] for i in bil); s += f" {tur}: orijinal {len(bil)}, araştırma SNN {r}, paket {p} (%{100 * p / len(bil):.1f}) |"; ozet[f"{ad}_{tur}"] = [len(bil), r, p]
        if p < r - max(3, 0.03 * len(bil)): hata.append(f"{ad} {tur} cevap kaybı")
    print(s, f"{time.time() - t:.0f}s", flush=True)
uretim()
if a.kucuk and not g: del m; m = ac(torch.bfloat16); b = {k: v.dtype for k, v in m.named_buffers()}; kot = [k for k, v in b.items() if (".snn." in k or k.endswith(".scale")) and v != torch.float32]; print("4) bf16 ile açma: darbe ayarları", "korundu" if not kot else f"BOZULDU {kot[:2]}"); kot and hata.append("bf16 açılışta ayarlar bozuldu"); bekle("bf16 cümle 0", kos(K["cumle"][0]), K["snn", "cumle"][0], 80)
json.dump(ozet, open("paket_ozet.json", "w"), indent=1); bitir()
