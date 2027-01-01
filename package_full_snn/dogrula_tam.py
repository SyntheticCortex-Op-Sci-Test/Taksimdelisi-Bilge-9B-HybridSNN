"""Tam SNN paketini üretir ve sınar: araştırma kodu (bilge_dalga.py) ile paketten açılan model aynı metin ve sorularda karşılaştırılır.
  python dogrula_tam.py uret  HIBRIT PAKET     # dönüştür, araştırma kodunun puanlarını sakla
  python dogrula_tam.py sina  PAKET beklenen.json
  python dogrula_tam.py hiz   PAKET beklenen.json     # ağırlıklar açıkken (unpack) hız ve doğruluk"""
import gc, json, math, os, sys, time, torch
import torch.nn.functional as F
BURA = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [BURA, os.path.join(BURA, "..", "src")]; torch.set_grad_enabled(False); from sorular_ import sorular, yeni_sorular; from bilge_son_metin import metin
CUMLE = ["Türkiye'nin başkenti Ankara'dır. En kalabalık şehri ise İstanbul'dur ve iki kıtayı birbirine bağlar.", "The capital of France is Paris, and the river that runs through the city is called the Seine."]; t0 = time.time(); sure = lambda: f"{(time.time() - t0) / 60:.1f} dk"
if sys.argv[1] == "uret":
    import donustur_tam as dt; m = dt.donustur(sys.argv[2], sys.argv[3]); R = {}; C = [m.kodla(s) for s in CUMLE]; ids = m.kodla(metin("/kaggle/temp"))
    for ad, pen in (("acik", .5), ("kapali", 0.)): m.kur({**dt.AY, "pen": pen}); R[ad] = [m.ileri(torch.tensor(c)).cpu() for c in C]
    torch.save(dict(C=C, R=R, ids=ids), "/kaggle/temp/ref.pt"); g = json.load(open(sys.argv[3] + "/generation_config.json")); g.pop("top_p", None); g.pop("_from_model_config", None); g.update(do_sample=True, temperature=0.6, min_p=0.1); json.dump(g, open(sys.argv[3] + "/generation_config.json", "w"), indent=2); print("üretildi", sure()); sys.exit()
import transformers; from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
print("transformers", transformers.__version__, "| torch", torch.__version__, flush=True); K, B, hata = torch.load("/kaggle/temp/ref.pt"), json.load(open(sys.argv[3])), []; p = AutoModelForCausalLM.from_pretrained(sys.argv[2], trust_remote_code=True, dtype=torch.float16, device_map="auto").eval(); tok = AutoTokenizer.from_pretrained(sys.argv[2], trust_remote_code=True); S0 = p.config.bos_token_id; dv = p.get_input_embeddings().weight.device; b = dict(p.named_buffers()); bell = lambda: [round(torch.cuda.memory_allocated(i) / 1e9, 1) for i in range(torch.cuda.device_count())]
print("açıldı", sure(), "| bellek GB", bell(), "| tipler", {str(v.dtype): sum(x.dtype == v.dtype for x in b.values()) for v in b.values()}, flush=True); any(v.dtype != torch.float32 for k, v in b.items() if ".snn." in k or k.endswith(".scale")) and hata.append("darbe ayarları 32 bit değil"); del b; HIZ = sys.argv[1] == "hiz"; KENDI = p.generation_config
kos = lambda ids, **k: p(torch.tensor([[S0] + list(ids)], device=dv), use_cache=False, **k).logits[0, 1:].float().cpu()
def kiy(ad, x, y, en_az): a = 100 * float((x.argmax(-1) == y.argmax(-1)).float().mean()); kl = float((y.softmax(-1) * (y.log_softmax(-1) - x.log_softmax(-1))).sum(-1).mean()); print(f"  {ad:44s} aynı token %{a:.0f}, KL {kl:.1e}, ortalama fark {float((x - y).abs().mean()):.3f}", flush=True); a < en_az and hata.append(ad)
[tok(s, add_special_tokens=False)["input_ids"] == c for s, c in zip(CUMLE, K["C"])] == [True, True] or hata.append("kelime ayırıcı farklı"); print("1) araştırma kodu - paket")
for ad, e in () if HIZ else (("acik", True), ("kapali", False)):
    p.config.early_leaving = e
    for i, c in enumerate(K["C"]): kiy(f"cümle {i}, erken durma {ad}", kos(c), K["R"][ad][i], 85)
p.config.early_leaving = False; c = K["C"][0]; z = kos(c)
if not HIZ:
    p.spike_loop = True; kiy("gerçek darbe döngüsüyle okuma", kos(c), z, 80); p.spike_loop = False; o, A = None, []
    for j in [S0] + c: r = p(torch.tensor([[j]], device=dv), past_key_values=o, use_cache=True); o = r["cache"] if "cache" in r else r["past_key_values"]; A.append(r.logits[0].float().cpu())
    kiy("tek tek, bellekli", torch.cat(A)[1:], z, 80); n = len(c) + 6; d = K["C"][1]; X = torch.full((2, n), 2); M = torch.zeros(2, n, dtype=torch.long)
    for i, q in enumerate((c, d)): q = ([S0] + q)[:n]; X[i, n - len(q):] = torch.tensor(q); M[i, n - len(q):] = 1
    kiy("dolgulu toplu", p(X.to(dv), attention_mask=M.to(dv), use_cache=False).logits[0, n - len(c):].float().cpu(), z, 80)
def yazdir(ad, s=24):
    p.generation_config = GenerationConfig(eos_token_id=1, pad_token_id=2, bos_token_id=S0); G = GenerationConfig(max_new_tokens=s, min_new_tokens=s, do_sample=False, eos_token_id=1, pad_token_id=2, bos_token_id=S0); H = []
    for q in ("Türkiye'nin başkenti", "Bugün hava çok güzel, bu yüzden", "The capital of Turkey is"): x = tok(tok.bos_token + q, return_tensors="pt", add_special_tokens=False)["input_ids"].to(dv); torch.cuda.synchronize(); t = time.time(); y = p.generate(x, attention_mask=torch.ones_like(x), generation_config=G); H.append((time.time() - t) / (y.shape[1] - x.shape[1])); ad and print("   ", repr(q), "->", repr(tok.decode(y[0][x.shape[1]:])), flush=True)
    print(f"  {ad or 'hız'}: {1000 * sorted(H)[1]:.0f} ms/token", flush=True); p.generation_config = KENDI; return 1000 * sorted(H)[1]
print("2) yazma hızı"); H = {}
if HIZ:
    p.unpack(); print("  açık ağırlık, bellek GB", bell(), flush=True); kiy("açık ağırlık", kos(c), z, 80); yazdir("ısınma", 4)
    for ad, e in (("unpack, erken durma kapalı", False), ("unpack, erken durma açık", True)): p.config.early_leaving = e; H[ad] = yazdir(ad, 32)
    json.dump(H, open("/kaggle/working/paket_hiz.json", "w"), ensure_ascii=False)
else:
  for ad, e in (("paket, erken durma açık", True), ("paket, erken durma kapalı", False)): p.config.early_leaving = e; H[ad] = yazdir(ad, 16)
  x = tok(tok.bos_token + "Bugün hava çok güzel, bu yüzden", return_tensors="pt", add_special_tokens=False)["input_ids"].to(dv); torch.manual_seed(0); print("  kendi ayarlarıyla ->", [tok.decode(p.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=40)[0][x.shape[1]:]) for _ in range(2)], flush=True); p.record_spikes(); kos(c); s = [v for k, v in p.stats.items() if k != "output"]; print("  darbe kaydı:", {k: round(sum(v[k] for v in s) / len(s), 2) for k in s[0]}, p.stats["output"]); p.record_spikes(False)
print("3) sınav:", sure()); ids = K["ids"]; kisa = [ids[i * 256:(i + 1) * 256] for i in range(24)]; uzun = [ids[6144 + i * 2048:6144 + (i + 1) * 2048] for i in range(6)]; SS = {"yeni": yeni_sorular(), "eski": sorular()}; O = {"hiz": H}
def kayip(q, yari): i = torch.arange(len(q) // 2 if yari else 0, len(q) - 1); y = p(torch.tensor([[S0] + q[:-1]], device=dv), use_cache=False, logits_to_keep=(i + 1).to(dv)).logits[0].float().cpu(); return F.cross_entropy(y, torch.tensor(q)[i + 1]).item()
for ad, e in (("dalga + uzak nöron kuralı", True), ("dalga", False))[HIZ:]:
    p.config.early_leaving = e; D = B["düz 8 bit"]; E = B[ad]; r = O[ad] = dict(kisa=[kayip(q, False) for q in kisa], uzun=[kayip(q, True) for q in uzun]); yz = lambda a, b: 100 * (math.exp(sum(a) / len(a) - sum(b) / len(b)) - 1); s = f"  {ad}: kayıp kısa %{yz(r['kisa'], D['kisa']):.1f} (araştırma %{yz(E['kisa'], D['kisa']):.1f}), uzun %{yz(r['uzun'], D['uzun']):.1f} (%{yz(E['uzun'], D['uzun']):.1f})"; abs(yz(r["kisa"], E["kisa"])) > 1.5 and hata.append(ad + " kısa kayıp")
    for k, S in SS.items():
        Y = [[S0] + tok(q[1] + (" " if q[2].isdigit() else ""), add_special_tokens=False)["input_ids"] for q in S]; R = []
        for i in range(0, len(S), 16):
            y = Y[i:i + 16]; n = max(map(len, y)); X = torch.tensor([[2] * (n - len(v)) + v for v in y], device=dv); M = torch.tensor([[0] * (n - len(v)) + [1] * len(v) for v in y], device=dv); z = p(X, attention_mask=M, use_cache=False, logits_to_keep=1).logits[:, -1].cpu()
            for q, v in zip(S[i:i + 16], z): R.append(int(v.argmax()) == tok((" " if not q[2].isdigit() else "") + q[2], add_special_tokens=False)["input_ids"][0])
        r[k] = R; tr = [q[0].endswith(" tr") for q in S]; kor = lambda X_, f: f"{sum(a and b_ for a, b_, g in zip(X_, D[k], f) if g)}/{sum(b_ for b_, g in zip(D[k], f) if g)}"; h = [True] * len(S); s += f" | {k} korunan {kor(R, h)} (araştırma {kor(E[k], h)}), Türkçe {kor(R, tr)} ({kor(E[k], tr)})"; sum(R) < sum(E[k]) - 4 and hata.append(f"{ad} {k}")
    print(s, "|", sure(), flush=True); json.dump(O, open("/kaggle/working/paket_sinav" + "_acik" * HIZ + ".json", "w"), indent=1, ensure_ascii=False)
print("\nSONUÇ:", "PAKET TAMAM" if not hata else "HATA: " + "; ".join(hata), "|", sure())
