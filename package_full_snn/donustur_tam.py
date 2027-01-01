"""Yayımlanmış 8 bit hibrit paketten (1. gün) tam SNN paketi üretir. Orijinal Bilge'ye, eğitime ve dışarıdan metne gerek yok.
  python donustur_tam.py HIBRIT_KLASOR CIKTI_KLASOR
Katman ağırlıkları olduğu gibi kopyalanır (aynı 8 bit sayılar); kelime tablosu ve çıktı katmanı 8 bite iner; darbe adımları, eşikler ve ilk tokenın sabitleri bilge_dalga.py'den gelir."""
import glob, json, math, os, shutil, sys, time, torch
BURA = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [BURA, os.path.join(BURA, "..", "src")]
from safetensors import safe_open
from safetensors.torch import save_file
import bilge_dalga as bd
AY = dict(P=4096, R=128, r=256, rq=512, rs=256, p1=4, p2=128, rk=32, pencere=8.0, ince=0.03, pen=0.5)
def donustur(yol, cik, m=None, parca_gb=4.5):
    t = time.time(); m = m or bd.BilgeDalga(yol); m.kur(AY); c = m.c; os.makedirs(cik, exist_ok=True); dosya, harita, kova, D = {}, {}, {}, dict(boy=0, no=0, top=0)
    for y in sorted(glob.glob(yol + "/*.safetensors")):
        with safe_open(y, "pt") as s: dosya.update({k: y for k in s.keys()})
    def oku(k):
        with safe_open(dosya[k], "pt") as s: return s.get_tensor(k)
    def yaz():
        if kova: D["no"] += 1; ad = f"model-{D['no']:05d}.safetensors"; save_file(dict(kova), os.path.join(cik, ad), metadata={"format": "pt"}); harita.update({k: ad for k in kova}); kova.clear(); D["boy"] = 0
    def koy(k, v):
        v = v.detach().cpu().contiguous().clone(); b = v.numel() * v.element_size(); D["boy"] + b > parca_gb * 1e9 and yaz(); kova[k] = v; D["boy"] += b; D["top"] += b
    def sekiz(k, W):
        w, o = [], []
        for i in range(0, len(W), 4096): Z = W[i:i + 4096].float(); Z = Z.view(len(Z), -1, 64); q = Z.abs().amax(-1).clamp(min=1e-12) / 127; w.append((Z / q[..., None]).round().to(torch.int8).view(len(Z), -1)); o.append(q)
        koy(k + ".weight", torch.cat(w)); koy(k + ".scale", torch.cat(o))
    f = lambda x, s: torch.as_tensor(x).detach().float().cpu().reshape(s); H, M, k, q, d = m.H, m.M, m.kh, m.qh, m.hd; sekiz("model.embed_tokens", oku("model.embed_tokens.weight"))
    for l, (K, N) in enumerate(zip(m.K, m.N)):
        p = f"model.layers.{l}."
        for a in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj"): koy(p + a + ".weight", oku(p + a + ".weight")); koy(p + a + ".scale", oku(p + a + ".scale").float())
        W, o = oku(p + "mlp.down_proj.weight"), oku(p + "mlp.down_proj.scale").float(); koy(p + "mlp.down_proj.weight", W); koy(p + "mlp.down_proj.scale", o)      # nöron başına satır: her nöron kendi çıkış ağırlıklarını taşır
        for a, v, s in (("att_scale", N["ta"], H), ("att_step", N["sa"], H), ("mlp_scale", N["tm"], H), ("mlp_step", N["sm"], H), ("q_weight", K["gq"], d), ("k_weight", K["gk"], d), ("q_log", math.log2(N["sq"]), 1), ("k_log", math.log2(N["sk"]), 1), ("score_unit", N["bir"], 1),
                        ("v_step", N["va"], (k, 1, d)), ("o_step", N["vo"], (q, 1, d)), ("first_key", N["K0"], (k, 1, d)), ("first_value", N["V0"], (k, 1, d)), ("impact", K["impact"], M), ("threshold", K["threshold"], 1), ("out_step", K["mlp_out"], M), ("gate_limit", N["tG"], M), ("up_limit", N["tU"], M),
                        ("rest_read", K["rest_read"], (H, -1)), ("rest_center", K["rest_center"], -1), ("rest_step", N["sc"], -1), ("rest_write", K["rest_write"], (-1, H)), ("rest_bias", K["rest_bias"], H)): koy(p + "snn." + a, f(v, s))
    for a, v in (("scale_in", m.ts), ("step", m.ss), ("first_out", m.h0)): koy("word_scores.snn." + a, f(v, H))
    if not c["tie_word_embeddings"]: sekiz("word_scores.table", oku("lm_head.weight"))
    yaz(); json.dump({"metadata": {"total_size": D["top"]}, "weight_map": harita}, open(cik + "/model.safetensors.index.json", "w"), indent=1)
    kfg = {a: c[a] for a in ("vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "head_dim", "tie_word_embeddings", "max_position_embeddings", "bos_token_id", "eos_token_id", "rope_theta", "weight_group", "rest_rank") if a in c}
    kfg.update(architectures=["BilgeFullSnnForCausalLM"], model_type="bilge_full_snn", auto_map={"AutoConfig": "configuration_bilge_full_snn.BilgeFullSnnConfig", "AutoModelForCausalLM": "modeling_bilge_full_snn.BilgeFullSnnForCausalLM"}, phase_steps=AY["P"], amplitude_steps=AY["R"], rotation_steps=bd.AD, norm_steps=AY["r"], qk_norm_steps=AY["rq"], output_norm_steps=AY["rs"],
               delay_steps=AY["p1"], share_steps=AY["p2"], gate_steps=AY["rk"], silence_window=AY["pencere"], strong_frequencies=bd.AYAR["M"], pruning_margin=bd.AYAR["pay"], listening_window=bd.KB, early_leaving=True, use_cache=True, dtype="float16"); json.dump(kfg, open(cik + "/config.json", "w"), indent=2)
    for y in ("tokenizer.json", "tokenizer_config.json", "generation_config.json", "LICENSE", "NOTICE", "TRADEMARK.md", "special_tokens_map.json"): os.path.exists(f"{yol}/{y}") and shutil.copy(f"{yol}/{y}", cik)
    for y in glob.glob(os.path.join(BURA, "model", "*.py")) or glob.glob(os.path.join(BURA, "*_bilge_full_snn.py")): shutil.copy(y, cik)
    print(f"paket yazıldı: {D['no']} dosya, {D['top'] / 1e9:.2f} GB (hibrit {sum(os.path.getsize(y) for y in set(dosya.values())) / 1e9:.2f} GB), {time.time() - t:.0f}s", flush=True); return m
if __name__ == "__main__": donustur(*sys.argv[1:3])
