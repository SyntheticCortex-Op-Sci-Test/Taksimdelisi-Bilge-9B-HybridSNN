"""Moves the original Bilge weights into the SNN package (a Hugging Face folder). No training, no text.
  python donustur.py --model BILGE_FOLDER --veri CACHE --hazirlik hazirlik.pt --cikti FOLDER
Weights are stored as real 8-bit numbers in groups of 64; thresholds, spike steps and the resting current come from the preparation in zaman.py."""
import argparse, glob, json, math, os, shutil, sys, time, torch
BURA = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(BURA, "..", "src"), BURA]
from safetensors import safe_open
from safetensors.torch import save_file
from zaman import Zaman
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--veri", default="."); ap.add_argument("--hazirlik", required=True); ap.add_argument("--cikti", required=True)
ap.add_argument("--acik", default="e0.8"); ap.add_argument("--ro", type=float, default=0.003); ap.add_argument("--giris", default="0.001/0.0001"); ap.add_argument("--pen", type=float, default=0.5); ap.add_argument("--parca_gb", type=float, default=4.5)
a = ap.parse_args(); t = time.time(); GR, R = 64, 64; f = -float(a.acik[1:]); m = Zaman(a.model); m.hazir(a.hazirlik, [a.acik]); m.giris_darbeli(tuple(map(float, a.giris.split("/")))); c = m.c; print(f"hazırlık {time.time() - t:.0f}s", flush=True)
os.makedirs(a.cikti, exist_ok=True); dosya = {}
for y in sorted(glob.glob(os.path.join(a.model, "*.safetensors"))):
    with safe_open(y, "pt") as s: dosya.update({k: y for k in s.keys()})
def oku(k):
    with safe_open(dosya[k], "pt") as s: return s.get_tensor(k)
harita, kova, boy, no, toplam = {}, {}, 0, 0, 0
def yaz():
    global kova, boy, no
    if not kova: return
    no += 1; ad = f"model-{no:05d}.safetensors"; save_file(kova, os.path.join(a.cikti, ad), metadata={"format": "pt"}); harita.update({k: ad for k in kova}); kova, boy = {}, 0
def koy(k, v):
    global boy, toplam
    v = v.detach().cpu().contiguous().clone(); b = v.numel() * v.element_size()
    if boy + b > a.parca_gb * 1e9: yaz()
    kova[k] = v; boy += b; toplam += b
def sekiz(k, cevir=False):
    W = oku(k + ".weight").float(); W = W.T if cevir else W; Z = W.reshape(W.shape[0], -1, GR); o = Z.abs().amax(-1).clamp(min=1e-12) / 127
    koy(k + ".weight", (Z / o[..., None]).round().to(torch.int8).reshape(W.shape)); koy(k + ".scale", o)
fl = lambda x: x.detach().float().cpu(); kh, qh = c["num_key_value_heads"], c["num_attention_heads"]
koy("model.embed_tokens.weight", oku("model.embed_tokens.weight"))
for l in range(m.L):
    p = f"model.layers.{l}."; s = p + "snn."
    for q in "qkvo": sekiz(p + f"self_attn.{q}_proj")
    for q in ("gate", "up", "down"): sekiz(p + f"mlp.{q}_proj", q == "down")
    for q in ("input_layernorm", "post_attention_layernorm", "self_attn.q_norm", "self_attn.k_norm"): koy(p + q + ".weight", oku(p + q + ".weight"))
    P, k0, _, _, ag = m.E[l]; o2, W = m.B[f, l][1:]; xs = m.xa["m", l]; gur = lambda q: (m.w[p + f"mlp.{q}_proj.weight"].float().pow(2) @ xs.to(m.cih[l]).pow(2) / 12).sqrt()
    for ad, v in dict(att_in=m.xa["a", l], mlp_in=xs, v_step=m.vadim[l][0][::qh // kh], o_step=m.vadim[l][1], mlp_out=m.adim(l, a.ro), impact=ag, column=m.dn[l], gate_noise=gur("gate"), up_noise=gur("up"),
                      threshold=torch.tensor([m.esik[f, l]]), tolerance=torch.tensor([a.pen * math.sqrt(a.ro * m.enerji[l] / m.M)]), rest_read=P[:, :R], rest_center=k0[:R], rest_write=W, rest_bias=o2).items(): koy(s + ad, fl(v))
koy("model.norm.weight", oku("model.norm.weight"))
if not c["tie_word_embeddings"]: koy("lm_head.weight", oku("lm_head.weight"))
yaz(); json.dump({"metadata": {"total_size": toplam}, "weight_map": harita}, open(os.path.join(a.cikti, "model.safetensors.index.json"), "w"), indent=1)
kfg = {k: c[k] for k in ("vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "head_dim", "rms_norm_eps", "tie_word_embeddings", "max_position_embeddings", "bos_token_id", "eos_token_id") if k in c}
kfg.update(architectures=["BilgeSnnForCausalLM"], model_type="bilge_snn", auto_map={"AutoConfig": "configuration_bilge_snn.BilgeSnnConfig", "AutoModelForCausalLM": "modeling_bilge_snn.BilgeSnnForCausalLM"}, rope_theta=c.get("rope_theta") or c["rope_parameters"]["rope_theta"],
           weight_group=GR, rest_rank=R, listening_window=5, early_leaving=True, silent_words=False, silent_window=5.0, silent_early=3, silent_fineness=0.1, use_cache=True); kfg["dtype" if "dtype" in c else "torch_dtype"] = c.get("dtype") or c.get("torch_dtype") or "bfloat16"
json.dump(kfg, open(os.path.join(a.cikti, "config.json"), "w"), indent=2)
for y in ("tokenizer.json", "tokenizer_config.json", "generation_config.json", "LICENSE", "NOTICE", "TRADEMARK.md", "chat_template.jinja", "special_tokens_map.json"):
    if os.path.exists(os.path.join(a.model, y)): shutil.copy(os.path.join(a.model, y), a.cikti)
for y in glob.glob(os.path.join(BURA, "model", "*.py")): shutil.copy(y, a.cikti)
print(f"{no} dosya, {toplam / 1e9:.2f} GB, orijinal {sum(os.path.getsize(y) for y in set(dosya.values())) / 1e9:.2f} GB, {time.time() - t:.0f}s")
