"""Builds the Kaggle notebooks: a trial (small model, CPU) and the Bilge package (GPU + private upload to Hugging Face)."""
import base64, json, os
B = os.path.dirname(os.path.abspath(__file__)); K = os.path.join(B, "..", "src"); oku = lambda *p: open(os.path.join(*p), encoding="utf-8").read(); co = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
def yaz(yol, h): os.makedirs(os.path.dirname(yol), exist_ok=True); json.dump({"cells": [co(x) for x in h], "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}, open(yol, "w", encoding="utf-8"), ensure_ascii=False); print(yol, len(h), "hücre", os.path.getsize(yol) // 1024, "KB")
KOD = [f"%%writefile {f}\n" + oku(K, f) for f in ("bilge_yol.py", "hibrit_snn.py", "katman.py", "snn_bilge.py", "soru.py", "zaman.py", "dikkat.py")] + ["!mkdir -p model"] + [f"%%writefile {f}\n" + oku(B, f) for f in ("donustur.py", "dogrula.py", "model/configuration_bilge_snn.py", "model/modeling_bilge_snn.py")]
P = lambda s, o: f"!PYTHONIOENCODING=utf-8 python -W ignore {s} 2>&1 | tee {o}"
def adimlar(M, ek=""): h = "/kaggle/temp/hazirlik.pt"; V = f"--model {M} --veri /kaggle/working --hazirlik {h}"; return [P(f"katman.py --model {M} --veri /kaggle/working --R 64 --kayit {h} --yalniz_hazirlik", "1_hazirlik.txt"), P(f"dogrula.py --asama olc {V} --gecici /kaggle/temp/karsi.pt {ek}", "2_arastirma.txt"), P(f"donustur.py {V} --cikti /kaggle/temp/paket", "3_donusum.txt"), P(f"dogrula.py --asama paket {V} --paket /kaggle/temp/paket --gecici /kaggle/temp/karsi.pt {ek}", "4_dogrulama.txt"), "!ls -la /kaggle/temp/paket; cat /kaggle/temp/paket/config.json"]
if __name__ == "__main__":
    yaz(os.path.join(B, "..", "notebooks", "trial_small_model_cpu.ipynb"), ["!pip install -q -U transformers accelerate 2>&1 | tail -1\nimport os\nfrom huggingface_hub import snapshot_download\nos.makedirs('/kaggle/temp', exist_ok=True)\nsnapshot_download('Qwen/Qwen3-0.6B', local_dir='/kaggle/temp/model')\nprint('model indi')"] + KOD + [x for x in adimlar("/kaggle/temp/model") if "olc" not in x and "asama paket" not in x and not x.startswith("!ls")] + [P("dogrula.py --asama uret --model /kaggle/temp/model --hazirlik /kaggle/temp/hazirlik.pt --paket /kaggle/temp/paket --gecici x", "4_uretim.txt")])
    IND = '''import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
!pip install -q -U transformers accelerate huggingface_hub 2>&1 | tail -1
import torch
from kaggle_secrets import UserSecretsClient
from huggingface_hub import HfApi, snapshot_download
S = UserSecretsClient(); okuma, yazma = S.get_secret("HF_TOKEN"), S.get_secret("HF_WRITE")   # both must be ticked under Add-ons > Secrets
kim = HfApi(token=yazma).whoami(); rol = kim["auth"]["accessToken"]["role"]; print("Hugging Face:", kim["name"], "| yazma izni:", rol)
assert rol != "read", "HF_WRITE must be a token of type 'Write'"
assert torch.cuda.device_count() == 2, "Choose GPU T4 x2 as the accelerator"
os.makedirs("/kaggle/temp", exist_ok=True); open("/kaggle/temp/kim.txt", "w").write(kim["name"])
snapshot_download("BILGEM-AI/Bilge-9B-base", local_dir="/kaggle/temp/Bilge-9B-base", token=okuma)
print("model indi")'''
    YUK = '''import base64, json, os, shutil
from kaggle_secrets import UserSecretsClient
from huggingface_hub import HfApi
P = "/kaggle/temp/paket"
def sakla(n): shutil.move(P, "/kaggle/working/paket"); print(n, "| The package was kept in the notebook output.")
def yukle():
    api = HfApi(token=UserSecretsClient().get_secret("HF_WRITE")); depo = open("/kaggle/temp/kim.txt").read() + "/Taksimdelisi-Bilge-9B-HybridSNN"
    gb = json.load(open(P + "/model.safetensors.index.json"))["metadata"]["total_size"] / 1e9
    s = open("SAYFA.md", encoding="utf-8").read().replace("@BOYUT@", f"{gb:.1f}").replace("@DEPO@", depo); open(P + "/README.md", "w", encoding="utf-8").write(s)
    os.makedirs(P + "/assets", exist_ok=True); open(P + "/assets/comparison.png", "wb").write(base64.b64decode(open("resim.b64").read()))
    assert os.path.exists(P + "/LICENSE") and os.path.exists(P + "/NOTICE"), "Bilge licence files are missing"
    api.create_repo(depo, private=True, exist_ok=True); assert api.model_info(depo).private, "The repository is not private, upload stopped"
    api.upload_folder(folder_path=P, repo_id=depo, commit_message="Bilge-9B weights as a hybrid spiking neural network")
    print("UPLOADED (private): https://huggingface.co/" + depo, f"| {gb:.2f} GB")
if not os.path.exists("PAKET_TAMAM"): sakla("The test failed, nothing was uploaded.")
else:
    try: yukle()
    except Exception as e: sakla("Upload error: " + type(e).__name__ + " " + str(e)[:300])'''
    res = base64.b64encode(open(os.path.join(B, "assets", "comparison.png"), "rb").read()).decode()
    yaz(os.path.join(B, "..", "notebooks", "bilge_convert_test_upload.ipynb"), [IND] + KOD + ["%%writefile SAYFA.md\n" + oku(B, "MODEL_CARD.md"), "%%writefile resim.b64\n" + res] + adimlar("/kaggle/temp/Bilge-9B-base", "--parca 8") + [YUK])
    BEN = IND.split("S = UserSecretsClient()")[0] + '''tok = UserSecretsClient().get_secret("HF_TOKEN")   # must be ticked under Add-ons > Secrets
os.makedirs("/kaggle/temp", exist_ok=True)
snapshot_download("BILGEM-AI/Bilge-9B-base", local_dir="/kaggle/temp/Bilge-9B-base", token=tok)'''
    M, H, S = "/kaggle/temp/Bilge-9B-base", "/kaggle/temp/hazirlik.pt", "e0.8:0.003:0.001/0.0001:0:1:0:0.5"; V = f"--model {M} --veri /kaggle/working --hazirlik {H}"
    yaz(os.path.join(B, "..", "notebooks", "bilge_benchmark.ipynb"), [BEN] + KOD[:7] + ["%%writefile tmmlu.py\n" + oku(K, "tmmlu.py"), P(f"katman.py --model {M} --veri /kaggle/working --R 64 --kayit {H} --yalniz_hazirlik", "1_hazirlik.txt"), P(f"zaman.py {V} --bas 0 --test 16 --soru --deney int8 {S}", "2_snn.txt"), P(f"tmmlu.py {V} --yer 1200 --hangi orijinal,int8,snn_dikkat,snn", "3_turkishmmlu.txt"), P(f"zaman.py {V} --bas 0 --uzunluk 2048 --test 4 --deney int8 {S}", "4_uzun_metin.txt"), P(f"zaman.py {V} --bas 0 --uzunluk 2048 --test 4 --dikkat 5:1:3:0.1 --deney {S}", "5_uzun_metin_attention.txt")])
