# Taksimdelisi-Bilge-9B-HybridSNN

**Bilge-9B's own weights, moved into a spiking neural network. No training.**

Made by **Baran Akyol** · Built with Bilge — https://bilge.gov.tr/license

[Bilge-9B-base](https://huggingface.co/BILGEM-AI/Bilge-9B-base) is a 9-billion-parameter Turkish/English language model by TÜBİTAK BİLGEM. This repository holds the code that moves its weights into a hybrid SNN, the tests, all results, and the full report.

![Original Bilge versus the SNN](reports/charts/fig1_en.svg)

## What changes inside the model

| | Before: transformer | Now: hybrid SNN |
| --- | --- | --- |
| What neurons send | Numbers, all at once | Small +1 / −1 spikes, spread over time |
| Where the information is | In the size of the number | In the timing of the spikes: strong signals fire early, weak ones late |
| Main operation | Multiplication | Addition |
| Which neurons work | All of them, for every word | Neurons with little effect stay silent |
| Fine details | Computed for every neuron | A neuron far from its firing point does not wait for the last spikes |

The knowledge is Bilge's and is not retrained. What changes is how it is computed.

![One layer of the hybrid SNN](reports/charts/fig5_en.svg)

## Results on Bilge-9B

| | Original | 8-bit | **Hybrid SNN** |
| --- | --- | --- | --- |
| Known answers kept, new questions | 269 | 268 | **268** |
| Known answers kept, older questions | 116 | 116 | **113** |
| Perplexity (lower is better) | 24.15 | 24.05 | **25.12** |
| Same next word as the original | 100% | 92% | **84%** |
| Arithmetic energy (original = 100, calculated) | 100 | 20 | **8** |
| Size | 18.1 GB | 10.8 GB | **10.8 GB** |
| [TurkishMMLU](https://arxiv.org/abs/2407.12402), 900 hard questions | 46.6% | 45.1% | **45.4%** |

**These exam questions are hard for Bilge itself.** The original model gets 481 of the 900 wrong, more than half. The SNN gets 491 wrong, and 426 of those (87%) are questions the original gets wrong too. The 1.1-point gap is within measurement noise (±2.4). Random guessing would score 20%.

![In the hard exam the SNN is very close to the original](reports/charts/fig6_en.svg)

**Does time really matter?** We kept every spike and shuffled only its timing. The model fell apart, so the information really is carried in time.

![Shuffling only the timing breaks the model](reports/charts/fig3_en.svg)

**What we gained**

- About 92% less arithmetic energy than the original, 60% less than the plain 8-bit version (calculated, memory reads not included)
- 87% of the parameters are read by spikes
- 19% of the neurons stay silent for each word
- 86% of the earlier words can stay silent in attention, 96.5% on 2,048-token text (optional rule, off by default: it cost 18 of 900 answers in the hard exam)
- About 40% smaller, thanks to 8-bit weights
- No training and no text: preparation takes about 4 minutes on two T4 GPUs and uses only random tokens from the model's own vocabulary

**Good to know:** the network is a hybrid. Softmax, normalization, the gate and the output layer still work the classic way. The energy figures are calculated, not measured on a chip, and on an ordinary computer the SNN is slightly slower than the plain 8-bit model.

## Use the model

Download it from Hugging Face: **[ScortexLabs/Taksimdelisi-Bilge-9B-HybridSNN](https://huggingface.co/ScortexLabs/Taksimdelisi-Bilge-9B-HybridSNN)** (10.8 GB).

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

name = "ScortexLabs/Taksimdelisi-Bilge-9B-HybridSNN"
tokenizer = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(name, trust_remote_code=True, dtype=torch.bfloat16, device_map="auto")

text = tokenizer.bos_token + "Türkiye'nin başkenti"
inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(model.device)
print(tokenizer.decode(model.generate(**inputs, max_new_tokens=40)[0], skip_special_tokens=True))
```

Watch the spikes:

```python
model.record_spikes()
model(**inputs)
print(model.stats[0])     # layer 0: share of open neurons, spikes per value
```

## Do it yourself

You need access to Bilge-9B-base on Hugging Face (accept its license there). A smaller model with the same architecture, `Qwen/Qwen3-0.6B`, works on a CPU and is good for a first try.

```bash
pip install -r requirements.txt
cd src
M=path/to/model; C=.cache; H=$C/prep.pt; mkdir -p $C

python katman.py --model $M --veri $C --R 64 --kayit $H --yalniz_hazirlik          # 1. text-free preparation
python zaman.py  --model $M --veri $C --hazirlik $H --soru \
       --deney int8 e0.8:0.003:0.001/0.0001:0:1:0:0.5                              # 2. quality and question test
python zaman.py  --model $M --veri $C --hazirlik $H --test 1 --denetim \
       --deney e0.8:0.003:0.001/0.0001                                             # 3. real spike loop, shuffled timing
python tmmlu.py  --model $M --veri $C --hazirlik $H --hangi orijinal,int8,snn      # 4. TurkishMMLU

cd ../package
python donustur.py --model $M --veri ../src/$C --hazirlik ../src/$H --cikti ../my-snn-model   # 5. write the 8-bit package
```

Or run the ready notebooks on Kaggle (GPU T4 x2): see [`notebooks/`](notebooks).

## What is in here

| Folder | Contents |
| --- | --- |
| [`src/`](src) | The SNN itself and all experiments |
| [`package/`](package) | Converter, checker and the `transformers` model code |
| [`notebooks/`](notebooks) | Kaggle notebooks: convert + test + upload, benchmark, small CPU trial |
| [`results/`](results) | Raw outputs of every test |
| [`reports/`](reports) | Full report in English and Turkish (PDF and Markdown), charts |

Main files in `src/`:

| File | What it does |
| --- | --- |
| `zaman.py` | The time code, early leaving of far neurons, operation and energy count |
| `dikkat.py` | Silent far-away words in attention |
| `snn_bilge.py` | Which neurons open, resting current, spike size, 8-bit weights |
| `katman.py` | Preparation without text |
| `hibrit_snn.py`, `bilge_yol.py` | Model loading and the forward pass |
| `soru.py`, `tmmlu.py` | Question tests and TurkishMMLU |
| `uret.py`, `cekirdek_hizli.py` | Sentence generation and the fast CPU kernel |
| `dil_noron.py`, `dil_degistirme.py` | Language neurons |
| `kapi.py`, `yakinlik.py`, `merkez.py`, `eksen.py`, `agirlik_yolu.py`, `sozluk_yolu.py`, `dinlenme.py`, `silme.py`, `hiz2.py` | Ideas tried along the way, including the ones that did not work |
| `opt125m/` | The very first experiments on OPT-125M |

File names, option names and printed output are in Turkish; comments are in English.

## Read more

- [Report in English (PDF)](reports/Bilge-9B-SNN_Report_EN_Baran-Akyol.pdf) · [Markdown](reports/REPORT_EN.md)
- [Rapor, Türkçe (PDF)](reports/Bilge-9B-SNN_Rapor_TR_Baran-Akyol.pdf) · [Markdown](reports/RAPOR_TR.md)

The report covers the math, every test, related work and the ideas that failed.

## About me

I'm **Baran Akyol**. I work on brain-inspired AI. [LinkedIn](https://www.linkedin.com/in/baranakyol)

**[Synthetic Cortex](https://syntheticcortex.dev)** gives local AI models external brain layers: 13 artificial hormones and neurotransmitters, memory, and parallel thinking layers that shape how the model thinks.

**[Generation Network](https://generationnetwork.app)** is the first app built on it, and it runs on your own device. [Download for Android on Google Play](https://play.google.com/store/apps/details?id=app.generationnetwork)

[![Synthetic Cortex intro video](https://img.youtube.com/vi/RGDxVojoVlc/hqdefault.jpg)](https://www.youtube.com/watch?v=RGDxVojoVlc)

*Intro video (in Turkish)*

## License and credits

- **Code:** Apache License 2.0, see [`LICENSE`](LICENSE). Copyright 2026 Baran Akyol.
- **Built with Bilge** — https://bilge.gov.tr/license. Bilge-9B-base is by TÜBİTAK BİLGEM and is shared under the Bilge Community License 1.0. Model weights made with this code fall under that license. No weights are stored in this repository.
- This is an independent project by Baran Akyol. It has not been approved, tested or endorsed by TÜBİTAK or TÜBİTAK BİLGEM.
