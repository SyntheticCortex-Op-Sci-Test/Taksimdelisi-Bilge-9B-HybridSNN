# Taksimdelisi-Bilge-9B-HybridSNN

**Bilge-9B's own weights, moved into a spiking neural network in two days. No training.**

Made by **Baran Akyol** · Built with Bilge — https://bilge.gov.tr/license

[Bilge-9B-base](https://huggingface.co/BILGEM-AI/Bilge-9B-base) is a 9-billion-parameter Turkish/English language model by TÜBİTAK BİLGEM. This repository holds the code that moves its weights into an SNN, the tests, all results, and the full reports.

- **Day 1 (31 December 2026): a hybrid SNN.** The weights are read by spikes; attention scores, softmax, normalization, the gate and the output layer stayed classic. [Download](https://huggingface.co/ScortexLabs/Taksimdelisi-Bilge-9B-HybridSNN) (10.8 GB).
- **Day 2 (1 January 2027): a full SNN.** Every part that had stayed classic now works with spikes. While the model runs, two changing signals are never multiplied. [Download: SClabs-Bilge.FullSNN](https://huggingface.co/ScortexLabs/SClabs-Bilge.FullSNN) (9.7 GB).

📄 **Two-day report:** [English (PDF)](reports/Bilge-9B-SNN_2-Day_Report_EN_Baran-Akyol.pdf) · [Türkçe (PDF)](reports/Bilge-9B-SNN_2-Gun_Rapor_TR_Baran-Akyol.pdf) · [English (Markdown)](reports/REPORT_DAY2_EN.md) · [Türkçe (Markdown)](reports/RAPOR_GUN2_TR.md)

> **Final edits (2 January 2027).** While merging the two reports into one paper, we made final corrections. The reports stay as published; where they differ, the paper is the valid version. The list of changes and the scripts behind the paper's tables and figures are in [`paper/`](paper).

# Day 2: the full SNN

![Every part now spikes; the answers and the energy gain were kept](reports/charts/fig7_en.svg)

| Part | Transformer | Day 1: hybrid SNN | Day 2: full SNN |
| --- | --- | --- | --- |
| Q·K score | multiply and add | classic | **phase-amplitude inner product:** Q and K are read as waves; phases are subtracted, log2 amplitudes added, the cosine read from a table |
| Word order (RoPE) | multiplications that rotate Q and K | classic | adding a constant to the phase |
| Softmax | exponential and division | classic | **binary delay code:** a word that trails fires late |
| Far-away word | read | silent under an optional rule | **two-stage frequency pruning:** if a word trails far behind on the 16 strongest frequencies, its other 48 are not read |
| Normalization (RMSNorm) | square root and division | classic | **energy-scaled threshold:** the firing threshold moves instead of dividing |
| SiLU gate and gate × signal | exponential and two multiplications | classic | two-way delay and log2 addition |
| Word table and output layer | 16-bit, multiplication | 16-bit, multiplication | 8-bit, spiking |

**Results on Bilge-9B.** The three models were measured in the same setup; the reference is the same weights run as a plain 8-bit transformer.

| | 8-bit transformer | Day 1: hybrid | **Day 2: full SNN** |
| --- | --- | --- | --- |
| Answers kept, 385 questions | 385 | 381 | **383** |
| The Turkish ones among them, 135 | 135 | 131 | **134** |
| Quality loss, 256 tokens (rise in perplexity) | 0 | 3.8% (±0.8) | **3.7% (±0.8)** |
| Quality loss, 2,048 tokens | 0 | 3.1% (±0.9) | **3.5% (±0.7)** |
| [TurkishMMLU](https://arxiv.org/abs/2407.12402), 900 hard questions, without / with instruction | 448 / 442 | 439 / 437 | **448 / 423** |
| Arithmetic energy, layers (calculated) | 100 | 40 | **40** |
| Parameters read by spikes | – | 87% | **100%** |

**Use it.** The [model page](https://huggingface.co/ScortexLabs/SClabs-Bilge.FullSNN) has the code. We repeated the questions and texts with the downloaded package itself: it keeps 382 of 385 answers by default and 383 in the fast mode, which writes one token in 0.22 seconds on two T4 GPUs.

**Read these with care**

- The energy is calculated from operation counts, without memory and table reads. Nothing has run on a neuromorphic chip yet.
- In the hard exam, one of the two prompt styles puts the full SNN 19 questions behind the 8-bit model.
- The real time loop, where every spike is processed step by step, was verified on the small model (Qwen3-0.6B) only.
- On a GPU the full SNN takes 1.11 times as long as the plain 8-bit model.
- Others have made language models fully spiking before: LAS, CSND and NEXUS, among others. In our survey of about 20 papers we did not find the Q and K of an existing model read as phase and log2 amplitude without training. The report explains where we differ.
- This work has not been peer reviewed.

# Day 1: the hybrid SNN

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
| TurkishMMLU, 900 hard questions, corrected | not measured again | 49.8% | **48.8%** |

**Correction (1 January 2027).** We first published 46.6%, 45.1% and 45.4% for TurkishMMLU. Those numbers are too low: scores were rounded to 16 bits, so in about 430 of the 900 questions the top options came out equal and the earlier letter was picked. The table now shows the 32-bit measurement. With ties shared equally in the old data, the hybrid is 0.4 points behind the original [−2.0, +1.1], so the conclusion stays the same: no difference could be shown. Random guessing would score 20%.

**Does time really matter?** We kept every spike and shuffled only its timing. The model fell apart, so the information really is carried in time.

![Shuffling only the timing breaks the model](reports/charts/fig3_en.svg)

**What we gained**

- About 92% less arithmetic energy than the original, 60% less than the plain 8-bit version (calculated, memory reads not included)
- 87% of the parameters are read by spikes
- 19% of the neurons stay silent for each word
- 86% of the earlier words can stay silent in attention, 96.5% on 2,048-token text (optional rule, off by default: in the first version of the hard exam it cost 14 to 18 of 900 answers)
- About 40% smaller, thanks to 8-bit weights
- No training and no text: preparation takes about 4 minutes on two T4 GPUs and uses only random tokens from the model's own vocabulary

**Good to know:** the day 1 network is a hybrid. Softmax, normalization, the gate and the output layer still work the classic way. The energy figures are calculated, not measured on a chip, and on an ordinary computer the SNN is slightly slower than the plain 8-bit model.

## Use the day 1 model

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
| [`src/`](src) | The SNNs of both days and all experiments |
| [`package/`](package) | Day 1: converter, checker and the `transformers` model code |
| [`package_full_snn/`](package_full_snn) | Day 2: converter (starts from the published 8-bit hybrid), checker and the `transformers` model code |
| [`notebooks/`](notebooks) | Kaggle notebooks: convert + test + upload, benchmark, small CPU trial |
| [`results/`](results) | Raw outputs of every test; day 2 is in [`results/day2/`](results/day2), with the source of every number in [`KANITLAR.md`](results/day2/KANITLAR.md) (Turkish) |
| [`paper/`](paper) | Scripts that recompute the tables and figures of the paper from the raw outputs, and the list of final edits |
| [`reports/`](reports) | Two-day report and day 1 report in English and Turkish (PDF and Markdown), charts |

Day 2 files in `src/`:

| File | What it does |
| --- | --- |
| `bilge_dalga.py` | The full SNN for Bilge-9B on GPUs. Reads the published 8-bit package |
| `bilge_son_sinav.py`, `bilge_yonergeli.py` | The final exam: texts, questions, TurkishMMLU |
| `elestiri_testi.py` | The two added tests: integer additions, equally silent 8-bit model |
| `bilge_hizli.py` | Writing speed, token by token |
| `kanit_dalga.py` | Proof on the small model: every spike processed step by step gives the same scores |
| `dalga.py`, `dalga2.py`, `dalga3.py` | The wave engine on the small model, step by step |
| `tamsnn.py`, `dongu.py`, `hizli.py` | The first full SNN (with a spiking product), its real loop, and the fast CPU version |
| `esitlik.py` | Recomputes the day 1 exam with ties shared equally |
| `yaris.py`, `tam.py`, `halka.py`, `manifold.py`, `kelime.py`, `kelime_yol.py`, `normsuz.py`, `secim.py` | Ideas tried along the way, including the ones that failed |

Day 1 files in `src/`:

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

File names, option names and printed output are in Turkish. Comments are in English in the day 1 files and in Turkish in the day 2 files.

## Read more

- **Two-day report:** [English (PDF)](reports/Bilge-9B-SNN_2-Day_Report_EN_Baran-Akyol.pdf) · [Markdown](reports/REPORT_DAY2_EN.md) · [Türkçe (PDF)](reports/Bilge-9B-SNN_2-Gun_Rapor_TR_Baran-Akyol.pdf) · [Markdown](reports/RAPOR_GUN2_TR.md)
- **Day 1 only, as first published:** [English (PDF)](reports/Bilge-9B-SNN_Report_EN_Baran-Akyol.pdf) · [Markdown](reports/REPORT_EN.md) · [Türkçe (PDF)](reports/Bilge-9B-SNN_Rapor_TR_Baran-Akyol.pdf) · [Markdown](reports/RAPOR_TR.md). Its TurkishMMLU numbers are corrected in the two-day report.

The reports cover the math, every test, related work and the ideas that failed.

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
