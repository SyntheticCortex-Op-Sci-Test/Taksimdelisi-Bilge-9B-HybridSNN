---
license: other
license_name: bilge-community-1.0
license_link: LICENSE
base_model: BILGEM-AI/Bilge-9B-base
base_model_relation: quantized
language:
- tr
- en
library_name: transformers
pipeline_tag: text-generation
tags:
- snn
- spiking-neural-network
- neuromorphic
- 8-bit
- turkish
- bilge
- custom_code
---

# Taksimdelisi-Bilge-9B-HybridSNN

**Bilge-9B's own weights, moved into a spiking neural network.**

Made by **Baran Akyol** · Built with Bilge — https://bilge.gov.tr/license

This is TÜBİTAK BİLGEM's [Bilge-9B-base](https://huggingface.co/BILGEM-AI/Bilge-9B-base) running on spikes. In a normal model, neurons pass numbers to each other. Here they send small +1 and −1 spikes over time, closer to how a brain works. Strong signals fire early, weak ones fire late.

Nothing was retrained. The knowledge is Bilge's; what changed is how it is computed.

> **New, 1 January 2027: day 2, a full SNN.** The model on this page is day 1, the hybrid. On day 2 the remaining classic parts (Q·K, softmax, normalization, gate, word table and output layer) moved to spikes too. Read the [two-day report](https://github.com/SyntheticCortex-Op-Sci-Test/Taksimdelisi-Bilge-9B-HybridSNN/blob/main/reports/Bilge-9B-SNN_2-Day_Report_EN_Baran-Akyol.pdf) ([Türkçe](https://github.com/SyntheticCortex-Op-Sci-Test/Taksimdelisi-Bilge-9B-HybridSNN/blob/main/reports/Bilge-9B-SNN_2-Gun_Rapor_TR_Baran-Akyol.pdf)). **Download it here: [SClabs-Bilge.FullSNN](https://huggingface.co/ScortexLabs/SClabs-Bilge.FullSNN).**

![Original Bilge compared with the SNN](assets/comparison.png)

## What you get

- **It still knows what Bilge knows.** 268 of the 269 test questions that Bilge answered correctly are still answered correctly.
- **Smaller.** 10.8 GB instead of 18 GB.
- **Far less arithmetic energy, on paper.** The weight computation needs about 92% less energy than in the original, and 60% less than in a plain 8-bit version.
- **Real spikes.** 87% of the parameters are read by spikes. When we kept the spikes but shuffled their timing, the model fell apart: agreement with Bilge dropped from 86% to 9%.
- **Quiet neurons.** About 19% of the neurons stay silent for each word.
- **You can watch it think.** The model can report how many neurons fired in every layer.

| | Original Bilge | 8-bit Bilge | **This model** |
| --- | --- | --- | --- |
| New questions kept | 269 | 268 | **268** |
| Older questions kept | 116 | 116 | **113** |
| Perplexity (lower is better) | 24.15 | 24.05 | **25.12** |
| Arithmetic energy (original = 100) | 100 | 20 | **8** |
| TurkishMMLU, 900 hard questions, corrected | not measured again | 49.8% | **48.8%** |

**Correction (1 January 2027).** This page first showed 46.6%, 45.1% and 45.4% for TurkishMMLU. Those numbers are too low: scores were rounded to 16 bits, so in about 430 of the 900 questions the top options came out equal and the earlier letter was picked. The table now shows the 32-bit measurement. With ties shared equally in the old data, this model is 0.4 points behind the original [−2.0, +1.1], so the conclusion stays the same: no difference could be shown. Random guessing would score 20%.

## Why I made this

The goal was not higher accuracy. I wanted to run the model on spikes **without training it at all** and see how much of what it knows would survive.

In a transformer, every neuron works for every word. Neurons send numbers to each other, and billions of multiplications follow. The brain works differently: neurons talk with electrical pulses, neurons that are not needed stay quiet, and the timing of a pulse carries information too. An SNN imitates this, and Bilge's weights now run this way with zero training.

The main thing expected from SNNs is **energy**. They add instead of multiplying, and not every neuron works all the time. The brain runs on about 20 watts, while today's models want huge GPUs. As neuromorphic chips spread, this method could open the way to running models on phones, robots and small devices without internet. That is the research value for me, and this is only the first step. This model is a hybrid; the full SNN followed the next day.

## What changed inside: transformer and SNN side by side

| Part | Original Bilge (transformer) | This model (hybrid SNN) | What it changes |
| --- | --- | --- | --- |
| Signal between neurons | 16-bit numbers, sent once | +1 and −1 spikes spread over time, strong signals first | Timing carries the information |
| Work on the weights | About 7.9 billion multiplications per word | Additions only, 1.20 for each old multiplication | 60% less arithmetic energy than plain 8-bit |
| Weights | 16 bits | 8 bits, one scale per group of 64 | 18.1 GB → 10.8 GB |
| Which neurons work | All 516,096, for every word | About 19% (98,000) stay silent when their effect would be small | Silent neurons send nothing |
| What silent neurons leave behind | – | A small "resting current", estimated from 64 coordinates | Keeps the meaning when neurons go quiet |
| How long a neuron listens | To everything | A neuron far from its firing point skips the last, weakest spikes | 25% fewer additions |
| Carrying information in attention (V and output) | Numbers | Spikes | Attention moves information with spikes too |
| Far-away words | All of them are read | Optional: 86% stay silent in short texts, 94.5% at 1,024 tokens | Off by default, it cost 14 to 18 of 900 hard answers in the first version of the exam |
| Training or text needed | – | None. Setup took about 4 minutes and used only the model's own vocabulary | |
| Still classic | Softmax, normalization, gate, Q·K, word table, output layer | The same | This is why it is called a hybrid |

## What it could bring on spiking chips

Spiking (neuromorphic) chips work only when a spike arrives. This model is shaped for that:

- **Adding is cheaper than multiplying.** In the energy figures used here, an addition costs about a third of an 8-bit multiply-and-add.
- **Silence is free.** A neuron that does not fire sends nothing, so the chip has nothing to do for it. Here 19% stay quiet for each word.
- **Early exit.** Strong spikes come first, so a neuron can stop listening before the end.
- **Short messages.** What travels between neurons is a spike, not a 16-bit number.
- **Memory next to the neuron.** On these chips the weights sit beside the neurons. That matters, because on ordinary computers moving weights around costs a lot of energy.

**To be clear:** the model has not run on such a chip yet, and the energy numbers are calculated, without memory. Most spiking chips today have only megabytes of memory, so a 10.8 GB model would need many of them or a large board. On a normal computer or GPU you will not see this gain.

## All gains, one by one

"Calculated" means worked out from operation counts or sizes; everything else was measured. "Small model" means the result comes from Qwen3-0.6B, which has the same architecture.

**High**

- **Smaller:** 18.1 GB → 10.8 GB, 40% less (from 8-bit weights).
- **Arithmetic energy:** about 92% less than the original (8-bit and SNN together, calculated).
- **The SNN's own share of that:** 60% less than the same model in 8 bits (calculated).
- **Knowledge kept:** 271 of 271 multiple-choice questions, 268 of 269 open ones.
- **No training:** setup took about 4 minutes.
- **No text:** only the model's own vocabulary was used.
- **Time carries the information:** with the spike timing shuffled, agreement fell from 86% to 9%.
- **Far words go silent (optional):** 86% in short texts, 94.5% in longer ones.

**Medium**

- **Additions instead of multiplications:** 87% of the model's parameters are now read by spikes.
- **Silent neurons:** 19% for each word, about 98,000 neurons.
- **Far neurons leave early:** about 25% fewer additions.
- **Fewer bytes read from memory:** about 40% less than the original (calculated). Compared with plain 8-bit, it is about 20% more.
- **Cheaper word comparison:** down to 0.63 of the work in long texts, with the optional rule.
- **Faster than the original on a PC:** 1.33 times (small model, thanks to 8 bits; plain 8-bit is about 5% faster still).
- **The cost of switching to spikes shrank:** from 17% to 1% (small model, MLP part).
- **Better answer keeping:** from 85% to 96% during development (small model).
- **The gain grew with size:** energy saving over 8-bit was 51% on the small model and 60% on Bilge (calculated).

**Small**

- **Few spikes are enough:** 0.8 to 2.2 per value.
- **A shortcut without the time loop:** 15.5 s → 4.3 s (small model).
- **Resting current:** perplexity 57.0 → 30.3 with a quarter of the neurons open (small model).
- **Protecting sensitive layers:** perplexity 21.3 → 18.1 (small model; tested along the way, not used in this model).
- **Fading tied to closeness:** no extra loss (tested, switched off in this model).
- **Long texts:** the loss stayed at +2.1% (small model, 2,048 tokens).
- **K values fit in 8 bits:** the working memory could be halved later (not done yet).
- **A side finding in the original Bilge:** with 1% of its English neurons switched off, 30 of 100 English sentences continued in Turkish. This is not part of the SNN.

## Quick start

```bash
pip install -U transformers accelerate
```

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

Always start the text with `tokenizer.bos_token`, as above.

**See the spikes:**

```python
model.record_spikes()
model(**inputs)
print(model.stats[0])     # layer 0: share of open neurons, spikes per value
```

**Run the real spike-by-spike loop** (slower, same answer):

```python
model.spike_loop = True
model.config.early_leaving = False
```

**Write faster on a GPU** (every neuron listens to the end; same quality, more additions):

```python
model.config.early_leaving = False
```

**Let far-away words stay silent** (for long texts; off by default, it cost 14 to 18 of 900 answers in the first version of the hard exam):

```python
model.config.silent_words = True
```

## Good to know

- This is a **base model**. It continues your text; it is not a chat assistant.
- It is a **hybrid**: softmax, normalization, the gate and the output layer work the classic way.
- The energy figures are **calculated**, not measured, and do not include memory. They matter most on spiking or in-memory hardware. On an ordinary computer or GPU, expect it to be slower than a plain 8-bit model: on two T4 GPUs it writes about one token per second, or 0.6 seconds per token in the faster mode above.
- It needs `transformers` with `trust_remote_code=True`. It does not open in LM Studio or Ollama.
- Like every language model, it can be wrong or biased. Check important answers.

## Read more

The full story, with the math, every test and what did not work:

- **Two-day report:** [English (PDF)](https://github.com/SyntheticCortex-Op-Sci-Test/Taksimdelisi-Bilge-9B-HybridSNN/blob/main/reports/Bilge-9B-SNN_2-Day_Report_EN_Baran-Akyol.pdf) · [Türkçe (PDF)](https://github.com/SyntheticCortex-Op-Sci-Test/Taksimdelisi-Bilge-9B-HybridSNN/blob/main/reports/Bilge-9B-SNN_2-Gun_Rapor_TR_Baran-Akyol.pdf)
- Day 1 only, as first published: [report in English (PDF)](https://github.com/SyntheticCortex-Op-Sci-Test/Taksimdelisi-Bilge-9B-HybridSNN/blob/main/reports/Bilge-9B-SNN_Report_EN_Baran-Akyol.pdf)
- Yalnızca 1. gün, ilk yayımlanan hâliyle: [rapor, Türkçe (PDF)](https://github.com/SyntheticCortex-Op-Sci-Test/Taksimdelisi-Bilge-9B-HybridSNN/blob/main/reports/Bilge-9B-SNN_Rapor_TR_Baran-Akyol.pdf)
- [Code, tests and raw results on GitHub](https://github.com/SyntheticCortex-Op-Sci-Test/Taksimdelisi-Bilge-9B-HybridSNN)

## About me

I'm **Baran Akyol**. I work on brain-inspired AI. [LinkedIn](https://www.linkedin.com/in/baranakyol)

**[Synthetic Cortex](https://syntheticcortex.dev)** gives local AI models external brain layers: 13 artificial hormones and neurotransmitters, memory, and parallel thinking layers that shape how the model thinks.

**[Generation Network](https://generationnetwork.app)** is the first app built on it, and it runs on your own device. [Download for Android on Google Play](https://play.google.com/store/apps/details?id=app.generationnetwork)

[![Synthetic Cortex intro video](https://img.youtube.com/vi/RGDxVojoVlc/hqdefault.jpg)](https://www.youtube.com/watch?v=RGDxVojoVlc)

*Intro video (in Turkish)*

## License and credits

- **Built with Bilge** — https://bilge.gov.tr/license. The original model is by TÜBİTAK BİLGEM and is shared under the Bilge Community License 1.0. The same license applies here; see `LICENSE` and `NOTICE`.
- **What was changed:** the weights inside the layers were stored in 8 bits, and spike steps, neuron thresholds and a resting current were added. No training was done.
- This is an independent project by Baran Akyol. It has not been approved, tested or endorsed by TÜBİTAK or TÜBİTAK BİLGEM.
