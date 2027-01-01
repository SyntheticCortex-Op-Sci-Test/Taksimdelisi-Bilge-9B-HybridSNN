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

# SClabs-Bilge.FullSNN

📄 **Day 2 paper, full SNN:** [English (PDF)](https://github.com/SyntheticCortex-Op-Sci-Test/Taksimdelisi-Bilge-9B-HybridSNN/blob/main/reports/Bilge-9B-SNN_2-Day_Report_EN_Baran-Akyol.pdf) · [Türkçe (PDF)](https://github.com/SyntheticCortex-Op-Sci-Test/Taksimdelisi-Bilge-9B-HybridSNN/blob/main/reports/Bilge-9B-SNN_2-Gun_Rapor_TR_Baran-Akyol.pdf)

📄 **Day 1 paper, hybrid SNN:** [English (PDF)](https://github.com/SyntheticCortex-Op-Sci-Test/Taksimdelisi-Bilge-9B-HybridSNN/blob/main/reports/Bilge-9B-SNN_Report_EN_Baran-Akyol.pdf) · [Türkçe (PDF)](https://github.com/SyntheticCortex-Op-Sci-Test/Taksimdelisi-Bilge-9B-HybridSNN/blob/main/reports/Bilge-9B-SNN_Rapor_TR_Baran-Akyol.pdf)

*The day 2 paper also contains day 1, with corrections. All four files are in the [`papers`](https://huggingface.co/ScortexLabs/SClabs-Bilge.FullSNN/tree/main/papers) folder of this repository too.*

---

**Bilge-9B's own weights, running as a full spiking neural network. No training.**

Made by **Baran Akyol** · Built with Bilge — https://bilge.gov.tr/license

## Summary

**The aim.** Not higher accuracy. We wanted to take the weights of an existing language model, run them on spikes **without training anything**, and see how much of what the model knows survives.

**Why spikes?** In a transformer every neuron works for every word, sends numbers to the others, and billions of multiplications follow. In the brain, neurons talk with short electrical pulses, neurons that are not needed stay quiet, and the timing of a pulse carries information too. A spiking neural network (SNN) imitates this. What is expected from it is **lower energy**: additions replace multiplications, and not every neuron works all the time. As neuromorphic chips spread, this could help run models on phones, robots and small devices without internet.

**What this is.** TÜBİTAK BİLGEM's [Bilge-9B-base](https://huggingface.co/BILGEM-AI/Bilge-9B-base), a 9-billion-parameter model with a focus on Turkish, with every part moved to spikes. It took two days:

- **Day 1, 31 December 2026: a hybrid.** The weights were read by spikes. Attention scores, softmax, normalization, the gate, the word table and the output layer stayed classic. ([Day 1 model](https://huggingface.co/ScortexLabs/Taksimdelisi-Bilge-9B-HybridSNN))
- **Day 2, 1 January 2027: a full SNN.** Everything that had stayed classic got a spiking counterpart. The biggest change is attention: Q and K are now read as **waves**.

"Full SNN" means one thing here: while the model runs, **two changing signals are never multiplied**. What is left is adding, shifting by powers of two, comparing, and reading fixed tables.

**What came out.** It keeps 383 of the 385 answers its plain 8-bit version knows, 134 of 135 in Turkish. The calculated arithmetic energy is 60% lower, and the file is 9.7 GB instead of 18.1 GB.

**What it is not, yet.** The energy is calculated, not measured on a chip. In one version of a hard exam it is 19 of 900 questions behind the 8-bit model. And other groups have built fully spiking language models before; what we did not find elsewhere is reading the attention of an existing model as waves without training.

![Every part now spikes; the answers and the energy gain were kept](assets/comparison.png)

🔗 **More links**

| | English | Türkçe |
| --- | --- | --- |
| **Papers as web pages** | [Day 2](https://github.com/SyntheticCortex-Op-Sci-Test/Taksimdelisi-Bilge-9B-HybridSNN/blob/main/reports/REPORT_DAY2_EN.md) · [Day 1](https://github.com/SyntheticCortex-Op-Sci-Test/Taksimdelisi-Bilge-9B-HybridSNN/blob/main/reports/REPORT_EN.md) | [2. gün](https://github.com/SyntheticCortex-Op-Sci-Test/Taksimdelisi-Bilge-9B-HybridSNN/blob/main/reports/RAPOR_GUN2_TR.md) · [1. gün](https://github.com/SyntheticCortex-Op-Sci-Test/Taksimdelisi-Bilge-9B-HybridSNN/blob/main/reports/RAPOR_TR.md) |
| **Day 1 model** (hybrid) | [Taksimdelisi-Bilge-9B-HybridSNN](https://huggingface.co/ScortexLabs/Taksimdelisi-Bilge-9B-HybridSNN) | |
| **Open lab notebook**, with start and finish times | [Day 1](https://syntheticcortex.dev/research/istanbul-kedisi/#day-1) · [Day 2](https://syntheticcortex.dev/research/istanbul-kedisi/#day-2) | |
| **Code and raw results** | [GitHub](https://github.com/SyntheticCortex-Op-Sci-Test/Taksimdelisi-Bilge-9B-HybridSNN) | [KANITLAR.md](https://github.com/SyntheticCortex-Op-Sci-Test/Taksimdelisi-Bilge-9B-HybridSNN/blob/main/results/day2/KANITLAR.md), the source of every number |

## Results on Bilge-9B

All three models were measured in the same setup. The reference is the same weights run as a plain 8-bit transformer.

| | 8-bit transformer | Day 1: hybrid | **Day 2: this model** |
| --- | --- | --- | --- |
| Answers kept, 385 questions | 385 | 381 | **383** |
| The Turkish ones among them, 135 | 135 | 131 | **134** |
| Quality loss, 256 tokens (rise in perplexity) | 0 | 3.8% (±0.8) | **3.7% (±0.8)** |
| Quality loss, 2,048 tokens | 0 | 3.1% (±0.9) | **3.5% (±0.7)** |
| TurkishMMLU, 900 hard questions, without / with instruction | 448 / 442 | 439 / 437 | **448 / 423** |
| Arithmetic energy, layers (calculated) | 100 | 40 | **40** |
| Parameters read by spikes | – | 87% | **100%** |
| Size | – | 10.8 GB | **9.7 GB** |

**The package itself was tested too.** The table above comes from the research code. We then repeated the 385 questions and the texts with the model you download here:

| | Default | Early stopping off | Fast mode (early stopping off, `unpack()`) |
| --- | --- | --- | --- |
| Answers kept, 385 questions | 382 | 383 | **383** |
| The Turkish ones, 135 | 133 | 135 | **135** |
| Quality loss, 256 tokens | 3.2% (±0.8) | 3.1% (±0.6) | **2.6% (±0.7)** |
| Quality loss, 2,048 tokens | 3.2% (±0.3) | 2.5% (±0.3) | **2.5% (±0.3)** |
| Time per token, two T4 GPUs | 1.02 s | 0.80 s | **0.22 s** |

Small differences are normal: a value that lies right on a threshold can be rounded to the other side. TurkishMMLU was not repeated with the package.

## What changed inside: transformer, day 1 and day 2

| Part | Transformer | Day 1: hybrid SNN | Day 2: this model |
| --- | --- | --- | --- |
| Signal between neurons | 16-bit number | ±1 spikes spread over time | same |
| Reading the weights | multiplication, 16-bit | addition, 8-bit | same |
| Neuron with little effect | works | silent; a small resting current takes its place | same; the resting current also spikes |
| Neuron far from its firing point | computed to the end | skips the last spikes | same |
| **Q·K score** | multiply and add | classic | **waves:** phases are subtracted, log2 amplitudes added, the cosine is read from a table |
| **Word order (RoPE)** | multiplications that rotate Q and K | classic | **a constant added to the phase** |
| **Far-away word** | read | silent under an optional rule | **two-stage pruning:** if a word trails far behind on the 16 strongest frequencies, its other 48 are not read |
| **Normalization (RMSNorm)** | square root and division | classic | **a shared firing threshold** that moves with the size of the signal |
| Softmax | exponential and division | classic | the strongest word fires first, a word that trails fires late |
| Carrying V | multiplied by the share | V spikes, share multiplied the classic way | V spikes are released with the delay of their word |
| SiLU gate, gate × signal | exponential and two multiplications | classic | two-way delay and log2 addition |
| Word table and output layer | 16-bit, multiplication | 16-bit, multiplication | 8-bit, spiking |
| First token | computed every time | computed every time | computed once and fixed |

### The wave idea in plain words

Bilge's attention heads hold 128 numbers for every word. We read them as 64 waves: each wave has a height (amplitude) and a starting point (phase). When the searching wave (Q) and the identity wave (K) line up, they strengthen each other. When they are out of step, they cancel out. Mathematically this sum is Q·K itself, so the model does not need retraining. The idea of the wave scheme is Baran Akyol's.

### What is new and what is not

In our survey of about 20 papers we did not find these done this way, without training, on an existing language model:

- reading the learned Q and K as phase and log2 amplitude
- turning word order into a constant added to the phase
- dropping a word halfway by looking at its strongest frequencies first
- normalization as a shared firing threshold inside the same time code
- from day 1: early stopping with an error budget, and setting everything up without any text

Spiking language models themselves are not new: LAS, CSND and NEXUS, among others, made large models fully spiking before this work. Delay codes for softmax, log2 addition and CORDIC rotation are known methods too. The [report](https://github.com/SyntheticCortex-Op-Sci-Test/Taksimdelisi-Bilge-9B-HybridSNN/blob/main/reports/Bilge-9B-SNN_2-Day_Report_EN_Baran-Akyol.pdf) lists them and explains where we differ.

## All gains, one by one

"Calculated" means worked out from operation counts or sizes; everything else was measured. "Small model" means Qwen3-0.6B, which has the same architecture. The last column compares day 2 with day 1.

**High**

| Gain | Number | Against day 1 |
| --- | --- | --- |
| No product of two changing signals | 87% → 100% of the parameters are read by spikes; softmax, normalization, gate and Q·K too | new |
| Low arithmetic energy (calculated) | 60% less than the 8-bit transformer, 55% less than an 8-bit model with the same silent neurons, about 92% less than the original | kept |
| Knowledge kept | 383 of 385 answers (99.5%) | 381 |
| Turkish kept | 134 of 135 answers (99.3%) | 131 |
| Every spike can add an 8-bit integer | with the step folded into the weights the loss is 3.8% instead of 3.7% (separate test, not the setting of this package) | new |
| No training, no outside text | setup uses random tokens; the settings were chosen on the small model, also with text written by that model | kept |
| Information is carried in time | with the spike timing shuffled, the small model collapses (loss 2.35 → 16.5) | kept |
| The spike loop is verified | step by step and by formula: score difference 0 (small model, 88 tokens) | now covers every part |
| Smaller | 18.1 GB → 9.7 GB | was 10.8 GB |

**Medium**

| Gain | Number | Against day 1 |
| --- | --- | --- |
| No exponentials, divisions or square roots | softmax, RMSNorm and SiLU use thresholds, delays and tables | new |
| Cheaper attention scores | 267 → 151 additions per head and word, 105 at 2,048 tokens (small model) | new |
| Pruning grows with the text | words read to the end: 71% at 200 tokens, 40% at 2,048 (small model) | new |
| Word order comes for free | the RoPE rotation became one addition | new |
| Silent neurons | 19% for each word, about 98,000 | kept |
| Far neurons leave early | 26% fewer additions | kept |
| Fixed connections | K and V wait in memory as waves and spikes; no synapse has to change while the model runs | new |

**Small**

| Gain | Number | Against day 1 |
| --- | --- | --- |
| Few time steps | at most 14–20 (small model) | kept |
| Finding the phase is cheap | shifts and additions, 0.3% of all work (small model) | new |
| First token is free | computed once and stored | new |
| Varied answers without softmax | pick among the words close to the leader, with a little noise (small model, 4 prompts) | new |

## What it costs

These come from our own design, not from language models in general.

- **Quality is slightly behind the plain 8-bit model:** 3.7% on average, 8.6% on the worst text.
- **Sensitive to how a hard question is asked:** with the instruction prompt, TurkishMMLU is 423 against 442. Without it, 448 against 448.
- **Early stopping adds up on long texts:** 3.5% loss; 2.1% with early stopping off.
- **Weights are read more often:** 1.21 times in the layers, 2.06 times in the output layer. If memory reads are expensive, the energy gain shrinks.
- **Needs fine timing:** the phase clock has 4,096 steps.
- **Some neurons listen to a whole layer:** the energy neuron and the word race have to wait for everyone.
- **Needs small tables:** cosine and fractional powers of two, so a chip needs programmable neurons.
- **On an ordinary GPU it is slower than plain 8-bit,** 1.11 times in our compiled test. SNN gains show up on other hardware.

## The two-day report in detail

### Day 1: from transformer to hybrid

*30 December 2026, 18:47 to 31 December 2026, 15:05 (Istanbul time)*

**Goal.** Take Bilge's weights, read them with spikes, train nothing, and see how much knowledge survives.

**How a spike carries a number.** A neuron loads its signal as a charge. When the charge passes 2/3 it fires +1 or −1, and what is left doubles at the next step. A strong signal therefore fires early and counts more; every later spike counts half as much as the one before. Adding up the spikes gives the signal rounded to a whole number, so a multiplication turns into a few additions.

**What was built**

1. All weights inside the layers were stored in 8 bits and read by these spikes.
2. Neurons whose expected effect is small stay silent. A small resting current, estimated from 64 coordinates, takes their place.
3. A neuron far from its firing point does not wait for the last, weakest spikes. An error budget decides how many it may skip.
4. Thresholds and spike steps were set with random tokens from the model's own vocabulary. No text was used.

**What we measured against the original Bilge**

| | Original | 8-bit | Day 1 hybrid |
| --- | --- | --- | --- |
| New questions kept | 269 | 268 | 268 |
| Older questions kept | 116 | 116 | 113 |
| Perplexity (lower is better) | 24.15 | 24.05 | 25.12 |
| Arithmetic energy (calculated) | 100 | 20 | 8 |
| Size | 18.1 GB | 10.8 GB | 10.8 GB |

When only the timing of the spikes was shuffled, agreement with the original fell from 86% to 9%. The information really is in the timing.

**What was still classic:** Q·K, softmax, normalization, the gate, the word table, the output layer and the first token. That is why day 1 is called a hybrid.

**A mistake we found later.** The first TurkishMMLU scores of day 1 were too low. Scores were rounded to 16 bits, so in about 430 of 900 questions the top options came out equal and the earlier letter was picked. Everything except the original was measured again with 32-bit scores; the table at the top of this page uses the new numbers.

### Day 2: from hybrid to full SNN

*31 December 2026, 18:58 to 1 January 2027, 14:06 (Istanbul time)*

**Goal.** Move every remaining classic part to spikes without losing what day 1 gained.

**How we worked.** Each idea was tried alone on a small model with the same architecture (Qwen3-0.6B, about 15 times smaller). A part passed if the quality loss was at most 5% and at least 95% of the known answers were kept. What passed was combined, the settings were chosen there, and the same engine was moved to Bilge **without changing any setting**.

**What worked, in order** (small model)

| Step | Quality loss | Known answers |
| --- | --- | --- |
| Softmax → delay code | 1.6% | 100% |
| SiLU → two-way delay | 1.4% | 97.1% |
| Both, plus the shared threshold for normalization | 3.2% | 98.6% |
| Everything, together with the day 1 spikes | 3.6% | 100% |
| Q·K → waves | 2.9% | 212 of 217 |
| Finer phase clock and tables | 2.5% | 214 of 216 |

**What did not work, and why**

| Idea | Result | Reason |
| --- | --- | --- |
| Removing Q and K completely | the model collapsed | the information about which word to look at disappears |
| A word map instead of Q and K | collapsed; 5.6% loss even for 10% of the heads | the information does not fit in 64 dimensions |
| Manifolds of neurons and of words | no better than random neighbours | closeness is mutual, attention is one-way |
| Rings (groups of close neurons or words competing) | no measurable effect | the model mixes several words at different strengths |
| Removing normalization completely | 6.8% loss with everything else | errors multiply at the MLP input |
| Counting firing rates | 20% loss at best | the information is in when a neuron fires, not how often |
| One single winning word, or ReLU instead of SiLU | collapsed | a mixture, and the negative side of the gate, are needed |

Two of these still helped. The "close to the leader" part of the ring idea is now used for choosing the last word. And the failure of the manifolds led to the wave scheme, where the searching wave and the identity wave stay apart.

**Two extra tests on Bilge**

- *Can every spike add a plain 8-bit integer?* Yes: the loss went from 3.7% to 3.8%, and 382 instead of 383 answers were kept. On the small model this failed (3.6% → 6.5%).
- *What if the 8-bit model also gets silent neurons and 8-bit signals?* It lost 11.1% on short texts and kept 374 answers. The energy gain against it is 55% instead of 60%. We used a simple 8-bit method; better ones may narrow the gap.

**Proof that the spikes really do this.** On the small model, separate code processed every spike step by step, with only additions, shifts, comparisons and fixed tables. Over 88 tokens the scores were identical to the formula used in the large tests.

### Overall summary

| | Transformer, 8-bit | Day 1 | Day 2 |
| --- | --- | --- | --- |
| Parts that work with spikes | none | reading the weights | all |
| Products of two changing signals | many | Q·K, softmax shares, gate | none |
| Answers kept, of 385 | 385 | 381 | 383 |
| Arithmetic energy (calculated) | 100 | 40 | 40 |
| Hard exam, average of two prompt styles | 445 | 438 | 436 |

- **What was gained on day 2:** the last classic parts are gone, the energy figure of day 1 was kept, and slightly more known answers survived.
- **What was not gained:** in the hard exam no difference from day 1 could be shown, and one prompt style is 19 questions behind the 8-bit model.
- **What is still open:** a run on a real spiking chip, the full time loop on Bilge itself, a side-by-side comparison with LAS or CSND, and independent review.

## What it could bring on spiking chips

Spiking (neuromorphic) chips work only when a spike arrives and keep the weights next to the neurons. This model is a closer fit than the day 1 hybrid:

- **No divider, exponential or multiplier for changing signals is needed.**
- **Connections are fixed.** K, V and the gate signal no longer act as synapses that change at run time.
- **Silence is free.** 19% of the neurons send nothing for each word.
- **Strong signals come first,** so neurons and words can be dropped before the end.

**To be clear:** it has not run on such a chip, and the energy numbers are calculated, without memory and table reads. Memory is the main obstacle: the model needs about 10 GB, an Akida AKD1000 has 8 MB and a Loihi 2 about 25 MB. By memory alone, one board that could hold it is the 48-chip SpiNNaker2 board with 96 GB.

At Synthetic Cortex we also work on ways to run SNNs on ordinary hardware, without waiting for such chips.

## Quick start

```bash
pip install -U transformers accelerate
```

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

name = "ScortexLabs/SClabs-Bilge.FullSNN"
tokenizer = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(name, trust_remote_code=True, dtype=torch.float16, device_map="auto")

text = tokenizer.bos_token + "Türkiye'nin başkenti"
inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(model.device)
print(tokenizer.decode(model.generate(**inputs, max_new_tokens=40)[0], skip_special_tokens=True))
```

Always start the text with `tokenizer.bos_token`, as above.

**Write faster on a GPU** (every neuron listens to the end, and the weights are unpacked to 16 bits; needs about 19 GB):

```python
model.config.early_leaving = False
model.unpack()
```

This is the setting we recommend on a GPU: about 4.5 times faster than the default, and it kept the most answers in our test. Our compiled research code is faster still, 0.083 seconds per token against 0.075 for plain 8-bit.

**See the spikes:**

```python
model.record_spikes()
model(**inputs)
print(model.stats[0])     # layer 0: open neurons, spikes per value, words read to the end
```

**Read every weight with the real spike-by-spike loop** (slower; the answer is the same except for rare rounding differences):

```python
model.spike_loop = True
```

**Always pick the strongest neuron** (by default the model picks among the words close to the leader):

```python
model.generate(**inputs, max_new_tokens=40, do_sample=False)
```

## Good to know

- This is a **base model**. It continues your text; it is not a chat assistant.
- On a GPU or CPU, the result of the spikes is computed directly with matrix products. The numbers are the same, but the energy gain does not appear there.
- The full time loop, with every part processed step by step, was verified on the small model only. In this package, `spike_loop` covers the reading of the weights and the rotating neurons that find the phases.
- It needs `transformers` with `trust_remote_code=True`. It does not open in LM Studio or Ollama.
- This work has not been peer reviewed.
- Like every language model, it can be wrong or biased. Check important answers.

## About me

I'm **Baran Akyol**, AI Research Engineer. I work on brain-inspired AI. [LinkedIn](https://www.linkedin.com/in/baranakyol)

**[Synthetic Cortex](https://syntheticcortex.dev)** gives local AI models external brain layers: 13 artificial hormones and neurotransmitters, memory, and parallel thinking layers that shape how the model thinks.

**[Generation Network](https://generationnetwork.app)** is the first app built on it, and it runs on your own device. [Download for Android on Google Play](https://play.google.com/store/apps/details?id=app.generationnetwork)

[![Synthetic Cortex intro video](https://img.youtube.com/vi/RGDxVojoVlc/hqdefault.jpg)](https://www.youtube.com/watch?v=RGDxVojoVlc)

*Intro video (in Turkish)*

## License and credits

- **Built with Bilge** — https://bilge.gov.tr/license. The original model is by TÜBİTAK BİLGEM and is shared under the Bilge Community License 1.0. The same license applies here; see `LICENSE` and `NOTICE`.
- **What was changed:** all weights were stored in 8 bits, and spike steps, thresholds, wave settings, a fixed first token and a resting current were added. No training was done.
- This is an independent project by Baran Akyol. It has not been approved, tested or endorsed by TÜBİTAK or TÜBİTAK BİLGEM.
