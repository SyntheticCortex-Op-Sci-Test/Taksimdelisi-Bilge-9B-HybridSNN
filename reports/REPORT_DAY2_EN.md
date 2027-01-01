# Moving Bilge-9B onto spikes without training: from hybrid to full SNN in two days

**Baran Akyol**, AI Research Engineer · [syntheticcortex.dev](https://syntheticcortex.dev) · [LinkedIn](https://www.linkedin.com/in/baranakyol) · 1 January 2027

> Page numbers refer to the [PDF](Bilge-9B-SNN_2-Day_Report_EN_Baran-Akyol.pdf), which also contains the day 1 report.

## Aim

The aim of this work is not higher accuracy. It is to take the weights of an existing language model, move them into a spiking neural network (SNN) **without any training**, and see how much of what the model knows survives.

In a transformer, every neuron works for every word. Neurons send numbers to each other, and billions of multiplications follow. The human brain works differently: neurons talk with electrical pulses, neurons that are not needed stay quiet, and the timing of a pulse carries information too. An SNN imitates this.

The main gain expected from SNNs is **energy**. Additions replace multiplications, and not every neuron works all the time. The brain runs on about 20 watts, while today’s language models want large GPUs. As neuromorphic chips spread, this route could help run models on phones, robots and small devices without internet. That is where the research value lies, and this is only a first step.

The model we moved is [Bilge-9B-base](https://huggingface.co/BILGEM-AI/Bilge-9B-base), a 9-billion-parameter model by TÜBİTAK BİLGEM with a focus on Turkish. Ideas were first tried on a model with the same architecture, about 15 times smaller, and then measured on Bilge. In this report **“small model”** always means Qwen3-0.6B; what it is and why we started there is on page 8.

## The two days in short

- **Day 1 (31 December 2026): a hybrid SNN.** The weights were read by spikes; softmax, normalization, the gate, Q·K, the word table and the output layer stayed classic. The full report is included in this document and starts on **page 20**. Corrections to it and two added tests are on **page 18**.
- **Day 2 (1 January 2027): a full SNN.** This is the new content. Every part that had stayed classic got a spiking counterpart, above all Q·K, now computed as waves (phase and amplitude). The lab notes start on **page 7** and the mathematics on **page 12**.

“Full SNN” here means one thing: while the model runs, **two changing signals are never multiplied**. What remains is addition, shifting by powers of two, comparison, and reading fixed tables prepared in advance.

## Transformer, day 1 and day 2 side by side

| Part | Transformer | Day 1: hybrid SNN | Day 2: full SNN |
| --- | --- | --- | --- |
| Signal between neurons | 16-bit number | ±1 spikes spread over time | same |
| Reading the weights | multiplication, 16-bit | addition, 8-bit | same |
| Neuron with little effect | works | silent below the impact threshold; a 64-dimensional linear correction (resting current) takes its place | same; the correction also spikes |
| Neuron far from its gate point | computed to the end | error-budgeted early stopping: it skips the last spikes | same |
| Q·K score | multiply and add | classic | **phase-amplitude inner product:** phases are subtracted, log2 amplitudes added, the cosine read from a table |
| Word order (RoPE) | multiplications that rotate Q and K | classic | adding a constant to the phase |
| Softmax | exponential and division | classic | **binary delay code:** a word that trails fires late, with effect 2<sup>−τ</sup> |
| Carrying V | multiplied by the share | V spikes, share multiplication classic | V spikes are released with delay τ |
| Far-away word | read | silent under an optional rule | **two-stage frequency pruning:** if a word trails far behind on the 16 strongest frequencies, its other 48 are not read |
| Normalization (RMSNorm) | square root and division | classic | **energy-scaled threshold:** spikes find the sum of squares; the firing threshold moves instead of dividing |
| SiLU gate and gate × signal | exponential and two multiplications | classic | two-way delay and **log2 addition** |
| Word table and output layer | 16-bit, multiplication | 16-bit, multiplication | 8-bit, spiking |
| First token | computed every time | computed every time | computed once and fixed |
| Choosing the last word | softmax and sampling | softmax and sampling | highest charge; optionally a noisy pick inside a threshold ring |

### What the new names mean

- **Phase-amplitude inner product.** Q and K are written as waves at 64 frequencies: the height of a wave is its amplitude, its starting point is its phase. Waves in phase reinforce each other, waves in opposite phase cancel out. Mathematically, the sum of this interaction is Q·K itself, so no retraining is needed.
- **Binary delay code.** The word with the highest score fires first. Trailing it by `ln 2 ≈ 0.69` points halves a word’s share, which is the same as firing one step later.
- **Two-stage frequency pruning.** The 16 strongest frequencies are enough to tell that a word is irrelevant. If so, its other 48 frequencies are never looked at. The longer the text, the more words are dropped.
- **Energy-scaled threshold.** Normalization divides a signal by its size. Here the signal is not divided: one neuron collects the size (the sum of squares) and raises everyone’s firing threshold by that amount. The result is the same, without a division.
- **log2 addition.** Adding the log2 of two numbers is the same as multiplying them. This turns the product of gate and signal into an addition.
- **Error-budgeted early stopping** and the **impact threshold** come from day 1: pages 31 and 30.

## Main results: Bilge-9B

Three models were measured for the first time **in the same setup**: same texts, same questions, same run. The reference is the same weights run as a plain 8-bit transformer.

![Bilge-9B: 8-bit transformer, day 1 hybrid and day 2 full SNN](charts/fig7_en.svg)

| Measure | 8-bit transformer | Day 1: hybrid | Day 2: full SNN |
| --- | --- | --- | --- |
| Answers kept, 385 questions | 385 | 381 | **383** |
| The Turkish ones among them, 135 | 135 | 131 | **134** |
| Quality loss, 256 tokens | 0 | 3.8% (±0.8) | **3.7% (±0.8)** |
| Quality loss, 2,048 tokens | 0 | 3.1% (±0.9) | **3.5% (±0.7)** |
| TurkishMMLU, 900 hard questions (two prompt styles) | 448 / 442 | 439 / 437 | **448 / 423** |
| Additions per multiplication (layers) | | 1.20 | **1.21** |
| Arithmetic energy, layers (calculated) | 100 | 40 | **40** |
| Parameters read by spikes | | 87% | **100%** |

Quality loss is the rise in perplexity; lower is better. The 8-bit model is very close to the original: in the day 1 measurement it kept 268 of the 269 new questions the original knew (page 24). The original Bilge was not measured again in this setup.

**In short:** every part that had stayed classic now runs on spikes. The known answers and the 60% energy gain are still there, and three more Turkish answers were kept. In the hard exam no difference from day 1 could be shown; with one of the two prompt styles it was 19 questions behind the 8-bit model.

**Read these results with four limits in mind**
- The energy figure is not a battery measurement. It is calculated from operation counts and leaves out memory and table reads.
- The model has not run on a real SNN chip yet.
- The real time loop, where every spike is processed step by step, was verified only on the small model.
- Other work has made language models fully spiking too. What this one adds, and where it differs, is on page 15.

## Advantages

The levels are our own judgement, based on the size of the effect and the evidence. “Small” means Qwen3-0.6B. The last column shows what changed from day 1 to day 2: ▲ better, ＝ kept, ▼ worse, ★ new.

### High

| Advantage | Number | Type | Day 2 |
| --- | --- | --- | --- |
| Two changing signals are never multiplied at run time | Parameters read by spikes: 87% → 100%, and softmax, normalization, gate and Q·K too | method | ★ |
| Low arithmetic energy | 60% less than the 8-bit transformer, 55% less than an 8-bit model that silences the same neurons, about 92% less than the original | calculated | ＝ |
| Every spike adds an 8-bit integer | On Bilge, with the step folded into the weight, the loss went from 3.7% to 3.8%, so it did not change; on the small model it rose to 6.5% (page 18) | measured | ★ |
| Less loss than a transformer with 8-bit signals | 3.7% against 11.9% (with a simple 8-bit method) | measured | ★ |
| Known answers are kept | 383 of the 385 answers the 8-bit model knows, on Bilge (99.5%) | measured | ＝ |
| Turkish knowledge is kept | 134 of 135 Turkish answers (99.3%); the day 1 hybrid kept 131 in the same measurement | measured | ▲ |
| No training and no text needed | Setup uses random tokens; for the day 2 settings of the small model, also text written by the model itself | method | ＝ |
| Information is carried in spike timing | With spike timing shuffled the model collapses (small: loss 2.35 → 16.5; day 1 on Bilge: agreement 86% → 9%) | measured | ＝ |
| The spike loop is verified | Score difference 0 between the step-by-step loop and the formula (small, 88 tokens) | measured | ▲ now covers every part |
| Small model size | 18.1 GB → 9.7 GB (10.8 GB on day 1); the word table and output are 8-bit now too | measured | ▲ |

### Medium

| Advantage | Number | Type | Day 2 |
| --- | --- | --- | --- |
| No exponentials, divisions or square roots | Softmax, RMSNorm and SiLU all use thresholds, delays and tables | method | ★ |
| Q·K got cheaper | Small model: 267 → 151 additions per head and word, 105 at 2,048 tokens | measured | ★ |
| Pruning grows with text length | Small model: words read to the end, 71% at 200 tokens, 40% at 2,048 | measured | ★ |
| Word order comes for free | The RoPE rotation became adding a number to the phase | method | ★ |
| Neurons stay silent | 19% for each word on Bilge, about 98,000 neurons | measured | ＝ |
| Far neurons leave early | Additions on Bilge 1.63 → 1.21, 26% fewer | measured | ＝ |
| Quality can improve without extra additions | Phase clock from 1,024 to 4,096 steps and finer threshold tables: deviation on the small model 0.050 → 0.030 | measured | ★ |
| No changing synapses needed | The phase and amplitude of K and the spikes of V wait in memory; connections are fixed | method | ★ |
| Speed close to plain 8-bit | Bilge on a GPU: 82.8 ms against 74.5 ms; small model on a laptop: 46.8 ms against 41.0 ms | measured | ▼ from 1.05 to 1.11–1.14 times |

### Small

| Advantage | Number | Type | Day 2 |
| --- | --- | --- | --- |
| Varied answers without softmax | Threshold ring and a little noise: variety 0% → 75% without the text falling apart (small, 4 prompts) | measured | ★ |
| Few time steps are enough | At most 14–20 on the small model | measured | ＝ |
| Finding the phase is cheap | A 10-step rotation with shifts and additions only; 0.3% of all work (small) | measured | ★ |
| The first token is free | Computed once and stored | method | ★ |
| Very small package (small model) | 1.50 GB → 0.64 GB | measured | ▲ |
| A clipped signal was fixed | A 16-bit limit left from day 1 cut the first word’s signal by 42% | measured | ▲ |

All day 1 advantages: page 22.

## Disadvantages

Only the costs that come from **our own architecture** are listed here; problems shared by every language model are left out.

| Disadvantage | Size | Why? | Day 2 |
| --- | --- | --- | --- |
| Quality is slightly behind the 8-bit transformer | 3.7% on Bilge; at most 8.6% on a single text | Spike steps and tables add rounding | ＝ |
| Word choices sometimes differ | Same token 88% | When scores are close, a small shift changes the choice | ＝ |
| Sensitive to how the question is worded in the hard exam | TurkishMMLU with an instruction: 423 against 442; without it: 448 against 448 | When options score close together, a small shift changes the choice; why it shows with this wording is not known | newly measured |
| Early stopping collects error on long texts | Loss 3.5%; 2.1% with early stopping off | The error of the skipped last spikes adds up | ＝ 3.1% on day 1, within the noise |
| Slightly slower than plain 8-bit | 1.11–1.14 times | Many small extra operations; this hardware is not built for spikes | ▼ |
| Weights are read more often | 1.21 times in the layers, 2.06 in the output layer | One value sends several spikes; if memory is expensive, the energy gain shrinks | ＝ |
| Time must be measured finely | A phase clock with 4,096 steps | Quality comes from timing precision; a chip needs latency or a precise clock | ▼ new cost |
| Some neurons listen to a whole layer | One energy neuron and one word race per layer and head | The scale and the leading word are unknown until everyone has fired | ▼ new cost |
| Neurons must read tables | Cosine and fractional powers of two | A simple integrate-and-fire neuron is not enough; a programmable chip is needed | ▼ new cost |
| Sensitive to rounding | On the small model, a one-in-a-million change can alter 12–16% of the words | A threshold on the edge affects a whole head; quality stays the same, the text differs | newly measured |

---

# Day 2 lab notes

For first-time readers: how a spike carries a number is explained in day 1 (page 29). Everything here builds on it.

## Rules

The criteria were written before the tests:

- **A part passes** if the quality loss is at most 5% and at least 95% of the answers the model knew are kept.
- **A rule works** if it beats its random counterpart by more than the measurement noise.
- **Settings** were chosen on the small model, on texts outside the exams. Nothing was changed for Bilge.
- Failed attempts are reported too.

Values after ± are two standard errors of the mean.

## Benchmark: Bilge-9B

Two T4 GPUs. Short texts: 24 pieces × 256 tokens. Long texts: 6 pieces × 2,048 tokens, second half scored. The “new” and “old” questions are the two sets from day 1 (page 24). Details of the first table:

| Measure | 8-bit | Day 1 hybrid | Full SNN, early stopping on | Full SNN, early stopping off |
| --- | --- | --- | --- | --- |
| Perplexity, short / long | 23.47 / 15.39 | | | |
| Loss, short texts | 0 | 3.8% (±0.8) | 3.7% (±0.8) | 3.2% (±0.5) |
| Worst short text | | 9.6% | 8.6% | 5.9% |
| Loss, long texts | 0 | 3.1% (±0.9) | 3.5% (±0.7) | 2.1% (±0.6) |
| Same token, short / long | | 88% / 89% | 88% / 88% | 89% / 90% |
| New questions, kept | 268 | 268 | 267 | 267 |
| Old questions, kept | 117 | 113 | 116 | 117 |
| Turkish ones, new / old | 76 / 59 | 76 / 55 | 76 / 58 | 76 / 59 |
| TurkishMMLU, without / with instruction | 448 / 442 | 439 / 437 | 448 / 423 | 437 / 425 |
| Additions per multiplication (layers) | | 1.20 | 1.21 | 1.63 |
| Same, output layer | | classic | 2.06 | 2.06 |
| Arithmetic energy, layers (calculated) | 1 | 0.40 | 0.40 | 0.54 |
| Open neurons | 100% | 81% | 81% | 81% |

With the output layer included, the energy is about 0.42 of the 8-bit transformer.

### How to read TurkishMMLU

900 questions with five examples, asked with two prompt styles: without an instruction, and with one at the start asking for the correct answer (the day 1 style). Random guessing gives 20%. Ranges are 95% intervals of the difference on the same questions.

| Difference from the 8-bit model, points | Without instruction | With instruction | Both together |
| --- | --- | --- | --- |
| Day 1 hybrid | −1.0 [−2.9, +0.9] | −0.6 [−2.7, +1.5] | −0.8 [−2.5, +0.9] |
| **Full SNN, day 2** | **0.0 [−1.9, +1.9]** | **−2.1 [−4.3, 0.0]** | **−1.1 [−2.7, +0.6]** |

- No difference between the full SNN and the hybrid could be shown: −0.3 points [−1.7, +1.2].
- With the instruction there is a borderline drop. Giving only the better style would be misleading, so both are here.
- Even where the totals are close, the answers are not identical: the full SNN kept 91.3% (without) and 86.9% (with instruction) of the 8-bit model’s correct answers. For the hybrid these are 90.8% and 88.9%.

### Writing speed, Bilge-9B

| Model | Per token | Against plain 8-bit |
| --- | --- | --- |
| Plain 8-bit transformer | 74.5 ms | 1 |
| **Full SNN, day 2** | **82.8 ms** | **1.11 times** |

Two T4 GPUs, median of 12 measurements, same code layout; early stopping is off because it does not reduce work on a GPU. The package published on day 1 needed about 600 ms per token in its fast mode; most of the difference comes from newly written code.

### The downloadable package

The full SNN is on Hugging Face as [SClabs-Bilge.FullSNN](https://huggingface.co/ScortexLabs/SClabs-Bilge.FullSNN). The tables above were measured with the research code; we repeated the same questions and texts with the downloaded package itself:

| Package, 9.7 GB | Default | Early stopping off | Fast mode |
| --- | --- | --- | --- |
| Answers kept, 385 questions | 382 | 383 | 383 |
| The Turkish ones, 135 | 133 | 135 | 135 |
| Loss, short / long texts | 3.2% / 3.2% | 3.1% / 2.5% | 2.6% / 2.5% |
| Time per token | 1.02 s | 0.80 s | 0.22 s |

Small differences come from values that lie right on a threshold and are rounded to the other side. TurkishMMLU was not repeated with the package. The fast mode needs about 19 GB of GPU memory.

## From the small model to Bilge

The **small model** is Qwen3-0.6B, an open model by Alibaba: 0.6 billion parameters, 28 layers, 1.5 GB. It has the same architecture as Bilge, so attention, normalization and the gate work the same way; Bilge is about 15 times larger. Because it runs on a laptop, an idea can be tested in minutes. Its weak side is Turkish: it knows 46 of 79 Turkish questions, Bilge 76.

The path we followed:

1. Each idea was tried on its own on the small model, and the failures were dropped there.
2. What worked was combined, and the settings were chosen there.
3. The real time loop was verified there.
4. The same engine was moved to Bilge **without changing any setting**.
5. Both models took the same exam:

| Full SNN, early stopping on | Small model (0.6B) | Bilge (9B) |
| --- | --- | --- |
| Quality loss, short texts | 2.0% (±1.1) | 3.7% (±0.8) |
| Quality loss, long texts | 1.9% (±0.8) | 3.5% (±0.7) |
| Answers kept | 263/274 (96.0%) | **383/385 (99.5%)** |
| Turkish ones | 54/61 (88.5%) | **134/135 (99.3%)** |
| Additions per multiplication | 1.45 | **1.21** |
| Energy against 8-bit (calculated) | 52% less | **60% less** |
| Silent neurons | 13% | **19%** |

**What changed with size?** Knowledge was kept better, most clearly in Turkish: the small model only just knew its Turkish answers, so a small shift could overturn them, and on Bilge this almost disappeared. The energy gain grew too, because more neurons stay silent on Bilge and far neurons leave earlier. The price is a slightly higher loss in perplexity.

Day 1 timings of the small model are on page 27.

## What worked, in order

These numbers come from the small model. In each row only that part changed.

| Attempt | Quality loss | Known answers | Verdict |
| --- | --- | --- | --- |
| Softmax → binary delay code, no division | 1.6% (±1.6) | 100% (70 questions) | ✅ |
| SiLU → two-way delay | 1.4% (±1.3) | 97.1% | ✅ |
| Both + energy-scaled threshold | 3.2% (±1.1) | 98.6% | ✅ |
| Picking the last word by highest charge | 0 | 100% | ✅ |
| Everything, together with the day 1 spikes | 3.6% (±2.0) | 100% | ✅ |
| Q·K → phase-amplitude inner product, 1,024-step clock | 2.9% (±0.9), 24 texts | 212/217 | ✅ |
| Two-stage frequency pruning | included above | | ✅ additions 267 → 151 |
| Finer phase clock and tables | 2.5% (±0.9), 24 texts | 214/216 | ✅ no extra additions |

### How fine must the phase clock be?

![A finer phase clock brings the deviation down to the level of the product](charts/fig9_en.svg)

Deviation is how far the model’s prediction moves from the plain 8-bit model (KL, lower is better). At 1,024 steps the phase method reaches the level of the spiking product. When phases are shuffled between words, the deviation jumps to 9.8 and the model collapses: the phase really carries the relation.

### How bold can the pruning be?

| Limit (how far behind the leader) | Additions per word and head | Quality loss |
| --- | --- | --- |
| No pruning | 192 | 1.8% |
| **9 points (chosen)** | **151** | unchanged (measured on other texts) |
| 7 points | 116 | 3.9% |
| 5 points | 84 | 19% |
| 3 points | 65 | 120% |

### The choice between energy and accuracy

With early stopping off, half and full, the small model kept 42, 38 and 40 Turkish answers. There is no steady drop: the small model only just knows its Turkish answers (the right one leads by a median of 1.2 points, against 3.7 for other questions). On Bilge, where the lead is larger, the same rule changed only one of 135 Turkish answers.

## Ideas that failed, and why

| Idea | What happened? | Why did it fail? |
| --- | --- | --- |
| Removing Q and K completely | The model collapsed | The information about which word to look at disappears |
| A 64-dimensional word map instead of Q and K | Collapsed in all layers; 5.6% loss even for 10% of the heads | Even the real Q and K, computed from 64 dimensions, lose 280%; the information does not fit |
| A manifold of neurons | No better than random friends | Only 2 of 28 layers show a clear surface; friendships change with the text |
| A manifold of words | Error 0.335, against 0.316 for random paths | The surface exists, but closeness is mutual while attention is one-way: what searches and what is found are different things |
| Ring rule (close groups competing), for neurons and in attention | No measurable effect | Focus shifts in at most 1% of choices; the model wants to mix several words at different strengths |
| Removing normalization completely | Worked alone at the attention input (1.0%), 6.8% with everything else | The first word’s signal is 200–500 times the typical one; at the MLP input errors multiply |
| Counting firing rates | 20% loss at best | The information is in when a neuron fires, not how often |
| A single winning word | Collapsed | Same reason: a mixture is needed |
| ReLU instead of SiLU | Collapsed | The negative side of the gate carries information too |
| Deciding early stopping 8 steps ahead | Deviation 0.042 → 0.046 | The spikes needed for the decision have not arrived yet |

Two lessons followed. The “close to the leader” part of the ring rule did work, not for neurons but **for choosing the last word**. And the failure of the manifold moved the search from closeness to **phase interaction**, which keeps the searching wave and the identifying wave apart.

## Mistakes we made

- **The shortcut and the real loop did not match at first.** On the same model, 20% of the words differed. We guessed the cause wrongly twice. The real one was values lying exactly halfway between two steps (1.5, for example) being rounded differently. Every neuron now gets a small constant current that never lines up with powers of two, and the difference became zero.
- **The 16-bit limit.** A limit left from day 1 cut the first word’s huge signal by 42%.
- **We mixed the numbers of two settings.** On the small model, “51% less energy” and “213 correct answers” came from different settings. This was corrected; each number in the tables now sits with its own setting.
- **Turkish was not counted separately.** In the small model’s first exam, 96.3% of answers were kept overall, but only 83% of the Turkish ones (39/47).
- **The first speed test was 4 times slower,** because the code processed text in bulk and was not written for speed.

---

# Mathematics

Symbols: `s(t) ∈ {−1, 0, +1}` is a spike, `B` the number of time steps, `b` a scale, `τ` a delay, `H` the layer width. The basic time code (page 29):

```math
V(0)=\frac{x}{2^B},\qquad s(t)=\begin{cases}\operatorname{sgn}V & |V|\ge \tfrac23\\ 0 & \text{otherwise}\end{cases},\qquad V\leftarrow 2\,(V-s),\qquad n=\sum_t 2^{B-t}s(t)=\mathrm{round}(x)
```

At the last step the threshold is 1/2. A strong signal fires early; a spike that arrives `t` steps later has its effect halved `t` times.

## 1. Normalization: an energy-scaled threshold

RMSNorm computes `x = γ·h/b` with `b = √(Σh²/H)`. The square comes from each neuron reading its own charge with its own spikes:

```math
\sum_j h_j^2\;\approx\;\sum_j\sum_t 2^{B-t}\,s_j(t)\,a\,h_j,\qquad \log_2 b=\frac1r\,\mathrm{round}\!\left(\frac r2\log_2\frac{\sum_j h_j^2}{H}\right)
```

`a` is a fixed spike step. The log2 is read from which fixed threshold the charge has passed. Then the threshold changes instead of dividing:

```math
\left|\frac{h_j\gamma_j}{b\,s_j}\right|\ge\tfrac23\;\Longleftrightarrow\;\left|h_j\,2^{-k_j}\right|\ge\tfrac23\,b,\qquad s_j=|\gamma_j|\,2^{k_j}
```

Because the spike step `s_j` is a power of two times `γ_j`, reading is a pure shift. Setting: `r = 256`.

## 2. Turning Q and K into waves

In each attention head, 128 numbers form 64 pairs. Each pair `(x_f, x_{f+64})` is a wave:

```math
A_f=\sqrt{x_f^2+x_{f+64}^2},\qquad \varphi_f=\operatorname{atan2}(x_{f+64},\,x_f)
```

To find it with spikes, a pair of neurons is rotated step by step. The ±1 spike at each step is the direction of the turn:

```math
s_i=\operatorname{sgn}(b_i),\quad a_{i+1}=a_i+s_i2^{-i}b_i,\quad b_{i+1}=b_i-s_i2^{-i}a_i,\qquad \varphi=\sum_i s_i\arctan 2^{-i},\quad A=\frac{a_{\mathrm{last}}}{1.6468}
```

Only shifts and additions are used, and the phase is the sum of the spikes through fixed synapses. This is the method known as CORDIC since 1959. Normalization becomes a subtraction in log2, and the amplitude is stored as a log2:

```math
\alpha_f=\frac1R\,\mathrm{round}\big(R(\log_2A_f-\log_2 b-\log_2\sigma)\big),\qquad \theta_f=\mathrm{round}\!\left(\frac{P\,\varphi_f}{2\pi}+p\,\omega_f\right)\bmod P
```

`σ` is a fixed spike step, `p` the position of the word and `ω_f` the constant of the frequency. The RoPE rotation is therefore nothing more than adding `p·ω_f` to the phase. Settings: `P = 4096`, `R = 128`.

## 3. Phase-amplitude inner product

```math
q_i\cdot k_j=\sum_{f=1}^{64}A^q_fA^k_f\cos(\varphi^q_f-\varphi^k_f)=\sum_{f=1}^{64}2^{\,\alpha^q_f+\alpha^k_f}\,C\big[(\theta^q_f-\theta^k_f)\bmod P\big]
```

`C` is a fixed cosine table. Each frequency costs one subtraction, one addition, a table read with a shift, and one addition to the total: 192 additions for 64 frequencies. This is the cosine difference formula, not an approximation; the only approximation comes from rounding to `P` and `R`.

**A second route to the same result** is to add the two waves and read the energy:

```math
q\cdot k=\tfrac12\big(|q+k|^2-|q|^2-|k|^2\big)
```

On the small model it gave exactly the same result as the product, but it costs more (431 additions), so it was not chosen.

## 4. Two-stage frequency pruning

Let `F₁` be the 16 frequencies where Q is strongest (strong ones fire early, so they arrive first anyway). Only these are added up at first:

```math
S^{(1)}_{ij}=\sum_{f\in F_1(i)}2^{\alpha^q_f+\alpha^k_f}C[\cdot],\qquad \text{continue}\;\Longleftrightarrow\;\max_m S^{(1)}_{im}-S^{(1)}_{ij}\le W+m_0
```

`W` is the silence window and `m₀ = 2` a margin. If the condition fails, the word’s other 48 frequencies are not read.

## 5. Softmax: a binary delay code

```math
\Delta_{ij}=\max_m S_{im}-S_{ij},\qquad \tau_{ij}=\mathrm{round}\!\left(\frac{p_1\Delta_{ij}}{\ln2}\right),\qquad e^{-\Delta}=2^{-\Delta/\ln 2}\approx2^{-\tau/p_1}
```

Words trailing by more than `W = 8` points stay silent. The sum of the shares is also rounded to a power of two and scales the threshold of the output neuron, so there is no division:

```math
Z_i=2^{\,\mathrm{round}\left(p_2\log_2\sum_j2^{-\tau_{ij}/p_1}\right)/p_2},\qquad o_i=\frac1{Z_i}\sum_j2^{-\tau_{ij}/p_1}v_j
```

Settings: `p₁ = 4`, `p₂ = 128`.

## 6. Delayed V spikes

The spikes of V wait in memory. If a word fires `τ` steps late, its spikes are released that much later:

```math
2^{-\tau/p_1}v_j=\sum_t 2^{\,B-t-\tau/p_1}\,s_{v_j}(t)
```

The connection is fixed; a spike passes only if its word has fired too. Since `p₁ = 4`, four separate branches are used and joined through the fixed weights `2^{-ρ/4}`.

## 7. The gate: two-way delay and log2 addition

The sigmoid inside SiLU is a two-way softmax against a rival with charge 0:

```math
\mathrm{SiLU}(g)=g\,\frac{e^g}{e^g+e^0}\approx g\,2^{-d/r},\qquad \tau=\mathrm{round}\!\left(\tfrac{r|g|}{\ln2}\right),\qquad d=\begin{cases}\kappa(\tau)&g\ge0\\ \tau+\kappa(\tau)&g<0\end{cases}
```

`κ(τ) = round(r·log2(1 + 2^{−τ/r}))` is a fixed table. The product of gate and signal is an addition in log2:

```math
\log_2|y|=\log_2|g|-\frac dr+\log_2|u|,\qquad \operatorname{sgn}y=\operatorname{sgn}g\cdot\operatorname{sgn}u
```

A neuron fires only if `log2|g| − d/r` passes its own fixed threshold; otherwise its signal and output weights are never read (impact threshold, page 30). Setting: `r = 32`.

## 8. Error-budgeted early stopping

The day 1 rule is used with the new gate (page 31). Skipping the last `b` spikes raises the typical error in the neuron’s charge by about `2^b`. The error budget is fixed, so the decision is a comparison (the budget holds for the typical error and does not guarantee the worst case):

```math
b_g=\max\Big\{b\le5:\;2^{b}\Big(2^{-d/r}+0.1\Big)\le \frac{\varepsilon}{\bar u_i\,\nu_i}\Big\}
```

`ū_i` is the typical effect of the neuron, `ν_i` the rounding noise of the input spikes at that neuron, and `ε` the error budget of the layer. All are computed in advance.

## 9. The last word: a threshold ring

Words whose ratio to the leader is at least `a` form the first ring. One of them is picked by adding Gumbel noise to the charge:

```math
\mathcal R=\{j:\;z_j\ge\max_m z_m+\ln a\},\qquad j^\ast=\arg\max_{j\in\mathcal R}(z_j+G_j)
```

As `a → 0` this is exactly softmax sampling; at `a = 1` the strongest word always wins.

## 10. Energy

At 45 nm an addition is taken as 0.1 pJ and an 8-bit multiply-and-add as 0.3 pJ (page 32):

```math
\frac{E_{\mathrm{SNN}}}{E_{8\text{-bit}}}=\frac{0.1\,N_{\mathrm{add}}}{0.3\,N_{\mathrm{mult}}}=\frac{1.21}{3}\approx0.40
```

The count includes the spikes that read weights, Q·K, the transfer of V and the resting current. It leaves out memory and table reads, comparisons and the energy neuron; the energy neuron and the phase rotation together are below 1% of all additions on the small model.

---

# Proof: the real time loop

The large tests used the formula that gives the result of the spikes directly. To show that the formula is right, the small model was also run with separate code that processes every spike step by step. That code uses only addition, shifts, comparison and fixed tables.

| Check | Result |
| --- | --- |
| Turkish text, 48 tokens, 28 layers | Same token 100%, score difference 0 |
| English text, 40 tokens, 28 layers | Same token 100%, score difference 0 |
| Only the timing of the spikes shuffled | Loss 2.35 → 16.54, the model collapsed |
| All steps of the engine made very fine | Same as the plain 8-bit model (deviation 0.0000) |

The check was done in double precision with the 1,024-step clock. It was not repeated on Bilge or with the 4,096-step clock. The day 1 loop check is on page 24.

---

# Originality and place in the literature

Running an existing language model fully on spikes, without training, is a young field: nearly all the work we found dates from 2025 and 2026. Within it, **reading the model’s learned attention as waves** is a corner where our survey found no counterpart. Our impression is that we are working in a little-studied area.

### What this adds to the field

1. **Attention can be computed from phase differences, without multiplication and without training.** We read the Q and K of an existing model as phase and log2 amplitude. Attention work that uses waves trains the model; in training-free SNN conversions we did not see Q·K treated as phase. This work joins the two lines.
2. **Word order comes for free.** The model’s position information (RoPE) stops being a separate operation and becomes a fixed delay added to the phase.
3. **An irrelevant word can be dropped halfway.** The strongest frequencies arrive first, so the decision can be made early, and the gain grows with text length: from 267 additions to 105 on the small model.
4. **Normalization is a shared firing threshold, not a division.** It stays inside the same time code and needs no separate divider.
5. **An end-to-end measurement on a 9-billion-parameter model with a focus on Turkish.** Turkish knowledge was counted separately, and the ideas that failed are reported with their reasons.

### What was done before us

Other work has already made language models fully spiking, and it was published before ours. We developed our method independently: we came across LAS during the day 1 survey, and CSND and NEXUS after the day 2 method was in place. They reach larger models, and some are more accurate than ours. Where we part ways is **how attention is computed**:

| Work | What does it do? | Where we differ |
| --- | --- | --- |
| [LAS](https://arxiv.org/abs/2505.09659) (2025) | Converts models up to OPT-66B without loss, fully spiking | Uses special neurons for nonlinear operations; we read attention from phase differences |
| [CSND](https://arxiv.org/abs/2612.16361) (December 2026) | Converts Qwen3.5 up to 27B; accuracy within 0.12 points of the original at 8 steps | Approximates softmax and normalization with calibrated neuron groups; we use delays and a shared threshold |
| [NEXUS](https://arxiv.org/abs/2601.21279) (2026) | Bit-level identical results up to LLaMA-2 70B | Builds floating-point arithmetic from neuron gates; we carry information in the timing and phase of spikes |
| [Plug-and-Play Spiking Operators](https://arxiv.org/abs/2605.20289) (2026) | Converts softmax, SiLU and normalization without training | Performs division and exponentials with neuron groups; ours has neither |
| [Training-free conversion, MBE neuron](https://arxiv.org/abs/2508.07710) (2025) | Converts ViT, RoBERTa and GPT-2 without training | Smaller models, a different neuron |
| [FAS](https://arxiv.org/abs/2502.04405) (2025) | Fast conversion | Needs fine-tuning; ours needs no training |

### Known ideas we build on

- **Computing with phase and amplitude:** associative memory with rhythmic spikes ([Frady and Sommer, 2019](https://arxiv.org/abs/1901.07718)) and networks that carry phase in spike times ([Spiking Phasor Networks, 2022](https://arxiv.org/abs/2204.00507)). Wave interference in attention: [Q-Interference](https://arxiv.org/abs/2608.17288) and the [Holographic Transformer](https://arxiv.org/abs/2509.19331), both with training.
- **Attention as a receiver and transmitters:** [Attention is a radio head](https://arxiv.org/abs/2611.13146). Evidence that Qwen3-0.6B behaves like waves: [Transformers Are Wave Transformers](https://arxiv.org/abs/2612.24689).
- **Softmax with powers of two:** [SpikingLM](https://proceedings.mlr.press/v306/liang26ae.html), [Sorbet](https://arxiv.org/abs/2409.15298). **Time code:** [TMN](https://arxiv.org/abs/2408.17245). **Adding in log2** (logarithmic number systems), **CORDIC** and **min-p selection** are known methods.

The contribution is not each of these parts but bringing them together in an existing model without training. We do not say “first”: the survey covered about 20 papers, most of them only through their abstracts, and we did not run the other methods on the same model.

### Research value

In our judgement this version has more research value than the day 1 hybrid (page 34), because it makes a testable claim: **attention can be computed from phase differences without multiplication, and the model does not need retraining for it.** To reach publication level it still needs a comparison with LAS or CSND on the same model, repetition on other models, and an energy measurement on real hardware.

---

# SNN chips, and running without them

**What could this model bring on a chip?** SNN (neuromorphic) chips work only when a spike arrives and keep the weights next to the neurons. The day 2 version fits them better: no divisions, no exponentials, no products of two changing signals, fixed connections, and silent neurons create no work.

**What stands in the way**

- **Memory.** Bilge needs about 10 GB. An Akida AKD1000 has 8 MB and a Loihi 2 about 25 MB. By memory alone, one board that could hold it is the 48-chip SpiNNaker2 board with 96 GB.
- **Type of neuron.** The phase clock, log2 amplitudes and small tables need programmable neurons; chips with simple firing only are not enough.
- **Listening to everyone.** The energy neuron and the word race wait for a whole layer.

The closest example on a chip so far is a 1.3-billion-parameter language model with about 90% of its weights pruned, running on Loihi 2 ([UC Santa Cruz, December 2026](https://news.ucsc.edu/2026/12/worlds-most-energy-efficient-llm-uses-brain-inspired-chips/)). Bilge is about 7 times larger.

**Running an SNN without a chip.** At Synthetic Cortex we also work on structures that run SNNs on ordinary hardware, without waiting for neuromorphic chips. The first pieces came out of these two days: skipping the spike loop with a formula that gives the same result, fast integer kernels (1.14 times the time of plain 8-bit on the small model), and never reading the weights of silent neurons. The open problem is turning the sparsity of spikes into a real speed gain on ordinary processors.

---

# Limits and next steps

- The real time loop was not run on Bilge, and nothing was measured on a chip.
- Part of the question sets is easy for Bilge; the hard exam is TurkishMMLU.
- Long texts were measured on 6 pieces, short ones on 24.
- Settings were searched by hand on the small model; a better balance may exist.
- The work has not been independently peer reviewed yet.

**Next:** less loss from early stopping on long texts, a comparison with LAS or CSND, and tests with chip makers.

## Reproducing the results

The code is in the `src/` folder of the GitHub repository: `bilge_dalga.py` (engine), `bilge_son_sinav.py` (exams), `elestiri_testi.py` (the two added tests), `bilge_hizli.py` (speed), `kanit_dalga.py` (real loop), `dalga.py`, `dalga2.py`, `dalga3.py` (searches on the small model). The raw output behind every number is listed in `results/day2/KANITLAR.md` (in Turkish). Repository: [GitHub](https://github.com/SyntheticCortex-Op-Sci-Test/Taksimdelisi-Bilge-9B-HybridSNN).

## About me

**Baran Akyol**, AI Research Engineer. I work on brain-inspired AI. [syntheticcortex.dev](https://syntheticcortex.dev) · [linkedin.com/in/baranakyol](https://www.linkedin.com/in/baranakyol)

**[Synthetic Cortex](https://syntheticcortex.dev)** gives local AI models external brain layers. The first app built on it, [Generation Network](https://generationnetwork.app), runs on your own device.

Built with Bilge: https://bilge.gov.tr/license. The original model belongs to TÜBİTAK BİLGEM. This is an independent project; it has not been approved, tested or endorsed by TÜBİTAK or TÜBİTAK BİLGEM.

---

# Before reading the day 1 report: corrections and added tests

The day 1 report that follows is kept exactly as published on 31 December 2026. After publication we had **Claude**, working with **Synthetic Cortex Science Code**, examine it critically. Science Code is our own tool; it connects to Claude and organizes the order of its reasoning. This review found no errors in the formulas or the arithmetic, but it pointed out two missing tests and several problematic statements. In our own checks we also found a measurement error. Everything is collected here, and the day 2 notes were written with these corrections. **Where the two days disagree, the day 2 number is the valid one.**

> **This is not peer review and does not replace it.** We use AI tools only to find our own gaps and mistakes, and we checked the points they raised with our own tests. The work has not yet been peer reviewed by independent experts; criticism and replication attempts are welcome.

### Actual errors

| Name | What did day 1 say? | Correct version |
| --- | --- | --- |
| **TurkishMMLU scoring** | Original 419, 8-bit 406, SNN 409 | Scores were rounded to 16 bits, so in about 430 of the 900 questions the top options came out equal and the earlier letter was picked. The numbers are lower than they should be. With ties shared equally, still no difference between the hybrid and the original can be shown: −0.4 points [−2.0, +1.1]. On day 2 every model except the original was measured again with 32-bit scores (page 7) |
| **Name of the listening window** | “Error bound” | An error **budget**: the rule limits the typical error, not the worst case. In single neurons the error can exceed the budget |
| **Place of the attention rule** | Listed among the high advantages | It cost 18 correct answers in the hard exam; with ties shared equally, 14 (−1.6 points [−3.3, +0.1]). It was not measured again with 32-bit scores. It is an option that may have a price, not an advantage |

### Statements that were not wrong but could be misread

| Name | How it could be read | What was meant |
| --- | --- | --- |
| **The timing check** | “Proof that this differs from a quantized model” | It only shows that information is carried in the timing of spikes. The spikes carry an integer; the result is the same as in a model that rounds its signals to integers. The difference is in how the result is computed, not in what it is |
| **60% energy** | “The energy of the whole model” | Only the weight computation in the layers. With the output layer, which was classic on day 1, the ratio is not 0.40 but about 0.44–0.56 (depending on whether the output is counted as 8-bit or 16-bit). On day 2 the output layer spikes too and is included |
| **“Within measurement noise”** | “The two models are equivalent” | Only that no difference could be shown. On day 2 differences are given with 95% intervals |
| **99.6% kept** | “All knowledge is kept” | This question set is easy for Bilge and does not separate the models. Retention in the hard exam is reported separately |
| **“Faster than the original”** | “The SNN makes it faster” | The speed comes from 8-bit weights and was measured only on the small model |
| **“Words are skipped unread”** | “They are never touched” | On day 1 only V was skipped and K was still read. On day 2 three quarters of K can be skipped too |

### Two missing tests, now added

Both tests used 24 short texts **different** from those in the main exam. On Bilge the full SNN lost 3.7% on these texts as well; on the small model it lost 3.6% instead of 2.0%.

**1. Integer addition test (folded steps).** On day 1 each spike added an 8-bit weight multiplied by a floating-point step, while the energy estimate assumed integer additions. In this test the step was folded into the weight and the scales were rounded to powers of two, so every spike adds an 8-bit integer.

| Bilge-9B | Loss, 24 short texts | Loss, 6 long texts | Kept, of 385 answers the 8-bit model knows |
| --- | --- | --- | --- |
| Full SNN, day 2 | 3.7% (±1.0) | 3.5% | 383 |
| **Same, with integer additions** | **3.8% (±1.1)** | **3.8%** | **382** |

**Result: passed on Bilge.** Quality stayed almost the same (Turkish answers went from 134 to 132), so the integer-addition assumption behind the energy estimate holds for the day 2 version. Because the group scales are powers of two as well, no constant multiplication is left when weights are read.

**It did not pass on the small model:** the loss rose from 3.6% to 6.5%, above the 5% limit, and the answers kept went from 263 to 261 of 274, the Turkish ones from 54 to 50 of 61. A likely cause is that weights already rounded to 8 bits were rounded a second time. Folding the step directly into the original weights was not tried. The larger model proved more robust to this rounding.

**2. Comparison with an equally silent 8-bit model.** The day 1 reference model had 8-bit weights only, and none of its neurons stayed silent. In this test we built a transformer whose signals are 8-bit too and which silences the same neurons.

| Bilge-9B | Loss, short | Loss, long | Answers kept, 385 | Arithmetic energy (calculated) |
| --- | --- | --- | --- | --- |
| 8-bit weights and 8-bit signals | 11.9% (±1.7) | 17.7% | 378 | 100 |
| Same, with 20% of the neurons silent | 11.1% (±1.6) | 15.9% | 374 | 89 |
| **Full SNN, day 2** | **3.7% (±1.0)** | **3.5%** | **383** | **40** |

**Result: the gain shrinks but stays.** Against an 8-bit model that silences the same neurons, the energy gain is **55%**, not 60%. In return, the SNN loses clearly less quality than the model whose signals are 8-bit too, because it can spend more time steps on strong signals.

Limit: we used a simple method for 8-bit signals (a fixed step per channel and one scale per token). More advanced 8-bit methods could narrow this difference. On the small model the difference did not appear: on short texts the model with 8-bit signals lost 4.0% and the full SNN 3.6%; both kept 263 of 274 answers.
