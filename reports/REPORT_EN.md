# Converting Bilge-9B into a time-coded hybrid SNN without training

**Baran Akyol** · 31 December 2026

> **Correction (1 January 2027).** The TurkishMMLU numbers in this report (original 419, 8-bit 406, SNN 409, 391 with the attention rule) are lower than they should be: scores were rounded to 16 bits, so in about 430 of the 900 questions the top options came out equal and the earlier letter was picked. With 32-bit scores the 8-bit model gets 448 right and the hybrid 439 (442 and 437 with the instruction prompt); the original was not measured again. All corrections: [day 2 report](REPORT_DAY2_EN.md#before-reading-the-day-1-report-corrections-and-added-tests). The text below is kept as published.

## Key results

TÜBİTAK BİLGEM's 9-billion-parameter language model [Bilge-9B-base](https://huggingface.co/BILGEM-AI/Bilge-9B-base) was converted into a hybrid SNN without any retraining, and it kept almost all of the knowledge we tested. An SNN (spiking neural network) carries information as +1 and −1 spikes spread over time, instead of passing whole numbers in a single step.

![Original Bilge versus the SNN: 268 of 269 answers kept, theoretical energy down 92%](charts/fig1_en.svg)

| Question | Result on Bilge-9B | Type |
| --- | --- | --- |
| Does it keep what it knew? | Of the new questions the original answered correctly, 271 of 271 were kept when choosing among candidates and 99.6% of 269 with open answers | measured |
| What happened in a hard exam? | TurkishMMLU, 900 questions: 419 correct for the original, 409 for the SNN. The difference is 1.1 points, within measurement noise (±2.4) | measured |
| How much language quality was lost? | Perplexity rose by 4.0% (±1.7; lower is better) | measured |
| Does time really carry the information? | Yes. When only the timing of the spikes was shuffled, agreement with the original's next token fell from 86% to 9% | measured, 94 tokens |
| What happened to the energy of the weight computation? | 60% lower than the 8-bit transformer version of the same model, about 92% lower than the 16-bit original | theoretical |
| How much of the model runs on spikes? | About 87% of the parameters (7.85 of 9.03 billion) | calculated |
| What happened to the size? | From 18.06 GB to 10.79 GB; this gain comes from the 8-bit weights | measured |
| Was training or text needed? | No. Preparation only used random tokens from the model's own vocabulary | method |

Read these results together with four limits:

- **The 60% is not a battery measurement.** It is calculated from operation counts and ignores memory reads.
- **The network is a hybrid.** Softmax, normalization, the MLP gate, the embedding and the output layer still use classic computation.
- **There is no speed advantage on an ordinary computer.** On the small model, the SNN was about 5% slower than the 8-bit transformer.
- **Bilge itself gets most of the hard questions wrong.** In the 900-question TurkishMMLU exam, the original made 481 mistakes and the SNN 491. Of the SNN's mistakes, 426 (87%) are on questions the original gets wrong too.

## What we did differently

Our difference is a combination, not a single invention: we ran time-coded spikes, text-free preparation and proximity-based listening together on a 9-billion-parameter Turkish model. We did not find this combination in the papers we scanned. Most of the individual parts have predecessors, and the "Research value" section names them openly.

- **Text-free preparation.** Thresholds, spike steps and the resting current were computed from random vocabulary tokens, not from real text. On Bilge, preparation took about 4 minutes on two T4 GPUs, excluding the model download.
- **Proximity-based listening.** A neuron learns from the early, strong spikes how close it is to its firing point. If it is far away, it does not wait for the last, weak spikes. On Bilge, the number of additions fell from 1.61 to 1.20 times the number of multiplications they replace.
- **Resting current.** Closed neurons are not treated as zero. Their combined effect is predicted from 64 coordinates of the input and added to the output.
- **Silent words in attention.** Every earlier word acts like a neuron, and a word that falls behind does not send its information. On Bilge, 86% of the words stayed silent in 256-token texts with no additional loss observed.
- **A timing control.** We kept the spikes and shuffled only their timing. The model broke, so we know the information really is carried in time.
- **A record of failures.** Ideas that did not work and our own measurement mistakes are included.

## Advantages and disadvantages

The strongest points are that knowledge survives a training-free conversion and that the theoretical energy drops. The weakest point is that there is no advantage over an 8-bit transformer on ordinary hardware.

The levels high, medium and low are our own judgement, based on the size of the effect and the strength of the evidence. Numbers marked "small" come from Qwen3-0.6B, all others from Bilge-9B.

### Advantages: high

| Advantage | Figure | Source | Type |
| --- | --- | --- | --- |
| The weight computation needs far less energy | 60% less than the 8-bit transformer, about 92% less than the 16-bit original (small: 51% less than 8-bit) | SNN; most of the gain over the original is 8-bit | theoretical |
| Known answers are kept | 271 of 271 with candidates, 268 of 269 open (small: 99.1% / 97.7%); on 900 hard questions the difference is 1.1 points, within measurement noise | SNN | measured |
| No training or text needed | About 4 minutes of preparation, random tokens only | method | measured |
| Time really carries the information | Agreement falls from 86% to 9% when timing is shuffled (small: 92% to 0%) | SNN | measured, 94 tokens |
| Most words stay silent in attention | 86% at 256 tokens, 94.5% at 1,024, 96.5% at 2,048; 18 fewer correct answers out of 900 in the hard exam | SNN | measured |
| The model gets smaller | 18.06 GB to 10.79 GB, 40% | 8-bit | measured |

### Advantages: medium

| Advantage | Figure | Source | Type |
| --- | --- | --- | --- |
| Far neurons stop early | Addition-to-multiplication ratio from 1.61 to 1.20, about 25% less (small: 1.72 to 1.44, 16%) | SNN + proximity rule | operation count |
| Some neurons do no work at all | 19% closed per word (small: 13%) | SNN | measured |
| The cost of switching to spikes shrank | Small: from about 17% to 1% | SNN | measured |
| Faster than the original on a computer | Small: 1.33 times (113.0 ms to 84.8 ms) | 8-bit | measured |
| Information transfer in attention also uses spikes | Except softmax; with the rule on, Q·K uses spikes too | SNN | – |
| Comparing words gets cheaper | At 1,024 tokens only 11.7% of words listen to late spikes; Q·K work is 0.63 times | SNN + proximity rule | operation count |
| Fewer weight bits are read than in the original | About 40% less | 8-bit | calculated |
| Answer retention was repaired | Small: from 85% to 96% | 8-bit groups of 64, impact threshold, median step | measured |
| The larger model tolerates spikes better | Energy ratio 0.40, versus 0.49 for the small model | – | theoretical |

### Advantages: low

| Advantage | Figure | Type |
| --- | --- | --- |
| Few spikes are enough | 0.8 to 2.2 spikes per value, about 10 steps on average | measured |
| Loop-free shortcut (first version) | Small: from 15.5 to 4.3 seconds | measured |
| Resting current | Small, with 25% of neurons open: perplexity from 57.0 to 30.3 | measured |
| Protecting sensitive layers at equal work | Small: perplexity from 21.3 to 18.1 | measured |
| Proximity-based decay does not hurt quality | +1.7%, the same as without decay; equal decay for all gives +3.5% | measured |
| Loss does not grow with longer text | +2.3% at 2,048 tokens (small: +2.1%), attention rule off | measured, 4 pieces |
| K values fit in 8 bits | Largest value 64, limit 127; working memory could later be halved | measured |
| First spiking Bilge | Perplexity from 24.1 to 26.2 with 58% of neurons silent | measured |
| Language neurons found (independent of the SNN) | Closing 1% of English neurons made 30 of 100 sentences continue in Turkish; 0 with random neurons | measured |

### Gains we found but do not use

| Gain (small models) | Why it is not used |
| --- | --- |
| Hard per-layer trimming: 45% less MLP work | Perplexity rose from 16.0 to 24.6 |
| Soft per-layer trimming: 20% less MLP work | Replaced by a shared impact threshold that keeps answers better |
| Opening neurons by proximity to 64 regions: MLP 1.68 times faster | Perplexity rose from 16.0 to 25.7 and it needed text |
| A path for a single prompt: 1.7 times faster, 7 times less MLP memory | Works only for that prompt; the gain comes from pruning |

### Where it helps

| Place | Advantage |
| --- | --- |
| Hardware that computes with spikes or inside memory | Highest expectation: additions replace multiplications (theoretical) |
| Servers that process long text | Most earlier words can be skipped without being read |
| Ordinary computer | Faster than the original and about 40% smaller |

### Disadvantages

| Disadvantage | Size |
| --- | --- |
| Quality is behind the 8-bit transformer | Perplexity +4.0% on Bilge; −0.4% with the 8-bit transformer |
| Word choice differs from the original more often | Same token 84%; 92% with the 8-bit transformer |
| Slower than the 8-bit transformer on a computer | 84.8 ms versus 80.5 ms on the small model |
| Weights are read more often | 1.20 times on Bilge; if memory is expensive, the energy gain shrinks |
| The network is not a full SNN | Softmax, normalization and the output layer are classic |
| The attention rule is not free on the small model | Loss rose from 2.1% to 5.5% on 2,048-token text |
| The number of parameters did not fall | 4-bit versions are smaller, about 5 GB |
| Runs only with Python | The package opens with transformers; it does not open in LM Studio or Ollama |

## Tests and benchmarks

On Bilge-9B, the selected SNN setting kept the new questions as well as the 8-bit transformer did, but its perplexity was about four points worse. In the hard 900-question exam it stayed level with the 8-bit transformer.

**What the measures mean**

- **Perplexity:** how surprised the model is by real text; lower is better. Tables show the change from the original model. The ± value is two standard errors.
- **Same token:** how often the model picks the same next token as the original.
- **Retention (candidates / open):** of the questions the original answered correctly, how many does the new model still answer? With "candidates", the answer is chosen among options of the same kind; with "open", no options are given.
- **Energy:** ratio to the weight computation of the 8-bit transformer version of the same model. Theoretical.

### Bilge-9B

Measured on two T4 GPUs with 16 pieces × 256 tokens of Turkish Wikipedia. The original perplexity is 24.15. The original model answers 119 of 120 questions in the old set (116 open) and 271 of 271 in the new set (269 open).

| Model | Perplexity | Same token | Old questions | New questions | Open neurons | Energy |
| --- | --- | --- | --- | --- | --- | --- |
| Original Bilge (16-bit) | 24.15 | 100% | 119 / 116 questions | 271 / 269 questions | 100% | 5 |
| 8-bit transformer | −0.4% (±0.7) | 92% | 100% / 100% | 100% / 99.6% | 100% | 1 |
| **SNN, selected setting** | **+4.0% (±1.7)** | **84%** | **97.5% / 97.4%** | **100% / 99.6%** | **81%** | **0.40** |
| SNN + attention rule | +3.8% (±1.3) | 84% | 97.5% / 97.4% | 100% / 99.6% | 81% | 0.40 |
| SNN, fewer open neurons | +11.2% (±2.2) | 78% | 96.6% / 96.6% | 100% / 99.3% | 60% | 0.37 |
| SNN, fewest open neurons | +36.9% (±5.2) | 66% | 97.5% / 94.0% | 100% / 99.3% | 38% | 0.32 |

Reducing the open neurons to 60% saves little energy and almost triples the loss, so the 81% setting is better balanced.

![Closing more neurons saves little energy and raises the loss ninefold](charts/fig2_en.svg)

| Check | Result |
| --- | --- |
| Real time loop (94 tokens) | Same token as the original 87%; 86% with the loop-free shortcut |
| Only the timing of spikes shuffled | Same token falls from 86% to 9% |
| Attention rule, 1,024 tokens, 4 pieces, only attention converted | 94.5% of words silent; loss 0.1%, worst piece 3.2% |
| Proximity-based decay, 8 pieces | +1.7%; without decay +1.7%, with equal decay +3.5% |

![Shuffling only the timing of the same spikes breaks the model](charts/fig3_en.svg)

### Bilge-9B, TurkishMMLU and long text

**These questions are hard for Bilge itself.** The original model gets 481 of the 900 questions wrong, more than half. The SNN gets 491 wrong, and 426 of those (87%) are questions the original gets wrong too. Most of the SNN's mistakes come from the difficulty of the questions, not from the conversion.

![In the hard exam the SNN is very close to the original: 409 versus 419 correct](charts/fig6_en.svg)

| TurkishMMLU, 900 questions | Correct | Versus original | Same option chosen | Mistakes the original also makes |
| --- | --- | --- | --- | --- |
| Original Bilge | 419 (46.6%) | | | |
| 8-bit transformer | 406 (45.1%) | −1.4 points (±2.2) | 80.9% | 89% |
| **SNN, selected setting** | **409 (45.4%)** | **−1.1 points (±2.4)** | **75.3%** | **87%** |
| SNN + attention rule | 391 (43.4%) | −3.1 points (±2.6) | 72.1% | 84% |

The SNN's difference from the original is within measurement noise. It also answered 3 more questions than the 8-bit transformer, which is not a meaningful difference either. With the attention rule on, there are 18 fewer correct answers, so the rule is off by default in the downloadable model. Random answers would give 20%.

| Long text, 2,048 tokens, 4 pieces | Perplexity | Same token |
| --- | --- | --- |
| 8-bit transformer | −0.5% (±1.2) | 93% |
| **SNN, selected setting** | **+2.3% (±0.6)** | **84%** |
| SNN + attention rule | +3.5% (±1.0) | 83% |

With the rule on, 96.5% of the words stayed silent in the 2,048-token texts.

### Small model (Qwen3-0.6B)

Every idea was first tried on this model, which has the same architecture as Bilge. The original answers 74 questions of the old set (62 open) and 227 of the new set (217 open). Measured on 8 pieces × 256 tokens.

![Small model: the exam score did not drop; the attention rule raised the loss on long text](charts/fig4_en.svg)

| Model | Perplexity | Old questions | New questions | Energy |
| --- | --- | --- | --- | --- |
| 8-bit transformer | +0.6% | 94.6% / 90.3% | 99.6% / 99.5% | 1 |
| **SNN, selected setting** | **+4.1% (±1.1)** | **93.2% / 91.9%** | **99.1% / 97.7%** | **0.49** |
| SNN + attention rule | +4.6% (±1.6) | 89.2% / 85.5% | 97.4% / 96.3% | 0.49 |

[TurkishMMLU](https://arxiv.org/abs/2407.12402) is an exam of five-option questions from the Turkish high-school curriculum. We asked 900 questions with five examples each.

| Model | Correct | Versus original | Same option chosen |
| --- | --- | --- | --- |
| Original | 252 (28.0%) | | |
| 8-bit transformer | 253 (28.1%) | +0.1 points (±0.8) | 96.6% |
| SNN | 258 (28.7%) | +0.7 points (±1.7) | 88.1% |

The score did not fall, but this does not prove that knowledge was kept. The small model chose option D in 581 of 900 questions, so it was mostly guessing. Random answers would give 20%, and always answering E would give 23.9%.

| Long text, 2,048 tokens, 3 pieces | Perplexity | Same token |
| --- | --- | --- |
| 8-bit transformer | +0.5% (±0.5) | 97% |
| SNN | +2.1% (±1.3) | 90% |
| SNN + attention rule | +5.5% (±1.6) | 87% |

### Time on a computer

Measured per token on the small model, on a CPU, for the MLP and attention. The speed gain comes from 8-bit weights; the SNN is about 5% slower than the same 8-bit kernel.

| Model | Time | Versus original |
| --- | --- | --- |
| Original (32-bit) | 113.0 ms | 1 |
| 8-bit transformer | 80.5 ms | 1.40 times faster |
| Time-coded SNN (loop-free shortcut) | 84.8 ms | 1.33 times faster |

## Method: the mathematics of going from transformer to SNN

The conversion does not change what the weights have learned. It changes how a number is multiplied by a weight and which neurons take part. Bilge-9B uses the [Qwen3](https://arxiv.org/abs/2505.09388) architecture: L = 36 layers, hidden size H = 4,096, and M = 14,336 MLP neurons per layer.

| Part | In the transformer | In the SNN | Mathematical difference |
| --- | --- | --- | --- |
| Weight multiplication | The signal is multiplied by the weight in one step | The signal arrives as ±1 spikes spread over time | Signed addition and doubling instead of multiplication |
| MLP neurons | All of them work on every token | Only those whose expected effect passes a threshold | Selection + a resting current for the closed ones |
| Fine digits of the signal | Computed for every neuron | Only neurons near their firing point wait for them | Early stopping with an error bound |
| Attention sum | All earlier words are summed | Leading words + the mean of the rest | Sparse sum |
| Softmax, RMSNorm, SiLU gate, embedding, output layer | Classic | Classic | None; this is why the network is a hybrid |

![All weights are read by spikes; decision points stay classic](charts/fig5_en.svg)

When the attention rule is on, the Q·K comparison is also computed with spikes; softmax stays classic.

### 1. Starting point: one transformer layer

A layer passes the incoming vector h first through attention, then through the MLP. RMSNorm is normalization and ⊙ is element-wise multiplication:

```math
\begin{aligned}
x &= \mathrm{RMSNorm}(h), \qquad q = W_Q x,\; k = W_K x,\; v = W_V x \\
\alpha_{ij} &= \mathrm{softmax}_j\!\left(\frac{q_i \cdot k_j}{\sqrt{d}}\right), \qquad h \leftarrow h + W_O \sum_{j \le i} \alpha_{ij} v_j \\
x' &= \mathrm{RMSNorm}(h), \qquad y = \mathrm{SiLU}(G x') \odot (U x'), \qquad h \leftarrow h + D\, y
\end{aligned}
```

W_Q, W_K, W_V, W_O, G, U and D are weight matrices. These seven matrices hold 87% of the parameters, and all of them run on spikes in the SNN.

### 2. From number to spike: the time code

**In the transformer**, the input of a neuron is a one-step inner product, where x is a continuous number:

```math
z_i = \sum_j w_{ij}\, x_j
```

**In the SNN**, the sending neuron divides the signal by a spike step (s) and loads it as a membrane potential V. When the potential passes the threshold it sends a +1 or −1 spike (d), and the remaining charge doubles at every step:

```math
\begin{aligned}
V_j(0) &= \frac{x_j}{s_j\, 2^{B}}, \qquad
d_j(t) = \begin{cases} \mathrm{sign}\,V_j(t), & |V_j(t)| \ge \theta_t \\ 0, & \text{otherwise} \end{cases} \\
V_j(t+1) &= 2\,\bigl(V_j(t) - d_j(t)\bigr), \qquad \theta_t = \tfrac{2}{3}\;(t<B), \quad \theta_B = \tfrac{1}{2}
\end{aligned}
```

B is chosen so that |V(0)| ≤ 1 even for the largest signal, and it is at most 15, so a value is sent in at most 16 steps. On Bilge we measured about 10 steps on average.

The receiving neuron accumulates the spikes. An early spike has a large effect, and the effect halves at every step:

```math
U_i \leftarrow U_i + 2^{\,B-t} \sum_j w_{ij}\, s_j\, d_j(t)
```

Because d is only −1, 0 or +1, the multiplication inside becomes an addition, a subtraction or nothing. A strong signal fires early and a weak one fires late; the information is in the timing of the spike.

**What is obtained at the end of the loop?** Unrolling the recursion shows that the signal equals the weighted sum of the spikes plus a small remainder:

```math
\frac{x_j}{s_j} = \sum_{t=0}^{B} 2^{\,B-t} d_j(t) + \varepsilon_j, \qquad \varepsilon_j = V_j(B) - d_j(B), \qquad |\varepsilon_j| \le \tfrac{1}{2}
```

The bound holds for this reason: if |V| < 2/3 there is no spike and the new value stays below 4/3; if |V| ≥ 2/3 the value after the spike is at most 2/3. Because the potential never exceeds 4/3, the remainder at the last step is at most 1/2. The receiving neuron therefore gets the signal rounded to the nearest integer:

```math
U_i = \sum_j w_{ij}\, s_j\, n_j, \qquad n_j = \mathrm{round}\!\left(\frac{x_j}{s_j}\right)
```

We also checked the equality in code on 300,000 random values and found no difference. The 2/3 threshold also prevents a neuron from firing twice in a row, except at the last step, which keeps the number of spikes low. On Bilge we measured 1.55 spikes per value at the attention input, 2.15 at the MLP input and 0.83 at the MLP output.

Code of the sending neuron (`zaman.py`):

```python
def ates(v, B):                          # the real time loop
    v = v / 2 ** B
    for t in range(B + 1):
        th = 2 / 3 if t < B else 0.5
        s = (v >= th).float() - (v <= -th).float()
        v = 2 * (v - s)
        yield t, s
```

Receiving neuron (simplified; `Ws` = 8-bit weight × spike step):

```python
for t, d in ates(ham, B):
    U = U + 2.0 ** (B - t) * (d @ Ws.T)
```

**Loop-free shortcut.** Since the result is known in advance, a GPU or CPU does not have to wait step by step; n is computed directly. Most Bilge tests used this shortcut, and the loop was actually run in a separate check. The other side of this equivalence is that the time code is mathematically close to bit-by-bit computation.

### 3. Spike step: every spike has the same effect on the output

**The transformer** has no such quantity. **In the SNN**, a small step s means more spikes and a large step means more error. Rounding with step s has error variance s²/12. We gave every channel the same share of the error and fixed the total to ρ times the signal energy.

For input channel j, where W runs over the matrices that read that input:

```math
b_j^2 = \sum_{W} \frac{\lVert W_{:,j}\rVert^2}{\lVert W\rVert_F^2}, \qquad
E = \underset{\text{token}}{\mathrm{median}} \sum_j (x_j b_j)^2, \qquad
s_j = \frac{1}{b_j}\sqrt{\frac{12\,\rho\,E}{H}}
```

For neuron i at the MLP output, the same rule uses the length of the column the neuron writes to:

```math
s_i = \frac{1}{\lVert D_{:,i}\rVert}\sqrt{\frac{12\,\rho\,E_l}{M}}, \qquad E_l = \underset{\text{token}}{\mathrm{median}}\, \lVert D\,y\rVert^2
```

The shares used are 0.001 for the attention input, 0.0001 for the MLP input and 0.003 for the MLP output. For V and the attention output, the step is one tenth of the channel's median magnitude. Using the median instead of the mean was essential: a few giant signals in one layer inflated the mean energy 117,668 times.

```python
b  = sum(W.pow(2).sum(0) / W.pow(2).sum() for W in weights).sqrt()
en = (x * b).pow(2).sum(1).median()              # x: signals from random tokens
step = torch.sqrt(12 * ro * en / len(b)) / b
```

### 4. Neuron selection and resting current

**In the transformer**, all 14,336 neurons are computed for every token. **In the SNN**, a neuron opens if its expected effect on the output passes a threshold. Here g is the gate input and τ is the neuron's typical strength:

```math
\text{open}_i \iff |\mathrm{SiLU}(g_i)|\,\tau_i\,\lVert D_{:,i}\rVert \;\ge\; \kappa\sqrt{\frac{12\,E_l}{M}}, \qquad \tau_i = \underset{\text{random token}}{\mathrm{mean}} |u_i|
```

A single κ holds for all layers. It is chosen so that on average 80% of the neurons stay open on random tokens; on real Turkish text, 81% stayed open on Bilge. With this rule, sensitive layers automatically open more neurons.

Treating closed neurons as zero shifts the output. Their combined effect is predicted linearly from 64 coordinates (c) of the input and added back:

```math
\begin{aligned}
h &\leftarrow h + D\,(s \odot n) + e(x), \qquad e(x) = \bar{o} + \bigl(c(x) - \bar{c}\bigr)\,W_{64} \\
W_{64} &= \left(\tfrac{1}{N} C^\top C + \lambda I\right)^{-1} \tfrac{1}{N}\, C^\top (K - \bar{o})
\end{aligned}
```

K is the total output of the closed neurons on random tokens and C holds the centred coordinates. Both are solved in closed form; there is no training.

```python
e = o2 + (x @ P[:, :64] - k0[:64]) @ W          # resting current
q = g.abs() * ag >= threshold                    # which neurons are open
n = yuv(u * g * q / s)                           # number of spikes of an open neuron
```

In the code, `g` is the gate value after SiLU and `ag` is the product of τ and the column length.

### 5. Proximity-based listening window

**In the transformer**, every neuron uses all digits of the input; there is no early stopping. **In the SNN**, strong spikes arrive first, so a neuron knows how close it is to its firing point before the last 5 steps arrive. This proximity is measured with σ(g).

The error of not listening to the last b spikes doubles with every step. A neuron leaves as early as the largest b that keeps its error within the allowed limit (δ):

```math
\begin{aligned}
b_i &= \left\lfloor \log_2 \frac{\delta_l}{\tau_i \lVert D_{:,i}\rVert \,\bigl(\sigma(g_i^{(5)}) + 0.1\bigr)\, \nu_i} \right\rfloor_{[0,\,5]} \\
\delta_l &= \tfrac{1}{2}\sqrt{\frac{\rho E_l}{M}}, \qquad \nu_i = \sqrt{\sum_j \frac{G_{ij}^2\, s_j^2}{12}}
\end{aligned}
```

ν is the noise that input rounding causes in that neuron. δ is half of the neuron's own spike rounding error, so the error of leaving early stays below an error that already exists. For a far neuron σ(g) is small, b grows and the neuron goes quiet early.

The formula is for the gate branch (G). In the signal branch (U) the same rule uses the gate value |SiLU(g)| as the sensitivity: a neuron whose gate is almost closed does not wait for the fine digits of its signal.

```python
gK = partial(n, 5) * xs @ G.T                    # charge before the last 5 steps
bg = sec(ag * (torch.sigmoid(gK) + 0.1) * nG)    # how many last steps can be skipped
```

On Bilge this reduced the additions from 1.61 to 1.20 and the theoretical energy from 0.54 to 0.40.

### 6. Far words stay silent in attention

**In the transformer**, every word multiplies the V information of all earlier words by their probability and sums it. **In the SNN**, every earlier word is a neuron: its synapse is its own K vector and its input is the Q spikes arriving over time.

```math
U_{ij} \leftarrow U_{ij} + 2^{\,B-t} \sum_c \frac{k_{jc}\, s_c\, d_{ic}(t)}{\sqrt{d}}
```

Before the last three steps arrive, a word whose charge is more than w = 5 units behind the leader stops listening. Among those that finish listening, only the leading ones (the set S) send V:

```math
\begin{aligned}
S_i &= \{\, j : \alpha_{ij} \ge e^{-w} \max_k \alpha_{ik} \,\} \\
o_i &= \sum_{j \in S_i} \alpha_{ij} v_j + \Bigl(1 - \sum_{j \in S_i} \alpha_{ij}\Bigr)\, \frac{1}{i}\sum_{j=1}^{i} v_j
\end{aligned}
```

Since e⁻⁵ ≈ 0.007, a silent word has less than 0.7% of the leader's share. The combined share of the silent words is represented by the mean of the earlier V values; this idea of using the mean also appears in [SparQ](https://arxiv.org/abs/2312.04985). Softmax itself stays classic.

```python
keep = listen & (A >= A.amax(-1, keepdim=True) * math.exp(-5.0))
o = (A * keep) @ v + (1 - (A * keep).sum(-1, keepdim=True)) * mean_v    # simplified
```

### 7. 8-bit weights

The comparison model and the SNN use the same 8-bit weights. The weights of each neuron are split into groups of 64, and each group gets its own scale:

```math
\hat{w} = o_g \cdot \mathrm{round}\!\left(\frac{w}{o_g}\right), \qquad o_g = \frac{\max_{w \in g} |w|}{127}
```

With a single scale per neuron, a few large weights erased the small ones. On the small model this held answer retention at 92%; groups of 64 raised it to 96%.

### 8. Decay (tried, off in the selected setting)

We also tested a term that additionally fades the effect of late spikes according to how far the neuron is. r is the neuron's proximity rank (0 to 1), and the decay applies only to the last four steps:

```math
U_i \leftarrow U_i + \lambda_i^{\max(0,\; t-B+4)}\; 2^{\,B-t} \sum_j w_{ij} s_j d_j(t), \qquad \lambda_i = 0.7 + 0.3\, r_i
```

On Bilge, proximity-based decay did not lower quality (+1.7%, the same as without decay). Equal decay for all gave +3.5%; since the difference is within measurement noise, we do not claim an advantage.

### 9. Energy calculation

In the transformer, every weight needs one 8-bit multiplication (0.2 pJ) and one 32-bit addition (0.1 pJ). In the SNN, every spike needs only one addition per connected weight:

```math
\frac{E_{\text{SNN}}}{E_{\text{8-bit}}} = \frac{0.1\, N_{\text{add}} + 0.3\, N_{\text{current}}}{0.3\, N_{\text{weight}}} \approx \frac{0.1 \times 1.20}{0.3} = 0.40
```

The energies are commonly used values for 45 nm technology. Their main source is [Horowitz 2014](https://doi.org/10.1109/ISSCC.2014.6757323); the 32-bit addition and memory values also appear in the table of [Han et al. 2015](https://arxiv.org/abs/1506.02626).

This ratio ignores memory. In the same table, reading 32 bits from off-chip memory costs 640 pJ, which is 6,400 times one addition. If the weights come from there, memory dominates the total energy, and reading them 1.20 times cancels the gain over the 8-bit transformer. The gain is meaningful on hardware where the weights sit next to the computation.

**Compared with the original 16-bit model.** At 45 nm, one 16-bit floating-point multiplication and addition costs 1.5 pJ ([SpikingBrain](https://arxiv.org/abs/2509.05276) uses the same value). Energy per weight is then 1.5 pJ in the original, 0.3 pJ in the 8-bit transformer and 0.12 pJ in the SNN. The SNN needs 92% less energy than the original; most of this comes from 8-bit weights, and the remaining factor of 2.5 from the SNN.

Compared with the original, fewer weight bits are read from memory as well: 8 × 1.20 = 9.6 bits per weight instead of 16, about 40% less. This too is a calculation. The original Bilge is stored in bf16 while the 1.5 pJ value is given for fp16, so the ratio is approximate.

## The process, step by step

The work began on the evening of 30 December 2026 and reached this point with the last Bilge-9B tests on the morning of 31 December. Every idea was first tried on a small model, and the ones that held were moved to Bilge. The test text changed between stages, so perplexity values can only be compared within the same item.

### On small models

1. **The first question (OPT-125M).** Can we move the neurons of a small model into an SNN without training and make it write a sentence? Weights became synapses, and neurons collected charge over 32 steps and fired. With only the MLP spiking, the model picked the same next token as the original 95% of the time.
2. **A path for one prompt.** Keeping only the neurons that worked for that prompt cut the time from 36 ms to 21 ms. The SNN version of the same path took 37 ms: the speed came from pruning, not from the SNN.
3. **Moving to Qwen3-0.6B.** This model was chosen because it has the same architecture as Bilge. Keeping the 90% of neurons most active on Turkish text raised perplexity from 28.3 to 31.8; keeping a random 90% raised it to 84.5.
4. **Proximity-based leak.** In attention, a neuron's charge faded faster when its related words were far away. With strong decay, proximity gave 41.7 and equal decay 47.6. Without decay it was 26.0: proximity carried the right information, but decay itself added no quality.
5. **Removing the time loop.** Computing the number of spikes with one formula cut the time from 15.5 to 4.3 seconds. The price was the criticism "this is quantization, not an SNN".
6. **Choosing neurons without text.** Estimating a neuron's strength from its weight length gave perplexity 80.1. Measuring it with random tokens gave 25.7. What was missing was the neuron's typical strength, not its location.
7. **Resting current.** With only 25% of neurons open, treating the closed ones as zero gave 57.0; predicting their effect gave 30.3.
8. **Layer sensitivity.** The first layers were 10 to 20 times more sensitive than later ones. Distributing the same work by sensitivity lowered perplexity from 21.3 to 18.1. A single shared impact threshold later replaced this.
9. **Fixing the spike step.** A few giant signals made the step too coarse. Switching to the median energy cut the loss from spikes from about 17% to 1%.
10. **The answer test.** With an average loss of only 3.9%, the model forgot Istanbul in the question "the most crowded city in Turkey". A 120-question test showed that only 85% of known answers were kept. 8-bit groups of 64, the impact threshold and a median-based attention step raised this to 96%.
11. **The time code.** The integers were kept and spread over time as ±1 spikes. Shuffling the timing dropped agreement from 92% to 0%. This was the answer to "it is not an SNN".
12. **The listening window.** When far neurons stopped waiting for the last spikes, the additions fell from 1.72 to 1.44 times the multiplications. Retention on new questions did not fall.
13. **Silent words in attention.** In 1,024-token texts about 94% of words could stop without sending V. On short questions this cost a few answers.

### On Bilge-9B

1. **The first spiking Bilge (evening of 30 December).** Only the MLP was made spiking, with 32 steps: perplexity rose from 24.1 to 26.2 and 58% of the neurons stayed silent. Bilge looked more tolerant of spikes than the small model.
2. **The run of the final system (31 December, 02:21–04:43).** All parts were run together. The results are in "Tests and benchmarks".
3. **Difference from the small model.** On Bilge the theoretical energy ratio is 0.40 (0.49 on the small model), and the attention rule caused no additional loss on short text.
4. **The language demo.** With the original Bilge weights, closing 1% of the English-specific neurons made 30 of 100 English sentence starts continue in Turkish, and closing 3% made it 38. With random neurons the count was 0. Many outputs are mixed or repetitive; the neurons were found with Wikipedia text, and the test was not done on the SNN.
5. **The big exam (31 December, 08:57).** The 900-question TurkishMMLU exam and the 2,048-token text test took about 6 hours on Bilge. The SNN answered 409 correctly, the original 419.
6. **The downloadable model (noon, 31 December).** The weights were written to a real 8-bit file: from 18.06 GB to 10.79 GB. In the first attempts, writing sentences and splitting the model across two GPUs failed; both were fixed. The package answered 268 of the 269 known questions.

## Ideas that failed and mistakes we made

The most expensive lesson was that the average loss can hide a loss of knowledge. After that, every change was also checked with the question test.

| Idea that failed | Result (small model) |
| --- | --- |
| Opening neurons only by proximity to a central neuron | Perplexity from 16.0 to 25.6–52.3; neurons are not close enough to each other (mean nearest similarity 0.60) |
| Building neuron blocks from the weights | Perplexity 1,951–3,182; the model collapsed |
| Computing a strong leak with one formula | Perplexity was 41.7 with the loop and 901 with the formula |
| Permanently deleting 10% of the neurons | 29–35% loss, answer retention about 73%, only 3.5% fewer parameters |
| Softening the attention rule | Loss still 4.6%; the drop on short questions did not improve |

| Measurement mistake | How it was noticed and what changed |
| --- | --- |
| Trusting the average loss | At 3.9% loss, 15% of the answers were broken; the answer test became a rule |
| Saying "8-bit is not the culprit" | Only two sentences had been checked; the test showed 8-bit also cost 8% of the answers |
| Using the mean and maximum for thresholds | Giant signals distorted the result; we switched to the median |
| A mislabelled experiment | The row "80% open" was really 70%; each ratio got its own record |
| A small question set | The 120-question set varied by a few points; 271 questions never used for tuning were added |
| Shortcut and loop disagreeing | Clipping of very large signals and rounding of exact halves differed; both were aligned |
| Drawing conclusions from three sentences | The language switch was measured again with 100 sentences and a random-neuron control |

## Research value

Training-free ANN-to-SNN conversion and exponentially weighted spike codes existed before us. Our contribution is to combine them with text-free preparation and proximity-based early stopping, and to measure the result with controls on a 9-billion-parameter Turkish model.

### Earlier work and how we differ

| Work | What it did | Relation to ours |
| --- | --- | --- |
| [FS conversion, 2020](https://arxiv.org/abs/2002.00860) | Used the timing of spikes, not only their number; two spikes per neuron on average for images | The basis of the time code |
| [CSS / TMN, 2024](https://arxiv.org/abs/2408.17245) | A neuron that doubles its potential every step and fires +1/−1; image models and RoBERTa | The closest predecessor of our time code. They use a 1/2 threshold; we use 2/3 and early leaving |
| [SpikedAttention, 2024](https://papers.nips.cc/paper_files/paper/2024/hash/7c9341ad0263428b5057d92f4d88dfa0-Abstract-Conference.html) | Converted transformers without training, including softmax | More of the network is spiking than in ours; smaller models (Swin, BERT) |
| [LAS, 2025](https://arxiv.org/abs/2505.09659) | Reported loss-less conversion of large language models, up to OPT-66B | A fuller SNN than ours and loss-less; not compared under equal conditions |
| [FAS, 2025](https://arxiv.org/abs/2502.04405) | Conversion with fine-tuning followed by calibration | We do no training |
| [SpikeLLM, 2024](https://arxiv.org/abs/2407.04752) | Models of 7–70 billion parameters; chose important channels with calibration data | We use no real text |
| [SDLLM, 2026](https://arxiv.org/abs/2604.16475) | Replaced matrix multiplication with sparse addition and two-directional spikes | Closest in goal; uses a light fine-tuning step for sparsity |
| [Kirin, 2026](https://arxiv.org/abs/2602.08817) | Conversion that mixes integers and spikes; reported up to 84.66% lower energy | Close to our hybrid idea; percentages are not directly comparable because the baselines differ |
| [SpikingBrain, 2025](https://arxiv.org/abs/2509.05276) | Converted models of 7 and 76 billion parameters with additional training | We do no training; they also change the architecture for long text |
| [BiSpikCLM, 2026](https://arxiv.org/abs/2605.13859) | Removed softmax and trained by distillation | A fuller SNN, but it needs training |
| [Plug-and-Play Spiking Operators, 2026](https://arxiv.org/abs/2605.20289) | Converted softmax, SiLU and normalization to spikes without fine-tuning | A natural next step for the parts that are still classic in ours |

There are predecessors outside SNN research too:

- [SparQ](https://arxiv.org/abs/2312.04985) used selective reading in attention and the mean V idea without training.
- [FPTQ](https://arxiv.org/abs/2308.15987) showed that random vocabulary tokens work for 8-bit calibration.
- [Deja Vu](https://arxiv.org/abs/2310.17157) showed that each input needs only some of the neurons.
- [Bit-Pragmatic](https://arxiv.org/abs/1610.06920) proposed hardware that multiplies using only the non-zero bits; our time code is mathematically close to it.
- [Language-specific neurons](https://arxiv.org/abs/2402.16438) is the predecessor of our language-switching demo.

### Our contribution

1. **Text-free SNN preparation.** We took the random-token idea beyond 8-bit scales: neuron thresholds, spike steps and the resting current are found this way too.
2. **A listening window with an error bound.** In a gated (SiLU) MLP, a neuron decides how long to listen from its proximity to its firing point. On Bilge this removed about a quarter of the additions.
3. **A control showing that time really carries information.** Same spikes, shuffled timing: on Bilge, agreement fell from 86% to 9%.
4. **An application to an open Turkish model.** In our Hugging Face search for Bilge, none of the first 20 models had SNN in its name.
5. **Negative results.** The paths that failed are recorded with their numbers.

### Where it stands today

In our own judgement, the work is at the level of a technical report or a workshop paper. Two things are missing for a strong conference paper: a comparison with LAS, SpikeLLM and Kirin under equal conditions, and an energy measurement that includes memory. Our literature search was short, and we may have missed similar work.

## Value in other fields

Today the method makes most sense on hardware where the weights sit next to the computation, and in institutions that cannot share real data. Most of the benefits in the table have not yet been measured in place.

| Field | Possible value | Evidence today |
| --- | --- | --- |
| Neuromorphic and in-memory computing chips | Addition instead of multiplication could become a real energy gain | Theoretical; not tried on hardware |
| Servers that process long text | The V information of most earlier words can be skipped, which could reduce memory traffic | Share of silent words measured, speed not measured |
| Health, law and government, where data is confidential | Conversion needs no real text, so no data has to be shared | A property of the method |
| Interpretability | One can record which neuron fires when for every word | The code produces this; no visual demo yet |
| Turkish AI | Can be applied to other open models of the same architecture | Tried on two models (0.6 and 9 billion parameters) |
| Ordinary user computers | About 40% less memory than the original | Calculated; 8-bit or 4-bit versions are more practical for speed |
| Education and neuroscience | Shows proximity, timing and firing at work in a real language model | Conceptual |

## Limits and next steps

The results are promising, but they rest on small tests and a theoretical energy calculation.

- **Test size:** quality on Bilge was measured with 16 text pieces, and long text on the small model with 3.
- **Choice of settings:** settings were chosen on the small model with the old 120 questions. The reliable comparison is the 271-question set that was never used for tuning.
- **Architecture:** only the Qwen3 architecture and, before it, OPT-125M were tried.
- **Type of model:** Bilge-9B-base does not chat; it continues the text it is given. No chat version was tested.
- **Speed:** on two T4 GPUs one token takes 1.05 seconds, or 0.63 seconds with early leaving off. No GPU comparison with the 8-bit transformer was made.

Next steps:

- Compare with LAS, SpikeLLM and Kirin under equal conditions
- Compare speed with the 8-bit version in llama.cpp
- Convert softmax, normalization and the SiLU gate to spikes
- Measure energy, including memory, in a simulator or on real hardware
- Repeat the language demo on the SNN
- Inform BİLGEM about the work

## Reproduction and licence

The results were produced with a single setting. The code and raw results are [on GitHub](https://github.com/SyntheticCortex-Op-Sci-Test/Taksimdelisi-Bilge-9B-HybridSNN). The fields of the setting are, in order, the share of open neurons, the MLP output share, the input shares (attention/MLP) and the listening window.

```bash
S=e0.8:0.003:0.001/0.0001:0:1:0:0.5
python katman.py --model $M --veri $C --R 64 --kayit $H --yalniz_hazirlik   # text-free preparation
python zaman.py --model $M --veri $C --hazirlik $H --soru --deney int8 $S    # quality and answers
python zaman.py --model $M --veri $C --hazirlik $H --test 1 --denetim \
       --deney e0.8:0.003:0.001/0.0001                                       # real loop, shuffled timing
python zaman.py --model $M --veri $C --hazirlik $H --dikkat 5:1:3:0.1 --deney $S   # attention rule
python tmmlu.py --model $M --veri $C --hazirlik $H --hangi orijinal,int8,snn       # TurkishMMLU
```

| File | Purpose |
| --- | --- |
| `zaman.py` | Time code, listening window, energy count |
| `dikkat.py` | Silent far words in attention |
| `snn_bilge.py` | Impact threshold, resting current, spike step, 8-bit weights |
| `katman.py` | Text-free preparation with random tokens |
| `soru.py`, `tmmlu.py` | Answer test and TurkishMMLU |

Built with Bilge — https://bilge.gov.tr/license. This work has not been approved or endorsed by TÜBİTAK or TÜBİTAK BİLGEM.

## References

1. Stöckl, Maass (2020). [Optimized spiking neurons classify images with high accuracy through temporal coding with two spikes](https://arxiv.org/abs/2002.00860)
2. Gu et al. (2024). [TMN: A Lightweight Neuron Model for Efficient Nonlinear Spike Representation](https://arxiv.org/abs/2408.17245); earlier version titled Canonic Signed Spike Coding
3. Hwang et al. (2024). [SpikedAttention: Training-Free and Fully Spike-Driven Transformer-to-SNN Conversion](https://papers.nips.cc/paper_files/paper/2024/hash/7c9341ad0263428b5057d92f4d88dfa0-Abstract-Conference.html)
4. Chen et al. (2025). [LAS: Loss-less ANN-SNN Conversion for Fully Spike-Driven Large Language Models](https://arxiv.org/abs/2505.09659)
5. Chen et al. (2025). [FAS: Fast ANN-SNN Conversion for Spiking Large Language Models](https://arxiv.org/abs/2502.04405)
6. Xing et al. (2024). [SpikeLLM](https://arxiv.org/abs/2407.04752)
7. Xu et al. (2026). [Spike-driven Large Language Model (SDLLM)](https://arxiv.org/abs/2604.16475)
8. Wang et al. (2026). [Kirin: Improving ANN efficiency with SNN Hybridization](https://arxiv.org/abs/2602.08817)
9. Pan et al. (2025). [SpikingBrain: Spiking Brain-inspired Large Models](https://arxiv.org/abs/2509.05276)
10. Guo et al. (2026). [BiSpikCLM](https://arxiv.org/abs/2605.13859)
11. Yuan et al. (2026). [Plug-and-Play Spiking Operators](https://arxiv.org/abs/2605.20289)
12. Ribar et al. (2023). [SparQ Attention](https://arxiv.org/abs/2312.04985)
13. Li et al. (2023). [FPTQ: Fine-grained Post-Training Quantization](https://arxiv.org/abs/2308.15987)
14. Liu et al. (2023). [Deja Vu: Contextual Sparsity for Efficient LLMs at Inference Time](https://arxiv.org/abs/2310.17157)
15. Albericio et al. (2016). [Bit-pragmatic Deep Neural Network Computing](https://arxiv.org/abs/1610.06920)
16. Tang et al. (2024). [Language-Specific Neurons](https://arxiv.org/abs/2402.16438)
17. Yüksel et al. (2024). [TurkishMMLU](https://arxiv.org/abs/2407.12402)
18. Yang et al. (2025). [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388)
19. Horowitz (2014). [Computing's energy problem (and what we can do about it)](https://doi.org/10.1109/ISSCC.2014.6757323)
20. Han et al. (2015). [Learning both Weights and Connections for Efficient Neural Networks](https://arxiv.org/abs/1506.02626)
21. TÜBİTAK BİLGEM (2026). [Bilge-9B-base](https://huggingface.co/BILGEM-AI/Bilge-9B-base) and the [Bilge licence](https://bilge.gov.tr/license)
