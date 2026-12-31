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

**Let far-away words stay silent** (for long texts):

```python
model.config.silent_words = True
```

## Good to know

- This is a **base model**. It continues your text; it is not a chat assistant.
- It is a **hybrid**: softmax, normalization, the gate and the output layer work the classic way.
- The energy figures are **calculated**, not measured, and do not include memory. They matter most on spiking or in-memory hardware. On an ordinary computer or GPU, expect it to be slower than a plain 8-bit model.
- It needs `transformers` with `trust_remote_code=True`. It does not open in LM Studio or Ollama.
- Like every language model, it can be wrong or biased. Check important answers.

## Read more

The full story, with the math, every test and what did not work:

- [Report in English (PDF)](Bilge-9B-SNN_Report_EN_Baran-Akyol.pdf)
- [Rapor, Türkçe (PDF)](Bilge-9B-SNN_Rapor_TR_Baran-Akyol.pdf)

## License and credits

- **Built with Bilge** — https://bilge.gov.tr/license. The original model is by TÜBİTAK BİLGEM and is shared under the Bilge Community License 1.0. The same license applies here; see `LICENSE` and `NOTICE`.
- **What was changed:** the weights inside the layers were stored in 8 bits, and spike steps, neuron thresholds and a resting current were added. No training was done.
- This is an independent project by Baran Akyol. It has not been approved, tested or endorsed by TÜBİTAK or TÜBİTAK BİLGEM.
