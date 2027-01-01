# Paper

**From Hybrid to Fully Spiking: Training-Free Conversion of a 9B Language Model with Phase-Amplitude Attention**, Baran Akyol, January 2027.

The paper merges the two reports in [`../reports/`](../reports). The arXiv link will be added here once the paper is online.

## Scripts

They recompute the numbers and figures of the paper from the raw outputs in [`../results/`](../results). No model is run and no GPU is needed.

| File | What it does |
| --- | --- |
| `tables.py` | Main results, TurkishMMLU with intervals and McNemar tests, energy with table and weight reads, integer additions, operation counts |
| `checks.py` | Numerical checks of Propositions 1 and 2 and of all rounding errors, on synthetic inputs |
| `figures.py` | Figures 2 to 5 as PDF |

```bash
pip install numpy scipy matplotlib
python tables.py
python checks.py
python figures.py
```

`tables.py` downloads the correct answers of TurkishMMLU once from Hugging Face.

## Final edits: where the paper differs from the reports

The reports stay as they were published. Where they differ, the paper is the valid version.

- **Intervals** use the t distribution instead of two standard errors. They are slightly wider, most of all for the six long texts.
- **Energy.** The effect of reading weights and tables is now calculated. The saving holds only if reading an 8-bit weight costs less than about 0.9 pJ.
- **Choice of settings.** The second report says that settings were chosen on texts outside the exams. In fact some passages used on the small model also occur in the Bilge-9B texts, and the Turkish known-answer prompts were looked at on the small model. TurkishMMLU was never used for tuning.
- **Sample size.** In the two added tests, the small model was measured on 12 short texts and one long text, not on 24.
- **Pruning.** The final limit is 10 points, not 9. On short texts of Bilge-9B a score needs 171 additions; the value of 151 belongs to the small model.
- **Related work.** PolarQuant, Shift-Accumulate Attention, RoFormer and the non-adjacent form are now cited.
