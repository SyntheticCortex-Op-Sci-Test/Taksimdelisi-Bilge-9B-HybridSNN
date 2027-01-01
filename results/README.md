# Raw results

Every file is the direct output of a test. The printed text is in Turkish.

| Word | Meaning |
| --- | --- |
| `kayıp` | rise in perplexity compared with the original |
| `uyum`, `aynı token` | same next token as the original |
| `koruma` | known answers kept (candidates / open) |
| `açık` | share of open neurons |
| `toplama/çarpma` | additions divided by the multiplications they replace |
| `enerji` | calculated energy, 8-bit transformer = 1 |
| `sızıntı`: `yakinlik` / `sabit` / `karisik` | decay by proximity / equal for all / random |

## `bilge-9b/`

| File | Test |
| --- | --- |
| `1_hazirlik.txt` | Text-free preparation |
| `2_snn.txt` | 8-bit versus SNN, three shares of open neurons |
| `3_snn_attention.txt` | The same with silent words in attention |
| `4_attention_uzun.txt` | Silent words on 1,024-token text |
| `5_denetim.txt` | Real spike loop and shuffled timing |
| `6_sonme.txt` | Decay by proximity |
| `7_dil.txt` | Closing language neurons |
| `8_paket_dogrulama.txt` | The downloadable package checked against the original and the research code |
| `9_turkishmmlu_900.txt`, `tmmlu_cevap_Bilge-9B-base.json` | TurkishMMLU, 900 questions, and the score of every option |
| `10_uzun_metin_2048.txt`, `11_uzun_metin_2048_attention.txt` | 2,048-token text without and with silent words |


## `qwen3-0.6b/`

| File | Test |
| --- | --- |
| `04`, `05`, `09` | Leak formula, choosing neurons without text, fineness of the input spikes |
| `10_zaman_kodlu_tum_adaylar.txt` | All candidates of the time-coded SNN |
| `11`, `13`, `14` | Silent words in attention |
| `12_noron_silme_ve_sonme_denetimi.txt` | Permanent deletion of neurons, control of the decay |
| `15_turkishmmlu_900.txt`, `tmmlu_cevap_qwen3-0.6b.json` | TurkishMMLU, 900 questions |
| `16`, `17` | 2,048-token text without and with silent words |

## `day2/`

| File or folder | Contents |
| --- | --- |
| `KANITLAR.md` | Every number of the two-day report, with its source and its limits (Turkish) |
| `LAB_LOG_TR.md` | Lab log of day 2, including failed ideas (Turkish) |
| `bilge/` | Bilge-9B: final exam (`son_sinav`), with the instruction prompt (`son_sinav_yonergeli`), added tests (`elestiri_testi`), speed (`dalga_hiz`), first exam with 16-bit scores (`dalga_sinav`), day 1 exam with ties shared (`esitlik_payi`) |
| `bilge/paket/` | The downloadable full SNN package: conversion, comparison with the research code, exam, speed |
| `yaris/` | Qwen3-0.6B: all 50 tests in the order they were run |

**Note on `9_turkishmmlu_900.txt`:** its scores were rounded to 16 bits and many options came out equal. The corrected numbers are in `day2/bilge/`.
