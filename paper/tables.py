"""Recomputes the numbers in the paper's tables from the raw outputs in ../results. No model is run.

    pip install numpy scipy
    python tables.py

The correct answers of TurkishMMLU are not stored in this repository. They are downloaded once from
Hugging Face (AYueksel/TurkishMMLU) and kept in .cache/.
"""
import json
import math
import re
import sys
import urllib.request
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
BILGE = RESULTS / "day2" / "bilge"
SMALL = RESULTS / "day2" / "yaris"
sys.path.insert(0, str(HERE.parent / "src"))
from sorular_ import sorular, yeni_sorular  # noqa: E402  the older and the newer known-answer prompts

# names used in the raw files (Turkish) -> names used in the paper
NAMES = {
    "düz 8 bit": "8-bit transformer",
    "1. gün hibrit": "Stage I hybrid",
    "dalga + uzak nöron kuralı": "Stage II full SNN",
    "dalga": "Stage II, no early stopping",
}
MODELS = list(NAMES.values())
REFERENCE, HYBRID, FULL, FULL_NO_STOP = MODELS

# Bilge-9B
LAYERS, HIDDEN, MLP, HEADS, KV_HEADS, HEAD_DIM, VOCAB = 36, 4096, 14336, 32, 8, 128, 144000
LAYER_WEIGHTS = LAYERS * ((HEADS + 2 * KV_HEADS) * HEAD_DIM * HIDDEN + HEADS * HEAD_DIM * HIDDEN + 3 * MLP * HIDDEN)
RESTING = 64 * LAYERS * HIDDEN * 3.5 / LAYER_WEIGHTS  # additions of the resting current per layer weight

# energy in pJ at 45 nm (Horowitz 2014)
ADD, MULTIPLY_ADD = 0.1, 0.3


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rename(d):
    """Keeps the entries that belong to one of the four models, under their names in the paper."""
    return {NAMES[k.replace(" (yönergeli)", "")]: v for k, v in d.items() if k.replace(" (yönergeli)", "") in NAMES}


# ---------------------------------------------------------------- statistics
def perplexity_change(model, reference):
    """Mean rise in perplexity in percent and the half width of its 95% t interval. Inputs: cross-entropy per segment."""
    d = np.array(model) - np.array(reference)
    n = len(d)
    half = stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / math.sqrt(n)
    return 100 * (math.exp(d.mean()) - 1), 100 * half


def paired_interval(a, b):
    """Difference of two accuracies on the same questions in percentage points, with its 95% t interval."""
    d = a - b
    half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / math.sqrt(len(d))
    return 100 * d.mean(), 100 * (d.mean() - half), 100 * (d.mean() + half)


def mcnemar(a, b):
    """Exact two-sided McNemar test. Returns the number of questions only a / only b gets right and p."""
    only_a, only_b = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    return only_a, only_b, stats.binomtest(min(only_a, only_b), only_a + only_b).pvalue if only_a + only_b else 1.0


# ---------------------------------------------------------------- main exam
MAIN = rename(load(BILGE / "son_sinav.json"))
TURKISH = np.array([prompt[0].endswith(" tr") for prompt in yeni_sorular() + sorular()])
CORRECT = {m: np.array([bool(x[0]) for x in MAIN[m]["yeni"] + MAIN[m]["eski"]]) for m in MODELS}


def answers_kept(model, only_turkish=False):
    mask = CORRECT[REFERENCE] & (TURKISH if only_turkish else True)
    return int((CORRECT[model] & mask).sum()), int(mask.sum())


# ---------------------------------------------------------------- TurkishMMLU
def correct_options():
    cache = HERE / ".cache" / "turkishmmlu_answers.json"
    if not cache.exists():
        answers = []
        for offset in range(0, 900, 100):
            url = ("https://datasets-server.huggingface.co/rows?dataset=AYueksel/TurkishMMLU"
                   f"&config=All&split=test&offset={offset}&length=100")
            rows = json.load(urllib.request.urlopen(url, timeout=60))["rows"]
            answers += [r["row"]["answer"] for r in rows]
        cache.parent.mkdir(exist_ok=True)
        cache.write_text(json.dumps(answers))
    return json.loads(cache.read_text())


def turkishmmlu():
    """For both prompt wordings: which of the 900 questions does each model answer correctly?"""
    answers, out = correct_options(), {}
    for wording, scores in (("without instruction", load(BILGE / "son_sinav.json")["tmmlu"]),
                            ("with instruction", load(BILGE / "son_sinav_yonergeli.json")["tmmlu"])):
        out[wording] = {m: np.array([int(np.argmax(s[str(i)]) == answers[i]) for i in range(900)], float)
                        for m, s in rename(scores).items()}
    return out


# ---------------------------------------------------------------- operation counts
PARTS = {"attention input": "a_giris", "attention output": "a_cikis", "gate branch": "kapi", "signal branch": "sinyal",
         "MLP output": "mlp_cikis", "Q.K": "qk", "transfer of values": "v"}


def additions(model):
    """Additions per token divided by the number of layer weights, by part."""
    counts = MAIN[model]["sayim"]
    return {part: counts.get(key, 0) / LAYER_WEIGHTS for part, key in PARTS.items()} | {"resting current": RESTING}


def energy_with_tables(words, reads, energy_per_read, extra_additions=0):
    """Energy ratio to dense 8-bit arithmetic when the cosine table is counted. `words`: average words in context.
    The counts per pair of head and word are those measured on the short texts."""
    counts = MAIN[FULL]["sayim"]
    pairs_measured = counts["cift"] * HEADS
    frequencies, value_additions = counts["qk"] / 3 / pairs_measured, counts["v"] / pairs_measured
    weights = sum(counts[PARTS[p]] for p in list(PARTS)[:5]) + RESTING * LAYER_WEIGHTS
    pairs = words * LAYERS * HEADS
    snn = ADD * (weights + pairs * (frequencies * (3 + extra_additions) + value_additions))
    snn += pairs * frequencies * reads * energy_per_read
    return snn / (MULTIPLY_ADD * (LAYER_WEIGHTS + 2 * HEAD_DIM * pairs))


def break_even_weight_read(operations=1.0):
    """Energy of one 8-bit weight read (pJ) at which the SNN and an 8-bit model with this share of operations are equal."""
    a = additions(FULL)
    total, reads = sum(a.values()), sum(v for k, v in a.items() if k not in ("Q.K", "transfer of values", "resting current"))
    return (operations * MULTIPLY_ADD - ADD * total) / (reads - operations)


# ---------------------------------------------------------------- printing
def title(text):
    print(f"\n{text}\n" + "-" * len(text))


def main():
    title("Table 2. Bilge-9B, main results")
    ref = MAIN[REFERENCE]
    print(f"perplexity of the 8-bit transformer: short {math.exp(np.mean(ref['kisa'])):.2f}, long {math.exp(np.mean(ref['uzun'])):.2f}")
    for m in MODELS[1:]:
        (s, sh), (l, lh) = (perplexity_change(MAIN[m][k], ref[k]) for k in ("kisa", "uzun"))
        total = sum(additions(m).values())
        print(f"{m:28s} answers {answers_kept(m)[0]}/{answers_kept(m)[1]}, Turkish {answers_kept(m, True)[0]}/{answers_kept(m, True)[1]}"
              f" | short {s:+.1f}% ±{sh:.1f} | long {l:+.1f}% ±{lh:.1f} | same token {MAIN[m]['ozet']['ayni']:.0f}% / {MAIN[m]['ozet']['ayni_uzun']:.0f}%"
              f" | open neurons {100 * MAIN[m]['sayim']['acik']:.0f}% | additions {total:.2f} | energy {total * ADD / MULTIPLY_ADD:.2f}")
    for a, b in ((FULL, HYBRID), (FULL_NO_STOP, FULL)):
        for key, name in (("kisa", "short"), ("uzun", "long")):
            d, h = perplexity_change(MAIN[a][key], MAIN[b][key])
            print(f"paired difference, {a} minus {b}, {name}: {d:+.1f}% [{d - h:+.1f}, {d + h:+.1f}]")

    title("Table 3. TurkishMMLU")
    exam = turkishmmlu()
    for wording, right in exam.items():
        print(f"{wording}: " + ", ".join(f"{m} {int(right[m].sum())}" for m in MODELS))
        for m in MODELS[1:]:
            d, lo, hi = paired_interval(right[m], right[REFERENCE])
            kept = 100 * (right[m] * right[REFERENCE]).sum() / right[REFERENCE].sum()
            print(f"  {m:28s} {d:+.1f} [{lo:+.1f}, {hi:+.1f}], p = {mcnemar(right[m], right[REFERENCE])[2]:.2f}, keeps {kept:.1f}% of the correct answers")
    both = {m: sum(right[m] for right in exam.values()) / 2 for m in MODELS}
    for a, b in ((HYBRID, REFERENCE), (FULL, REFERENCE), (FULL_NO_STOP, REFERENCE), (FULL, HYBRID)):
        print("both wordings, {} minus {}: {:+.1f} [{:+.1f}, {:+.1f}]".format(a, b, *paired_interval(both[a], both[b])))

    title("Table 5. Energy ratio with cosine-table reads")
    measured = MAIN[FULL]["sayim"]["cift"] / LAYERS
    for words in (measured, 1024, 8192):
        print(f"{words:6.0f} words in context: tables not counted {energy_with_tables(words, 0, 0):.2f}, "
              f"two small tables {energy_with_tables(words, 2, 2.5, 1):.2f}, one 1 MB table {energy_with_tables(words, 1, 25):.2f}")
    print(f"break-even energy of a weight read: {break_even_weight_read():.2f} pJ against dense 8-bit arithmetic, "
          f"{break_even_weight_read(0.89):.2f} pJ against an equally sparse 8-bit model")

    title("Table 6. Integer additions and 8-bit signals (24 other short texts)")
    extra = load(BILGE / "elestiri_testi.json")
    base, *others = extra
    base = extra[base]
    for name, label in zip(others, ("full SNN", "8-bit signals", "8-bit signals, silent neurons", "full SNN, integer additions")):
        r = extra[name]
        kept = [bool(x) and bool(y) for x, y in zip(r["s"], base["s"])]
        print("{:30s} short {:+.1f}% ±{:.1f} | long {:+.1f}% ±{:.1f} | ".format(label, *perplexity_change(r["k"], base["k"]), *perplexity_change(r["u"], base["u"]))
              + f"answers {sum(kept)}, Turkish {sum(k and t for k, t in zip(kept, TURKISH))}")

    title("Table 11. Additions per layer weight")
    for part in additions(FULL):
        print(f"{part:20s}" + "".join(f"{additions(m)[part]:8.3f}" for m in MODELS[1:]))
    print(f"{'sum':20s}" + "".join(f"{sum(additions(m).values()):8.2f}" for m in MODELS[1:]))
    print(f"{'output layer':20s}{'classic':>8s}" + "".join(f"{MAIN[m]['sayim']['cikti'] / (VOCAB * HIDDEN):8.2f}" for m in MODELS[2:]))

    title("Tables 7, 10 and 12: lines of the raw output files (in Turkish, see ../results/README.md)")
    for path, pattern in ((SMALL / "49_kucuk_kural_acik.txt", r"^(kısa|yeni|uzun %)"), (RESULTS / "bilge-9b" / "2_snn.txt", r"^(int8|e0)"),
                          (RESULTS / "bilge-9b" / "7_dil.txt", r"^kapatılan")):
        for line in path.read_text(encoding="utf-8").split("\n"):
            if re.match(pattern, line):
                print(f"{path.name}: {line[:230]}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
