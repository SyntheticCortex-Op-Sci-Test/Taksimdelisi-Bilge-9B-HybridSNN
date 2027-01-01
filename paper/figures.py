"""Draws Figures 2 to 5 of the paper from the raw outputs in ../results. No model is run.

    pip install numpy scipy matplotlib
    python figures.py [output folder]
"""
import math
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from checks import spike_train, steps_for  # noqa: E402
from tables import (FULL, FULL_NO_STOP, HYBRID, MAIN, REFERENCE, SMALL, additions, break_even_weight_read,  # noqa: E402
                    perplexity_change)

BLUE, ORANGE, AQUA, GREY, GRID, TEXT = "#257de0", "#f47230", "#00b894", "#8a8a85", "#e6e6e2", "#5a5a55"
DASH = (0, (3, 2))
plt.rcParams.update({
    "pdf.fonttype": 42, "font.family": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 8, "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": "#8c8c88", "axes.linewidth": 0.7, "axes.titlesize": 8.5,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.axisbelow": True, "legend.frameon": False,
})
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent / "figures")


def save(figure, name):
    OUT.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUT / name, bbox_inches="tight", pad_inches=0.02)
    plt.close(figure)
    print("written:", OUT / name)


def time_code():
    figure, (left, right) = plt.subplots(1, 2, figsize=(6.5, 2.25), gridspec_kw=dict(width_ratios=[1, 1.08], wspace=0.32))
    steps, potential = 5, 22.7 / 2**5
    left.axhline(0, color="#8c8c88", lw=0.7)
    for t in range(steps + 1):
        limit = 2 / 3 if t < steps else 0.5
        for sign in (1, -1):
            left.plot([t - 0.36, t + 0.36], [sign * limit] * 2, color=GREY, lw=1, ls=DASH)
        spike = int(potential >= limit) - int(potential <= -limit)
        color = {1: BLUE, -1: ORANGE, 0: "#b9b9b3"}[spike]
        left.plot([t, t], [0, potential], color=color, lw=1.6)
        left.plot(t, potential, "o", ms=5.5, color=color, mec="white", mew=0.8)
        left.text(t, 1.52, {1: "+1", -1: "\u22121", 0: "0"}[spike], ha="center", color=color if spike else TEXT)
        potential = 2 * (potential - spike)
    left.set_xticks(range(steps + 1), [str(2 ** (steps - t)) for t in range(steps + 1)])
    left.set(xlabel="weight of the time step", ylabel="potential before firing", ylim=(-1.45, 1.45), xlim=(-0.55, 5.55))
    left.set_title("(a)  22.7 is sent as 32 \u2212 8 \u2212 1 = 23", pad=15)

    rng, sizes = np.random.default_rng(5), np.logspace(0, 3, 13)
    lines = {"signed, threshold 1/2": [], "signed, threshold 2/3 (ours)": [], "binary digits of |n|, plus a sign": []}
    for size in sizes:
        x = rng.laplace(0, size / math.sqrt(2), 120000)
        lines["signed, threshold 1/2"].append(spike_train(x, steps_for(x), 0.5)[1].mean())
        lines["signed, threshold 2/3 (ours)"].append(spike_train(x, steps_for(x))[1].mean())
        lines["binary digits of |n|, plus a sign"].append(np.mean([bin(int(v)).count("1") for v in np.abs(np.rint(x[:40000]))]))
    for (name, values), color in zip(lines.items(), (ORANGE, BLUE, GREY)):
        right.plot(sizes, values, color=color, lw=2)
        right.text(1100, values[-1], name, color=color, va="center", fontsize=7.5)
    right.grid(axis="y", color=GRID, lw=0.6)
    right.set(xscale="log", xlim=(1, 1000), ylim=(0, 6), xlabel="root mean square of the input, in steps", ylabel="spikes per value")
    right.set_title("(b)  Spikes needed for the same integer", pad=15)
    save(figure, "fig_code.pdf")


def phase_resolution_and_pruning():
    read = lambda name: (SMALL / name).read_text(encoding="utf-8")
    first, second, pruning = read("34_dalga.txt"), read("35_dalga_ince.txt"), read("37_radyo.txt")
    resolution = lambda text: sorted((int(p), float(kl)) for p, kl in re.findall(r"^faz:(\d+):\d+\s.*?KL\) ([\d.]+)", text, re.M))
    product, shuffled = (float(re.search(rf"^{name}.*?KL\) ([\d.]+)", second, re.M)[1]) for name in ("carpma", "rfaz"))
    figure, (left, right) = plt.subplots(1, 2, figsize=(6.5, 2.3), gridspec_kw=dict(wspace=0.3))
    for text, marker, style, name in ((first, "o", (0, (4, 1.5)), "318-token sample"), (second, "s", "-", "597-token sample")):
        left.plot(*zip(*resolution(text)), marker=marker, ms=5, color=BLUE, lw=1.6, ls=style, mec="white", mew=0.7, label=name)
    left.axhline(product, color=GREY, lw=1.1, ls=DASH)
    left.text(15, product * 0.93, "spiking product of Q and K", color=TEXT, va="top", fontsize=7.5)
    left.axhline(shuffled, color=ORANGE, lw=1.4)
    left.text(4600, shuffled * 0.86, "phases shuffled between words", color=ORANGE, va="top", ha="right", fontsize=7.5)
    left.set_xscale("log", base=2)
    left.set_yscale("log")
    left.set_xticks([16, 64, 256, 1024, 4096], ["16", "64", "256", "1024", "4096"])
    left.set(xlabel="phase steps per turn", ylabel="KL from the 8-bit reference", ylim=(0.025, 15))
    left.grid(axis="y", color=GRID, lw=0.6)
    left.legend(loc="upper right", bbox_to_anchor=(1.02, 0.84), fontsize=7.5)
    left.set_title("(a)  Resolution of the phase")

    rows = re.findall(r"^adim=10,Rk=16(?:,M=16,pay=(-?\d+))? .*?kayıp % *([\d.]+) \| sapma \(KL\) ([\d.]+).*?toplama (\d+)", pruning, re.M)
    points = [(int(adds), float(kl), f"{int(margin) + 7} points" if margin else "no pruning", float(loss)) for margin, loss, kl, adds in rows]
    right.plot([p[0] for p in points], [p[1] for p in points], marker="o", ms=5.5, color=BLUE, lw=1.6, mec="white", mew=0.7)
    for (x, y, name, loss), (dx, dy, side) in zip(points, ((6, -13, "right"), (3, 7, "left"), (7, 2, "left"), (8, -2, "left"))):
        right.annotate(f"{name}  ({loss:+.0f}% ppl)", (x, y), (dx, dy), textcoords="offset points", ha=side, fontsize=7.5, color=TEXT)
    right.set(yscale="log", ylim=(0.035, 1.3), xlim=(50, 205), xlabel="additions per head and word pair", ylabel="KL from the 8-bit reference")
    right.grid(axis="y", color=GRID, lw=0.6)
    right.set_title("(b)  Limit of the frequency pruning")
    save(figure, "fig_phase.pdf")


def perplexity_by_text():
    rng = np.random.default_rng(2)
    figure, axes = plt.subplots(1, 2, figsize=(6.5, 2.35), sharey=True, gridspec_kw=dict(wspace=0.08))
    for axis, key, name in zip(axes, ("kisa", "uzun"), ("(a)  24 segments of 256 tokens", "(b)  6 segments of 2,048 tokens")):
        axis.axhline(0, color="#8c8c88", lw=0.8)
        axis.grid(axis="y", color=GRID, lw=0.6)
        for i, (model, color) in enumerate(((HYBRID, ORANGE), (FULL, BLUE), (FULL_NO_STOP, AQUA))):
            each = 100 * (np.exp(np.array(MAIN[model][key]) - np.array(MAIN[REFERENCE][key])) - 1)
            mean, half = perplexity_change(MAIN[model][key], MAIN[REFERENCE][key])
            axis.plot(i - 0.17 + rng.uniform(-0.09, 0.09, len(each)), each, "o", ms=4, color=color, alpha=0.55, mew=0)
            axis.errorbar(i + 0.17, mean, yerr=half, fmt="D", ms=5.5, color=color, mec="white", mew=0.8, elinewidth=1.6, capsize=3)
            axis.text(i + 0.26, mean, f"{mean:.1f}%", va="center", fontweight="bold")
        axis.set_xticks(range(3), ["Stage I\nhybrid", "Stage II\nfull", "Stage II, no\nearly stopping"])
        axis.set_xlim(-0.5, 2.72)
        axis.set_title(name)
    axes[0].set_ylabel("perplexity increase (%)")
    save(figure, "fig_ppl.pdf")


def energy():
    parts = additions(FULL)
    total = sum(parts.values())
    reads = total - parts["Q.K"] - parts["transfer of values"] - parts["resting current"]
    counts = MAIN[FULL]["sayim"]
    frequencies = counts["qk"] / 3 / (counts["cift"] * 32)
    figure, (left, right) = plt.subplots(1, 2, figsize=(6.5, 2.45), gridspec_kw=dict(wspace=0.3))
    e = np.logspace(-2, 2.5, 400)
    left.axhline(1, color="#8c8c88", lw=0.8)
    for operations, color, name, y, va in ((1.0, BLUE, "vs. dense 8-bit", 1.165, "top"), (0.89, ORANGE, "vs. equally sparse 8-bit", 1.375, "bottom")):
        left.plot(e, (0.1 * total + reads * e) / (operations * (0.3 + e)), color=color, lw=2)
        left.plot(break_even_weight_read(operations), 1, "o", ms=6, color=color, mec="white", mew=1, zorder=5)
        left.text(290, y, name, color=color, fontsize=7.5, va=va, ha="right")
    for x, name in ((1.25, "8 KB"), (12.5, "1 MB"), (160, "DRAM")):
        left.plot([x, x], [0, 0.1], color=GREY, lw=1)
        left.text(x, 0.13, name, ha="center", color=TEXT, fontsize=7.5)
    left.set(xscale="log", xlim=(0.01, 300), ylim=(0, 1.5), xlabel="energy to read one 8-bit weight (pJ)", ylabel="energy ratio, SNN / transformer")
    left.grid(axis="y", color=GRID, lw=0.6)
    left.set_title("(a)  Where the gain holds: weight reads")

    table = np.logspace(-2, 2, 300)
    products = 0.3 * 128
    right.axhline(products, color=GREY, lw=1.6, ls=(0, (4, 2)))
    right.plot(table, 0.3 * frequencies + frequencies * table, color=BLUE, lw=2)
    right.plot((products - 0.3 * frequencies) / frequencies, products, "o", ms=6, color=BLUE, mec="white", mew=1, zorder=5)
    right.text(95, 33, "8-bit products, 38.4 pJ", color=TEXT, fontsize=7.5, va="top", ha="right")
    right.text(0.012, 11.2, "phase and amplitude", color=BLUE, fontsize=7.5)
    for x, shift, name in ((5, 0.8, "2 small"), (25, 1.2, "1 MB")):
        right.plot([x, x], [8, 13], color=GREY, lw=1)
        right.text(x * shift, 14.5, name, ha="center", color=TEXT, fontsize=7.5)
    right.set(xscale="log", yscale="log", xlim=(0.01, 100), ylim=(8, 8000), xlabel="table energy per frequency (pJ)", ylabel="pJ per head and word pair")
    right.grid(axis="y", color=GRID, lw=0.6)
    right.set_title("(b)  Cost of one Q\u00b7K score")
    save(figure, "fig_energy.pdf")


if __name__ == "__main__":
    time_code()
    phase_resolution_and_pruning()
    perplexity_by_text()
    energy()
