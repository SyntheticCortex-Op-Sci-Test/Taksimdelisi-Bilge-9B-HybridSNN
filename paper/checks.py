"""Numerical checks of the propositions and error figures in the paper. Synthetic inputs only, no model. About 20 seconds.

    pip install numpy
    python checks.py
"""
import math

import numpy as np

rng = np.random.default_rng(7)


def spike_train(x, steps, threshold=2 / 3):
    """The time code of Section 4.1. Returns the transmitted integers, the spikes per value and the largest potential."""
    potential = x / 2.0**steps
    total, spikes, largest = np.zeros_like(x), np.zeros_like(x), 0.0
    for t in range(steps + 1):
        largest = max(largest, float(np.abs(potential).max()))
        limit = threshold if t < steps else 0.5
        spike = (potential >= limit).astype(float) - (potential <= -limit)
        total += 2.0 ** (steps - t) * spike
        spikes += np.abs(spike)
        potential = 2 * (potential - spike)
    return total, spikes, largest


def steps_for(x):
    return max(1, math.ceil(math.log2(np.abs(x).max())))


def naf_weight(n):
    """Number of non-zero digits of the non-adjacent form: the ones in 3|n| xor |n|."""
    n = np.abs(n).astype(np.int64)
    x = (3 * n) ^ n
    return sum((x >> i) & 1 for i in range(40))


def propositions():
    print("Propositions 1 and 2")
    inputs = {"normal": rng.normal(0, 30, 300000), "Laplace": rng.laplace(0, 8, 300000),
              "uniform": rng.uniform(-1000, 1000, 300000), "heavy tails": np.clip(rng.standard_t(2, 300000) * 20, -30000, 30000)}
    for name, x in inputs.items():
        n, spikes, largest = spike_train(x, steps_for(x))
        more = spikes.mean() / naf_weight(np.rint(x)).mean() - 1
        print(f"  {name:12s} equals round(x): {100 * (n == np.rint(x)).mean():.2f}% | largest |x - n| {np.abs(x - n).max():.3f}"
              f" | largest |V| {largest:.4f} | {100 * more:.1f}% more spikes than the non-adjacent form")
    x = np.arange(-20000, 20001).astype(float)
    n, spikes, _ = spike_train(x, 15)
    print(f"  integers -20000..20000: transmitted exactly {100 * (n == x).mean():.0f}%, spike count equals the non-adjacent form {100 * (spikes == naf_weight(x)).mean():.0f}%")
    x = rng.laplace(0, 7, 300000)
    half, two_thirds = (spike_train(x, steps_for(x), t)[1].mean() for t in (0.5, 2 / 3))
    print(f"  threshold 1/2 needs {half:.2f} spikes per value, threshold 2/3 needs {two_thirds:.2f}: {100 * (half / two_thirds - 1):.0f}% more")


def early_stopping():
    print("Early stopping (Section 4.4)")
    x = rng.normal(0, 200, 400000)
    steps = 11
    for skipped in range(1, 6):
        potential, n = x / 2.0**steps, np.zeros_like(x)
        for t in range(steps + 1):
            limit = 2 / 3 if t < steps else 0.5
            spike = (potential >= limit).astype(float) - (potential <= -limit)
            if steps - t >= skipped:
                n += 2.0 ** (steps - t) * spike
            potential = 2 * (potential - spike)
        error = x - n
        print(f"  last {skipped} steps skipped: rms error {error.std() / 2**skipped:.3f} x 2^{skipped} (assumed {1 / math.sqrt(12):.3f}), largest {np.abs(error).max() / 2**skipped:.3f} x 2^{skipped}")
    g = np.linspace(-20, 20, 2000001)
    sigma = 1 / (1 + np.exp(-g))
    ratio = np.abs(sigma + g * sigma * (1 - sigma)) / (sigma + 0.1)
    print(f"  slope of SiLU / (sigma + 0.1): at most {ratio.max():.3f}, at g = {g[ratio.argmax()]:.2f}")


def rounding():
    print("Rounding errors (Table 9)")
    d = rng.uniform(0, 8, 1000000)
    error = np.abs(2.0 ** (-np.rint(4 * d / math.log(2)) / 4) / np.exp(-d) - 1)
    print(f"  softmax share, p1 = 4: at most {100 * error.max():.1f}%, {100 * error.mean():.1f}% on average")
    g, r = np.linspace(-12, 12, 2000001), 32
    tau = np.floor(r * np.abs(g) / math.log(2) + 0.5)
    kappa = np.rint(r * np.log2(1 + 2.0 ** (-tau / r)))
    error = np.abs(2.0 ** (-np.where(g >= 0, kappa, tau + kappa) / r) * (1 + np.exp(-g)) - 1)
    print(f"  sigma(g), r = 32: at most {100 * error.max():.1f}%")


def phase_amplitude():
    print("Phase-amplitude scores on random Gaussian vectors (Section 5.3)")
    count, half = 20000, 64
    q, k = rng.normal(size=(count, 2 * half)), rng.normal(size=(count, 2 * half))
    omega = 1e6 ** (-np.arange(half) / half)
    place_q, place_k = (rng.integers(0, 2048, (count, 1)) * omega for _ in range(2))

    def rotate(x, angle):
        a, b = x[:, :half], x[:, half:]
        return np.concatenate([a * np.cos(angle) - b * np.sin(angle), b * np.cos(angle) + a * np.sin(angle)], 1)

    def polar(x):
        return np.hypot(x[:, :half], x[:, half:]), np.arctan2(x[:, half:], x[:, :half])

    exact = (rotate(q, place_q) * rotate(k, place_k)).sum(1)
    (aq, pq), (ak, pk) = polar(q), polar(k)
    print(f"  identity with the rotary product: largest difference {np.abs((aq * ak * np.cos(pq + place_q - pk - place_k)).sum(1) - exact).max():.0e}")
    for P, R in ((1024, 32), (4096, 128)):
        steps = lambda angle: np.rint(P * angle / (2 * math.pi))
        cosine = np.cos(2 * math.pi * ((steps(pq + place_q) - steps(pk + place_k)) % P) / P)
        log_a = np.rint(R * np.log2(aq)) / R + np.rint(R * np.log2(ak)) / R
        one_table = (2.0**log_a * cosine).sum(1)
        log_c = np.rint(512 * np.log2(np.maximum(np.abs(cosine), 2.0**-40))) / 512
        two_tables = (np.sign(cosine) * 2.0 ** (log_a + log_c)).sum(1)
        mean = lambda s: 100 * np.abs(s - exact).mean() / np.abs(exact).mean()
        print(f"  P = {P}, R = {R}: mean error {mean(one_table):.2f}% of the mean |q.k|, with two small tables {mean(two_tables):.2f}%")

    def eight_bit(x):
        scale = np.abs(x).max(1, keepdims=True) / 127
        return np.rint(x / scale) * scale

    product = (eight_bit(rotate(q, place_q)) * eight_bit(rotate(k, place_k))).sum(1)
    print(f"  8-bit q and k, one scale per vector: {100 * np.abs(product - exact).mean() / np.abs(exact).mean():.2f}%")


def rotating_neuron(steps=13):
    print("Rotating neuron (Section 5.2)")
    angle = rng.uniform(-math.pi / 2, math.pi / 2, 300000)
    a, b, phase = np.cos(angle), np.sin(angle), np.zeros_like(angle)
    for i in range(steps):
        s = np.where(b >= 0, 1.0, -1.0)
        a, b = a + s * b * 2.0**-i, b - s * a * 2.0**-i
        phase += s * math.atan(2.0**-i)
    error = np.abs(phase - angle).max()
    print(f"  {steps} steps: largest phase error {error:.1e} rad = {error * 4096 / (2 * math.pi):.2f} phase steps")


if __name__ == "__main__":
    for check in (propositions, early_stopping, rounding, phase_amplitude, rotating_neuron):
        check()
