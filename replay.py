#!/usr/bin/env python3
"""Regenerate Table 3 of Ibrahim et al., Sci Rep 15: 21539 (2025), doi:10.1038/s41598-025-06552-2,
("The weight and Bias of hidden and output layers for 32 neurons") from MATLAB's default random
stream (rng('default'), Mersenne Twister seed 5489, the same as rng(0)), with NumPy only.

Recipe (see README.md; stream positions are 0-based here):

  T                    z = randn(96,1);  T = z(65:96)                      (draws 64..95)
  Tc Vc Tm dHm Molality
                       x = 2*rand(568,1) - 1                                (MATLAB's rands)
                       W = reshape(x(310:469), 32, 5)                       (doubles 309..468)
                       W = 2.8 * W ./ sqrt(sum(W.^2, 2))                    (each row has length 2.8)
  Hidden layer Bias    2.8 * linspace(-1, 1, 32)' .* sign(W(:,1))           (no further draws)
  phi, gamma, a_w      reshape(x(470:565), 3, 32)'                          (doubles 469..564)
  Output layer Bias    x(566:568)                                           (doubles 565..567)

Every cell is compared as printed text: format(generated, '.4f') must equal the printed cell.
Writes compare.csv (published, generated, diff per column).  Exit status 1 on any mismatch.
"""
import csv
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TABLE = HERE / "table3_weights_biases.csv"
SEED = 5489                      # MATLAB rng('default') == rng(0)
SCALE = 2.8                      # row length of the five normalised weight columns

# ---------------------------------------------------------------- MATLAB randn (ziggurat on MT19937)
R_TAIL = 3.6541528853610088        # start of the tail (Marsaglia & Tsang, 256 layers)


def _ziggurat_tables():
    M = 2.0 ** 52
    v = R_TAIL * math.exp(-R_TAIL ** 2 / 2) + math.sqrt(math.pi / 2) * math.erfc(R_TAIL / math.sqrt(2))
    w, k, f = [0.0] * 256, [0.0] * 256, [0.0] * 256
    x1 = R_TAIL
    w[255], f[255] = x1 / M, math.exp(-0.5 * x1 * x1)
    k[0], w[0], f[0] = int(x1 * f[255] / v * M), v / f[255] / M, 1.0
    for i in range(254, 0, -1):
        x = math.sqrt(-2 * math.log(v / x1 + f[i + 1]))
        k[i + 1], w[i], f[i] = int(x / x1 * M), x / M, math.exp(-0.5 * x * x)
        x1 = x
    k[1] = 0.0
    return w, k, f


def matlab_randn(n, seed=SEED):
    """n draws of MATLAB's randn after rng('default').  Per draw: two 32-bit words a, b;
    layer = (b >> 24) + 1 mod 256; mantissa = ((a >> 3) << 24 | b & 0xFFFFFF) - 2**52 (53 bits,
    signed); accepted when below the layer's bound, else a wedge test with one 53-bit uniform
    (two words) or, in the base layer, the tail algorithm (two uniforms per try)."""
    w, k, f = _ziggurat_tables()
    words = np.random.RandomState(seed).randint(0, 2 ** 32, size=int(n * 2.4) + 400, dtype=np.uint32)
    words = [int(x) for x in words]
    pos = 0

    def nxt():
        nonlocal pos
        pos += 1
        return words[pos - 1]

    def u53():
        a, b = nxt() >> 5, nxt() >> 6
        return (a * 67108864.0 + b) / 9007199254740992.0

    out = np.empty(n)
    for j in range(n):
        while True:
            a, b = nxt(), nxt()
            layer = ((b >> 24) + 1) & 255
            q = (((a >> 3) << 24) | (b & 0xFFFFFF)) - 2 ** 52
            x = q * w[layer]
            if abs(q) < k[layer]:
                break
            if layer == 0:                                   # tail
                while True:
                    xx, yy = -math.log(u53()) / R_TAIL, -math.log(u53())
                    if yy + yy >= xx * xx:
                        break
                x = (R_TAIL + xx) if q > 0 else -(R_TAIL + xx)
                break
            if f[layer] + u53() * (f[layer - 1] - f[layer]) < math.exp(-0.5 * x * x):
                break
        out[j] = x
    return out


# ---------------------------------------------------------------- the table
def generate():
    """Return {column name: array of 32 (or 3) generated values}."""
    z = matlab_randn(96)
    x = 2.0 * np.random.RandomState(SEED).random_sample(568) - 1.0      # rands, column-major fills
    W = x[309:469].reshape(5, 32).T                                      # rands(32,5)
    W = SCALE * W / np.linalg.norm(W, axis=1, keepdims=True)             # rows of length 2.8
    bias = SCALE * np.linspace(-1.0, 1.0, 32) * np.sign(W[:, 0])
    LW = x[469:565].reshape(32, 3)                                       # rands(3,32)', row i = neuron i
    gen = {name: W[:, j] for j, name in enumerate(["Tc", "Vc", "Tm", "ΔHm", "Molality"])}
    gen["T"] = z[64:96]
    gen["Hidden layer Bias"] = bias
    gen["φ"], gen["γ"], gen["a_w"] = LW[:, 0], LW[:, 1], LW[:, 2]
    gen["Output layer Bias"] = x[565:568]
    return gen


def main():
    with open(TABLE, encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    header, body = rows[0], rows[1:]
    gen = generate()
    cols = [c for c in header if c != "Neuron"]
    out_rows = [[r[0]] for r in body]
    out_head = ["Neuron"]
    counts = {}
    bad = []
    for c in cols:
        j = header.index(c)
        out_head += [f"{c}_published", f"{c}_generated", f"{c}_diff"]
        n_ok = n_all = 0
        for i, r in enumerate(body):
            text = r[j]
            if text == "":                       # Output layer Bias has only 3 cells
                out_rows[i] += ["", "", ""]
                continue
            g = float(gen[c][i])
            p = float(text)
            n_all += 1
            if f"{g:.4f}" == text:
                n_ok += 1
            else:
                bad.append((c, int(r[0]), text, g))
            d = p - g
            out_rows[i] += [text, repr(g), "0" if d == 0 else f"{d:.2e}"]
        counts[c] = (n_ok, n_all)
    with open(HERE / "compare.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(out_head)
        w.writerows(out_rows)

    groups = [
        ("T (randn, stream draws 64-95)", ["T"]),
        ("Tc, Vc, Tm, ΔHm, Molality (normalised rands(32,5), doubles 309-468)", ["Tc", "Vc", "Tm", "ΔHm", "Molality"]),
        ("Hidden layer Bias (2.8*linspace(-1,1,32)*sign(Tc))", ["Hidden layer Bias"]),
        ("φ, γ, a_w (rands(3,32), doubles 469-564)", ["φ", "γ", "a_w"]),
        ("Output layer Bias (doubles 565-567)", ["Output layer Bias"]),
    ]
    tot_ok = tot_all = 0
    for label, cs in groups:
        ok = sum(counts[c][0] for c in cs)
        al = sum(counts[c][1] for c in cs)
        tot_ok += ok
        tot_all += al
        print(f"{label}: {ok} of {al} cells reproduced")
    for c, n, text, g in bad:
        print(f"MISMATCH {c} neuron {n}: printed {text}, generated {g!r}")
    print(f"{tot_ok} of {tot_all} cells of Table 3 reproduced at the printed 4 decimals "
          f"(neuron index not counted); compare.csv written")
    return 0 if tot_ok == tot_all else 1


if __name__ == "__main__":
    sys.exit(main())
