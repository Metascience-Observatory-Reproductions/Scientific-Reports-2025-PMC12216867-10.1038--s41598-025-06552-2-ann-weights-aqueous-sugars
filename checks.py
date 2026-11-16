#!/usr/bin/env python3
"""Consistency checks on Table 3 that need no random-number generator (NumPy only).

1. Row lengths of the five weight columns Tc..Molality (and of all six).
2. The hidden-layer Bias column against 2.8*linspace(-1,1,32)*sign(Tc).
3. Spread of each weight column (the T column is not like the other five).
4. Output-layer weights and bias: range.
5. Garson relative importance (the paper's Eq. 17) computed from Table 3, against the Fig. 4 pie.
"""
import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
with open(HERE / "table3_weights_biases.csv", encoding="utf-8", newline="") as fh:
    rows = list(csv.reader(fh))
head, body = rows[0], rows[1:]
col = lambda name: np.array([float(r[head.index(name)]) for r in body if r[head.index(name)] != ""])
W5 = np.column_stack([col(c) for c in ["Tc", "Vc", "Tm", "ΔHm", "Molality"]])
T = col("T")
W6 = np.column_stack([W5, T])
bias = col("Hidden layer Bias")
LW = np.column_stack([col(c) for c in ["φ", "γ", "a_w"]])
ob = col("Output layer Bias")

print("1. Row lengths (Euclidean norm of the weights in one neuron's row)")
n5, n6 = np.linalg.norm(W5, axis=1), np.linalg.norm(W6, axis=1)
print(f"   Tc..Molality (5 columns): min {n5.min():.4f}, max {n5.max():.4f}; "
      f"rows within 5e-4 of 2.8: {int((np.abs(n5 - 2.8) < 5e-4).sum())} of {len(n5)}")
print(f"   with T (6 columns):       min {n6.min():.4f}, max {n6.max():.4f}; "
      f"rows within 5e-4 of 2.8: {int((np.abs(n6 - 2.8) < 5e-4).sum())} of {len(n6)}")
print(f"   T column: sum of squares {np.sum(T**2):.3f} over 32 values; "
      f"length of T^2 added to the 5-column norm^2 reproduces the 6-column norm to "
      f"{np.abs(np.sqrt(n5**2 + T**2) - n6).max():.1e}")

print("2. Hidden-layer Bias vs 2.8*linspace(-1,1,32)*sign(Tc)")
pred = 2.8 * np.linspace(-1, 1, 32) * np.sign(W5[:, 0])
print(f"   largest |printed - predicted| over 32 neurons: {np.abs(bias - pred).max():.1e} "
      f"(printing step 1e-4); signs of the other columns fit {[int((np.sign(bias) == np.sign(np.linspace(-1,1,32)*np.sign(W6[:,j]))).sum()) for j in range(1,6)]} of 32")
print(f"   |Bias| takes {len(set(np.round(np.abs(bias), 4)))} distinct values for 32 neurons "
      f"(max {np.abs(bias).max():.4f}, min {np.abs(bias).min():.4f}); step 2*2.8/31 = {5.6/31:.4f}")

print("3. Spread of the six weight columns (mean, SD)")
for name, v in zip(["Tc", "Vc", "Tm", "ΔHm", "Molality", "T"], W6.T):
    print(f"   {name:9s} mean {v.mean():+.3f}  SD {v.std(ddof=1):.3f}  range [{v.min():+.3f}, {v.max():+.3f}]")

print("4. Output layer")
print(f"   weights (96 values): range [{LW.min():+.4f}, {LW.max():+.4f}], none outside (-1, 1): "
      f"{bool((np.abs(LW) < 1).all())}; biases: {ob.tolist()}")

print("5. Garson relative importance (Eq. 17) from the Table 3 weights")
H = np.abs(W6) / np.abs(W6).sum(1, keepdims=True)         # share of input j in neuron m
imp = []
for n in range(3):
    s = (H * np.abs(LW[:, [n]])).sum(0)
    imp.append(100 * s / s.sum())
imp = np.array(imp)
mean = imp.mean(0)
pie = np.array([19, 19, 17, 15, 16, 14])                  # Fig. 4 pie labels (Tc, Vc, Tm, dHm, molality, T), read from the figure
for name, a, b in zip(["Tc", "Vc", "Tm", "ΔHm", "Molality", "T"], mean, pie):
    print(f"   {name:9s} mean over the 3 outputs {a:5.1f} %   Fig. 4: {b} %")
print(f"   largest difference {np.abs(mean - pie).max():.1f} points; per-output values range "
      f"{imp.min():.1f}-{imp.max():.1f} %")
sg = []
for n in range(3):
    s = (H * LW[:, [n]]).sum(0)
    sg.append(100 * s / s.sum())
print(f"   (with the signed output weights, as Eq. 17 is written, the shares range "
      f"{np.min(sg):.1f} to {np.max(sg):.1f} %, not 14-19 %)")
