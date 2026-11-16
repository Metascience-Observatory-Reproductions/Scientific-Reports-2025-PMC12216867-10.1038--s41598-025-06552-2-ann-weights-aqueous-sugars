#!/usr/bin/env python3
"""Print the HTML tables of README.md from compare.csv (run replay.py first)."""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
rows = list(csv.DictReader(open(HERE / "compare.csv", encoding="utf-8")))
COLS = ["Tc", "Vc", "Tm", "ΔHm", "Molality", "T", "Hidden layer Bias", "φ", "γ", "a_w"]
SHOW = [0, 1, 2, 30, 31]                     # neurons 1-3 and 31-32; the rest is in compare.csv


def cell(r, c):
    return f"<td>{r[c + '_published']}</td><td>{float(r[c + '_generated']):.4f}</td>"


print("<table>")
print("<tr><th rowspan=\"2\">Neuron</th>" + "".join(f"<th colspan=\"2\">{c.replace('Hidden layer Bias', 'Bias (hidden)')}</th>" for c in COLS) + "</tr>")
print("<tr>" + "<th>published</th><th>generated</th>" * len(COLS) + "</tr>")
for k, i in enumerate(SHOW):
    if k == 3:
        print("<tr><td colspan=\"21\">…</td></tr>")
    r = rows[i]
    print(f"<tr><td>{r['Neuron']}</td>" + "".join(cell(r, c) for c in COLS) + "</tr>")
print("</table>\n")
print("<table>")
print("<tr><th rowspan=\"2\">Neuron</th><th colspan=\"2\">Bias (output)</th></tr>")
print("<tr><th>published</th><th>generated</th></tr>")
for i in range(3):
    print(f"<tr><td>{rows[i]['Neuron']}</td>{cell(rows[i], 'Output layer Bias')}</tr>")
print("</table>")
