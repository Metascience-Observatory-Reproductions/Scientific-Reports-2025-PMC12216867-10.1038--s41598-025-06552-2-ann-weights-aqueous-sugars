# Reproducing data in "Prediction of thermodynamic properties of aqueous carbohydrates solution using the PHSC and ANN models" with a random number generator

## Summary

- All **323 of 323** numeric cells of **Table 3** ("The weight and Bias of hidden and output layers for 32 neurons") equal the output of MATLAB's default random stream (`rng('default')`), rounded as printed.
- The recipe has the form of a MATLAB network initialisation: a normal column (`T`, from `randn`), five weight columns made from `rands(32,5)` with every row scaled to length 2.8, a bias column fixed by those weights, and the output layer from `rands(3,32)` and three more uniform draws.
- The paper presents Table 3 as the weights and biases of the trained network ("The weights have been optimized by using the Levenberg-Marquardt optimization algorithm"). It does not say the table lists initial, pre-training values.
- The paper's own supplementary MATLAB code stores "reference random weights and gains" before calling `train`; the table's 32×5 and 3×32 blocks have the shapes of two of those stored arrays (a reading of the code's `[5,32,3]`, not run in MATLAB here).

## Paper

Ibrahim S. K., Albadr R. J., Sur D., Yadav A., Menon S. V., Shit D., Supriya S., Panigrahi R., Taher W. M., Alwan M., Jawad M. J., Mushtaq H. "Prediction of thermodynamic properties of aqueous carbohydrates solution using the PHSC and ANN models." *Scientific Reports* 2025; 15: 21539.
[doi:10.1038/s41598-025-06552-2](https://doi.org/10.1038/s41598-025-06552-2) · [Europe PMC](https://europepmc.org/article/PMC/PMC12216867).

## Table

Table 3 (section "The ANN approach") has 32 rows (neurons) and, per row: six weights headed `Tc`, `Vc`, `Tm`, `ΔHm`, `Molality`, `T`, a hidden-layer bias, three output-layer weights headed φ, γ, a_w, and, in the first three rows only, the three output-layer biases. The text around it says:

> "The input layer has six neurons containing molality, critical volume, critical temperature, melting temperature, temperature, and melting enthalpy."

> "The results show that the optimum number of the hidden layer, and the number of neurons in the hidden layer are one and 32 respectively."

> "The weights have been optimized by using the Levenberg-Marquardt optimization algorithm" (section "The ANN models")

> "Nevertheless, if the weight and Bias of input, hidden, and output layers are known, the ANN architecture can produce the same results after each run."

> "In this regard, in Table 3 the weight and Bias values of hidden and output layers have been reported."

> "The determination of the importance of each input variable (sensitivity analysis of input variables) can be studied using the weight connection between the input layer-hidden layer and between the hidden layer-output layer; Table 3." (Fig. 4 shows the result.)

The data availability statement reads "All data generated or analysed during this study are included in this published article [and its supplementary information files]." Nothing in the Methods, captions or elsewhere says Table 3 holds random or initial values.

The supplementary file (`41598_2025_6552_MOESM1_ESM.docx`, a MATLAB script; the paper says "In the Supplementary material, the complete MATLAB codes which include all the source codes of the programming have been provided.") contains, in this order:

```matlab
net=newff(minmax(pn),[5,32,3],{'tansig','tansig','purelin'},'trainlm');
...
%Network starts: reference random weights and gains
w1 = net.IW{1,1}; w2 = net.LW{2,1}; w3 = net.LW{3,2};
b1 = net.b{1}; b2 = net.b{2}; b3 = net.b{3};
...
[net,tr]=train(net,pn,tn);
```

## Finding

Two reads of MATLAB's default stream (Mersenne Twister, seed 5489, the same as `rng(0)`) give every number:

```matlab
rng('default'); z = randn(96,1);   T  = z(65:96);                   % column T
rng('default'); x = 2*rand(568,1) - 1;                              % MATLAB's rands
W  = reshape(x(310:469), 32, 5);                                    % rands(32,5)
W  = 2.8 * W ./ sqrt(sum(W.^2, 2));                                 % Tc Vc Tm ΔHm Molality
b  = 2.8 * linspace(-1,1,32)' .* sign(W(:,1));                      % hidden-layer Bias
LW = reshape(x(470:565), 3, 32)';                                   % φ γ a_w, one row per neuron
b3 = x(566:568);                                                    % output-layer Bias (rows 1-3)
```

- **`T`** is 32 consecutive standard-normal draws (`0 + 1*z`, no scaling), draws 64-95.
- **`Tc`, `Vc`, `Tm`, `ΔHm`, `Molality`** are uniform draws on [-1, 1] arranged 32×5, with each neuron's row divided by its length and multiplied by 2.8. Every one of the 32 rows has length 2.8 (within print rounding) when `T` is left out.
- **Hidden-layer Bias** uses no further draws: it is 2.8 × an evenly spaced grid from -1 to 1, with the sign of the neuron's `Tc` weight.
- **φ, γ, a_w** are 96 consecutive uniform draws on [-1, 1] (unnormalised), and the **output biases** are the next three.
- The three uniform blocks are consecutive: weights, then output weights, then output biases. `T` is a separate read of the same stream.
- The paper does not say any of these values were simulated or initial.

Run `python replay.py`; the last line is:

```
323 of 323 cells of Table 3 reproduced at the printed 4 decimals (neuron index not counted); compare.csv written
```

`octave --no-gui --quiet replay.m` prints the same line. The 32 `T` values were also found by the screen on its own (a `matlab:normal` match, seed 0); the other columns needed the normalisation and layout above.

## Published vs generated values

First three and last two neurons (generated values rounded to the printed 4 decimals); all 32 rows, unrounded generated values and differences are in `compare.csv`.

<table>
<tr><th rowspan="2">Neuron</th><th colspan="2">Tc</th><th colspan="2">Vc</th><th colspan="2">Tm</th><th colspan="2">ΔHm</th><th colspan="2">Molality</th><th colspan="2">T</th><th colspan="2">Bias (hidden)</th><th colspan="2">φ</th><th colspan="2">γ</th><th colspan="2">a_w</th></tr>
<tr><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th></tr>
<tr><td>1</td><td>-1.6033</td><td>-1.6033</td><td>1.9248</td><td>1.9248</td><td>-0.3285</td><td>-0.3285</td><td>0.9153</td><td>0.9153</td><td>0.7867</td><td>0.7867</td><td>1.5442</td><td>1.5442</td><td>2.8000</td><td>2.8000</td><td>0.8348</td><td>0.8348</td><td>-0.4619</td><td>-0.4619</td><td>0.5310</td><td>0.5310</td></tr>
<tr><td>2</td><td>0.8398</td><td>0.8398</td><td>-2.3537</td><td>-2.3537</td><td>-0.0946</td><td>-0.0946</td><td>0.7289</td><td>0.7289</td><td>1.0268</td><td>1.0268</td><td>0.0859</td><td>0.0859</td><td>-2.6194</td><td>-2.6194</td><td>-0.6227</td><td>-0.6227</td><td>-0.4250</td><td>-0.4250</td><td>-0.8178</td><td>-0.8178</td></tr>
<tr><td>3</td><td>0.0669</td><td>0.0669</td><td>0.8562</td><td>0.8562</td><td>-1.3657</td><td>-1.3657</td><td>-1.6789</td><td>-1.6789</td><td>-1.5551</td><td>-1.5551</td><td>-1.4916</td><td>-1.4916</td><td>-2.4387</td><td>-2.4387</td><td>0.1524</td><td>0.1524</td><td>0.3667</td><td>0.3667</td><td>0.0932</td><td>0.0932</td></tr>
<tr><td colspan="21">…</td></tr>
<tr><td>31</td><td>-1.2475</td><td>-1.2475</td><td>-0.9616</td><td>-0.9616</td><td>-0.2260</td><td>-0.2260</td><td>1.3689</td><td>1.3689</td><td>1.8531</td><td>1.8531</td><td>-0.6669</td><td>-0.6669</td><td>-2.6194</td><td>-2.6194</td><td>-0.6059</td><td>-0.6059</td><td>0.6434</td><td>0.6434</td><td>-0.1402</td><td>-0.1402</td></tr>
<tr><td>32</td><td>1.8882</td><td>1.8882</td><td>-1.2922</td><td>-1.2922</td><td>0.8192</td><td>0.8192</td><td>-0.8819</td><td>-0.8819</td><td>-1.0751</td><td>-1.0751</td><td>0.1873</td><td>0.1873</td><td>2.8000</td><td>2.8000</td><td>0.7755</td><td>0.7755</td><td>-0.2176</td><td>-0.2176</td><td>0.5382</td><td>0.5382</td></tr>
</table>

<table>
<tr><th rowspan="2">Neuron</th><th colspan="2">Bias (output)</th></tr>
<tr><th>published</th><th>generated</th></tr>
<tr><td>1</td><td>-0.2064</td><td>-0.2064</td></tr>
<tr><td>2</td><td>0.6170</td><td>0.6170</td></tr>
<tr><td>3</td><td>0.5102</td><td>0.5102</td></tr>
</table>

## Supporting observations (`python checks.py`)

1. **Row length.** The five weight columns `Tc`..`Molality` have a row length between 2.7999 and 2.8001 in 32 of 32 neurons. With `T` included, no row is within 5e-4 of 2.8 (2.8013-3.8111).
2. **Bias is a function of the first weight column.** The hidden-layer Bias equals 2.8 × linspace(-1,1,32) × sign(`Tc`) to within 4.8e-5 for all 32 neurons; its magnitudes take 16 distinct values (0.0903-2.8000, step 0.1806). The same sign rule with any other weight column fits only 12-18 of 32 signs.
3. **`T` differs from the other five.** Its row contribution is not part of the length-2.8 rows (check 1), and it is the only column that is raw standard-normal output (SD 1.065; the five others have SD 1.136-1.368 after normalisation).
4. **Output layer range.** All 96 output weights lie in (-0.9608, 0.9874); the three biases are -0.2064, 0.617, 0.5102.
5. **Fig. 4 agrees with Table 3.** The Garson importance (Eq. 17) computed from Table 3, with the output weights taken as absolute values and averaged over the three outputs, is 18.8, 19.3, 17.6, 14.9, 15.6 and 13.9 % for Tc, Vc, Tm, ΔHm, molality and T. The pie in Fig. 4 shows 19, 19, 17, 15, 16 and 14 % (read from the figure; largest difference 0.6 points). With signed output weights, as Eq. 17 is printed, the shares range from -16.7 to 52.8 %, which does not fit "importance equal to 14% to 19 %".

## Not explained

- **Why `T` is standard-normal.** The supplementary code builds a `[5,32,3]` network (two tansig layers, then three linear outputs), whose initial arrays would be `net.IW{1,1}` (5×6), `net.LW{2,1}` (32×5), `net.LW{3,2}` (3×32). Table 3's 32×5 weight block and 3×32 output block have the shapes of the last two. A 32×6 hidden block, as headed in the table, has no counterpart there, and uniform initialisation does not produce a normal column. Whether `T` was added by hand, taken from another variable, or comes from another step is not known.
- **Stream positions before the blocks.** The uniform blocks start at the 310th draw of `rand` (309 are skipped) and `T` at the 65th draw of `randn`. What consumed the earlier draws (for instance the 5×6 first-layer array `net.IW{1,1}`, which is not published) is not known, and neither is whether `T` and the uniform blocks came from one MATLAB session.
- **The factor 2.8.** It equals 2 × 0.7 × 32^(1/5); where the extra factor 2 comes from was not checked.
- **The neuron index** (column `Neuron`, 1-32) is not counted as a value.

## Open checks

- Run the supplementary script in MATLAB with `rng('default')` before `newff` and compare `net.LW{2,1}`, `net.b{2}`, `net.LW{3,2}`, `net.b{3}` with Table 3. This would confirm that they are the pre-training arrays. The pattern (row-normalised uniform weights, bias = scale × linspace × sign) is that of the Nguyen-Widrow initialisation (`initnw`), the toolbox default for tansig layers; this was not run here.
- The training data (`variables_cp_training_1`, `cp_for_training`) are not in the supplement, so the network cannot be retrained, and it is not known whether Table 3's values predict the published results.
- The paper gives the best MSE "at 3000 iterations" and Fig. 2a is headed "Best Training Performance is 2.0629e-06 at epoch 3000"; the supplementary code sets `net.trainParam.epochs = 2000`.
- The `T` generated values here match the MATLAB-exported draws in the replay kit to 4e-15; the replay itself was not run in MATLAB.

## Status

- Found with `rngdetect` version 0.1.0 (Europe PMC table screen, 2026-11-14).
- Reviewer verdict: *pending*.
- The authors and the journal have not been contacted.
- This repository documents a reproducible numerical match and does not establish how or why the values entered the paper.

## Related reproductions

- [Scientific-Reports-2025-PMC12513992-10.1038--s41598-025-19491-9-qpr-drug-metrics](https://github.com/Metascience-Observatory-Reproductions/Scientific-Reports-2025-PMC12513992-10.1038--s41598-025-19491-9-qpr-drug-metrics): Alotaibi H. F., Hsu C.-Y., Sead F. F., Yadav A., Jyothi R. S., Mishra S., Purohit B., Khudaynazarov E., Yaxshimuratov M., Chauhan A. S. "Utilization of sequential model-based optimizer integrated machine learning models in correlation of famotidine solubility in supercritical carbon dioxide." *Scientific Reports* 2025; 15: 35555. Shared author: Anupam Yadav (GLA University, Mathura, in both papers). Different generator (NumPy) and table; no shared numbers.

## About this reproduction

> This repository documents one paper. A short script reproduces values that the paper
> presents as data or results exactly from a standard random-number generator with a
> well-known seed. The scripts are self-contained (NumPy, and MATLAB/GNU Octave or R where the
> authors probably used that language), so you do not need to trust any detection tool: run
> them and compare the output with the published values.
>
> The match was replayed independently and reviewed against the paper's text. The scripts and
> this write-up were prepared with AI assistance (Claude Sonnet 5.5); `replay.py` fails unless every
> cell it reports as reproduced equals the published value, and any published cell that does
> not reproduce is listed under "Not explained".
>
> **Reading it.** A reproduced column shows that the published numbers equal a generator's
> output. It does not show how they got there. There can be innocent explanations, such as a
> placeholder table left in by mistake, a disclosed simulation we missed, or undisclosed
> anonymisation. The sections above state what the paper says about the values and what is
> still unexplained.

## Technical notes

- MATLAB's `rand` doubles are two 32-bit Mersenne Twister words each (`a>>5`, `b>>6`), identical to NumPy's `RandomState(5489).random_sample()`. The three uniform blocks are doubles 309-468 (weights), 469-564 (output weights) and 565-567 (output biases) of that stream, 0-based.
- `randn` is MATLAB's 256-layer ziggurat on the same words, ported in plain Python in `replay.py` (`matlab_randn`) and in `zig_randn_from_state.m` for Octave, whose own `randn` is a different algorithm. `T` is draws 64-95 of `randn(96,1)`.
- `rand('state', ...)` in Octave is loaded from `mt19937_seed5489_state.txt` (624 words and a final `1`).

<!-- rngdetect-kit:start -->
## Generator details

Every block the `rngdetect` screen matched in this paper, with the call that regenerates it.
`rngdetect_replay_kit/` replays each block in a fresh session and checks it cell by cell against the
published values (`published_values.csv` gives each value's sheet and cell). The kit is
written automatically from the screen's fits and covers only those blocks; the sections above
cover the rest of the reproduction.

| block | where | Python (NumPy) | MATLAB / R | stream positions | values reproduced |
|---|---|---|---|---|---|
| F1B1 | Table 3, column 'T' | `matlab:normal`, seed 0, value = `0 + 1 * draw` | — | 64–95 | 32 of 32 |

- **Stream positions** are 0-based draws after seeding. A block starting at position *k* takes
  the values that follow the first *k* draws; the code draws through the block's last position
  and keeps the block's slice (see `replay.py`).
- **Consecutive blocks.** Blocks under one seed whose positions follow on from each other are
  consistent with one run of the generator drawing them in order.
- **Normal draws** count standard-normal values (NumPy's legacy polar method, generated in pairs).
<!-- rngdetect-kit:end -->

## Files

| file | contents |
|---|---|
| `table3_weights_biases.csv` | Table 3 as printed, transcribed from the article XML with the paper's column names |
| `replay.py` | regenerates every cell with NumPy only; writes `compare.csv`; exit status 1 on any mismatch |
| `replay.m`, `zig_randn_from_state.m`, `mt19937_seed5489_state.txt` | the same recipe for MATLAB and GNU Octave |
| `compare.csv` | published, generated (exact) and difference for each cell |
| `checks.py` | the supporting observations above |
| `readme_tables.py` | builds the HTML tables of this README from `compare.csv` |
| `screen/` | the `rngdetect screen` run on the Table 3 columns (`table3_columns.csv` and its JSON result) |
| `requirements.txt`, `.gitignore` | `numpy`; `sources/` is not committed |
| `rngdetect_replay_kit/` | the `rngdetect` replay kit: `published_values.csv` (each matched value with its sheet and cell), `replay.py`, and the `compare.csv` they write |

## Run

```
pip install -r requirements.txt
python replay.py
python checks.py
octave --no-gui --quiet replay.m
cd rngdetect_replay_kit && python replay.py
```

**Funding stated.** None in the article.

## Important

Findings discussed in this README file are presented for informational purposes only. Nothing shown or expressed is intended to be an accusation of misconduct against any party, nor should be used in place of an independent investigation by responsible authorities. We believe the material included here is accurate; however, this material has not been independently verified, audited, or tested. We cannot and do not guarantee that it is error-free. Everything here is based on publicly available information, which may be incomplete or in error. Additional information, such as raw data or clarification by the authors, could affect the information presented and any concerns expressed. So far as we know, none of the authors involved in the production of this material have any financial conflicts of interest with the research or researchers discussed.
