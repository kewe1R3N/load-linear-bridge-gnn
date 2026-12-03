# Post hoc analyses after the sealed test (2026-11-25; no training; none of this changes the sealed conclusions)

Files here: `TABLES_ENV_SW_BOTH.md` (all models, comparisons, seeds, families), `EVENT_COUNTS.md` (raw counts, risk acceptance
incl. L), `neardup.json`, `linwrap_fit_test*.json`. Related notes: `eaai_v2/logs/k_20261124/{LINWRAP_RESULTS_20261125,
SWEEPREF_RESULTS_20261125}.md`, `eaai_v2/external/fhwa_ex2/RESIDUAL_PROFILE_20261125.md`, `eaai_v2/logs/STRUCTGNN_FULLTEXT_READ_20261125.md`.

## 1. Definitions to state in the paper
- Reduction of A against B = (mean over seeds of P90_B - mean over seeds of P90_A) / mean over seeds of P90_B (eaai_stats_L);
  per-seed reductions are listed separately. Intervals: family-stratified paired bootstrap over test geometries, seeds fixed.
- Event rates are means over three seeds on the SAME 600 geometries; counts per seed are in EVENT_COUNTS.md.
- A zero-output predictor has error exactly 1.0 (gn definition). The StructGNN-derived runs (0.91-0.94; 0.99-1.02) are at that level.

## 2. Train / final-test independence (`code/eaai2_neardup_L.py`)
No shared generator seed, no identical geometry (0 of 200 per family). Distance to the nearest training structure in
standardised generator-parameter space, test median 0.62 / 0.73 / 0.69 (girder / arch / vierendeel), equal to the
training-internal leave-one-out distances 0.61 / 0.73 / 0.70; minimum 0.40-0.50 (training-internal 0.28-0.45).
Error by quartile of that distance (150 structures each; P90, mean over seeds; nearest -> farthest):
| set | L | N | reduction |
|---|---|---|---|
| homog | 0.025, 0.028, 0.028, 0.034 | 0.039, 0.045, 0.049, 0.052 | 35, 38, 43, 35 % |
| het | 0.033, 0.039, 0.038, 0.041 | 0.050, 0.053, 0.064, 0.065 | 34, 27, 40, 36 % |
Errors grow mildly with the distance for both models; the advantage of L is present in every quartile.

## 3. Least-squares linear wrapper of N on the final test set (post hoc, author approval 2026-11-25; wrapper frozen on dev)
L direct reproduces the sealed values (0.0274 / 0.0288 / 0.0281 homog; 0.0383 / 0.0387 / 0.0377 het).
| set | L (direct = operator) | N direct | N wrapped | L vs N direct | L vs N wrapped | wrapped vs direct N |
|---|---|---|---|---|---|---|
| homog | 0.0281 | 0.0462 | 0.0426 | 39.2 % [36.0, 42.0] | 34.1 % [31.1, 36.0] | 7.8 % [4.8, 11.5] |
| het | 0.0383 | 0.0570 | 0.0550 | 32.9 % [29.8, 36.7] | 30.5 % [26.7, 33.7] | 3.5 % [1.2, 8.3] |
Wrapped N is 1.52 x / 1.44 x L (pre-set limit 1.1 x: not a sufficient substitute); the wrapped operator differs from N's own
envelope by 0.027 / 0.026 (P90; limit 0.01); held-out probe error 0.026 / 0.030. The sweep loads lie in the probe row space
(residual < 1e-14) although 123 of 600 probe matrices are rank-deficient. Intervals here: plain P90, own bootstrap seed.

## 4. Sweep resolution (development; SWEEPREF note)
The 40-position envelope is within about 5 % of the 320-position envelope (P90 0.048 / 0.049; pre-set limit 0.02 not met);
model errors and the L-vs-N reduction do not depend on the resolution (33-36 % at every resolution).

## 5. External example (RESIDUAL_PROFILE note; confirmed on development data, see eaai_v2/logs/k_20261124/SPANRATIO_RESULTS_20261125.md)
With bracing added, the remaining 0.10-0.12 is a systematic shift between spans (spans with longer panels under-estimated),
shared by all seeds and by N; hypothesis: panel length varying within a structure never occurs in training. One structure.

## 6. Timing reference (`code/eaai2_timing_L.py`; 60 development structures, median 44 nodes / 103 members; 40 load cases)
| | time per structure |
|---|---|
| FE: factorisation + 40 solves + member forces (CPU, scipy) | 14 ms (factorisation alone 2 ms) |
| L or N, 40 cases in one batch, GPU (RTX 5090) | 23 ms |
| L or N, CPU (Ryzen 9 9950X3D) | 131 ms |
| least-squares wrapper of N (5 n queries + solve), GPU / CPU | 59 ms / 429 ms |
At these sizes the surrogates are NOT faster than linear FE; consistent with the positioning (no computational claim).

## 7. Baseline disclosure table (150 epochs = 168 750 updates, batch 16 graphs, protocol schedule lr 3e-4, sampler R2, 3 seeds unless noted)
| label | method | what is kept / changed | parameters | exact load-linearity |
|---|---|---|---|---|
| L | proposed local-global graph operator | - | 3.68 M | yes |
| N | non-linear twin of L (gelu, biases, rms norm) | same backbone, same budget | 3.68 M | no (degree-1 homogeneous) |
| T | generic graph Transformer on the same inputs | not a specific published method | 3.68 M | no |
| G | Neural Green's Operators (Melchers et al., CMAME 2026), graph / frame adaptation, re-implemented | kept: system net -> operator, fixed spline test functions, single linear contraction with the load; changed: structure encoder of L, member-wise trial functions; lr and moment normalisation chosen among 4 development configurations (G_SELECTION.json) | 3.75 M | yes (global, rank <= r) |
| F | earlier force model, load as node input | in-house | 3.65 M | no |
| U | F backbone trained on unit loads, superposed | in-house | 3.65 M | by superposition |
| S | StructGNN-derived frame adaptation, protocol-aligned (Chou et al., Comput. Struct. 2024) | ten task-forced deviations (BASELINES_PUB_NOTES S1-S10); 75 epochs = 84 375 updates (published: about 1.8 M at batch 1) | 3.67 M | no |
| Snat (1 seed) | same, published optimiser (constant Adam 5e-5) | as S | 3.67 M | no |
S / Snat: supplementary only; "the tested adaptation fails at this budget", no statement about the published method.

## 8. Fidelity check of baseline G (training and validation curves, seed 0, 150 epochs; from epochs.jsonl / validation.json)
| model | training loss at epoch 1, 10, 37, 75, 112, 150 | development VAL at 10 % ... 100 % of training |
|---|---|---|
| G | 0.240, 0.036, 0.012, 0.0068, 0.0049, 0.0043 | 0.297, 0.231, 0.210, 0.168, 0.168, 0.156, 0.136, 0.138, 0.133, 0.132 |
| L | 0.144, 0.018, 0.0071, 0.0033, 0.0020, 0.0016 | 0.209, 0.146, 0.124, 0.079, 0.061, 0.050, 0.052, 0.039, 0.034, 0.033 |
| T | 0.202, 0.028, 0.015, 0.0094, 0.0074, 0.0069 | 0.338, 0.170, 0.180, 0.128, 0.116, 0.117, 0.102, 0.094, 0.093, 0.091 |
| N | 0.206, 0.024, 0.0090, 0.0043, 0.0025, 0.0020 | 0.248, 0.145, 0.135, 0.111, 0.086, 0.068, 0.068, 0.057, 0.054, 0.053 |
G trains without numerical trouble (smooth loss, validation flat over the last 30 %: 0.136 -> 0.132): its level is not an
optimisation failure at this budget. Configuration: rank r = 64, fixed spline test functions, MLP system net, direct
(Petrov-Galerkin) member-force output; lr 3e-4 and moment normalisation sqrt_rin chosen among 4 development configurations at 75
epochs (0.171, 0.177, 0.220, 0.873). G is exactly load-linear with a global operator of rank <= 64.
