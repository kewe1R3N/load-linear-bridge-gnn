# Sealed test: decision-level and family results compiled for the paper (2026-11-29)

Approved by the author on 2026-11-29. COMPILATION ONLY: every number is copied from files that already existed
(`final_v2/decision_test.md`, `posthoc_20261125/TABLES_ENV_SW_BOTH.md`, `posthoc_20261125/EVENT_COUNTS.md`,
`SEALED_RESULTS_NOTE_20261124.md`). No model was run, no sealed prediction file was opened, no new statistic was computed.
All values: 150 epochs, mean of three seeds on the same 600 test geometries per set, L vs the non-linear twin N.

## 1. Primary endpoint by family (P90 envelope error; reduction of L against N, 95 % bootstrap interval)

| set | L | N | reduction |
|---|---|---|---|
| het all | 0.0383 | 0.0570 | 32.9 % [30.2, 37.0] |
| het arch / girder / vierendeel | 0.0510 / 0.0267 / 0.0288 | 0.0709 / 0.0448 / 0.0524 | 28.1 / 40.4 / 45.0 % |
| homog all | 0.0281 | 0.0462 | 39.2 % [35.9, 41.9] |
| homog arch / girder / vierendeel | 0.0364 / 0.0204 / 0.0244 | 0.0578 / 0.0337 / 0.0396 | 37.0 / 39.3 / 38.5 % |

Per-seed reductions: het 35.6, 33.8, 29.0 %; homog 41.9, 41.7, 33.4 %. All family intervals exclude zero.

## 2. Governing member under the sweep envelope (miss rate, %)

| | strict | tolerance 1 % | tolerance 5 % |
|---|---|---|---|
| L het / homog | 9.3 / 42.5 | 3.3 / 4.0 | 0.3 / 0.0 |
| N het / homog | 15.0 / 46.3 | 8.1 / 9.2 | 0.7 / 0.2 |

Strict miss rates are high for both models because many members are nearly equally utilised (homog especially);
with a 1 % tolerance L misses about half as often as N. Counts per seed: EVENT_COUNTS.md.

## 3. Signed error of the structure maximum utilisation, sweep envelope

| | median | P10 | P90 | under by > 5 % | over by > 5 % |
|---|---|---|---|---|---|
| L het / homog | -0.000 / 0.004 | -0.015 / -0.006 | 0.015 / 0.016 | 0.1 % / 0.0 % | 0.0 % / 0.1 % |
| N het / homog | -0.002 / 0.002 | -0.025 / -0.015 | 0.019 / 0.019 | 1.6 % / 0.5 % | 0.6 % / 0.3 % |

No structure is under-estimated by more than 10 % by either model.

## 4. HL-93 Strength I (code-pattern loading not used in training)

FE maximum utilisation: median 0.976 (het), 0.966 (homog); structures within 0.1 of the limit: 523 / 600 (het), 498 / 600 (homog).

| | check flips, % of 600 | flips, % of near-limit | unsafe flips, % of 600 | governing member missed, tol 1 % | max under by > 5 % |
|---|---|---|---|---|---|
| L het / homog | 7.2 / 3.3 | 8.2 / 4.0 | 1.8 / 1.2 | 5.8 / 1.0 | 0.0 / 0.0 |
| N het / homog | 9.3 / 4.8 | 10.6 / 5.8 | 3.2 / 2.8 | 10.3 / 2.9 | 0.3 / 0.0 |

Reading: near the limit both models flip the pass / fail check in a noticeable share of structures (L 4-8 %, N 6-11 %);
L has fewer flips and about half the unsafe flips. The envelope-accuracy gain carries over to the decision, but it does
not make the check reliable at the limit: an error of 1-2 % of utilisation is enough to flip a structure at 0.98-1.02.
The sweep-envelope flip at u = 1.0 is uninformative (FE maximum median 0.07; no structure near the limit).

## 5. Correction of numbers quoted in the session of 2026-11-28

"Near-limit flips 14.1 % for L and 14.9 % for N; unsafe flips 2.1 % and 4.7 %" were quoted from an external review. The
values (L 14.1 %, 2.1 %; N 14.9 %, 4.7 %) are the 75-EPOCH rows of decision_test.md, het; they are not the 150-epoch primary budget. The
150-epoch values are those of section 4 (L 8.2 % vs N 10.6 % of near-limit; unsafe 1.8 % vs 3.2 %).

## 6. Not available without new computation on sealed outputs
Base-state (unedited) comparison and a tolerance sweep of the governing-set metrics beyond 0.1 / 1 / 5 % are not in the
existing tables; they were not computed.

## 7. Paired intervals of the decision-level measures (added 2026-11-29; post hoc, approved by the author)

New statistic computed from the frozen sealed prediction files of L and N (150 epochs, three seeds); no model run.
Script `code/eaai2_decision_ci_L.py`, output `decision_ci.json`. Bootstrap as in the protocol (2000 replicates, seed 20261114,
base geometries resampled within family). The per-seed counts reproduce EVENT_COUNTS.md exactly.
Delta = mean over seeds of (rate of L - rate of N), percentage points, 95 % interval.

| measure | regime | L counts (of 600) | N counts (of 600) | L rate | N rate | Delta [95 %] |
|---|---|---|---|---|---|---|
| governing member missed beyond 1 % | het | 16, 19, 25 | 53, 51, 42 | 3.3 % | 8.1 % | -4.8 [-6.4, -3.3] |
| | homog | 20, 28, 24 | 53, 53, 60 | 4.0 % | 9.2 % | -5.2 [-6.8, -3.7] |
| frame maximum under-estimated by > 5 % | het | 0, 1, 0 | 8, 10, 10 | 0.1 % | 1.6 % | -1.5 [-2.2, -0.9] |
| | homog | 0, 0, 0 | 1, 8, 0 | 0.0 % | 0.5 % | -0.5 [-0.9, -0.2] |

Key secondary criterion of the protocol (L below N on the governing-member miss in both regimes with a paired interval that
excludes zero): MET. The under-estimation measure is descriptive (no decision rule); in the homogeneous regime the N events
come mostly from one seed (8 of 9).
