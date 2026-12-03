# Sealed final test: first reading (2026-11-24)

Source: `eaai_v2/results/sealed/final_v2/{stats_test.json, metrics_test.json, endpoints_test.json, decision_test.{json,md}, risk.json}`,
produced by `eaai_v2/logs/final_step4_analysis_20261124.sh` (frozen commands of `eaai2_final_L.py`; mode SEALED; 480 test and
324 calibration prediction files; 600 het + 600 homog structures; 2000 bootstrap replicates). Nothing was inspected before the
chain finished. Numbers = mean of per-seed P90 of env_gn (sw_both, edit state, main members); intervals = 95 % paired bootstrap
over test geometries only.

## Primary comparison: L vs N (sampler R2, paired seeds 0, 1, 2)

| budget | endpoint | L | N | relative reduction | per seed |
|---|---|---|---|---|---|
| 150 epochs | P1 het | 0.0383 | 0.0570 | 32.9 % [30.2, 37.0] | 35.6, 33.8, 29.0 % |
| 150 epochs | P2 homog | 0.0281 | 0.0462 | 39.2 % [35.9, 41.9] | 41.9, 41.7, 33.4 % |
| 75 epochs | P1 het | 0.0541 | 0.1225 | 55.8 % [50.5, 62.6] | 50.6, 58.7, 57.4 % |
| 75 epochs | P2 homog | 0.0411 | 0.0780 | 47.3 % [44.1, 50.2] | 48.8, 49.1, 43.7 % |

L is lower in every seed, both endpoints, both budgets, and in every family (150 epochs: 28–45 %).

## Secondary (150 epochs unless noted; het / homog; relative reduction of L against the control)

| control | value het / homog | reduction het | reduction homog |
|---|---|---|---|
| U (unit-load training, superposition) | 0.0896 / 0.0679 | 57.3 % [54.7, 60.0] | 58.7 % [56.2, 60.8] |
| J-ft (36-epoch fine-tune) | 0.1409 / 0.1034 | 72.8 % [71.3, 74.2] | 72.8 % [71.5, 73.9] |
| Lloc (local path only) | 0.1190 / 0.1243 | 67.8 % [62.8, 72.7] | 77.4 % [72.6, 80.9] |
| Lglob (global path only) | 0.0722 / 0.0604 | 47.0 % [44.1, 49.4] | 53.5 % [51.6, 55.1] |
| G | 0.1452 / 0.1230 | 73.6 % [72.0, 75.1] | 77.2 % [76.0, 78.0] |
| F | 0.1085 / 0.0932 | 64.7 % | 69.8 % |
| T | 0.0944 / 0.0798 | 59.5 % | 64.8 % |
| Lutil vs L (output weighting) | 0.0373 / 0.0300 | +2.4 % [−3.2, +6.9] | −7.0 % [−12.1, −0.5] |
| L vs L_R0 (sampler) | 0.0410 / 0.0336 | 6.8 % [2.6, 11.8] | 16.4 % [11.6, 20.3] |
| L vs L_R1 (sampler) | 0.0380 / 0.0293 | −0.8 % [−5.2, 4.1] | 4.1 % [0.2, 6.9] |

Other metrics, L vs N at 150 epochs: dead + live envelope 21–23 %; HL-93 service 35–37 %, strength 39–43 % (code-pattern
evaluation loading not used in training); random and checkerboard cases 18–36 %. All intervals exclude zero.

## Decision level (150 epochs; het / homog)
- Under-estimation of the structure maximum by more than 5 %: L 0.1 % / 0.0 %; N 1.6 % / 0.5 %. More than 10 %: none for both.
- Governing member missed beyond a 5 % tolerance: L 0.3 % / 0.0 %; N 0.7 % / 0.2 % (strict miss rates are high for every model
  because many members are nearly equal: L 9 % / 43 %).
- The check flip at u = 1.0 is uninformative: the FE maximum under the sweep envelope has median 0.07, no structure is near the limit.
- Risk acceptance (envelope, FS, alpha 0.05): realised miss about 0.05 for every model; acceptance at 0.95: N 0.89–0.91, U 0.81–0.87,
  Lglob 0.76–0.79, Lloc 0.47–0.70, G 0.42–0.46 (L values in `risk.json`).

## Wording by §9 of ENDPOINTS_v2
- L vs J-ft / L vs N: none of the pre-set branches ("close", "level", "control better") applies; L is clearly ahead on the
  envelope endpoints. Reported as the numbers above; the comparison with J-ft is at unequal budget (J-ft fine-tuned 36 epochs).
- Output weighting (Lutil): "the output weighting does not change the governing accuracy at this budget" (level on P1; slightly
  worse on P2 at 150 epochs).

## Limits and open items
- Intervals cover test-geometry sampling only; three seeds; N_R0 at 150 epochs has two seeds, Jscr / Snat / SD one.
- Test structures come from the same generator rules as the training data. The post hoc external check (FHWA Example 2) and the
  bracing-removal test (`eaai_v2/logs/k_20261124/COMPARE_RESULTS_20261124.md`) show that L depends on force-free bracing; this is
  outside the sealed conclusions and must be reported next to them.
- Owed: near-duplicate sensitivity (post hoc), per-family and stratified error tables for the paper.
