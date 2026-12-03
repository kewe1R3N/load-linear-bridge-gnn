# Does the 40-position sweep resolve the moving-load envelope? (2026-11-25; exploratory, development set, no training)

Script `code/eaai2_sweepref_L.py` (definitions and reading rule in its docstring, written before the run); raw
`sweepref_dev_LN150.json`. Development structures 100-129 per set and family (90 per set), frozen L and N, 150 epochs, seeds
0 / 1 / 2. FE by one factorisation + unit loads + superposition; the stored 40 cases are reproduced to 1e-7.
n = positions per sweep kind (the endpoint uses n = 20, i.e. 40 cases).

| n | FE envelope vs n = 160, P90 (homog / het) | FE structure maximum / that of n = 160, minimum | L P90 | N P90 | reduction L vs N |
|---|---|---|---|---|---|
| 20 | 0.048 / 0.049 | 0.943 | 0.0274 / 0.0370 | 0.0428 / 0.0566 | 36.1 % / 34.6 % |
| 40 | 0.023 / 0.024 | 0.970 | 0.0276 / 0.0370 | 0.0412 / 0.0559 | 33.0 % / 33.8 % |
| 80 | 0.009 / 0.010 | 0.989 | 0.0279 / 0.0366 | 0.0424 / 0.0560 | 34.2 % / 34.7 % |
| 160 | 0 | 1 | 0.0282 / 0.0364 | 0.0423 / 0.0568 | 33.3 % / 36.0 % |

Reading by the pre-set rule:
- Criterion 1 (P90 of the FE gap at n = 20 below 0.02): NOT met (0.048). The 40-position envelope misses up to about 5 % of the
  fully resolved envelope at governing members; the structure maximum is at most 5.7 % low.
- Criterion 2 (L-vs-N reduction at n = 160 within 5 points of n = 20): met (36.1 -> 33.3, 34.6 -> 36.0). Model errors against the
  FE envelope of the same resolution do not depend on the resolution (L 0.027-0.028 / 0.036-0.037 at every n).
- Wording consequence: the endpoint is "the envelope over 40 prescribed load positions", an approximation (within about 5 %) of
  the continuous moving-load envelope. The comparison between models is not affected by the resolution. With a load-linear
  operator a finer sweep costs no further model evaluation of the structure stream.
