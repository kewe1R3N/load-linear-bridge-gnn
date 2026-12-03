# Unequal spans / panel length varying within one bridge (2026-11-25; exploratory, development set, no training)

Script `code/eaai2_spanratio_L.py` (transformation, measures and reading rule in its docstring, written before the run); raw
`spanratio_dev_LN150.json`. 170 development girder bridges per set with 2 (78) or 3 (92) spans, edit state; frozen L and N,
150 epochs, seeds 0 / 1 / 2. rho = ratio of the lengthened to the unchanged span(s) = panel-length ratio between spans; total
length, sections, topology, supports unchanged; FE, deck and sweep recomputed for every rho (rho = 1 reproduces the stored
envelope to 2e-4).

Envelope error, P90 over structures, mean over seeds (per seed in the log):
| rho | L homog | L het | N homog | N het | L: median signed error in lengthened / other spans (seeds 0, 1, 2; het) |
|---|---|---|---|---|---|
| 1.0 | 0.0195 | 0.0256 | 0.0312 | 0.0417 | - |
| 1.1 | 0.099 | 0.104 | 0.108 | 0.112 | -0.067 / +0.016, -0.039 / -0.004, -0.064 / +0.018 |
| 1.2 | 0.176 | 0.181 | 0.192 | 0.195 | -0.125 / +0.033, -0.076 / -0.011, -0.121 / +0.033 |
| 1.3 | 0.241 | 0.251 | 0.275 | 0.286 | -0.175 / +0.049, -0.109 / -0.018, -0.167 / +0.048 |

Reading by the pre-set rule: SUPPORTED. For L the P90 error at rho = 1.3 is 12 x (homog) / 10 x (het) that at rho = 1 (limit 2 x),
the lengthened spans are under-estimated in every seed and more than the other spans. The error grows almost linearly, about
0.08 per 0.1 of rho; N behaves the same (the two are equal within seed spread for rho > 1).
- Consistent with the external example: its panel-length ratio is 1.05 (error 0.10-0.12 once the bracing is added) and 1.25 in
  the equal-span twin (0.19).
- Seed 1 of both models is less sensitive (0.21 vs 0.25-0.36 at rho = 1.3): the dependence is not fixed by the architecture.
- Interpretation: the frozen models hardly use the variation of member length within a structure; forces in a longer span are
  predicted as if its panels had the structure-typical length. The generator never varies the panel length within a bridge.
- This is the second documented limit of structural generalisation (after the force-free bracing); it concerns L and N equally
  and is not related to load-linearity.
- Scope: one transformation (piecewise-linear stretch between piers; sections not re-designed), girder family only.
