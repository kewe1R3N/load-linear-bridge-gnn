# L against its controls under FE-neutral graph changes (2026-11-24)

Status: post-freeze, exploratory, ONE seed (0), 75 epochs, sampler R2; not part of the sealed conclusions. FHWA Example 2
is development data from now on (it was used to diagnose the failure and to motivate these models).
Metric: env_sw_both gn (edit state, main members, true utilisation), as in `eaai2_validate_L.py`. Development values = P90
over 100 structures per set; Example 2 = one structure. Scripts: `code/eaai2_k_validate_L.py`, `code/eaai2_k_compare_L.py`.
Raw: `compare_*.json` here, `validation.json` in each run directory.

Models: L = frozen GNNLoadLin; LP = L + mechanics filter (zero-coupling members pruned, invariant by construction);
LA = L + coupling feature + augmentation (taught by data); K = stiffness-gated (stopped, see STAGE1_RESULT_K_20261124.md).

## 1. Development set (VAL, 100 structures per set and family)

| | VAL | girder homog / het | arch homog / het | vierendeel homog / het |
|---|---|---|---|---|
| L  | 0.0485 | 0.0272 / 0.0334 | 0.0478 / 0.0746 | 0.0397 / 0.0512 |
| LA | 0.0488 | 0.0257 / 0.0328 | 0.0499 / 0.0704 | 0.0394 / 0.0487 |
| LP | 0.0544 | 0.0465 / 0.0502 | 0.0524 / 0.0780 | 0.0471 / 0.0494 |
| K  | 0.0913 | 0.0457 / 0.0635 | 0.0938 / 0.1190 | 0.0819 / 0.0919 |

## 2–4. FE-neutral changes (girder bridges; homog / het)

| test | L | LA | LP |
|---|---|---|---|
| development, as stored | 0.0272 / 0.0334 | 0.0257 / 0.0328 | 0.0465 / 0.0502 |
| development, bracing removed | 0.2150 / 0.2422 | 0.0238 / 0.0347 | 0.0464 / 0.0502 |
| development, in-plane restraints at bearings | 0.0276 / 0.0374 | 0.0274 / 0.0366 | 0.0465 / 0.0502 |
| Example 2 as specified (no bracing) | 0.2854 | 0.1293 | 0.1152 |
| Example 2 + bracing | 0.1202 | 0.1251 | 0.1152 |
| Example 2, in-plane restraints | 0.2846 | 0.1335 | 0.1152 |

Median change of the predicted governing envelope (relative to max FE envelope) when the bracing is removed, development
girder: L 0.15–0.18, LA 0.014–0.015, LP 0. In-plane restraints (not taught to anyone): L 0.005, LA 0.006, LP 0.
Example 2, frozen L 150 epochs seed 0, this evaluator: 0.2476 (no bracing) / 0.1154 (with bracing); the step-4 pipeline gave
0.255 for the same model.

## Reading
- L depends on force-free bracing on its own development distribution (error x 7–8 when it is removed); not specific to Example 2.
- Both remedies remove the dependence. Data (LA): no loss of in-distribution accuracy, residual sensitivity about 1.5 %, and
  no guarantee. Rule (LP): exactly invariant, but 12 % worse VAL, the loss concentrated in the girder family (0.027 -> 0.047).
- The untaught change (in-plane restraints) is small for every model (< 1 % median), so this test does not separate LA from LP.
- Example 2 keeps an error of 0.115–0.13 under every remedy: a second cause, not the bracing, still unexplained.
- Limits: one seed; seed-to-seed spread unknown for LP / LA; Example 2 is one structure and no longer independent.
