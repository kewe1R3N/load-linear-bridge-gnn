# RISK_PROTOCOL v2 (EAAI, dataset ds2)

> **DRAFT — not frozen, pending user approval.**
>
> - Revision of `eaai_v1/protocol/RISK_PROTOCOL.md`. Structure, rules and wording are kept wherever nothing changed; changes are listed in `CHANGES_FROM_V1.md`.
> - No sealed data has been read. Placeholders are marked **[TBD]**.

Implementation: `code/eaai_risk_L.py` (definitions unchanged), reading prediction files of `code/eaai2_predict_L.py`.
- Every utilisation is recomputed with true moduli (`--util true`).
- Non-main members are zeroed before any maximum is taken (governing set = main members, `u_role == 1`).
- **[TBD: thin adapter `eaai2_risk_L.py` that applies the main-member mask before calling the v1 functions; not written yet.]**

The definitions are those of the v1 protocol (diag8 lineage), with the margin floor of v1 §3.

## 1. Data

- **Calibration**: the ds2 final calibration set, `eaai_final_<fam>{,_het}/final_cal[0:150]` × {homog, het}: 900 instances, 150 per set × family group, `edit` state (edit seed 4, main beams). Built by `code/eaai2_build_final_L.py --set cal` after the freeze.
- **Test**: the ds2 final test set, `edit` state, 1200 instances.
- Calibration and test must not share base geometries. The script asserts this. The ds2 generation audit already shows 7500 distinct geometry hashes over all splits (DS2_FULL_NOTES §4).
- Each model and each seed is calibrated **separately**, with its own calibration predictions (same checkpoint; the SHA-256 match is asserted).

## 2. Per-structure quantities

For each structure j:
- u_FE(e) and u_pred(e) are main-member utilisations with the true elastic section moduli, f_y = 355 MPa.
- **Envelope (primary)**: U(e) = max over the 40 live sweep positions (`sw_patch` + `sw_axle2`) of u_k(e). It is computed per case and then maximised, separately for FE and prediction.
- **Dead + live envelope (secondary)**: the same over `dl_sw_patch` + `dl_sw_axle2`.
- **HL-93 Strength I (secondary)**: the maximum over the structure's `hl93_strength` cases.
- **Single (secondary)**: u for the structure's stored load pattern.
- M_j = max_e U_FE(e); Mh_j = max_e U_pred(e); r_j = Mh_j / M_j.
- Score s_j = (M_j − Mh_j) / Mh_j. This is the relative under-prediction of the governing utilisation.

## 3. Split-conformal margin (unchanged)

- For a calibration group g with scores {s_i}, n_g = |g| and nominal miss level α:
  - k = ⌈(n_g + 1)(1 − α)⌉;
  - q_g(α) = s_(k), or +∞ if k > n_g.
- **Margin floor**: q_g := max(q_g, 0).
- **Schemes**: main scheme **FS** (six groups set × family, n_g = 150); **G** (one global group, n = 900) as the control; S and F also reported.
- **Levels**: α = 0.05 is the main level; 0.10 and 0.02 are auxiliary. At n_g = 150: k = 144 / 136 / 148.
- **Realised miss** for a test structure j in group g(j): miss_j = 1[s_j > q_g(j)]. It is reported:
  - per FS group;
  - for all, homog and het;
  - as k/n with an exact Clopper–Pearson 95 % interval;
  - for all and per set, with a cluster-bootstrap 95 % interval (test base geometries, 2000 replicates, margins held fixed). This covers test sampling only.

## 4. Triage rule (design check) and efficiency (unchanged)

The rule is applied only to models that are positively homogeneous of degree 1 in the load:
- L, U, J-ft, the ablations and G are linear in the load.
- F0 and N are homogeneous to float32 round-off. Checked on ds2 for untrained networks: ≤ 1e-6 (`eaai_v2/checks/linearity.json`).
- **The selected ds2 checkpoints must be re-checked before the rule is applied to them** (numerical audit of the selected checkpoints; [TBD]).

For a target true maximum utilisation L:
- **accept** iff L · r_j · (1 + q) ≤ 1;
- **reject** iff L · r_j > 1 and not accepted;
- otherwise **undecided** (the structure goes to FE).

Band: L_acc,j = 1 / ((1 + q) r_j) and L_rej,j = 1 / r_j.

Reported at α = 0.05, scheme FS (G as the control), per group:
- accept, reject and to-FE rates at L = 0.90, 0.95, 0.98, 1.02, 1.05;
- **acceptance at L = 0.95** (efficiency);
- **missed exceedance at L = 1.02** = accept rate at L = 1.02.

Note:
- Scaling the load to a target maximum is a statement about the linear model class.
- The ds2 dataset loads are service level, while the design check refers to factored Strength I effects. The triage operates on the ratio r_j and is level-free under linearity.
- For HL-93 Strength I the scores are computed on the factored cases directly (secondary).

## 5. Two risks, kept separate (unchanged)

1. **Risk 1, P(accepted | truly exceeds)**, from data: the realised miss rate of §3, and the accept rate at fixed L = 1.02 and 1.05.
2. **Risk 2, P(truly exceeds | accepted)** requires an assumed distribution of candidate designs. It is a **scenario analysis, not a data result**.
   - Scenarios as in v1: U(0.8, 1.2), N(1.0, 0.03), N(0.95, 0.05).
   - Values are computed exactly from the CDF and always labelled "scenario".

## 6. Accept-vs-risk curve (unchanged)

For FS and G over α ∈ {0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20, 0.30}:
- realised miss;
- accept rate at L = 0.95 and at L = 1.02;
- the scenario quantities.

## 7. Diagnostics (unchanged)

- KS test of calibration vs test scores per group (flagged, not corrected for multiplicity).
- P(Mh < M) and the median bias per group.

## 8. Reporting

- Per model: every seed is listed, together with the mean, min and max over seeds of per-seed statistics. Predictions are never averaged.
- The main tables use FS at α = 0.05 with the floor: realised miss per group with intervals, accept@0.95, miss@1.02, band. G is the control.
- Models in the risk–acceptance evaluation: **L, N, U and J-ft** (three seeds each, each calibrated separately), plus the ablations and L with utilisation-consistent loss as secondary. F, G and S are included if run (batch 2).
- Miss rate, acceptance rate and per-group coverage are compared across all models.
- Naming: "design-related judgement performance" / "risk–acceptance evaluation". It is **not** called a reliability or safety guarantee.
- Equal nominal calibration targets are not described as equal realised risk.
- Worst-group risk is reported for every model.
- Scope statement: first-order linear elastic member forces of the idealised ds2 model (no deck stiffness, lever-rule load transfer, deck-provided girder lateral stability assumed). This is not a design verification of real bridges.
