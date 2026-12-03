# ENDPOINTS v2 (EAAI, dataset ds2)

> **DRAFT — not frozen, pending user approval.**
>
> - Revision of `eaai_v1/protocol/ENDPOINTS.md`. Its structure, rules and wording are kept wherever nothing changed; every change is listed in `CHANGES_FROM_V1.md`.
> - Drafted 2026-11-15 by the v2 code agent.
> - Nothing in this file was chosen after looking at sealed data. No sealed data has been read, and no v2 model has been trained.
> - Placeholders are marked **[TBD]**.

## 1. Data, states, models

**Dataset ds2.**
- Definition and generation:
  - `pilot_L/ds2/DS2_NOTES.md` (definition, pilot);
  - `pilot_L/ds2/DS2_FULL_NOTES.md` (full generation, seeds, checks);
  - root `/home/kewei/FEA_ds2`, manifests in `MANIFEST/`.
- Three families of steel road bridges (tied arch, multi-girder grillage, Vierendeel truss), each in a homogeneous (homog) and a heterogeneous (het) version paired by seed.

**Structural model and scope.**
- Realistic thin-walled box and I sections with distinct A, I_y, I_z, J and elastic moduli.
- Every structure is sized for strength, live-load deflection and (arch, Vierendeel) elastic stability under AASHTO LRFD HL-93 Strength I.
- Real dead load (DC + DW) as nodal loads.
- Mechanism-free bearings.
- No deck or floor-system members: deck loads reach the panel nodes through the cross beams (lever rule), and deck stiffness is neglected. Girder lateral stability is assumed to be provided by the deck; the labels are those of the unrestrained grillage.
- **Scope: first-order linear-elastic member forces.**

**Dataset loads.**
- Unfactored service level, tied to each structure's own design live load: random magnitudes 0.3–1.3 × P_des (`ds2_P_des`).
- Factored combinations are formed by superposition at evaluation only.

**Splits.** Per family and set:

| split | files | role |
|---|---|---|
| `truss_train` | 1500 | training |
| `truss_test_audit` | 400 | development / validation |
| `truss_test_final` | 250 | sealed reserve, not used by this protocol |
| `eaai_final_*/final_test` | 200 | sealed final test |
| `eaai_final_*/final_cal` | 150 | sealed calibration |

Seeds are new and disjoint from every earlier range (DS2_FULL_NOTES §1).

**Final test set.**
- `eaai_v2/data/sealed/` is built by `code/eaai2_build_final_L.py --set test` (**not built yet**; dry run on development data only).
- Per family, `final_test[0:200]` × {homog, het}: 1200 structure instances.
- Each structure has two states:
  - `base`: as built;
  - `edit`: one **main-member** beam with I_y, I_z and J doubled, A unchanged, elastic moduli × √2 (a section √2 deeper at equal steel area). Drawn with seed 3, in file order.

**Cases per state** (case kinds are read from the data files; the code never assumes them):

| group | cases |
|---|---|
| main test | 50: 20 `sw_patch` + 20 `sw_axle2` (q = Q = P_ref, the design-tied stored-pattern magnitude) + 10 random (full, patch × 3, axles × 3, deadlive × 3; `rand_deadlive` = the structure's own dead load + a patch) |
| dead load | 1 (`dead`) |
| dead + live sweeps | 40 (`dl_sw_patch`, `dl_sw_axle2`) |
| controlled one-side loads (diag13 type) | 60 (`d13_<coverage>_a<α>`, α ∈ {0, 0.5, 1}) |
| engineering challenge | 20 (`ch_oneside`, `ch_offset`) |
| unseen forms | 30 (`unseen_iid`, `unseen_sin`, `unseen_alt`) |
| HL-93 evaluation cases | ≤ 12 × {`hl93_service`, `hl93_strength`} (`code/ds2_hl93eval_L.py`; governing truck / tandem / two-truck + lane positions, superposed with DC / DW) |

- Random magnitudes are design-tied (0.3–1.3 × P_des).

**Models.** L, N, U, J-ft, the ablations L-local-m and L-global-m, and L with utilisation-consistent loss weighting (batch 1), with seeds 0, 1 and 2. Batch-2 models (J-scratch, L_R0, L_R1, F, G, S, extensions) only if confirmed (`RUN_MATRIX_v2.csv`).
- Each run is evaluated at the checkpoint selected by the rule in §8 and recorded in FREEZE_v2.json.

**Routes.**
- U and J: superposition of unit responses over the loadable deck nodes **plus every further node loaded in the case set** (the dead load acts on arch rib and Vierendeel top-chord nodes); `eaai2_loads_L.eval_unit_nodes`.
- L, N, F, G and S: direct prediction.
- Implemented in `code/eaai2_predict_L.py` / `code/eaai2_evalcore_L.py`.

## 2. Envelope definition — v1 definition retained, with true moduli and the main-member governing set

1. For every case k of the envelope set, the member forces are predicted (or taken from the FE labels). Each member's utilisation is then recovered with the **true elastic section moduli**:
   - beam: |N|/(f_y A) + max(|M_y,i|/(f_y W_y) + |M_z,i|/(f_y W_z), |M_y,j|/(f_y W_y) + |M_z,j|/(f_y W_z));
   - truss: |N|/(f_y A_t);
   - f_y = 355 MPa; W_y, W_z = `beam_Wy`, `beam_Wz` (`real_force2_L.util --util true`);
   - this gives u_k(e).
2. U_env(e) = max_k u_k(e), computed separately for FE and for the prediction.
3. **Governing set = main members** (`ds2_main_beam`, `ds2_main_member`):
   - arch: ribs, ties, hangers;
   - girder: girders;
   - Vierendeel: chords, posts, end posts.
   - env_gn = max over the envelope-governing main members {e main : U_env,FE(e) ≥ 0.5 max_main U_env,FE} of |U_env,pred(e) − U_env,FE(e)| / max_main U_env,FE.
4. The value reported is the P90 of env_gn over structures, computed per family and for `homog_all` (600) and `het_all` (600).

- The envelope set `sw_both` is the 40 live sweep positions (`sw_patch` + `sw_axle2`). The per-sweep envelopes are also reported.
- The "recover per case, then take the maximum" definition is unchanged from v1.
- **Transverse members** (cross beams, end cross beams, rib struts, portals; girder diaphragms; Vierendeel floor beams, struts, portals) are reported separately. This includes their utilisation level with and without the analytic own-span correction `ds2_Mcorr`. **They are not part of any endpoint.**

## 3. Primary endpoints and primary comparison

| | definition |
|---|---|
| **P1** | Final test set, `edit` state, envelope `sw_both` (40 live sweep positions), normalised governing error env_gn on main members as in §2, P90 over the **600 het structures** (`het_all`). |
| **P2** | The same over the **600 homog structures** (`homog_all`). |
| **Primary comparison** | L vs N, both trained with sampler **R2**. Seeds are paired (seed s of L with seed s of N, s = 0, 1, 2). Reported per seed and as the mean over seeds: the difference P90_L − P90_N, the relative reduction (P90_N − P90_L)/P90_N, and their 95 % paired-bootstrap intervals (§6). Done separately for P1 and P2. |

- Each seed is evaluated independently: per-seed P90, then the mean of the per-seed P90s. Predictions are never averaged over seeds.
- No significance threshold or multiplicity correction is pre-specified. P1 and P2 are both primary and are reported side by side. The interval covers test-geometry sampling only.

## 4. Secondary and exploratory

**Pre-declared secondary endpoints.** Same metric, edit state, homog_all / het_all, per seed and mean. All are **reported in the main text regardless of sign**:
- random axles (`rand_axles`);
- random patch (`rand_patch`);
- dead + live (`rand_deadlive`);
- full (`rand_full`);
- one-sided and offset loading (`ch_oneside`, `ch_offset`);
- the dead + live sweep envelope (`dl_sw_both`: the 40 sweep positions each superposed with the structure's dead load);
- the **HL-93 evaluation cases**, service and Strength I (`hl93_service`, `hl93_strength`). This is code-pattern loading that is never used in training; per structure, the worst case of each level.
- For the random and challenge kinds, the per-structure value is the worst case of that kind (as in the v1 paired tables). The case-level P90 over (structure × case) is also reported.

**Secondary comparisons** (same metric and bootstrap, per seed and mean):
- **L vs J-ft** (named secondary; J-ft starts from the ds2 U 75-epoch final model of the same seed);
- **L vs U** (named secondary);
- **ablations: L vs L-local-m and L vs L-global-m** (capacity-matched, 3,682,784 parameters each);
- **output-side metric: L with utilisation-consistent loss weighting vs L default** (pre-declared secondary);
- **sampler comparison for L: R0 and R1 vs R2** (batch 2, if confirmed);
- batch 2, if confirmed: L vs J-scratch (one seed; reported as a single-seed result), L vs F, L vs G, L vs S.

**Breakdowns**, all reported for every model and seed by `code/eaai2_metrics_L.py --members main`:
- per family;
- per set;
- per state;
- per case kind: P90 over (structure × case), median, P90 over structures of the worst case of the kind;
- the controlled one-side loads (diag13 type) by coverage and α;
- the unseen-form kinds.

**Secondary metrics** as in v1 (defined before any sealed data was read), computed on main members:
- end-moment error `em`. Exception: it uses all beams;
- under-estimated maximum utilisation;
- governing-set recall / Jaccard at th ∈ {0.5, 0.9};
- historical identification rates `id_exact`, `id_2pct`.

**Exploratory analyses on ds2 development data** (repeated from v1 development work, exploratory only):
- the operator-level analysis (op16: error vs training energy, coverage of the load space);
- the controlled-load diag13 analysis (left/right asymmetry × coverage);
- the paired development table (`code/eaai2_paired_dev_L.py`).

**All v1 results** (pilot_L notes, eaai_v1 validation results) are development-stage evidence on a **superseded dataset**. They are not results of this protocol.

Design-related evaluation: `RISK_PROTOCOL_v2.md`.

## 5. Original freeze rule, reported separately

As in v1, with true moduli and edited main beams:
- du_gov = max over governing main members of |u_pred − u_FE|;
- du_edit = |u_pred − u_FE| at the edited beam;
- admit iff P90(du_gov) ≤ 0.05 **and** P90(du_edit) ≤ 0.05.
- Computed on the stored single load pattern (`freeze_rule_single`) and, as an extension, on the `sw_both` envelope.
- Reported whatever the outcome.
- Note: dataset magnitudes are now service-level and design-tied, so absolute utilisations are of order 0.4–0.7 (DS2_FULL_NOTES §4). The absolute 0.05 threshold therefore has a different meaning than in v1.

## 6. Statistics (`code/eaai_stats_L.py` definitions, unchanged)

- Paired cluster bootstrap with 2000 replicates; the seed is recorded in the run JSON (default 20261114).
- The resampling unit is the base geometry: the homog and het versions share it (pairing by geometry hash, `base_geom`), and a geometry is drawn with both versions, both states and all cases.
- Draws are stratified by family.
- One count matrix is drawn once and used for every model, seed, group and comparison.
- Intervals are 95 % percentile intervals.
- **They reflect test-geometry sampling only. Training-seed uncertainty is not included.** All three seeds are always listed. J-scratch, if run, has one seed and is labelled so.

## 7. Case-kind names that the code relies on

- `sw_patch`, `sw_axle2` (primary envelope).
- `dl_sw_patch`, `dl_sw_axle2` (dead + live envelope).
- `hl93_service`, `hl93_strength`.
- `rand_*`, `ch_oneside`, `ch_offset`, `dead`, `d13_*`, `unseen_*`.
- The stored single pattern is appended as kind `single`.
- Any other name must be mapped in FREEZE_v2.json before any sealed prediction.

## 8. Checkpoint selection, validation, extension (training rules unchanged from v1 TRAINING_PROTOCOL)

- **Checkpoints:** after the optimiser step that completes k × 10 % of the total steps (k = 1..10).
- **VAL:**
  - P90 of env_gn (`sw_both`, main members, true moduli, edit state) over homog_all and het_all of the **validation subset**: the first 100 of the 400 `truss_test_audit` structures per family and set (600 structures, v1's size). VAL = (homog_all + het_all) / 2.
  - The dead + live sweep envelope and the HL-93 service / Strength I values are computed at validation time as secondary numbers. **They are not used for selection.**
  - The remaining 300 development structures per family and set are used only for exploratory development analyses.
- **Selection:** **one checkpoint selection per run**, the minimum VAL among the 10 %-step checkpoints; ties go to the earlier step. No per-load-type selection.
- **Extension rule** (identical for all models): if the selected checkpoint lies in the last 10 % of the steps (the 100 % checkpoint), one rerun from scratch for 150 epochs with the same seed, sampler and lr; validated and selected the same way; both runs reported. J-ft keeps its fixed 36-epoch protocol and is not subject to the rule.
- **Failed seeds** are not replaced. Interrupted runs are resumed.
- **Opening the final test:** the sealed test set is built and opened only after all runs are complete, the checkpoints are selected by the validation rule and FREEZE_CHECKLIST_v2 is recorded.

## 9. Wording fixed in advance by outcome

L vs the best-trained J variant (J-ft, or J-scratch if run) on the final test, and L vs N:
- **envelope close, distributed loads clearly behind** → "the parameterisation adds a load-type-dependent benefit";
- **level on all main tasks** → "the gain is due to the strictly linear representation and combined-response supervision; the parameterisation is one effective implementation";
- **level but at higher training cost** → report the cost difference under equal conditions;
- **control better** → reported as such; no claim that the proposed parameterisation is better.

For the output-side metric comparison (utilisation-consistent loss vs default):
- **better on P1/P2** → "utilisation-consistent output weighting improves the governing-member accuracy";
- **level** → "the output weighting does not change the governing accuracy at this budget";
- **worse** → reported as such.

No new modules are added to defend an architecture claim. HL-93 results are described as "code-pattern evaluation loading not used in training", never as a design check of real bridges.
