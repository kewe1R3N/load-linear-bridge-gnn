# CHANGES FROM v1 (EAAI protocol v2, dataset ds2)

> **DRAFT — not frozen, pending user approval.** Drafted 2026-11-15.
>
> Lists every difference between the v1 protocol (`eaai_v1/protocol/*`) and the v2 drafts (`ENDPOINTS_v2.md`, `RISK_PROTOCOL_v2.md`, `RUN_MATRIX_v2.csv`, `FREEZE_CHECKLIST_v2.md`, `TRAINING_PROTOCOL_v2.md`). Anything not listed is unchanged.

## 1. Changes

| item | v1 | v2 | reason |
|---|---|---|---|
| Dataset | old corpora `/home/kewei/FEA` (solid-bar-like sections, I_y = I_z = J, no self-weight, a rigid-rotation null mode, no sizing; arches stability-critical at dataset loads) | ds2, `/home/kewei/FEA_ds2`: thin-walled box / I sections, sized for strength / deflection / stability under AASHTO HL-93 Strength I, real dead load, mechanism-free bearings, no deck / floor-system members (DS2_NOTES, DS2_FULL_NOTES) | user decisions 2026-11-15: realistic sections and loads for all families |
| Scope statement | linear member forces of the given frames | first-order linear-elastic member forces of the idealised ds2 model: deck loads through cross beams (lever rule), deck stiffness neglected, girder lateral stability assumed provided by the deck (unrestrained grillage labels) | DS2_NOTES §6 decision 2; DS2_FULL_NOTES |
| Split sizes | train 1500 / dev 400 / test_final 250; sealed final test 200, calibration 150 (new geometries) | the same sizes, new seeds (9.4e9 / 9.5e9 / 9.6e9 + split offsets), disjoint from every earlier range | regeneration |
| Dataset load magnitude | family constant P range (40–250 kN; girder 30–200 kN) | 0.3–1.3 × P_des per structure (unfactored HL-93 design live load per loadable node), service level; factored combinations by superposition at evaluation | design-tied loads (user decision 1) |
| Dead load | 'deadlive' kind = artificial uniform load + patch | structure's own DC + DW nodal vector: kinds `dead` (p 0.25 of the slot) and `deadlive_real` (dead + patch); loads act on rib / top-chord nodes | user decision 2 |
| Utilisation | S = I / (0.5 √(12 I / A)) | true elastic section moduli W_y, W_z (`beam_Wy`, `beam_Wz`) | user decision; old formula over-states the governing utilisation 1.07 / 1.45 / 1.33 (arch / girder / Vierendeel) |
| Governing set | all members | main members only (ribs, ties, hangers; girders; chords, posts, end posts) | user decision 3 |
| Transverse members | part of the governing set | reported separately with the analytic own-span correction; not part of any endpoint | lever-rule labels omit own-span bending |
| Edit state | random beam among all beams; I, J × 2 | random **main** beam; I, J × 2, A kept, W × √2 (section √2 deeper at equal area) | main-member governing set; W must be defined for true utilisation (recommendation, switch `--edit_pool`) |
| Samplers | R0, R1; primary R1 | R0, R1 (with the dead-load kinds), R2 = 0.85 R1 + 0.15 'lines'; primary **R2** | HL-93 coverage of multi-line decks 89–90 % without 'lines' (DS2_NOTES §3); user decision |
| U unit-load set | loadable deck nodes | deck + dead-loaded free nodes (`deck_dead`) | dead load acts on rib / top-chord nodes; otherwise U extrapolates (recommendation) |
| Superposition route (U, J) at evaluation | loadable deck nodes | loadable deck nodes + every further loaded node | same reason |
| Augmentation | `--aug 3`, A × √c, I, J × c | unchanged, plus W × c^(3/4) (consistent geometric similarity) | true moduli (recommendation) |
| Loss | loss B, all members | unchanged (default); utilisation-consistent weighting is a flag (`--loss_weight util`) and a pre-declared secondary comparison | user / main session: "output-side metric" question (op16) |
| Validation device | CPU except S | GPU for direct-route models (L, N, F, G, S, ablations), CPU for U / J (CPU ~9 min vs GPU ~1 min per checkpoint; VAL difference ~5e-9) | cost of the 225-case dev set |
| Validation set | `pilot_L/multiload/test_*.pkl`, 600 structures (first 100 dev per set and family), 50 cases | `eaai_v2/data/dev`, built from all 400 dev structures per set and family (225 cases per state); **VAL uses the first 100 per set and family** (600, as v1) | v1 size and cost; the rest serves exploratory development analyses (choice, see §2) |
| VAL definition | env_sw_both P90, all members, old formula | env_sw_both P90, main members, true moduli; dead + sweep and HL-93 computed as secondary numbers, not used for selection | follows the utilisation / governing-set changes |
| Evaluation case families | main 50 (+ challenge 20 + unseen 30 on the sealed test) | + dead (1), dead + live sweeps (40), diag13-type controlled one-side loads (60), HL-93 service / Strength I (≤ 24); challenge and unseen also on the dev set | user decisions (dead load; HL-93 evaluation loads); controlled loads from diag13 |
| Secondary endpoints | load-type table (amendment 2026-11-14) | the same load types + dead + live sweep envelope + HL-93 service / Strength I + one-sided / offset; all in the main text regardless of sign | coordinator decision |
| Comparisons | primary L vs N (R1); secondary L vs J (scratch formal, J-ft named), U, G, S, F | primary L vs N (**R2**); named secondary L vs J-ft, L vs U; ablations L-local-m, L-global-m; pre-declared L-util-loss vs L; sampler L (R0, R1 vs R2); batch 2: J-scratch (1 seed), F, G, S | coordinator decision |
| J-ft start | historical v1 U final models | the ds2 U 75-epoch final model of the same seed (batch 1) | no ds2 U exists otherwise |
| J-scratch | formal, 3 seeds | batch 2, **one seed**, R0 analog | user decision |
| Run matrix | 7 groups, all enabled (`RUN_MATRIX.csv`) | batch 1 (21 runs, enabled) / batch 2 (disabled until confirmed after batch 1) (`RUN_MATRIX_v2.csv`) | coordinator decision |
| Historical models | R0 finals of L, N, F and U used without checkpoints | none: every model is trained on ds2 with checkpoints | new dataset |
| Freeze-rule thresholds | absolute 0.05 at old load levels | unchanged rule; note that ds2 utilisations are service-level (≈ 0.4–0.7) | magnitude change |
| Risk protocol | old utilisation, all members | true moduli, main members; secondary scores on the dead + live envelope and HL-93 Strength I; homogeneity re-check of the selected checkpoints | follows the above |
| Code path | `eaai_*_L.py`, `real_force_L.py` | `eaai2_*_L.py`, `real_force2_L.py` (v1 behaviour reproduced exactly with `--profile v1`: data hashes, validation numbers, first steps; `pilot_L/code2/CODE2_NOTES.md`) | v1 stays reproducible |
| Data hash | verify_flag tensor hash | the same + an additional `train_tensor_sha256_v2ext` covering W, dead vectors, P_des and masks | coordinator task A |
| Status of v1 results | development evidence | development-stage evidence on a **superseded dataset**; not results of the v2 protocol | dataset change |

## 2. Choices made by the drafting agent (not covered by an explicit decision; need confirmation)

1. **VAL subset:** the first 100 of the 400 dev structures per set and family (v1 size), not all 400. Reason: validation cost with 225 cases per state.
2. **Share of pure-dead cases:** p_dead = 0.25 of the deadlive slot, i.e. 5 % of R0 draws. The live part of `deadlive_real` is one patch draw.
3. **Dead load on uz-restrained nodes is zeroed** (it goes to the reactions; the labels are unchanged). This avoids support loads dominating the input scale s_F.
4. **Edit state W factor:** √2 on both moduli of the edited beam.
5. **HL-93 cases:** K = 12 per structure, ranked as in `ds2_hl93eval_L` (plain u_true, without the girder ρ factors). They are predicted directly by every model; the FE labels come from the combined vector.
6. **diag13-type set:** α ∈ {0, 0.5, 1} only (v1 diag13 used 5 α values), F_tot = 0.4 n_ld P_ref.
7. **Per-structure value of random / challenge / HL-93 kinds** for the secondary endpoints = the worst case of that kind (v1 paired-table convention).
8. **Freeze rule `du_edit`** is computed at the edited main beam.
9. **Risk protocol secondary scores** on `dl_sw_both` and HL-93 Strength I.
10. **Batch-2 extensions:** listed for every batch-1 and batch-2 base run except J-ft.
11. **Exploratory row deleted:** the earlier `--aug 0` exploratory row was dropped from the matrix.
12. **Sampler for the J-scratch analog:** R0 with the dead kinds, labelled "R0 analog".

## 3. Forced hyperparameter changes due to ds2

None so far: 18,000 items per epoch, 1,125 steps per epoch, 75 epochs, lr 3e-4 (J-ft 1e-4, 36 epochs), unchanged capacities.

- J's memory per step is the same order as in v1 (smoke 4.5 GiB, v1 4.5 GiB).
- Timing benchmark (CODE2_NOTES §10.5): J 3.94 h per 75-epoch run alone, ≥ 5.95 h 4-concurrent, peak 6.2 GiB; J-ft 1.89 / ≥ 2.86 h. No budget-forced change proposed.

## 4. Inputs to verify against the AASHTO LRFD specification (10th ed., 2024) before publication (DS2_NOTES §4)

**AASHTO values:**
- truck / tandem / lane loads and spacings;
- IM 33 %;
- multiple presence factors;
- design-lane rule;
- the two-truck pier rule;
- Strength I factors 1.25 / 1.50 / 1.75;
- pedestrian load 3.6 kPa without m;
- deflection criteria L/800 / L/1000 and their loading;
- 6.10.2 proportion limits;
- 6.10.8.2.3 LTB (Fyr rule);
- **6.10.8.2.2 FLB formulas (from memory, not verified)**, including the elastic continuation added in ds2full beyond the noncompact limit;
- the slab-depth rule;
- unit weights;
- bracing slenderness 140.

**Other values:**
- DW 2.0 kPa and barriers 5 kN/m;
- κ = 0.20 / 0.10;
- box plate c/t ≤ 80;
- hanger limit 0.6 f_y;
- α_cr ≥ 5;
- diaphragm proportions;
- arch proportions;
- Vierendeel proportions;
- the arch steel cap (2 × fit);
- steel-weight references.
