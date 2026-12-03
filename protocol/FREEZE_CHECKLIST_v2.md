# FREEZE_CHECKLIST v2 (EAAI, dataset ds2)

> **DRAFT — not frozen, pending user approval.**
>
> - Revision of `eaai_v1/protocol/FREEZE_CHECKLIST.md`. Structure and wording are kept; changes are listed in `CHANGES_FROM_V1.md`.
> - Drafted 2026-11-15.

`eaai_v2/protocol/FREEZE_v2.json` is created **by the author only**, after every item below has been fixed and recorded. Until it exists:
- the ds2 sealed case sets (`eaai_v2/data/sealed/`) are **not built**. `code/eaai2_build_final_L.py --set test|cal` refuses to run without `--sealed --split_audit_ok`.
- every v2 evaluation script refuses sealed paths (`eaai2_common_L.guard_v2`; markers `truss_test_final`, `final_test`, `final_cal`, `eaai_final_`, `/sealed/`, `test_final`, `calib`) unless `--sealed` is given.
- **[TBD: before the freeze, make `guard_v2` additionally require FREEZE_v2.json for `--sealed`, as `eaai_seal_L.guard_path` does in v1.]**
- The raw ds2 sealed splits (`/home/kewei/FEA_ds2/{sprint_x_*/truss_test_final, eaai_final_*/final_test, eaai_final_*/final_cal}`) have not been opened since generation (`MANIFEST/SEALED_README.md`).

**This round did NOT create FREEZE_v2.json.**

Each item below must appear in FREEZE_v2.json, or in a file referenced from it with its SHA-256.

## A. Models and checkpoints
- [ ] **Final model list.** Each model identifier × sampler × seed that enters any table:
  - batch 1: L_R2, N_R2, U, J-ft_R2, L-local-m_R2, L-global-m_R2, L_R2 with utilisation-consistent loss, seeds 0–2;
  - batch 2 as confirmed: J-scratch (1 seed), L_R0, L_R1, F, G, S, extensions.
- [ ] **Planned but dropped runs**, with the reason. Batch-2 rows not confirmed by the user are listed as such. Failed seeds are kept and reported, never replaced.
- [ ] **Per run:**
  - the run record (code SHA-256 of v1 and v2 files, command line, `profile`, `v2_switches`, data root, both data hashes, seeds, steps, status);
  - whether it was extended under the extension rule, with the evidence.
- [ ] **Per run:**
  - the selected checkpoint path, its SHA-256 and its step;
  - the validation curve it was selected from (`eaai2_validate_L.py`, VAL subset of the ds2 dev set; rule: minimum VAL, ties to the earlier checkpoint).
- [ ] **Switch values per run.** Every v2 switch (`eaai2_common_L.V2_SWITCHES`) with its value; any deviation from the ds2 profile is named.
- [ ] **Model-construction options:** d, nl_norm (N), the G configuration and selection (`eaai_v2/protocol/G_SELECTION.json`), the S configuration, the ablation variant and ranks (`abl_meta.json`).
- [ ] **Route per kind:**
  - direct (L, N, F, G, S, ablations);
  - superposition (U, J) over `eaai2_loads_L.eval_unit_nodes`.

## B. Data
- [ ] **ds2 raw data.** `/home/kewei/FEA_ds2/MANIFEST/*` with its SHA-256 (per-file hashes, seeds, generator code hashes `code_sha256.json` / `code_sha256_v2.json`).
- [ ] **Training-data hashes.** The v2 reference hashes per model and sampler: v1-compatible and `v2ext`, from `eaai_v2/timing/*/data_record.json` and `pilot_L/code2/CODE2_NOTES.md` §10.
- [ ] **Development set.** `eaai_v2/data/dev/test_*.pkl` with SHA-256 (`eaai_v2/data/dev/dev_manifest.json`), plus the VAL subset rule (first 100 per set and family).
- [ ] **Sealed final test and calibration case sets.** Built after the freeze by `eaai2_build_final_L.py`: file list and SHA-256, manifest, pairing by base geometry, spot FE check.
- [ ] **Case-kind names** in the sealed data (`ENDPOINTS_v2` §7). Any mapping is recorded here.
- [ ] **Groups and pairing.** Group labels (set, family) and base-geometry ids (`base_geom` field), and the homog / het pairing.
- [ ] **Data root.** `--root` used for the structure files.

## C. Endpoints and statistics (from `ENDPOINTS_v2.md`)
- [ ] P1 and P2 exactly as in ENDPOINTS_v2 §3: main members, true moduli, `sw_both`, edit state.
- [ ] The primary comparison L(R2) vs N(R2) with paired seeds, and the list of secondary comparisons and endpoints.
- [ ] Envelope definition (ENDPOINTS_v2 §2); governing set = main members; transverse members excluded from every endpoint.
- [ ] Secondary metrics and thresholds; per-structure "worst case of the kind" convention.
- [ ] Bootstrap:
  - unit = base geometry, stratified by family;
  - 2000 replicates, with the bootstrap seed recorded;
  - percentile 95 % intervals;
  - the same indices for all models.
- [ ] The original freeze rule is reported separately (ENDPOINTS_v2 §5).
- [ ] The pre-set outcome → wording table (ENDPOINTS_v2 §9).

## D. Calibration and risk (from `RISK_PROTOCOL_v2.md`)
- [ ] Main scheme FS (six groups) with G as the control; α = 0.05 main, with 0.10 and 0.02; margin floor 0 (on).
- [ ] Triage levels and scenario distributions (unchanged from v1).
- [ ] The bootstrap seed for the miss-rate intervals.
- [ ] Degree-1 homogeneity evidence for every selected checkpoint the triage rule is applied to (in particular N and F).
- [ ] The models in the risk–acceptance evaluation (L, N, U, J-ft at least).

## E. Code
- [ ] **SHA-256 of every code file used for the sealed evaluation**, at least:
  - `eaai2_predict_L.py`, `eaai2_metrics_L.py`, `eaai2_evalcore_L.py`, `eaai2_loads_L.py`, `eaai2_common_L.py`, `eaai2_build_final_L.py`, `eaai2_build_dev_L.py`;
  - `real_force2_L.py` (its prefix is executed);
  - `eaai_metrics_L.py`, `eaai_stats_L.py`, `eaai_risk_L.py` (definitions), the risk adapter [TBD];
  - the model files;
  - `unitsuper_core_L.py`, `loadcases_L.py`, `eaai_loads_L.py`, `ds2_loads_L.py`, `ds2_hl93eval_L.py` (and the generator modules it imports), `baselines_L.py`, `build_multiload_L.py`, `diag13_common_L.py`.
- [ ] Python / torch / numpy / scipy versions and the evaluation device.
- [ ] **Regression re-run with the frozen code:**
  - `eaai_v2/regress_v1.sh` (v1 reproduction);
  - the ds2 checks `eaai2_checks_L.py` (labels, linearity, mask, sampler).
  - Both must give the numbers recorded in CODE2_NOTES.

## F. After FREEZE_v2.json exists
- [ ] The sealed case sets are built once, hashed, and recorded.
- [ ] Predictions on sealed data are run once per frozen (model, seed, checkpoint), and their files are hashed into a post-freeze log.
- [ ] No change to code, checkpoints, endpoints or calibration rules after the first sealed prediction. Any later deviation is reported as a deviation, never silently applied.
