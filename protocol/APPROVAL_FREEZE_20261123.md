# Freeze approval record (new file; APPROVAL_LOG.md is hash-listed in the freeze and is not edited)

2026-11-23 (JST). After the pre-freeze report (`PREFREEZE_REPORT_20261123.md`) and the candidate
`FREEZE_v2_CANDIDATE_20261123.json` (80 runs), the assistant asked the author for an explicit statement approving the
freeze and the opening of the sealed final test and calibration sets. The author replied in conversation: "可以".

- `FREEZE_v2.json` written by `code/eaai2_freeze_finalize_L.py --approve ...`; it differs from the candidate only in
  `approved_by_author`, `approval_note`, `approved`, `finalized`.
  SHA-256: b1081fe2354e9cf5ae0b48a0f0f060c4753324f17d7c79d1972898e598c752cb (file set read-only).
- `code/eaai2_freeze_L.py check` -> gate: ACCEPTED.
- N(R0) 150-epoch seed 1: not requested by the author, not trained; L(R0) vs N(R0) at 150 epochs has 2 paired seeds.
- Order of the sealed steps: split audit (`eaai2_final_checks_L.py --target final_test|final_cal --sealed`) -> build
  (`eaai2_build_final_L.py --set test|cal --sealed --split_audit_ok`) -> `eaai2_final_L.py predict / tables / stats /
  metrics / decision / risk`. Logs: `eaai_v2/logs/final_*_20261123*`.
