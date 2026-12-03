"""Generate eaai_v1/protocol/RUN_MATRIX.csv (spec 3.6), the local launcher script and the generic job template.
Nothing is started.

  python code/eaai_runmatrix_L.py [--root /home/kewei/FEA] [--ms_per_step_json eaai_v1/logs/timing/ms_per_step.json]

Row kinds:
  train      a training run of eaai_train_L.py (then eaai_validate_L.py on all its checkpoints).
  validate   an EXISTING final model registered as a run directory (symlinked file, run_record.json marked historical)
             and validated; no training.
  ext        150-epoch rerun from scratch (cosine over 150 epochs) of `parent`, started only if the parent's validation
             says extension_eligible (selected checkpoint in the last 10 % of steps); otherwise skipped by rule.
  gsel       group 6, seeds 1-2 of the G configuration chosen among the four seed-0 candidates (lowest VAL of the
             selected checkpoint; tie -> earlier row). lr / g_moment are resolved by the launcher at start time.
Columns: run_id, group, kind, model, sampler, seed, epochs, lr, init, g_moment, est_steps, out_dir, depends_on,
         parent, enabled, est_hours_alone, est_hours_conc4, note
"""
import argparse, csv, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import eaai_common_L as EC  # noqa: E402

SPE = 1125                                    # optimiser steps per epoch (18,000 items / 16), measured, R0 and R1
CK = "eaai_v1/checkpoints"
HIST = {("L", 0): "pilot_L/loadlin/model_LOADLIN_het_d256_aug3_e75_la1_seed0.pt",
        ("L", 1): "pilot_L/loadlin/model_LOADLIN_het_d256_aug3_e75_la1_seed1.pt",
        ("L", 2): "pilot_L/loadlin/model_LOADLIN_het_d256_aug3_e75_la1_seed2.pt",
        ("N", 0): "pilot_L/loadlin/model_LOADNL_het_d256_aug3_e75_la1_nonlin_seed0.pt",
        ("N", 1): "pilot_L/loadlin/model_LOADNL_het_d256_aug3_e75_la1_nonlin_seed1.pt",
        ("N", 2): "pilot_L/loadlin/model_LOADNL_het_d256_aug3_e75_la1_nonlin_seed2.pt",
        ("F", 0): "pilot_L/multiload/model_F0_het_d256_aug3_e75_la1_lr3e-4_seed0.pt",
        ("F", 1): "pilot_L/multiload/model_F0_het_d256_aug3_e75_la1_lr3e-4_seed1.pt",
        ("U", 0): "pilot_L/unitload/model_F0_het_d256_aug3_e75_la1unit_lr3e-4_seed0.pt",
        ("U", 1): "pilot_L/unitload/model_F0_het_d256_aug3_e75_la1unit_lr3e-4_seed1.pt",
        ("U", 2): "pilot_L/unitload/model_F0_het_d256_aug3_e75_la1unit_lr3e-4_seed2.pt"}


def rid(model, sampler, epochs, lr, seed, extra=""):
    return f"{model}_{sampler}_e{epochs}_lr{lr:g}{extra}_s{seed}"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ms_per_step_json", default="eaai_v1/logs/timing/ms_per_step.json")
    A = ap.parse_args()
    ms = json.load(open(A.ms_per_step_json)) if os.path.exists(A.ms_per_step_json) else {}
    rows = []

    def add(group, kind, model, sampler, seed, epochs, lr, init="", g_moment="", depends="", parent="", enabled=1, note="", run_id=None):
        r = run_id or rid(model, sampler, epochs, lr, seed, f"_{g_moment}" if model == "G" and g_moment else "")
        steps = SPE * epochs if kind != "validate" else 0
        a1 = ms.get("alone", {}).get(model); a4 = ms.get("conc4", {}).get(model)
        rows.append(dict(run_id=r, group=group, kind=kind, model=model, sampler=sampler, seed=seed, epochs=epochs, lr=lr, init=init,
                         g_moment=g_moment, est_steps=steps, out_dir=f"{CK}/{r}", depends_on=depends, parent=parent, enabled=enabled,
                         est_hours_alone=round(steps * a1 / 3.6e6, 2) if a1 and steps else "",
                         est_hours_conc4=round(steps * a4 / 3.6e6, 2) if a4 and steps else "", note=note))
        return r

    def ext(group, parent_row, note=""):
        p = rows[[x["run_id"] for x in rows].index(parent_row)]
        add(group, "ext", p["model"], p["sampler"], p["seed"], 150, p["lr"], p["init"], p["g_moment"], parent=parent_row,
            run_id=parent_row.replace("_e75_", "_e150_"), note="extension rule: only if parent's selected checkpoint is in the last 10 % " + note)

    # group 1: J-scratch R0
    g1 = [add(1, "train", "J", "R0", s, 75, 3e-4, note="J-scratch (formal)") for s in range(3)]
    for r in g1: ext(1, r)
    # group 2: L, N, F on R1 (+ registration / validation of the existing R0 finals, no training)
    g2 = [add(2, "train", m, "R1", s, 75, 3e-4) for m in ("L", "N", "F") for s in range(3)]
    for m in ("L", "N", "F"):
        for s in range(3):
            if (m, s) in HIST:
                add(2, "validate", m, "R0", s, 75, 3e-4, init=HIST[(m, s)], run_id=f"hist_{m}_R0_e75_s{s}",
                    note="existing R0 final model (no intermediate checkpoints); validated only")
    add(2, "train", "F", "R0", 2, 75, 3e-4, enabled=0,
        note="NOT in the spec: F R0 at lr 3e-4 exists only for seeds 0,1 (seed 2 only at lr 1e-3); author decides")
    for r in g2: ext(2, r)
    # group 3: J-scratch R1
    g3 = [add(3, "train", "J", "R1", s, 75, 3e-4) for s in range(3)]
    for r in g3: ext(3, r)
    # group 4: U existing 75 epochs -> validate; extension (150 epochs, unit loads) by rule
    for s in range(3):
        h = add(4, "validate", "U", "unit", s, 75, 3e-4, init=HIST[("U", s)], run_id=f"hist_U_unit_e75_s{s}",
                note="existing U final model; only the final checkpoint exists, so the extension rule always fires (degenerate)")
        add(4, "ext", "U", "unit", s, 150, 3e-4, parent=h, run_id=f"U_unit_e150_lr0.0003_s{s}",
            note="extension rule; earlier 150-epoch U runs were interrupted (not reused)")
    # group 5: S R1
    g5 = [add(5, "train", "S", "R1", s, 75, 3e-4, note="StructGNN aligned h900") for s in range(3)]
    for r in g5: ext(5, r)
    # group 6: G candidates (seed 0) then chosen config seeds 1-2
    cands = [add(6, "train", "G", "R1", 0, 75, lr, g_moment=gm, note="G candidate") for lr in (3e-4, 1e-3) for gm in ("sqrt_rin", "lumped")]
    for s in (1, 2):
        add(6, "gsel", "G", "R1", s, 75, "auto", g_moment="auto", depends=";".join(cands), run_id=f"G_R1_e75_sel_s{s}",
            note="config = candidate with the lowest VAL at its selected checkpoint")
    add(6, "ext", "G", "R1", 0, 150, "auto", g_moment="auto", parent="@GSEL0", run_id="G_R1_e150_sel_s0", note="extension rule on the chosen seed-0 candidate")
    for s in (1, 2):
        add(6, "ext", "G", "R1", s, 150, "auto", g_moment="auto", parent=f"G_R1_e75_sel_s{s}", run_id=f"G_R1_e150_sel_s{s}", note="extension rule")
    # group 7: J-ft R0 (supplement): from the 75-epoch U, 36 epochs, lr 1e-4
    for s in range(3):
        add(7, "train", "J", "R0", s, 36, 1e-4, init=HIST[("U", s)], run_id=f"Jft_R0_e36_lr0.0001_s{s}",
            note="J-ft (supplement); not subject to the extension rule (fixed fine-tuning protocol)")
    os.makedirs(f"{EC.EAAI}/protocol", exist_ok=True)
    out = f"{EC.EAAI}/protocol/RUN_MATRIX.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("wrote", out, len(rows), "rows")
    # summary
    tot = {}
    for r in rows:
        if r["kind"] in ("train", "gsel") and r["enabled"]:
            a = r["est_hours_conc4"] or 0; tot[r["group"]] = tot.get(r["group"], 0) + (a if isinstance(a, float) else 0)
    print("GPU-hours (sum of per-run wall at 4 concurrent, base runs only) per group:", {k: round(v, 1) for k, v in tot.items()})


if __name__ == "__main__":
    main()
