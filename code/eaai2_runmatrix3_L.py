"""Generates the PROPOSED batch-3 run matrix pilot_L/code3/RUN_MATRIX_batch3_PROPOSED.csv (new file; nothing existing is edited).
Columns = RUN_MATRIX_v2 columns + entry (b3 | s3 | empty, read by code/eaai2_launchx3_L.py) + est_val_hours.
Row order = priority (the launcher starts ready rows in matrix order): T seeds 1-2, S tuning, leave-one-family-out, lr sensitivity,
J-scratch seeds, training-set size, torsion weight, single-node sampler R3, T 150-epoch extensions. One disabled reference row
(T_R2_e75_lr0.0003_s0, batch 2, already trained) so that the T s0 extension row can find its parent.

Hours: est_hours_conc4 = steps x (wall hours per step of the model's batch-2 reference run, sum of epochs.jsonl wall_s, measured
under the 4-concurrent queue); est_val_hours = 10 checkpoints x eval_s of the reference run's validation.json (GPU for L / N / T / S;
J on CPU). est_hours_alone from eaai_v2/timing/alone_<M>/timing.json where it exists.

  python code/eaai2_runmatrix3_L.py [--out pilot_L/code3/RUN_MATRIX_batch3_PROPOSED.csv]
"""
import argparse, csv, json, math, os, statistics, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import eaai2_common_L as EC  # noqa: E402

COLS = ("run_id,group,kind,model,sampler,seed,epochs,lr,init,g_moment,est_steps,out_dir,depends_on,parent,enabled,est_hours_alone,"
        "est_hours_conc4,note,batch,profile,extra_args,ablate,entry,est_val_hours").split(",")
CK = os.path.join(EC.EAAI2, "checkpoints")
REF = {"L": "L_R2_e75_lr0.0003_s0", "N": "N_R2_e75_lr0.0003_s0", "T": "T_R2_e75_lr0.0003_s0", "J": "J_R0_e75_lr0.0003_s0",
       "S": "S_R2_e75_lr0.0003_s0", "S3": "S_R2_e75_lr0.0003_s0"}
STD_STEPS = 84375
FAMS = ("vierendeel", "arch", "girder")
FILES_PER_FAM, COPIES, BATCH = 1500, 4, 16       # het truss_train per family; 1 + --aug 3 copies; batch 16


def ref_rates():
    out = {}
    for m, rid in REF.items():
        ep = [json.loads(l) for l in open(os.path.join(CK, rid, "epochs.jsonl"))]
        h_step = sum(e["wall_s"] for e in ep) / 3600 / sum(e["steps_epoch"] for e in ep)
        v = json.load(open(os.path.join(CK, rid, "validation.json")))
        val_h = sum(c["eval_s"] for c in v["curve"]) / 3600
        t = os.path.join(EC.EAAI2, "timing", f"alone_{m}", "timing.json")
        out[m] = dict(h_step=h_step, val_h=val_h, alone_s_step=json.load(open(t))["s_per_step"] if os.path.exists(t) else None,
                      median_epoch_s=statistics.median(e["wall_s"] for e in ep))
    return out


def spe(n_files_per_fam, n_fams=3):
    return math.ceil(n_fams * n_files_per_fam * COPIES / BATCH)


def epochs_for(steps_per_epoch):
    """Epoch count whose total steps is closest to the standard 84,375 (ties -> more steps)."""
    lo = STD_STEPS // steps_per_epoch; c = [lo, lo + 1]
    return min(c, key=lambda e: (abs(e * steps_per_epoch - STD_STEPS), -e))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=os.path.join(EC.Y2R, "pilot_L", "code3", "RUN_MATRIX_batch3_PROPOSED.csv"))
    A = ap.parse_args(); R = ref_rates(); rows = []

    def add(rid, group, model, sampler, epochs, lr, s_per_epoch, note, kind="train", seed=0, extra="", entry="", parent="", enabled=1, rate=None):
        steps = s_per_epoch * epochs; r = R[rate or model]
        rows.append(dict(run_id=rid, group=group, kind=kind, model=model, sampler=sampler, seed=seed, epochs=epochs, lr=lr, init="", g_moment="",
                         est_steps=steps, out_dir=f"eaai_v2/checkpoints/{rid}", depends_on="", parent=parent, enabled=enabled,
                         est_hours_alone=round(steps * r["alone_s_step"] / 3600, 2) if r["alone_s_step"] else "n/a",
                         est_hours_conc4=round(steps * r["h_step"], 2), note=note, batch=3, profile="ds2", extra_args=extra, ablate="",
                         entry=entry, est_val_hours=round(r["val_h"], 2)))

    full = spe(FILES_PER_FAM); assert full == 1125
    # reference (already trained in batch 2; disabled; parent of the T s0 extension)
    add("T_R2_e75_lr0.0003_s0", 0, "T", "R2", 75, 0.0003, full, "REFERENCE ONLY (batch 2, trained): parent of T_R2_e150_lr0.0003_s0", enabled=0)
    # 1 T seeds 1-2
    for s in (1, 2):
        add(f"T_R2_e75_lr0.0003_s{s}", 1, "T", "R2", 75, 0.0003, full, "Graph Transformer, further seed", seed=s)
    # 2 S tuning (see CODE3_BATCH3_NOTES.md section E): 2 x 2 factorial at lr 3e-4 with the existing S (neither fix) + lr 1e-4
    add("S3_R2_e75_lr0.0003_sioln_s0", 2, "S3", "R2", 75, 0.0003, full,
        "S tuning 1: per-graph load scaling + residual LayerNorm around the shared layer (3,670,969 parameters)", extra="--s3_scale_io 1 --s3_resid_ln 1", entry="s3")
    add("S3_R2_e75_lr0.0001_sioln_s0", 2, "S3", "R2", 75, 0.0001, full, "S tuning 2: as 1 with lr 1e-4", extra="--s3_scale_io 1 --s3_resid_ln 1", entry="s3")
    add("S3_R2_e75_lr0.0003_ln_s0", 2, "S3", "R2", 75, 0.0003, full,
        "S tuning 3: residual LayerNorm only (published max-abs normalisation kept)", extra="--s3_scale_io 0 --s3_resid_ln 1", entry="s3")
    add("S3_R2_e75_lr0.0003_sio_s0", 2, "S3", "R2", 75, 0.0003, full,
        "S tuning 4: per-graph load scaling only (3,669,169 parameters = S)", extra="--s3_scale_io 1 --s3_resid_ln 0", entry="s3")
    # 3 leave-one-family-out
    sl = spe(FILES_PER_FAM, 2); el = epochs_for(sl)
    for m in ("L", "N"):
        for f in FAMS:
            add(f"{m}_R2_e{el}_lr0.0003_lofo{f}_s0", 3, m, "R2", el, 0.0003, sl,
                f"leave-one-family-out: trained on the other two families, {sl} steps/epoch x {el} = {sl * el} steps; selection on training families only",
                extra=f"--holdout {f}", entry="b3")
    # 4 lr sensitivity
    for m in ("L", "N", "T"):
        for lr in (0.0001, 0.001):
            add(f"{m}_R2_e75_lr{lr}_s0", 4, m, "R2", 75, lr, full, f"learning-rate sensitivity ({m}, lr {lr})")
    # 5 J-scratch seeds
    for s in (1, 2):
        add(f"J_R0_e75_lr0.0003_s{s}", 5, "J", "R0", 75, 0.0003, full, "J-scratch (R0 analog), further seed", seed=s)
    # 6 training-set size (first n sorted files per family = the existing --n_train)
    for frac, n in ((50, 750), (25, 375)):
        sp = spe(n); ep = epochs_for(sp)
        for m in ("L", "N"):
            add(f"{m}_R2_e{ep}_lr0.0003_frac{frac}_s0", 6, m, "R2", ep, 0.0003, sp,
                f"training-set size {frac} % ({n} per family, first sorted files), {sp} steps/epoch x {ep} = {sp * ep} steps", extra=f"--n_train {n}")
    # 7 torsion weight
    for w in (100, 1000):
        add(f"L_R2_e75_lr0.0003_torsw{w}_s0", 7, "L", "R2", 75, 0.0003, full, f"torsion up-weighting W = {w} in loss B", extra=f"--tors_w {w}", entry="b3")
    # 8 single-node sampler
    add("L_R3_e75_lr0.0003_s0", 8, "L", "R3", 75, 0.0003, full, "sampler R3 = 0.85 R2 + 0.15 single nodal force on one loadable deck node", entry="b3")
    # 9 T extensions (extension rule)
    for s in (0, 1, 2):
        add(f"T_R2_e150_lr0.0003_s{s}", 9, "T", "R2", 150, 0.0003, full, "extension rule: only if the parent's selected checkpoint is the 100 % one",
            kind="ext", seed=s, parent=f"T_R2_e75_lr0.0003_s{s}")
    os.makedirs(os.path.dirname(A.out), exist_ok=True)
    with open(A.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        w.writeheader()
        w.writerow({c: "" for c in COLS} | {"run_id": "# DRAFT batch 3 - PROPOSED, not approved (generated by code/eaai2_runmatrix3_L.py; '#' rows are ignored by the launcher)"})
        for r in rows: w.writerow(r)
    act = [r for r in rows if int(r["enabled"])]
    tr = sum(r["est_hours_conc4"] for r in act); va = sum(r["est_val_hours"] for r in act)
    tr_noext = sum(r["est_hours_conc4"] for r in act if r["kind"] != "ext")
    summ = dict(rows=len(act), reference_rows=len(rows) - len(act), train_run_hours_conc4=round(tr, 1), val_hours=round(va, 1),
                train_run_hours_conc4_without_ext=round(tr_noext, 1), wall_h_4slots=round(tr / 4, 1), wall_h_4slots_without_ext=round(tr_noext / 4, 1),
                rates={m: {k: (round(v, 7) if isinstance(v, float) else v) for k, v in r.items()} for m, r in R.items()})
    print(json.dumps(summ, indent=1)); json.dump(summ, open(os.path.splitext(A.out)[0] + "_summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
