"""Generates eaai_v2/protocol/RUN_MATRIX_v2.csv (DRAFT, not frozen) from the batch plan of the v2 protocol draft, and fills the
projected hours from the timing benchmark eaai_v2/timing/{alone,conc4}_<M>/timing.json (models without a benchmark: 'TBD').
New file. Columns = v1 RUN_MATRIX columns + batch, profile, extra_args, ablate.
  batch 1 (enabled = 1): L_R2, N_R2, U, Jft_R2, L-local-m_R2, L-global-m_R2, L_R2 with --loss_weight util; seeds 0-2.
  batch 2 (enabled = 0 until the user confirms after batch 1): J-scratch R0 seed 0, L_R0 / L_R1 seeds 0-2, F / S R2 seeds 0-2,
          G candidates + selection (R2), and every extension row (extension rule) of batch 1 and batch 2 runs.
  python code/eaai2_runmatrix_L.py
"""
import csv, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import eaai2_common_L as EC  # noqa: E402

COLS = ("run_id,group,kind,model,sampler,seed,epochs,lr,init,g_moment,est_steps,out_dir,depends_on,parent,enabled,est_hours_alone,"
        "est_hours_conc4,note,batch,profile,extra_args,ablate").split(",")
SPE = 1125                                  # 18,000 items / batch 16 (ds2 train 1500 per family, het, 1 + 3 aug copies)
TIM = os.path.join(EC.EAAI2, "timing")
PROXY = {"L": "L", "N": "N", "U": "U", "J": "J", "Lloc": "L", "Lglob": "L"}     # ablations: same step cost class as L (assumed)


def hours(model, epochs, kind):
    m = PROXY.get(model)
    p = os.path.join(TIM, f"{kind}_{m}", "timing.json") if m else None
    if not p or not os.path.exists(p): return "TBD"
    t = json.load(open(p)); return round(SPE * int(epochs) * t["s_per_step"] / 3600, 2)


rows = []


def add(rid, group, kind, model, sampler, seed, epochs, lr, batch, init="", gm="", depends="", parent="", note="", extra="", ablate="", tmodel=None):
    tm = tmodel or model
    rows.append(dict(run_id=rid, group=group, kind=kind, model=model, sampler=sampler, seed=seed, epochs=epochs, lr=lr, init=init, g_moment=gm,
                     est_steps=SPE * int(epochs), out_dir=f"eaai_v2/checkpoints/{rid}", depends_on=depends, parent=parent, enabled=1 if batch == 1 else 0,
                     est_hours_alone=hours(tm, epochs, "alone"), est_hours_conc4=hours(tm, epochs, "conc4"), note=note, batch=batch, profile="ds2",
                     extra_args=extra, ablate=ablate))


S = (0, 1, 2)
# ---------------- batch 1
for s in S: add(f"L_R2_e75_lr0.0003_s{s}", 1, "train", "L", "R2", s, 75, "0.0003", 1, note="primary comparison L vs N (R2)")
for s in S: add(f"N_R2_e75_lr0.0003_s{s}", 1, "train", "N", "R2", s, 75, "0.0003", 1, note="primary comparison L vs N (R2)")
for s in S: add(f"U_unit_e75_lr0.0003_s{s}", 2, "train", "U", "unit", s, 75, "0.0003", 1, note="unit loads over deck + dead-loaded nodes (deck_dead); start of J-ft")
for s in S: add(f"Jft_R2_e36_lr0.0001_s{s}", 2, "train", "J", "R2", s, 36, "0.0001", 1, init=f"eaai_v2/checkpoints/U_unit_e75_lr0.0003_s{s}/model_F0_het_eaai_seed{s}.pt",
                depends=f"U_unit_e75_lr0.0003_s{s}", note="J-ft from the ds2 U 75-epoch final model; fixed 36-epoch protocol, not subject to the extension rule")
for ab, tm in (("local", "Lloc"), ("global", "Lglob")):
    for s in S: add(f"ablm_{ab}_R2_e75_lr0.0003_s{s}", 3, "train", "L", "R2", s, 75, "0.0003", 1, ablate=ab, tmodel=tm, note=f"L-{ab}-m (capacity matched, 3,682,784 params)")
for s in S: add(f"L_R2_e75_lr0.0003_lwutil_s{s}", 4, "train", "L", "R2", s, 75, "0.0003", 1, extra="--loss_weight util",
                note="pre-declared secondary: utilisation-consistent loss weighting vs L default")
# ---------------- batch 2 (disabled until confirmed)
add("J_R0_e75_lr0.0003_s0", 5, "train", "J", "R0", 0, 75, "0.0003", 2, note="J-scratch, R0 analog, ONE seed (user decision)")
for smp in ("R0", "R1"):
    for s in S: add(f"L_{smp}_e75_lr0.0003_s{s}", 6, "train", "L", smp, s, 75, "0.0003", 2, note=f"sampler comparison for L ({smp} vs R2)")
for m, note in (("F", "F0 direct"), ("S", "StructGNN aligned h900")):
    for s in S: add(f"{m}_R2_e75_lr0.0003_s{s}", 7, "train", m, "R2", s, 75, "0.0003", 2, note=note)
for lr in ("0.0003", "0.001"):
    for gm in ("sqrt_rin", "lumped"): add(f"G_R2_e75_lr{lr}_{gm}_s0", 8, "train", "G", "R2", 0, 75, lr, 2, gm=gm, note="G candidate")
cand = ";".join(f"G_R2_e75_lr{lr}_{gm}_s0" for lr in ("0.0003", "0.001") for gm in ("sqrt_rin", "lumped"))
for s in (1, 2): add(f"G_R2_e75_sel_s{s}", 8, "gsel", "G", "R2", s, 75, "auto", 2, gm="auto", depends=cand, note="config = candidate with the lowest VAL")
# extensions (extension rule; batch 2)
base = [r for r in rows if r["kind"] == "train" and not r["run_id"].startswith(("Jft", "G_R2_e75_lr"))] + [r for r in rows if r["kind"] == "gsel"]
for r in list(base):
    rid = r["run_id"].replace("_e75_", "_e150_")
    add(rid, r["group"], "ext", r["model"], r["sampler"], r["seed"], 150, r["lr"], 2, gm=r["g_moment"], parent=r["run_id"], extra=r["extra_args"],
        ablate=r["ablate"], tmodel={"ablm_l": "Lloc", "ablm_g": "Lglob"}.get(r["run_id"][:6], r["model"]), note="extension rule: only if the parent's selected checkpoint is the 100 % one")
add("G_R2_e150_sel_s0", 8, "ext", "G", "R2", 0, 150, "auto", 2, gm="auto", parent="@GSEL0", note="extension rule on the chosen seed-0 candidate")

if __name__ == "__main__":
    out = os.path.join(EC.EAAI2, "protocol", "RUN_MATRIX_v2.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS); w.writeheader()
        w.writerow({c: "" for c in COLS} | dict(run_id="# DRAFT - not frozen, pending user approval (generated by code/eaai2_runmatrix_L.py; '#' rows are ignored by the launcher)"))
        w.writerows(rows)
    print(out, len(rows), "rows;", sum(r["batch"] == 1 for r in rows), "batch 1")
