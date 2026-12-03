"""split15 Part B: the diag13 controlled-load evaluation (code/diag13_eval_L.py logic, unchanged loads / truth / metrics)
for one linear load model at the selected checkpoint of a run directory. Inference only, CPU. DEVELOPMENT SET, EXPLORATORY.

  python code/split15_diag13_L.py --run <run_dir> --kind {L,local,global,split,2branch} --tag TAG [--out_dir pilot_L/split15/diag13]

kind L       : models_loadlin_L.GNNLoadLin (as eaai_evalcore_L's 'L')
kind local / global : abl14_models_L.GNNLoadLinAbl(ablate=kind)
kind split / 2branch : split15_models_L.GNNLoadLinSplit(mode=kind)
Checkpoint: <run>/validation.json 'selected' (SHA-256 verified). Unit responses H_hat on the loadable nodes
(eaai_evalcore_L.Predictor.unit_responses), q(a) = a @ H_hat for all rows of diag13_common_L.load_set (alpha rows and
signed f_a rows); direct-forward linearity check on 3 alpha rows of every 10th structure. Truth a @ H_FE
(pilot_L/diag10/feH_edit.pkl), metrics diag13_common_L.metrics. Output <out_dir>/rows/<TAG>.pkl (same layout as
pilot_L/diag13/rows/*.pkl, so diag13_table-style statistics apply).
"""
import argparse, json, os, pickle, sys, time
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True); ap.add_argument("--kind", required=True, choices=("L", "local", "global", "split", "2branch"))
ap.add_argument("--tag", required=True); ap.add_argument("--out_dir", default="pilot_L/split15/diag13")
ap.add_argument("--threads", type=int, default=3); ap.add_argument("--n_max", type=int, default=None)
A = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import diag13_common_L as M  # noqa: E402
import eaai_evalcore_L as E  # noqa: E402
C = M.C
run = A.run if os.path.isabs(A.run) else f"{M.Y2R}/{A.run}"
out_dir = A.out_dir if os.path.isabs(A.out_dir) else f"{M.Y2R}/{A.out_dir}"


def builder(sd, o):
    if A.kind == "L":
        import models_loadlin_L as LL; return LL.GNNLoadLin(d=256)
    if A.kind in ("local", "global"):
        import abl14_models_L as AB; return AB.GNNLoadLinAbl(d=256, ablate=A.kind)
    import split15_models_L as SP; return SP.GNNLoadLinSplit(d=256, mode=A.kind)


E.register_model("X", builder, "super")
val = json.load(open(f"{run}/validation.json")); ckpt = val["selected"]["ckpt"]
ckpt = ckpt if os.path.isabs(ckpt) else f"{M.Y2R}/{ckpt}"
assert E.sha256_file(ckpt) == val["selected"]["sha256"]
E.torch.set_num_threads(A.threads)
P = E.Predictor("X", ckpt, route="super")
os.makedirs(f"{out_dir}/rows", exist_ok=True)
out = dict(tag=A.tag, kind=A.kind, run=A.run, ckpt=ckpt, sha256=val["selected"]["sha256"], selected=val["selected"], data={}, lin_check=[])
t0 = time.time()
for ts, gi, G, b, be, ld, H in M.iter_structs(n_max=A.n_max):
    mir = M.Mirror(b, ld)
    if not mir.valid:
        continue
    F = 0.4 * len(ld) * G["P_ref"]; rows, Am = M.load_set(mir, F)
    al = np.array([r["comp"] == "alpha" for r in rows])
    Qt = Am @ H; aref = M.ref_load(mir, F); U_ref = float(M.D11.util_w(be)(aref @ H).max())
    tN, qb = P.unit_responses(be, ld); Hh = C.flat(tN.numpy(), qb.numpy())
    Qp = Am @ Hh
    if gi % 10 == 0:
        ks = np.flatnonzero(al)[[4, 37, 92]]; Fz = np.zeros((3, be.pos.shape[0])); Fz[:, ld] = -Am[ks]
        tD, bD = P.forward(be, Fz); Qd = C.flat(tD.numpy(), bD.numpy())
        out["lin_check"].append(float(np.abs(Qd - Qp[ks]).max() / np.abs(Qp[ks]).max()))
    m = M.metrics(be, Qp, Qt, U_ref)
    out["data"].setdefault(ts, []).append(dict(gi=gi, U_ref=U_ref, F_tot=F, **{k: v.astype(np.float64) for k, v in m.items()}))
    if "rows" not in out: out["rows"] = rows
    if gi == 99: print(A.tag, ts, f"{time.time() - t0:.0f}s", flush=True)
out["wall_s"] = time.time() - t0
pickle.dump(out, open(f"{out_dir}/rows/{A.tag}.pkl", "wb"))
print("done", A.tag, f"{out['wall_s']:.0f}s", "lin_check max", max(out["lin_check"]) if out["lin_check"] else None, flush=True)
