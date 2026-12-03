"""diag13 step 1: mirror map R per dev test structure (geometry only), structure symmetry (base and edit state),
load-set sanity, and FE verification of the exact-superposition truth against direct FE solves and stored labels.
Output: pilot_L/diag13/geom.json, pilot_L/diag13/geom.csv.  Development set, exploratory."""
import json, os, sys, time, types
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import diag13_common_L as M
C = M.C
C.set_threads(3)
os.makedirs(M.OUT, exist_ok=True)
t0 = time.time(); rows = []; fe_chk = []; lab_chk = []
for ts, gi, G, b, be, ld, H in M.iter_structs():
    mir = M.Mirror(b, ld)
    sb, rb = mir.struct_symmetric(b); se, re_ = mir.struct_symmetric(be)
    sbx, rbx = mir.struct_symmetric(b, ignore_ux=True); sex, rex = mir.struct_symmetric(be, ignore_ux=True)
    sbb, rbb = mir.struct_symmetric(b, ignore_ux=True, beams_only=True); seb, reb = mir.struct_symmetric(be, ignore_ux=True, beams_only=True)
    r = dict(ts=ts, set=ts.split("_")[0], fam=ts.split("_")[1], gi=gi, n_ld=len(ld), n_lines=len(mir.dk.lines),
             n_left=int(mir.left.sum()), n_right=int(mir.right.sum()), n_centre=int(mir.centre.sum()),
             R_valid=mir.valid, R_reason=mir.reason, R_dmax_rel=mir.R_dmax, R_second_rel=mir.R_second_min,
             sym_base=sb, sym_base_reason=rb, sym_edit=se, sym_edit_reason=re_,
             symx_base=sbx, symx_base_reason=rbx, symx_edit=sex, symx_edit_reason=rex,
             symb_base=sbb, symb_base_reason=rbb, symb_edit=seb, symb_edit_reason=reb, span=mir.dk.span, h=mir.dk.h)
    if mir.valid:
        F = 0.4 * len(ld) * G["P_ref"]; R_, A = M.load_set(mir, F)
        al = np.array([x["comp"] == "alpha" for x in R_])
        r.update(min_load=float(A[al].min() / F), tot_err=float(np.abs(A[al].sum(1) / F - 1).max()),
                 fa_sum=float(np.abs(A[~al].sum(1)).max() / F))
        # FE check: direct FE solve (real_force_L.fe on the edited structure) vs a @ H for 3 vectors, every 10th structure
        if gi % 10 == 0:
            for k in (np.flatnonzero(al)[[4, 37, 92]]):
                c = types.SimpleNamespace(**vars(be)); fz = np.zeros(be.pos.shape[0]); fz[ld] = -A[k]
                c.load_vec = C.torch.tensor(C.LC.to_load_vec(fz)); tF, qF = C.fe(c)
                Qd = C.flat(tF[None].numpy(), qF[None].numpy())[0]; Qs = A[k] @ H
                fe_chk.append(float(np.abs(Qd - Qs).max() / np.abs(Qd).max()))
            Y = C.labels(G, be, "edit"); a, _ = C.case_matrix(G, be, "edit", ld)
            lab_chk.append(float((np.abs(a @ H - Y).max(1) / np.abs(Y).max(1)).max()))
    rows.append(r)
    if gi == 99: print(ts, f"{time.time() - t0:.0f}s", flush=True)

import csv
with open(f"{M.OUT}/geom.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) + [k for k in ("min_load", "tot_err", "fa_sum") if k not in rows[0]])
    w.writeheader(); [w.writerow(r) for r in rows]
summ = {}
for ts in M.TESTSETS:
    R = [r for r in rows if r["ts"] == ts]; V = [r for r in R if r["R_valid"]]
    summ[ts] = dict(n=len(R), R_valid=len(V), invalid_reasons=sorted({r["R_reason"] for r in R if not r["R_valid"]}),
                    R_dmax_rel_max=max(r["R_dmax_rel"] for r in R), R_second_rel_min=min(r["R_second_rel"] for r in R),
                    sym_base=sum(r["sym_base"] for r in R), sym_edit=sum(r["sym_edit"] for r in R),
                    sym_base_reasons={k: sum(r["sym_base_reason"] == k for r in R) for k in sorted({r["sym_base_reason"] for r in R})},
                    sym_edit_reasons={k: sum(r["sym_edit_reason"] == k for r in R) for k in sorted({r["sym_edit_reason"] for r in R})},
                    symx_base=sum(r["symx_base"] for r in R), symx_edit=sum(r["symx_edit"] for r in R),
                    symx_base_reasons={k: sum(r["symx_base_reason"] == k for r in R) for k in sorted({r["symx_base_reason"] for r in R})},
                    symx_edit_reasons={k: sum(r["symx_edit_reason"] == k for r in R) for k in sorted({r["symx_edit_reason"] for r in R})},
                    symb_base=sum(r["symb_base"] for r in R), symb_edit=sum(r["symb_edit"] for r in R),
                    symb_base_reasons={k: sum(r["symb_base_reason"] == k for r in R) for k in sorted({r["symb_base_reason"] for r in R})},
                    symb_edit_reasons={k: sum(r["symb_edit_reason"] == k for r in R) for k in sorted({r["symb_edit_reason"] for r in R})},
                    n_lines={k: sum(r["n_lines"] == k for r in R) for k in sorted({r["n_lines"] for r in R})},
                    n_centre_gt0=sum(r["n_centre"] > 0 for r in R),
                    min_load=min(r.get("min_load", 0) for r in V), tot_err_max=max(r.get("tot_err", 0) for r in V))
summ["fe_direct_vs_superposition"] = dict(n=len(fe_chk), max_rel=max(fe_chk), median_rel=float(np.median(fe_chk)))
summ["superposition_vs_stored_labels"] = dict(n_structures=len(lab_chk), max_rel=max(lab_chk), note="51 cases each (50 stored float32 labels + fe of stored pattern)")
summ["tol"] = f"TOL_R = {M.TOL_REL} x span"; summ["wall_s"] = time.time() - t0
json.dump(summ, open(f"{M.OUT}/geom.json", "w"), indent=1); print(json.dumps(summ, indent=1))
