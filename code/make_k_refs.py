"""Addendum K (PREREG_Y2R_K, arm GK): per-family stiffness references + per-graph edge->member verification.

  python make_k_refs.py            # writes code/k_refs.json and data_reports/k_edge_verify.json

k_refs.json: per family, the median over ALL beams of ALL 1500 files of X truss_train (/home/kewei/FEA/sprint_x_<f>_het)
of EA/L, 12EIy/L^3, 12EIz/L^3, GJ/L, EIy/L, EIz/L (L = node distance from pos, as in models_y2r.member_stiffness).
Truss EA/L is divided by the same EA/L reference (keeps the truss/beam axial stiffness ratio). Computed once, before
any GK run (IMPLEMENTATION_NOTES_K E2).
Verification (every file of H and X truss_train / test_audit / test_final, and every eval test npz):
  edge_index == both directions of member_index U beam_index as a multiset, no duplicate node pair, no node pair shared
  by a truss and a beam; beam_L equals the node distance.
"""
from __future__ import annotations
import glob, json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
Y2R = HERE.parent
FAMS = ["vierendeel", "arch", "girder"]
QNAMES = ["EA/L", "12EIy/L^3", "12EIz/L^3", "GJ/L", "EIy/L", "EIz/L"]


def beam_q(z):
    pos = z["pos"].astype(np.float64); bi = z["beam_index"]
    L = np.linalg.norm(pos[bi[1]] - pos[bi[0]], axis=1)
    E, G = z["beam_E"].astype(np.float64), z["beam_G"].astype(np.float64)
    A, Iy, Iz, J = (z[k].astype(np.float64) for k in ("beam_A", "beam_Iy", "beam_Iz", "beam_J"))
    return np.stack([E * A / L, 12 * E * Iy / L ** 3, 12 * E * Iz / L ** 3, G * J / L, E * Iy / L, E * Iz / L], 1), L


def verify(z):
    ei = z["edge_index"]; mi = z["member_index"]; bi = z["beam_index"]
    mem = np.concatenate([mi, bi], 1)
    want = np.concatenate([mem, mem[::-1]], 1)
    k_want = np.sort(want[0].astype(np.int64) * 100000 + want[1])
    k_have = np.sort(ei[0].astype(np.int64) * 100000 + ei[1])
    und = np.sort(np.minimum(mem[0], mem[1]).astype(np.int64) * 100000 + np.maximum(mem[0], mem[1]))
    pos = z["pos"].astype(np.float64)
    L = np.linalg.norm(pos[bi[1]] - pos[bi[0]], axis=1)
    return dict(match=bool(k_want.shape == k_have.shape and (k_want == k_have).all()),
                unique_pairs=bool(len(np.unique(und)) == len(und)),
                beamL_maxrel=float(np.abs(z["beam_L"] - L).max() / L.min()) if len(L) else 0.0)


def main():
    refs = {}
    for f in FAMS:
        Q = [beam_q(np.load(p))[0] for p in sorted(glob.glob(f"/home/kewei/FEA/sprint_x_{f}_het/truss_train/*.npz"))]
        assert len(Q) == 1500, len(Q)
        Q = np.concatenate(Q, 0)
        refs[f] = dict(names=QNAMES, median=[float(v) for v in np.median(Q, 0)], n_beams=int(len(Q)), n_files=1500,
                       source=f"/home/kewei/FEA/sprint_x_{f}_het/truss_train")
        print(f, refs[f]["median"])
    json.dump(dict(rule="median over all beams of all 1500 X truss_train files; L = |pos_j - pos_i|", refs=refs),
              open(HERE / "k_refs.json", "w"), indent=1)
    rep = {}
    groups = {f"{d}/{f}/{s}": sorted(glob.glob(f"/home/kewei/FEA/sprint_x_{f}{t}/{s}/*.npz"))
              for f in FAMS for d, t in (("H", ""), ("X", "_het"))
              for s in ("truss_train", "truss_test_audit", "truss_test_final")}
    groups.update({f"eval/{s}/{f}": sorted(glob.glob(str(Y2R / "eval" / "data" / s / f / "*.npz")))
                   for s in ("homog", "het") for f in FAMS})
    ok_all = True
    for g, fs in groups.items():
        r = [verify(np.load(p)) for p in fs]
        rep[g] = dict(n=len(r), match=sum(x["match"] for x in r), unique_pairs=sum(x["unique_pairs"] for x in r),
                      beamL_maxrel=max(x["beamL_maxrel"] for x in r))
        ok_all &= rep[g]["match"] == rep[g]["n"] == rep[g]["unique_pairs"] and rep[g]["n"] > 0
        print(g, rep[g])
    rep["all_ok"] = bool(ok_all)
    (Y2R / "data_reports").mkdir(exist_ok=True)
    json.dump(rep, open(Y2R / "data_reports" / "k_edge_verify.json", "w"), indent=1)
    print("all_ok", ok_all)
    assert ok_all


if __name__ == "__main__":
    main()
