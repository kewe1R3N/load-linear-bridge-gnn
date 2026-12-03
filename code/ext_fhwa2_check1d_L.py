"""External check, step 2a: section properties vs the source tables and the 1D line-girder reaction check (section 9.2.1.4). New file."""
from __future__ import annotations
import json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ext_fhwa2_common_L as C                                              # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "eaai_v2", "external", "fhwa_ex2")


def line_girder(dx_ft=0.25):
    xs = np.unique(np.r_[np.arange(0.0, C.L_FT + 1e-9, dx_ft), C.CHANGES_FT, C.PIERS_FT])
    P = np.c_[xs * C.FT, np.zeros(len(xs)), np.zeros(len(xs))]
    beams = []
    for i in range(len(xs) - 1):
        s = C.isec(C.section_at(0.5 * (xs[i] + xs[i + 1])))
        beams.append((i, i + 1, s["A"], C.E_S, C.G_S, s["J"], s["Iy"], s["Iz"]))
    bc = np.zeros((len(xs), 6)); bc[:, 1] = 1; bc[:, 3] = 1; bc[:, 5] = 1          # plane problem: uy, rx, rz fixed
    pid = [int(np.argmin(abs(xs - p))) for p in C.PIERS_FT]
    for k, p in enumerate(pid): bc[p, 2] = 1
    bc[pid[2], 0] = 1                                                            # longitudinal restraint at pier 2
    return xs, C.make_fe(P, beams, bc), pid


def udl(xs, w_n_per_m):
    """Lumped nodal loads of a uniform load (N/m) on stations xs (ft)."""
    x = xs * C.FT; trib = np.zeros(len(x)); d = np.diff(x); trib[:-1] += d / 2; trib[1:] += d / 2
    return -w_n_per_m * trib


def main():
    res = {"sections": {}}
    for n in "ABC":
        s = C.isec(n); a28, i28 = C.TABLE28[n]; t36 = C.TABLE36_FT[n]
        res["sections"][n] = dict(A_in2=s["A_in2"], A_table28=a28, I_in4=s["Iy_in4"], I_table28=i28,
                                  Iyy_ft4=s["Iy"] / C.FT ** 4, Iyy_table36=t36[1], Izz_ft4=s["Iz"] / C.FT ** 4, Izz_table36=t36[2],
                                  J_ft4=s["J"] / C.FT ** 4, J_table36=t36[3])
        print(n, {k: round(v, 5) for k, v in res["sections"][n].items()})
    xs, fe, pid = line_girder()
    w = 1.31 * C.KIP / C.FT
    fz = udl(xs, w); Fext = np.zeros((1, fe.nd)); Fext[0, 2::6] = fz
    U = fe.solve(Fext); R = C.reactions(fe, U, Fext)[0, 2::6][pid] / C.KIP
    fl, _ = fe.forces(U); My = fl[0, :, 4] / (C.KIP * C.FT)                       # local My at end i of each element
    res["reactions_k"] = R.tolist(); res["reactions_source_k"] = list(C.REACT_1D_DECK_INT)
    res["reaction_rel_err"] = (R / np.array(C.REACT_1D_DECK_INT) - 1).tolist()
    res["sum_k"] = float(R.sum()); res["applied_k"] = 1.31 * C.L_FT
    xm = xs[:-1]
    res["deck_M_kft"] = dict(pier1=float(My[np.argmin(abs(xm - 160))]), max_span1=float(My[xm < 160].max()), min_span1=float(My[xm < 160].min()),
                             max_span2=float(My[(xm > 160) & (xm < 370)].max()), min_all=float(My.min()), max_all=float(My.max()))
    uz = U[0, 2::6]
    res["deck_defl_in"] = dict(span1=float(uz[xs < 160].min() / C.IN), span2=float(uz[(xs > 160) & (xs < 370)].min() / C.IN))
    print(json.dumps({k: v for k, v in res.items() if k != "sections"}, indent=1))
    os.makedirs(OUT, exist_ok=True); json.dump(res, open(os.path.join(OUT, "check1d.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
