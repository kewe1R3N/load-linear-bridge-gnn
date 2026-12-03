"""arch19: effect of LUMPED vs DISTRIBUTED steel self-weight (20 pilot structures: first 10 homog + first 10 het).
OpenSees linear model, every beam split into 2 elements (so section forces at both ends AND mid-span are element end forces).
  (a) lumped  : beam and truss self-weight as nodal loads at the member ends (dataset / generator convention)
  (b) distrib.: beam self-weight as eleLoad -beamUniform in local components (global -z projected) on both half-elements;
                truss (hanger, diagonal) self-weight lumped in both (a truss element cannot carry a span load)
  deck dead load at the tie nodes in both. Weight per length = 78.5 kN/m3 x A x (1 + kappa) as the generator.
Utilisation = real_force_L.util form (u_code) evaluated at sections i, mid, j of every original beam (max over sections):
  (a) uses ends only (= what the labels contain), (b) ends + mid.
ULS: 1.35 dead + 1.35 LM1 (4 arrangements), dead part from (a) or (b). Reported per member type and per structure.
-> pilot_L/arch19/sw/<tag>.pkl ; usage: arch19_sw_L.py [nproc=5]
"""
import json, os, pickle, sys
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arch19_check_L as K, arch19_fe_L as F, arch19_gen_L as A
import diag10_common_L as C
import openseespy.opensees as ops

OUTD = f"{K.Y2R}/pilot_L/arch19/sw"


def solve(fe, cases_fz, eleload=None):
    """cases_fz: list of (N0,) nodal vertical loads; eleload: (nel, 3) local uniform loads (wy, wz, wx) for the LAST case.
    Returns per case: local end forces (nel, 12), truss N."""
    out = []
    for c, fz in enumerate(cases_fz):
        ops.wipe(); ops.model("basic", "-ndm", 3, "-ndf", 6)
        for k, p in enumerate(fe.P): ops.node(k + 1, *map(float, p))
        for k in range(fe.N):
            if fe.bc[k].any(): ops.fix(k + 1, *[int(x) for x in fe.bc[k]])
        for e in range(len(fe.L)):
            v = F.frame(fe.P[fe.bi[e]], fe.P[fe.bj[e]])[2]; ops.geomTransf("Linear", e + 1, *map(float, v))
            ops.element("elasticBeamColumn", e + 1, int(fe.bi[e]) + 1, int(fe.bj[e]) + 1, float(fe.A[e]), float(fe.E[e]), float(fe.G[e]),
                        float(fe.J[e]), float(fe.Iy[e]), float(fe.Iz[e]), e + 1)
        nb = len(fe.L); ops.uniaxialMaterial("Elastic", 1, float(fe.tE[0]))
        for t in range(len(fe.tA)): ops.element("Truss", nb + t + 1, int(fe.ti[t]) + 1, int(fe.tj[t]) + 1, float(fe.tA[t]), 1)
        ops.timeSeries("Linear", 1); ops.pattern("Plain", 1, 1)
        for n in np.flatnonzero(fz != 0): ops.load(int(n) + 1, 0.0, 0.0, float(fz[n]), 0.0, 0.0, 0.0)
        if eleload is not None and c == len(cases_fz) - 1:
            for e in range(nb): ops.eleLoad("-ele", e + 1, "-type", "-beamUniform", *map(float, eleload[e]))
        ops.system("BandGeneral"); ops.numberer("RCM"); ops.constraints("Plain"); ops.integrator("LoadControl", 1.0)
        ops.algorithm("Linear"); ops.analysis("Static"); assert ops.analyze(1) == 0
        fl = np.array([ops.eleResponse(e + 1, "localForce") for e in range(nb)]).reshape(nb, 12)
        Nt = np.array([ops.eleResponse(nb + t + 1, "axialForce")[0] for t in range(len(fe.tA))])
        out.append((fl, Nt))
    ops.wipe(); return out


def sec_util(fe, fl, Nt, Aa, Iy, Iz, tA):
    """Utilisation per original beam at sections i, mid, j (n_sub 2) -> (nb0, 3), trusses (nt,)."""
    q = np.abs(fl); nb0 = fe.nb0; e1 = np.arange(nb0) * 2; e2 = e1 + 1
    Sy, Sz = Iy / (0.5 * np.sqrt(12 * Iy / Aa)), Iz / (0.5 * np.sqrt(12 * Iz / Aa))
    def u(row, side):   # side 0: node i of the element, 1: node j
        o = 6 * side; return row[:, o] / (F.FY * Aa) + row[:, o + 4] / (F.FY * Sy) + row[:, o + 5] / (F.FY * Sz)
    return np.stack([u(q[e1], 0), u(q[e1], 1), u(q[e2], 1)], 1), np.abs(Nt) / (F.FY * tA)


def run(job):
    variant, k = job; tag = f"{variant}_{k}"; out = f"{OUTD}/{tag}.pkl"
    if os.path.exists(out): return tag
    f = K.files(variant)[k]; z = np.load(f); meta = json.loads(str(z["arch2_meta"])); b = C.load(f)
    fe = K.fe_of(b, 2); p, top = A._geometry(meta["seed"]); ldd = A.design_loads(p, top)
    Aa, Iy, Iz, tA = (getattr(b, x).numpy() for x in ("beam_A", "beam_Iy", "beam_Iz", "member_A"))
    S = dict(A=Aa); sw = A.self_weight(top, S, tA)                 # lumped beam + truss self-weight (generator convention)
    sw_truss = np.zeros(fe.n0); P = top["P"]
    for q_, (i, j) in enumerate(top["trusses"]):
        w = F.RHO_STEEL * tA[q_] * 1.10 * np.linalg.norm(P[j] - P[i]); sw_truss[i] -= w / 2; sw_truss[j] -= w / 2
    Gd = ldd["G_deck"]
    wpl = F.RHO_STEEL * fe.A * (1 + A.KAPPA)                       # N/m per element (sub-elements carry parent A)
    loc = np.einsum("eij,j->ei", fe.R, np.array([0.0, 0.0, -1.0])) * wpl[:, None]   # local (x, y, z) components
    eleload = np.stack([loc[:, 1], loc[:, 2], loc[:, 0]], 1)        # OpenSees order Wy, Wz, Wx
    cases = [Gd + sw] + [q for q in ldd["Q"]] + [Gd + sw_truss]
    R = solve(fe, cases, eleload)
    ua_dead = sec_util(fe, *R[0], Aa, Iy, Iz, tA); ub_dead = sec_util(fe, *R[-1], Aa, Iy, Iz, tA)
    res = dict(tag=tag, roles=np.array(top["broles"]), troles=np.array(top["troles"]), arr={})
    for c in range(4):
        fa = A.GAMMA * (R[0][0] + R[1 + c][0]); na = A.GAMMA * (R[0][1] + R[1 + c][1])
        fb = A.GAMMA * (R[-1][0] + R[1 + c][0]); nb_ = A.GAMMA * (R[-1][1] + R[1 + c][1])
        res["arr"][c] = dict(a=sec_util(fe, fa, na, Aa, Iy, Iz, tA), b=sec_util(fe, fb, nb_, Aa, Iy, Iz, tA))
    res["dead_a"] = ua_dead; res["dead_b"] = ub_dead
    os.makedirs(OUTD, exist_ok=True); pickle.dump(res, open(out + ".tmp", "wb")); os.replace(out + ".tmp", out)
    ga = max(np.r_[res["arr"][c]["a"][0][:, [0, 2]].max(), res["arr"][c]["a"][1].max()] .max() for c in range(4))
    gb = max(np.r_[res["arr"][c]["b"][0].max(), res["arr"][c]["b"][1].max()].max() for c in range(4))
    print(tag, f"gov a {ga:.3f} b {gb:.3f}", flush=True)
    return tag


if __name__ == "__main__":
    C.set_threads(1); npr = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    jobs = [(v, k) for v in ("homog", "het") for k in range(10)]
    with Pool(npr) as P:
        for _ in P.imap_unordered(run, jobs): pass
