"""arch19 geometric-nonlinearity check at design level on 20 pilot structures (first 10 homog + first 10 het).
OpenSees elasticBeamColumn + Corotational, corotTruss (as nl17 / stab18 M3), beams split into n_sub = 4, stored supports
(mechanism free), Newton, load control 20 steps with halving to 1/64. Load cases (vertical nodal loads):
  uls0..3 : 1.35 (steel self-weight + deck dead load) + 1.35 LM1 arrangement (full/half x both/L-side) = the design cases
  a1, b1_1: stab18 patterns a / b1 on the loadable nodes, scaled to LINEAR max utilisation 1 (no dead load; the old-arch
            'utilisation 1' reference of stab18 / nl17)
Per case: amp = max u_NL / max u_lin (real_force_L.util on original-member end forces), gn = normalised governing error of
the linear utilisation against the nonlinear one, converged flag. -> pilot_L/arch19/nl/<tag>.pkl
usage: arch19_nl_L.py [nproc=5]
"""
import json, os, pickle, sys, time
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arch19_check_L as K
import arch19_fe_L as F
import arch19_gen_L as A
import diag10_common_L as C
import diag11_common_L as D11
import loadcases_L as LC
import openseespy.opensees as ops

OUTD = f"{K.Y2R}/pilot_L/arch19/nl"


def os_model(fe, corot):
    ops.wipe(); ops.model("basic", "-ndm", 3, "-ndf", 6)
    for k, p in enumerate(fe.P): ops.node(k + 1, *map(float, p))
    for k in range(fe.N):
        if fe.bc[k].any(): ops.fix(k + 1, *[int(x) for x in fe.bc[k]])
    for e in range(len(fe.L)):
        v = F.frame(fe.P[fe.bi[e]], fe.P[fe.bj[e]])[2]
        ops.geomTransf("Corotational" if corot else "Linear", e + 1, *map(float, v))
        ops.element("elasticBeamColumn", e + 1, int(fe.bi[e]) + 1, int(fe.bj[e]) + 1, float(fe.A[e]), float(fe.E[e]), float(fe.G[e]),
                    float(fe.J[e]), float(fe.Iy[e]), float(fe.Iz[e]), e + 1)
    nb = len(fe.L)
    for t in range(len(fe.tA)):
        ops.uniaxialMaterial("Elastic", t + 1, float(fe.tE[t]))
        ops.element("corotTruss" if corot else "Truss", nb + t + 1, int(fe.ti[t]) + 1, int(fe.tj[t]) + 1, float(fe.tA[t]), t + 1)
    ops.system("UmfPack"); ops.numberer("RCM"); ops.constraints("Plain")


def nl_solve(fe, fz, uscale, nstep=20):
    os_model(fe, True); ops.timeSeries("Linear", 1); ops.pattern("Plain", 1, 1)
    for n in np.flatnonzero(fz != 0): ops.load(int(n) + 1, 0.0, 0.0, float(fz[n]), 0.0, 0.0, 0.0)
    ops.test("NormDispIncr", 1e-10 * uscale, 50); ops.algorithm("Newton"); ops.analysis("Static")
    dt0 = 1.0 / nstep; dt = dt0; t = 0.0
    while t < 1.0 - 1e-12:
        ops.integrator("LoadControl", float(min(dt, 1.0 - t)))
        if ops.analyze(1) != 0:
            dt /= 2
            if dt < dt0 / 64: return None, t
            continue
        t = ops.getTime(); dt = min(dt0, dt * 1.5)
    nb = len(fe.L)
    fl = np.array([ops.eleResponse(e + 1, "localForce") for e in range(nb)]).reshape(1, nb, 12)
    Nt = np.array([ops.eleResponse(nb + q + 1, "axialForce")[0] for q in range(len(fe.tA))]).reshape(1, -1)
    return (fe.basic_orig(fl)[0], Nt[0]), 1.0


def run(job):
    variant, k = job; tag = f"{variant}_{k}"; out = f"{OUTD}/{tag}.pkl"
    if os.path.exists(out): return tag
    f = K.files(variant)[k]; z = np.load(f); meta = json.loads(str(z["arch2_meta"])); b = C.load(f); t0 = time.time()
    fe = K.fe_of(b, 4); dk = LC.Deck(b.pos.numpy(), b.bc_mask_dof.numpy()); ld = np.flatnonzero(dk.loadable)
    p, top = A._geometry(meta["seed"]); ldd = A.design_loads(p, top); G = z["dead_load_vec"][:, 2].astype(float)
    H = C.fe_unit(b, ld); fu = D11.util_w(b); pats = K.patterns(b.pos.numpy(), ld)
    cases = {f"uls{c}": A.GAMMA * G + A.GAMMA * ldd["Q"][c] for c in range(4)}
    for nm, key in (("a1", "a"), ("b1_1", "b1")):
        v = np.zeros(fe.n0); v[ld] = -pats[key] / fu(pats[key] @ H).max(); cases[nm] = v
    uA, Iy, Iz, tA = b.beam_A.numpy(), b.beam_Iy.numpy(), b.beam_Iz.numpy(), b.member_A.numpy()
    res = dict(tag=tag, seed=meta["seed"], span=meta["params"]["span"], alpha=meta["alpha"], r={})
    for nm, fz in cases.items():
        U = fe.solve(A.zvec(fe, fz)); fl, Nt = fe.forces(U); qb = fe.basic_orig(fl)[0]
        ul = F.util_code(qb[None], Nt, uA, Iy, Iz, tA)[0]
        q, reached = nl_solve(fe, fz, float(np.abs(U).max()))
        r = dict(u_lin_max=float(ul.max()), converged=q is not None, reached=reached)
        if q is not None:
            un = F.util_code(q[0][None], q[1][None], uA, Iy, Iz, tA)[0]
            gov = un >= 0.5 * un.max()
            r.update(u_nl_max=float(un.max()), amp=float(un.max() / ul.max()), gn=float(np.abs(ul - un)[gov].max() / un.max()))
        res["r"][nm] = r
    res["time"] = time.time() - t0
    os.makedirs(OUTD, exist_ok=True); pickle.dump(res, open(out + ".tmp", "wb")); os.replace(out + ".tmp", out)
    print(tag, {k_: (round(v["amp"], 3) if v["converged"] else "fail") for k_, v in res["r"].items()}, f"{res['time']:.0f}s", flush=True)
    return tag


if __name__ == "__main__":
    C.set_threads(1); npr = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    jobs = [(v, k) for v in ("homog", "het") for k in range(10)]
    with Pool(npr) as P:
        for _ in P.imap_unordered(run, jobs): pass
