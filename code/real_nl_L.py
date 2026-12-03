"""Geometric nonlinearity on the REAL families: OpenSees model of a stored structure (elasticBeamColumn + truss),
Linear or Corotational (corotTruss), load factor lam. Preparation / check script, NOT paper evidence.
  check 1: linear OpenSees (lam = 1) vs stored FE labels
  check 2: size of the geometric nonlinearity vs load factor: error of 'lam x linear result' against the corotational result,
           in utilisation normalised by max u_NL (governing members: u_NL >= 0.5 max); lam_1 = load factor that brings the
           linear max utilisation to 1.
usage: real_nl_L.py out.json [NT]"""
import glob, json, os, sys, types
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import models_L as L
import openseespy.opensees as ops
FY = 355e6; FAMS = ("vierendeel", "arch", "girder")
KEYS = ("beam_A", "beam_E", "beam_G", "beam_Iy", "beam_Iz", "beam_J", "member_A", "member_E", "load_vec", "bc_mask_dof")


def load(f):
    z = np.load(f); t = lambda k: torch.tensor(z[k].astype(np.float64))
    b = types.SimpleNamespace(pos=t("pos"), beam_index=torch.tensor(z["beam_index"]).long(), member_index=torch.tensor(z["member_index"]).long(), **{k: t(k) for k in KEYS})
    b.tN = t("member_N").reshape(-1); b.qb = t("beam_basic").reshape(-1, 6)
    return b


def util(b, tN, qb):
    A, Iy, Iz = b.beam_A, b.beam_Iy, b.beam_Iz
    Sy, Sz = Iy / (0.5 * torch.sqrt(12 * Iy / A)), Iz / (0.5 * torch.sqrt(12 * Iz / A)); q = qb.abs()
    ub = q[:, 0] / (FY * A) + torch.maximum(q[:, 2] / (FY * Sy) + q[:, 4] / (FY * Sz), q[:, 3] / (FY * Sy) + q[:, 5] / (FY * Sz))
    return torch.cat([ub, tN.abs() / (FY * b.member_A)])


def fe(b, nonlinear, lam=1.0, steps=10, pos=None):
    """Returns (tN, qb, u (n, 6)) or None if not converged. pos: override node coordinates (for updated-geometry linear solves)."""
    P = (b.pos if pos is None else pos).numpy(); bi, mi = b.beam_index.numpy(), b.member_index.numpy(); nb, nt = bi.shape[1], mi.shape[1]
    vxz = L.default_vecxz(torch.tensor(P[bi[1]] - P[bi[0]])).numpy()
    ops.wipe(); ops.model("basic", "-ndm", 3, "-ndf", 6)
    for k, p in enumerate(P): ops.node(k + 1, *map(float, p))
    for k, f in enumerate(b.bc_mask_dof.numpy()):
        if f.any(): ops.fix(k + 1, *[int(x > 0.5) for x in f])
    for e in range(nb):
        ops.geomTransf("Corotational" if nonlinear else "Linear", e + 1, *map(float, vxz[e]))
        ops.element("elasticBeamColumn", e + 1, int(bi[0, e]) + 1, int(bi[1, e]) + 1, float(b.beam_A[e]), float(b.beam_E[e]),
                    float(b.beam_G[e]), float(b.beam_J[e]), float(b.beam_Iy[e]), float(b.beam_Iz[e]), e + 1)
    for t in range(nt):
        ops.uniaxialMaterial("Elastic", t + 1, float(b.member_E[t]))
        ops.element("corotTruss" if nonlinear else "truss", nb + t + 1, int(mi[0, t]) + 1, int(mi[1, t]) + 1, float(b.member_A[t]), t + 1)
    ops.timeSeries("Linear", 1); ops.pattern("Plain", 1, 1)
    for k, f in enumerate(b.load_vec.numpy()):
        if np.abs(f).sum() > 0: ops.load(k + 1, float(lam * f[0]), float(lam * f[1]), float(lam * f[2]), 0.0, 0.0, 0.0)
    ops.system("UmfPack"); ops.numberer("RCM"); ops.constraints("Plain")
    if nonlinear:
        ops.test("NormDispIncr", 1e-8, 50); ops.algorithm("Newton"); ops.integrator("LoadControl", 1.0 / steps); ops.analysis("Static")
        if ops.analyze(steps) != 0: return None
    else:
        ops.integrator("LoadControl", 1.0); ops.algorithm("Linear"); ops.analysis("Static")
        if ops.analyze(1) != 0: return None
    fl = torch.tensor(np.array([ops.eleResponse(e + 1, "localForce") for e in range(nb)])).reshape(nb, 12)
    tN = torch.tensor(np.array([ops.eleResponse(nb + t + 1, "axialForce") for t in range(nt)], dtype=float)).reshape(-1)
    u = np.array([ops.nodeDisp(k + 1) for k in range(P.shape[0])])
    return tN, L.basic_from_local_torch(fl), u


if __name__ == "__main__":
    out_json = sys.argv[1]; NT = int(sys.argv[2]) if len(sys.argv) > 2 else 20; res = {}
    for ts in ("", "_het"):
      for fam in FAMS:
        R = []
        for f in sorted(glob.glob(f"/home/kewei/FEA/sprint_x_{fam}{ts}/truss_test_audit/*.npz"))[:NT]:
            b = load(f); lin = fe(b, False)
            sc = max(float(b.qb.abs().max()), float(b.tN.abs().max()) if len(b.tN) else 0)
            r = dict(lab_err=max(float((lin[1] - b.qb).abs().max()), float((lin[0] - b.tN).abs().max()) if len(b.tN) else 0) / sc)
            uL = util(b, lin[0], lin[1]); r["umax_lin"] = float(uL.max()); r["defl_over_span"] = float(np.abs(lin[2][:, :3]).max() / float((b.pos.max(0).values - b.pos.min(0).values).max()))
            for tag, lam in (("u1", 1.0 / r["umax_lin"]), ("u2", 2.0 / r["umax_lin"]), ("u4", 4.0 / r["umax_lin"])):
                nl = fe(b, True, lam)
                if nl is None: r[tag] = None; continue
                uN = util(b, nl[0], nl[1]); d = (lam * uL - uN).abs() / uN.max(); gov = uN >= 0.5 * uN.max()
                r[tag] = dict(gov=float(d[gov].max()), p90=float(d.quantile(0.9)), amp=float(uN.max() / (lam * uL.max())))
            R.append(r)
        name = ("homog " if ts == "" else "het ") + fam; g = lambda k: np.array([r[k] for r in R])
        s = dict(n=len(R), label_err_max=float(g("lab_err").max()), umax_lin_median=float(np.median(g("umax_lin"))), defl_over_span_median=float(np.median(g("defl_over_span"))))
        for tag in ("u1", "u2", "u4"):
            ok = [r[tag] for r in R if r[tag] is not None]; s[tag] = dict(converged=len(ok))
            if ok: s[tag].update(gov_median=float(np.median([x["gov"] for x in ok])), gov_p90=float(np.quantile([x["gov"] for x in ok], .9)),
                                 amp_median=float(np.median([x["amp"] for x in ok])), amp_p90=float(np.quantile([x["amp"] for x in ok], .9)))
        res[name] = s; print(name, json.dumps(s, default=lambda v: round(v, 4)), flush=True)
    json.dump(res, open(out_json, "w"), indent=1)
