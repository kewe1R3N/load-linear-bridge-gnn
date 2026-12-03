"""stab18 M3 (DEVELOPMENT SET, EXPLORATORY): geometrically nonlinear (corotational) path with tangent-stability monitoring on
the 40 nl17 arches, to check the linearised buckling (M1) against full nonlinear behaviour. -> pilot_L/stab18/nl/<ts>_<gi>.pkl

Model: stab18 mesh (beams split into n_sub = 4, supports variant B), OpenSees elasticBeamColumn + Corotational, corotTruss.
Patterns (stab18_run_L): a, b1, b2, the dataset case with the smallest M1 lambda_cr ('ds_minlam') and the dataset case with
the largest linear utilisation ('ds_maxu'); pattern a also with n_sub = 1 (= nl17 mesh). Pseudo time = load factor lambda
(load = lambda x pattern). Steps of lambda_LBA / 50 up to 1.6 lambda_LBA, halving to 1/64 on Newton failure; after each
converged step a Cholesky test of the symmetric part of the tangent (free dofs). Result: lambda_NL = midpoint of the first
step that ends non-positive-definite ('bif'), or the last converged lambda if Newton fails first ('fail'), or > 1.6 lambda_LBA.
usage: stab18_nl_L.py [nproc]
"""
import os, pickle, sys, time
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stab18_common_L as S
ops = S.ops
OUTD = f"{S.OUT}/nl"


def nl17_list():
    import glob
    return sorted(os.path.basename(p)[:-4] for p in glob.glob(f"{S.Y2R}/pilot_L/nl17/raw/*.pkl"))


def path(m, F, lam_lba, nstep=50, tmax=1.6, tol_rel=1e-8):
    o = S.OSMesh(m, True); Ke = S.assemble(m); fr = m.free
    u1 = spla_norm(Ke, fr, F); ops.test("NormDispIncr", tol_rel * u1 * lam_lba, 60)
    ops.timeSeries("Linear", 1); ops.pattern("Plain", 1, 1)
    for k in range(m.N):
        f = F[6 * k:6 * k + 6]
        if np.any(f != 0): ops.load(k + 1, *map(float, f))
    dt0 = lam_lba / nstep; dt = dt0; t = 0.0; idx = np.flatnonzero(o.eq >= 0); last_pd = 0.0; log = []
    while t < tmax * lam_lba:
        ops.integrator("LoadControl", float(dt))
        if ops.analyze(1) != 0:
            dt /= 2
            if dt < dt0 / 64: return dict(lam=t, kind="fail", log=log)
            continue
        t = ops.getTime(); Kk = o.tangent(); Kf = Kk[np.ix_(fr, fr)]; Kf = 0.5 * (Kf + Kf.T)
        try:
            np.linalg.cholesky(Kf); pd = True
        except np.linalg.LinAlgError:
            ev = np.linalg.eigvalsh(Kf); pd = ev[0] > -1e-11 * ev[-1]
        log.append((t, pd))
        if not pd:
            return dict(lam=0.5 * (last_pd + t), kind="bif", log=log)
        last_pd = t
        if dt < dt0: dt = min(dt0, dt * 2)
    return dict(lam=t, kind="none", log=log)


def spla_norm(Ke, fr, F):
    import scipy.sparse.linalg as spla
    return float(np.linalg.norm(spla.spsolve(Ke[fr][:, fr].tocsc(), F[fr])))


def run(tag):
    out = f"{OUTD}/{tag}.pkl"
    if os.path.exists(out): return tag
    ts, gi = tag.rsplit("_", 1); gi = int(gi); t0 = time.time()
    R4 = pickle.load(open(f"{S.OUT}/raw/{tag}_n4.pkl", "rb")); R1 = pickle.load(open(f"{S.OUT}/raw/{tag}_n1.pkl", "rb"))
    G = S.dev_structs(ts)[gi]; b, be, ld = S.struct_of(G); beB = S.lateral_fix(be)
    c = R4["cases"]; St = G["states"]["edit"]; Fall = np.vstack([St["Fz"], b.load_vec.numpy()[:, 2][None]]); A = -Fall[:, ld]
    kmin, kmax = int(np.argmin(c["lam_M1"])), int(np.argmax(c["u_lin"]))
    jobs = [(p, R4["pat"][p]["a"], R4["pat"][p]["M1_B"][0], R4["pat"][p]["u_lin"], 4) for p in ("a", "b1", "b2")]
    jobs += [("ds_minlam", A[kmin], c["lam_M1"][kmin], c["u_lin"][kmin], 4), ("ds_maxu", A[kmax], c["lam_M1"][kmax], c["u_lin"][kmax], 4)]
    jobs += [("a_n1", R1["pat"]["a"]["a"], R1["pat"]["a"]["M1_B"][0], R1["pat"]["a"]["u_lin"], 1)]
    res = dict(ts=ts, gi=gi, kmin=kmin, kmax=kmax, kind_min=c["kinds"][kmin], kind_max=c["kinds"][kmax], r={})
    for name, a, lam_lba, ul, nsub in jobs:
        m = S.Mesh(beB, nsub); F = S.load_vecs(m, ld, a)[0]; t = time.time()
        r = path(m, F, lam_lba); r.update(lam_lba=float(lam_lba), u_lin=float(ul), ratio=float(r["lam"] / lam_lba), time=time.time() - t)
        res["r"][name] = r
        print(tag, name, r["kind"], f"NL/LBA {r['ratio']:.3f} u_NL {r['lam'] * ul:.3f} u_LBA {lam_lba * ul:.3f} {r['time']:.0f}s", flush=True)
    os.makedirs(OUTD, exist_ok=True); pickle.dump(res, open(out + ".tmp", "wb")); os.replace(out + ".tmp", out)
    return tag


if __name__ == "__main__":
    S.C.set_threads(1)
    npr = int(sys.argv[1]) if len(sys.argv) > 1 else 5; tags = nl17_list()
    if len(sys.argv) > 2: tags = tags[:int(sys.argv[2])]
    if npr <= 1:
        for t in tags: run(t)
    else:
        with Pool(npr) as P:
            for _ in P.imap_unordered(run, tags): pass
