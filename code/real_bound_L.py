"""Exploration: a posteriori guaranteed error bound (Prager-Synge) for equilibrium-projected surrogate forces. REAL data.
For a statically admissible q and any displacement field u (zero at supports):
    G(q, u) = U*(q) + Pi(u) = 1/2 ||q - q*||_C^2 + 1/2 ||u - u*||_K^2  >= 1/2 ||q - q*||_C^2,
U* = 1/2 q^T C q, Pi = 1/2 u^T K u - p^T u. No FE solve: u is recovered from q with the geometry-only matrix
(B S^2 B^T) u = B S^2 C q, optionally improved by k Jacobi-preconditioned CG steps on K u = p (matrix products only).
Member bound: |a^T dq_e| <= sqrt(2 G a^T Kb_e a) for every linear functional a of the element basic forces; applied to the
utilisation formula (worst sign combination) -> guaranteed du_e bound.
Reports, per model and test set: effectivity sqrt(2G)/||q-q*||_C, true du vs bound at edited / governing members, share of
graphs certified (bound <= 0.05), and rank correlation between the bound and the true error over graphs.
"""
import glob, json, os, sys, types, itertools
import numpy as np, torch, scipy.sparse as sp
HERE = os.path.dirname(os.path.abspath(__file__))
argv = sys.argv; out_json, specs = argv[1], argv[2:]            # specs: label:arm:modelpath
sys.argv = ["x", "--out", "/tmp", "--arm", "F5", "--n_train", "0", "--n_test", "0", "--epochs", "0"]
exec(open(os.path.join(HERE, "real_force_L.py")).read().split("t0 = time.time(); train")[0])
from scipy.stats import spearmanr
NT = int(os.environ.get("NT", 40)); CGS = (0, 5, 20)


def tests_for(ts, fam):
    rng = np.random.default_rng(1); out = []
    for f in sorted(glob.glob(f"/home/kewei/FEA/sprint_x_{fam}{ts}/truss_test_audit/*.npz"))[:NT]:
        b = load(f); e = int(rng.integers(b.beam_index.shape[1])); be = types.SimpleNamespace(**vars(b))
        for k in ("beam_Iy", "beam_Iz", "beam_J"):
            v = getattr(b, k).clone(); v[e] *= 2.0; setattr(be, k, v)
        be.tN, be.qb = fe(be); cache(be); out.append((be, e))
    return out


def functionals(b):
    """Rows a (per member, 8 sign/end combos) with u_e = max_k |a_k^T q_e| -like bound; beams then trusses."""
    A, Iy, Iz = b.beam_A, b.beam_Iy, b.beam_Iz
    Sy, Sz = Iy / (0.5 * torch.sqrt(12 * Iy / A)), Iz / (0.5 * torch.sqrt(12 * Iz / A)); n = A.shape[0]
    rows = []
    for end in (0, 1):
        for s1, s2 in itertools.product((1.0, -1.0), repeat=2):
            a = torch.zeros(n, 6, dtype=torch.float64); a[:, 0] = 1 / (FY * A); a[:, 2 + end] = s1 / (FY * Sy); a[:, 4 + end] = s2 / (FY * Sz); rows.append(a)
    return torch.stack(rows, 1)                                       # (n, 8, 6)


def bound_and_truth(b, q, cg):
    fm = b.fm; Mt = fm["Ct"].shape[0]; fr = BL.free_dofs(b)
    K = BL.assemble(b)[fr][:, fr].tocsr(); p = fm["pf"].numpy()
    v = torch.cat([fm["Ct"] * q[:Mt], torch.einsum("eij,ej->ei", fm["Cb"], q[Mt:].reshape(-1, 6)).reshape(-1)])
    u = (fm["Minv"] @ (fm["Bf"] @ (fm["s2"] * v))).numpy()
    if cg:                                                            # Jacobi-PCG on K u = p from the recovered u
        d = 1.0 / K.diagonal(); r = p - K @ u; z = d * r; s = z.copy(); rz = r @ z
        for _ in range(cg):
            Ks = K @ s; al = rz / (s @ Ks); u = u + al * s; r = r - al * Ks; z = d * r; rz2 = r @ z; s = z + rz2 / rz * s; rz = rz2
    G = float(energy(q, fm)) + 0.5 * u @ (K @ u) - p @ u
    qs = torch.cat([b.tN, b.qb.reshape(-1)]); dq = q - qs; err2 = 2 * float(energy(dq, {"Ct": fm["Ct"], "Cb": fm["Cb"]}))
    G = max(G, 0.0)
    a = functionals(b); Kb = torch.linalg.inv(fm["Cb"])
    bb = torch.sqrt(2 * G * torch.einsum("eki,eij,ekj->ek", a, Kb, a)).max(1).values
    bt = torch.sqrt(2 * G / fm["Ct"]) / (FY * b.member_A) if Mt else torch.zeros(0, dtype=torch.float64)
    bnd = torch.cat([bb, bt])
    uF, uP = util(b, b.tN, b.qb), util(b, q[:Mt], q[Mt:].reshape(-1, 6)); du = (uP - uF).abs()
    return dict(eff=float(np.sqrt(2 * G / max(err2, 1e-300))), du=du, bnd=bnd, uF=uF, relE=float(np.sqrt(err2 / (2 * float(energy(qs, fm))))))


res = {}; cache_tests = {}
for spec in specs:
    label, arm, path = spec.split(":"); m = L.GNNForceL(d=128, global_mode="vnode").to(dev); m.load_state_dict(torch.load(path)); m.eval()
    for ts in ("", "_het"):
        for cg in CGS:
            rows = []
            for fam in FAMS:
                if (ts, fam) not in cache_tests: cache_tests[(ts, fam)] = tests_for(ts, fam)
                for be, e in cache_tests[(ts, fam)]:
                    with torch.no_grad():
                        (tN, qb), = predict(m, [be])                  # EN is True -> projected onto equilibrium
                    r = bound_and_truth(be, torch.cat([tN, qb.reshape(-1)]).cpu(), cg); gov = r["uF"] >= 0.5 * r["uF"].max()
                    rows.append(dict(fam=fam, eff=r["eff"], relE=r["relE"], du_edit=float(r["du"][e]), b_edit=float(r["bnd"][e]),
                                     du_gov=float(r["du"][gov].max()), b_gov=float(r["bnd"][gov].max()), du_max=float(r["du"].max()), b_max=float(r["bnd"].max())))
            g = lambda k: np.array([x[k] for x in rows]); key = f"{label} | test {'homog' if ts == '' else 'het'} | u-CG {cg}"
            res[key] = dict(n=len(rows), eff_median=float(np.median(g("eff"))), relE_median=float(np.median(g("relE"))),
                            du_edit_P90=float(np.quantile(g("du_edit"), .9)), b_edit_P90=float(np.quantile(g("b_edit"), .9)), b_edit_median=float(np.median(g("b_edit"))),
                            du_gov_P90=float(np.quantile(g("du_gov"), .9)), b_gov_P90=float(np.quantile(g("b_gov"), .9)), b_gov_median=float(np.median(g("b_gov"))),
                            certified_edit=float((g("b_edit") <= 0.05).mean()), certified_gov=float((g("b_gov") <= 0.05).mean()),
                            violations=int((g("du_max") > g("b_max") * (1 + 1e-6)).sum()),
                            spearman_gov=float(spearmanr(g("b_gov"), g("du_gov")).correlation), ratio_gov_median=float(np.median(g("b_gov") / np.maximum(g("du_gov"), 1e-12))))
            x = res[key]
            print(f"{key:44s} n {x['n']} | energy err {x['relE_median']:.3f} eff {x['eff_median']:.2f} | edit: true P90 {x['du_edit_P90']:.3f} bound med {x['b_edit_median']:.3f} P90 {x['b_edit_P90']:.3f} | "
                  f"gov: true P90 {x['du_gov_P90']:.3f} bound med {x['b_gov_median']:.3f} P90 {x['b_gov_P90']:.3f} ratio {x['ratio_gov_median']:.1f} | certified edit {x['certified_edit']:.2f} gov {x['certified_gov']:.2f} | "
                  f"violations {x['violations']} | spearman {x['spearman_gov']:.2f}", flush=True)
json.dump(res, open(out_json, "w"), indent=1)
