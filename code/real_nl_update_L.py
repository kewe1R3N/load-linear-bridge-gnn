"""Mechanics check on REAL arches (no learning): geometry-update iteration with exact linear solves vs OpenSees corotational.
Load levels: linear max utilisation = 0.25, 0.5, 0.75, 1.0. Error: |u - u_NL| / max u_NL, max over governing members and P90 over members.
usage: real_nl_update_L.py out.json [NT]"""
import glob, json, sys, types
import numpy as np, torch
import real_nl_L as R, forcemethod_L as FM, baselines_L as BL


def mats(b, pos):
    c = types.SimpleNamespace(**vars(b)); c.pos = torch.tensor(pos); Bm, free = FM.equilibrium_matrix(c); return Bm[free], free


def update_solve(b, lam, iters):
    x0 = b.pos.numpy(); n = x0.shape[0]; Ci = np.linalg.inv(FM.flexibility(b)); _, free = mats(b, x0); pf = lam * BL.load_vector(b)[free]
    u = np.zeros(6 * n); out = {}
    for k in range(iters + 1):
        Bk, _ = mats(b, x0 + u.reshape(n, 6)[:, :3]); uf = np.linalg.solve(Bk @ Ci @ Bk.T, pf); q = Ci @ (Bk.T @ uf)
        out[k] = q; u = np.zeros(6 * n); u[free] = uf
    return out


out_json = sys.argv[1]; NT = int(sys.argv[2]) if len(sys.argv) > 2 else 30; res = {}
for ts in ("", "_het"):
    rows = {lv: [] for lv in (0.25, 0.5, 0.75, 1.0)}; nconv = {lv: 0 for lv in rows}
    for f in sorted(glob.glob(f"/home/kewei/FEA/sprint_x_arch{ts}/truss_test_audit/*.npz"))[:NT]:
        b = R.load(f); mt = b.member_index.shape[1]; u0 = float(R.util(b, b.tN, b.qb).max())
        for lv in rows:
            lam = lv / u0; nl = R.fe(b, True, lam)
            if nl is None: continue
            nconv[lv] += 1; uN = R.util(b, nl[0], nl[1]); gov = uN >= 0.5 * uN.max(); qs = update_solve(b, lam, 8); r = dict(amp=float(uN.max() / lv))
            for k in (0, 1, 2, 4, 8):
                q = torch.tensor(qs[k]); d = (R.util(b, q[:mt], q[mt:].reshape(-1, 6)) - uN).abs() / uN.max()
                r[f"gov{k}"] = float(d[gov].max()); r[f"p90_{k}"] = float(d.quantile(0.9))
            rows[lv].append(r)
    for lv, rr in rows.items():
        name = f"{'homog' if ts == '' else 'het'} arch u_lin={lv}"; g = lambda k: np.array([r[k] for r in rr])
        s = dict(converged=nconv[lv], n=NT)
        if rr:
            s.update(amp_median=float(np.median(g("amp"))), amp_p90=float(np.quantile(g("amp"), .9)))
            for k in (0, 1, 2, 4, 8): s[f"it{k}"] = [float(np.median(g(f"gov{k}"))), float(np.quantile(g(f"gov{k}"), .9))]
        res[name] = s
        print(name, f"conv {nconv[lv]}/{NT}", "" if not rr else f"amp med {s['amp_median']:.2f} P90 {s['amp_p90']:.2f} | gov err median/P90: " + " | ".join(f"it{k} {s[f'it{k}'][0]:.4f}/{s[f'it{k}'][1]:.4f}" for k in (0, 1, 2, 4, 8)), flush=True)
json.dump(res, open(out_json, "w"), indent=1)
