"""Network + geometry update on REAL arches vs OpenSees corotational. Linear-trained direct-head model (F0), no nonlinear labels.
Iteration: geometry x0 + u_k -> network (stored load, forces scaled by lam; the model is evaluated per load pattern) -> q_k;
u_{k+1} from the least-squares compatibility fit (B S^2 B^T) u = B S^2 C q_k on the current geometry.
Error: |u - u_NL| / max u_NL, max over governing members (u_NL >= 0.5 max). NOT paper evidence.
usage: real_nl_net_L.py out.json modelpath d [NT]"""
import glob, json, os, sys, types
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
out_json, mpath, d = sys.argv[1], sys.argv[2], sys.argv[3]; NT = int(sys.argv[4]) if len(sys.argv) > 4 else 30
sys.argv = ["x", "--out", "/tmp", "--arm", "F0", "--n_train", "0", "--n_test", "0", "--epochs", "0", "--d", d]
exec(open(os.path.join(HERE, "real_force_L.py")).read().split("t0 = time.time(); train")[0])
import real_nl_L as R
m = L.GNNForceL(d=a.d, global_mode="vnode").to(dev); m.load_state_dict(torch.load(mpath)); m.eval()


def at(b, pos):
    c = types.SimpleNamespace(**vars(b)); c.pos = torch.tensor(pos); return c


def net_q(c):
    with torch.no_grad(): o = m.forward_all(collate([c]))
    return np.concatenate([o["truss"].double().cpu().numpy().ravel(), o["beam"].double().cpu().numpy().ravel()])


def iterate(b, lam, iters, exact):
    x0 = b.pos.numpy(); n = x0.shape[0]; C = FM.flexibility(b); Ci = np.linalg.inv(C); free = BL.free_dofs(b); pf = lam * BL.load_vector(b)[free]
    sF, Lref, _ = L.graph_scales(collate([b])); s2 = FM.component_scale(b, float(sF[0]), float(Lref[0])) ** 2
    u = np.zeros(6 * n); out = {}
    for k in range(iters + 1):
        c = at(b, x0 + u.reshape(n, 6)[:, :3]); Bk = FM.equilibrium_matrix(c)[0][free]
        if exact is True: uf = np.linalg.solve(Bk @ Ci @ Bk.T, pf); q = Ci @ (Bk.T @ uf)
        elif exact == "oracle":          # geometry from the exact iteration, forces from the network (tests the network's geometry sensitivity alone)
            uf = np.linalg.solve(Bk @ Ci @ Bk.T, pf); q = lam * net_q(c)
        else:
            q = lam * net_q(c)
            if exact == "proj": q = q - s2 * (Bk.T @ np.linalg.solve((Bk * s2) @ Bk.T, Bk @ q - pf))      # equilibrium on the updated geometry
            uf = np.linalg.solve((Bk * s2) @ Bk.T, (Bk * s2) @ (C @ q))
        out[k] = q; u = np.zeros(6 * n); u[free] = uf
    return out


res = {}; KS = (0, 1, 2, 4)
for ts in ("", "_het"):
    for lv in (0.25, 0.5, 0.75):
        rows = []
        for f in sorted(glob.glob(f"{a.root}/sprint_x_arch{ts}/truss_test_audit/*.npz"))[:NT]:
            b = load(f); mt = b.member_index.shape[1]; lam = lv / float(util(b, b.tN, b.qb).max()); nl = R.fe(b, True, lam)
            if nl is None: continue
            uN = util(b, nl[0], nl[1]); gov = uN >= 0.5 * uN.max(); r = dict(amp=float(uN.max() / lv))
            def err(q):
                q = torch.tensor(q); return float(((util(b, q[:mt], q[mt:].reshape(-1, 6)) - uN).abs() / uN.max())[gov].max())
            qe, qn, qp = iterate(b, lam, 4, True), iterate(b, lam, 4, False), iterate(b, lam, 4, "oracle")
            for k in KS: r[f"ex{k}"] = err(qe[k]); r[f"net{k}"] = err(qn[k]); r[f"proj{k}"] = err(qp[k])
            uL = util(b, torch.tensor(qe[0][:mt]), torch.tensor(qe[0][mt:]).reshape(-1, 6))
            q0 = torch.tensor(qn[0]); r["net_lin"] = float(((util(b, q0[:mt], q0[mt:].reshape(-1, 6)) - uL).abs() / uL.max())[uL >= 0.5 * uL.max()].max())
            rows.append(r)
        g = lambda k: np.array([r[k] for r in rows]); st = lambda k: [float(np.median(g(k))), float(np.quantile(g(k), .9))]
        name = f"{'homog' if ts == '' else 'het'} arch u_lin={lv}"
        res[name] = dict(n=len(rows), amp=st("amp"), net_vs_linear_truth=st("net_lin"), **{f"exact_it{k}": st(f"ex{k}") for k in KS}, **{f"net_it{k}": st(f"net{k}") for k in KS}, **{f"proj_it{k}": st(f"proj{k}") for k in KS})
        print(name, f"n {len(rows)} amp {st('amp')[0]:.2f} | linear FE {st('ex0')[0]:.3f}/{st('ex0')[1]:.3f} | exact it4 {st('ex4')[0]:.3f}/{st('ex4')[1]:.3f} | net vs LINEAR truth {st('net_lin')[0]:.3f}/{st('net_lin')[1]:.3f} | "
              + " | ".join(f"net it{k} {st(f'net{k}')[0]:.3f}/{st(f'net{k}')[1]:.3f}" for k in KS) + " || " + " | ".join(f"net@exact-geometry it{k} {st(f'proj{k}')[0]:.3f}/{st(f'proj{k}')[1]:.3f}" for k in KS), flush=True)
json.dump(res, open(out_json, "w"), indent=1)
