"""Diagnosis of the governing-member error of a direct-head model (F0) on REAL data. No training. NOT paper evidence.
Edited state (single beam I x2). Per graph, at the member with the largest |du| among governing members (u_FE >= 0.5 max):
type, axial / bending share, sign, relative error, hop distance to the edited member; plus: the same in the unedited state,
relative-error view (du / u_FE), equilibrium residual of the raw prediction, and what an exact test-time equilibrium projection does.
usage: real_diag_L.py out.json modelpath d [NT]
"""
import glob, json, os, sys, types
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
out_json, mpath, d = sys.argv[1], sys.argv[2], sys.argv[3]; NT = int(sys.argv[4]) if len(sys.argv) > 4 else 60
sys.argv = ["x", "--out", "/tmp", "--arm", "F2", "--n_train", "0", "--n_test", "0", "--epochs", "0", "--d", d]
exec(open(os.path.join(HERE, "real_force_L.py")).read().split("t0 = time.time(); train")[0])
m = L.GNNForceL(d=a.d, global_mode="vnode").to(dev); m.load_state_dict(torch.load(mpath)); m.eval()


def raw(it):
    with torch.no_grad(): o = m.forward_all(collate([it]))
    return o["truss"].double().cpu(), o["beam"].double().cpu()


def parts(b, tN, qb):
    """axial and bending utilisation per member (beams then trusses; trusses: bending 0)."""
    A, Iy, Iz = b.beam_A, b.beam_Iy, b.beam_Iz
    Sy, Sz = Iy / (0.5 * torch.sqrt(12 * Iy / A)), Iz / (0.5 * torch.sqrt(12 * Iz / A)); q = qb.abs()
    ax = torch.cat([q[:, 0] / (FY * A), tN.abs() / (FY * b.member_A)])
    bd = torch.maximum(q[:, 2] / (FY * Sy) + q[:, 4] / (FY * Sz), q[:, 3] / (FY * Sy) + q[:, 5] / (FY * Sz))
    return ax, torch.cat([bd, torch.zeros(len(tN), dtype=bd.dtype)])


def hops(b, e):
    n = b.pos.shape[0]; ends = torch.cat([b.beam_index, b.member_index], 1).numpy(); adj = [[] for _ in range(n)]
    for i, j in ends.T: adj[i].append(j); adj[j].append(i)
    dist = np.full(n, 99); fr = list(ends[:, e]); dist[fr] = 0
    while fr:
        nx = []
        for v in fr:
            for w in adj[v]:
                if dist[w] == 99: dist[w] = dist[v] + 1; nx.append(w)
        fr = nx
    return np.minimum(dist[ends[0]], dist[ends[1]])


res = {}
for ts in ("", "_het"):
  for fam in FAMS:
    rng = np.random.default_rng(1); R = []
    for f in sorted(glob.glob(f"{a.root}/sprint_x_{fam}{ts}/truss_test_audit/*.npz"))[:NT]:
        b = load(f); e = int(rng.integers(b.beam_index.shape[1])); be = types.SimpleNamespace(**vars(b)); nb = b.beam_index.shape[1]
        for k in ("beam_Iy", "beam_Iz", "beam_J"):
            v = getattr(b, k).clone(); v[e] *= 2.0; setattr(be, k, v)
        be.tN, be.qb = fe(be); cache(be)
        r = {}
        for tag, it in (("0", b), ("1", be)):
            tN, qb = raw(it); uF, uP = util(it, it.tN, it.qb), util(it, tN, qb); du = uP - uF; gov = uF >= 0.5 * uF.max()
            k = int(torch.where(gov)[0][du.abs()[gov].argmax()]); r["gov" + tag] = float(du.abs()[k])
            if tag == "1":
                aF, bF = parts(it, it.tN, it.qb); aP, bP = parts(it, tN, qb)
                r.update(is_beam=k < nb, d_ax=float(aP[k] - aF[k]), d_bd=float(bP[k] - bF[k]), sign=float(torch.sign(du[k])),
                         uF=float(uF[k]), umax=float(uF.max()), rel=float(du.abs()[k] / uF[k]), ngov=int(gov.sum()), nmem=len(uF),
                         bend_share_FE=float(bF[k] / uF[k]), hop=int(hops(it, e)[k]), is_edit=k == e,
                         rel_all_p90=float((du.abs() / uF.clamp(min=0.05 * uF.max())).quantile(0.9)),
                         rel_gov_max=float((du.abs()[gov] / uF[gov]).max()))
                fm = {kk: v.double() for kk, v in it.fm.items()}; q = torch.cat([tN, qb.reshape(-1)])
                s = torch.sqrt(fm["s2"]); r["eq_resid"] = float((fm["Bf"] @ q - fm["pf"]).norm() / fm["pf"].norm())
                qs = torch.cat([it.tN, it.qb.reshape(-1)]); qp = project(q, fm)
                r["err_eqpart"] = float(((q - qp) / s).norm() / ((q - qs) / s).norm())     # share of error removed by projection (scaled 2-norm)
                uPp = util(it, qp[:len(tN)], qp[len(tN):].reshape(-1, 6)); r["gov1_proj"] = float((uPp - uF).abs()[gov].max())
                r["edit"] = float(du.abs()[e]); r["edit_proj"] = float((uPp - uF).abs()[e])
        R.append(r)
    g = lambda k: np.array([float(r[k]) for r in R]); bad = g("gov1") > 0.05
    name = ("homog " if ts == "" else "het ") + fam
    res[name] = dict(n=len(R), p90_gov_edited=float(np.quantile(g("gov1"), .9)), p90_gov_unedited=float(np.quantile(g("gov0"), .9)),
        share_fail=float(bad.mean()), worst_is_beam=float(g("is_beam")[bad].mean()) if bad.any() else None,
        worst_is_edited_member=float(g("is_edit")[bad].mean()) if bad.any() else None,
        hop_median=float(np.median(g("hop")[bad])) if bad.any() else None,
        bending_share_of_error=float(np.median(np.abs(g("d_bd")[bad]) / (np.abs(g("d_bd")[bad]) + np.abs(g("d_ax")[bad])))) if bad.any() else None,
        bend_share_FE=float(np.median(g("bend_share_FE"))), underpredict_share=float((g("sign")[bad] < 0).mean()) if bad.any() else None,
        uF_at_worst_median=float(np.median(g("uF"))), umax_median=float(np.median(g("umax"))),
        rel_err_at_worst_median=float(np.median(g("rel"))), rel_err_at_worst_p90=float(np.quantile(g("rel"), .9)),
        rel_gov_max_p90=float(np.quantile(g("rel_gov_max"), .9)), rel_all_p90_median=float(np.median(g("rel_all_p90"))),
        ngov_median=float(np.median(g("ngov"))), nmem_median=float(np.median(g("nmem"))),
        eq_resid_median=float(np.median(g("eq_resid"))), err_eqpart_median=float(np.median(g("err_eqpart"))),
        p90_gov_projected=float(np.quantile(g("gov1_proj"), .9)), p90_edit=float(np.quantile(g("edit"), .9)), p90_edit_projected=float(np.quantile(g("edit_proj"), .9)),
        p90_gov_over_umax=float(np.quantile(g("gov1") / g("umax"), .9)), p90_edit_over_umax=float(np.quantile(g("edit") / g("umax"), .9)),
        p90_gov_over_umax_projected=float(np.quantile(g("gov1_proj") / g("umax"), .9)),
        corr_gov_umax=float(np.corrcoef(g("gov1"), g("umax"))[0, 1]))
    print(name, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res[name].items()}), flush=True)
json.dump(res, open(out_json, "w"), indent=1)
