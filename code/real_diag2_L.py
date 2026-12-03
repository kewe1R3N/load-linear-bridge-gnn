"""Where is the bending error of a direct-head model? REAL data, unedited test structures, no training. NOT paper evidence.
usage: real_diag2_L.py out.json modelpath d [NT]"""
import glob, json, os, sys, types
import numpy as np, torch
from scipy.stats import spearmanr
HERE = os.path.dirname(os.path.abspath(__file__))
out_json, mpath, d = sys.argv[1], sys.argv[2], sys.argv[3]; NT = int(sys.argv[4]) if len(sys.argv) > 4 else 60
sys.argv = ["x", "--out", "/tmp", "--arm", "F0", "--n_train", "0", "--n_test", "0", "--epochs", "0", "--d", d]
exec(open(os.path.join(HERE, "real_force_L.py")).read().split("t0 = time.time(); train")[0])
m = L.GNNForceL(d=a.d, global_mode="vnode").to(dev); m.load_state_dict(torch.load(mpath)); m.eval()
res = {}
for ts in ("", "_het"):
  for fam in FAMS:
    G, MB = [], []                       # per graph, per beam rows
    for f in sorted(glob.glob(f"{a.root}/sprint_x_{fam}{ts}/truss_test_audit/*.npz"))[:NT]:
        b = load(f); nb = b.beam_index.shape[1]
        with torch.no_grad(): o = m.forward_all(collate([b]))
        tN, qb = o["truss"].double().cpu(), o["beam"].double().cpu()
        uF, uP = util(b, b.tN, b.qb), util(b, tN, qb); du = (uP - uF).abs(); umax = float(uF.max())
        MF, MP = b.qb[:, 2:].numpy(), qb[:, 2:].numpy(); Mmax = np.abs(MF).max()
        al = float((MP * MF).sum() / (MF * MF).sum()); e0 = ((MP - MF) ** 2).sum(); e1 = ((MP - al * MF) ** 2).sum()
        # the dominant moment pair per beam (My or Mz), sign pattern errors
        I = b.beam_Iy.numpy(); lI = np.log(I); n = b.pos.shape[0]; bi = b.beam_index.numpy()
        s, c = np.zeros(n), np.zeros(n); np.add.at(s, bi[0], lI); np.add.at(s, bi[1], lI); np.add.at(c, bi[0], 1); np.add.at(c, bi[1], 1)
        nbr = ((s[bi[0]] - lI) + (s[bi[1]] - lI)) / np.maximum(c[bi[0]] + c[bi[1]] - 2, 1); contrast = np.abs(lI - nbr)
        dM = np.abs(MP - MF).max(1) / Mmax; ub = uF[:nb].numpy() / umax
        ex = (b.pos[bi[1]] - b.pos[bi[0]]).numpy(); ex /= np.linalg.norm(ex, axis=1, keepdims=True); ori = np.abs(ex).argmax(1)
        top = ub >= 0.5
        G.append(dict(alpha=al, scale_share=float(1 - e1 / e0), gov_n=float(du[uF >= 0.5 * umax].max() / umax), sdlogI=float(lI.std()),
                      rho_contrast=float(spearmanr(contrast, dM)[0]) if contrast.std() > 0 else np.nan,
                      rho_logI=float(spearmanr(lI, dM)[0]) if lI.std() > 0 else np.nan,
                      rho_util=float(spearmanr(ub, dM)[0]), dM_top=float(np.median(dM[top])), dM_rest=float(np.median(dM[~top])) if (~top).any() else np.nan,
                      my_share=float(((MP - MF)[:, :2] ** 2).sum() / e0),
                      **{f"dM_ori{k}": float(np.median(dM[ori == k])) if (ori == k).any() else np.nan for k in range(3)},
                      **{f"n_ori{k}": int((ori == k).sum()) for k in range(3)}))
    g = lambda k: np.array([r[k] for r in G]); name = ("homog " if ts == "" else "het ") + fam
    res[name] = dict(alpha_median=float(np.median(g("alpha"))), alpha_p10=float(np.quantile(g("alpha"), .1)), alpha_p90=float(np.quantile(g("alpha"), .9)),
        scale_share_median=float(np.median(g("scale_share"))), gov_norm_p90=float(np.quantile(g("gov_n"), .9)),
        corr_gov_sdlogI=float(spearmanr(g("sdlogI"), g("gov_n"))[0]) if g("sdlogI").std() > 1e-9 else None, sdlogI_median=float(np.median(g("sdlogI"))),
        rho_contrast_median=float(np.nanmedian(g("rho_contrast"))) if np.isfinite(g("rho_contrast")).any() else None,
        rho_logI_median=float(np.nanmedian(g("rho_logI"))) if np.isfinite(g("rho_logI")).any() else None,
        rho_util_median=float(np.median(g("rho_util"))), dM_top_median=float(np.median(g("dM_top"))), dM_rest_median=float(np.nanmedian(g("dM_rest"))),
        my_share_median=float(np.median(g("my_share"))),
        dM_by_orientation=[float(np.nanmedian(g(f"dM_ori{k}"))) if np.isfinite(g(f"dM_ori{k}")).any() else None for k in range(3)],
        n_by_orientation=[float(np.median(g(f"n_ori{k}"))) for k in range(3)])
    print(name, json.dumps({k: (round(v, 3) if isinstance(v, float) else ([round(x, 3) if x is not None else None for x in v] if isinstance(v, list) else v)) for k, v in res[name].items()}), flush=True)
json.dump(res, open(out_json, "w"), indent=1)
