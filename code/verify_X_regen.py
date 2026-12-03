"""Verify data X (IMPLEMENTATION_NOTES A1, A9, A10) and compute the P-form RMS constants (B2).

Outputs: ../data_reports/verify_X.json, ../data_reports/coverage_T3.json, ./p_rms.json
"""
from __future__ import annotations
import json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
REP = HERE.parent / "data_reports_L"
sys.path.insert(0, "/home/kewei/GeoPhysicsMAE/structfm/physics")
import openseespy.opensees as ops                                          # noqa: E402
from gen_vierendeel import _frame, basic_from_local, reconstruct_endpoint_from_basic  # noqa: E402
from gen_het import KRANGE, ROLE_IDS                                        # noqa: E402

FAMS = ["vierendeel", "arch", "girder"]
SPLITS = ["truss_train", "truss_test_audit", "truss_test_final"]
SEL_SEED = 20261107
PAIR_KEYS = ["pos", "x", "load_vec", "bc_mask", "bc_mask_dof", "beam_index", "member_index", "edge_index",
             "edge_type", "beam_E", "beam_G", "member_E", "beam_L", "beam_local_frame"]


def fe_solve(z):
    """Copied from feasibility/y2/smoke_reassign.py::fe_solve (per-member sections)."""
    pos = z["pos"].astype(float); bi = z["beam_index"]; mi = z["member_index"]
    ops.wipe()
    try: ops.logFile("/dev/null", "-noEcho")
    except Exception: pass
    ops.model("basic", "-ndm", 3, "-ndf", 6)
    for k, (x, y, w) in enumerate(pos): ops.node(k + 1, float(x), float(y), float(w))
    for n in range(pos.shape[0]):
        fx = [int(v > 0.5) for v in z["bc_mask_dof"][n]]
        if any(fx): ops.fix(n + 1, *fx)
    tag = 1; btags = []
    for b in range(bi.shape[1]):
        i, j = int(bi[0, b]), int(bi[1, b]); R, vecxz = _frame(pos[i], pos[j])
        ops.geomTransf("Linear", tag, *[float(v) for v in vecxz])
        ops.element("elasticBeamColumn", tag, i + 1, j + 1, float(z["beam_A"][b]), float(z["beam_E"][b]),
                    float(z["beam_G"][b]), float(z["beam_J"][b]), float(z["beam_Iy"][b]), float(z["beam_Iz"][b]), tag)
        btags.append(tag); tag += 1
    ttags = []
    for t in range(mi.shape[1]):
        ops.uniaxialMaterial("Elastic", 100000 + t, float(z["member_E"][t]))
        ops.element("Truss", tag, int(mi[0, t]) + 1, int(mi[1, t]) + 1, float(z["member_A"][t]), 100000 + t)
        ttags.append(tag); tag += 1
    ops.timeSeries("Linear", 1); ops.pattern("Plain", 1, 1)
    for n in range(pos.shape[0]):
        f = z["load_vec"][n]
        if np.abs(f).sum() > 0: ops.load(n + 1, float(f[0]), float(f[1]), float(f[2]), 0.0, 0.0, 0.0)
    ops.system("BandGeneral"); ops.numberer("RCM"); ops.constraints("Plain")
    ops.integrator("LoadControl", 1.0); ops.algorithm("Linear"); ops.analysis("Static")
    assert ops.analyze(1) == 0
    qb = np.zeros((bi.shape[1], 6))
    for b, t in enumerate(btags):
        fl = np.array(ops.eleResponse(t, "localForce")); qb[b] = basic_from_local(fl, None)
    tN = np.array([ops.eleResponse(t, "axialForce")[0] for t in ttags]) if ttags else np.zeros(0)
    return tN, qb


def rebuild_matsec(z):
    """y2_scale run_scale.rebuild_inputs node fields."""
    Nn = z["pos"].shape[0]; sA = np.zeros(Nn); c = np.zeros(Nn); sI = np.zeros(Nn); cI = np.zeros(Nn)
    for (i, j), a in zip(z["member_index"].T, z["member_A"]): sA[[i, j]] += a; c[[i, j]] += 1
    for (i, j), a, I in zip(z["beam_index"].T, z["beam_A"], z["beam_Iy"]):
        sA[[i, j]] += a; c[[i, j]] += 1; sI[[i, j]] += I; cI[[i, j]] += 1
    ms = z["material_section"].copy()
    ms[:, 2] = np.where(c > 0, sA / np.maximum(c, 1), ms[:, 2])
    ms[:, 3] = np.where(cI > 0, sI / np.maximum(cI, 1), ms[:, 3])
    return ms


def check_file(job):
    fam, split, fn = job
    zx = np.load(f"/home/kewei/FEA/sprint_x_{fam}_het/{split}/{fn}")
    zh = np.load(f"/home/kewei/FEA/sprint_x_{fam}/{split}/{fn}")
    pair = all(np.array_equal(zx[k], zh[k]) for k in PAIR_KEYS)
    tN, qb = fe_solve(zx)
    bmax = np.abs(zx["beam_basic"]).max()
    eb = float(np.abs(qb - zx["beam_basic"]).max() / bmax)
    tmax = np.abs(zx["member_N"]).max() if zx["member_N"].size else 0.0
    if zx["member_N"].size == 0:
        et = 0.0
    elif tmax > 1e-6 * bmax:
        et = float(np.abs(tN - zx["member_N"]).max() / tmax)
    else:                                                 # identically-zero group: absolute check vs beam max
        et = float(np.abs(tN).max() / bmax)
    # zero groups of the girder: beam N and Mz must stay ~0 in the re-solve
    zero_beam = float(np.abs(qb[:, [0, 4, 5]]).max() / bmax) if fam == "girder" else None
    g2 = None
    if split == "truss_test_final":
        re = []
        for b in range(zx["beam_index"].shape[1]):
            fl_rec = reconstruct_endpoint_from_basic(zx["beam_basic"][b], zx["beam_L"][b])
            fl_gt = np.concatenate([zx["beam_endpoint_forces_local"][b, 0], zx["beam_endpoint_forces_local"][b, 1]])
            re.append(np.abs(fl_rec - fl_gt).max() / (np.abs(fl_gt).max() + 1e-9))
        g2 = float(np.max(re))
    ms_ok = float(np.abs(rebuild_matsec(zx) - zx["material_section"]).max() /
                  np.abs(zx["material_section"]).max(0).clip(1e-30).min())
    bA = zx["beam_A"]; cv_A = float(bA.std() / bA.mean())
    return dict(fam=fam, split=split, file=fn, paired=bool(pair), err_beam=eb, err_truss=et, zero_beam=zero_beam,
                g2=g2, matsec_rebuild=ms_ok, cv_beam_A=cv_A)


def p_rms():
    out = {}
    for fam in FAMS:
        d = Path(f"/home/kewei/FEA/sprint_x_{fam}_het/truss_train")
        tN = []; bq = []
        for f in sorted(d.glob("*.npz")):
            z = np.load(f); tN.append(z["member_N"].astype(np.float64)); bq.append(z["beam_basic"].astype(np.float64))
        tN = np.concatenate(tN); bq = np.concatenate(bq, 0)
        rms = np.concatenate([[np.sqrt((tN ** 2).mean()) if tN.size else 0.0], np.sqrt((bq ** 2).mean(0))])
        raw = rms.copy(); floor = 1e-6 * rms.max(); rms = np.maximum(rms, floor)
        out[fam] = dict(components=["truss_N", "N", "T", "My_i", "My_j", "Mz_i", "Mz_j"],
                        rms_raw=raw.tolist(), rms=rms.tolist(), floor=float(floor),
                        degenerate=[bool(r <= floor) for r in raw], n_files=len(list(d.glob('*.npz'))),
                        source=str(d))
    return out


def coverage():
    """IMPLEMENTATION_NOTES A10."""
    sys.path.insert(0, "/home/kewei/GeoPhysicsMAE/refine-logs/eqproj-ideas/feasibility/y2")
    import smoke_reassign as SR                       # central_beam selector only
    inv = {v: k for k, v in ROLE_IDS.items()}
    sel = sorted(int(i) for i in np.random.default_rng(SEL_SEED).choice(250, 50, replace=False))
    res = {}
    for fid, fam in enumerate(FAMS):
        # reference distribution over X train
        logI = {}; dlt = {}
        for f in sorted(Path(f"/home/kewei/FEA/sprint_x_{fam}_het/truss_train").glob("*.npz")):
            z = np.load(f); r = z["beam_role"]; li = np.log(z["beam_Iy"].astype(np.float64))
            for role in np.unique(r):
                m = r == role; v = li[m]
                logI.setdefault(role, []).append(v)
                if m.sum() > 1:
                    dlt.setdefault(role, []).append(v - (v.sum() - v) / (m.sum() - 1))
        P = {role: np.percentile(np.concatenate(v), [0.5, 99.5]) for role, v in logI.items()}
        D = {role: np.percentile(np.concatenate(v), [0.5, 99.5]) for role, v in dlt.items()}
        Dall = {role: np.sort(np.concatenate(v)) for role, v in dlt.items()}
        lo, hi = KRANGE[fam]
        rows = {"T3_central": [], "T3_random": []}
        for i in sel:
            z = np.load(f"/home/kewei/FEA/sprint_x_{fam}_het/truss_test_final/truss_{i:05d}.npz")
            if fam == "vierendeel":
                bc = SR.central_beam(z, lambda d, m: abs(d[0]) > 0.99 * np.linalg.norm(d) and m[2] < 1e-3)
            elif fam == "arch":
                bc = SR.central_beam(z, lambda d, m: abs(d[1]) < 1e-3 and m[2] > 1e-3)
            else:
                bc = SR.central_beam(z, lambda d, m: abs(d[0]) > 0.99 * np.linalg.norm(d))
            br = int(np.random.default_rng([SEL_SEED, fid, i]).integers(z["beam_index"].shape[1]))
            for key, b in (("T3_central", int(bc)), ("T3_random", br)):
                r = z["beam_role"]; role = int(r[b]); li = np.log(z["beam_Iy"].astype(np.float64))
                li_new = li[b] + np.log(2.0); A = float(z["beam_A"][b])
                k_new = 12 * 2 * float(z["beam_Iy"][b]) / A ** 2
                mates = (r == role); mates[b] = False
                d_new = li_new - li[mates].mean() if mates.any() else np.nan
                c1 = lo - 1e-9 <= k_new <= hi + 1e-9
                c2 = P[role][0] <= li_new <= P[role][1]
                c3 = bool(D[role][0] <= d_new <= D[role][1]) if np.isfinite(d_new) else False
                pct = float(np.searchsorted(Dall[role], d_new) / len(Dall[role]) * 100) if np.isfinite(d_new) else None
                rows[key].append(dict(file=i, beam=b, role=inv[role], c1=bool(c1), c2=bool(c2), c3=c3, c3_pct=pct,
                                      k_new=k_new, contrast=float(d_new)))
        fr = {}
        for key, rr in rows.items():
            n = len(rr)
            fr[key] = dict(n=n, frac_c1=sum(x["c1"] for x in rr) / n, frac_c2=sum(x["c2"] for x in rr) / n,
                           frac_c3=sum(x["c3"] for x in rr) / n,
                           frac_c2_c3=sum(x["c2"] and x["c3"] for x in rr) / n,
                           frac_c1_c2_c3=sum(x["c1"] and x["c2"] and x["c3"] for x in rr) / n,
                           c3_pct_median=float(np.median([x["c3_pct"] for x in rr if x["c3_pct"] is not None])),
                           rows=rr)
        fr["reference"] = {inv[int(role)]: dict(logI_p05_p995=P[role].tolist(), contrast_p05_p995=D[role].tolist())
                           for role in P if role in D}
        fr["H_contrast_note"] = "H corpus: all beams share one I, so the contrast statistic is identically 0 " \
                                "(T3 contrast log 2 = 0.693 is outside H's support by construction)."
        res[fam] = fr
    return res


def main():
    jobs = []
    for fam in FAMS:
        for split in SPLITS:
            for f in sorted(Path(f"/home/kewei/FEA/sprint_x_{fam}_het/{split}").glob("*.npz")):
                jobs.append((fam, split, f.name))
    with Pool(24) as p:
        rows = p.map(check_file, jobs, chunksize=20)
    summ = {}
    for fam in FAMS:
        for split in SPLITS:
            rr = [r for r in rows if r["fam"] == fam and r["split"] == split]
            s = dict(n=len(rr), all_paired=all(r["paired"] for r in rr),
                     max_err_beam=max(r["err_beam"] for r in rr), max_err_truss=max(r["err_truss"] for r in rr),
                     max_matsec_rebuild=max(r["matsec_rebuild"] for r in rr),
                     cv_beam_A_median=float(np.median([r["cv_beam_A"] for r in rr])),
                     cv_beam_A_min=float(min(r["cv_beam_A"] for r in rr)))
            if fam == "girder":
                s["max_zero_group_beam"] = max(r["zero_beam"] for r in rr)
            g2 = [r["g2"] for r in rr if r["g2"] is not None]
            if g2:
                s["max_g2_recon"] = max(g2)
            s["pass"] = bool(s["all_paired"] and s["max_err_beam"] <= 1e-5 and s["max_err_truss"] <= 1e-5
                             and s.get("max_zero_group_beam", 0) <= 1e-6)
            summ[f"{fam}/{split}"] = s
    json.dump(summ, open(REP / "verify_X.json", "w"), indent=1)
    print(json.dumps(summ, indent=1))
    pr = p_rms(); json.dump(pr, open(REP / "p_rms_regen.json", "w"), indent=1)
    print(json.dumps({f: dict(rms=v["rms"], degenerate=v["degenerate"]) for f, v in pr.items()}, indent=1))
    cov = coverage(); json.dump(cov, open(REP / "coverage_T3.json", "w"), indent=1)
    for fam, fr in cov.items():
        for key in ("T3_central", "T3_random"):
            print(fam, key, {k: v for k, v in fr[key].items() if k != "rows"})


if __name__ == "__main__":
    main()
