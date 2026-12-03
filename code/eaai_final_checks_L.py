"""EAAI v1 package D: checks of the NEW final geometries (no model). Outputs in eaai_v1/audit/:
  final_overlap.json      (a) geometry-hash overlap of the new files with EVERY npz under <root>/sprint_x_* and with each other;
                              near-duplicates (same connectivity + supports, max |dpos| < 5 cm) vs every sprint_x_* file of
                              the same family (incl. _het, _mild, _ood) and within the new files
  final_distribution.json/.md  (b) quantiles (min, P10, P50, P90, max) new vs existing test splits per family
  final_fe_checks.json    (c) per structure: null-space dimension (eigh of the Jacobi-scaled free stiffness, |lambda| <
                              1e-10 lambda_max), overlap of the null vector with the rigid z-rotation about the pin, load
                              compatibility |n.f| / (|n||f|), stored OpenSees labels vs an independent Python/scipy solve
                              (baselines_L assembly + spsolve + models_L.element_forces), residual |K u - f| / |f|
  final_file_hashes.json  (d) sha256 of every new npz and manifest
  python code/eaai_final_checks_L.py [--root /home/kewei/FEA] [--smoke]
"""
import argparse, glob, hashlib, json, os, sys, time
from collections import defaultdict
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import build_multiload_L as B  # noqa: E402
import loadcases_L as LC  # noqa: E402
import scipy.sparse.linalg as spla  # noqa: E402
torch, L, BL = B.torch, B.L, B.BL
Y2R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAMS = ("vierendeel", "arch", "girder"); NEW = ("final_test", "final_cal"); FY = 355e6


def sha256(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def ghash(z):
    m = hashlib.sha1()
    for k in ("beam_index", "member_index"):
        a = np.ascontiguousarray(z[k]) if k in z.files else np.zeros((2, 0), np.int64); m.update(str(a.shape).encode()); m.update(a.tobytes())
    a = np.round(z["bc_mask_dof"]).astype(np.int8) if "bc_mask_dof" in z.files else np.zeros(0, np.int8); m.update(str(a.shape).encode()); m.update(np.ascontiguousarray(a).tobytes())
    a = np.round(z["pos"].astype(np.float64) * 1000).astype(np.int64); m.update(str(a.shape).encode()); m.update(a.tobytes())
    return m.hexdigest()[:16]


def topo(z):
    m = hashlib.sha1()
    for k in ("beam_index", "member_index"):
        a = np.ascontiguousarray(z[k]) if k in z.files else np.zeros((2, 0), np.int64); m.update(str(a.shape).encode()); m.update(a.tobytes())
    a = np.round(z["bc_mask_dof"]).astype(np.int8) if "bc_mask_dof" in z.files else np.zeros(0, np.int8); m.update(np.ascontiguousarray(a).tobytes())
    return m.hexdigest()[:16]


def umax_stored(z):
    A, Iy, Iz = (z[k].astype(float) for k in ("beam_A", "beam_Iy", "beam_Iz")); q = np.abs(z["beam_basic"].astype(float).reshape(-1, 6))
    Sy, Sz = Iy / (0.5 * np.sqrt(12 * Iy / A)), Iz / (0.5 * np.sqrt(12 * Iz / A))
    ub = q[:, 0] / (FY * A) + np.maximum(q[:, 2] / (FY * Sy) + q[:, 4] / (FY * Sz), q[:, 3] / (FY * Sy) + q[:, 5] / (FY * Sz))
    ut = np.abs(z["member_N"].astype(float)) / (FY * z["member_A"].astype(float)) if z["member_N"].size else np.zeros(0)
    return float(max(ub.max(), ut.max() if ut.size else 0.0))


def descr(f):
    z = np.load(f); dk = LC.Deck(z["pos"].astype(np.float64), z["bc_mask_dof"].astype(np.float64)); x = z["pos"][:, 0]
    return dict(n_nodes=int(z["pos"].shape[0]), n_beams=int(z["beam_index"].shape[1]), n_trusses=int(z["member_index"].shape[1]),
                span=float(x.max() - x.min()), height=float(z["pos"][:, 2].max() - z["pos"][:, 2].min()), n_loadable=int(dk.loadable.sum()),
                beam_A_med=float(np.median(z["beam_A"])), beam_Iy_med=float(np.median(z["beam_Iy"])), beam_A_max_over_min=float(z["beam_A"].max() / z["beam_A"].min()),
                truss_A_med=float(np.median(z["member_A"])) if z["member_A"].size else np.nan, E=float(z["beam_E"][0]),
                total_load=float(-z["load_vec"][:, 2].sum()), max_node_load=float(-z["load_vec"][:, 2].min()), umax=umax_stored(z))


def fe_check(f):
    b = B.load(f); z = np.load(f); n = b.pos.shape[0]
    fr = BL.free_dofs(b); K = BL.assemble(b)[fr][:, fr].tocsc(); fv = BL.load_vector(b)[fr]
    Kd = K.toarray(); d = np.sqrt(np.abs(np.diag(Kd))); Ks = Kd / d[:, None] / d[None, :]
    lam, V = np.linalg.eigh(Ks); lmax = np.abs(lam).max(); null = np.abs(lam) < 1e-10 * lmax
    # rigid z-rotation about the pin node (node with ux, uy, uz fixed) in full DOF space, then free DOFs, Jacobi-scaled
    bc = b.bc_mask_dof.numpy(); pin = int(np.flatnonzero(bc[:, :3].sum(1) == 3)[0]); p = b.pos.numpy().astype(np.float64) - b.pos.numpy()[pin]
    r = np.zeros((n, 6)); r[:, 0] = -p[:, 1]; r[:, 1] = p[:, 0]; r[:, 5] = 1.0; r = r.ravel()[fr]
    rs = r * d; rs /= np.linalg.norm(rs)
    ov = [float(abs(V[:, k] @ rs)) for k in np.flatnonzero(null)]
    fs = fv / d; comp = [float(abs(V[:, k] @ fs) / np.linalg.norm(fs)) for k in np.flatnonzero(null)]
    rot_res = float(np.linalg.norm(K @ r) / (np.linalg.norm(Kd) * np.linalg.norm(r)))
    u = np.zeros(6 * n); u[fr] = spla.spsolve(K, fv); res = float(np.linalg.norm(K @ u[fr] - fv) / np.linalg.norm(fv))
    ef = L.element_forces(torch.tensor(u.reshape(-1, 6)), b)
    tN = ef["truss_N"].double().numpy(); qb = L.basic_from_local_torch(ef["beam_local"]).double().numpy()
    sb = np.abs(z["beam_basic"]).max(); rb = float(np.abs(qb - z["beam_basic"]).max() / sb)
    rt = float(np.abs(tN - z["member_N"]).max() / max(np.abs(z["member_N"]).max(), sb / np.median(z["beam_L"]))) if tN.size else 0.0
    return dict(null_dim=int(null.sum()), null_overlap_zrot=ov, load_compat=comp, zrot_admissible_resid=rot_res,
                lam_min_nonnull_rel=float(np.sort(np.abs(lam[~null]))[0] / lmax), solve_resid=res, label_beam_rel=rb, label_truss_rel=rt)


def q5(v):
    v = np.asarray([x for x in v if np.isfinite(x)], float)
    return [float(np.quantile(v, p)) for p in (0, .1, .5, .9, 1)] if len(v) else None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", default="/home/kewei/FEA"); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(); t0 = time.time(); torch.set_num_threads(4)
    out = f"{Y2R}/eaai_v1/audit"; sfx = "_smoke" if a.smoke else ""
    new = {(fam, ts, sp): sorted(glob.glob(f"{a.root}/eaai_final_{fam}{ts}/{sp}/*.npz")) for fam in FAMS for ts in ("", "_het") for sp in NEW}
    if a.smoke: new = {k: v[:3] for k, v in new.items()}
    # (d) hashes
    hashes = {os.path.relpath(f, a.root): sha256(f) for v in new.values() for f in v}
    for fam in FAMS:
        for ts in ("", "_het"):
            for sp in NEW:
                mp = f"{a.root}/eaai_final_{fam}{ts}/{sp}/manifest.jsonl"
                if os.path.isfile(mp): hashes[os.path.relpath(mp, a.root)] = sha256(mp)
    json.dump(dict(doc="sha256 of every new raw file (relative to root)", root=a.root, n=len(hashes), sha256=hashes), open(f"{out}/final_file_hashes{sfx}.json", "w"), indent=1)
    # (a) overlap
    exist = sorted(glob.glob(f"{a.root}/sprint_x_*/*/*.npz")); eh = defaultdict(list); etopo = defaultdict(list); bad = []
    for f in exist:
        try:
            z = np.load(f); eh[ghash(z)].append(f)
            fam = next((x for x in FAMS if f"/sprint_x_{x}" in f), None)
            if fam: etopo[(fam, topo(z))].append((f, z["pos"].astype(np.float64)))
        except Exception as e:  # noqa: BLE001
            bad.append((f, str(e)[:80]))
    print("existing files hashed", len(exist), "unreadable", len(bad), f"{time.time() - t0:.0f}s", flush=True)
    ov = {}; newh = defaultdict(list); nd = {}
    for (fam, ts, sp), fl in new.items():
        hits = []; near = []; mind = []
        for f in fl:
            z = np.load(f); g = ghash(z); newh[g].append(f)
            if g in eh: hits.append((f, eh[g][:3]))
            P = z["pos"].astype(np.float64); best = np.inf
            for f2, P2 in etopo.get((fam, topo(z)), []):
                dd = float(np.abs(P2 - P).max()); best = min(best, dd)
                if dd < 0.05: near.append((f, f2, dd))
            mind.append(best)
        md = np.array(mind)
        ov[f"{fam}{ts}/{sp}"] = dict(n=len(fl), hash_overlap_with_existing=len(hits), examples=hits[:5], near_duplicates=len(near), near_examples=near[:5],
                                    n_with_same_topology_existing=int(np.isfinite(md).sum()), min_maxdpos_m=float(md[np.isfinite(md)].min()) if np.isfinite(md).any() else None)
    # within new: each base geometry must appear exactly twice (homog + het of the same pair), never across splits/families
    within = dict(n_distinct=len(newh), groups_not_size2=[v for v in newh.values() if len(v) != 2][:10],
                  cross_split_or_family=[v for v in newh.values() if len({os.path.basename(os.path.dirname(x)) for x in v}) > 1 or len({x.split('eaai_final_')[1].split('/')[0].replace('_het', '') for x in v}) > 1][:10])
    # near-duplicates within new (homog files only; het are the same geometry by construction)
    tp = defaultdict(list)
    for (fam, ts, sp), fl in new.items():
        if ts: continue
        for f in fl:
            z = np.load(f); tp[(fam, topo(z))].append((f, z["pos"].astype(np.float64)))
    nn = []
    for k, v in tp.items():
        for i in range(len(v)):
            for j in range(i + 1, len(v)):
                dd = float(np.abs(v[i][1] - v[j][1]).max())
                if dd < 0.05: nn.append((v[i][0], v[j][0], dd))
    within["near_duplicates_within_new"] = len(nn); within["near_examples"] = nn[:5]
    json.dump(dict(doc=__doc__, n_existing=len(exist), unreadable=bad, per_group=ov, within_new=within), open(f"{out}/final_overlap{sfx}.json", "w"), indent=1)
    print("overlap", {k: (v["hash_overlap_with_existing"], v["near_duplicates"]) for k, v in ov.items()}, "within", {k: (len(v) if isinstance(v, list) else v) for k, v in within.items()}, f"{time.time() - t0:.0f}s", flush=True)
    # (b) distribution
    ref = {}
    for fam in FAMS:
        for ts in ("", "_het"):
            for sp in ("truss_test_audit", "truss_test_final"):
                fl = sorted(glob.glob(f"{a.root}/sprint_x_{fam}{ts}/{sp}/*.npz"))
                ref[(fam, ts, sp)] = fl[:20] if a.smoke else fl
    D = {}
    for key, fl in list(ref.items()) + list(new.items()):
        rows = [descr(f) for f in fl]
        D["/".join([key[0] + key[1], key[2]])] = {k: q5([r[k] for r in rows]) for k in rows[0]} | {"n": len(rows)}
    json.dump(D, open(f"{out}/final_distribution{sfx}.json", "w"), indent=1)
    with open(f"{out}/final_distribution{sfx}.md", "w") as fo:
        fo.write("# Distribution of the new final geometries vs the existing test splits\n\nEach cell: min / P10 / P50 / P90 / max over files. umax = max utilisation of the stored load pattern (stored labels).\n")
        keys = [k for k in next(iter(D.values())) if k != "n"]
        for fam in FAMS:
            for ts in ("", "_het"):
                fo.write(f"\n## {fam}{' het' if ts else ' homog'}\n\n| quantity | " + " | ".join(f"{sp} (n {D[f'{fam}{ts}/{sp}']['n']})" for sp in ("truss_test_audit", "truss_test_final") + NEW) + " |\n|---|" + "---|" * 4 + "\n")
                for k in keys:
                    fo.write(f"| {k} | " + " | ".join(" / ".join(f"{x:.3g}" for x in D[f"{fam}{ts}/{sp}"][k]) if D[f"{fam}{ts}/{sp}"][k] else "-" for sp in ("truss_test_audit", "truss_test_final") + NEW) + " |\n")
    print("distribution written", f"{time.time() - t0:.0f}s", flush=True)
    # (c) FE checks on every new structure
    FE = {}; agg = defaultdict(list)
    for (fam, ts, sp), fl in new.items():
        for f in fl:
            c = fe_check(f); FE[os.path.relpath(f, a.root)] = c; g = f"{fam}{ts}"
            for k in ("null_dim", "solve_resid", "label_beam_rel", "label_truss_rel", "zrot_admissible_resid", "lam_min_nonnull_rel"): agg[(g, k)].append(c[k])
            agg[(g, "null_overlap_min")].append(min(c["null_overlap_zrot"]) if c["null_overlap_zrot"] else np.nan)
            agg[(g, "load_compat_max")].append(max(c["load_compat"]) if c["load_compat"] else np.nan)
    S = {}
    for (g, k), v in agg.items():
        v = np.asarray(v, float); S.setdefault(g, {})[k] = dict(min=float(np.nanmin(v)), median=float(np.nanmedian(v)), max=float(np.nanmax(v)), n=len(v))
    json.dump(dict(doc=__doc__, summary=S, per_file=FE), open(f"{out}/final_fe_checks{sfx}.json", "w"), indent=1)
    for g, s in S.items():
        print("FE", g, {k: (round(v["min"], 3) if k in ("null_dim",) else f"{v['max']:.1e}") for k, v in s.items()}, flush=True)
    print(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
