"""EAAI v2 development / validation set builder (new file; build_multiload_L.py is imported, NOT edited).

Same construction as the v1 development sets pilot_L/multiload/test_{homog,het}_{fam}.pkl (build_multiload_L.py):
  graphs  = the first --n_test sorted files of <root>/sprint_x_{fam}{,_het}/<split>/ (default split truss_test_audit, 100);
  edit    = one beam with I_y, I_z, J x 2 (A unchanged), beam index drawn by default_rng(1) per (set, family) in file order
            (identical rule); the pickle records the W convention of the edited beam (--edit_w, applied by the evaluators);
  states  = 'edit' and 'base'; labels: SuperLU once per state, back-substitution per case, models_L.element_forces
            (build_multiload_L.fe_multi, float32 storage);
  cases   = v1 main 50 (20 sw_patch + 20 sw_axle2 at q = Q = P_ref + 10 random [full, patch x3, axles x3, deadlive x3]), seed
            eaai_loads_L.main_seed(i, fam, het) (v1 rule), magnitudes --mag family (v1 P_RANGE) | design (0.3-1.3 x ds2_P_des);
            with --dead real the 'rand_deadlive' cases are f_dead + patch (the structure's own dead load, uz-restrained parts
            zeroed); groups (--groups): dead (1 case), dlsw (dead + each of the 40 sweep positions: dl_sw_patch, dl_sw_axle2),
            d13 (diag13 controlled one-side loads, alpha 0 / 0.5 / 1: d13_<cov>_a<alpha>, 60 cases if the mirror map exists),
            hl93 (ds2_hl93eval_L.cases(file, K): hl93_service, hl93_strength, by superposition with the dead load).
  With --mag family --dead none --groups main on /home/kewei/FEA this reproduces build_multiload_L's pickles (checked by
  --compare_v1).
SEALING: refuses any root / split that looks like a final-test or calibration split (eaai2_common_L.guard_v2) unless --sealed
is given. --sealed must not be used during development.

  python code/eaai2_build_dev_L.py --root /home/kewei/FEA_ds2 --out eaai_v2/data/dev [--n_test 100] [--nproc 6]
         [--mag design] [--dead real] [--groups main,dead,dlsw,d13,hl93] [--families arch,girder,vierendeel] [--limit N]
  python code/eaai2_build_dev_L.py --compare_v1 --limit 5      (regression: old data, v1 settings, vs pilot_L/multiload)
"""
import argparse, glob, json, os, pickle, sys, time, types
from multiprocessing import Pool
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import eaai2_common_L as EC  # noqa: E402

FAMS = ("vierendeel", "arch", "girder")


def _ghash(z):
    """Base-geometry id: sha1(connectivity, supports, pos at 1 mm) as eaai_final_checks_L.ghash / eaai_split_L."""
    import hashlib
    m = hashlib.sha1()
    for k in ("beam_index", "member_index"):
        a = np.ascontiguousarray(z[k]) if k in z.files else np.zeros((2, 0), np.int64); m.update(str(a.shape).encode()); m.update(a.tobytes())
    a = np.round(z["bc_mask_dof"]).astype(np.int8); m.update(str(a.shape).encode()); m.update(np.ascontiguousarray(a).tobytes())
    a = np.round(z["pos"].astype(np.float64) * 1000).astype(np.int64); m.update(str(a.shape).encode()); m.update(a.tobytes())
    return m.hexdigest()[:16]


def job(args):
    f, i, fam, het, e, A = args
    import torch
    torch.set_num_threads(1)
    import build_multiload_L as BM, loadcases_L as LC, eaai2_loads_L as V2, ds2_loads_L as DL
    z = np.load(f); b = BM.load(f); V2.extra_fields(b, z, f, A); be = BM.edited(b, e)
    dk = LC.Deck(b.pos.numpy(), b.bc_mask_dof.numpy()); P_ref = LC.check_original(dk, b.load_vec.numpy())[0]
    groups = A.groups.split(",")
    pr = DL.prange(z) if A.mag == "design" else LC.P_RANGE[fam]
    dead = b.dead if A.dead == "real" else None
    if A.dead == "real": assert dead is not None, f"--dead real but no ds2_dead_load_vec in {f}"
    mir = None
    if "d13" in groups:
        import diag13_common_L as D13
        mir = D13.Mirror(b, np.flatnonzero(dk.loadable))
    hl = None
    if "hl93" in groups and "ds2_meta" in z.files:
        import ds2_hl93eval_L as HE
        hl = HE.cases(f, K=A.hl93_K)
    import eaai_loads_L as EL
    salt = getattr(A, "case_salt", 0); ms = EL.case_seed(i, fam, het, "main", salt) if getattr(A, "main_rule", "dev") == "salted" else None
    Fz, kinds, params = V2.dev_cases(dk, P_ref, fam, i, het, pr, dead, groups, mir, hl, b.bc_mask_dof.numpy(), main_seed=ms, salt=salt)
    st = {}
    for name, s in (("edit", be), ("base", b)):
        tN, qb = BM.fe_multi(s, Fz); assert np.isfinite(tN).all() and np.isfinite(qb).all()
        st[name] = dict(Fz=np.array(Fz), tN=tN, qb=qb)
    G = dict(file=f, e=e, P_ref=P_ref, kinds=kinds, params=params, states=st, P_des=b.P_des, n_loadable=int(dk.loadable.sum()),
             mirror_valid=bool(mir.valid) if mir is not None else None, n_hl93=len(hl) if hl else 0, base_geom=_ghash(z),
             case_hash=EL.case_hash(np.array(Fz), [json.loads(json.dumps(p_, default=float)) for p_ in params]))
    if getattr(A, "n_check", 0):                                      # spot check: fresh assembly + spsolve on a few cases
        import scipy.sparse.linalg as spla
        dev_ = 0.0; idx = np.linspace(0, len(Fz) - 1, A.n_check).astype(int)
        for name, s in (("edit", be), ("base", b)):
            fr = BM.BL.free_dofs(s); K = BM.BL.assemble(s)[fr][:, fr].tocsc(); n = s.pos.shape[0]
            for k in idx:
                F = np.zeros((n, 6)); F[:, 2] = Fz[k]; u = np.zeros(6 * n); u[fr] = spla.spsolve(K, F.reshape(-1)[fr])
                ef = BM.L.element_forces(torch.tensor(u.reshape(-1, 6)), s); q = BM.L.basic_from_local_torch(ef["beam_local"]).double().numpy()
                ref = np.abs(q).max(); dev_ = max(dev_, float(np.abs(q - st[name]["qb"][k]).max() / ref))
        G["fe_check_max_rel"] = dev_
    return G


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=EC.DS2_ROOT); ap.add_argument("--out", default=EC.V2_DEV); ap.add_argument("--split", default="truss_test_audit")
    ap.add_argument("--n_test", type=int, default=100); ap.add_argument("--nproc", type=int, default=6); ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--mag", default="design", choices=["family", "design"]); ap.add_argument("--dead", default="real", choices=["none", "real"])
    ap.add_argument("--dead_supports", default="zero", choices=["zero", "keep"]); ap.add_argument("--edit_w", default="sqrt2", choices=list(("sqrt2", "x2", "keep")))
    ap.add_argument("--edit_pool", default="main", choices=["all", "main"]); ap.add_argument("--edit_seed", type=int, default=1)
    ap.add_argument("--groups", default="main,dead,dlsw,d13,challenge,unseen,hl93"); ap.add_argument("--hl93_K", type=int, default=12)
    ap.add_argument("--families", default="vierendeel,arch,girder"); ap.add_argument("--sets", default="homog,het")
    ap.add_argument("--sealed", action="store_true", help="allow sealed final / calibration splits (NOT for development)")
    ap.add_argument("--compare_v1", action="store_true", help="regression: /home/kewei/FEA, v1 settings, compare with pilot_L/multiload")
    A = ap.parse_args()
    if A.compare_v1:
        A.root, A.mag, A.dead, A.groups, A.edit_pool = EC.V1_ROOT, "family", "none", "main", "all"
        A.out = A.out if A.out != EC.V2_DEV else os.path.join(EC.EAAI2, "regression", "dev_v1_rebuild")
    assert A.nproc <= 6, "at most 6 CPU processes"
    EC.guard_v2(A.root, A.sealed); EC.guard_v2(os.path.join(A.root, A.split), A.sealed); EC.guard_v2(A.out, A.sealed)
    os.makedirs(A.out, exist_ok=True); t0 = time.time(); summary = {}
    for hs in A.sets.split(","):
        ts = "" if hs == "homog" else "_het"
        for fam in [f for f in FAMS if f in A.families.split(",")]:
            files = sorted(glob.glob(f"{A.root}/sprint_x_{fam}{ts}/{A.split}/*.npz"))[:A.n_test]
            for f in files: EC.guard_v2(os.path.realpath(f), A.sealed)
            import eaai2_loads_L as V2
            rng = np.random.default_rng(A.edit_seed); es = []
            for f in files:                                           # v1 rule (all beams) or main beams only, in file order
                zz = np.load(f); nb = zz["beam_index"].shape[1]
                mb = zz["ds2_main_beam"] if "ds2_main_beam" in zz.files else None
                es.append(V2.edit_draw(rng, types.SimpleNamespace(beam_index=zz["beam_index"]), A, mb if mb is not None else None) if mb is not None else int(rng.integers(nb)))
            jobs = [(f, i, fam, int(hs == "het"), e, A) for i, (f, e) in enumerate(zip(files, es))][:A.limit]
            if A.nproc > 1:
                with Pool(A.nproc) as P: G = P.map(job, jobs)
            else:
                G = [job(j) for j in jobs]
            name = f"test_{hs}_{fam}.pkl"
            meta = dict(doc=__doc__, builder="eaai2_build_dev_L", root=A.root, split=A.split, n_test=A.n_test, limit=A.limit, mag=A.mag, dead=A.dead,
                        dead_supports=A.dead_supports, groups=A.groups, hl93_K=A.hl93_K, edit_rule="beam_Iy, beam_Iz, beam_J x 2, A kept",
                        edit_w=A.edit_w, edit_pool=A.edit_pool, edit_seed=f"default_rng({A.edit_seed}) per (set, family), file order", case_seed="eaai_loads_L.main_seed(i, fam, het)",
                        rand_kinds=list(map(str, __import__("eaai_loads_L").RAND_KINDS)), created=EC.now(), code_sha256=EC.code_hashes())
            pickle.dump(dict(meta=meta, graphs=G), open(os.path.join(A.out, name), "wb"))
            kc = {}
            for g in G:
                for k in g["kinds"]: kc[k] = kc.get(k, 0) + 1
            summary[name] = dict(n=len(G), kinds=kc, mirror_valid=sum(bool(g["mirror_valid"]) for g in G), hl93=sum(g["n_hl93"] for g in G))
            print(name, len(G), f"{time.time() - t0:.0f}s", flush=True)
    json.dump(dict(args={k: v for k, v in vars(A).items()}, summary=summary, wall_s=time.time() - t0), open(os.path.join(A.out, "build_summary.json"), "w"), indent=1)
    if A.compare_v1:
        rep = {}
        for name in summary:
            D1 = pickle.load(open(os.path.join(EC.V1_DEV, name), "rb")); D2 = pickle.load(open(os.path.join(A.out, name), "rb")); bad = 0; n = 0
            for g1, g2 in zip(D1["graphs"], D2["graphs"]):
                n += 1
                same = g1["file"] == g2["file"] and g1["e"] == g2["e"] and g1["P_ref"] == g2["P_ref"] and list(g1["kinds"]) == list(g2["kinds"])
                for stn in ("edit", "base"):
                    for k in ("Fz", "tN", "qb"):
                        same &= np.array_equal(np.asarray(g1["states"][stn][k]), np.asarray(g2["states"][stn][k]))
                bad += int(not same)
            rep[name] = dict(compared=n, mismatches=bad)
        json.dump(rep, open(os.path.join(A.out, "compare_v1.json"), "w"), indent=1); print(json.dumps(rep))


if __name__ == "__main__":
    main()
