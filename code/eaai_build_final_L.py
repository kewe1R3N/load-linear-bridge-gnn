"""EAAI v1 package D, spec v1.1 sec. 4.3: builder of the final test / calibration sets (exact FE only, no learned model).

  python code/eaai_build_final_L.py --set smoke                 # 3 dev-test structures per family -> eaai_v1/data/smoke/
  python code/eaai_build_final_L.py --set smoke --check_dev     # + bit/precision check against pilot_L/multiload/test_*.pkl
  python code/eaai_build_final_L.py --set test  --sealed --split_audit_ok   (NOT RUN: see eaai_v1/audit/split_overlap_report.md)
  python code/eaai_build_final_L.py --set cal   --sealed --split_audit_ok   (NOT RUN)
Common options: --root /home/kewei/FEA  --src_split  --start --stop  --edit_seed  --case_salt  --out  --fams  --n_check

Presets (spec 4.3; source slices are parameters so that new geometries can be used without code changes):
  test : NEW geometries <root>/eaai_final_<fam>{,_het}/final_test [0:200], edit seed 3, cases main 50 + challenge 20 + unseen 30,
         states edit+base (the original candidate truss_test_final[0:200] failed the split audit; author chose new geometries)
  cal  : NEW geometries <root>/eaai_final_<fam>{,_het}/final_cal [0:150], edit seed 4, cases main 50, states edit+base
  smoke: truss_test_audit[0:3] (= first 3 dev-test structures; NOT a sealed candidate), edit seed 1, main rule 'dev'
         (= the dev-test seeds) + challenge 20 + unseen 30, states edit+base. Written to eaai_v1/data/smoke/.
Rules
  files     sorted(glob(<root>/sprint_x_<fam><''|'_het'>/<src_split>/*.npz))[start:stop]   (manifest.jsonl ignored)
  edit      as build_multiload_L / build_multiload_cal_L: rng = default_rng(edit_seed) per (homog|het, family) list,
            e = rng.integers(n_beams) drawn sequentially per file; beam I_y, I_z, J x 2 (A unchanged). No model output used.
  P_ref     generator P fitted from the stored load (eaai_loads_L.p_ref = build_multiload_L).
  cases     eaai_loads_L (package T): main50 with seed case_seed(i, fam, het, 'main', salt) [or main_seed for --main_rule dev],
            challenge20 / unseen30 with case_seed(..., salt). i = start + position in the slice (absolute file index).
  labels    exact FE, float64: per state one SuperLU factorisation of the free-DOF stiffness, unit responses H (one
            back-substitution per loadable node, -1 N vertical), member forces by models_L.element_forces (= real_force_L.fe);
            labels = a @ H with a = -Fz[:, loadable] (asserted zero off the loadable set and <= 0). Stored float32 as the
            dev-test pickles. Spot check per state: --n_check cases (spread over main/challenge/unseen) re-solved directly
            with scipy spsolve on a fresh assembly; max relative deviation recorded per structure.
  pairing   base geometry id = sha1(connectivity, supports, pos at 1 mm) (as eaai_split_L); homog/het partner = the file of the
            other set with the same id in the same slice (NOT the same file name: index pairing is broken in some splits).
Output per (set, family): <out>/<set>_{homog|het}_<fam>.pkl, format of pilot_L/multiload/test_*.pkl
  dict(meta, graphs=[dict(file, e, P_ref, kinds[C], params[C], states=dict(edit=dict(Fz (C,Nn) f64, tN (C,Mt) f32,
       qb (C,Mb,6) f32), base=...), + base_geom, pair_file, case_group[C], case_hash, fe_check)])
Manifests: eaai_v1/data_manifests/<set>_manifest.json (structure list, base geometry ids, pairs, case parameters + hashes,
  file sha256 of sources and outputs, counts: base geometries, independent FE basis solves (= factorisations and unit
  back-substitutions), derived combined labels). Sealed output only with --sealed, which requires --split_audit_ok
  (to be given only after the author has accepted the source split; see the split report). Writing to the sealed dir goes
  through eaai_seal_L.builder_access(); no other script may read it without eaai_v1/protocol/FREEZE.json.
"""
import argparse, glob, hashlib, json, os, sys, time
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_multiload_L as B  # noqa: E402  (load, edited, models_L, baselines_L; module has a __main__ guard)
import eaai_loads_L as EL  # noqa: E402
import eaai_seal_L as SEAL  # noqa: E402
import scipy.sparse.linalg as spla  # noqa: E402

torch, L, BL = B.torch, B.L, B.BL
Y2R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAMS = EL.FAMS
DEV_TMPL = "{root}/sprint_x_{fam}{ts}/{split}"
NEW_TMPL = "{root}/eaai_final_{fam}{ts}/{split}"          # new geometries (code/eaai_gen_final_L.py), author decision option A
PRESETS = dict(test=dict(src_split="final_test", start=0, stop=200, edit_seed=3, case_salt=100, groups=("main", "challenge", "unseen"), main_rule="salted", dir_tmpl=NEW_TMPL),
               cal=dict(src_split="final_cal", start=0, stop=150, edit_seed=4, case_salt=200, groups=("main",), main_rule="salted", dir_tmpl=NEW_TMPL),
               smoke=dict(src_split="truss_test_audit", start=0, stop=3, edit_seed=1, case_salt=0, groups=("main", "challenge", "unseen"), main_rule="dev", dir_tmpl=DEV_TMPL))


def sha256(p):
    m = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): m.update(b)
    return m.hexdigest()


def geom_id(f):
    z = np.load(f); m = hashlib.sha1()
    for a in (z["beam_index"], z["member_index"], np.round(z["bc_mask_dof"]).astype(np.int8), np.round(z["pos"].astype(np.float64) * 1000).astype(np.int64)):
        a = np.ascontiguousarray(a); m.update(str(a.shape).encode()); m.update(a.tobytes())
    return m.hexdigest()[:16]


def element_vec(s, u):
    ef = L.element_forces(torch.tensor(u.reshape(-1, 6)), s)
    return np.concatenate([ef["truss_N"].double().reshape(-1).numpy(), L.basic_from_local_torch(ef["beam_local"]).double().numpy().reshape(-1)])


def fe_state(s, Fz, n_check, rs):
    """Unit-response labels for all cases + direct spot checks. Returns tN (C,Mt) f64, qb (C,Mb,6) f64, check dict."""
    dk = EL.deck(s.pos.numpy(), s.bc_mask_dof.numpy()); ld = np.flatnonzero(dk.loadable); n = s.pos.shape[0]
    assert np.abs(np.delete(Fz, ld, axis=1)).max(initial=0) == 0 and Fz.max() <= 0, "load off the loadable set or upward"
    fr = BL.free_dofs(s); lu = spla.splu(BL.assemble(s)[fr][:, fr].tocsc())
    F = np.zeros((len(ld), n, 6)); F[np.arange(len(ld)), ld, 2] = -1.0; F = F.reshape(len(ld), -1)[:, fr].T
    U = np.zeros((len(ld), 6 * n)); U[:, fr] = lu.solve(np.ascontiguousarray(F)).T
    H = np.array([element_vec(s, u) for u in U])                       # (n_ld, Mt + 6 Mb)
    Q = (-Fz[:, ld]) @ H; Mt = s.member_index.shape[1]
    assert np.isfinite(Q).all()
    K = BL.assemble(s)[fr][:, fr].tocsc(); dev = []
    for k in sorted(set(int(x) for x in rs.choice(len(Fz), min(n_check, len(Fz)), replace=False))):
        f = np.zeros((n, 6)); f[:, 2] = Fz[k]; u = np.zeros(6 * n); u[fr] = spla.spsolve(K, f.ravel()[fr]); d = element_vec(s, u)
        dev.append(dict(case=k, rel=float(np.abs(Q[k] - d).max() / np.abs(d).max())))
    return Q[:, :Mt], Q[:, Mt:].reshape(len(Fz), -1, 6), dict(n_loadable=int(len(ld)), checks=dev, max_rel=max((c["rel"] for c in dev), default=None))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--set", required=True, choices=list(PRESETS)); ap.add_argument("--root", default="/home/kewei/FEA")
    for k in ("src_split", "start", "stop", "edit_seed", "case_salt", "main_rule", "dir_tmpl"): ap.add_argument(f"--{k}", default=None)
    ap.add_argument("--fams", default=",".join(FAMS)); ap.add_argument("--n_check", type=int, default=3); ap.add_argument("--out", default="")
    ap.add_argument("--sealed", action="store_true"); ap.add_argument("--split_audit_ok", action="store_true")
    ap.add_argument("--check_dev", action="store_true", help="smoke only: compare main cases / labels with pilot_L/multiload/test_*.pkl")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args(); torch.set_num_threads(a.threads); t0 = time.time()
    cfg = dict(PRESETS[a.set])
    for k in ("src_split", "start", "stop", "edit_seed", "case_salt", "main_rule", "dir_tmpl"):
        if getattr(a, k) is not None: cfg[k] = type(cfg[k])(getattr(a, k)) if not isinstance(cfg[k], str) else getattr(a, k)
    if a.set in ("test", "cal") and not a.sealed: sys.exit("test / cal sets are written only with --sealed (sealed directory)")
    if a.sealed:
        if a.set == "smoke": sys.exit("smoke set is never sealed")
        if not a.split_audit_ok:
            sys.exit("REFUSED: --sealed needs --split_audit_ok (sources must have passed the split / overlap audit, "
                     "eaai_v1/audit/split_overlap_report.md and final_overlap.json).")
        out = a.out or str(SEAL.builder_access())
    else:
        out = a.out or f"{Y2R}/eaai_v1/data/{a.set}"
        assert not SEAL.is_sealed_path(out), "non-sealed build must not write into the sealed directory"
    os.makedirs(out, exist_ok=True)
    fams = [f for f in a.fams.split(",") if f]
    man = dict(set=a.set, cfg=cfg, root_param=a.root, created=time.strftime("%Y-%m-%d %H:%M:%S"), cmd=sys.argv, code_sha256=sha256(os.path.abspath(__file__)),
               loads_sha256=sha256(f"{Y2R}/code/eaai_loads_L.py"), out=out, sets={}, outputs={})
    n_fact = n_unit = n_lab = 0; geoms = set(); maxdev = 0.0
    for fam in fams:
        dirs = {tag: cfg["dir_tmpl"].format(root=a.root, fam=fam, ts=ts, split=cfg["src_split"]) for ts, tag in (("", "homog"), ("_het", "het"))}
        lists = {tag: sorted(glob.glob(f"{d}/*.npz"))[cfg["start"]:cfg["stop"]] for tag, d in dirs.items()}
        mans = {}
        for tag, d in dirs.items():
            mp = os.path.join(d, "manifest.jsonl")
            mans[tag] = {j["file"]: j for j in map(json.loads, open(mp))} if os.path.isfile(mp) else {}
        gids = {tag: [geom_id(f) for f in fl] for tag, fl in lists.items()}
        for ts, tag in (("", "homog"), ("_het", "het")):
            het = int(tag == "het"); other = "het" if tag == "homog" else "homog"; o_ix = {g: i for i, g in enumerate(gids[other])}
            rng = np.random.default_rng(cfg["edit_seed"]); G = []; mrows = []
            for pos_i, f in enumerate(lists[tag]):
                gi = cfg["start"] + pos_i
                b = B.load(f); e = int(rng.integers(b.beam_index.shape[1])); be = B.edited(b, e)
                dk = EL.deck(b.pos.numpy(), b.bc_mask_dof.numpy()); P_ref = EL.p_ref(dk, b.load_vec.numpy())
                tc = EL.all_test_cases(dk, P_ref, fam, gi, het, salt=cfg["case_salt"], main_rule=cfg["main_rule"])
                Fz, recs, grp = [], [], []
                for gname in cfg["groups"]:
                    Fz.append(tc[gname][0]); recs += tc[gname][1]; grp += [gname] * len(tc[gname][1])
                Fz = np.concatenate(Fz)
                kinds = [r["kind"] for r in recs]
                st, chk = {}, {}
                for name, s in (("edit", be), ("base", b)):
                    tN, qb, c = fe_state(s, Fz, a.n_check, np.random.default_rng([gi, FAMS.index(fam), het, 7, name == "edit"]))
                    st[name] = dict(Fz=Fz, tN=tN.astype(np.float32), qb=qb.astype(np.float32)); chk[name] = c
                    n_fact += 1; n_unit += c["n_loadable"]; n_lab += len(Fz); maxdev = max(maxdev, c["max_rel"] or 0.0)
                gid = gids[tag][pos_i]; geoms.add(gid); pj = o_ix.get(gid)
                mj = mans[tag].get(os.path.basename(f), {})
                if "geom_hash" in mj: assert mj["geom_hash"] == gid, (f, "manifest geometry hash differs")
                G.append(dict(file=f, e=e, P_ref=P_ref, kinds=kinds, params=recs, states=st, base_geom=gid, pair_id=mj.get("pair_id"), gen_seed=mj.get("seed"),
                              pair_file=lists[other][pj] if pj is not None else None, case_group=grp,
                              case_hash=EL.case_hash(Fz, recs), fe_check=chk))
                if mj.get("sha256"): assert mj["sha256"] == sha256(f), (f, "source file hash differs from generation manifest")
                mrows.append(dict(file=os.path.basename(f), index=gi, src_sha256=sha256(f), base_geom=gid, pair_id=mj.get("pair_id"), gen_seed=mj.get("seed"), pair_file=os.path.basename(lists[other][pj]) if pj is not None else None,
                                  pair_same_index=bool(pj == pos_i), edit_beam=e, P_ref=P_ref, n_cases=len(Fz), case_hash=G[-1]["case_hash"],
                                  n_loadable=chk["edit"]["n_loadable"], fe_check_max_rel={k: v["max_rel"] for k, v in chk.items()},
                                  cases=[dict(k=i, group=g_, **r) for i, (g_, r) in enumerate(zip(grp, recs))]))
            name = f"{a.set}_{tag}_{fam}.pkl"; p = os.path.join(out, name)
            import pickle
            pickle.dump(dict(meta=dict(doc=__doc__, cfg=cfg, groups=cfg["groups"], rand_kinds=EL.RAND_KINDS), graphs=G), open(p, "wb"))
            man["sets"][f"{tag}_{fam}"] = mrows; man["outputs"][name] = dict(sha256=sha256(p), bytes=os.path.getsize(p), n_graphs=len(G))
            print(name, len(G), f"fe max rel {max((r['fe_check_max_rel']['edit'] or 0) for r in mrows):.2e}", f"{time.time() - t0:.0f}s", flush=True)
    man["counts"] = dict(structure_instances=sum(len(v) for v in man["sets"].values()), base_geometries=len(geoms),
                         independent_fe_factorisations=n_fact, independent_fe_unit_solves=n_unit, derived_combined_labels=n_lab,
                         fe_spot_check_max_rel=maxdev)
    md = f"{Y2R}/eaai_v1/data_manifests"; os.makedirs(md, exist_ok=True)
    json.dump(man, open(f"{md}/{a.set}_manifest.json", "w"), indent=1, default=float)
    print(json.dumps(man["counts"]), flush=True)
    if a.check_dev:
        import pickle
        assert a.set == "smoke" and cfg["main_rule"] == "dev" and cfg["edit_seed"] == 1 and cfg["start"] == 0
        worst = 0.0
        for tag in ("homog", "het"):
            for fam in fams:
                S = pickle.load(open(f"{out}/smoke_{tag}_{fam}.pkl", "rb"))["graphs"]; T = pickle.load(open(f"{Y2R}/pilot_L/multiload/test_{tag}_{fam}.pkl", "rb"))["graphs"]
                for g, t in zip(S, T):
                    assert g["file"] == t["file"] and g["e"] == t["e"] and g["kinds"][:50] == list(t["kinds"]) and g["P_ref"] == t["P_ref"]
                    for stn in ("edit", "base"):
                        assert np.array_equal(g["states"][stn]["Fz"][:50], t["states"][stn]["Fz"]), (tag, fam, stn)
                        fl = lambda d, n: np.concatenate([d["tN"][:n].reshape(n, -1), d["qb"][:n].reshape(n, -1)], 1).astype(np.float64)
                        x, y = fl(g["states"][stn], 50), fl(t["states"][stn], 50)
                        worst = max(worst, float((np.abs(x - y).max(1) / np.abs(y).max(1)).max()))
        print(f"check_dev OK: files, edits, kinds, P_ref, Fz identical; labels max rel diff vs dev pickles {worst:.2e}", flush=True)
        man["check_dev"] = dict(ok=True, label_max_rel=worst); json.dump(man, open(f"{md}/{a.set}_manifest.json", "w"), indent=1, default=float)
    print(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
