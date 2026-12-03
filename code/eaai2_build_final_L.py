"""EAAI v2 builder of the FINAL TEST and CALIBRATION case sets for ds2 (new file; eaai_build_final_L.py is NOT edited).
Exact FE only, no learned model. Same rules as v1 (eaai_build_final_L) with the ds2 load conventions:

  presets
    test   : <root>/eaai_final_<fam>{,_het}/final_test [0:200], edit seed 3, case salt 100, main rule 'salted'
             (eaai_loads_L.case_seed(i, fam, het, 'main', 100)), groups main + dead + dlsw + d13 + challenge + unseen + hl93
    cal    : <root>/eaai_final_<fam>{,_het}/final_cal [0:150], edit seed 4, case salt 200, groups main + dead + dlsw + hl93
    dryrun : <root>/sprint_x_<fam>{,_het}/truss_test_audit [0:--stop (default 4)] (DEVELOPMENT data), edit seed 3, salt 100,
             salted main rule and the test groups -> eaai_v2/data/dryrun_final/ (tests the sealed-set code path on dev files)
  shared   : design-tied magnitudes (0.3-1.3 x ds2_P_des), the structure's own dead load (uz-restrained parts zeroed), edit =
             one MAIN beam I_y, I_z, J x 2 (A kept; W x sqrt(2) applied by the evaluators), drawn by default_rng(edit seed) per
             (set, family) in file order (--edit_pool main), states edit + base, labels by build_multiload_L.fe_multi (float32),
             spot check of --n_check cases per state by a fresh assembly + spsolve, base geometry id per structure (pairing of
             homog / het by geometry, not by file name), case hash per structure; manifest with sha256 of sources and outputs.
SEALING: the test / cal presets refuse to run unless BOTH --sealed and --split_audit_ok are given AND eaai2_freeze_L.require_freeze()
passes (author-approved eaai_v2/protocol/FREEZE_v2.json, listed checkpoint hashes match) (NOT to be used before the
v2 freeze); their output goes to eaai_v2/data/sealed/. Nothing here was run on sealed data.

  python code/eaai2_build_final_L.py --set dryrun [--stop 4] [--nproc 4]
  python code/eaai2_build_final_L.py --set test --sealed --split_audit_ok     (NOT RUN)
"""
import argparse, glob, json, os, pickle, sys, time, types
from multiprocessing import Pool
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import eaai2_common_L as EC  # noqa: E402
import eaai2_build_dev_L as BD  # noqa: E402

FAMS = ("vierendeel", "arch", "girder")
DEV_TMPL = "{root}/sprint_x_{fam}{ts}/{split}"
NEW_TMPL = "{root}/eaai_final_{fam}{ts}/{split}"
TEST_GROUPS = "main,dead,dlsw,d13,challenge,unseen,hl93"
PRESETS = dict(test=dict(split="final_test", start=0, stop=200, edit_seed=3, case_salt=100, groups=TEST_GROUPS, tmpl=NEW_TMPL, sealed=True),
               cal=dict(split="final_cal", start=0, stop=150, edit_seed=4, case_salt=200, groups="main,dead,dlsw,hl93", tmpl=NEW_TMPL, sealed=True),
               dryrun=dict(split="truss_test_audit", start=0, stop=4, edit_seed=3, case_salt=100, groups=TEST_GROUPS, tmpl=DEV_TMPL, sealed=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", required=True, choices=list(PRESETS)); ap.add_argument("--root", default=EC.DS2_ROOT)
    ap.add_argument("--stop", type=int, default=None); ap.add_argument("--nproc", type=int, default=4); ap.add_argument("--out", default=None)
    ap.add_argument("--n_check", type=int, default=3); ap.add_argument("--sealed", action="store_true"); ap.add_argument("--split_audit_ok", action="store_true")
    A = ap.parse_args(); P = dict(PRESETS[A.set])
    if P["sealed"] and not (A.sealed and A.split_audit_ok):
        raise SystemExit(f"--set {A.set} builds a SEALED set: requires --sealed and --split_audit_ok (not before the v2 freeze)")
    if P["sealed"]:
        import eaai2_freeze_L as FR
        FR.require_freeze()                        # author-approved FREEZE_v2.json with matching checkpoint hashes
    assert A.nproc <= 6
    out = A.out or os.path.join(EC.EAAI2, "data", "sealed" if P["sealed"] else "dryrun_final"); os.makedirs(out, exist_ok=True)
    stop = A.stop if A.stop is not None else P["stop"]
    opts = types.SimpleNamespace(mag="design", dead="real", dead_supports="zero", groups=P["groups"], hl93_K=12, edit_pool="main", edit_w="sqrt2",
                                 main_rule="salted", case_salt=P["case_salt"], n_check=A.n_check)
    t0 = time.time(); man = dict(set=A.set, preset=P, stop=stop, root=A.root, created=EC.now(), code_sha256=EC.code_hashes(), sources={}, outputs={}, groups={})
    import eaai2_loads_L as V2
    for hs in ("homog", "het"):
        ts = "" if hs == "homog" else "_het"
        for fam in FAMS:
            d = P["tmpl"].format(root=A.root, fam=fam, ts=ts, split=P["split"]); EC.guard_v2(d, P["sealed"] and A.sealed)
            files = sorted(glob.glob(f"{d}/*.npz"))[P["start"]:stop]
            rng = np.random.default_rng(P["edit_seed"]); es = []
            for f in files:
                zz = np.load(f); es.append(V2.edit_draw(rng, types.SimpleNamespace(beam_index=zz["beam_index"]), opts, zz["ds2_main_beam"]))
            jobs = [(f, P["start"] + i, fam, int(hs == "het"), e, opts) for i, (f, e) in enumerate(zip(files, es))]
            with Pool(A.nproc) as pool: G = pool.map(BD.job, jobs)
            name = f"{A.set}_{hs}_{fam}.pkl"
            meta = dict(doc=__doc__, set=A.set, family=fam, variant=hs, source=d, start=P["start"], stop=stop, edit_seed=P["edit_seed"], edit_pool="main",
                        edit_w="sqrt2", case_salt=P["case_salt"], main_rule="salted", groups=P["groups"], mag="design", dead="real", created=EC.now())
            for g in G: g["set"], g["fam"] = hs, fam
            pickle.dump(dict(meta=meta, graphs=G), open(os.path.join(out, name), "wb"))
            man["sources"].update({os.path.relpath(f, A.root): EC.sha256_file(f) for f in files})
            man["outputs"][name] = EC.sha256_file(os.path.join(out, name))
            man["groups"][name] = dict(n=len(G), n_cases_per_state=[len(g["kinds"]) for g in G], base_geoms=[g["base_geom"] for g in G],
                                       case_hashes=[g["case_hash"] for g in G], fe_check_max_rel=max(g.get("fe_check_max_rel", 0.0) for g in G))
            print(name, len(G), f"{time.time() - t0:.0f}s", flush=True)
    # pairing homog / het by base geometry
    pairs = {}
    for fam in FAMS:
        h = man["groups"][f"{A.set}_homog_{fam}.pkl"]["base_geoms"]; e = man["groups"][f"{A.set}_het_{fam}.pkl"]["base_geoms"]
        pairs[fam] = dict(n_homog=len(h), n_het=len(e), paired_by_geometry=len(set(h) & set(e)), paired_by_index=sum(a == b for a, b in zip(h, e)))
    man["pairing"] = pairs; man["wall_s"] = time.time() - t0
    json.dump(man, open(os.path.join(out, f"{A.set}_manifest.json"), "w"), indent=1)
    print(json.dumps(pairs), flush=True)


if __name__ == "__main__":
    main()
