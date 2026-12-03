"""EAAI v2: checks of a ds2 geometry split before it is used as an evaluation set (new file; eaai_final_checks_L.py is
imported, NOT edited). No model. Same checks as v1 package D, adapted to ds2:
  (a) overlap: geometry hash (connectivity + supports + pos at 1 mm) of every target file vs every npz of the allowed reference
      splits (truss_train and truss_test_audit of every sprint_x_* family dir under --root, minus the target itself), and
      near-duplicates (same topology, max |dpos| < 5 cm); within the target: each geometry exactly twice (homog + het)
  (b) distribution of the target vs truss_train (v1 compared against truss_test_final, which is SEALED for ds2 and never read);
      descriptors as v1 plus umax_true (true moduli), ds2_P_des, number of main members
  (c) FE checks per structure (v1 fe_check: null-space dimension, rigid z-rotation overlap, load compatibility, solve residual,
      stored labels vs an independent scipy solve) + ds2: dead labels vs FE of the dead vector, stored ds2_util_true recomputed
  (d) sha256 of every target file
Targets: --target dev (default; <root>/sprint_x_<fam>{,_het}/truss_test_audit) or train. The sealed targets final_test /
final_cal / truss_test_final are refused unless --sealed (NOT to be used before the v2 freeze; the generation agent already
audited the sealed splits from their generation-time manifests without opening them).
Outputs: eaai_v2/audit/final_checks_<target>{_smoke}.json

  python code/eaai2_final_checks_L.py --target dev [--n 20] [--root /home/kewei/FEA_ds2]
"""
import argparse, glob, hashlib, json, os, sys, time
from collections import defaultdict
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import eaai2_common_L as EC  # noqa: E402
import eaai_final_checks_L as F1  # noqa: E402  (ghash, topo, descr, fe_check, q5; main() guarded)

FAMS = ("vierendeel", "arch", "girder")
TARGETS = dict(dev="sprint_x_{fam}{ts}/truss_test_audit", train="sprint_x_{fam}{ts}/truss_train",
               final_test="eaai_final_{fam}{ts}/final_test", final_cal="eaai_final_{fam}{ts}/final_cal", test_final="sprint_x_{fam}{ts}/truss_test_final")
SEALED = ("final_test", "final_cal", "test_final")


def descr2(f):
    z = np.load(f); d = F1.descr(f)
    ut = z["ds2_util_true"].astype(float) if "ds2_util_true" in z.files else None
    d.update(umax_true=float(ut.max()) if ut is not None else np.nan, P_des=float(z["ds2_P_des"]) if "ds2_P_des" in z.files else np.nan,
             n_main=int(z["ds2_main_beam"].sum() + z["ds2_main_member"].sum()) if "ds2_main_beam" in z.files else -1)
    return d


def fe_check2(f, C):
    import types
    c = F1.fe_check(f); z = np.load(f)
    if "ds2_dead_load_vec" in z.files:
        b = C.load_npz(f); d = types.SimpleNamespace(**vars(b)); X = np.zeros((b.pos.shape[0], 3)); X[:, 2] = b.dead; d.load_vec = C.torch.tensor(X)
        tD, qD = C.fe(d); qs = z["ds2_dead_beam_basic"].astype(float)
        c["dead_label_rel"] = float(np.abs(qD.numpy() - qs).max() / np.abs(qs).max())
        c["util_true_field_rel"] = float(np.abs(C.util(b, b.tN, b.qb).numpy() - z["ds2_util_true"]).max() / z["ds2_util_true"].max())
    return c


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=EC.DS2_ROOT); ap.add_argument("--target", default="dev", choices=list(TARGETS))
    ap.add_argument("--n", type=int, default=None, help="first n files per (family, set) of the target (smoke)"); ap.add_argument("--sealed", action="store_true")
    A = ap.parse_args(); t0 = time.time()
    if A.target in SEALED and not A.sealed: raise SystemExit(f"--target {A.target} is a SEALED split: refused without --sealed")
    if A.sealed:
        import eaai2_freeze_L as FR
        FR.require_freeze()                        # author-approved FREEZE_v2.json
    import eaai2_evalcore_L as C
    C.init("true")
    tgt = {(fam, ts): sorted(glob.glob(f"{A.root}/" + TARGETS[A.target].format(fam=fam, ts=ts) + "/*.npz"))[:A.n] for fam in FAMS for ts in ("", "_het")}
    for v in tgt.values():
        for f in v: EC.guard_v2(f, A.sealed)
    ref_splits = [s for s in ("truss_train", "truss_test_audit") if not TARGETS[A.target].endswith(s)]
    ref = [f for s in ref_splits for f in sorted(glob.glob(f"{A.root}/sprint_x_*/{s}/*.npz"))]
    eh, etopo = defaultdict(list), defaultdict(list)
    for f in ref:
        z = np.load(f); eh[F1.ghash(z)].append(f)
        fam = next((x for x in FAMS if f"/sprint_x_{x}" in f), None)
        if fam and "_het/" not in f: etopo[(fam, F1.topo(z))].append((f, z["pos"].astype(np.float64)))
    ov, newh = {}, defaultdict(list)
    for (fam, ts), fl in tgt.items():
        hits, near = [], []
        for f in fl:
            z = np.load(f); g = F1.ghash(z); newh[g].append(f)
            if g in eh: hits.append((f, eh[g][:2]))
            P = z["pos"].astype(np.float64)
            for f2, P2 in etopo.get((fam, F1.topo(z)), []):
                if float(np.abs(P2 - P).max()) < 0.05: near.append((f, f2))
        ov[f"{fam}{ts}"] = dict(n=len(fl), hash_overlap=len(hits), examples=hits[:3], near_duplicates=len(near), near_examples=near[:3])
    within = dict(n_distinct=len(newh), groups_not_size2=sum(len(v) != 2 for v in newh.values()) if A.n is None else "n/a (subset)")
    D = {}
    for key, fl in list(tgt.items()) + [((fam, ts + "/train_ref"), sorted(glob.glob(f"{A.root}/sprint_x_{fam}{ts}/truss_train/*.npz"))[::10]) for fam in FAMS for ts in ("", "_het")]:
        rows = [descr2(f) for f in fl]; D[key[0] + key[1]] = {k: F1.q5([r[k] for r in rows]) for k in rows[0]} | {"n": len(rows)}
    FE, agg = {}, defaultdict(list)
    for (fam, ts), fl in tgt.items():
        for f in fl:
            c = fe_check2(f, C); FE[os.path.relpath(f, A.root)] = c
            for k, v in c.items():
                if isinstance(v, (int, float)): agg[(fam + ts, k)].append(v)
    S = {}
    for (g, k), v in agg.items(): S.setdefault(g, {})[k] = dict(min=float(np.min(v)), median=float(np.median(v)), max=float(np.max(v)))
    hashes = {os.path.relpath(f, A.root): EC.sha256_file(f) for v in tgt.values() for f in v}
    out = os.path.join(EC.EAAI2, "audit"); os.makedirs(out, exist_ok=True)
    res = dict(doc=__doc__, root=A.root, target=A.target, reference_splits=ref_splits, n_reference=len(ref), overlap=ov, within=within,
               distribution=D, fe_summary=S, sha256=hashes, wall_s=time.time() - t0, time=EC.now())
    p = os.path.join(out, f"final_checks_{A.target}{'_n' + str(A.n) if A.n else ''}.json"); json.dump(res, open(p, "w"), indent=1, default=float)
    print(json.dumps(dict(overlap={k: (v["hash_overlap"], v["near_duplicates"]) for k, v in ov.items()}, within=within,
                          fe={g: {k: f"{s[k]['max']:.1e}" for k in ("null_dim", "label_beam_rel", "dead_label_rel", "util_true_field_rel", "solve_resid") if k in s} for g, s in S.items()}), indent=0))
    print("saved", p, f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
