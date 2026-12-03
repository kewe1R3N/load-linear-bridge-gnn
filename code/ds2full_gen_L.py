"""ds2 FULL regeneration driver -> /home/kewei/FEA_ds2 (new root; /home/kewei/FEA untouched).

Layout (mirrors /home/kewei/FEA and code/eaai_gen_final_L.py):
  sprint_x_<fam>{,_het}/truss_train (1500), truss_test_audit (400), truss_test_final (250)   [manifest.jsonl in the _het dirs, as before]
  eaai_final_<fam>{,_het}/final_test (200), final_cal (150)                                   [manifest.jsonl in both, as eaai_gen_final_L]
  MANIFEST/<fam>_<split>.json (seeds, accepted / rejected with reasons, per-file SHA-256 and content hash, geometry hash, pair ids,
  timings, generator code SHA-256), MANIFEST/code_sha256.json, MANIFEST/SEALED_README.md
Generators (frozen; SHA-256 recorded): arch = ds2full_arch_L (ds2_arch_L + steel cap + het deflection repair); girder =
  ds2full_girder_L (ds2_girder_L zoned + rho_flb lower-bound fix; code version v2, girder regenerated); vierendeel = ds2_vier_L.
  ds2 key set unchanged. Code versions: MANIFEST/code_sha256.json (v1: arch, vierendeel), code_sha256_v2.json (v2: girder).
Seeds (new, disjoint from every earlier range: corpora 1e5 / 3e5 / 5e5, sealed 7.0e9 / 7.1e9, arch2 8.19e9 / 9.19e9, gv20 9.20e9 /
  9.21e9, ds2 pilot 9.30-9.32e9): seed = FAM_BASE[fam] + SPLIT_OFF[split] + k, k = 0, 1, ...
  FAM_BASE arch 9_400_000_000, girder 9_500_000_000, vierendeel 9_600_000_000; SPLIT_OFF train 0, test_audit 1e7, test_final 2e7,
  final_test 3e7, final_cal 4e7.
Acceptance rule (fixed before generation, as all earlier drivers): seeds in increasing order; a seed is accepted iff the
  homogeneous design, its sample gates, the heterogeneous variant (repair) and its gates all succeed (arch: and both designs pass
  the steel cap); the first n accepted seeds are kept, file index = acceptance order, homog and het file k from the same seed.
  Attempt cap 3 n per split. No other selection.
Resumable and deterministic per seed: each seed is computed once into <root>/_staging/<fam>/<split>/<seed>{.json,_h.npz,_x.npz}
  (OMP_NUM_THREADS=1); assembly moves the staged files of the accepted seeds into place and never overwrites a non-empty split dir.
Sealed splits (truss_test_final, final_test, final_cal): only the generator's own acceptance checks are applied; the staging
  record of a sealed seed holds status / reason / timings / hashes only (no design summary); nothing reads them afterwards except
  for file counts, sizes and SHA-256.
usage: ds2full_gen_L.py [--nproc 24] [--fams arch,girder,vierendeel] [--splits ...] [--assemble_only]
"""
import argparse, glob, hashlib, json, os, sys, time
os.environ["OMP_NUM_THREADS"] = "1"; os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import scipy.sparse.linalg as _spla
_eigsh_orig = _spla.eigsh


def _eigsh_det(A, k=6, M=None, sigma=None, which="LM", v0=None, **kw):
    """Determinism: ARPACK's default random start vector depends on the call history of the process; use a fixed start
    vector (a function of the problem size only). Eigenvalues are unaffected beyond the solver tolerance."""
    if v0 is None: v0 = np.random.default_rng(20261115).standard_normal(A.shape[0])
    return _eigsh_orig(A, k, M, sigma, which, v0=v0, **kw)


_spla.eigsh = _eigsh_det                                                        # arch19_fe_L.FE.buckle calls spla.eigsh

ROOT = "/home/kewei/FEA_ds2"; STAGE = f"{ROOT}/_staging"; CODE = os.path.dirname(os.path.abspath(__file__))
FAM_BASE = {"arch": 9_400_000_000, "girder": 9_500_000_000, "vierendeel": 9_600_000_000}
SPLITS = {"truss_train": (0, 1500), "truss_test_audit": (10_000_000, 400), "truss_test_final": (20_000_000, 250),
          "final_test": (30_000_000, 200), "final_cal": (40_000_000, 150)}
SEALED = ("truss_test_final", "final_test", "final_cal")
MARGIN = {"arch": 1.12, "girder": 1.03, "vierendeel": 1.03}


def outdirs(fam, split):
    top = f"sprint_x_{fam}" if split.startswith("truss_") else f"eaai_final_{fam}"
    return f"{ROOT}/{top}/{split}", f"{ROOT}/{top}_het/{split}"


def sha256f(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def content_hash(s):
    h = hashlib.sha256()
    for k in sorted(s):
        a = np.ascontiguousarray(np.asarray(s[k])); h.update(k.encode()); h.update(str(a.dtype).encode()); h.update(str(a.shape).encode())
        h.update(a.tobytes() if a.dtype.kind != "U" else str(a).encode())
    return h.hexdigest()


def geom_hash(s):                                                               # eaai_gen_final_L.geom_hash
    m = hashlib.sha1()
    for a in (s["beam_index"], s["member_index"], np.round(s["bc_mask_dof"]).astype(np.int8), np.round(np.asarray(s["pos"], np.float64) * 1000).astype(np.int64)):
        a = np.ascontiguousarray(a); m.update(str(a.shape).encode()); m.update(a.tobytes())
    return m.hexdigest()[:16]


def gen_fns(fam):
    if fam == "arch":
        import ds2full_arch_L as M; return M.design, M.build, M.het
    if fam == "vierendeel":
        import ds2_vier_L as M; return M.design, M.build, M.het
    import ds2full_girder_L as M                                               # v2: rho_flb bug fix (girder only)
    return M.design, M.build, M.het


def job(args):
    fam, split, seed = args; d = f"{STAGE}/{fam}/{split}"; js = f"{d}/{seed}.json"
    if os.path.exists(js): return fam, split, seed, "cached"
    os.makedirs(d, exist_ok=True); design, build, het = gen_fns(fam); t0 = time.time(); rec = dict(seed=seed, fam=fam, split=split)
    try:
        base, why = design(seed); rec["t_design"] = time.time() - t0
        if base is None: rec.update(status="rejected", reason=f"design: {why}")
        else:
            h = build(seed, base, "homog")
            if h is None: rec.update(status="rejected", reason="homog sample gate")
            elif h == "cap": rec.update(status="rejected", reason="steel cap (homog)")
            else:
                t1 = time.time(); x, att = het(seed, base); rec.update(t_het=time.time() - t1, het_attempts=att)
                if x is None: rec.update(status="rejected", reason="het repair / gate failed")
                elif x == "cap": rec.update(status="rejected", reason="steel cap (het)")
                else:
                    sh, sx = h[0], x[0]; gh, gx = geom_hash(sh), geom_hash(sx)
                    same = all(np.array_equal(sh[k], sx[k]) for k in ("pos", "load_vec", "bc_mask_dof", "beam_index", "member_index"))
                    if gh != gx or not same: rec.update(status="rejected", reason="het geometry differs from homog (assertion)")
                    else:
                        np.savez_compressed(f"{d}/{seed}_h.npz", **sh); np.savez_compressed(f"{d}/{seed}_x.npz", **sx)
                        rec.update(status="ok", geom_hash=gh, content_homog=content_hash(sh), content_het=content_hash(sx))
                        if split not in SEALED:                                 # design summaries only for non-sealed splits
                            mh, mx = h[1], x[1]
                            rec.update(span=mh["params"]["span"], steel_homog=mh["steel_kg_m2"], steel_het=mx["steel_kg_m2"],
                                       het_logratio=mx.get("logratio_std_beams"))
    except Exception as ex:
        rec.update(status="rejected", reason=f"exception {type(ex).__name__}: {ex}")
    rec["t_total"] = time.time() - t0
    json.dump(rec, open(js + ".tmp", "w"), default=float); os.replace(js + ".tmp", js)
    return fam, split, seed, rec["status"]


def staged(fam, split):
    s0, n = SPLITS[split]; base = FAM_BASE[fam] + s0; out = {}
    for f in glob.glob(f"{STAGE}/{fam}/{split}/*.json"):
        r = json.load(open(f)); out[r["seed"]] = r
    return base, n, out


def need(fam, split):
    """Seeds still to compute so that the seed-ordered prefix contains n accepted seeds (+ margin estimate)."""
    base, n, st = staged(fam, split); acc = 0; k = 0
    while acc < n and k < 3 * n:
        r = st.get(base + k)
        if r is None: break
        acc += r["status"] == "ok"; k += 1
    if acc >= n or k >= 3 * n: return []
    left = n - acc; nxt = int(left * MARGIN[fam]) + 8
    return [(fam, split, base + j) for j in range(k, min(3 * n, k + nxt)) if (base + j) not in st]


def code_hashes():
    import importlib
    for fam in FAM_BASE: gen_fns(fam)
    mods = sorted({os.path.abspath(m.__file__) for m in list(sys.modules.values()) if getattr(m, "__file__", None) and
                   os.path.abspath(m.__file__).endswith(".py") and os.path.isfile(m.__file__) and
                   (os.path.abspath(m.__file__).startswith(CODE) or "/structfm/physics/" in os.path.abspath(m.__file__))})
    return {p: sha256f(p) for p in mods}                                        # every generator module actually imported (frozen set)


def snapshot_ds2():
    return {p: sha256f(p) for p in sorted(glob.glob(f"{CODE}/ds2_*_L.py") + glob.glob(f"{CODE}/ds2full_*_L.py"))}


def assemble(fam, split):
    base, n, st = staged(fam, split); dh, dx = outdirs(fam, split)
    for d in (dh, dx):
        if os.path.isdir(d) and any(os.scandir(d)): return f"exists, skipped: {d}"
    acc, rej = [], []; k = 0
    while len(acc) < n and k < 3 * n:
        r = st[base + k]; k += 1
        (acc if r["status"] == "ok" else rej).append(r)
    assert len(acc) == n, (fam, split, "not enough accepted", len(acc))
    os.makedirs(dh, exist_ok=True); os.makedirs(dx, exist_ok=True); sd = f"{STAGE}/{fam}/{split}"; files = []; manh, manx = [], []
    tag = {"truss_train": "TR", "truss_test_audit": "TA", "truss_test_final": "TF", "final_test": "FT", "final_cal": "FC"}[split]
    for i, r in enumerate(acc):
        fn = f"truss_{i:05d}.npz"; pid = f"DS2-{fam}-{tag}-{i:05d}"
        os.replace(f"{sd}/{r['seed']}_h.npz", f"{dh}/{fn}"); os.replace(f"{sd}/{r['seed']}_x.npz", f"{dx}/{fn}")
        e = dict(file=fn, seed=r["seed"], pair_id=pid, geom_hash=r["geom_hash"], sha256_homog=sha256f(f"{dh}/{fn}"), sha256_het=sha256f(f"{dx}/{fn}"),
                 content_homog=r["content_homog"], content_het=r["content_het"], bytes_homog=os.path.getsize(f"{dh}/{fn}"), bytes_het=os.path.getsize(f"{dx}/{fn}"))
        files.append(e)
        manh.append(dict(file=fn, seed=r["seed"], pair_id=pid, geom_hash=r["geom_hash"], sha256=e["sha256_homog"]))
        manx.append(dict(file=fn, seed=r["seed"], pair_id=pid, geom_hash=r["geom_hash"], sha256=e["sha256_het"]))
    for man, d, write in ((manh, dh, split in ("final_test", "final_cal")), (manx, dx, True)):
        if write:
            with open(f"{d}/manifest.jsonl", "w") as f:
                for x in man: f.write(json.dumps(x) + "\n")
    rec = dict(family=fam, split=split, sealed=split in SEALED, n_target=n, n_accepted=len(acc), attempts=k, seed_first=base, seed_last=base + k - 1,
               dir_homog=dh, dir_het=dx, files=files, rejected=[dict(seed=r["seed"], reason=r["reason"]) for r in rej],
               t_total_s=sum(r.get("t_total", 0) for r in acc + rej), t_accepted_median_s=float(np.median([r["t_total"] for r in acc])),
               t_max_s=float(max(r["t_total"] for r in acc + rej)), assembled=time.strftime("%Y-%m-%d %H:%M:%S"))
    if split not in SEALED:
        rec["design_summary"] = [dict(seed=r["seed"], span=r.get("span"), steel_homog=r.get("steel_homog"), steel_het=r.get("steel_het"), het_logratio=r.get("het_logratio")) for r in acc]
    os.makedirs(f"{ROOT}/MANIFEST", exist_ok=True); json.dump(rec, open(f"{ROOT}/MANIFEST/{fam}_{split}.json", "w"), indent=1, default=float)
    return f"assembled {len(acc)} (attempts {k}, rejected {len(rej)})"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--nproc", type=int, default=24); ap.add_argument("--fams", default="arch,vierendeel,girder")
    ap.add_argument("--splits", default=",".join(SPLITS)); ap.add_argument("--assemble_only", action="store_true")
    ap.add_argument("--code_version", default="v1", help="v1 = first run (arch, vierendeel); v2 = girder regenerated with ds2full_girder_L")
    a = ap.parse_args(); fams = a.fams.split(","); splits = a.splits.split(","); t0 = time.time()
    os.makedirs(f"{ROOT}/MANIFEST", exist_ok=True)
    ch = f"{ROOT}/MANIFEST/code_sha256.json" if a.code_version == "v1" else f"{ROOT}/MANIFEST/code_sha256_{a.code_version}.json"; hashes = code_hashes()
    if os.path.exists(ch):
        old = json.load(open(ch))["files"]; diff = {k for k in set(old) | set(hashes) if old.get(k) != hashes.get(k)}
        assert not diff, f"generator code changed since the first run: {sorted(diff)}"
    else:
        json.dump(dict(created=time.strftime("%Y-%m-%d %H:%M:%S"), code_version=a.code_version, families=fams, files=hashes, ds2_snapshot_at_start=snapshot_ds2(), doc=__doc__), open(ch, "w"), indent=1)
    if not a.assemble_only:
        with Pool(a.nproc, maxtasksperchild=50) as P:
            rnd = 0
            while True:
                jobs = [j for fam in fams for sp in splits for j in need(fam, sp)]
                if not jobs: break
                rnd += 1; jobs.sort(key=lambda j: (0 if j[0] == "arch" else 1 if j[0] == "vierendeel" else 2, j[2]))
                done = 0
                for fam, sp, seed, status in P.imap_unordered(job, jobs, chunksize=1):
                    done += 1
                    if done % 200 == 0 or done == len(jobs): print(f"round {rnd}: {done}/{len(jobs)} ({time.time() - t0:.0f}s)", flush=True)
    for fam in fams:
        for sp in splits: print(fam, sp, assemble(fam, sp), flush=True)
    print(f"total {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
