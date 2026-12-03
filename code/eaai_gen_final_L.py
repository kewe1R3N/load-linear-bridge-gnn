"""EAAI v1 package D: NEW base geometries for the final test and final calibration sets (author decision, option A).
  python code/eaai_gen_final_L.py [--root /home/kewei/FEA] [--smoke]
Generator (verified, see eaai_v1/audit/regen_check.json, regen_seedmap.json): unchanged
  homog : /home/kewei/GeoPhysicsMAE/structfm/physics/gen_{vierendeel,arch,girder}.generate_one(seed)
  het   : code/gen_het.generate_one_het(fam, seed)   (same seed -> same geometry and load; sections from default_rng([seed, 7]))
Same parameter distributions as the existing corpora (default arguments: ood=False, band=None, tol=1e-3).
Seed ranges (never used before; see D_NOTES): final_test 7_000_000_000 + k, final_cal 7_100_000_000 + k, k = 0, 1, ...;
the same seeds for the three families (as in the original corpora: each family has its own generator).
Acceptance rule (fixed before generation): seeds in increasing order; a seed is ACCEPTED iff the original
generate_one(seed) returns a sample (its own gates: analysis succeeds, finite rel_resid <= 1e-3, max|u| <= 10 m) AND
generate_one_het(fam, seed) returns a sample (its section-redraw gates, <= 50 attempts). First 200 (test) / 150 (cal)
accepted seeds are kept; attempt cap n * CAP[fam] as the original drivers. Every rejected seed is recorded with reason.
No other selection criterion.
Output (refuses to overwrite): <root>/eaai_final_<fam>/<split>/truss_<k:05d>.npz (homog) and
<root>/eaai_final_<fam>_het/<split>/truss_<k:05d>.npz (het) -- both written from the SAME seed, so file k pairs by
construction; plus <split>/manifest.jsonl in each dir (seed, pair_id, geometry hash, sha256, generator meta) and
eaai_v1/data_manifests/final_generation.json (all seeds, rejections, hashes, code hashes).
Directory names do not match any existing glob (sprint_x_*).
"""
import argparse, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, "/home/kewei/GeoPhysicsMAE/structfm/physics")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
Y2R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPLITS = {"final_test": (7_000_000_000, 200), "final_cal": (7_100_000_000, 150)}
CAP = {"vierendeel": 4, "arch": 5, "girder": 6}
FAMS = ("vierendeel", "arch", "girder")


def sha256(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def geom_hash(s):
    m = hashlib.sha1()
    for a in (s["beam_index"], s["member_index"], np.round(s["bc_mask_dof"]).astype(np.int8), np.round(np.asarray(s["pos"], np.float64) * 1000).astype(np.int64)):
        a = np.ascontiguousarray(a); m.update(str(a.shape).encode()); m.update(a.tobytes())
    return m.hexdigest()[:16]


def why_rejected(m, seed):
    nodes, nt, beams, trusses, supports, loads, E, G, sec, meta = m._build_topology(np.random.default_rng(seed))
    out = m._solve(nodes, beams, trusses, supports, loads, E, G, sec)
    if out is None: return dict(reason="original: analysis failure")
    u, th, bef_g, bef_l, Rs, Nax = out
    rel, _ = m._nodal_residual(nodes, beams, trusses, supports, loads, bef_g, Nax)
    if not np.isfinite(rel) or rel > 1e-3: return dict(reason="original: rel_resid", rel_resid=float(rel))
    if np.abs(u).max() > 10.0: return dict(reason="original: max|u| > 10 m", max_abs_u=float(np.abs(u).max()))
    return dict(reason="original: unknown")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", default="/home/kewei/FEA"); ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--fams", default=",".join(FAMS))
    a = ap.parse_args(); t0 = time.time()
    import gen_vierendeel, gen_arch, gen_girder, gen_het
    MOD = {"vierendeel": gen_vierendeel, "arch": gen_arch, "girder": gen_girder}
    prefix = "eaai_final_smoke" if a.smoke else "eaai_final"
    rec = dict(doc=__doc__, created=time.strftime("%Y-%m-%d %H:%M:%S"), cmd=sys.argv, root=a.root, prefix=prefix,
               code_sha256={p: sha256(p) for p in (os.path.abspath(__file__), f"{Y2R}/code/gen_het.py",
                                                    *[f"/home/kewei/GeoPhysicsMAE/structfm/physics/gen_{f}.py" for f in FAMS])},
               splits={k: dict(seed0=v[0], n=v[1]) for k, v in SPLITS.items()}, families={})
    for fam in a.fams.split(","):
        m = MOD[fam]; rec["families"][fam] = {}
        for split, (seed0, n) in SPLITS.items():
            if a.smoke: n = 3
            dh = Path(f"{a.root}/{prefix}_{fam}/{split}"); dx = Path(f"{a.root}/{prefix}_{fam}_het/{split}")
            for d in (dh, dx):
                if d.exists() and any(d.iterdir()): sys.exit(f"REFUSED: {d} exists and is not empty")
                d.mkdir(parents=True, exist_ok=True)
            saved = att = 0; seed = seed0; acc, rej, manh, manx = [], [], [], []
            while saved < n and att < n * CAP[fam]:
                s = seed; seed += 1; att += 1
                r = m.generate_one(s)
                if r is None:
                    rej.append(dict(seed=s, **why_rejected(m, s))); continue
                try:
                    rx = gen_het.generate_one_het(fam, s)
                except RuntimeError as e:
                    rej.append(dict(seed=s, reason=f"het: {e}")); continue
                if rx is None:
                    rej.append(dict(seed=s, reason="het: original generate_one rejected inside generate_one_het")); continue
                sh, meta_h = r; sx, meta_x = rx
                gh, gx = geom_hash(sh), geom_hash(sx)
                same_inputs = all(np.array_equal(sh[k], sx[k]) for k in ("pos", "load_vec", "bc_mask_dof", "beam_index", "member_index"))
                assert gh == gx and same_inputs, (fam, s, "het geometry differs from homog")
                fn = f"truss_{saved:05d}.npz"; pid = f"EF-{fam}-{split}-{saved:05d}"
                np.savez_compressed(dh / fn, **sh); np.savez_compressed(dx / fn, **sx)
                for man, d, meta in ((manh, dh, meta_h), (manx, dx, meta_x)):
                    man.append(dict(file=fn, seed=s, pair_id=pid, geom_hash=gh, sha256=sha256(d / fn),
                                    meta={k: (v if isinstance(v, (int, float, str, bool, dict, list)) or v is None else float(v)) for k, v in meta.items()}))
                acc.append(dict(file=fn, seed=s, pair_id=pid, geom_hash=gh, sha256_homog=manh[-1]["sha256"], sha256_het=manx[-1]["sha256"]))
                saved += 1
            for man, d in ((manh, dh), (manx, dx)):
                with open(d / "manifest.jsonl", "w") as f:
                    for x in man: f.write(json.dumps(x, default=float) + "\n")
            rec["families"][fam][split] = dict(n_target=n, n_accepted=saved, attempts=att, last_seed=seed - 1, accepted=acc, rejected=rej,
                                               dir_homog=str(dh), dir_het=str(dx))
            print(fam, split, f"accepted {saved}/{n} attempts {att} rejected {len(rej)}", {r_["reason"] for r_ in rej}, f"{time.time() - t0:.0f}s", flush=True)
            assert saved == n, "attempt cap reached"
    out = f"{Y2R}/eaai_v1/data_manifests/final_generation{'_smoke' if a.smoke else ''}.json"
    os.makedirs(os.path.dirname(out), exist_ok=True); json.dump(rec, open(out, "w"), indent=1, default=float); print("written", out)


if __name__ == "__main__":
    main()
