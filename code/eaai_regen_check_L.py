"""EAAI v1 package D: provenance / reproduction check of the existing corpora (read-only; nothing written under /home/kewei/FEA).
  python code/eaai_regen_check_L.py [--fams vierendeel,arch,girder] [--splits truss_test_final,truss_test_audit,truss_train]
                                    [--sets homog,het] [--limit N] [--out eaai_v1/audit/regen_check.json]
Re-runs, IN MEMORY, the corpus drivers' seed loop
  homog : structfm/physics/gen_{fam}_corpus.py   (seed0: train 100000, audit 300000, final 500000; cap n*4 / n*5 / n*6;
          accept = gen_{fam}.generate_one(seed) is not None; file truss_{saved:05d})
  het   : code/gen_het_corpus.py + code/gen_het.generate_one_het (same seeds, caps, acceptance by the original generate_one)
and compares every regenerated sample with the file on disk: per key exact equality, else max |diff| / max |disk|.
Records the accepted seed of every file index (so the seed of every existing file is known).
"""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, "/home/kewei/GeoPhysicsMAE/structfm/physics")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
Y2R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPLITS = {"truss_train": (100_000, 1500), "truss_test_audit": (300_000, 400), "truss_test_final": (500_000, 250)}
CAP = {"vierendeel": 4, "arch": 5, "girder": 6}


DISP = ("y", "theta")
LABEL = ("member_N", "beam_basic", "beam_endpoint_forces", "beam_endpoint_forces_local")


def group(k):
    return "disp" if k in DISP else ("label" if k in LABEL else "input")


def compare(sample, path):
    z = np.load(path); keys_d, keys_s = set(z.files), set(sample)
    out = dict(keys_equal=keys_d == keys_s, exact=True, max_rel=0.0, worst_key=None, input_exact=True, rel=dict(input=0.0, label=0.0, disp=0.0))
    for k in sorted(keys_d & keys_s):
        a, b = np.asarray(sample[k]), z[k]
        if a.shape != b.shape or a.dtype != b.dtype:
            out.update(exact=False, max_rel=float("inf"), worst_key=f"{k}: shape/dtype {a.shape}{a.dtype} vs {b.shape}{b.dtype}"); return out
        if not np.array_equal(a, b):
            out["exact"] = False
            if group(k) == "input": out["input_exact"] = False
            r = float(np.abs(a.astype(np.float64) - b.astype(np.float64)).max() / max(np.abs(b.astype(np.float64)).max(), 1e-300))
            out["rel"][group(k)] = max(out["rel"][group(k)], r)
            if r > out["max_rel"]: out.update(max_rel=r, worst_key=k)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--fams", default="vierendeel,arch,girder"); ap.add_argument("--splits", default=",".join(SPLITS))
    ap.add_argument("--sets", default="homog,het"); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--root", default="/home/kewei/FEA")
    ap.add_argument("--out", default=f"{Y2R}/eaai_v1/audit/regen_check.json"); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke: a.limit = 5; a.splits = "truss_test_final"; a.out = a.out.replace(".json", "_smoke.json")
    import gen_vierendeel, gen_arch, gen_girder
    import gen_het
    MOD = {"vierendeel": gen_vierendeel, "arch": gen_arch, "girder": gen_girder}
    res = dict(doc=__doc__, args=vars(a), results={}); t0 = time.time()
    for fam in a.fams.split(","):
        for st in a.sets.split(","):
            for split in a.splits.split(","):
                seed0, n = SPLITS[split]; nmax = min(n, a.limit) if a.limit else n
                d = Path(f"{a.root}/sprint_x_{fam}{'' if st == 'homog' else '_het'}/{split}")
                saved = att = 0; seed = seed0; rows = []; rejected = []
                while saved < nmax and att < n * CAP[fam]:
                    r = MOD[fam].generate_one(seed) if st == "homog" else gen_het.generate_one_het(fam, seed)
                    s_used = seed; seed += 1; att += 1
                    if r is None: rejected.append(s_used); continue
                    sample, meta = r
                    c = compare(sample, d / f"truss_{saved:05d}.npz"); c.update(index=saved, seed=s_used); rows.append(c); saved += 1
                n_exact = sum(r_["exact"] and r_["keys_equal"] for r_ in rows)
                first_bad = next((r_ for r_ in rows if not (r_["exact"] and r_["keys_equal"])), None)
                key = f"{fam}/{st}/{split}"
                gmax = {g: max((r_["rel"][g] for r_ in rows), default=0.0) for g in ("input", "label", "disp")}
                n_inp = sum(r_["input_exact"] and r_["keys_equal"] for r_ in rows)
                res["results"][key] = dict(n=len(rows), n_exact=n_exact, n_inputs_exact=n_inp, max_rel_by_group=gmax, max_rel=max((r_["max_rel"] for r_ in rows), default=0.0),
                                          first_mismatch=first_bad, rejected_seeds=rejected, seeds=[r_["seed"] for r_ in rows],
                                          last_seed=seed - 1, attempts=att, mismatches=[r_ for r_ in rows if not (r_["exact"] and r_["keys_equal"])][:50])
                print(key, f"n {len(rows)} exact {n_exact} inputs_exact {n_inp} label_rel {gmax['label']:.1e} disp_rel {gmax['disp']:.1e} max_rel {res['results'][key]['max_rel']:.2e} rejected {len(rejected)} last seed {seed - 1}",
                      "first mismatch", first_bad and {k: first_bad[k] for k in ("index", "seed", "worst_key", "max_rel")}, f"{time.time() - t0:.0f}s", flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True); json.dump(res, open(a.out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
