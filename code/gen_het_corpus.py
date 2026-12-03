"""Y2R data X corpus driver: /home/kewei/FEA/sprint_x_<fam>_het/{truss_train,truss_test_audit,truss_test_final}.

Same split names, seed starts, sizes and attempt caps as structfm/physics/gen_{vierendeel,arch,girder}_corpus.py
(train 1500 from 100000, test_audit 400 from 300000, test_final 250 from 500000; caps n*4 / n*5 / n*6). Because the
ORIGINAL generator decides acceptance, file truss_k of each split pairs with the original corpus file truss_k.
Writes <split>/manifest.jsonl (file -> seed, section attempts, role factors). One process per (family, split).
Usage: python gen_het_corpus.py [--fams vierendeel arch girder] [--splits ...]
"""
from __future__ import annotations
import argparse, json, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gen_het import generate_one_het                     # noqa: E402

SPLITS = {"truss_train": (100_000, 1500), "truss_test_audit": (300_000, 400), "truss_test_final": (500_000, 250)}
CAP = {"vierendeel": 4, "arch": 5, "girder": 6}


def out_dir(fam):
    return Path(f"/home/kewei/FEA/sprint_x_{fam}_het")


def run(job):
    fam, split = job
    seed0, n = SPLITS[split]
    d = out_dir(fam) / split; d.mkdir(parents=True, exist_ok=True)
    saved = 0; seed = seed0; att = 0; t0 = time.time(); man = []
    while saved < n and att < n * CAP[fam]:
        r = generate_one_het(fam, seed); seed += 1; att += 1
        if r is None:
            continue
        s, m = r
        fn = f"truss_{saved:05d}.npz"
        np.savez_compressed(d / fn, **s)
        m["file"] = fn; man.append(m); saved += 1
    with open(d / "manifest.jsonl", "w") as f:
        for m in man:
            f.write(json.dumps(m) + "\n")
    na = [m["section_attempts"] for m in man]
    return dict(family=fam, split=split, saved=saved, attempts=att, yield_pct=100 * saved / max(att, 1),
                section_redraw_graphs=int(sum(a > 1 for a in na)), max_section_attempts=int(max(na)),
                seconds=round(time.time() - t0, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fams", nargs="+", default=["vierendeel", "arch", "girder"])
    ap.add_argument("--splits", nargs="+", default=list(SPLITS))
    a = ap.parse_args()
    jobs = [(f, s) for f in a.fams for s in a.splits]
    with Pool(len(jobs)) as p:
        res = p.map(run, jobs)
    for r in res:
        print(json.dumps(r))
    rep = Path(__file__).resolve().parents[1] / "data_reports" / "generation.json"
    json.dump(res, open(rep, "w"), indent=1)


if __name__ == "__main__":
    main()
