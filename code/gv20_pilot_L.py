"""gv20 pilot batch: 100 homogeneous + 100 heterogeneous structures per family (paired by seed), arch19v2_pilot_L rule.
Seeds: girder 9_200_000_000 + k, vierendeel 9_210_000_000 + k (new; disjoint from corpora 100000 / 300000 / 500000, sealed
7.0e9 / 7.1e9, arch2 8.19e9 / 9.19e9). Rule fixed before generation: seed order; a seed is accepted iff the homogeneous design
AND its heterogeneous variant both succeed; the first N accepted seeds are kept (file index = acceptance order).
Output: pilot_L/gv20/data/sprint_x_<fam>2{,_het}/pilot/truss_<k>.npz, pilot_L/gv20/data/manifest_<fam>.jsonl (every attempted seed).
usage: gv20_pilot_L.py girder|vierendeel [N=100] [nproc=5]
"""
import json, os, sys, time
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gv20_common_L as G

OUT = f"{G.Y2R}/pilot_L/gv20/data"; SEED0 = {"girder": 9_200_000_000, "vierendeel": 9_210_000_000}
FAM = sys.argv[1] if len(sys.argv) > 1 else "girder"


def mod():
    if FAM == "girder":
        import gv20_girder_L as M
    else:
        import gv20_vier_L as M
    return M


def job(seed):
    M = mod(); t0 = time.time()
    try:
        base, why = M._design(seed)
    except Exception as ex:                                                      # recorded, counted as rejection
        return dict(seed=seed, status="rejected", reason=f"exception {type(ex).__name__}: {ex}", t_design=time.time() - t0)
    t_d = time.time() - t0
    if base is None: return dict(seed=seed, status="rejected", reason=why, t_design=t_d)
    h = M.build(seed, base, "homog"); t_h = time.time() - t0
    if h is None: return dict(seed=seed, status="rejected", reason="homog sample gate", t_design=t_d)
    t1 = time.time(); e, att = M.het(seed, base); t_e = time.time() - t1
    if e is None: return dict(seed=seed, status="rejected", reason="het repair failed", t_design=t_d, t_homog=t_h, het_attempts=att)
    return dict(seed=seed, status="ok", t_design=t_d, t_homog=t_h, t_het=t_e, het_attempts=att, homog=h, het=e)


def main():
    N = int(sys.argv[2]) if len(sys.argv) > 2 else 100; npr = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    tag = "girder2" if FAM == "girder" else "vier2"
    dh, de = f"{OUT}/sprint_x_{tag}/pilot", f"{OUT}/sprint_x_{tag}_het/pilot"; os.makedirs(dh, exist_ok=True); os.makedirs(de, exist_ok=True)
    man = open(f"{OUT}/manifest_{FAM}.jsonl", "w"); saved = 0; k = 0; t0 = time.time()
    with Pool(npr) as P:
        while saved < N:
            seeds = [SEED0[FAM] + k + j for j in range(2 * npr)]; k += len(seeds)
            for r in P.map(job, seeds):
                rec = {kk: v for kk, v in r.items() if kk not in ("homog", "het")}
                if r["status"] == "ok" and saved < N:
                    fn = f"truss_{saved:05d}.npz"
                    np.savez_compressed(f"{dh}/{fn}", **r["homog"][0]); np.savez_compressed(f"{de}/{fn}", **r["het"][0])
                    rec.update(file=fn, homog_meta=r["homog"][1], het_meta=r["het"][1]); saved += 1
                elif r["status"] == "ok":
                    rec["status"] = "ok_not_needed"
                man.write(json.dumps(rec, default=G.A._js) + "\n"); man.flush()
            print(f"{FAM}: {saved}/{N} saved, {k} seeds tried, {time.time() - t0:.0f}s", flush=True)
    man.close()


if __name__ == "__main__":
    main()
