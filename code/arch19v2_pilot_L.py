"""arch19 v2 pilot batch (copy of arch19_pilot_L.py with the v2 generator, seeds 9_190_000_000 + k, output pilot_L/arch19/v2/data).
Original doc:
arch19 pilot batch: 100 homogeneous + 100 heterogeneous arch2 structures (paired by seed).
Seeds: SEED0 + k, k = 0, 1, ... (SEED0 = 9_190_000_000; new, disjoint from all existing seed ranges: corpora 100000 / 300000 /
500000, sealed 7.0e9 / 7.1e9). Rule fixed before generation: seed order; a seed is accepted iff the homogeneous design AND
its heterogeneous variant both succeed; the first N accepted seeds are kept (file index = acceptance order).
Output: pilot_L/arch19/v2/data/sprint_x_arch2/pilot/truss_<k>.npz, .../sprint_x_arch2_het/pilot/truss_<k>.npz,
        pilot_L/arch19/v2/data/manifest.jsonl (one line per ATTEMPTED seed: status, reason, timings).
usage: arch19_pilot_L.py [N=100] [nproc=5]
"""
import json, os, sys, time
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arch19v2_gen_L as V
import arch19_gen_L as A

Y2R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = f"{Y2R}/pilot_L/arch19/v2/data"; SEED0 = 9_190_000_000


def job(seed):
    t0 = time.time(); base, why = V._design(seed); t_d = time.time() - t0
    if base is None: return dict(seed=seed, status="rejected", reason=why, t_design=t_d)
    h = V.build(seed, base, "homog"); t_h = time.time() - t0
    if h is None: return dict(seed=seed, status="rejected", reason="homog sample gate", t_design=t_d)
    t1 = time.time(); e, att = V.het(seed, base); t_e = time.time() - t1
    if e is None: return dict(seed=seed, status="rejected", reason="het repair failed", t_design=t_d, t_homog=t_h, het_attempts=att)
    return dict(seed=seed, status="ok", t_design=t_d, t_homog=t_h, t_het=t_e, het_attempts=att, homog=h, het=e)


def main():
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 100; npr = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    dh, de = f"{OUT}/sprint_x_arch2/pilot", f"{OUT}/sprint_x_arch2_het/pilot"; os.makedirs(dh, exist_ok=True); os.makedirs(de, exist_ok=True)
    man = open(f"{OUT}/manifest.jsonl", "w"); saved = 0; k = 0; t0 = time.time()
    with Pool(npr) as P:
        while saved < N:
            seeds = [SEED0 + k + j for j in range(2 * npr)]; k += len(seeds)
            for r in P.map(job, seeds):                                 # ordered: acceptance follows seed order
                rec = {kk: v for kk, v in r.items() if kk not in ("homog", "het")}
                if r["status"] == "ok" and saved < N:
                    fn = f"truss_{saved:05d}.npz"
                    np.savez_compressed(f"{dh}/{fn}", **r["homog"][0]); np.savez_compressed(f"{de}/{fn}", **r["het"][0])
                    rec.update(file=fn, homog_meta=r["homog"][1], het_meta=r["het"][1]); saved += 1
                elif r["status"] == "ok":
                    rec["status"] = "ok_not_needed"
                man.write(json.dumps(rec, default=A._js) + "\n"); man.flush()
            print(f"{saved}/{N} saved, {k} seeds tried, {time.time() - t0:.0f}s", flush=True)
    man.close()


if __name__ == "__main__":
    main()
