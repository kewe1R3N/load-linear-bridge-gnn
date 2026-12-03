"""ds2 pilot batch: 100 homog + 100 het per family, paired by seed (rule of arch19v2_pilot_L / gv20_pilot_L).
Seeds (new, recorded): arch 9_300_000_000 + k, girder 9_310_000_000 + k (BOTH zoning variants use the same seeds, so geometry,
loads and het streams are paired across variants), vierendeel 9_320_000_000 + k.
Output: pilot_L/ds2/data/<set>{,_het}/pilot/truss_<k>.npz with <set> = ds2_arch, ds2_girder_uni, ds2_girder_zone, ds2_vier;
pilot_L/ds2/data/manifest_<set>.jsonl (every attempted seed).
usage: ds2_pilot_L.py arch|girder_uni|girder_zone|vierendeel [N=100] [nproc=5]
"""
import json, os, sys, time
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds2_common_L as D

OUT = f"{D.Y2R}/pilot_L/ds2/data"; WHICH = sys.argv[1] if len(sys.argv) > 1 else "arch"
SETNAME = {"arch": "ds2_arch", "girder_uni": "ds2_girder_uni", "girder_zone": "ds2_girder_zone", "vierendeel": "ds2_vier"}
FAMOF = {"arch": "arch", "girder_uni": "girder", "girder_zone": "girder", "vierendeel": "vierendeel"}


def fns():
    if WHICH == "arch":
        import ds2_arch_L as M; return M.design, M.build, M.het
    if WHICH == "vierendeel":
        import ds2_vier_L as M; return M.design, M.build, M.het
    import ds2_girder_L as M; z = WHICH == "girder_zone"
    return (lambda s: M._design(s, zoned=z)), M.build, M.het


def job(seed):
    design, build, het = fns(); t0 = time.time()
    try:
        base, why = design(seed)
    except Exception as ex:
        return dict(seed=seed, status="rejected", reason=f"exception {type(ex).__name__}: {ex}", t_design=time.time() - t0)
    t_d = time.time() - t0
    if base is None: return dict(seed=seed, status="rejected", reason=why, t_design=t_d)
    h = build(seed, base, "homog"); t_h = time.time() - t0
    if h is None: return dict(seed=seed, status="rejected", reason="homog sample gate", t_design=t_d)
    t1 = time.time(); e, att = het(seed, base); t_e = time.time() - t1
    if e is None: return dict(seed=seed, status="rejected", reason="het repair failed", t_design=t_d, t_homog=t_h, het_attempts=att)
    return dict(seed=seed, status="ok", t_design=t_d, t_homog=t_h, t_het=t_e, het_attempts=att, homog=h, het=e)


def main():
    N = int(sys.argv[2]) if len(sys.argv) > 2 else 100; npr = int(sys.argv[3]) if len(sys.argv) > 3 else 5; sn = SETNAME[WHICH]
    dh, de = f"{OUT}/{sn}/pilot", f"{OUT}/{sn}_het/pilot"; os.makedirs(dh, exist_ok=True); os.makedirs(de, exist_ok=True)
    man = open(f"{OUT}/manifest_{sn}.jsonl", "w"); saved = 0; k = 0; t0 = time.time(); s0 = D.SEED0[FAMOF[WHICH]]
    with Pool(npr) as P:
        while saved < N:
            seeds = [s0 + k + j for j in range(2 * npr)]; k += len(seeds)
            for r in P.map(job, seeds):
                rec = {kk: v for kk, v in r.items() if kk not in ("homog", "het")}
                if r["status"] == "ok" and saved < N:
                    fn = f"truss_{saved:05d}.npz"
                    np.savez_compressed(f"{dh}/{fn}", **r["homog"][0]); np.savez_compressed(f"{de}/{fn}", **r["het"][0])
                    rec.update(file=fn, homog_meta=r["homog"][1], het_meta=r["het"][1]); saved += 1
                elif r["status"] == "ok":
                    rec["status"] = "ok_not_needed"
                man.write(json.dumps(rec, default=D._js) + "\n"); man.flush()
            print(f"{WHICH}: {saved}/{N} saved, {k} seeds tried, {time.time() - t0:.0f}s", flush=True)
    man.close()


if __name__ == "__main__":
    main()
