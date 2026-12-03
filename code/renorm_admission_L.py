"""Read-only re-reading of the frozen evaluation (eval/legacy, eval/runs): T3 du_edit / du_gov divided by max u_FE of the
edited structure (= the error after scaling the load so that max utilisation is 1; exact for linear analysis).
Does not change any frozen file. Output: pilot_L/real_big/renorm_admission.json. Run from eval/."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "."); import common as C
um = {}; rows = []
def umax(tset, fam, gi, e):
    k = (tset, fam, gi, e)
    if k not in um:
        # frozen edited files are not on this machine: proxy = max u_FE of the UNEDITED structure (raw truss_test_final file, stored FE labels)
        z = np.load(f"/home/kewei/FEA/sprint_x_{fam}{'' if tset == 'homog' else '_het'}/truss_test_final/truss_{gi}.npz")
        A, Iy, Iz = (z[x].astype(float) for x in ("beam_A", "beam_Iy", "beam_Iz")); qb = np.abs(z["beam_basic"].reshape(-1, 6)); FY = 355e6
        Sy, Sz = Iy / (0.5 * np.sqrt(12 * Iy / A)), Iz / (0.5 * np.sqrt(12 * Iz / A))
        ub = qb[:, 0] / (FY * A) + np.maximum(qb[:, 2] / (FY * Sy) + qb[:, 4] / (FY * Sz), qb[:, 3] / (FY * Sy) + qb[:, 5] / (FY * Sz))
        ut = np.abs(z["member_N"].reshape(-1)) / (FY * z["member_A"].astype(float))
        um[k] = float(max(ub.max(), ut.max() if len(ut) else 0))
    return um[k]
for root in ("legacy", "runs"):
    for m in json.load(open(Path(root) / "models.json")):
        for tset in ("homog", "het"):
            p = Path(root) / "metrics" / tset / f"{m['run_id']}.json"
            if not p.exists(): continue
            R = json.load(open(p)); U = R["t3_units"]; s = np.array([umax(tset, m["family"], u["graph"], u["edit"]) for u in U])
            de, dg = np.array([u["du_edit"] for u in U]), np.array([u["du_gov"] for u in U]); q = lambda x: float(np.quantile(x, .9))
            rows.append(dict(run=m["run_id"], fam=m["family"], set=tset, variant=m.get("variant"), data=m.get("data"), umax_med=float(np.median(s)),
                             e=q(de), g=q(dg), en=q(de / s), gn=q(dg / s), t1=R["admission"]["t1_pass"]))
json.dump(rows, open("../pilot_L/real_big/renorm_admission.json", "w"), indent=1)
print("models x sets:", len(rows))
for tset in ("homog", "het"):
    for fam in ("vierendeel", "arch", "girder"):
        r = [x for x in rows if x["set"] == tset and x["fam"] == fam]
        if not r: continue
        ba = min(r, key=lambda x: max(x["e"], x["g"])); bn = min(r, key=lambda x: max(x["en"], x["gn"]))
        print(f"{tset:5s} {fam:10s} n {len(r):3d} | max u_FE median {np.median([x['umax_med'] for x in r]):.2f} | T3 pass abs {sum(x['e'] <= .05 and x['g'] <= .05 for x in r):3d} "
              f"norm {sum(x['en'] <= .05 and x['gn'] <= .05 for x in r):3d} | best abs {ba['e']:.3f}/{ba['g']:.3f} ({ba['run']}) | best norm {bn['en']:.3f}/{bn['gn']:.3f} ({bn['run']})"
              f" | median model abs gov {np.median([x['g'] for x in r]):.3f} norm gov {np.median([x['gn'] for x in r]):.3f}")
# rank of families by governing error, per model architecture/data cell present in all three families
