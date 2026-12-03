"""EAAI v1 package D: seed identification for every HOMOG corpus file (the homog corpus has no seed manifest).
  python code/eaai_regen_seedmap_L.py [--out eaai_v1/audit/regen_seedmap.json] [--smoke]
For every family and split, every seed in [seed0, seed0 + n*CAP) is expanded with the unchanged generator topology
builder gen_<fam>._build_topology(default_rng(seed)) (inputs only, no FE) and keyed by the exact float32 bytes of
(pos, load_vec) plus the connectivity. Every homog file is looked up in that table -> its seed (or 'not found').
For each identified seed the current generate_one(seed) is called:
  accepted now -> per-key comparison (inputs exact? labels max rel diff, displacements max rel diff)
  rejected now -> the gate quantities of the current solve (rel_resid, max |u|, threshold 10 m) are recorded
This explains index shifts between the May-2026 homog run and a re-run today (acceptance differs; the files do not).
"""
import argparse, json, os, sys, time
import numpy as np

sys.path.insert(0, "/home/kewei/GeoPhysicsMAE/structfm/physics")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eaai_regen_check_L as RC  # noqa: E402
Y2R = RC.Y2R


def key_of(pos, load, bi, mi):
    return (np.asarray(pos, np.float32).tobytes(), np.asarray(load, np.float32).tobytes(), np.asarray(bi, np.int64).tobytes(), np.asarray(mi, np.int64).tobytes())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=f"{Y2R}/eaai_v1/audit/regen_seedmap.json"); ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--root", default="/home/kewei/FEA")
    a = ap.parse_args()
    import gen_vierendeel, gen_arch, gen_girder
    MOD = {"vierendeel": gen_vierendeel, "arch": gen_arch, "girder": gen_girder}
    res = {}; t0 = time.time()
    fams = ("girder",) if a.smoke else RC.CAP
    for fam in fams:
        m = MOD[fam]
        for split, (seed0, n) in RC.SPLITS.items():
            if a.smoke and split != "truss_test_final": continue
            table = {}
            for s in range(seed0, seed0 + n * RC.CAP[fam]):
                nodes, nt, beams, trusses, supports, loads, E, G, sec, meta = m._build_topology(np.random.default_rng(s))
                pos = np.array(nodes, dtype=np.float32); lv = np.zeros((len(nodes), 3), np.float32)
                for k_, v in loads.items(): lv[k_] = v
                bi = np.array([[b[0] for b in beams], [b[1] for b in beams]], dtype=np.int64)
                mi = np.array([[t[0] for t in trusses], [t[1] for t in trusses]], dtype=np.int64)
                table.setdefault(key_of(pos, lv, bi, mi), []).append(s)
            files = sorted(os.listdir(f"{a.root}/sprint_x_{fam}/{split}")); rows = []
            for fn in files:
                if not fn.endswith(".npz"): continue
                z = np.load(f"{a.root}/sprint_x_{fam}/{split}/{fn}")
                ss = table.get(key_of(z["pos"], z["load_vec"], z["beam_index"], z["member_index"]), [])
                row = dict(file=fn, seeds=ss)
                if len(ss) == 1:
                    r = m.generate_one(ss[0])
                    if r is not None:
                        c = RC.compare(r[0], f"{a.root}/sprint_x_{fam}/{split}/{fn}"); row.update(accepted_now=True, input_exact=c["input_exact"] and c["keys_equal"], rel=c["rel"])
                    else:
                        nodes, nt, beams, trusses, supports, loads, E, G, sec, meta = m._build_topology(np.random.default_rng(ss[0]))
                        out = m._solve(nodes, beams, trusses, supports, loads, E, G, sec)
                        if out is None: row.update(accepted_now=False, why="analysis failure now")
                        else:
                            u, th, bef_g, bef_l, Rs, Nax = out
                            rel, _ = m._nodal_residual(nodes, beams, trusses, supports, loads, bef_g, Nax)
                            row.update(accepted_now=False, rel_resid_now=float(rel), max_abs_u_now=float(np.abs(u).max()), max_abs_u_file=float(np.abs(z["y"]).max()),
                                       why="gate |u| > 10 m" if np.abs(u).max() > 10 else ("gate rel_resid" if not (rel <= 1e-3) else "?"))
                rows.append(row)
            idx_seed = [r["seeds"][0] if len(r["seeds"]) == 1 else None for r in rows]
            used = set(s for s in idx_seed if s is not None)
            # seeds accepted today (from regen_check) but absent from the May homog files
            summ = dict(n_files=len(rows), identified=sum(len(r["seeds"]) == 1 for r in rows), ambiguous=sum(len(r["seeds"]) > 1 for r in rows),
                        not_found=sum(len(r["seeds"]) == 0 for r in rows), seeds_increasing=bool(all(x < y for x, y in zip(idx_seed, idx_seed[1:]) if x is not None and y is not None)),
                        accepted_now=sum(r.get("accepted_now") is True for r in rows), rejected_now=sum(r.get("accepted_now") is False for r in rows),
                        accepted_now_inputs_exact=sum(r.get("input_exact") is True for r in rows),
                        accepted_now_label_rel_max=max((r["rel"]["label"] for r in rows if "rel" in r), default=0.0),
                        rejected_now_rows=[r for r in rows if r.get("accepted_now") is False], seed_range=[min(used), max(used)] if used else None)
            res[f"{fam}/{split}"] = dict(summary=summ, files=[dict(file=r["file"], seed=(r["seeds"][0] if len(r["seeds"]) == 1 else r["seeds"])) for r in rows])
            print(fam, split, {k: v for k, v in summ.items() if k != "rejected_now_rows"}, "rejected-now:", [(r["file"], r["seeds"], r.get("why"), round(r.get("max_abs_u_now", 0), 2), round(r.get("max_abs_u_file", 0), 2)) for r in summ["rejected_now_rows"]][:12], f"{time.time() - t0:.0f}s", flush=True)
    json.dump(dict(doc=__doc__, results=res), open(a.out.replace(".json", "_smoke.json") if a.smoke else a.out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
