"""EAAI v1 package D, spec v1.1 sec. 4.2: split / overlap verification (read-only, CPU, no model).
  python code/eaai_split_L.py [--root /home/kewei/FEA] [--out eaai_v1/audit] [--smoke]
Outputs: <out>/split_overlap.json (all numbers) and <out>/split_usage_evidence.json (text-search evidence).
The markdown report eaai_v1/audit/split_overlap_report.md is written by hand from these two files.

Definitions (per family; homog dir sprint_x_<fam>, het dir sprint_x_<fam>_het; files sorted by name, *.npz only):
  groups   train = truss_train[0:1500]; dev_test = truss_test_audit[0:100]; dev_cal = truss_test_audit[100:250];
           cand_cal = truss_test_audit[250:400]; cand_test = truss_test_final[0:200]; final_rest = truss_test_final[200:250]
  geometry hash  g  = sha1(connectivity (beam_index, member_index) + bc_mask_dof + pos rounded to 1 mm)
  load hash         = sha1(load_vec rounded to 1 N);   section hash = sha1(beam A/Iy/Iz/J, member_A, float32 bytes)
  near-duplicate    = same connectivity + bc hash and max |pos difference| < 5 cm
  pairing           = homog file k vs het file k of the same split: same g? same load? same sections?
                      and, irrespective of index, whether every het geometry exists somewhere in the homog split.
Text-usage search (item 1): every file under the given search dirs (text and binary, via bytes search) for
  'truss_test_final', 'test_final', and the explicit names truss_00250..truss_00399 together with 'truss_test_audit';
  plus per-script glob slices of truss_test_audit (regex) are reported for manual reading.
"""
import argparse, glob, hashlib, json, os, re, sys, time
from collections import defaultdict
import numpy as np

FAMS = ("vierendeel", "arch", "girder")
GROUPS = {"train": ("truss_train", 0, 1500), "dev_test": ("truss_test_audit", 0, 100), "dev_cal": ("truss_test_audit", 100, 250),
          "cand_cal": ("truss_test_audit", 250, 400), "cand_test": ("truss_test_final", 0, 200), "final_rest": ("truss_test_final", 200, 250)}
Y2R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def h(*arrs):
    m = hashlib.sha1()
    for a in arrs:
        a = np.ascontiguousarray(a); m.update(str(a.shape).encode()); m.update(a.tobytes())
    return m.hexdigest()[:16]


def describe(f):
    z = np.load(f)
    pos = z["pos"].astype(np.float64)
    topo = h(z["beam_index"], z["member_index"], np.round(z["bc_mask_dof"]).astype(np.int8))
    return dict(file=os.path.basename(f), topo=topo, g=h(z["beam_index"], z["member_index"], np.round(z["bc_mask_dof"]).astype(np.int8),
                                                         np.round(pos * 1000).astype(np.int64)),
                load=h(np.round(z["load_vec"].astype(np.float64)).astype(np.int64)),
                sec=h(z["beam_A"], z["beam_Iy"], z["beam_Iz"], z["beam_J"], z["member_A"]), pos=pos)


def files(root, fam, ts, split):
    return sorted(glob.glob(f"{root}/sprint_x_{fam}{ts}/{split}/*.npz"))


def text_usage(dirs, out):
    pat_final = re.compile(rb"test_final")
    pat_aud = re.compile(rb"truss_test_audit/truss_00(2[5-9]\d|3\d\d)")
    pat_slice = re.compile(r"truss_test_audit/\*\.npz\"\)\)(\[[^\]]*\])")
    hits = defaultdict(list); slices = []; n = 0
    for d in dirs:
        for dp, _, fs in os.walk(d):
            if "/eaai_v1" in dp or "__pycache__" in dp: continue
            for fn in fs:
                p = os.path.join(dp, fn); n += 1
                if fn.startswith("eaai_"): continue                      # this package's own files
                try:
                    if os.path.getsize(p) > 2_000_000_000: continue
                    b = open(p, "rb").read()
                except OSError:
                    continue
                if pat_final.search(b): hits["test_final"].append(os.path.relpath(p, Y2R))
                if pat_aud.search(b): hits["audit_250_399_by_name"].append(os.path.relpath(p, Y2R))
                if fn.endswith(".py"):
                    for mm in pat_slice.finditer(b.decode(errors="replace")):
                        slices.append(dict(file=os.path.relpath(p, Y2R), slice=mm.group(1)))
    return dict(n_files_scanned=n, hits={k: sorted(v) for k, v in hits.items()}, audit_glob_slices=slices)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", default="/home/kewei/FEA"); ap.add_argument("--out", default=f"{Y2R}/eaai_v1/audit")
    ap.add_argument("--smoke", action="store_true", help="10 files per group, girder only, no text search")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); t0 = time.time()
    fams = ("girder",) if a.smoke else FAMS
    res = dict(args=vars(a), doc=__doc__, families={})
    for fam in fams:
        D = {}
        for ts, tag in (("", "homog"), ("_het", "het")):
            for split in ("truss_train", "truss_test_audit", "truss_test_final"):
                fl = files(a.root, fam, ts, split)
                if a.smoke: fl = fl[:10] + fl[250:260]
                D[(tag, split)] = [describe(f) for f in fl]
            extra = sorted(set(os.listdir(f"{a.root}/sprint_x_{fam}{ts}/truss_train")) - {x["file"] for x in D[(tag, 'truss_train')]}) if not a.smoke else []
            res.setdefault("non_npz", {})[f"{fam}{ts}"] = {sp: sorted(x for x in os.listdir(f"{a.root}/sprint_x_{fam}{ts}/{sp}") if not x.endswith(".npz"))
                                                         for sp in ("truss_train", "truss_test_audit", "truss_test_final")}
        R = dict(counts={f"{t}/{s}": len(v) for (t, s), v in D.items()})

        def grp(tag, name):
            sp, lo, hi = GROUPS[name]
            if a.smoke: lo, hi = (0, 10) if lo < 250 else (10, 20)
            return D[(tag, sp)][lo:hi]
        # --- overlaps by geometry hash (homog and het pooled per group: a geometry 'belongs' to a group if either version is in it)
        gs = {n: {x["g"] for t in ("homog", "het") for x in grp(t, n)} for n in GROUPS}
        names = list(GROUPS)
        R["overlap_geometry"] = {f"{p}&{q}": len(gs[p] & gs[q]) for i, p in enumerate(names) for q in names[i + 1:]}
        R["distinct_geometries"] = {n: len(gs[n]) for n in names}
        R["internal_duplicates"] = {f"{t}/{n}": len(grp(t, n)) - len({x['g'] for x in grp(t, n)}) for t in ("homog", "het") for n in names}
        # --- near duplicates: candidates vs everything else (same topo, max |dpos| < 5 cm)
        nd = {}
        for cand in ("cand_test", "cand_cal"):
            others = [n for n in names if n != cand]
            bytopo = defaultdict(list)
            for n in others:
                for t in ("homog", "het"):
                    for x in grp(t, n): bytopo[x["topo"]].append((n, x["pos"]))
            cnt = defaultdict(int); mind = []
            for t in ("homog", "het"):
                for x in grp(t, cand):
                    best = np.inf
                    for n, p in bytopo.get(x["topo"], []):
                        d = float(np.abs(p - x["pos"]).max()); best = min(best, d)
                        if d < 0.05: cnt[n] += 1
                    mind.append(best)
            mind = np.array(mind)
            nd[cand] = dict(near_dup_counts=dict(cnt), n_with_same_topology_partner=int(np.isfinite(mind).sum()),
                            min_maxdpos_m=float(mind[np.isfinite(mind)].min()) if np.isfinite(mind).any() else None,
                            median_maxdpos_m=float(np.median(mind[np.isfinite(mind)])) if np.isfinite(mind).any() else None)
        R["near_duplicates"] = nd
        # --- homog / het pairing per split and per candidate group
        pr = {}
        for split in ("truss_train", "truss_test_audit", "truss_test_final"):
            H, X = D[("homog", split)], D[("het", split)]
            same_g = [hh["g"] == xx["g"] for hh, xx in zip(H, X)]
            same_load = [hh["load"] == xx["load"] for hh, xx in zip(H, X)]
            same_sec = [hh["sec"] == xx["sec"] for hh, xx in zip(H, X)]
            hpos = {x["g"]: i for i, x in enumerate(H)}
            mism = [(i, hpos.get(x["g"])) for i, x in enumerate(X) if not same_g[i]]
            pr[split] = dict(n=len(H), index_paired_geometry=int(sum(same_g)), index_paired_load=int(sum(same_load)),
                             index_paired_same_sections=int(sum(same_sec)),
                             het_geometry_found_in_homog_split=int(sum(x["g"] in hpos for x in X)),
                             mismatches_het_index_to_homog_index=mism[:400])
            for gname, (sp, lo, hi) in GROUPS.items():
                if sp != split: continue
                if a.smoke: lo, hi = (0, 10) if lo < 250 else (10, 20)
                pr[split][f"{gname}_index_paired"] = int(sum(same_g[lo:hi]))
                pr[split][f"{gname}_het_found_in_homog_same_group"] = int(sum(X[i]["g"] in {H[j]["g"] for j in range(lo, hi)} for i in range(lo, min(hi, len(X)))))
        R["pairing"] = pr
        res["families"][fam] = R
        print(fam, json.dumps({k: R[k] for k in ("overlap_geometry", "distinct_geometries")}), {s: {k: v for k, v in p.items() if k != "mismatches_het_index_to_homog_index"} for s, p in pr.items()},
              f"{time.time() - t0:.0f}s", flush=True)
    json.dump(res, open(f"{a.out}/split_overlap{'_smoke' if a.smoke else ''}.json", "w"), indent=1)
    if not a.smoke:
        ev = text_usage([f"{Y2R}/code", f"{Y2R}/pilot_L", f"{Y2R}/eval", f"{Y2R}/logs", f"{Y2R}/runs", f"{Y2R}/data_reports", f"{Y2R}/data_reports_L"], a.out)
        json.dump(ev, open(f"{a.out}/split_usage_evidence.json", "w"), indent=1)
        print("text search:", {k: len(v) for k, v in ev["hits"].items()}, "files scanned", ev["n_files_scanned"])
    print(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
