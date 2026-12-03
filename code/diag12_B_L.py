"""diag12 Part B: unit-response error versus hop distance (load node -> member), per model.
  python code/diag12_B_L.py KEY [--threads 4]        KEY in diag12_common_L.MODELS (LOADLIN_s0.., F0unit_s0.., NGO_s0)
Per test structure (state edit, all 600): predicted responses to a downward unit load (-1 N) at every loadable node
(diag12_common_L.unit_responses) vs exact FE (pilot_L/diag10/feH_edit.pkl). Utilisation-weighted units (diag10 weights,
torsion rows excluded). Each entry (load node j, row of member e) gets the hop distance d(j, e) = min over e's end nodes.
Per structure s and distance bin b: e_sb = sum of squared errors, h_sb = sum of squared true entries, entry count.
Summaries per group (6 test sets, homog_all, het_all):
  relerr_pooled[b]  = sqrt( sum_s e_sb/h_s / sum_s h_sb/h_s )         (each structure normalised by its own ||H||^2)
  relerr_median[b]  = median over structures (h_sb > 0) of sqrt(e_sb / h_sb)
  err_share[b]      = mean over structures of e_sb / e_s               (share of total squared error)
  energy_share[b]   = mean over structures of h_sb / h_s               (true response energy share)
  entry_share[b]    = mean over structures of n_sb / n_s
  per-structure operator error ||E||_F/||H||_F (median, P90) binned by graph diameter and by number of loadable nodes.
Output: pilot_L/diag12/B_<KEY>.json
"""
import argparse, json, pickle, time
import numpy as np
import diag12_common_L as D

C = D.C
ap = argparse.ArgumentParser(); ap.add_argument("key"); ap.add_argument("--threads", type=int, default=4)
A = ap.parse_args(); C.set_threads(A.threads)
m, mt = D.load_model(D.MODELS[A.key])
cache = pickle.load(open(f"{C.Y2R}/pilot_L/diag10/feH_edit.pkl", "rb"))
BINS = (("0-1", 0, 1), ("2-3", 2, 3), ("4-6", 4, 6), ("7-8", 7, 8), ("9-12", 9, 12), (">12", 13, 10 ** 9))
DIAM_BINS = (("7-9", 7, 9), ("10-11", 10, 11), ("12-13", 12, 13), ("14-15", 14, 15), ("16-18", 16, 18))
NLD_BINS = (("10-14", 10, 14), ("15-19", 15, 19), ("20-29", 20, 29), ("30-60", 30, 60))
t0 = time.time(); raw = {}
for ts in C.TESTSETS:
    R = []
    for (gi, G, b, be, ld), ch in zip(C.iter_testset(ts, len(cache[ts])), cache[ts]):
        assert ch["file"] == G["file"] and np.array_equal(ch["ld"], ld)
        s = be; Mt, Mb = s.member_index.shape[1], s.beam_index.shape[1]
        Hm = D.unit_responses(m, mt, s, ld); H = ch["H"]; w = C.weights(s); keep = w > 0
        Dm, mem = D.hops(s); dist = D.node_member_dist(Dm, mem, ld)[:, D.rows_of_members(Mt, Mb)][:, keep]
        E2 = (((Hm - H) * w)[:, keep]) ** 2; H2 = ((H * w)[:, keep]) ** 2
        r = dict(diam=float(Dm.max()), n_ld=len(ld), e=float(E2.sum()), h=float(H2.sum()), eb=[], hb=[], nb=[],
                 unit_rel_median=float(np.median(np.sqrt(E2.sum(1) / H2.sum(1)))), unit_rel=np.sqrt(E2.sum(1) / H2.sum(1)).tolist())
        for _, lo, hi in BINS:
            mk = (dist >= lo) & (dist <= hi); r["eb"].append(float(E2[mk].sum())); r["hb"].append(float(H2[mk].sum())); r["nb"].append(int(mk.sum()))
        R.append(r)
    raw[ts] = R; print(ts, len(R), f"{time.time() - t0:.0f}s", flush=True)


def q(x, p):
    x = np.asarray(x, float); return float(np.quantile(x, p)) if len(x) else None


summ = {}
for gname, sets in [(t, [t]) for t in C.TESTSETS] + [("homog_all", C.TESTSETS[:3]), ("het_all", C.TESTSETS[3:])]:
    rs = [r for t in sets for r in raw[t]]
    e = np.array([r["e"] for r in rs]); h = np.array([r["h"] for r in rs])
    eb = np.array([r["eb"] for r in rs]); hb = np.array([r["hb"] for r in rs]); nb = np.array([r["nb"] for r in rs])
    o = dict(n_structures=len(rs), n_entries=int(nb.sum()), by_dist={})
    for i, (bn, _, _) in enumerate(BINS):
        has = hb[:, i] > 0
        o["by_dist"][bn] = dict(n_structures_with_bin=int(has.sum()), n_entries=int(nb[:, i].sum()),
                                relerr_pooled=float(np.sqrt((eb[:, i] / h).sum() / (hb[:, i] / h).sum())) if has.any() else None,
                                relerr_median=q(np.sqrt(eb[has, i] / hb[has, i]), .5) if has.any() else None,
                                err_share=float(np.mean(eb[:, i] / e)), energy_share=float(np.mean(hb[:, i] / h)),
                                entry_share=float(np.mean(nb[:, i] / nb.sum(1))))
    rel = np.sqrt(e / h); o["op_relerr"] = dict(median=q(rel, .5), P90=q(rel, .9), mean=float(rel.mean()))
    o["unit_rel_median_of_struct_medians"] = q([r["unit_rel_median"] for r in rs], .5)
    ur = np.concatenate([r["unit_rel"] for r in rs]); o["unit_rel_pooled"] = dict(n=len(ur), median=q(ur, .5), P90=q(ur, .9))   # = diag10 D2 (iv)
    for tag, key, bins in (("by_diam", "diam", DIAM_BINS), ("by_nld", "n_ld", NLD_BINS)):
        v = np.array([r[key] for r in rs]); o[tag] = {}
        for bn, lo, hi in bins:
            mk = (v >= lo) & (v <= hi)
            o[tag][bn] = dict(n=int(mk.sum()), median=q(rel[mk], .5), P90=q(rel[mk], .9)) if mk.any() else dict(n=0)
    summ[gname] = o

json.dump(dict(model=D.MODELS[A.key], key=A.key, mtype=mt, doc=__doc__, bins=[b[0] for b in BINS], summary=summ, raw=raw),
          open(f"{C.Y2R}/pilot_L/diag12/B_{A.key}.json", "w"))
for g in ("homog_all", "het_all"):
    o = summ[g]; print(g, "op_relerr", o["op_relerr"])
    for bn, x in o["by_dist"].items():
        print(f"  {bn:5s} relerr {x['relerr_pooled']} err_share {x['err_share']:.3f} energy_share {x['energy_share']:.3f}")
print(f"done {time.time() - t0:.0f}s")
