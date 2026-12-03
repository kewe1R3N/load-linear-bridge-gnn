"""diag10 D0: direct vs superposed consistency on single-node loads, signed end-force vectors (no training).
  python code/diag10_d0_L.py MODEL.pt [--n_a 30] [--threads 6] [--out ...]
Model type detection as diag10_models_L (F0 / LOADLIN / NGO). State edit.
(a) First --n_a structures of each test set; 5 loadable nodes per structure (indices round(linspace(0, n_ld-1, 5)) of the
    loadable list). e_j = downward unit load (-1 N) at node j. For alpha in {0.25, 1, 4, 3e4, 1e5, 2.5e5} (the last three in
    N, the generator P range) and separately alpha = -1 (sign reversal): rel = max|model(alpha e_j) - alpha model(e_j)| /
    max|model(alpha e_j)| over the full signed member vector (truss N + beam basic forces, raw units).
(b) All test structures (100 per set), the 50 stored test cases: cases with exactly one loaded node. Direct prediction
    model(f) vs superposed a_j model(e_j): metric gn for each, and max vector difference max|direct - super| / max|direct|.
(c) Same structures, direct vs superposed gn, binned by number of loaded nodes (1, 2, 3-4, 5-8, >8), for axle cases
    (rand_axles + sw_axle2) and for all 50 cases.
"""
import argparse, json, os, time, types
import numpy as np
import diag10_common_L as C

ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("--out", default=""); ap.add_argument("--threads", type=int, default=6)
ap.add_argument("--n_a", type=int, default=30)
A = ap.parse_args(); C.set_threads(A.threads); torch = C.torch
sd = torch.load(A.model, map_location="cpu")
if "lift.weight" in sd:
    import models_loadlin_L as LL
    MTYPE = "LOADLIN"; m = LL.GNNLoadLin(d=256); assert "nl_bias" not in sd
elif any(k.startswith("phi_t") for k in sd):
    import models_ngo_L as NG
    MTYPE = "NGO"; m = NG.GNNGreenNGO(d=256, r=64, d_t=128, a_hid=8, psi="spline", A_mode="mlp", out="direct")
else:
    MTYPE = "F0"; m = C.L.GNNForceL(d=256, global_mode="vnode")
m.load_state_dict(sd); m.eval(); print("model", A.model, MTYPE, flush=True)
OUT = A.out or f"{C.Y2R}/pilot_L/diag10/d0_" + os.path.basename(A.model).replace(".pt", ".json")
ALPHAS = (0.25, 1.0, 4.0, 3e4, 1e5, 2.5e5, -1.0)
BINS = (("1", 1, 1), ("2", 2, 2), ("3-4", 3, 4), ("5-8", 5, 8), (">8", 9, 10 ** 9))


def forward(s, Fz):
    items = []
    for fz in Fz:
        c = types.SimpleNamespace(**vars(s)); X = np.zeros((len(fz), 3)); X[:, 2] = fz; c.load_vec = torch.tensor(X); items.append(c)
    with torch.no_grad():
        o = m.forward_all(C.collate(items))
    n, mt, mb = len(items), s.member_index.shape[1], s.beam_index.shape[1]
    return C.flat(o["truss"].double().reshape(n, mt).numpy(), o["beam"].double().reshape(n, mb, 6).numpy())


def rel(P, R):
    return np.abs(P - R).max(1) / np.abs(P).max(1)


t0 = time.time(); raw = {}
for ts in C.TESTSETS:
    R = dict(a={str(al): [] for al in ALPHAS}, b=[], c=[])
    for gi, G, b, be, ld in C.iter_testset(ts):
        s = be; n = s.pos.shape[0]; Mt = s.member_index.shape[1]
        U = np.zeros((len(ld), n)); U[np.arange(len(ld)), ld] = -1.0; Hm = forward(s, U)       # unit responses
        if gi < A.n_a:                                                                          # (a)
            js = np.unique(np.round(np.linspace(0, len(ld) - 1, 5)).astype(int))
            for al in ALPHAS:
                P = forward(s, al * U[js]); R["a"][str(al)].extend(rel(P, al * Hm[js]).tolist())
        S = G["states"]["edit"]; Fz = S["Fz"]; kinds = np.array(G["kinds"]); a = -Fz[:, ld]
        assert np.abs(np.delete(Fz, ld, axis=1)).max(initial=0) == 0 and Fz.max() <= 0
        Pd = forward(s, Fz); Ps = a @ Hm; Y = C.flat(S["tN"], S["qb"]); vd = rel(Pd, Ps)
        for k in range(len(Fz)):
            uF = C.u_of(s, Y[k], Mt); nl = int((a[k] > 0).sum())
            row = dict(kind=str(kinds[k]), nl=nl, gn_d=C.gn(C.u_of(s, Pd[k], Mt), uF), gn_s=C.gn(C.u_of(s, Ps[k], Mt), uF), vdiff=float(vd[k]))
            R["c"].append(row)
            if nl == 1: R["b"].append(row)
    raw[ts] = R; print(ts, f"{time.time() - t0:.0f}s", flush=True)


def q(x, p):
    x = np.asarray(x, float); return float(np.quantile(x, p)) if len(x) else float("nan")


summ = {}
for gname, sets in [(t, [t]) for t in C.TESTSETS] + [("homog_all", C.TESTSETS[:3]), ("het_all", C.TESTSETS[3:]), ("all", C.TESTSETS)]:
    o = {"a": {}}
    for al in ALPHAS:
        v = np.concatenate([raw[t]["a"][str(al)] for t in sets]); o["a"][str(al)] = dict(n=len(v), max=float(v.max()), median=float(np.median(v)))
    B = [r for t in sets for r in raw[t]["b"]]
    o["b"] = dict(n=len(B), kinds={k: sum(r["kind"] == k for r in B) for k in sorted(set(r["kind"] for r in B))},
                  gn_direct_P90=q([r["gn_d"] for r in B], .9), gn_super_P90=q([r["gn_s"] for r in B], .9),
                  gn_direct_median=q([r["gn_d"] for r in B], .5), gn_super_median=q([r["gn_s"] for r in B], .5),
                  vdiff_max=float(max([r["vdiff"] for r in B], default=np.nan)), vdiff_median=q([r["vdiff"] for r in B], .5))
    Cc = [r for t in sets for r in raw[t]["c"]]
    for tag, sel in (("c_axles", lambda r: r["kind"] in ("rand_axles", "sw_axle2")), ("c_all", lambda r: True)):
        o[tag] = {}
        for bn, lo, hi in BINS:
            rr = [r for r in Cc if sel(r) and lo <= r["nl"] <= hi]
            o[tag][bn] = dict(n=len(rr), gn_direct_P90=q([r["gn_d"] for r in rr], .9), gn_super_P90=q([r["gn_s"] for r in rr], .9),
                              gn_direct_median=q([r["gn_d"] for r in rr], .5), gn_super_median=q([r["gn_s"] for r in rr], .5),
                              vdiff_median=q([r["vdiff"] for r in rr], .5), vdiff_max=float(max([r["vdiff"] for r in rr], default=np.nan)))
    summ[gname] = o

json.dump(dict(model=A.model, mtype=MTYPE, doc=__doc__, summary=summ, raw=raw), open(OUT, "w"))
for g in ("homog_all", "het_all", "all"):
    o = summ[g]; print(g, "(a)", {k: f"{v['max']:.2e}/{v['median']:.2e}" for k, v in o["a"].items()})
    print("   (b)", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in o["b"].items()})
    for bn, v in o["c_axles"].items():
        print(f"   (c) axles nl {bn:4s} n {v['n']:5d} gn P90 direct {v['gn_direct_P90']:.4f} super {v['gn_super_P90']:.4f} vdiff med {v['vdiff_median']:.2e}")
print("saved", OUT, f"{time.time() - t0:.0f}s")
