"""Checks for code/real_dataeff_L.py (CPU; no training). Writes pilot_L/dataeff/check_dataeff.json.
  python code/check_dataeff_L.py [--n_small 8] [--n_item 40]
(a) --geomfrac 1.0 vs the unpatched existing path (real_force_L.py / real_loadlin_L.py executed up to the optimiser): SHA-256
    over all training tensors (pos, load_vec, sections, tN, qb, sc) and test tensors, and over the first 3 mini-batches of
    epoch 1 (same permutation stream), for the four model configs.
(a2) --geomfrac 0.25 (n_train n_item): every item of every kept structure is bit-identical to the corresponding item of the
    full-data path (same sections, load case, labels, sc), and dropped structures contribute nothing.
(b) kept set identical across the four models and seeds 0, 1 (from the executed runs) and equal to kept_files(); nested
    12.5 % c 25 % c 50 % c 100 % for geomseed 0 (full 1500-file lists).
(c) kept counts per family.  (d) kept files are truss_train files only; no kept geometry equals any truss_test_audit /
    truss_test_final geometry (homog or het; content hash of pos, member/beam indices and sections).
"""
import argparse, glob, hashlib, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import real_dataeff_L as DE

ap = argparse.ArgumentParser(); ap.add_argument("--n_small", type=int, default=8); ap.add_argument("--n_item", type=int, default=40)
ap.add_argument("--out", default=os.path.join(os.path.dirname(HERE), "pilot_L", "dataeff", "check_dataeff.json"))
A = ap.parse_args(); OUT = {}
SCR = "/tmp/claude-1000/-home-kewei-code/b09292c2-0136-40e5-ac4d-674eae75f99c/scratchpad/dataeff/chk"
COMMON = ["--out", SCR, "--train", "_het", "--d", "256", "--aug", "3", "--loadaug", "1", "--n_test", "4", "--seed", "0", "--lr", "3e-4"]
MODELS = {"LOADLIN": ["--base", "loadlin", "--arm", "LOADLIN"], "LOADNL": ["--base", "loadlin", "--arm", "LOADLIN", "--ll_nonlin", "1"],
          "F0mix": ["--base", "force", "--arm", "F0"], "F0unit": ["--base", "force", "--arm", "F0", "--loadmix", "unit"]}
TK = ("pos", "load_vec", "beam_Iy", "beam_Iz", "beam_J", "beam_A", "member_A", "tN", "qb", "sc")


def ih(it):
    h = hashlib.sha256()
    for k in TK: h.update(np.ascontiguousarray(getattr(it, k).detach().cpu().numpy()).tobytes())
    return h.hexdigest()


def full_hash(g):
    h = hashlib.sha256()
    for it in g["train"]: h.update(ih(it).encode())
    for key in sorted(g["tests"]):
        for b, be, e in g["tests"][key]:
            for x in (b, be):
                for k in ("load_vec", "beam_Iy", "tN", "qb"): h.update(np.ascontiguousarray(getattr(x, k).numpy()).tobytes())
            h.update(str(e).encode())
    perm = np.random.default_rng(0 + 1000 * 0 + 7).permutation(len(g["train"]))    # epoch 1 stream of real_force_L (seed 0)
    hb = hashlib.sha256()
    for k in range(0, min(48, len(perm)), 16):
        for j in perm[k:k + 16]: hb.update(ih(g["train"][j]).encode())
    return h.hexdigest(), hb.hexdigest(), len(g["train"])


def run(model, extra, n, reference=False, seed=0):
    argv = MODELS[model] + COMMON + ["--n_train", str(n)] + extra
    argv[argv.index("--seed") + 1] = str(seed)
    return DE.run(argv, check=True, reference=reference)


# (a) flag-off identity
OUT["a_geomfrac1_identity"] = {}
for mdl in MODELS:
    r = full_hash(run(mdl, [], A.n_small, reference=True)); p = full_hash(run(mdl, ["--geomfrac", "1.0", "--geomseed", "0"], A.n_small))
    OUT["a_geomfrac1_identity"][mdl] = dict(reference=r, geomfrac1=p, identical=r == p)
    print("(a)", mdl, "items", r[2], "data sha", r[0][:16], "first-3-batches sha", r[1][:16], "identical", r == p, flush=True)

# (a2) + (b, executed): item-level equality of kept structures; kept sets across models / seeds
OUT["a2_item_identity"] = {}; kept_runs = {}
for mdl in MODELS:
    gf = run(mdl, ["--geomfrac", "1.0"], A.n_item); gs = run(mdl, ["--geomfrac", "0.25", "--geomseed", "0"], A.n_item)
    per = 4; full_items = [ih(it) for it in gf["train"]]; sub_items = [ih(it) for it in gs["train"]]
    exp, off = [], 0
    for fam in DE.FAMS:
        fl = DE.all_train_files(DE.ROOT_DEFAULT, fam, "_het")[:A.n_item]
        for f in gs["_DE_KEPT"][fam]:
            i = fl.index(f); exp += full_items[(off + i) * per:(off + i + 1) * per]
        off += len(fl)
    ok = exp == sub_items
    OUT["a2_item_identity"][mdl] = dict(n_sub_items=len(sub_items), n_full_items=len(full_items), kept=[len(gs["_DE_KEPT"][f]) for f in DE.FAMS], identical=ok)
    print("(a2)", mdl, "sub items", len(sub_items), "of", len(full_items), "kept", [len(gs["_DE_KEPT"][f]) for f in DE.FAMS], "items identical to full path", ok, flush=True)
    kept_runs[(mdl, 0)] = {f: list(gs["_DE_KEPT"][f]) for f in DE.FAMS}
    kept_runs[(mdl, 1)] = {f: list(run(mdl, ["--geomfrac", "0.25", "--geomseed", "0"], A.n_item, seed=1)["_DE_KEPT"][f]) for f in DE.FAMS}
ref = {f: [x for x in DE.kept_files(DE.ROOT_DEFAULT, f, "_het", 0.25, 0) if x in DE.all_train_files(DE.ROOT_DEFAULT, f, "_het")[:A.n_item]] for f in DE.FAMS}
same = all({f: sorted(v[f]) for f in DE.FAMS} == {f: sorted(ref[f]) for f in DE.FAMS} for v in kept_runs.values())
OUT["b_executed_same_across_models_seeds"] = dict(runs=[f"{m}/seed{s}" for m, s in kept_runs], identical=same)
print("(b) executed kept sets identical across", len(kept_runs), "runs (4 models x seeds 0,1) and = kept_files():", same, flush=True)

# (b) nesting, (c) counts, (d) disjointness — full 1500-file lists
fr = (0.125, 0.25, 0.5, 1.0); OUT["b_nested"] = {}; OUT["c_counts"] = {}; OUT["d"] = {}


def ghash(f):
    z = np.load(f); h = hashlib.sha256()
    for k in ("pos", "member_index", "beam_index", "beam_Iy", "beam_Iz", "beam_A", "member_A"): h.update(np.ascontiguousarray(z[k]).tobytes())
    return h.hexdigest()


tot = 0
for fam in DE.FAMS:
    ks = {x: set(DE.kept_files(DE.ROOT_DEFAULT, fam, "_het", x, 0)) for x in fr}
    nested = all(ks[fr[i]] <= ks[fr[i + 1]] for i in range(3))
    other = set(DE.kept_files(DE.ROOT_DEFAULT, fam, "_het", 0.25, 1))
    alltr = DE.all_train_files(DE.ROOT_DEFAULT, fam, "_het")
    OUT["b_nested"][fam] = dict(nested=nested, overlap_25pct_geomseed0_vs_geomseed1=len(ks[0.25] & other))
    OUT["c_counts"][fam] = dict(N=len(alltr), **{str(x): len(ks[x]) for x in fr}); tot += len(ks[0.25])
    in_train = all("/truss_train/" in f and f"sprint_x_{fam}_het/" in f for f in ks[0.25]) and ks[1.0] == set(alltr[:1500])
    kh = {ghash(f) for f in ks[0.25]}; nt, coll = 0, 0
    for ts in ("", "_het"):
        for sp in ("truss_test_audit", "truss_test_final"):
            for f in sorted(glob.glob(f"{DE.ROOT_DEFAULT}/sprint_x_{fam}{ts}/{sp}/*.npz")):
                nt += 1; coll += ghash(f) in kh
    OUT["d"][fam] = dict(kept_all_in_het_truss_train=in_train, n_test_files_compared=nt, geometry_collisions=coll, n_kept_distinct_geometries=len(kh))
    print(f"(b) {fam}: nested {nested}; 25% overlap geomseed0 vs 1: {len(ks[0.25] & other)} | (c) N {len(alltr)} kept",
          {x: len(ks[x]) for x in fr}, f"| (d) in het truss_train {in_train}, test files compared {nt}, collisions {coll}", flush=True)
OUT["c_counts"]["total_25pct"] = tot
OUT["kept_sha256_25pct_geomseed0"] = DE.kept_hash([f for fam in DE.FAMS for f in DE.kept_files(DE.ROOT_DEFAULT, fam, "_het", 0.25, 0)])
print("kept-list sha256 (25 %, geomseed 0, full lists):", OUT["kept_sha256_25pct_geomseed0"])
os.makedirs(os.path.dirname(A.out), exist_ok=True); json.dump(OUT, open(A.out, "w"), indent=1); print("->", A.out)
