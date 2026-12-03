"""Numerical load linearity of the TRAINED models (new file, 2026-12-02, added in response to an external review; the earlier
check eaai_v2/checks/linearity.json used untrained networks). Development frames only (structures >= 100 of each family and
section set, edited state; the first 100 were used for checkpoint selection); no sealed data. Inference only.

For every frame: a = sweep load i, b = another sweep load j (40 stored sweep placements, downward), c = a random signed
combination of unit loads at the loadable deck nodes (both signs). Relative errors (max-abs over all member-force components,
divided by the max-abs of the reference response):
  add        P(a + b) vs P(a) + P(b)
  signed     P(-2.5 a + 0.7 c) vs -2.5 P(a) + 0.7 P(c)   (sign change, mixed-sign loads, superposition at once)
  zero       max |P(0)| in N / N m (absolute)
  operator   P(a) vs H a, H = the operator extracted from one batch of unit loads at the loadable deck nodes
Models: L (150 epochs, seeds 0, 1, 2) and, as a contrast, N (150 epochs, seed 0). Float32 network, float64 accumulation.

  python code/eaai2_linearity_trained_L.py --device cuda --n_struct 10 --out eaai_v2/checks/linearity_trained_20261202.json
"""
import argparse, json, os, pickle, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); Y2R = os.path.dirname(HERE); sys.path.insert(0, HERE)
ap = argparse.ArgumentParser(); ap.add_argument("--device", default="cuda"); ap.add_argument("--n_struct", type=int, default=10)
ap.add_argument("--start", type=int, default=100); ap.add_argument("--out", required=True)
ap.add_argument("--selection", default="eaai_v2/results/accum_dev_e150/selection_e150_relabelled.json")
A = ap.parse_args(); os.chdir(Y2R)
import eaai2_evalcore_L as C, eaai2_common_L as EC, loadcases_L as LC  # noqa: E402
C.init("true", A.device, 4); torch = C.torch
sel = json.load(open(A.selection)); RUNS = [("L", 0), ("L", 1), ("L", 2), ("N", 0)]
rng = np.random.default_rng(20261202)
frames = []
for hs in ("homog", "het"):
    for fam in ("arch", "girder", "vierendeel"):
        D = pickle.load(open(C.guard(os.path.join(EC.V2_DEV, f"test_{hs}_{fam}.pkl")), "rb")); Gs = D["graphs"][A.start:A.start + A.n_struct]; del D
        assert A.start >= 100
        for gi, G in enumerate(Gs):
            st = G["states"]["edit"]; kinds = np.array(list(st.get("kinds", G["kinds"]))); sw = np.flatnonzero((kinds == "sw_patch") | (kinds == "sw_axle2"))
            b = C.load_npz(C.resolve_file(G["file"], None)); s = C.edited(b, G["e"], "sqrt2")
            T = np.flatnonzero(LC.Deck(b.pos.numpy(), s.bc_mask_dof.numpy()).loadable); Fz = np.asarray(st["Fz"], np.float64)[sw]
            i, j = rng.choice(len(sw), 2, replace=False); Pm = np.abs(Fz).max()
            c = np.zeros(Fz.shape[1]); c[T] = rng.uniform(-1, 1, len(T)) * Pm
            frames.append(dict(set=hs, fam=fam, gidx=A.start + gi, s=s, T=T, a=Fz[i], b=Fz[j], c=c))
        print("loaded", hs, fam, flush=True)
def flat(o): t, bb = o; return np.concatenate([t.numpy().reshape(len(t), -1), bb.numpy().reshape(len(bb), -1)], 1)
def rel(x, ref): return float(np.abs(x - ref).max() / max(np.abs(ref).max(), 1e-300))
out = dict(definitions=__doc__, n_frames=len(frames), results={})
for lab, sd in RUNS:
    r = [x for x in sel if x["label"] == lab and int(x["seed"]) == sd]; assert len(r) == 1; r = r[0]
    assert C.sha256_file(r["selected"]["ckpt"]) == r["selected"]["sha256"]
    P = C.Predictor(r["model"], r["selected"]["ckpt"], device=A.device); res = {k: [] for k in ("add", "signed", "zero", "operator")}
    for f in frames:
        a, b, c = f["a"], f["b"], f["c"]; n = len(a)
        U = np.zeros((len(f["T"]), n)); U[np.arange(len(f["T"])), f["T"]] = 1.0
        Y = flat(P.forward(f["s"], np.stack([a, b, a + b, c, -2.5 * a + 0.7 * c, np.zeros(n)])))
        H = flat(P.forward(f["s"], U))                                         # (n_deck, outputs): response to +1 N at each deck node
        res["add"].append(rel(Y[0] + Y[1], Y[2])); res["signed"].append(rel(-2.5 * Y[0] + 0.7 * Y[3], Y[4]))
        res["zero"].append(float(np.abs(Y[5]).max())); res["operator"].append(rel(a[f["T"]] @ H, Y[0]))
    out["results"][f"{lab}_s{sd}"] = {k: dict(max=float(np.max(v)), median=float(np.median(v))) for k, v in res.items()}
    out["results"][f"{lab}_s{sd}"]["ckpt"] = r["selected"]["ckpt"]
    print(lab, sd, json.dumps({k: v for k, v in out["results"][f"{lab}_s{sd}"].items() if k != "ckpt"}), flush=True)
    del P; torch.cuda.empty_cache() if A.device.startswith("cuda") else None
out["time"] = time.strftime("%Y-%m-%dT%H:%M:%S%z"); json.dump(out, open(A.out, "w"), indent=1); print("written", A.out)
