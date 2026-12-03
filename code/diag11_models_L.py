"""diag11: model unit-response matrices and direct predictions on the shared D/E samples.
  python code/diag11_models_L.py MODEL.pt [--direct] [--threads 6]
Model type as diag10_models_L (GNNLoadLin 'lift.weight', GNNGreenNGO 'phi_t*' with the launched config, else F0 vnode).
Per test structure (state edit, the 600 of feH_edit.pkl):
  Hm      (n_ld, Mt + 6 Mb) response to a downward unit load (-1 N) at every loadable node (one batched call), float32 out.
  --direct: direct prediction for every vector of samples_DE.pkl in the downward distributions D_DISTS (iid_pos, alt,
          sin_pos): load Fz = -a on the loadable nodes (model input in N; a is unit-norm, so it is rescaled by
          P_RANGE mid of the family, P_mid = mean of the range, and the output divided by P_mid again; for a degree-1
          positively homogeneous model this is immaterial, cf. diag10 D0a).
Output: pilot_L/diag11/models/<model>.pkl {testset: [ {Hm, direct: {dist: (n, D)}} ]}
"""
import argparse, os, pickle, time, types
import numpy as np
import diag10_common_L as C
import diag11_common_L as D

ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("--direct", action="store_true"); ap.add_argument("--threads", type=int, default=6)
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
OUT = f"{C.Y2R}/pilot_L/diag11/models"; os.makedirs(OUT, exist_ok=True)
cache = pickle.load(open(f"{C.Y2R}/pilot_L/diag10/feH_edit.pkl", "rb"))
SMP = pickle.load(open(f"{C.Y2R}/pilot_L/diag11/samples_DE.pkl", "rb")) if A.direct else None


def run(s, Fz):
    """Fz (K, Nn) -> (K, Mt + 6 Mb) float64 of float32 outputs, batched in chunks of 75 graphs."""
    out = []
    for c0 in range(0, len(Fz), 75):
        items = []
        for fz in Fz[c0:c0 + 75]:
            c = types.SimpleNamespace(**vars(s)); X = np.zeros((len(fz), 3)); X[:, 2] = fz; c.load_vec = torch.tensor(X); items.append(c)
        with torch.no_grad():
            o = m.forward_all(C.collate(items))
        n, mt, mb = len(items), s.member_index.shape[1], s.beam_index.shape[1]
        out.append(C.flat(o["truss"].double().reshape(n, mt).numpy(), o["beam"].double().reshape(n, mb, 6).numpy()))
    return np.concatenate(out)


t0 = time.time(); res = {}
for si, ts in enumerate(C.TESTSETS):
    fam = ts.split("_")[1]; Pm = float(np.mean(D.LC.P_RANGE[fam])); res[ts] = []
    for k, ((gi, G, b, be, ld), ch) in enumerate(zip(C.iter_testset(ts, len(cache[ts])), cache[ts])):
        assert ch["file"] == G["file"] and np.array_equal(ch["ld"], ld)
        n = be.pos.shape[0]; U = np.zeros((len(ld), n)); U[np.arange(len(ld)), ld] = -1.0
        rec = dict(Hm=run(be, U).astype(np.float32))
        if A.direct:
            assert SMP[ts][k]["file"] == G["file"]; rec["direct"] = {}
            for dn in D.D_DISTS:
                a = SMP[ts][k][dn]; Fz = np.zeros((len(a), n)); Fz[:, ld] = -a * Pm
                rec["direct"][dn] = (run(be, Fz) / Pm).astype(np.float32)
        res[ts].append(rec)
    print(ts, len(res[ts]), f"{time.time() - t0:.0f}s", flush=True)
pickle.dump(dict(model=A.model, mtype=MTYPE, res=res), open(f"{OUT}/" + os.path.basename(A.model).replace(".pt", ".pkl"), "wb"))
print("saved", f"{time.time() - t0:.0f}s")
