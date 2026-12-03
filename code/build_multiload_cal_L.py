"""Build multi-load CALIBRATION sets for the diag8-style decision analysis on the multi-load models (CPU, deterministic).
Same builder functions as code/build_multiload_L.py (imported, not modified); only the file slice, the edit seed and the
random-case seed tag differ:
  graphs : truss_test_audit files [100:250] per family, homog '' and het '_het' (the diag8 calibration files; disjoint in
           geometry from the test files [0:100]; not used by training, which reads het truss_train)
  edit   : one beam I,J x2, e = default_rng(2).integers(n_beams) drawn sequentially per (set, family) file list (as diag8)
  cases  : 20 patch-sweep + 20 two-axle-sweep positions (identical definitions to the test sets) + 10 random cases with seed
           default_rng([100 + i, family, homog/het, 2028]) (not used by the diag8 analysis)
  states : 'edit' only by default (--states edit,base for both)
Output: <out_dir>/cal_{homog|het}_{fam}.pkl, same format as test_*.pkl.
  python code/build_multiload_cal_L.py [out_dir] [--check]
--check: rebuild the first 5 graphs of every TEST pickle with the test-set parameters ([0:100], rng(1), tag 2027) through
the same code path and compare with pilot_L/multiload/test_*.pkl (asserts equality of e, Fz, tN, qb).
"""
import os, sys, glob, pickle, time
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_multiload_L as B

Y2R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def build(ts, fam, start, stop, edit_seed, tag, states=("edit",), limit=None):
    rng = np.random.default_rng(edit_seed); G = []
    files = sorted(glob.glob(f"{B.ROOT}/sprint_x_{fam}{ts}/truss_test_audit/*.npz"))[start:stop]
    for i, f in enumerate(files):
        b = B.load(f); e = int(rng.integers(b.beam_index.shape[1]))
        if limit is not None and i >= limit: break
        be = B.edited(b, e)
        dk = B.LC.Deck(b.pos.numpy(), b.bc_mask_dof.numpy()); P_ref = B.LC.check_original(dk, b.load_vec.numpy())[0]
        fz, kinds, params = B.cases(dk, P_ref, fam, np.random.default_rng([start + i, B.FAMS.index(fam), 0 if ts == "" else 1, tag]))
        st = {}
        for name in states:
            s = be if name == "edit" else b
            tN, qb = B.fe_multi(s, fz); assert np.isfinite(tN).all() and np.isfinite(qb).all()
            st[name] = dict(Fz=np.array(fz), tN=tN, qb=qb)
        G.append(dict(file=f, e=e, P_ref=P_ref, kinds=kinds, params=params, states=st))
    return G


if __name__ == "__main__":
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4"))); t0 = time.time()
    args = [x for x in sys.argv[1:] if not x.startswith("--")]
    if "--check" in sys.argv:
        for ts in ("", "_het"):
            for fam in B.FAMS:
                T = pickle.load(open(f"{Y2R}/pilot_L/multiload/test_{'homog' if ts == '' else 'het'}_{fam}.pkl", "rb"))["graphs"]
                G = build(ts, fam, 0, 100, 1, 2027, states=("edit",), limit=5)
                for g, t in zip(G, T):
                    assert g["file"] == t["file"] and g["e"] == t["e"] and g["kinds"] == t["kinds"]
                    for k in ("Fz", "tN", "qb"):
                        assert np.array_equal(g["states"]["edit"][k], t["states"]["edit"][k]), (ts, fam, k)
                print("check OK", ts or "homog", fam, len(G), flush=True)
        sys.exit(0)
    out_dir = args[0] if args else f"{Y2R}/pilot_L/loadlin/cal_multiload"; os.makedirs(out_dir, exist_ok=True)
    states = tuple(next((x.split("=")[1] for x in sys.argv if x.startswith("--states=")), "edit").split(","))
    for ts in ("", "_het"):
        for fam in B.FAMS:
            G = build(ts, fam, 100, 250, 2, 2028, states=states)
            name = f"cal_{'homog' if ts == '' else 'het'}_{fam}.pkl"
            pickle.dump(dict(meta=dict(doc=__doc__, rand_kinds=B.RAND_KINDS, slice=[100, 250], edit_seed=2, rand_tag=2028, states=states), graphs=G),
                        open(os.path.join(out_dir, name), "wb"))
            print(name, len(G), f"{time.time() - t0:.0f}s", flush=True)
