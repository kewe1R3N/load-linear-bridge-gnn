"""CPU time per structure for a 40-position sweep (the sw_patch + sw_axle2 cases of the fixed test sets): F0 direct vs F0
superposition of unit-load responses vs LOADLIN (forward_all batched, forward_multi, and its own superposition).
Median-size het test graph per family (by node count, edited state), median of --rep repeats after one warm-up.
  python code/cost_super_L.py F0.pt LOADLIN.pt [--threads 4] [--rep 9] [--out pilot_L/unitload/cost_super.json]
"""
import argparse, json, os, pickle, sys, types, time
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np
Y2R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser(); ap.add_argument("f0"); ap.add_argument("loadlin"); ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--rep", type=int, default=9); ap.add_argument("--out", default=f"{Y2R}/pilot_L/unitload/cost_super.json")
A = ap.parse_args()
src = open(f"{Y2R}/code/real_force_L.py").read().split("\n")
defs = "\n".join(src[:next(i for i, l in enumerate(src) if l.startswith("t0 = time.time(); train"))]).replace('dev = "cuda"', 'dev = "cpu"')
sys.argv = ["real_force_L.py", "--out", "/tmp", "--arm", "F0", "--train", "_het", "--d", "256"]
g = {"__file__": f"{Y2R}/code/real_force_L.py", "__name__": "rfl"}; exec(compile(defs, f"{Y2R}/code/real_force_L.py", "exec"), g)
torch, L, collate, load = (g[k] for k in ("torch", "L", "collate", "load")); torch.set_num_threads(A.threads)
sys.path.insert(0, f"{Y2R}/code"); import loadcases_L as LC, models_loadlin_L as LL
f0 = L.GNNForceL(d=256, global_mode="vnode"); f0.load_state_dict(torch.load(A.f0, map_location="cpu")); f0.eval()
ll = LL.GNNLoadLin(d=256); ll.load_state_dict(torch.load(A.loadlin, map_location="cpu")); ll.eval()


def items(s, Fz):
    out = []
    for fz in Fz:
        c = types.SimpleNamespace(**vars(s)); X = np.zeros((len(fz), 3)); X[:, 2] = fz; c.load_vec = torch.tensor(X); out.append(c)
    return out


def tmed(fn):
    fn(); ts = []
    for _ in range(A.rep):
        t = time.perf_counter(); fn(); ts.append(time.perf_counter() - t)
    return float(np.median(ts))


res = {}
for fam in ("vierendeel", "arch", "girder"):
    D = pickle.load(open(f"{Y2R}/pilot_L/multiload/test_het_{fam}.pkl", "rb"))
    nn_ = [len(G["states"]["edit"]["Fz"][0]) for G in D["graphs"]]; G = D["graphs"][int(np.argsort(nn_)[len(nn_) // 2])]
    b = load(G["file"]); s = types.SimpleNamespace(**vars(b))
    for k in ("beam_Iy", "beam_Iz", "beam_J"):
        v = getattr(b, k).clone(); v[G["e"]] *= 2.0; setattr(s, k, v)
    kinds = np.array(G["kinds"]); Fz = G["states"]["edit"]["Fz"][np.isin(kinds, ("sw_patch", "sw_axle2"))]          # (40, Nn)
    ld = np.flatnonzero(LC.Deck(b.pos.numpy(), b.bc_mask_dof.numpy()).loadable); n = len(ld)
    U = np.zeros((n, len(Fz[0]))); U[np.arange(n), ld] = -1.0; c = torch.tensor(-Fz[:, ld])
    with torch.no_grad():
        Bsw, Bu = collate(items(s, Fz)), collate(items(s, U)); B1 = collate([s])
        F40 = torch.tensor(Fz, dtype=torch.float32).unsqueeze(-1) * torch.tensor([0, 0, 1.0])
        Fu = torch.tensor(U, dtype=torch.float32).unsqueeze(-1) * torch.tensor([0, 0, 1.0])
        H = f0.forward_all(Bu); Mt = s.member_index.shape[1]; Ht = H["truss"].double().reshape(n, Mt); Hb = H["beam"].double().reshape(n, -1, 6)
        sup = lambda Ht, Hb: (c @ Ht, torch.einsum("ck,kbj->cbj", c, Hb))
        r = dict(n_nodes=len(Fz[0]), n_loadable=n, n_members=Mt + s.beam_index.shape[1], file=G["file"],
                 F0_direct_40=tmed(lambda: f0.forward_all(collate(items(s, Fz)))),
                 F0_super_unit_calls=tmed(lambda: f0.forward_all(collate(items(s, U)))),
                 F0_super_combine_40=tmed(lambda: sup(Ht, Hb)),
                 LOADLIN_forward_all_40=tmed(lambda: ll.forward_all(collate(items(s, Fz)))),
                 LOADLIN_forward_multi_40=tmed(lambda: ll.forward_multi(B1, F40)),
                 LOADLIN_super_unit_multi=tmed(lambda: ll.forward_multi(B1, Fu)),
                 F0_direct_1=tmed(lambda: f0.forward_all(collate(items(s, Fz[:1])))))
        r["F0_super_total_40"] = r["F0_super_unit_calls"] + r["F0_super_combine_40"]
        r["LOADLIN_super_total_40"] = r["LOADLIN_super_unit_multi"] + r["F0_super_combine_40"]
        r["graph_evals"] = dict(F0_direct=40, F0_super=n, LOADLIN_forward_all=40, LOADLIN_forward_multi="1 structure stream + 40 load streams",
                                LOADLIN_super="1 structure stream + n_loadable load streams")
    res[fam] = r; print(fam, json.dumps(r), flush=True)
json.dump(dict(threads=A.threads, rep=A.rep, f0=A.f0, loadlin=A.loadlin, results=res), open(A.out, "w"), indent=1); print("saved", A.out)
