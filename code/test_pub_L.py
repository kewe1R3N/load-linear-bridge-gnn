"""Unit checks for baselines_pub_L (run from y2r/): python code/test_pub_L.py [--f0 path/to/F0.pt]
1. MMPN channel-replicated element forces == per-channel loop.   2. StructGNN pseudo-node graph (slices, chain, layers).
3. Symmetry checks on real test graphs, for F0, StructGNN, MMPN-approx (random init; F0 also trained if --f0 given):
   node permutation, rigid translation, rotation about the vertical axis (FE labels of non-vertical members are invariant),
   uniform E/G scaling (FE forces invariant), load scaling x2 (FE forces x2).  Reported: max |change| / max |pred|."""
import argparse, glob, math, os, sys, types
import numpy as np, scipy.sparse.linalg as spla, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import models_L as L, baselines_L as BL, baselines_pub_L as P

ap = argparse.ArgumentParser(); ap.add_argument("--f0", default=""); ap.add_argument("--root", default="/home/kewei/FEA")
a = ap.parse_args(); torch.manual_seed(0); torch.set_num_threads(4); dev = "cuda" if torch.cuda.is_available() else "cpu"
KEYS = ("beam_A", "beam_E", "beam_G", "beam_Iy", "beam_Iz", "beam_J", "member_A", "member_E", "load_vec", "bc_mask_dof")


def load(f):   # as real_force_L.load
    z = np.load(f); t = lambda k: torch.tensor(z[k].astype(np.float64))
    b = types.SimpleNamespace(pos=t("pos"), beam_index=torch.tensor(z["beam_index"]).long(), member_index=torch.tensor(z["member_index"]).long(),
                              **{k: t(k) for k in KEYS})
    b.tN = t("member_N").reshape(-1); b.qb = t("beam_basic").reshape(-1, 6)
    return b


def collate(items):   # as real_force_L.collate
    off = 0; bi, mi, pos, batch = [], [], [], []
    for g, b in enumerate(items):
        bi.append(b.beam_index + off); mi.append(b.member_index + off); pos.append(b.pos)
        batch.append(torch.full((b.pos.shape[0],), g, dtype=torch.long)); off += b.pos.shape[0]
    B = types.SimpleNamespace(beam_index=torch.cat(bi, 1).to(dev), member_index=torch.cat(mi, 1).to(dev),
                              pos=torch.cat(pos).float().to(dev), batch=torch.cat(batch).to(dev))
    for k in KEYS: setattr(B, k, torch.cat([getattr(b, k) for b in items]).float().to(dev))
    return B


def fe(b):     # as real_force_L.fe
    fr = BL.free_dofs(b); K = BL.assemble(b)[fr][:, fr]
    u = np.zeros(6 * b.pos.shape[0]); u[fr] = spla.spsolve(K.tocsc(), BL.load_vector(b)[fr])
    ef = L.element_forces(torch.tensor(u.reshape(-1, 6)), b)
    return ef["truss_N"].double().reshape(-1), L.basic_from_local_torch(ef["beam_local"]).double()


items = [load(sorted(glob.glob(f"{a.root}/sprint_x_{fam}_het/truss_test_audit/*.npz"))[0]) for fam in ("vierendeel", "arch", "girder")]
B = collate(items)

# ---- 1. replicated channels
mm = P.MMPNApprox(d=64, n_layers=2, C=3).to(dev)
U = torch.randn(B.pos.shape[0], 6, 3, device=dev) * 1e-3
Mt, Mb = B.member_index.shape[1], B.beam_index.shape[1]
one = torch.ones(Mt, 1, device=dev), torch.ones(Mb, 12, device=dev)
me, fint = mm._stiff_msg(U, mm._replicate(B, 3), one[0], one[1], Mt, Mb)
err = 0.0
for c in range(3):
    ef = L.element_forces(U[:, :, c], B)
    err = max(err, float((fint[:, :, c] - ef["fint"]).abs().max() / ef["fint"].abs().max()),
              float((me[Mt:, 12 * c:12 * c + 12] - ef["beam_local"]).abs().max() / ef["beam_local"].abs().max()),
              float((me[:Mt, 12 * c] - ef["truss_N"]).abs().max() / ef["truss_N"].abs().max()))
print(f"[1] MMPN replicated-channel stiffness messages vs per-channel loop: max rel diff {err:.1e}")

# ---- 2. pseudo graph
sg = P.StructGNNPub(hidden=32).to(dev)
sid, ns, counts, pf, pg = sg._pseudo(B)
for g, it in enumerate(items):
    ux = len(np.unique(it.pos[:, 0].numpy().round(3)))
    print(f"[2] graph {g}: nodes {it.pos.shape[0]}, slices (= pseudo nodes = layer_num) {int(ns[g])}, unique x {ux}, "
          f"counts (slices, z-levels, transverse) {counts[(B.batch == g).nonzero()[0, 0]].tolist()}, "
          f"slice loads sum {float(pf[pg == g][:, 4:].sum()):.1f} vs graph load sum {float(it.load_vec.sum()):.1f}")
x, src, dst, e, r, gnode = sg._features(B)
print(f"[2] StructGNN graph: {x.shape[0]} nodes ({B.pos.shape[0]} member nodes + {pf.shape[0]} pseudo), {src.shape[0]} directed edges")


# ---- 3. symmetries
def transform(it, kind):
    c = types.SimpleNamespace(**vars(it))
    if kind == "perm":
        n = it.pos.shape[0]; p = torch.randperm(n); inv = torch.empty_like(p); inv[p] = torch.arange(n)
        c.pos = it.pos[p]; c.load_vec = it.load_vec[p]; c.bc_mask_dof = it.bc_mask_dof[p]
        c.beam_index = inv[it.beam_index]; c.member_index = inv[it.member_index]
    elif kind == "translate":
        c.pos = it.pos + torch.tensor([13.7, -4.2, 2.5], dtype=it.pos.dtype)
    elif kind == "rotz":
        th = math.radians(37.0); R = torch.tensor([[math.cos(th), -math.sin(th), 0], [math.sin(th), math.cos(th), 0], [0, 0, 1]], dtype=it.pos.dtype)
        c.pos = it.pos @ R.T; c.load_vec = it.load_vec @ R.T
    elif kind == "Escale":
        for k in ("beam_E", "beam_G", "member_E"): setattr(c, k, getattr(it, k) * 3.0)
    elif kind == "load2":
        c.load_vec = it.load_vec * 2.0
    return c


def nonvertical(it):
    d = it.pos[it.beam_index[1]] - it.pos[it.beam_index[0]]
    return (d[:, 2].abs() / d.norm(dim=-1)) < 0.99


def preds(m, its):
    with torch.no_grad():
        o = m.forward_all(collate(its))
    out, t0, b0 = [], 0, 0
    for it in its:
        mt, mb = it.member_index.shape[1], it.beam_index.shape[1]
        out.append((o["truss"][t0:t0 + mt].double().cpu(), o["beam"][b0:b0 + mb].double().cpu())); t0 += mt; b0 += mb
    return out


def check(name, m):
    m.eval(); base = preds(m, items); row = {}
    for kind, factor in (("perm", 1.0), ("translate", 1.0), ("rotz", 1.0), ("Escale", 1.0), ("load2", 2.0)):
        tr = [transform(it, kind) for it in items]; pr = preds(m, tr); worst = 0.0
        for it, (t0_, b0_), (t1_, b1_) in zip(items, base, pr):
            sel = nonvertical(it) if kind == "rotz" else torch.ones(it.beam_index.shape[1], dtype=torch.bool)
            ref = max(float(b0_.abs().max()), float(t0_.abs().max()) if t0_.numel() else 0.0, 1e-30)
            worst = max(worst, float((b1_[sel] - factor * b0_[sel]).abs().max()) / ref,
                        float((t1_ - factor * t0_).abs().max()) / ref if t0_.numel() else 0.0)
        row[kind] = worst
    print(f"[3] {name:28s} " + "  ".join(f"{k} {v:.1e}" for k, v in row.items()), flush=True)


# FE reference: the label symmetries themselves
row = {}
for kind, factor in (("rotz", 1.0), ("Escale", 1.0), ("load2", 2.0)):
    w = 0.0
    for it in items:
        c = transform(it, kind); tN, qb = fe(c); t0_, b0_ = fe(it); sel = nonvertical(it)
        ref = float(b0_.abs().max())
        w = max(w, float((qb[sel] - factor * b0_[sel]).abs().max()) / ref, float((tN - factor * t0_).abs().max()) / ref)
    row[kind] = w
print("[3] FE labels (reference)          " + "  ".join(f"{k} {v:.1e}" for k, v in row.items()) + "   (rotz: non-vertical members; vertical members' local axes follow the global-Z vecxz rule)")
check("F0 (random init)", L.GNNForceL(d=64, global_mode="vnode").to(dev))
if a.f0:
    f0 = L.GNNForceL(d=256, global_mode="vnode").to(dev); f0.load_state_dict(torch.load(a.f0, map_location=dev)); check("F0 (trained, " + os.path.basename(a.f0)[:18] + ")", f0)
sg = P.StructGNNPub(hidden=64).to(dev)
sg.fit_norm([collate(items)]); sg.fit_norm_targets(items)
check("StructGNN (random init)", sg)
check("MMPN-approx (random init)", P.MMPNApprox(d=64, n_layers=3).to(dev))
