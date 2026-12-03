"""Unit tests for models_L.py on synthetic frames (no project data needed).
Run: /home/kewei/miniforge3/envs/y2r/bin/python -I tests_L.py   (from this folder: python -I tests_L.py <this dir>)
Checks
  T1 matrix-free K is symmetric and the direct solve has zero residual
  T2 displacements and beam local end forces equal OpenSees (elasticBeamColumn + Truss, same vecxz)
  T3 block-Jacobi PCG converges to the direct solution
  T4 GNNForceL (all variants) runs, gives finite outputs and gradients
  T5 P3 exactness: uniform E scaling leaves forces unchanged; uniform load scaling scales them linearly
"""
import sys, types
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()))
import numpy as np
import torch
import models_L as L
from synth_L import make_frame

torch.manual_seed(0)
rng = np.random.default_rng(0)


def dense_K(b):
    n = b.pos.shape[0]; K = torch.zeros(6 * n, 6 * n, dtype=torch.float64)
    for c in range(6 * n):
        e = torch.zeros(n, 6, dtype=torch.float64); e.view(-1)[c] = 1.0
        K[:, c] = L.element_forces(e, b)["fint"].reshape(-1)
    return K


def direct_solve(b):
    K = dense_K(b); n = b.pos.shape[0]
    free = (1 - b.bc_mask_dof).reshape(-1).bool()
    f = torch.cat([b.load_vec[:, :3], torch.zeros(n, 3, dtype=torch.float64)], -1).reshape(-1)
    u = torch.zeros(6 * n, dtype=torch.float64)
    u[free] = torch.linalg.solve(K[free][:, free], f[free])
    return K, u.view(n, 6)


def opensees_solve(b):
    import openseespy.opensees as ops
    pos = b.pos.numpy(); bi = b.beam_index.numpy(); mi = b.member_index.numpy()
    vxz = L.default_vecxz(b.pos[b.beam_index[1]] - b.pos[b.beam_index[0]]).numpy()
    ops.wipe(); ops.model("basic", "-ndm", 3, "-ndf", 6)
    for k, p in enumerate(pos): ops.node(k + 1, *map(float, p))
    for k, f in enumerate(b.bc_mask_dof.numpy()):
        if f.any(): ops.fix(k + 1, *[int(x) for x in f])
    tags = []
    for e in range(bi.shape[1]):
        ops.geomTransf("Linear", e + 1, *map(float, vxz[e]))
        ops.element("elasticBeamColumn", e + 1, int(bi[0, e]) + 1, int(bi[1, e]) + 1, float(b.beam_A[e]), float(b.beam_E[e]),
                    float(b.beam_G[e]), float(b.beam_J[e]), float(b.beam_Iy[e]), float(b.beam_Iz[e]), e + 1)
        tags.append(e + 1)
    ttags = []
    for t in range(mi.shape[1]):
        ops.uniaxialMaterial("Elastic", 100000 + t, float(b.member_E[t]))
        ops.element("Truss", 50000 + t, int(mi[0, t]) + 1, int(mi[1, t]) + 1, float(b.member_A[t]), 100000 + t)
        ttags.append(50000 + t)
    ops.timeSeries("Linear", 1); ops.pattern("Plain", 1, 1)
    for k, f in enumerate(b.load_vec.numpy()):
        if np.abs(f).sum() > 0: ops.load(k + 1, float(f[0]), float(f[1]), float(f[2]), 0.0, 0.0, 0.0)
    ops.system("BandGeneral"); ops.numberer("RCM"); ops.constraints("Plain")
    ops.integrator("LoadControl", 1.0); ops.algorithm("Linear"); ops.analysis("Static"); assert ops.analyze(1) == 0
    u = np.array([ops.nodeDisp(k + 1) for k in range(len(pos))])
    fl = np.array([ops.eleResponse(t, "localForce") for t in tags])
    tN = np.array([ops.eleResponse(t, "axialForce")[0] for t in ttags])
    return u, fl, tN


def rel(a, b):
    return float((a - b).abs().max() / b.abs().max().clamp(min=1e-30))


ok = True
def check(name, cond, info=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name + (f"  [{info}]" if info else "")); ok &= bool(cond)


b = make_frame()
K, u = direct_solve(b)
check("T1 K symmetric", rel(K, K.T) < 1e-10 or (K - K.T).abs().max() / K.abs().max() < 1e-10, f"{float((K-K.T).abs().max()/K.abs().max()):.1e}")
check("T1 residual of direct solve", float(L.residual(u, b).abs().max() / b.load_vec.abs().max()) < 1e-8)

try:
    uo, flo, tNo = opensees_solve(b)
    ef = L.element_forces(u, b)
    check("T2 displacements = OpenSees", rel(u, torch.tensor(uo)) < 1e-6, f"{rel(u, torch.tensor(uo)):.1e}")
    check("T2 beam local forces = OpenSees", rel(ef["beam_local"], torch.tensor(flo)) < 1e-6, f"{rel(ef['beam_local'], torch.tensor(flo)):.1e}")
    check("T2 truss N = OpenSees", rel(ef["truss_N"], torch.tensor(tNo)) < 1e-6, f"{rel(ef['truss_N'], torch.tensor(tNo)):.1e}")
except ImportError as e:
    check("T2 OpenSees available", False, str(e))

nfree = int((1 - b.bc_mask_dof).sum())
for steps in (10, 50, nfree):
    up = L.pcg_refine(torch.zeros_like(u), b, steps)
    print(f"     PCG {steps:4d} steps: rel. displacement error {rel(up, u):.2e}")
check("T3 PCG converges", rel(L.pcg_refine(torch.zeros_like(u), b, nfree), u) < 1e-6)


def batch2(b1, b2):
    n1 = b1.pos.shape[0]
    cat = lambda k: torch.cat([getattr(b1, k), getattr(b2, k)])
    return types.SimpleNamespace(
        pos=cat("pos").float(), beam_index=torch.cat([b1.beam_index, b2.beam_index + n1], 1),
        member_index=torch.cat([b1.member_index, b2.member_index + n1], 1),
        **{k: cat(k).float() for k in ("beam_A", "beam_E", "beam_G", "beam_Iy", "beam_Iz", "beam_J", "member_A",
                                        "member_E", "load_vec", "bc_mask_dof")},
        batch=torch.cat([b1.batch, b2.batch + 1]))


B = batch2(make_frame(seed=1), make_frame(nx=5, ny=2, seed=2))
variants = {"GS vnode": dict(global_mode="vnode"), "GS attn": dict(global_mode="attn"),
            "GS deep20": dict(global_mode="deep", n_layers=20), "GS no-global": dict(global_mode="none"),
            "GS no-stiffness": dict(use_stiffness=False), "GS non-invariant": dict(invariant=False),
            "GS-D": dict(decode="disp"), "GS-R r=2": dict(decode="disp", refine_steps=2)}
for name, kw in variants.items():
    m = L.GNNForceL(d=64, **kw).eval()
    o = m.forward_force(B)
    loss = o["truss"].pow(2).mean() + o["beam"].pow(2).mean()
    loss.backward()
    g = sum(p.grad.abs().sum() for p in m.parameters() if p.grad is not None)
    check(f"T4 {name}: finite outputs and gradient", bool(torch.isfinite(o['beam']).all() and torch.isfinite(o['truss']).all() and torch.isfinite(g) and g > 0))

    if kw.get("invariant", True):
        with torch.no_grad():
            o0 = m.forward_force(B)
            BE = types.SimpleNamespace(**vars(B)); BE.beam_E = B.beam_E * 3; BE.beam_G = B.beam_G * 3; BE.member_E = B.member_E * 3
            oE = m.forward_force(BE)
            BF = types.SimpleNamespace(**vars(B)); BF.load_vec = B.load_vec * 2
            oF = m.forward_force(BF)
        dE = max(rel(oE["beam"], o0["beam"]), rel(oE["truss"], o0["truss"]))
        dF = max(rel(oF["beam"], 2 * o0["beam"]), rel(oF["truss"], 2 * o0["truss"]))
        check(f"T5 {name}: E x3 invariant, load x2 linear", dE < 1e-4 and dF < 1e-4, f"E {dE:.1e}, load {dF:.1e}")

print("ALL PASS" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
