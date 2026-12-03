"""Pilot 5 (idea-creator, 2026-11-10): ideas A, B, H on the synthetic linear frames of pilot 1. NOT paper evidence.
All arms: GS direct heads, vnode, d = 128, 240k graph presentations (same as 'A base 120 epochs': 0.0733 / 0.0729).
  A4k / A8k : 4000 x 60 and 8000 x 30 distinct structures (optimisation vs structural diversity)
  Bcap      : 2000 x 120, loss = base + capacity-weighted utilisation-error bound (mean over members)
  Btail     : Bcap + mean of the worst 20 % of the bound in the batch
  Hdir      : 2000 x 120, section directors (local y axis of each member) added to the edge inputs
"""
import argparse, json, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import models_L as L
from pilot_synth_L import sample, edited, forces, utilisation, collate, predict_u_or_forces, loss_fn
FY = 355e6
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--arms", required=True); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); dev = "cuda"
ARMS = {"A4k": (4000, 60, "base"), "A8k": (8000, 30, "base"), "Bcap": (2000, 120, "cap"), "Btail": (2000, 120, "tail"),
        "Hdir": (2000, 120, "dir"), "Bl1": (2000, 120, "l1")}


def bound(m, B):
    """Capacity-weighted bound on |u_pred - u_FE| per member (beams then trusses), from signed force errors."""
    o = m.forward_all(B); tN, qb = forces(B.u, B); e = o["beam"] - qb.float()
    A, Iy, Iz = B.beam_A, B.beam_Iy, B.beam_Iz
    Sy, Sz = Iy / (0.5 * torch.sqrt(12 * Iy / A)), Iz / (0.5 * torch.sqrt(12 * Iz / A))
    bi = e[:, 0].abs() / (FY * A) + torch.maximum(e[:, 2].abs() / (FY * Sy) + e[:, 4].abs() / (FY * Sz),
                                                   e[:, 3].abs() / (FY * Sy) + e[:, 5].abs() / (FY * Sz))
    bt = (o["truss"] - tN.float()).abs() / (FY * B.member_A)
    return torch.cat([bi, bt])


class WithDirector(L.GNNForceL):
    """Idea H (minimal form): append each member's local y axis (section director, sign-free: outer-product terms) to
    the edge inputs. Uses the generators' vecxz rule (models_L.default_vecxz)."""
    def __init__(self, **kw):
        super().__init__(**kw); d = kw.get("d", 256)
        self.edge_enc = L._mlp(L.D_EDGE + 6, d // 4, d // 4, 2)
        dm = 2 * d + L.D_EDGE + 6
        self.truss_head = L._mlp(dm, d, 1, 3, 0.05); self.beam_head = L._mlp(dm, d, 6, 3, 0.05)

    def _edges(self, b, kref, Lref):
        src, dst, e, M = super()._edges(b, kref, Lref)
        dvec = b.pos[dst].float() - b.pos[src].float()
        R, _ = L.local_frames(b.pos.float(), torch.stack([src, dst]), L.default_vecxz(dvec))
        y = R[:, 1]
        yy = torch.stack([y[:, 0] ** 2, y[:, 1] ** 2, y[:, 2] ** 2, y[:, 0] * y[:, 1], y[:, 0] * y[:, 2], y[:, 1] * y[:, 2]], -1)
        return src, dst, torch.cat([e, yy], -1), M


test = [sample(900_000 + i) for i in range(200)]
rng = np.random.default_rng(1); edits = [int(rng.integers(b.beam_index.shape[1])) for b in test]
test_e = [edited(b, e) for b, e in zip(test, edits)]; res = {}
for name in a.arms.split(","):
    n, epochs, kind = ARMS[name]; t0 = time.time()
    train = [sample(10_000 + i) for i in range(n)]
    torch.manual_seed(a.seed)
    m = (WithDirector(d=128, global_mode="vnode") if kind == "dir" else L.GNNForceL(d=128, global_mode="vnode")).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for ep in range(epochs):
        m.train(); perm = np.random.default_rng(ep + 1000 * a.seed).permutation(n)
        for k in range(0, n, 16):
            B = collate([train[j] for j in perm[k:k + 16]], dev); l = loss_fn(m, B)
            if kind == "l1":   # control: same extra-L1 form as Bcap but in the load-normalised units of the base loss
                o = m.forward_all(B); tN, qb = forces(B.u, B); sF, Lref, _ = L.graph_scales(B); gm = L.graph_of_members(B); Mt = B.member_index.shape[1]
                sc = torch.cat([sF[gm[Mt:]].unsqueeze(-1), (sF * Lref)[gm[Mt:]].unsqueeze(-1).expand(-1, 5)], -1)
                eb = ((o["beam"] - qb.float()) / sc).abs()
                l = l + torch.cat([eb[:, 0] + torch.maximum(eb[:, 2] + eb[:, 4], eb[:, 3] + eb[:, 5]), (o["truss"] - tN.float()).abs() / sF[gm[:Mt]]]).mean()
            if kind in ("cap", "tail"):
                bd = bound(m, B); l = l + bd.mean()
                if kind == "tail": l = l + bd.topk(max(1, bd.numel() // 5)).values.mean()
            opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        sched.step()
    m.eval(); do, de = [], []
    for b, be, e in zip(test, test_e, edits):
        p, pe = predict_u_or_forces(m, b, dev), predict_u_or_forces(m, be, dev)
        do.append(float((utilisation(b, *p) - utilisation(b, *forces(b.u, b))).abs().quantile(0.9)))
        de.append(float((utilisation(be, *pe) - utilisation(be, *forces(be.u, be))).abs()[e]))
    res[name] = dict(ordinary=float(np.median(do)), edit=float(np.quantile(de, .9)), ordinary_P90=float(np.quantile(do, .9)), seconds=time.time() - t0)
    print(f"{name:6s} ordinary du P90 (median over graphs) {res[name]['ordinary']:.4f} | edited-member du P90 {res[name]['edit']:.4f} | ordinary P90 over graphs {res[name]['ordinary_P90']:.4f} ({time.time() - t0:.0f}s)", flush=True)
    json.dump(res, open(os.path.join(a.out, f"pilot_ideas_{a.arms.replace(',', '_')}_s{a.seed}.json"), "w"), indent=1)
