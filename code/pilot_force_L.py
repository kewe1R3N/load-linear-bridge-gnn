"""Pilot 6: force-method decoder (idea E). Synthetic linear frames of pilot 1. NOT paper evidence.
All arms: GS (vnode, d = 128), 2000 structures x 120 epochs, loss B = SmoothL1 + capacity-weighted L1 utilisation bound
(the best loss of pilot 5; reference 0.031 / 0.035).
  F0  direct heads (reference); F1 = F0 with the equilibrium projection applied at test time only
  F2  projection inside the network: q = q_hat - P (B q_hat - p), trained end to end with loss B
  F3  F2 + compatibility loss ||Pi_null C q|| / ||Pi_null C q_p|| (weight --wc)
  F5  F2 trained on complementary energy only, U*(q) / U*(q_p): NO FE labels
P, p and Pi_null depend on geometry only (forcemethod_L.py); C on sections.
Metrics as pilot 5, plus equilibrium and compatibility residuals of the predictions.
"""
import argparse, json, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import models_L as L
import forcemethod_L as FM
from pilot_synth_L import sample, edited, forces, utilisation, collate, loss_fn

FY = 355e6
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--arms", required=True)
ap.add_argument("--wc", type=float, default=1.0); ap.add_argument("--n_train", type=int, default=2000)
ap.add_argument("--n_test", type=int, default=200); ap.add_argument("--epochs", type=int, default=120)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); dev = "cuda"


def cache(b, geom=None):
    """Attach force-method matrices (float32 torch, CPU). geom: reuse geometry-only pieces of another structure."""
    if geom is None:
        sF, Lref, _ = L.graph_scales(b)
        pr = FM.projector(b, float(sF[0]), float(Lref[0]))
        geom = {k: torch.tensor(pr[k], dtype=torch.float32) for k in ("Bf", "P", "pf", "Pi")}
    b.fm = dict(geom); b.fm["C"] = torch.tensor(FM.flexibility(b), dtype=torch.float32)
    qp = b.fm["P"] @ b.fm["pf"]; b.fm["qp"] = qp
    b.fm["comp_ref"] = (b.fm["Pi"] @ (b.fm["C"] @ qp)).norm().clamp(min=1e-30)
    b.fm["U_ref"] = (0.5 * qp @ (b.fm["C"] @ qp)).clamp(min=1e-30)
    A, Iy, Iz = b.beam_A.float(), b.beam_Iy.float(), b.beam_Iz.float()
    Sy, Sz = Iy / (0.5 * torch.sqrt(12 * Iy / A)), Iz / (0.5 * torch.sqrt(12 * Iz / A))
    b.fm["cap"] = FY * torch.cat([b.member_A.float(), torch.stack([A, Sy, Sy, Sy, Sz, Sz], 1).reshape(-1)])
    b.fm["r_ref"] = ((b.fm["Pi"] @ (b.fm["C"] @ qp)).abs() * b.fm["cap"]).sum().clamp(min=1e-30)
    return geom


def split(B, items, o):
    """Per-graph basic-force vectors from batched outputs (trusses then beams, graph-ordered)."""
    out, t0, b0 = [], 0, 0
    for it in items:
        mt, mb = it.member_index.shape[1], it.beam_index.shape[1]
        out.append(torch.cat([o["truss"][t0:t0 + mt], o["beam"][b0:b0 + mb].reshape(-1)])); t0 += mt; b0 += mb
    return out


def join(items, qs, dev):
    tr, be = [], []
    for it, q in zip(items, qs):
        mt = it.member_index.shape[1]; tr.append(q[:mt]); be.append(q[mt:].reshape(-1, 6))
    return {"truss": torch.cat(tr), "beam": torch.cat(be)}


def project(q, fm):
    return q - fm["P"] @ (fm["Bf"] @ q - fm["pf"])


def cap_bound(B, o):
    tN, qb = forces(B.u, B); e = o["beam"] - qb.float()
    A, Iy, Iz = B.beam_A, B.beam_Iy, B.beam_Iz
    Sy, Sz = Iy / (0.5 * torch.sqrt(12 * Iy / A)), Iz / (0.5 * torch.sqrt(12 * Iz / A))
    bi = e[:, 0].abs() / (FY * A) + torch.maximum(e[:, 2].abs() / (FY * Sy) + e[:, 4].abs() / (FY * Sz),
                                                   e[:, 3].abs() / (FY * Sy) + e[:, 5].abs() / (FY * Sz))
    return torch.cat([bi, (o["truss"] - tN.float()).abs() / (FY * B.member_A)])


def label_loss(B, o):
    """Loss B on given outputs o (same as pilot 5 'Bcap': SmoothL1 in load-normalised units + capacity bound)."""
    sF, Lref, _ = L.graph_scales(B); tN, qb = forces(B.u, B)
    gm = L.graph_of_members(B); Mt = B.member_index.shape[1]
    st = sF[gm[:Mt]]; sc = torch.cat([sF[gm[Mt:]].unsqueeze(-1), (sF * Lref)[gm[Mt:]].unsqueeze(-1).expand(-1, 5)], -1)
    sl1 = torch.nn.functional.smooth_l1_loss
    return sl1(o["truss"] / st, tN.float() / st) + sl1(o["beam"] / sc, qb.float() / sc) + cap_bound(B, o).mean()


def forward(m, items, arm, dev, test_projection=False):
    B = collate(items, dev); o = m.forward_all(B)
    if arm == "F0" and not test_projection:
        return B, o, None
    qs = split(B, items, o); fms = [{k: v.to(dev) for k, v in it.fm.items()} for it in items]
    qd = [project(q, fm) for q, fm in zip(qs, fms)]
    return B, join(items, qd, dev), (qd, fms)


train = [sample(10_000 + i) for i in range(a.n_train)]
test = [sample(900_000 + i) for i in range(a.n_test)]
rng = np.random.default_rng(1); edits = [int(rng.integers(b.beam_index.shape[1])) for b in test]
test_e = [edited(b, e) for b, e in zip(test, edits)]
t0 = time.time()
for b in train: cache(b)
for b, be in zip(test, test_e): g = cache(b); cache(be, g)
print(f"force-method cache {time.time() - t0:.0f}s; r/nq median {np.median([it.fm['Bf'].shape[1] - int(torch.linalg.matrix_rank(it.fm['Bf'])) for it in test[:20]])}"
      f"/{np.median([it.fm['Bf'].shape[1] for it in test[:20]])}", flush=True)

res = {}
for arm in a.arms.split(","):
    torch.manual_seed(a.seed); t1 = time.time()
    m = L.GNNForceL(d=128, global_mode="vnode").to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    for ep in range(a.epochs):
        m.train(); perm = np.random.default_rng(ep + 1000 * a.seed).permutation(len(train))
        for k in range(0, len(train), 16):
            items = [train[j] for j in perm[k:k + 16]]
            B, o, ex = forward(m, items, arm, dev)
            if arm in ("F5", "F6", "F7"):
                qd, fms = ex
                l = torch.stack([0.5 * q @ (fm["C"] @ q) / fm["U_ref"] for q, fm in zip(qd, fms)]).mean()
                if arm == "F6": l = l + label_loss(B, o)
                if arm == "F7":
                    l = l + a.wc * torch.stack([((fm["Pi"] @ (fm["C"] @ q)).abs() * fm["cap"]).sum() / fm["r_ref"] for q, fm in zip(qd, fms)]).mean()
            else:
                l = label_loss(B, o)
                if arm == "F3":
                    qd, fms = ex
                    l = l + a.wc * torch.stack([(fm["Pi"] @ (fm["C"] @ q)).norm() / fm["comp_ref"] for q, fm in zip(qd, fms)]).mean()
            opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        sched.step()
        if ep % 30 == 29: print(f"{arm} ep {ep + 1} loss {float(l):.4f} ({time.time() - t1:.0f}s)", flush=True)
    m.eval()
    variants = [(arm, False)] + ([("F1 (F0 + test-time projection)", True)] if arm == "F0" else [])
    for vname, tp in variants:
        do, de, eqr, cpr = [], [], [], []
        for b, be, e in zip(test, test_e, edits):
            with torch.no_grad():
                outs = []
                for it in (b, be):
                    B, o, ex = forward(m, [it], arm, dev, test_projection=tp)
                    q = split(B, [it], o)[0].double().cpu(); fm = {k: v.double() for k, v in it.fm.items()}
                    eqr.append(float((fm["Bf"] @ q - fm["pf"]).abs().max() / fm["pf"].abs().max()))
                    cpr.append(float((fm["Pi"] @ (fm["C"] @ q)).norm() / fm["comp_ref"]))
                    mt = it.member_index.shape[1]; outs.append((q[:mt], q[mt:].reshape(-1, 6)))
            do.append(float((utilisation(b, *outs[0]) - utilisation(b, *forces(b.u, b))).abs().quantile(0.9)))
            de.append(float((utilisation(be, *outs[1]) - utilisation(be, *forces(be.u, be))).abs()[e]))
        res[vname] = dict(ordinary=float(np.median(do)), ordinary_P90=float(np.quantile(do, .9)), edit=float(np.quantile(de, .9)),
                          eq_resid_median=float(np.median(eqr)), compat_resid_median=float(np.median(cpr)), seconds=time.time() - t1)
        r = res[vname]
        print(f"{vname:32s} ordinary median {r['ordinary']:.4f} | ordinary P90 {r['ordinary_P90']:.4f} | edit P90 {r['edit']:.4f} | "
              f"equilibrium resid {r['eq_resid_median']:.1e} | compatibility resid {r['compat_resid_median']:.3f}", flush=True)
    json.dump(res, open(os.path.join(a.out, f"pilot_force_{a.arms.replace(',', '_')}" + (f"_seed{a.seed}" if a.seed else "") + ".json"), "w"), indent=1)
