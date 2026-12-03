"""Sanity pilot for addendum L on synthetic frames (EXPERIMENT_PLAN section 7, M0 "quick overfit / toy split").
NOT evidence for the paper: synthetic grillages from synth_L, not the three project families.

Data: random grillage + column frames, per-member log-normal sections (like data X), loads scaled per graph so that
max FE utilisation ~ U(0.5, 1.5). Labels by sparse direct solve (baselines_L.assemble), same element mechanics as
models_L (checked against OpenSees in tests_L.py).
Arms: GS (direct), GS-D (displacement decoding), GS-R (GS-D + 2 learned residual steps, trained unrolled).
Test: ordinary utilisation error P90 per member, and T3-like single-member I x2 edit error at the edited member
(P90 over test graphs); for GS-D also + k block-Jacobi PCG steps (the classical counterpart of the learned steps).
Usage: python -I pilot_synth_L.py --out <dir> [--n_train 2000 --epochs 30 --d 128]
"""
import argparse, json, os, sys, time, types
import numpy as np
import scipy.sparse.linalg as spla
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import models_L as L
import baselines_L as BL
from synth_L import make_frame

FY = 355e6


def solve(b):
    fr = BL.free_dofs(b)
    K = BL.assemble(b)[fr][:, fr]
    u = np.zeros(6 * b.pos.shape[0]); u[fr] = spla.spsolve(K.tocsc(), BL.load_vector(b)[fr])
    return torch.tensor(u.reshape(-1, 6))


def forces(u, b):
    ef = L.element_forces(u.double(), b)
    return ef["truss_N"], L.basic_from_local_torch(ef["beam_local"])


def utilisation(b, tN, qb):
    A, Iy, Iz = b.beam_A.double(), b.beam_Iy.double(), b.beam_Iz.double()
    Sy, Sz = Iy / (0.5 * torch.sqrt(12 * Iy / A)), Iz / (0.5 * torch.sqrt(12 * Iz / A))
    un = qb[:, 0].abs() / (FY * A)
    ui = qb[:, 2].abs() / (FY * Sy) + qb[:, 4].abs() / (FY * Sz)
    uj = qb[:, 3].abs() / (FY * Sy) + qb[:, 5].abs() / (FY * Sz)
    return torch.cat([torch.maximum(ui, uj) + un, tN.abs() / (FY * b.member_A.double())])


def sample(seed):
    r = np.random.default_rng(seed)
    b = make_frame(nx=int(r.integers(3, 7)), ny=int(r.integers(2, 5)), seed=seed)
    nb, nt = b.beam_index.shape[1], b.member_index.shape[1]
    s = r.normal(0, 0.3) + r.normal(0, 0.25, nb)                       # role + member log-variation, like X
    A = 1e-2 * np.exp(s); I = A ** 2 / 12 * r.uniform(1, 3, nb)
    b.beam_A, b.beam_Iy, b.beam_Iz, b.beam_J = (torch.tensor(x) for x in (A, I, I.copy(), I.copy()))
    b.member_A = torch.tensor(3e-3 * np.exp(r.normal(0, 0.3, nt)))
    u = solve(b); tN, qb = forces(u, b)
    k = r.uniform(0.5, 1.5) / float(utilisation(b, tN, qb).max())        # linear: scale loads to target max u
    b.load_vec = b.load_vec * k
    b.u = u * k
    return b


def edited(b, e):
    c = types.SimpleNamespace(**vars(b))
    for k in ("beam_Iy", "beam_Iz", "beam_J"):
        v = getattr(b, k).clone(); v[e] *= 2.0; setattr(c, k, v)
    c.u = solve(c)
    return c


def collate(bs, device):
    off, cat = 0, {}
    keys = ("beam_A", "beam_E", "beam_G", "beam_Iy", "beam_Iz", "beam_J", "member_A", "member_E", "load_vec", "bc_mask_dof")
    bi, mi, pos, batch, u = [], [], [], [], []
    for g, b in enumerate(bs):
        bi.append(b.beam_index + off); mi.append(b.member_index + off); pos.append(b.pos); u.append(b.u)
        batch.append(torch.full((b.pos.shape[0],), g, dtype=torch.long)); off += b.pos.shape[0]
    out = types.SimpleNamespace(beam_index=torch.cat(bi, 1).to(device), member_index=torch.cat(mi, 1).to(device),
                                pos=torch.cat(pos).float().to(device), batch=torch.cat(batch).to(device),
                                u=torch.cat(u).to(device))
    for k in keys:
        setattr(out, k, torch.cat([getattr(b, k) for b in bs]).float().to(device))
    return out


def loss_fn(m, B):
    o = m.forward_all(B)
    sF, Lref, kref = L.graph_scales(B)
    tN, qb = forces(B.u, B)
    gm = L.graph_of_members(B); Mt = B.member_index.shape[1]
    s_t = sF[gm[:Mt]]; s_b = sF[gm[Mt:]].unsqueeze(-1); sl = (sF * Lref)[gm[Mt:]].unsqueeze(-1)
    sc = torch.cat([s_b, sl.expand(-1, 5)], -1)
    l = torch.nn.functional.smooth_l1_loss(o["truss"] / s_t, tN.float() / s_t) + \
        torch.nn.functional.smooth_l1_loss(o["beam"] / sc, qb.float() / sc)
    if "u_hat" in o:
        scale = m._disp_scale(B, sF, Lref, kref)
        l = l + torch.nn.functional.smooth_l1_loss(o["u_hat"], B.u.float() / scale)
    return l


def predict_u_or_forces(m, b, device, pcg=0):
    B = collate([b], device)
    with torch.no_grad():
        o = m.forward_all(B)
    if pcg and "node" in o:
        bb = types.SimpleNamespace(**{k: getattr(b, k) for k in vars(b)}); bb.batch = torch.zeros(b.pos.shape[0], dtype=torch.long)
        u = L.pcg_refine(o["node"].double().cpu(), bb, pcg)
        tN, qb = forces(u, bb)
        return tN, qb
    return o["truss"].double().cpu(), o["beam"].double().cpu()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--n_train", type=int, default=2000)
    ap.add_argument("--n_test", type=int, default=200); ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--d", type=int, default=128); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed); dev = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    train = [sample(10_000 + i) for i in range(a.n_train)]
    test = [sample(900_000 + i) for i in range(a.n_test)]
    rng = np.random.default_rng(1)
    edits = [int(rng.integers(b.beam_index.shape[1])) for b in test]
    test_e = [edited(b, e) for b, e in zip(test, edits)]
    print(f"data {time.time() - t0:.0f}s", flush=True)
    arms = {"GS": dict(decode="direct"), "GS-D": dict(decode="disp"), "GS-R": dict(decode="disp", refine_steps=2)}
    res = {}
    for name, kw in arms.items():
        m = L.GNNForceL(d=a.d, global_mode="vnode", **kw).to(dev)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
        t1 = time.time()
        for ep in range(a.epochs):
            m.train(); perm = np.random.default_rng(ep).permutation(len(train)); tot = 0.0
            for k in range(0, len(train), 16):
                B = collate([train[j] for j in perm[k:k + 16]], dev)
                l = loss_fn(m, B); opt.zero_grad(); l.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); tot += float(l)
            sched.step()
            if ep % 5 == 4 or ep == a.epochs - 1:
                print(f"{name} ep {ep + 1} loss {tot / (len(train) / 16):.4f} ({time.time() - t1:.0f}s)", flush=True)
        m.eval()
        variants = [(name, 0)] + ([(f"{name}+PCG{k}", k) for k in (2, 4, 8)] if name == "GS-D" else [])
        if name == "GS-R":
            variants += [("GS-R steps4", -4), ("GS-R steps8", -8)]
        for vname, k in variants:
            du_ord, du_edit = [], []
            for b, be, e in zip(test, test_e, edits):
                if k < 0:
                    Bb, Be = collate([b], dev), collate([be], dev)
                    with torch.no_grad():
                        o, oe = m.forward_all(Bb, refine_steps=-k), m.forward_all(Be, refine_steps=-k)
                    p, pe = (o["truss"].double().cpu(), o["beam"].double().cpu()), (oe["truss"].double().cpu(), oe["beam"].double().cpu())
                else:
                    p, pe = predict_u_or_forces(m, b, dev, k), predict_u_or_forces(m, be, dev, k)
                uf = utilisation(b, *forces(b.u, b)); up = utilisation(b, *p)
                du_ord.append(float((up - uf).abs().quantile(0.9)))
                ufe = utilisation(be, *forces(be.u, be)); upe = utilisation(be, *pe)
                du_edit.append(float((upe[e] - ufe[e]).abs()))
            res[vname] = {"ordinary_du_P90_median_over_graphs": float(np.median(du_ord)),
                          "edit_du_P90_over_graphs": float(np.quantile(du_edit, 0.9))}
            print(f"  {vname:14s} ordinary du P90 (median over graphs) {res[vname]['ordinary_du_P90_median_over_graphs']:.4f}"
                  f" | edited-member du P90 {res[vname]['edit_du_P90_over_graphs']:.4f}", flush=True)
    json.dump({"args": vars(a), "results": res}, open(os.path.join(a.out, "pilot_synth_results.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
