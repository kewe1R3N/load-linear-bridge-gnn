"""Sensitivity fidelity: does a surrogate react to a change of one member class as the mechanics does? (new file; exploratory,
development set, existing checkpoints, no training; written 2026-11-26 before the run.)

Purpose: the "localisation" step of the mechanism identification. For every member class the stiffness of the members of
that class is scaled, the FE solution is recomputed, and the change of the surrogate's prediction is compared with the change
of the FE answer. A model that has learnt the mechanics has (a) no reaction where FE has none and (b) the FE reaction where
FE has one.
Structures: development girder bridges (structures --skip .. --skip + --n of each set), edit state.
Perturbations (stiffness only: A, Iy, Iz, J of beams, A of trusses; the utilisation is always evaluated with the ORIGINAL
section properties, so only the change of the member forces is measured):
    brace      deck-plane bracing (trusses)  x 0.5       FE change exactly 0 under vertical loads (checked: dF)
    nobrace    deck-plane bracing removed from the graph (FE unchanged, shown 2026-11-24; added after a 4-structure smoke
               test showed that halving the bracing stiffness hardly moves any model: existence vs stiffness)
    cross      intermediate cross beams      x 0.5
    supcross   cross beams at the supports   x 0.5
    girder     all girder elements           x 0.5
    span1      girder elements of the first span x 0.7   (bridges with 2 or 3 spans only; changes the redistribution between spans)
Loads: the two stored 20-position sweeps regenerated on the deck (Deck.sweep_patch / sweep_axles), FE by one factorisation,
unit loads and superposition. E = envelope over the 40 cases; M = max of the unperturbed FE envelope over main members.
Per structure, class and model (main members):
    dF   = max |E_FE(pert) - E_FE(orig)| / M          true sensitivity
    dM   = max |E_m(pert) - E_m(orig)| / M            model sensitivity
    fid  = max |(E_m(pert) - E_m(orig)) - (E_FE(pert) - E_FE(orig))| / M     error of the predicted CHANGE
    cos  = cosine between the two change vectors (None if dF < 1e-6)
    err  = gn of E_m(pert) against E_FE(pert)          error on the perturbed structure
Reported: medians and P90 over structures per set.
Reading rule written before the run: for a class, a model "follows the mechanics" if the P90 of fid is not above the larger
of 0.02 and half the P90 of dF; it "reacts to a force-free class" if the P90 of dM is above 0.02 while dF = 0. No claim is
made for stiffness ratios outside the ranges of the generator (halving may leave them; the perturbed structures are not
re-designed).

  python code/eaai2_sensfid_L.py --models L_s0=L:<ckpt>,... --out x.json [--skip 100 --n 100]
"""
import argparse, json, os, sys, types

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import scipy.sparse.linalg as spla  # noqa: E402
import eaai2_common_L as EC  # noqa: E402
import eaai2_evalcore_L as C  # noqa: E402
import eaai2_validate_L as EV  # noqa: E402
import loadcases_L as LC  # noqa: E402
import models_loadlin_PA_L as PA  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--models", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--dir", default=EC.V2_DEV); ap.add_argument("--skip", type=int, default=100); ap.add_argument("--n", type=int, default=100)
ap.add_argument("--device", default="cuda"); ap.add_argument("--chunk", type=int, default=256)
A = ap.parse_args()
ev = EV.Evaluator(A.device, 3, A.dir, A.skip + A.n, "true", "main"); torch = C.torch; P_REF = 1.0e5
ev.sets = [(n, g[A.skip:]) for n, g in ev.sets if n.endswith("_girder")]
PERT = (("brace", 0.5), ("nobrace", 0.0), ("cross", 0.5), ("supcross", 0.5), ("girder", 0.5), ("span1", 0.7))


def classes(G):
    """Classes from the geometry (role codes in the files are integers): girder = beam along x; cross = beam along y;
    supcross = cross beam at a support line."""
    s = G["s"]; pos = s.pos.numpy(); bc = s.bc_mask_dof.numpy(); x0 = pos[:, 0].min(); span = np.ptp(pos[:, 0])
    xp = np.unique(np.round((pos[bc[:, 2] > 0.5, 0] - x0) / span, 4)) * span + x0; bi = s.beam_index.numpy(); d = np.abs(pos[bi[1]] - pos[bi[0]])
    xm = 0.5 * (pos[bi[0], 0] + pos[bi[1], 0]); gir = d[:, 0] > 10 * d[:, 1]; cr = d[:, 1] > 10 * d[:, 0]; assert (gir | cr).all()
    atp = np.abs(xm[:, None] - xp[None]).min(1) < 1e-3 * span
    c = dict(cross=cr & ~atp, supcross=cr & atp, girder=gir)
    if len(xp) > 2: c["span1"] = gir & (xm < xp[1])
    return c, len(xp) - 1


def perturb(s, cls, f, cl):
    c = types.SimpleNamespace(**vars(s))
    if cls == "brace": c.member_A = s.member_A * f; return c
    m = torch.tensor(cl[cls]); w = torch.where(m, torch.tensor(f, dtype=s.beam_A.dtype), torch.tensor(1.0, dtype=s.beam_A.dtype))
    for k in ("beam_A", "beam_Iy", "beam_Iz", "beam_J"): setattr(c, k, getattr(s, k) * w.to(getattr(s, k).dtype))
    return c


def fe_env(s, s0, ld, cmat):
    fr = C.BL.free_dofs(s); lu = spla.splu(C.BL.assemble(s)[fr][:, fr].tocsc()); n = s.pos.shape[0]; T, B = [], []
    for i in ld:
        c = types.SimpleNamespace(**vars(s)); X = np.zeros((n, 3)); X[i, 2] = -1.0; c.load_vec = torch.tensor(X)
        u = np.zeros(6 * n); u[fr] = lu.solve(C.BL.load_vector(c)[fr]); ef = C.L.element_forces(torch.tensor(u.reshape(-1, 6)), c)
        T.append(ef["truss_N"].double().reshape(-1)); B.append(C.L.basic_from_local_torch(ef["beam_local"]).double())
    return C.util_batch(s0, cmat @ torch.stack(T), torch.einsum("ck,kbj->cbj", cmat, torch.stack(B))).max(0).values


def m_env(P, s, s0, F):
    T, B = [], []
    for k in range(0, len(F), A.chunk):
        t, b = P.forward(s, F[k:k + A.chunk]); T.append(t); B.append(b)
    T = torch.cat(T); Mt = s0.member_index.shape[1]
    if T.shape[1] != Mt: T = torch.zeros(len(T), Mt, dtype=torch.float64)       # bracing removed: its force is 0
    return C.util_batch(s0, T, torch.cat(B)).max(0).values


models = {}
for item in A.models.split(","):
    name, spec = item.split("=", 1); kind, ck = spec.split(":", 1)
    m = EC.build_model(kind, "sqrt_rin"); m.load_state_dict(torch.load(ck, map_location="cpu"))
    P = C.Predictor.__new__(C.Predictor); P.m = m.to(A.device).eval(); P.route = "direct"; P.device = A.device; models[name] = P
rows = {}
for sname, G_ in ev.sets:
    R = []
    for G in G_:
        s0, mk = G["s"], G["mask"]; cl, nsp = classes(G); dk = LC.Deck(s0.pos.numpy(), s0.bc_mask_dof.numpy()); ld = np.flatnonzero(dk.loadable)
        F = np.array([o[0] for o in dk.sweep_patch(P_REF, 0.2, 20) + dk.sweep_axles(P_REF, 20)]); cmat = torch.tensor(-F[:, ld]); mkn = mk.numpy() > 0.5
        EF0 = fe_env(s0, s0, ld, cmat); M = float((EF0 * mk).max()); EM0 = {n_: m_env(P, s0, s0, F) for n_, P in models.items()}
        r = dict(file=str(G["file"]), n_spans=nsp, n_truss=int(s0.member_index.shape[1]))
        for n_ in models: r[f"err0_{n_}"] = C.gn(EM0[n_], EF0, mk)
        for cls, f in PERT:
            Mt, Mb = s0.member_index.shape[1], s0.beam_index.shape[1]
            if cls in ("brace", "nobrace") and Mt == 0: continue
            if cls not in ("brace", "nobrace") and (cls not in cl or not cl[cls].any()): continue
            if cls == "nobrace": s = PA._subset(s0, torch.zeros(Mt, dtype=torch.bool), torch.ones(Mb, dtype=torch.bool)); EF = EF0
            else: s = perturb(s0, cls, f, cl); EF = fe_env(s, s0, ld, cmat)
            dF = ((EF - EF0).numpy() / M)[mkn]; r[f"dF_{cls}"] = float(np.abs(dF).max())
            for n_, P in models.items():
                EM = m_env(P, s, s0, F); dM = ((EM - EM0[n_]).numpy() / M)[mkn]
                r[f"dM_{cls}_{n_}"] = float(np.abs(dM).max()); r[f"fid_{cls}_{n_}"] = float(np.abs(dM - dF).max()); r[f"err_{cls}_{n_}"] = C.gn(EM, EF, mk)
                nF, nM = np.linalg.norm(dF), np.linalg.norm(dM)
                r[f"cos_{cls}_{n_}"] = float(dF @ dM / (nF * nM)) if (np.abs(dF).max() > 1e-6 and nM > 0) else None
        R.append(r)
    rows[sname] = R; print(sname, len(R), "structures", flush=True)
out = {}
for sname, R in rows.items():
    o = dict(n=len(R)); keys = sorted({k for r in R for k in r if k.split("_")[0] in ("dF", "dM", "fid", "err", "err0", "cos")})
    for k in keys:
        v = [r[k] for r in R if r.get(k) is not None]
        if v: o[k] = dict(n=len(v), median=float(np.median(v)), P90=float(np.quantile(v, .9)))
    out[sname] = o
json.dump(dict(summary=out, rows=rows), open(A.out, "w"), indent=1)
for sname, o in out.items():
    for cls, _ in PERT:
        if f"dF_{cls}" not in o: continue
        print(sname, cls, "dF P90 %.4f" % o[f"dF_{cls}"]["P90"], {n_: ("dM %.3f fid %.3f cos %s err %.3f" % (o[f"dM_{cls}_{n_}"]["P90"], o[f"fid_{cls}_{n_}"]["P90"],
              ("%.2f" % o[f"cos_{cls}_{n_}"]["median"]) if f"cos_{cls}_{n_}" in o else "-", o[f"err_{cls}_{n_}"]["P90"])) for n_ in models}, flush=True)
