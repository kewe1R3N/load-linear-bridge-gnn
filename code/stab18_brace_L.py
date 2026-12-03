"""stab18 item 5 (DEVELOPMENT SET, EXPLORATORY): bracing sensitivity on 10 arches (first 5 homog + first 5 het of the nl17 list).
-> pilot_L/stab18/brace.pkl

Variants (all with supports variant B; n_sub = 4 for buckling):
  base     as generated
  portal   one truss diagonal in each end portal plane (the unbraced rib panels between the tie-end bearing nodes and the
           first / last rib nodes): (tie_0 L - rib_1 R) and (tie_n R - rib_n-1 L), area = median existing bracing area
  Xall     'portal' with both diagonals in each end portal + the missing second diagonal in every braced interior rib panel
           (rib-plane bracing becomes X-bracing over the full rib length), same area
  rest_end idealised: u_y restrained at the first and last rib nodes of both ribs (a rigid portal)
  rest_all idealised: u_y restrained at every rib node
Per variant: M1 lambda_cr (6 modes) for patterns a, b1, b2 and for the dataset case with the smallest base lambda; first
mode type and the first in-plane mode; linear operator H' (OpenSees Linear rebuild as nl17, extra truss columns dropped) vs
the cached H: ||W (H' - H)||_F / ||W H||_F (utilisation weights W), per-case change of the max utilisation and the normalised
governing error gn(H', H) over the 51 dataset cases and for the sw envelope.
NOTE: the portal diagonals would cross the traffic gauge of a real through-arch; they are a stiffness bound for the lateral
system, not a design proposal. rest_* are idealised bounds.
"""
import os, pickle, sys, types
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stab18_common_L as S
import nl17_common_L as N
import stab18_run_L as RUN


def geom_ids(be):
    P = be.pos.numpy(); x0, x1 = P[:, 0].min(), P[:, 0].max(); tol = 1e-6 * (x1 - x0)
    rib = np.flatnonzero(P[:, 2] > 1e-6); L = lambda ids: ids[P[ids, 1] < 0]; R = lambda ids: ids[P[ids, 1] > 0]
    ribL = L(rib)[np.argsort(P[L(rib), 0])]; ribR = R(rib)[np.argsort(P[R(rib), 0])]
    tie = np.flatnonzero(P[:, 2] <= 1e-6)
    end0 = tie[np.abs(P[tie, 0] - x0) < tol]; end1 = tie[np.abs(P[tie, 0] - x1) < tol]
    t0L, t0R = L(end0)[0], R(end0)[0]; t1L, t1R = L(end1)[0], R(end1)[0]
    return ribL, ribR, (t0L, t0R, t1L, t1R)


def existing_rib_diags(be, ribL, ribR):
    mi = be.member_index.numpy().T; s = set()
    for i, j in mi: s.add((min(i, j), max(i, j)))
    return s


def variants(be):
    ribL, ribR, (t0L, t0R, t1L, t1R) = geom_ids(be); P = be.pos.numpy(); mi = be.member_index.numpy(); mA = be.member_A.numpy()
    hang = np.abs(P[mi[0], 0] - P[mi[1], 0]) < 1e-6; Abr = float(np.median(mA[~hang])); E = float(be.member_E.numpy()[0])
    ex = existing_rib_diags(be, ribL, ribR)
    portal = [(t0L, ribR[0]), (t1R, ribL[-1])]
    portal2 = portal + [(t0R, ribL[0]), (t1L, ribR[-1])]
    X = list(portal2)
    for k in range(len(ribL) - 1):
        for (i, j) in ((ribL[k], ribR[k + 1]), (ribR[k], ribL[k + 1])):
            if (min(i, j), max(i, j)) not in ex: X.append((i, j))
    out = dict(base=dict(tr=[], fix=[]), portal=dict(tr=portal, fix=[]), Xall=dict(tr=X, fix=[]),
               rest_end=dict(tr=[], fix=[ribL[0], ribL[-1], ribR[0], ribR[-1]]), rest_all=dict(tr=[], fix=list(ribL) + list(ribR)))
    for v in out.values(): v["tr"] = [(int(i), int(j), Abr, E) for i, j in v["tr"]]
    return out


def with_members(beB, v):
    s = types.SimpleNamespace(**vars(beB)); tr = v["tr"]
    if tr:
        s.member_index = torch.cat([beB.member_index, torch.tensor([[t[0] for t in tr], [t[1] for t in tr]])], 1)
        s.member_A = torch.cat([beB.member_A, torch.tensor([t[2] for t in tr], dtype=beB.member_A.dtype)])
        s.member_E = torch.cat([beB.member_E, torch.tensor([t[3] for t in tr], dtype=beB.member_E.dtype)])
    bc = beB.bc_mask_dof.clone()
    for k in v["fix"]: bc[k, 1] = 1.0
    s.bc_mask_dof = bc; return s


def run(tag):
    ts, gi = tag.rsplit("_", 1); gi = int(gi)
    R4 = pickle.load(open(f"{S.OUT}/raw/{tag}_n4.pkl", "rb"))
    G = S.dev_structs(ts)[gi]; b, be, ld = S.struct_of(G); beB = S.lateral_fix(be); n = len(ld)
    rH, H = RUN.feH(ts, gi); f = S.D11.util_w(be); w = S.C.weights(be); Mt = be.member_index.shape[1]
    St = G["states"]["edit"]; Fall = np.vstack([St["Fz"], b.load_vec.numpy()[:, 2][None]]); A = -Fall[:, ld]
    kmin = int(np.argmin(R4["cases"]["lam_M1"])); pats = {k: R4["pat"][k]["a"] for k in ("a", "b1", "b2")}
    pats["ds_min"] = A[kmin]; kinds = R4["cases"]["kinds"]; sw = np.isin(kinds, ["sw_patch", "sw_axle2"])
    out = dict(tag=tag, kmin=kmin, var={})
    for name, v in variants(be).items():
        s = with_members(beB, v); m = S.Mesh(s, 4); Ke = S.assemble(m); bk = S.Buckle(m, Ke)
        F = S.load_vecs(m, ld, np.eye(n)); _, Nb, Nt = S.linear(m, Ke, F); basis = RUN.kg1_basis(m, Nb, Nt)
        r = dict(n_extra=len(v["tr"]), n_fix=len(v["fix"]), lam={}, types={})
        for p, a in pats.items():
            l, Ph = bk.solve(RUN.combine(basis, a), 6); r["lam"][p] = l; r["types"][p] = [S.classify(m, Ph[:, k])["type"] for k in range(6)]
        # linear operator: OpenSees Linear rebuild (nl17 OSModel, project frame convention), extra truss columns dropped
        om = N.OSModel(s, ld, False); Hp, ok = om.tangent(np.full(n, G["P_ref"]))
        Hp = np.concatenate([Hp[:, :Mt], Hp[:, Mt + len(v["tr"]):]], 1)
        r["dH"] = float(np.linalg.norm((Hp - H) * w) / np.linalg.norm(H * w))
        U0, U1 = f(A @ H), f(A @ Hp); r["dumax"] = U1.max(1) / U0.max(1) - 1
        r["gn"] = S.D11.gn_batch(U1, U0)[0]
        r["gn_env"] = float(S.D11.gn_batch(U1[sw].max(0, keepdims=True), U0[sw].max(0, keepdims=True))[0][0])
        out["var"][name] = r
        print(tag, name, "lam_a", np.round(r["lam"]["a"][:3] * R4["pat"]["a"]["u_lin"], 3), r["types"]["a"][:3], "dH %.4f" % r["dH"],
              "dumax med %.4f max %.4f" % (np.median(np.abs(r["dumax"])), np.abs(r["dumax"]).max()), flush=True)
    return out


if __name__ == "__main__":
    S.C.set_threads(1)
    from multiprocessing import Pool
    import glob
    tags = sorted(os.path.basename(p)[:-4] for p in glob.glob(f"{S.Y2R}/pilot_L/nl17/raw/*.pkl"))
    sel = [t for t in tags if t.startswith("homog")][:5] + [t for t in tags if t.startswith("het")][:5]
    with Pool(5) as P:
        res = list(P.map(run, sel))
    pickle.dump(res, open(f"{S.OUT}/brace.pkl", "wb"))
