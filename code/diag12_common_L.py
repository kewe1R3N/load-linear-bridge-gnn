"""Shared helpers for diag12 (far-field rank / error vs hop distance / cost). New file; nothing existing is modified.
Builds on diag10_common_L (which execs the real_force_L.py prefix: load / fe / util / collate are the evaluation's own).

Hop distance: unweighted shortest path on the member graph (trusses + beams as undirected edges, i.e. exactly the edges
the load stream of GNNLoadLin passes messages over). Distance (node j, member e=(a,b)) = min(d(j,a), d(j,b)): the readout
of member e reads h_a^K and h_b^K, so the local path reaches e iff that distance <= K.
"""
import types
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
import diag10_common_L as C

torch = C.torch
MODELS = {
    "LOADLIN_s0": "pilot_L/loadlin/model_LOADLIN_het_d256_aug3_e75_la1_seed0.pt",
    "LOADLIN_s1": "pilot_L/loadlin/model_LOADLIN_het_d256_aug3_e75_la1_seed1.pt",
    "LOADLIN_s2": "pilot_L/loadlin/model_LOADLIN_het_d256_aug3_e75_la1_seed2.pt",
    "F0unit_s0": "pilot_L/unitload/model_F0_het_d256_aug3_e75_la1unit_lr3e-4_seed0.pt",
    "F0unit_s1": "pilot_L/unitload/model_F0_het_d256_aug3_e75_la1unit_lr3e-4_seed1.pt",
    "F0unit_s2": "pilot_L/unitload/model_F0_het_d256_aug3_e75_la1unit_lr3e-4_seed2.pt",
    "NGO_s0": "pilot_L/ngo/model_NGO_het_d256_aug3_e75_la1_seed0.pt",
}


def load_model(path):
    """Same type dispatch as diag10_models_L."""
    sd = torch.load(path if path.startswith("/") else f"{C.Y2R}/{path}", map_location="cpu")
    if "lift.weight" in sd:
        import models_loadlin_L as LL
        mt = "LOADLIN"; m = LL.GNNLoadLin(d=256); assert "nl_bias" not in sd
    elif any(k.startswith("phi_t") for k in sd):
        import models_ngo_L as NG
        mt = "NGO"; m = NG.GNNGreenNGO(d=256, r=64, d_t=128, a_hid=8, psi="spline", A_mode="mlp", out="direct")
    else:
        mt = "F0"; m = C.L.GNNForceL(d=256, global_mode="vnode")
    m.load_state_dict(sd); m.eval()
    return m, mt


def hops(b):
    """Node-node hop distances (n, n) and member list (2, Mt + Mb) [trusses; beams] (flat() order)."""
    n = b.pos.shape[0]; mem = np.concatenate([b.member_index.numpy(), b.beam_index.numpy()], 1)
    A = csr_matrix((np.ones(mem.shape[1]), (mem[0], mem[1])), shape=(n, n))
    D = shortest_path(A, directed=False, unweighted=True)
    return D, mem


def node_member_dist(D, mem, nodes):
    """(len(nodes), M) hop distance node -> member = min over the member's end nodes."""
    return np.minimum(D[nodes][:, mem[0]], D[nodes][:, mem[1]])


def rows_of_members(Mt, Mb):
    """Member index of every row of the flat vector (Mt + 6 Mb,)."""
    return np.concatenate([np.arange(Mt), Mt + np.repeat(np.arange(Mb), 6)])


def unit_responses(m, mt, s, ld):
    """Predicted responses to a downward unit load (-1 N) at each node of ld: (len(ld), Mt + 6 Mb) float64.
    F0: one batched forward_all over unit copies (as diag10_models_L / eval_multiload_super_L);
    LOADLIN / NGO: forward_multi (structure stream once; identical operator)."""
    n, Mt, Mb = s.pos.shape[0], s.member_index.shape[1], s.beam_index.shape[1]
    with torch.no_grad():
        if mt == "F0":
            items = []
            for j in ld:
                c = types.SimpleNamespace(**vars(s)); X = np.zeros((n, 3)); X[j, 2] = -1.0; c.load_vec = torch.tensor(X); items.append(c)
            o = m.forward_all(C.collate(items))
            return C.flat(o["truss"].double().reshape(len(ld), Mt).numpy(), o["beam"].double().reshape(len(ld), Mb, 6).numpy())
        F = torch.zeros(len(ld), n, 3); F[torch.arange(len(ld)), torch.as_tensor(ld), 2] = -1.0
        o = m.forward_multi(C.collate([s]), F)
        return C.flat(o["truss"].double().numpy(), o["beam"].double().numpy())


def fe_cols(b, cols):
    """Exact FE member forces (float64) for unit (+1 N) loads at global DOF indices cols (6 a + k): (len(cols), D).
    Same machinery as diag10_common_L.fe_unit (SuperLU, back-substitution, models_L.element_forces)."""
    import scipy.sparse.linalg as spla
    BL, L = C.BL, C.L
    fr = BL.free_dofs(b); lu = spla.splu(BL.assemble(b)[fr][:, fr].tocsc()); n = b.pos.shape[0]
    F = np.zeros((len(cols), 6 * n)); F[np.arange(len(cols)), cols] = 1.0; F = F[:, fr].T
    U = np.zeros((len(cols), 6 * n)); U[:, fr] = lu.solve(np.ascontiguousarray(F)).T
    out = []
    for u in U:
        ef = L.element_forces(torch.tensor(u.reshape(-1, 6)), b)
        out.append(np.concatenate([ef["truss_N"].double().reshape(-1).numpy(), L.basic_from_local_torch(ef["beam_local"]).double().numpy().reshape(-1)]))
    return np.array(out)


def free_trans_dofs(b):
    """Free translational DOFs (6 a + k, k < 3), ascending."""
    fr = np.asarray(C.BL.free_dofs(b)); return fr[(fr % 6) < 3]


# ---------------------------------------------------------------- explicit float64 operator of GNNLoadLin (one graph)
def loadlin_explicit(m, s, terms=False):
    """Builds H_theta(G) of GNNLoadLin from its structure-stream coefficients as explicit float64 matrices:
        H = P_L Ro (T_K ... T_1) Lam,   T_k = I + M_k + S_k + Dcol_k Crow_k
    Lam (nc x 3n) block-diag lift A_i (c x 3); M_k (nc x nc) mean edge messages; S_k block-diag self; Dcol_k (nc x c) stacked
    scatter matrices D_i^k; Crow_k (c x nc) = (1/n)[C_1^k ... C_n^k] gather; Ro (D x nc) member readout; P_L diag scaling
    (truss 1, beam [1, L_ref x 5]). Column index 3 a + k (node a, component k). s_F cancels exactly and is omitted.
    Returns dict(H, H_loc [, terms list of (X_k (D x c), Y_k (c x 3n))]) where H_loc uses T_k without the virtual-node term
    and H - H_loc = sum_k X_k Y_k, X_k = P_L Ro L_K..L_{k+1} Dcol_k, Y_k = Crow_k T_{k-1}..T_1 Lam."""
    b = C.collate([s])
    with torch.no_grad():
        S = m.structure(b)
    dd = lambda x: x.detach().double().numpy()
    n, c, K = S["n"], m.c, m.K; src, dst = S["src"].numpy(), S["dst"].numpy()
    Lam = np.zeros((n, c, n, 3)); Lam[np.arange(n), :, np.arange(n), :] = dd(S["lift"]); Lam = Lam.reshape(n * c, 3 * n)
    cnt = np.bincount(dst, minlength=n).clip(min=1)
    Ls, Gc, Gr = [], [], []
    for k in range(K):
        U = dd(m.edge_mix[k].W); V = dd(m.self_mix[k].W); P = dd(m.gather[k].W); Q = dd(m.scatter[k].W)
        Be = np.einsum("er,rab->eab", dd(S["ae"][k]), U) / cnt[dst][:, None, None]
        Mk = np.zeros((n, n, c, c)); np.add.at(Mk, (dst, src), Be); Mk = Mk.transpose(0, 2, 1, 3).reshape(n * c, n * c)
        Sk = np.zeros((n, c, n, c)); Sk[np.arange(n), :, np.arange(n), :] = np.einsum("nr,rab->nab", dd(S["bs"][k]), V); Sk = Sk.reshape(n * c, n * c)
        Ls.append(np.eye(n * c) + Mk + Sk)
        Gc.append(np.einsum("nr,rab->nab", dd(S["ds"][k]), Q).reshape(n * c, c))
        Gr.append((np.einsum("nr,rab->nab", dd(S["cg"][k]), P) / n).transpose(1, 0, 2).reshape(c, n * c))
    M, Mt = S["M"], S["Mt"]; D = Mt + 6 * (M - Mt)
    Ro = np.zeros((D, n * c)); Rt, Rb = dd(S["Rt"]), dd(S["Rb"]); a0, a1 = src[:M], dst[:M]
    for e in range(M):
        R = Rt[e] if e < Mt else Rb[e - Mt]; rows = [e] if e < Mt else list(Mt + 6 * (e - Mt) + np.arange(6))
        Ro[np.ix_(rows, np.arange(a0[e] * c, a0[e] * c + c))] += R[:, :c]
        Ro[np.ix_(rows, np.arange(a1[e] * c, a1[e] * c + c))] += R[:, c:]
    Lr = float(S["Lref"][0]); pl = np.ones(D); pl[Mt:] = np.tile([1.0, Lr, Lr, Lr, Lr, Lr], M - Mt); PR = pl[:, None] * Ro
    h = Lam.copy(); hl = Lam.copy(); fwd = [Lam.copy()]
    for k in range(K):
        h = Ls[k] @ h + Gc[k] @ (Gr[k] @ h); hl = Ls[k] @ hl; fwd.append(h)
    out = dict(H=PR @ h, H_loc=PR @ hl, n=n, c=c, K=K)
    if terms:
        tl = []
        for k in range(K):                       # X_k = P_L Ro L_K..L_{k+1} Dcol_k ; Y_k = Crow_k T_{k-1}..T_1 Lam
            X = Gc[k]
            for j in range(k + 1, K): X = Ls[j] @ X
            tl.append((PR @ X, Gr[k] @ fwd[k]))
        out["terms"] = tl
    return out


def influence_flat(m, s):
    """GNNLoadLin.influence as (D, 3n) float64 (column 3 a + k)."""
    with torch.no_grad():
        o = m.influence(C.collate([s]))
    n = s.pos.shape[0]
    return np.concatenate([o["truss"].double().reshape(-1, 3 * n).numpy(), o["beam"].double().reshape(-1, 3 * n).numpy()], 0)


def rank_info(Mx, tols=(1e-6, 1e-3), energies=(0.99, 0.999)):
    if Mx.size == 0: return None
    sv = np.linalg.svd(Mx, compute_uv=False)
    if sv[0] == 0: return dict(shape=list(Mx.shape), zero=True)
    e = np.cumsum(sv ** 2) / np.sum(sv ** 2)
    o = dict(shape=list(Mx.shape), minside=int(min(Mx.shape)))
    for t in tols: o[f"rank_{t:g}"] = int((sv > t * sv[0]).sum())
    for en in energies: o[f"eff_{en:g}"] = int(np.searchsorted(e, en) + 1)
    return o
