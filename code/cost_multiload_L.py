"""CPU cost study: classical FE routes vs the F0 surrogate forward, per structure size (timing only).
  python code/cost_multiload_L.py --threads 1|4 [--sizes real,1e3,1e4,1e5] [--out pilot_L/multiload/cost_t{threads}.json]
Instances: 'real' = median-size het test graph per family (vierendeel / arch / girder, truss_test_audit);
  'synth_*' = SYNTHETIC timing instances: multi-span girder grillages built here with the topology of gen_girder
  (longitudinal beams on n_g lines, transverse floor beams, alternating deck-plane truss diagonals in every cell,
  pier lines every 20 stations with vertical bearings + one pin + one guide), median sections of a real het girder.
  Model accuracy on them is irrelevant (and not measured).
Solvers: scipy 1.17 SuperLU (sparse LU, splu, default COLAMD ordering; single-threaded, the thread setting does not
  affect it), dense LU (LAPACK getrf via scipy lu_factor, OpenBLAS threads) for comparison up to 12k free DOF (dense Cholesky fails:
  K has one numerically zero eigenvalue, the unrestrained rigid rotation about the vertical axis, see MULTILOAD_NOTES).
Methods (medians of repeats, ms):
 (a) full analysis from scratch: assembly (BL.assemble, vectorised torch element matrices + COO->CSC) + free-DOF slicing
     + factorisation + one solve + member-force recovery (models_L.element_forces + basic forces);
 (b) additional load case: back-substitution + recovery (torch element_forces per case, or the sparse recovery matrix S built
     once per structure, t_recS_build); 40-position 2-axle sweep (spacing = mean panel, both lines of
     the lane): direct = one 40-column back-substitution + 40 recoveries; influence route = unit loads on every loadable
     lane node once (back-substitutions + recoveries -> influence matrix G), then the sweep = G @ F (40 columns);
 (c) single-member section edit (I, J x2 of one beam) by Sherman-Morrison-Woodbury on the existing factorisation:
     dK_e (12 x 12 global, eigen-decomposed, rank r <= 6 after dropping |lambda| < 1e-12 max) restricted to free DOFs;
     setup = r back-substitutions + r x r capacitance; per load case = rank-r correction of the base solution +
     recovery with the edited sections; agreement with a fresh factorisation of the edited K (max |dF| / max |F|);
 (d) surrogate forward (GNNForceL d=256 vnode, float32, no grad): one graph one case; 40 load cases of the same graph
     batched (chunked to <= 3e5 nodes per call to bound memory); collate (graph -> tensors) timed separately.
"""
import argparse, os, sys, json, time, types, resource
ap = argparse.ArgumentParser(); ap.add_argument("--threads", type=int, default=4); ap.add_argument("--sizes", default="real,1e3,1e4,1e5")
ap.add_argument("--out", default=""); ap.add_argument("--model", default="pilot_L/real_big/model_F0_het_d256_aug3_e75_seed0.pt")
A = ap.parse_args()
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ[k] = str(A.threads)
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np, scipy.linalg as sla, scipy.sparse.linalg as spla
Y2R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src = open(f"{Y2R}/code/real_force_L.py").read().split("\n")
defs = "\n".join(src[:next(i for i, l in enumerate(src) if l.startswith("t0 = time.time(); train"))]).replace('dev = "cuda"', 'dev = "cpu"')
sys.argv = ["real_force_L.py", "--out", "/tmp", "--arm", "F0", "--train", "_het", "--d", "256"]
g = {"__file__": f"{Y2R}/code/real_force_L.py", "__name__": "rfl"}; exec(compile(defs, f"{Y2R}/code/real_force_L.py", "exec"), g)
torch, L, BL, collate, load = (g[k] for k in ("torch", "L", "BL", "collate", "load")); torch.set_num_threads(A.threads)
sys.path.insert(0, f"{Y2R}/code"); import loadcases_L as LC
m = L.GNNForceL(d=256, global_mode="vnode"); m.load_state_dict(torch.load(f"{Y2R}/{A.model}", map_location="cpu")); m.eval()


def med(fn, reps):
    fn(); ts = []
    for _ in range(reps):
        t = time.perf_counter(); fn(); ts.append(time.perf_counter() - t)
    return 1e3 * float(np.median(ts))


def synth(n_g, n_x, ref, per_span=20, dx=8.0, dy=3.0):
    nid = lambda i, j: i * n_g + j; n = (n_x + 1) * n_g
    pos = np.array([[i * dx, (j - (n_g - 1) / 2) * dy, 0.0] for i in range(n_x + 1) for j in range(n_g)])
    beams = [(nid(i, j), nid(i + 1, j)) for j in range(n_g) for i in range(n_x)] + [(nid(i, j), nid(i, j + 1)) for i in range(n_x + 1) for j in range(n_g - 1)]
    trs = [((nid(i, j), nid(i + 1, j + 1)) if (i + j) % 2 == 0 else (nid(i, j + 1), nid(i + 1, j))) for i in range(n_x) for j in range(n_g - 1)]
    bc = np.zeros((n, 6)); piers = sorted(set(list(range(0, n_x + 1, per_span)) + [n_x]))
    for i in piers: bc[[nid(i, j) for j in range(n_g)], 2] = 1
    bc[nid(0, 0), :3] = 1; bc[nid(0, n_g - 1), 1:3] = 1
    T = lambda v, k: torch.full((k,), float(np.median(v.numpy())), dtype=torch.float64)
    nb, nt = len(beams), len(trs)
    b = types.SimpleNamespace(pos=torch.tensor(pos), beam_index=torch.tensor(np.array(beams).T).long(), member_index=torch.tensor(np.array(trs).T).long(),
                              beam_A=T(ref.beam_A, nb), beam_E=T(ref.beam_E, nb), beam_G=T(ref.beam_G, nb), beam_Iy=T(ref.beam_Iy, nb),
                              beam_Iz=T(ref.beam_Iz, nb), beam_J=T(ref.beam_J, nb), member_A=T(ref.member_A, nt), member_E=T(ref.member_E, nt),
                              bc_mask_dof=torch.tensor(bc))
    dk = LC.Deck(pos, bc); b.load_vec = torch.tensor(LC.to_load_vec(dk.full(1e5, 0.1, 1.1)))
    return b


def rec(b, uf, fr):
    u = np.zeros(6 * b.pos.shape[0]); u[fr] = uf
    ef = L.element_forces(torch.tensor(u.reshape(-1, 6)), b)
    return np.concatenate([ef["truss_N"].double().numpy().ravel(), L.basic_from_local_torch(ef["beam_local"]).double().numpy().ravel()])


def build_S(b):
    """Sparse force-recovery matrix S (n_comp x 6n): [truss N; beam basic forces (N, T, My_i, My_j, Mz_i, Mz_j) row-major],
    identical to rec(); fl_e = T_e K_e,global u_e for beams, N = EA/L e_x . (u_j - u_i) for trusses."""
    import scipy.sparse as sp
    rows, cols, vals = [], [], []; pos = b.pos.double(); n6 = 6 * b.pos.shape[0]
    mi = b.member_index.long(); Mt = mi.shape[1]
    if Mt:
        d = pos[mi[1]] - pos[mi[0]]; Lt = d.norm(dim=-1); ex = (d / Lt.unsqueeze(-1)).numpy(); k = (b.member_E.double() * b.member_A.double() / Lt).numpy()
        r = np.repeat(np.arange(Mt), 6); c = np.concatenate([mi[0].numpy()[:, None] * 6 + np.arange(3), mi[1].numpy()[:, None] * 6 + np.arange(3)], 1).ravel()
        v = np.concatenate([-k[:, None] * ex, k[:, None] * ex], 1).ravel(); rows.append(r); cols.append(c); vals.append(v)
    bi = b.beam_index.long(); M = bi.shape[1]
    if M:
        Kg, dofs = BL.element_matrices(types.SimpleNamespace(**{**vars(b), "member_index": b.member_index[:, :0]}))[0]
        Rm, _ = L.local_frames(pos, bi, L.default_vecxz(pos[bi[1]] - pos[bi[0]])); T = np.zeros((M, 12, 12)); Rn = Rm.numpy()
        for q in range(4): T[:, 3 * q:3 * q + 3, 3 * q:3 * q + 3] = Rn
        Ae = (T @ Kg)[:, [6, 9, 4, 10, 5, 11], :]                          # (M, 6, 12)
        rows.append(Mt + np.repeat(np.arange(6 * M), 12)); cols.append(np.repeat(dofs[:, None, :], 6, 1).ravel()); vals.append(Ae.ravel())
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(Mt + 6 * M, n6))


def lane_and_sweep(b, synth_lane):
    dk = LC.Deck(b.pos.numpy(), b.bc_mask_dof.numpy())
    lane = np.zeros(b.pos.shape[0], bool)
    lines = dk.lines if not synth_lane else dk.lines[len(dk.lines) // 2 - 1:len(dk.lines) // 2 + 1]
    for ids, *_ in lines: lane[ids] = True
    Q = 1e5; s = dk.h
    F = [dk.axles([xa - s, xa], [Q, Q]) * lane for xa in np.linspace(dk.x0 + s, dk.x1, 40)]
    return np.array(F), np.flatnonzero(lane & dk.loadable)


def study(name, b, synth_lane):
    R = dict(name=name, nodes=int(b.pos.shape[0]), dof=6 * int(b.pos.shape[0]), beams=int(b.beam_index.shape[1]), trusses=int(b.member_index.shape[1]))
    nfree = len(BL.free_dofs(b)); R["free_dof"] = nfree; big = nfree > 50000; reps = 15 if nfree < 5000 else (7 if nfree < 50000 else 3)
    fr = BL.free_dofs(b); fvec = BL.load_vector(b)[fr]
    R["t_assemble"] = med(lambda: BL.assemble(b)[fr][:, fr].tocsc(), reps)
    K = BL.assemble(b)[fr][:, fr].tocsc(); R["nnz_K"] = int(K.nnz)
    R["t_factor"] = med(lambda: spla.splu(K), reps); lu = spla.splu(K); R["nnz_LU"] = int(lu.L.nnz + lu.U.nnz)
    if not big or A.threads != 1:                                      # MMD at 1e5 DOF takes ~7 min per call; SuperLU is single-threaded anyway
        R["t_factor_mmd"] = med(lambda: spla.splu(K, permc_spec="MMD_AT_PLUS_A"), reps)
    R["t_solve"] = med(lambda: lu.solve(fvec), reps); u0 = lu.solve(fvec)
    R["t_recover"] = med(lambda: rec(b, u0, fr), reps)
    R["t_recS_build"] = med(lambda: build_S(b)[:, fr].tocsr(), reps); Sf = build_S(b)[:, fr].tocsr()
    R["t_recS_case"] = med(lambda: Sf @ u0, reps); R["recS_vs_rec_maxrel"] = float(np.abs(Sf @ u0 - rec(b, u0, fr)).max() / np.abs(rec(b, u0, fr)).max())
    R["a_full"] = R["t_assemble"] + R["t_factor"] + R["t_solve"] + R["t_recover"]
    R["a_full_endtoend"] = med(lambda: rec(b, spla.splu(BL.assemble(b)[fr][:, fr].tocsc()).solve(fvec), fr), reps)
    if nfree <= 12000:
        Kd = K.toarray(); R["t_dense_lu_factor"] = med(lambda: sla.lu_factor(Kd), max(3, reps // 3)); cf = sla.lu_factor(Kd)
        R["t_dense_lu_solve"] = med(lambda: sla.lu_solve(cf, fvec), reps)
    R["b_case"] = R["t_solve"] + R["t_recover"]; R["b_case_S"] = R["t_solve"] + R["t_recS_case"]
    # (b) 40-position sweep
    Fz, lane = lane_and_sweep(b, synth_lane); R["sweep_lane_nodes"] = len(lane)
    def rhs(Fs):
        X = np.zeros((len(Fs), b.pos.shape[0], 6)); X[:, :, 2] = Fs; return np.ascontiguousarray(X.reshape(len(Fs), -1)[:, fr].T)
    Fr = rhs(Fz)
    R["t_sweep_backsub40"] = med(lambda: lu.solve(Fr), reps); Us = lu.solve(Fr)
    R["t_sweep_recover40"] = med(lambda: [rec(b, Us[:, k], fr) for k in range(40)], max(3, reps // 3))
    R["b_sweep40_direct"] = R["t_sweep_backsub40"] + R["t_sweep_recover40"]
    R["t_sweep_recS40"] = med(lambda: Sf @ Us, reps); R["b_sweep40_direct_S"] = R["t_sweep_backsub40"] + R["t_sweep_recS40"]
    nu = len(lane); ncomp = len(rec(b, u0, fr)); chunk = min(nu, 256)
    E = np.zeros((chunk, b.pos.shape[0])); E[np.arange(chunk), lane[:chunk]] = 1.0; Er = rhs(E)
    def infl_chunk():
        Ui = lu.solve(Er); return Sf @ Ui
    tch = med(infl_chunk, max(3, reps // 3)); R["infl_setup_extrapolated"] = nu > chunk; R["t_infl_setup"] = tch * nu / chunk
    Gc = infl_chunk(); Fl = Fz[:, lane[:chunk]].T.copy()
    R["t_infl_sweep40"] = med(lambda: Gc @ Fl, reps) * nu / chunk     # matmul cost is linear in the number of lane nodes
    R["infl_G_MB"] = ncomp * nu * 8 / 1e6
    if not R["infl_setup_extrapolated"]:                              # check: influence route == direct
        Fd = np.stack([rec(b, Us[:, k], fr) for k in range(40)], 1); R["infl_vs_direct_maxrel"] = float(np.abs(Gc @ Fl - Fd).max() / np.abs(Fd).max())
    R["b_sweep40_influence_total"] = R["t_infl_setup"] + R["t_infl_sweep40"]
    # (c) Sherman-Morrison-Woodbury single-member edit
    e = int(np.random.default_rng(1).integers(b.beam_index.shape[1])); be = types.SimpleNamespace(**vars(b))
    for k in ("beam_Iy", "beam_Iz", "beam_J"):
        v = getattr(b, k).clone(); v[e] *= 2.0; setattr(be, k, v)
    pos_free = -np.ones(6 * b.pos.shape[0], np.int64); pos_free[fr] = np.arange(nfree)
    def one(bb):
        s = types.SimpleNamespace(pos=bb.pos, beam_index=bb.beam_index[:, e:e + 1], member_index=bb.member_index[:, :0],
                                  **{k: getattr(bb, k)[e:e + 1] for k in ("beam_A", "beam_E", "beam_G", "beam_Iy", "beam_Iz", "beam_J")})
        return BL.element_matrices(s)[0]
    def smw_setup():
        (K1, dofs), (K0, _) = one(be), one(b); dK = K1[0] - K0[0]; lam, W = np.linalg.eigh(0.5 * (dK + dK.T))
        keep = np.abs(lam) > 1e-12 * np.abs(lam).max(); lam, W = lam[keep], W[:, keep]
        idx = pos_free[dofs[0]]; ok = idx >= 0; U = np.zeros((nfree, len(lam))); U[idx[ok]] = W[ok]
        Z = lu.solve(U); C = np.diag(1 / lam) + U.T @ Z; return U, Z, sla.lu_factor(C), C
    R["t_smw_setup"] = med(smw_setup, reps); U, Z, Cf, C = smw_setup(); R["smw_rank"] = int(U.shape[1]); R["smw_cond_C"] = float(np.linalg.cond(C))
    corr = lambda u: u - Z @ sla.lu_solve(Cf, U.T @ u)
    R["t_smw_case_correction"] = med(lambda: corr(u0), reps); R["c_case_given_base"] = R["t_smw_case_correction"] + R["t_recover"]
    R["c_case_incl_base_backsub"] = R["c_case_given_base"] + R["t_solve"]
    R["t_smw_sweep40_correction"] = med(lambda: corr(Us), reps)
    R["c_sweep40_given_base"] = R["t_smw_sweep40_correction"] + R["t_sweep_recover40"]
    R["c_sweep40_incl_base_backsub"] = R["c_sweep40_given_base"] + R["t_sweep_backsub40"]
    R["c_case_given_base_S"] = R["t_smw_case_correction"] + R["t_recS_case"]; R["c_sweep40_given_base_S"] = R["t_smw_sweep40_correction"] + R["t_sweep_recS40"]
    R["c_sweep40_incl_base_S"] = R["c_sweep40_given_base_S"] + R["t_sweep_backsub40"]   # (S rows of the edited member: 6 rows, update not timed)
    lu1 = spla.splu(BL.assemble(be)[fr][:, fr].tocsc())
    fa, fb = rec(be, corr(u0), fr), rec(be, lu1.solve(fvec), fr); R["smw_vs_fresh_maxrel_case"] = float(np.abs(fa - fb).max() / np.abs(fb).max())
    U1 = lu1.solve(Fr); Uc = corr(Us)
    R["smw_vs_fresh_maxrel_sweep"] = float(max(np.abs(rec(be, Uc[:, k], fr) - rec(be, U1[:, k], fr)).max() / np.abs(rec(be, U1[:, k], fr)).max() for k in range(0, 40, 4)))
    R["fresh_resid_rel"] = float(np.linalg.norm(BL.assemble(be)[fr][:, fr] @ corr(u0) - fvec) / np.linalg.norm(fvec))
    # (d) surrogate
    def items(Fs):
        out = []
        for fz in Fs:
            c = types.SimpleNamespace(**vars(b)); c.load_vec = torch.tensor(LC.to_load_vec(fz)); out.append(c)
        return out
    one_it = items(Fz[:1]); B1 = collate(one_it)
    with torch.no_grad():
        R["t_sur_collate1"] = med(lambda: collate(one_it), reps); R["t_sur_forward1"] = med(lambda: m.forward_all(B1), reps)
        ch = max(1, min(40, int(3e5 // b.pos.shape[0]))); R["sur_batch_chunk"] = ch; it40 = items(Fz)
        Bs = [collate(it40[k:k + ch]) for k in range(0, 40, ch)]
        R["t_sur_collate40"] = med(lambda: [collate(it40[k:k + ch]) for k in range(0, 40, ch)], max(3, reps // 3))
        R["t_sur_forward40"] = med(lambda: [m.forward_all(x) for x in Bs], max(3, reps // 3))
    R["d_case"] = R["t_sur_forward1"]; R["d_sweep40"] = R["t_sur_forward40"]
    R["peak_rss_GB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    print(json.dumps({k: (float("%.4g" % v) if isinstance(v, float) else v) for k, v in R.items()}), flush=True)
    return R


out = []; rng = None
ref = load("/home/kewei/FEA/sprint_x_girder_het/truss_test_audit/truss_00082.npz")
SZ = {"1e3": (4, 41), "1e4": (10, 166), "1e5": (20, 832)}
for s in A.sizes.split(","):
    if s == "real":
        for fam, f in (("vierendeel", "truss_00017"), ("arch", "truss_00040"), ("girder", "truss_00082")):
            out.append(study(f"real_{fam}", load(f"/home/kewei/FEA/sprint_x_{fam}_het/truss_test_audit/{f}.npz"), False))
    else:
        out.append(study(f"synth_{s}", synth(*SZ[s], ref), True))
json.dump(dict(threads=A.threads, results=out), open(A.out or f"{Y2R}/pilot_L/multiload/cost_t{A.threads}.json", "w"), indent=1)
