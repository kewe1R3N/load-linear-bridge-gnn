"""Exploratory DEVELOPMENT-SET analysis (new file; nothing existing is edited): nodal deflections from the load-linear force
operator L by the unit-load (virtual-work) method, without retraining ("route one").

Mechanics (first-order, Euler-Bernoulli elasticBeamColumn without shear deformation, Linear transformation, no offsets / releases:
exactly the label FE = baselines_L.assemble + models_L.element_forces + basic_from_local_torch). Loads are nodal only, so in
every element N and T are constant and My, Mz are linear. Basic forces q = (N, T, My_i, My_j, Mz_i, Mz_j) are END forces on the
element in local axes (N = f_x at j = tension, T = m_x at j); the internal moment is m(x) = -M_i (1 - x/L) + M_j x/L, hence
   delta_i = sum_truss N nbar L/EA + sum_beam [ N nbar L/EA + T tbar L/GJ
              + L/(6 E Iy) (2 My_i myb_i - My_i myb_j - My_j myb_i + 2 My_j myb_j) + (same for z with Iz) ]
with (nbar, ...) the member forces under a unit DOWNWARD load at node i (delta = downward deflection).
Variants per structure / case / target node: FE x FE (verification, must equal -u_z of the FE solve), (a) predicted real x FE
virtual, (b) FE real x predicted virtual, (c) predicted x predicted (fully surrogate). Real forces of the network = direct
forward of the actual load case (forward_multi); virtual = forward of unit loads (load-linearity checked numerically).

Data: eaai_v2/data/dev/test_{homog,het}_{fam}.pkl (first --n graphs each), state 'edit'; FE recomputed in float64 (stored
float32 labels compared). Deflection-check loads (truck alone, 0.25 truck + lane; design lanes from one kerb; LL + IM, m) are
rebuilt from the generator seed exactly as the ds2 generators' evaluate() and the ratio max(station-mean deflection) * lim / span
is recomputed (checked against ds2_meta['defl_ratio'] for the base state).

  CUDA_VISIBLE_DEVICES="" python code/eaai2_defl_L.py --n 50 --seeds 0,1,2 --out eaai_v2/results/defl_dev
Never reads sealed data (eaai2_common_L.guard_v2 on every path); CPU only.
"""
import argparse, json, os, pickle, sys, time, resource
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); Y2R = os.path.dirname(HERE); sys.path.insert(0, HERE)
FAMS = ("arch", "girder", "vierendeel"); SETS = ("homog", "het")
CK = "eaai_v2/checkpoints/L_R2_e75_lr0.0003_s{}"
TYPES = ("full", "dead", "deadlive", "hl93_service", "hl93_live", "sw_patch", "sw_axle2", "defl_check")
KIND2TYPE = {"rand_full": "full", "dead": "dead", "rand_deadlive": "deadlive", "hl93_service": "hl93_service",
             "sw_patch": "sw_patch", "sw_axle2": "sw_axle2"}
PARTS = ("axial", "torsion", "bending")
VARS = ("a", "b", "c", "cn")
ROLES = ("main", "trans", "other")


# ------------------------------------------------------------------------------------------------ mechanics
def flex(s):
    """Member flexibility as diagonal d (Mq,) + y/z bending 2x2 couplings; returns function vw(Qa, Qb, mask) -> (A, B) and
    component / role masks over q (layout [truss N (Mt) | beam (Mb, 6)])."""
    pos = s.pos.double().numpy(); mi = s.member_index.numpy(); bi = s.beam_index.numpy(); Mt, Mb = mi.shape[1], bi.shape[1]
    Lt = np.linalg.norm(pos[mi[1]] - pos[mi[0]], axis=1); Lb = np.linalg.norm(pos[bi[1]] - pos[bi[0]], axis=1)
    g = lambda k: getattr(s, k).double().numpy()
    E, G_, A, Iy, Iz, J = g("beam_E"), g("beam_G"), g("beam_A"), g("beam_Iy"), g("beam_Iz"), g("beam_J")
    d = np.zeros(Mt + 6 * Mb); o = np.zeros(Mt + 6 * Mb)                # diagonal and (i, j) off-diagonal of the moment pairs
    d[:Mt] = Lt / (g("member_E") * g("member_A"))
    db = np.zeros((Mb, 6)); ob = np.zeros((Mb, 6))
    db[:, 0] = Lb / (E * A); db[:, 1] = Lb / (G_ * J)
    fy, fz = Lb / (6 * E * Iy), Lb / (6 * E * Iz)
    db[:, 2] = db[:, 3] = 2 * fy; db[:, 4] = db[:, 5] = 2 * fz
    ob[:, 2] = ob[:, 3] = -fy; ob[:, 4] = ob[:, 5] = -fz                # coupling My_i <-> My_j (partner index), Mz idem
    d[Mt:] = db.reshape(-1); o[Mt:] = ob.reshape(-1)
    partner = np.arange(Mt + 6 * Mb); pb = np.tile(np.arange(6), (Mb, 1)); pb[:, 2], pb[:, 3], pb[:, 4], pb[:, 5] = 3, 2, 5, 4
    partner[Mt:] = (Mt + 6 * np.arange(Mb)[:, None] + pb).reshape(-1)
    comp = np.zeros(Mt + 6 * Mb, int); cb = np.tile(np.array([0, 1, 2, 2, 2, 2]), (Mb, 1)); comp[Mt:] = cb.reshape(-1)  # 0 ax 1 tor 2 bend
    role_m = np.zeros(Mt + Mb, int)                                       # util order [beams, trusses] -> q order
    if getattr(s, "main", None) is not None:
        mu = s.main.numpy(); tu = s.trans.numpy(); r = np.where(mu > 0, 0, np.where(tu > 0, 1, 2))
        rq = np.r_[r[Mb:], np.repeat(r[:Mb], 6)]
    else:
        rq = np.full(Mt + 6 * Mb, 2)

    def apply(Q):                                                         # C @ Q
        return d[:, None] * Q + o[:, None] * Q[partner]

    def vw(Qa, Qb, mask=None):
        W = apply(Qb)
        if mask is not None: W = W * mask[:, None]
        return Qa.T @ W
    return vw, comp, rq


def fe_units(s, nodes):
    """Float64 FE: unit DOWNWARD loads at `nodes` -> displacements U (6n, k) and member forces H (Mq, k)."""
    import scipy.sparse.linalg as spla
    C = CORE; n = s.pos.shape[0]; fr = C.BL.free_dofs(s); lu = spla.splu(C.BL.assemble(s)[fr][:, fr].tocsc())
    F = np.zeros((6 * n, len(nodes))); F[6 * np.asarray(nodes) + 2, np.arange(len(nodes))] = -1.0
    U = np.zeros((6 * n, len(nodes))); U[fr] = lu.solve(np.ascontiguousarray(F[fr]))
    H = []
    for k in range(len(nodes)):
        ef = C.L.element_forces(C.torch.tensor(U[:, k].reshape(-1, 6)), s)
        H.append(np.r_[ef["truss_N"].double().numpy().reshape(-1), C.L.basic_from_local_torch(ef["beam_local"]).double().numpy().reshape(-1)])
    return U, np.array(H).T


def net_forces(model, s, Fz):
    """Network member forces for vertical nodal load rows Fz (P, n) -> (Mq, P) float64 (direct forward, structure stream once)."""
    C = CORE; torch = C.torch; B = C.collate([s]); out = []
    with torch.no_grad():
        S = model.structure(B)
        for k in range(0, len(Fz), 64):
            F = torch.zeros(len(Fz[k:k + 64]), s.pos.shape[0], 3); F[:, :, 2] = torch.tensor(np.asarray(Fz[k:k + 64]), dtype=torch.float32)
            o = model.loads(S, F)
            out.append(torch.cat([o["truss"].double(), o["beam"].double().reshape(len(F), -1)], 1).numpy())
    return np.concatenate(out).T


# ------------------------------------------------------------------------------------------------ design deflection check
def design_check(z, fam, n):
    """Generator's live-load deflection check: candidate vertical load rows (K, n), ids (stations x lines), segments [(a, b, Li)]
    of station indices with span length, limit (800 / 1000)."""
    meta = json.loads(str(z["ds2_meta"])); seed = meta["seed"]; prm = meta["params"]
    if isinstance(prm, str): prm = eval(prm)
    if fam == "arch":
        import ds2_arch_L as M, arch19_gen_L as A
        p, top = A._geometry(seed); ld = M.design_loads(p, top); ids = np.asarray(ld["obj"].ids); lim = ld["defl_lim"]; lz = slice(0, 1)
        segs = [(0, ids.shape[0] - 1, p["span"])]
    elif fam == "girder":
        import ds2_girder_L as M
        p, top = M._geometry(seed, prm.get("zoned", False)); ld = M.design_loads(p, top); ids = np.asarray(top["ids"]); lim = M.DEFL_LIM; lz = slice(None)
        pi = top["piers"]; segs = [(pi[k], pi[k + 1], top["xs"][pi[k + 1]] - top["xs"][pi[k]]) for k in range(p["n_spans"])]
    else:
        import gv20_vier_L as M
        p, top = M._geometry(seed); ld = M.design_loads(p, top); ids = np.asarray(top["ids"]); lim = ld["defl_lim"]; lz = slice(0, 1)
        segs = [(0, ids.shape[0] - 1, p["span"])]
    assert np.allclose(top["P"], z["pos"], atol=1e-3) and len(top["P"]) == n
    lv = ld["live"]; c = ld["call"]; VZ = lv["VEH"][c, 0]; LZ = lv["LANE"][c][lz]
    cand = np.vstack([VZ, (0.25 * VZ[None] + LZ[:, None]).reshape(-1, VZ.shape[-1])])
    return cand, ids, segs, float(lim), float(p["span"])


def check_ratio(dn, ids, segs, lim):
    """dn (n_nodes, K) downward deflection -> generator's ratio max over spans of max station-mean deflection * lim / L_i."""
    dm = dn[ids].mean(1)                                                  # (stations, K)
    return max(float(dm[a:b + 1].max()) * lim / Li for a, b, Li in segs)


# ------------------------------------------------------------------------------------------------ per structure
def structure(G, path, models, A):
    C = CORE; torch = C.torch; import loadcases_L as LC, eaai2_loads_L as V2
    f = C.resolve_file(G["file"], None); b = C.load_npz(f); s = C.edited(b, G["e"], A.edit_w); z = np.load(f)
    n = s.pos.shape[0]; bc = s.bc_mask_dof.numpy(); dk = LC.Deck(b.pos.numpy(), bc)
    free = np.flatnonzero(bc[:, 2] < 0.5); T = np.flatnonzero(dk.loadable)
    tpos = np.searchsorted(free, T); assert np.array_equal(free[tpos], T)
    fam = C.set_fam(G, path)[1]; st = G["states"]["edit"]; kinds = list(st.get("kinds", G["kinds"]))
    Fz_all = np.asarray(st["Fz"], np.float64)
    sel = [k for k, kd in enumerate(kinds) if kd in KIND2TYPE]; Fz = Fz_all[sel]; ctype = [KIND2TYPE[kinds[k]] for k in sel]
    # derived live part of HL-93 service = service - dead
    kd = [k for k in sel if kinds[k] == "dead"]; ks = [k for k in sel if kinds[k] == "hl93_service"]
    if kd and ks:
        Fz = np.vstack([Fz, Fz_all[ks] - Fz_all[kd[0]][None]]); ctype += ["hl93_live"] * len(ks)
    cand, ids, segs, lim, span = design_check(z, fam, n)
    cand = np.where((bc[:, 2] > 0.5)[None], 0.0, cand)                    # loads on uz-restrained nodes go to the reactions
    Fz = np.vstack([Fz, cand]); ctype += ["defl_check"] * len(cand)
    assert np.abs(Fz[:, bc[:, 2] > 0.5]).max(initial=0) == 0
    ctype = np.array(ctype); W = -Fz[:, free].T                           # downward load magnitudes (|free|, P)
    t0 = time.time()
    U, Hf = fe_units(s, free); vw, comp, rq = flex(s)
    D_fe = -U[6 * T + 2]                                                  # (|T|, |free|) downward deflection, unit downward loads
    D_vw = vw(Hf[:, tpos], Hf)
    out = dict(file=f, fam=fam, e=int(G["e"]), n_T=len(T), n_free=len(free), lim=lim, span=span,
               verify_unit=float(np.abs(D_vw - D_fe).max() / np.abs(D_fe).max()))
    qF = Hf @ W; dFE = D_fe @ W                                           # (Mq, P), (|T|, P)
    out["verify_cases"] = float(np.abs(vw(Hf[:, tpos], qF) - dFE).max() / np.abs(dFE).max())
    # stored float32 labels of the dev pickle (same structure / state) vs float64 recompute; VW with stored real labels
    qS = np.concatenate([np.asarray(st["tN"], np.float64)[sel], np.asarray(st["qb"], np.float64)[sel].reshape(len(sel), -1)], 1).T
    out["label_vs_recompute"] = float(np.abs(qS - qF[:, :len(sel)]).max() / np.abs(qF[:, :len(sel)]).max())
    out["verify_stored_labels"] = float(np.abs(vw(Hf[:, tpos], qS) - dFE[:, :len(sel)]).max() / np.abs(dFE[:, :len(sel)]).max())
    # generator (OpenSees) check on the BASE structure, stored load pattern: VW(stored labels) vs stored y
    if A.verify_gen:
        b0 = b; U0, H0 = fe_units(b0, free); vw0, _, _ = flex(b0)
        w0 = -b0.load_vec.numpy()[free, 2]
        qG = np.r_[z["member_N"].astype(np.float64).reshape(-1), z["beam_basic"].astype(np.float64).reshape(-1)]
        dG = -z["y"][T, 2].astype(np.float64)
        out["verify_gen_vw_vs_y"] = float(np.abs(vw0(H0[:, tpos], qG[:, None])[:, 0] - dG).max() / np.abs(dG).max())
        out["verify_myfe_vs_y"] = float(np.abs((-U0[6 * T + 2]) @ w0 - dG).max() / np.abs(dG).max())
        dnb = np.zeros((n, len(cand))); dnb[free] = (-U0[6 * free + 2]) @ (-cand[:, free].T)
        out["defl_ratio_base_recomputed"] = check_ratio(dnb, ids, segs, lim)
        meta = json.loads(str(z["ds2_meta"])); out["defl_ratio_meta"] = float(meta.get("defl_ratio", np.nan))
    out["t_fe"] = time.time() - t0
    # force-level context: utilisation (true W, main members) of the real cases
    def util(q):
        Mt = s.member_index.shape[1]; tN = torch.tensor(q[:Mt].T); qb = torch.tensor(q[Mt:].T.reshape(q.shape[1], -1, 6))
        return C.util_batch(s, tN, qb)
    uF = util(qF); main = s.main if getattr(s, "main", None) is not None else None
    masks = {p: (comp == i).astype(float) for i, p in enumerate(PARTS)}
    rmask = {r: (rq == i).astype(float) for i, r in enumerate(ROLES)}
    res = {}
    def full_n(dT):
        x = np.zeros((n,) + dT.shape[1:]); x[T] = dT; return x
    for sd, m in models.items():
        t1 = time.time()
        qP = net_forces(m, s, Fz)                                         # direct, (Mq, P)
        Hp = net_forces(m, s, -np.eye(n)[free])                           # unit downward loads at all free-uz nodes (|free| cases)
        Hp2 = net_forces(m, s, -A.unit_scale * np.eye(n)[free]) / A.unit_scale if sd == list(models)[0] else None
        qsup = Hp @ W
        lin = np.abs(qsup - qP).max(0) / np.abs(qP).max(0)
        V = Hp[:, tpos]; Vf = Hf[:, tpos]
        d = dict(a=vw(Vf, qP), b=vw(V, qF), c=vw(V, qP), cn=vw(V, qP, (comp != 1).astype(float)))   # cn: post-hoc, torsion terms dropped
        r = dict(t_net=time.time() - t1, lin_med=float(np.median(lin)), lin_max=float(lin.max()))
        if Hp2 is not None: r["unit_scale_dev"] = float(np.abs(Hp2 - Hp).max() / np.abs(Hp).max())
        gn = C.gn_batch(util(qP), uF, main)
        per = {}
        for ty in TYPES:
            ix = np.flatnonzero(ctype == ty)
            if not len(ix): continue
            dF = dFE[:, ix]; mxF = dF.max(0)                             # max downward deflection per case
            rec = dict(env_FE=float(dF.max()))
            for v in VARS:
                dv = d[v][:, ix]; mxv = dv.max(0)
                rec[f"max_err_{v}"] = float((np.abs(mxv - mxF) / np.abs(mxF)).max())          # worst case within type
                rec[f"max_err_med_{v}"] = float(np.median(np.abs(mxv - mxF) / np.abs(mxF)))
                rec[f"env_err_{v}"] = float(abs(dv.max() - dF.max()) / abs(dF.max()))
                rec[f"prof_err_{v}"] = float((np.abs(dv - dF).max(0) / np.abs(dF).max(0)).max())
                rec[f"argmax_same_{v}"] = float(np.mean(dv.argmax(0) == dF.argmax(0)))
            rec["gn"] = float(gn[ix].max()); rec["gn_med"] = float(np.median(gn[ix]))
            # breakdown (variant c) at the governing case (largest FE max deflection) and its max node
            kc = ix[int(mxF.argmax())]; iT = int(dFE[:, kc].argmax()); den = dFE[iT, kc]
            bd = {}
            for pn, pm in masks.items():
                for rn, rm in rmask.items():
                    mk = pm * rm
                    if not mk.any(): continue
                    fe_ = vw(Vf[:, iT:iT + 1], qF[:, kc:kc + 1], mk)[0, 0]
                    c_ = vw(V[:, iT:iT + 1], qP[:, kc:kc + 1], mk)[0, 0]
                    a_ = vw(Vf[:, iT:iT + 1], qP[:, kc:kc + 1], mk)[0, 0]
                    b_ = vw(V[:, iT:iT + 1], qF[:, kc:kc + 1], mk)[0, 0]
                    bd[f"{pn}|{rn}"] = dict(fe=float(fe_ / den), err_c=float((c_ - fe_) / den), err_a=float((a_ - fe_) / den), err_b=float((b_ - fe_) / den))
            rec["breakdown"] = bd; rec["gov_case_gn"] = float(gn[kc])
            if ty == "defl_check":
                dn = full_n
                rec["ratio_FE"] = check_ratio(dn(dFE[:, ix]), ids, segs, lim)
                for v in VARS: rec[f"ratio_{v}"] = check_ratio(dn(d[v][:, ix]), ids, segs, lim)
            per[ty] = rec
        r["types"] = per; res[sd] = r
    out["seeds"] = res
    return out


CORE = None


def main():
    global CORE
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=50); ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--out", default="eaai_v2/results/defl_dev"); ap.add_argument("--families", default=",".join(FAMS))
    ap.add_argument("--sets", default=",".join(SETS)); ap.add_argument("--edit_w", default="sqrt2"); ap.add_argument("--unit_scale", type=float, default=1e5)
    ap.add_argument("--verify_gen", type=int, default=1); ap.add_argument("--threads", type=int, default=4); ap.add_argument("--tag", default="")
    A = ap.parse_args(); os.chdir(Y2R)
    import eaai2_evalcore_L as C
    C.init("true", "cpu", A.threads); CORE = C; torch = C.torch
    import eaai2_common_L as EC
    models = {}
    for sd in A.seeds.split(","):
        v = json.load(open(os.path.join(CK.format(sd), "validation.json")))["selected"]; ck = v["ckpt"]
        assert C.sha256_file(ck) == v["sha256"], ck
        m = EC.build_model("L"); m.load_state_dict(torch.load(ck, map_location="cpu")); models[f"s{sd}"] = m.eval()
    os.makedirs(A.out, exist_ok=True); t0 = time.time(); rows = []
    for hs in A.sets.split(","):
        for fam in A.families.split(","):
            path = C.guard(os.path.join(EC.V2_DEV, f"test_{hs}_{fam}.pkl"))
            D = pickle.load(open(path, "rb")); Gs = D["graphs"][:A.n]; del D
            assert Gs and all("edit" in g["states"] for g in Gs)
            # one-off: my direct forward == the evaluation pipeline's Predictor.forward (first structure, 3 cases)
            if not rows:
                g = Gs[0]; b = C.load_npz(C.resolve_file(g["file"], None)); s = C.edited(b, g["e"], A.edit_w)
                P = C.Predictor("L", None, model=models[list(models)[0]]); Fz = np.asarray(g["states"]["edit"]["Fz"][:3], np.float64)
                tP, bP = P.forward(s, Fz); q1 = np.concatenate([tP.numpy(), bP.numpy().reshape(3, -1)], 1).T
                q2 = net_forces(models[list(models)[0]], s, Fz); pred_check = float(np.abs(q1 - q2).max() / np.abs(q1).max())
                print("forward_multi vs Predictor.forward max rel dev", pred_check, flush=True)
            for gi, G in enumerate(Gs):
                r = structure(G, path, models, A); r.update(set=hs, gidx=gi); rows.append(r)
                if gi % 10 == 0:
                    print(hs, fam, gi, f"verify {r['verify_unit']:.1e} {r['verify_cases']:.1e} gen {r.get('verify_gen_vw_vs_y', np.nan):.1e}",
                          f"{time.time() - t0:.0f}s rss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.2f} GB", flush=True)
            del Gs
    meta = dict(n=A.n, seeds=A.seeds, edit_w=A.edit_w, state="edit", wall_s=time.time() - t0, pred_check=pred_check,
                peak_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, unit_scale=A.unit_scale,
                ckpts={k: json.load(open(os.path.join(CK.format(k[1:]), "validation.json")))["selected"] for k in models})
    json.dump(dict(meta=meta, rows=rows), open(os.path.join(A.out, f"defl_rows{A.tag}.json"), "w"), default=float)
    report(rows, meta, A)


# ------------------------------------------------------------------------------------------------ tables
def q(x, p): x = np.asarray(x, float); x = x[np.isfinite(x)]; return float(np.quantile(x, p)) if len(x) else float("nan")


def report(rows, meta, A):
    seeds = sorted(rows[0]["seeds"]); L = []; S = {}
    groups = [(f"{hs}_{fam}", [r for r in rows if r["set"] == hs and r["fam"] == fam]) for hs in SETS for fam in FAMS] + \
             [(f"{hs}_all", [r for r in rows if r["set"] == hs]) for hs in SETS] + [("pooled", rows)]
    groups = [(g, rr) for g, rr in groups if rr]
    L.append(f"# Deflections from the force operator L by virtual work (development set, exploratory)\n")
    L.append(f"n per family x set = {meta['n']}; seeds {meta['seeds']}; state edit; wall {meta['wall_s']:.0f} s; peak RSS {meta['peak_rss_gb']:.2f} GB\n")
    L.append("## 1. Verification (FE x FE, float64; no network)\n")
    L.append("| group | n | max rel. err unit flexibility | max rel. err cases | stored f32 labels vs f64 recompute | VW(stored labels) | generator: VW(stored OpenSees labels) vs stored y | my FE vs stored y | defl ratio recomputed vs meta (max abs diff) |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for g, rr in groups:
        f = lambda k: max(r.get(k, np.nan) for r in rr)
        dr = max(abs(r.get("defl_ratio_base_recomputed", np.nan) - r.get("defl_ratio_meta", np.nan)) for r in rr)
        L.append(f"| {g} | {len(rr)} | {f('verify_unit'):.1e} | {f('verify_cases'):.1e} | {f('label_vs_recompute'):.1e} | {f('verify_stored_labels'):.1e} | "
                 f"{f('verify_gen_vw_vs_y'):.1e} | {f('verify_myfe_vs_y'):.1e} | {dr:.1e} |")
        S.setdefault(g, {})["verify"] = dict(unit=f("verify_unit"), cases=f("verify_cases"), labels=f("label_vs_recompute"), stored=f("verify_stored_labels"),
                                             gen=f("verify_gen_vw_vs_y"), myfe_y=f("verify_myfe_vs_y"), defl_ratio_absdiff=dr)
    L.append("\n## 2. Network linearity / unit-load admissibility\n")
    lin = [r["seeds"][s]["lin_max"] for r in rows for s in seeds]; linm = [r["seeds"][s]["lin_med"] for r in rows for s in seeds]
    us = [r["seeds"][s]["unit_scale_dev"] for r in rows for s in seeds if "unit_scale_dev" in r["seeds"][s]]
    L.append(f"max_case |L(p) - sum_j p_j L(e_j)| / max|L(p)|: median over structures x seeds {np.median(linm):.2e}, max {np.max(lin):.2e}. "
             f"Unit load 1 N vs {A.unit_scale:g} N (rescaled): max rel. dev {np.max(us):.2e}. forward_multi vs Predictor.forward: {meta['pred_check']:.1e}.\n")
    S["linearity"] = dict(lin_med=float(np.median(linm)), lin_max=float(np.max(lin)), unit_scale_dev=float(np.max(us)), pred_check=meta["pred_check"])
    for metric, title in (("max_err", "(i) relative error of the maximum downward deflection, worst case within the type"),
                          ("env_err", "(i') relative error of the deflection envelope (max over cases and deck nodes)"),
                          ("prof_err", "(ii) normalised profile error max_i |d_pred - d_FE| / max_i |d_FE|, worst case within the type")):
        L.append(f"\n## 3{'abc'[('max_err', 'env_err', 'prof_err').index(metric)]}. {title}\n")
        L.append("median / P90 over structures (each structure: mean over the 3 seeds); variants a = pred real x FE virtual, b = FE real x pred virtual, c = pred x pred\n")
        L.append("| group | type | n | a | b | c | c without torsion (post hoc) | force gn (worst in type) |"); L.append("|---|---|---|---|---|---|---|---|")
        for g, rr in groups:
            for ty in TYPES:
                rr2 = [r for r in rr if ty in r["seeds"][seeds[0]]["types"]]
                if not rr2: continue
                cell = {}
                for v in VARS:
                    x = [np.mean([r["seeds"][s]["types"][ty][f"{metric}_{v}"] for s in seeds]) for r in rr2]; cell[v] = (q(x, .5), q(x, .9))
                x = [np.mean([r["seeds"][s]["types"][ty]["gn"] for s in seeds]) for r in rr2]; cell["gn"] = (q(x, .5), q(x, .9))
                S.setdefault(g, {}).setdefault(metric, {})[ty] = cell
                L.append(f"| {g} | {ty} | {len(rr2)} | " + " | ".join(f"{cell[k][0]:.3f} / {cell[k][1]:.3f}" for k in VARS + ("gn",)) + " |")
    # deflection check verdict
    L.append("\n## 4. Serviceability check (generator's live-load deflection check, ratio = max station-mean deflection x lim / span; fail if > 1)\n")
    L.append("| group | n | lim (800/1000 counts) | FE ratio median [min, max] | FE fails | flips a | flips b | flips c | flips c-noT (share, mean over seeds) | |ratio_c / ratio_FE - 1| median / P90 | same for c-noT |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for g, rr in groups:
        rr2 = [r for r in rr if "defl_check" in r["seeds"][seeds[0]]["types"]]
        if not rr2: continue
        rF = np.array([r["seeds"][seeds[0]]["types"]["defl_check"]["ratio_FE"] for r in rr2])
        fl = {v: np.mean([np.mean([(r["seeds"][s]["types"]["defl_check"][f"ratio_{v}"] > 1) != (r["seeds"][s]["types"]["defl_check"]["ratio_FE"] > 1) for r in rr2]) for s in seeds]) for v in VARS}
        er = [np.mean([abs(r["seeds"][s]["types"]["defl_check"]["ratio_c"] / r["seeds"][s]["types"]["defl_check"]["ratio_FE"] - 1) for s in seeds]) for r in rr2]
        ern = [np.mean([abs(r["seeds"][s]["types"]["defl_check"]["ratio_cn"] / r["seeds"][s]["types"]["defl_check"]["ratio_FE"] - 1) for s in seeds]) for r in rr2]
        lims = f"{sum(r['lim'] == 800 for r in rr2)}/{sum(r['lim'] == 1000 for r in rr2)}"
        L.append(f"| {g} | {len(rr2)} | {lims} | {np.median(rF):.3f} [{rF.min():.3f}, {rF.max():.3f}] | {int((rF > 1).sum())} | {fl['a']:.3f} | {fl['b']:.3f} | {fl['c']:.3f} | {fl['cn']:.3f} | {q(er, .5):.3f} / {q(er, .9):.3f} | {q(ern, .5):.3f} / {q(ern, .9):.3f} |")
        S.setdefault(g, {})["check"] = dict(n=len(rr2), fe_ratio_med=float(np.median(rF)), fe_ratio_min=float(rF.min()), fe_ratio_max=float(rF.max()),
                                            fe_fail=int((rF > 1).sum()), flips=fl, ratio_err_c=(q(er, .5), q(er, .9)), ratio_err_cn=(q(ern, .5), q(ern, .9)))
    # breakdown
    L.append("\n## 5. Breakdown of the variant-(c) error at the governing case / max-deflection node (signed share of delta_FE; mean over seeds; median over structures of |err|)\n")
    for ty in ("hl93_live", "full", "defl_check"):
        L.append(f"\n### type {ty}\n"); L.append("| group | part|role | FE share median | median abs err_c | median abs err_a | median abs err_b | share of sum abs err_c (mean) |")
        L.append("|---|---|---|---|---|---|---|")
        for g, rr in groups:
            if g not in ("pooled",) and not g.endswith("_all") and g.split("_")[0] not in SETS: continue
            keys = sorted({k for r in rr for k in r["seeds"][seeds[0]]["types"].get(ty, {}).get("breakdown", {})})
            if not keys: continue
            tot = [sum(np.mean([abs(r["seeds"][s]["types"][ty]["breakdown"].get(k, {}).get("err_c", 0)) for s in seeds]) for k in keys) for r in rr]
            for k in keys:
                get = lambda fld: [np.mean([r["seeds"][s]["types"][ty]["breakdown"].get(k, {}).get(fld, 0.0) for s in seeds]) for r in rr]
                sh = np.mean([abs(np.mean([r["seeds"][s]["types"][ty]["breakdown"].get(k, {}).get("err_c", 0) for s in seeds])) / max(t, 1e-30) for r, t in zip(rr, tot)])
                cell = dict(fe=q(get("fe"), .5), c=q(np.abs(get("err_c")), .5), a=q(np.abs(get("err_a")), .5), b=q(np.abs(get("err_b")), .5), share=float(sh))
                S.setdefault(g, {}).setdefault("breakdown", {}).setdefault(ty, {})[k] = cell
                L.append(f"| {g} | {k} | {cell['fe']:.3f} | {cell['c']:.4f} | {cell['a']:.4f} | {cell['b']:.4f} | {cell['share']:.2f} |")
    # correlation with force error
    from scipy.stats import spearmanr
    L.append("\n## 6. Correlation (Spearman, over structures x seeds) of the variant-(c) max-deflection error with the force-level gn\n")
    L.append("| type | rho (c vs gn worst) | rho (a vs gn) | rho (b vs gn) |"); L.append("|---|---|---|---|")
    for ty in TYPES:
        xs = [(r["seeds"][s]["types"][ty]["max_err_c"], r["seeds"][s]["types"][ty]["max_err_a"], r["seeds"][s]["types"][ty]["max_err_b"], r["seeds"][s]["types"][ty]["gn"])
              for r in rows for s in seeds if ty in r["seeds"][s]["types"]]
        if len(xs) < 5: continue
        X = np.array(xs); rc = [float(spearmanr(X[:, k], X[:, 3])[0]) for k in range(3)]
        S.setdefault("corr", {})[ty] = rc
        L.append(f"| {ty} | {rc[0]:.2f} | {rc[1]:.2f} | {rc[2]:.2f} |")
    # seed spread
    L.append("\n## 7. Seed spread (pooled, variant c, max_err median per seed)\n")
    L.append("| type | " + " | ".join(seeds) + " |"); L.append("|---|" + "---|" * len(seeds))
    for ty in TYPES:
        vals = [q([r["seeds"][s]["types"][ty]["max_err_c"] for r in rows if ty in r["seeds"][s]["types"]], .5) for s in seeds]
        S.setdefault("seed_spread", {})[ty] = vals
        L.append(f"| {ty} | " + " | ".join(f"{v:.4f}" for v in vals) + " |")
    tn = np.median([r["t_fe"] for r in rows]); tnet = np.median([r["seeds"][s]["t_net"] for r in rows for s in seeds])
    L.append(f"\nRuntime per structure (median): FE units + recovery {tn:.2f} s, network per seed {tnet:.2f} s.\n")
    S["meta"] = meta
    json.dump(S, open(os.path.join(A.out, f"defl_summary{A.tag}.json"), "w"), indent=1, default=float)
    open(os.path.join(A.out, f"defl_tables{A.tag}.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--report":
        A = argparse.Namespace(out=sys.argv[2], tag=sys.argv[3] if len(sys.argv) > 3 else "", unit_scale=1e5)
        D = json.load(open(os.path.join(A.out, f"defl_rows{A.tag}.json"))); report(D["rows"], D["meta"], A)
    else:
        main()
