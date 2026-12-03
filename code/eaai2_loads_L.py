"""EAAI v2 load / data-field module (new file; loadcases_L, eaai_loads_L, ds2_loads_L, build_multiload_L are imported, NOT edited).

Used by code/real_force2_L.py (hooks, all no-ops or bit-identical with the v1 switch values) and by code/eaai2_build_dev_L.py.

TRAINING SAMPLERS  sample_train(dk, rs, prange, sampler, dead=None, p_dead=0.25, p_lines=0.15)
  R0, dead=None : EXACTLY eaai_loads_L.sample_train(dk, rs, prange, "R0") = loadcases_L.Deck.draw_mix (bit-identical draws and
                  RNG consumption).
  R1, dead=None : EXACTLY eaai_loads_L.sample_train(..., "R1").
  R2, dead=None : EXACTLY ds2_loads_L.sample_train(..., sampler="R1", p_lines) (one rs.random() first; < p_lines -> 'lines').
  dead = f_dead (the structure's own unfactored DC + DW, vertical, all free nodes): the mixture's 'deadlive' slot (v1: artificial
                  uniform full(P (1 - rho)) + patch(rho P)) is replaced: with probability p_dead (one extra rs.random()) the case
                  is 'dead' = f_dead alone, otherwise 'deadlive_real' = f_dead + one patch draw (Deck.draw('patch'), q ~ prange).
                  Every other kind and the RNG order before the slot are unchanged.
  Kind probabilities (DOCUMENTED_PROBS; checked empirically by selfcheck()):
    R0  (dead none): orig .25 full .10 patch .25 axles .20 deadlive .20
    R0  (dead real): orig .25 full .10 patch .25 axles .20 dead .05 deadlive_real .15
    R1  = 0.8 R0 + oneside_patch .10 + offset_patch .10
    R2  = 0.85 R1 + lines .15
  magnitudes: prange = loadcases_L.P_RANGE[fam] (v1, --mag family) or (0.3, 1.3) x ds2_P_des (--mag design = ds2_loads_L.prange).

DATA FIELDS  extra_fields(b, z, f, a): attributes added to a loaded structure (never in real_force_L.KEYS, so collate / the data
  hash are unchanged): beam_Wy, beam_Wz (float64 torch or None), P_des (float or None), dead (np float64 (N,) or None; uz-restrained
  components zeroed unless --dead_supports keep), main / trans (float64 0/1 torch in util order [beams, trusses] or None), Mcorr
  (np (nb, 4, 3) or None), file.

DEV-SET CASES  dev_cases(...) (eaai2_build_dev_L): v1 main 50 (= build_multiload_L.cases when prange is the family range and dead
  is None) with the 'rand_deadlive' cases redefined as f_dead + patch when dead is given; plus 'dead', 'dl_sw_patch' x 20,
  'dl_sw_axle2' x 20 (dead + every sweep position), diag13 controlled loads 'd13_<cov>_a<alpha>' and HL-93 'hl93_service' /
  'hl93_strength' (ds2_hl93eval_L).
"""
import json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import loadcases_L as LC  # noqa: E402
import eaai_loads_L as EL  # noqa: E402
_cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
import ds2_loads_L as DL  # noqa: E402   (imports build_multiload_L, which sets CUDA_VISIBLE_DEVICES="" if unset: undone below)
if _cvd is None: os.environ.pop("CUDA_VISIBLE_DEVICES", None)
else: os.environ["CUDA_VISIBLE_DEVICES"] = _cvd

FAMS = ("vierendeel", "arch", "girder")
RAND_KINDS = EL.RAND_KINDS
D13_ALPHAS = (0.0, 0.5, 1.0)
MCF = {"dead": (1.0, 1.0, 1.0, 0.0), "service": (1.0, 1.0, 1.0, 1.0), "strength": (1.25, 1.25, 1.5, 1.75), "none": (0.0, 0.0, 0.0, 0.0)}


def _r0(dead):
    if dead: return {"orig": .25, "full": .10, "patch": .25, "axles": .20, "dead": .05, "deadlive_real": .15}
    return {"orig": .25, "full": .10, "patch": .25, "axles": .20, "deadlive": .20}


def documented_probs(sampler, dead, p_dead=0.25, p_lines=0.15):
    P = _r0(dead)
    if dead: P["dead"], P["deadlive_real"] = 0.20 * p_dead, 0.20 * (1 - p_dead)
    if sampler in ("R1", "R2"):
        P = {k: 0.8 * v for k, v in P.items()}; P.update(oneside_patch=0.10, offset_patch=0.10)
    if sampler == "R2":
        P = {k: (1 - p_lines) * v for k, v in P.items()}; P["lines"] = p_lines
    return P


# ------------------------------------------------------------------------------------------------ training sampler
def _mix_dead(dk, rs, pr, dead, p_dead):
    names, w = zip(*LC.TRAIN_MIX); kind = names[int(rs.choice(len(names), p=np.array(w) / sum(w)))]
    if kind == "orig": return None, dict(kind="orig")
    if kind != "deadlive": return dk.draw(kind, rs, pr)
    if rs.random() < p_dead: return dead.copy(), dict(kind="dead")
    fz, m = dk.draw("patch", rs, pr)
    return dead + fz, dict(kind="deadlive_real", live=m)


def sample_train(dk, rs, pr, sampler="R0", dead=None, p_dead=0.25, p_lines=0.15):
    if sampler == "R2":
        if rs.random() < p_lines: return DL.draw_lines(dk, rs, pr)
        sampler = "R1"
    if dead is None: return EL.sample_train(dk, rs, pr, sampler)
    if sampler == "R1":
        u = rs.random()
        if u >= 0.8: return EL.draw_oneside(dk, rs, pr) if u < 0.9 else EL.draw_offset(dk, rs, pr)
    elif sampler != "R0":
        raise ValueError(sampler)
    return _mix_dead(dk, rs, pr, dead, p_dead)


def prange(b, fam, a):
    if getattr(a, "mag", "family") == "design":
        assert getattr(b, "P_des", None) is not None, f"--mag design needs ds2_P_des ({getattr(b, 'file', '?')})"
        return (DL.F_LO * b.P_des, DL.F_HI * b.P_des)
    return LC.P_RANGE[fam]


def draw_train(dk, rs, b, fam, a):
    dead = None
    if getattr(a, "dead", "none") == "real":
        dead = getattr(b, "dead", None); assert dead is not None, f"--dead real needs ds2_dead_load_vec ({getattr(b, 'file', '?')})"
    return sample_train(dk, rs, prange(b, fam, a), getattr(a, "sampler", "R0"), dead, getattr(a, "p_dead", 0.25), getattr(a, "p_lines", 0.15))


def unit_nodes(dk, b, a):
    """Unit-load node set of the U model: v1 = loadable deck nodes; deck_dead = + free-uz nodes that carry dead load."""
    ld = np.flatnonzero(dk.loadable)
    if getattr(a, "unit_nodes", "deck") == "deck" or getattr(b, "dead", None) is None: return ld
    bc = b.bc_mask_dof.numpy() if hasattr(b.bc_mask_dof, "numpy") else np.asarray(b.bc_mask_dof)
    return np.flatnonzero(dk.loadable | ((np.abs(b.dead) > 0) & (bc[:, 2] < 0.5)))


def eval_unit_nodes(b, dk, Fz):
    """Superposition node set at evaluation: v1 loadable nodes first (same order as v1), then every further node with a
    restrained-free uz that carries load in any case (empty for v1 data -> identical to v1)."""
    ld = np.flatnonzero(dk.loadable); Fz = np.asarray(Fz)
    bc = b.bc_mask_dof.numpy() if hasattr(b.bc_mask_dof, "numpy") else np.asarray(b.bc_mask_dof)
    used = (np.abs(Fz) > 0).any(0) & ~dk.loadable
    assert not (used & (bc[:, 2] > 0.5)).any(), "load on a uz-restrained node (zero it first)"
    return np.r_[ld, np.flatnonzero(used)].astype(np.int64)


# ------------------------------------------------------------------------------------------------ structure fields
def _tt(x):
    import torch
    return torch.tensor(np.asarray(x, dtype=np.float64))


def extra_fields(b, z, f, a=None):
    fs = z.files; b.file = f
    b.beam_Wy, b.beam_Wz = (_tt(z["beam_Wy"]), _tt(z["beam_Wz"])) if "beam_Wy" in fs else (None, None)
    b.P_des = float(z["ds2_P_des"]) if "ds2_P_des" in fs else None
    if "ds2_dead_load_vec" in fs:
        d = z["ds2_dead_load_vec"][:, 2].astype(np.float64).copy()
        if getattr(a, "dead_supports", "zero") == "zero": d[z["bc_mask_dof"][:, 2] > 0.5] = 0.0
        b.dead = d
    else:
        b.dead = None
    if "ds2_main_beam" in fs:
        nt = z["member_index"].shape[1]
        b.main = _tt(np.r_[z["ds2_main_beam"].astype(bool), z["ds2_main_member"].astype(bool)].astype(np.float64))
        meta = json.loads(str(z["ds2_meta"])); names = meta["role_names"]; tr = set(meta.get("transverse_roles", []))
        b.trans = _tt(np.r_[[names[int(r)] in tr for r in z["ds2_beam_role"]], np.zeros(nt, bool)].astype(np.float64))
        b.Mcorr = z["ds2_Mcorr"].astype(np.float64) if "ds2_Mcorr" in fs else None
        b.fam_meta = meta.get("family")
    else:
        b.main = b.trans = b.Mcorr = None
    return b


def dev_fields(it, d, dev):
    for k in ("beam_Wy", "beam_Wz", "main", "trans"):
        v = getattr(it, k, None); setattr(d, k, v.to(dev) if v is not None else None)


def aug_w(it, c, cI, a):
    """--aug copies: A x sqrt(c), I, J x c (v1, unchanged) is geometric similarity with linear factor c^(1/4); the consistent
    elastic moduli are W x c^(3/4) (the old formula S = I / (0.5 sqrt(12 I / A)) scales by c^(3/4) too)."""
    if getattr(it, "beam_Wy", None) is None: return
    if getattr(a, "aug_w", "similarity") == "off" and getattr(a, "util", "code") == "true":
        raise SystemExit("--aug refused: --aug_w off with true moduli (set --aug 0 or --aug_w similarity)")
    c.beam_Wy = it.beam_Wy * cI ** 0.75; c.beam_Wz = it.beam_Wz * cI ** 0.75


def edit_draw(rng, b, a=None, main_beam=None):
    """Edited beam of a test structure: v1 = rng.integers(n_beams); --edit_pool main = a main beam, drawn as
    main_ids[rng.integers(n_main)] (one call, same RNG consumption). Files without masks fall back to v1."""
    nb = b.beam_index.shape[1] if main_beam is None else len(main_beam)
    mb = main_beam if main_beam is not None else (b.main.numpy()[:nb] if getattr(b, "main", None) is not None else None)
    if getattr(a, "edit_pool", "all") != "main" or mb is None: return int(rng.integers(nb))
    ids = np.flatnonzero(np.asarray(mb) > 0); return int(ids[rng.integers(len(ids))])


EDIT_W = {"sqrt2": 2.0 ** 0.5, "x2": 2.0, "keep": 1.0}


def edit_w(b, be, e, a=None):
    """Edited test beam (I_y, I_z, J x 2, A unchanged): W x sqrt(2) (default; = section sqrt(2) deeper at equal steel area,
    which also is what the old formula S implies) | x 2 | kept."""
    if getattr(b, "beam_Wy", None) is None: return
    f = EDIT_W[getattr(a, "edit_w", "sqrt2") if a is not None else "sqrt2"]
    for k in ("beam_Wy", "beam_Wz"):
        v = getattr(b, k).clone(); v[e] *= f; setattr(be, k, v)


# ------------------------------------------------------------------------------------------------ loss
FY = 355e6


def comp_weights(d, util_true):
    """(Mt + 6 Mb,) utilisation weights per force component in q order [truss N | beam N, T, My_i, My_j, Mz_i, Mz_j]: truss
    1/(fy A_t); beam 1/(fy A), T -> 0 (handled separately), 1/(fy S_y) x 2, 1/(fy S_z) x 2; S = W (true) or the old formula."""
    import torch
    A, Iy, Iz = d.beam_A, d.beam_Iy, d.beam_Iz
    if util_true and getattr(d, "beam_Wy", None) is not None: Sy, Sz = d.beam_Wy, d.beam_Wz
    else: Sy, Sz = Iy / (0.5 * torch.sqrt(12 * Iy / A)), Iz / (0.5 * torch.sqrt(12 * Iz / A))
    wb = torch.stack([1 / (FY * A), torch.zeros_like(A), 1 / (FY * Sy), 1 / (FY * Sy), 1 / (FY * Sz), 1 / (FY * Sz)], 1)
    return torch.cat([1 / (FY * d.member_A), wb.reshape(-1)])


def loss_b(it, d, q, y, s, e, mt, util, a, dev):
    """Loss B with v2 options (only called when --loss_members != all or --loss_weight != v1).
    member weights wm (util order [beams, trusses]): all -> 1; main -> main mask; weighted -> 1 main, --loss_nonmain_w otherwise.
    force term: smooth-L1, elementwise, weighted mean with the member weight of each component.
      v1  : on q / s (load-normalised, as v1)
      util: N, My, Mz components on w q / u_max (w = comp_weights, u_max = max utilisation of the item's FE labels over the
            members with nonzero weight), i.e. each component's error is its contribution to utilisation relative to the item's
            maximum utilisation; torsion (no utilisation weight) stays on T / s as in v1.
    utilisation term: util(|e|) as v1, weighted mean with wm."""
    import torch
    mb = it.beam_index.shape[1]
    wm = None
    if a.loss_members != "all" and getattr(d, "main", None) is not None:
        wm = d.main if a.loss_members == "main" else d.main + a.loss_nonmain_w * (1 - d.main)
    wq = None if wm is None else torch.cat([wm[mb:], wm[:mb].repeat_interleave(6)])
    if a.loss_weight == "v1":
        z1, z2 = q / s, y / s
    else:
        if not hasattr(it, "_uFmax"):
            uF = util(d, it.tN.to(dev), it.qb.to(dev))
            it._uFmax = (uF * wm if wm is not None else uF).max().clamp(min=1e-12)
        sc = comp_weights(d, a.util == "true").to(q.dtype) / it._uFmax
        tmask = torch.zeros_like(sc, dtype=torch.bool); tmask[mt + 1::6] = True
        sc = torch.where(tmask, 1.0 / s, sc)
        z1, z2 = q * sc, y * sc
    l = torch.nn.functional.smooth_l1_loss(z1, z2, reduction="none")
    ft = l.mean() if wq is None else (wq * l).sum() / wq.sum()
    u = util(d, e[:mt], e[mt:].reshape(-1, 6))
    ut = u.mean() if wm is None else (wm * u).sum() / wm.sum()
    return ft + ut


# ------------------------------------------------------------------------------------------------ dev-set cases
def zero_restrained(fz, bc):
    fz = np.asarray(fz, dtype=np.float64).copy(); fz[np.asarray(bc)[:, 2] > 0.5] = 0.0; return fz


def dev_cases(dk, P_ref, fam, gi, het, pr, dead=None, groups=("main",), mirror=None, hl93=None, bc=None, main_seed=None, salt=0):
    """Returns (Fz list, kinds list, params list). 'main' with pr = P_RANGE[fam] and dead=None == build_multiload_L.cases with
    seed eaai_loads_L.main_seed(gi, fam, het) (v1 dev rule; main_seed overrides it, e.g. the salted final-set rule).
    'challenge' / 'unseen' = eaai_loads_L.challenge20 / unseen30 (case_seed(gi, fam, het, ..., salt)) with range pr."""
    rs = np.random.default_rng(EL.main_seed(gi, fam, het) if main_seed is None else main_seed)
    out = dk.sweep_patch(P_ref, 0.2, 20) + dk.sweep_axles(P_ref, 20)
    for k in RAND_KINDS:
        if k == "deadlive" and dead is not None:
            fz, m = dk.draw("patch", rs, pr); out.append((dead + fz, dict(kind="deadlive", dead="real", live=m, mcorr="dead")))
        else:
            out.append(dk.draw(k, rs, pr))
    Fz = [o[0] for o in out]; kinds = [o[1]["kind"] if o[1]["kind"] not in RAND_KINDS else "rand_" + o[1]["kind"] for o in out]
    params = [o[1] for o in out]
    if dead is not None and "dead" in groups:
        Fz.append(dead.copy()); kinds.append("dead"); params.append(dict(kind="dead", mcorr="dead"))
    if dead is not None and "dlsw" in groups:
        for fz, k, p in list(zip(Fz[:40], kinds[:40], params[:40])):
            Fz.append(dead + fz); kinds.append("dl_" + k); params.append(dict(p, kind="dl_" + k, mcorr="dead"))
    if "d13" in groups and mirror is not None and mirror.valid:
        import diag13_common_L as D13
        F_tot = 0.4 * len(mirror.ld) * P_ref; rows, A = D13.load_set(mirror, F_tot)
        for r, av in zip(rows, A):
            if r["comp"] != "alpha" or not any(abs(r["alpha"] - x) < 1e-12 for x in D13_ALPHAS): continue
            fz = np.zeros(dk.n); fz[mirror.ld] = -av; kd = f"d13_{r['cov']}_a{int(round(100 * r['alpha'])):03d}"
            Fz.append(fz); kinds.append(kd); params.append(dict(kind=kd, layout=r["layout"], side=r["side"], alpha=float(r["alpha"]), F_tot=F_tot))
    if "challenge" in groups:
        F_, R_ = challenge20(dk, pr, EL.case_seed(gi, fam, het, "challenge", salt))
        Fz += F_; kinds += [r["kind"] for r in R_]; params += R_
    if "unseen" in groups:
        F_, R_ = unseen30(dk, pr, EL.case_seed(gi, fam, het, "unseen", salt))
        Fz += F_; kinds += [r["kind"] for r in R_]; params += R_
    if "hl93" in groups and hl93:
        for j, c in enumerate(hl93):
            meta = {k: v for k, v in c.items() if not k.startswith("fz")}
            for lev in ("service", "strength"):
                fz = c["fz_" + lev]; fz = zero_restrained(fz, bc) if bc is not None else np.asarray(fz, np.float64)
                Fz.append(fz); kinds.append("hl93_" + lev); params.append(dict(meta, kind="hl93_" + lev, rank=j, mcorr=lev))
    return Fz, kinds, params


def challenge20(dk, pr, seed):
    """eaai_loads_L.challenge20 with the magnitude range pr (design-tied for ds2); identical for pr = P_RANGE[fam]."""
    rs = np.random.default_rng(seed); Fz, R = [], []
    for i in range(10):
        fz, m = EL.draw_oneside(dk, rs, pr, side="L" if i % 2 == 0 else "R"); Fz.append(fz); R.append(dict(m, kind="ch_oneside"))
    for i in range(10):
        fz, m = EL.draw_offset(dk, rs, pr, mirror=bool(i % 2)); Fz.append(fz); R.append(dict(m, kind="ch_offset"))
    return Fz, R


def unseen30(dk, pr, seed):
    """eaai_loads_L.unseen30 with the magnitude range pr; identical for pr = P_RANGE[fam]."""
    g = EL._Geo(dk); ld, nl = g.ld, len(g.ld); base = list(seed); Fz, R = [], []

    def emit(kind, A, q, extra):
        for a, qq, ex in zip(A, q, extra):
            fz = np.zeros(dk.n); fz[ld] = -qq * a / a.max(); k = kind
            if kind == "unseen_alt" and EL.is_offset_form(dk, fz): k = "unseen_alt_offsetlike"
            Fz.append(fz); R.append(dict(ex, kind=k, q=float(qq)))
    rs = np.random.default_rng(base + [0]); A = rs.uniform(0, 1, (10, nl)) + 1e-12
    emit("unseen_iid", A, rs.uniform(*pr, 10), [dict(form="iid_pos")] * 10)
    rs = np.random.default_rng(base + [1]); m = rs.integers(1, 4, 10); c = rs.uniform(0.7, 1.3, (10, g.nlines))[:, g.line]
    A = c * (1.0 + np.sin(m[:, None] * np.pi * g.xi[None])); emit("unseen_sin", A, rs.uniform(*pr, 10), [dict(form="sin_pos", m=int(mm)) for mm in m])
    rs = np.random.default_rng(base + [2]); idx = rs.integers(0, len(g.pats), 10); A = g.pats[idx] * rs.uniform(0.75, 1.25, (10, nl))
    emit("unseen_alt", A, rs.uniform(*pr, 10), [dict(form="alt", pattern=g.names[i]) for i in idx])
    return Fz, R


def mcorr_fac(p):
    return MCF[p.get("mcorr", "none") if isinstance(p, dict) else "none"]


# ------------------------------------------------------------------------------------------------ self-check (unit check C)
def selfcheck(root, n_struct=30, n_draw=400, out=None):
    """Empirical kind frequencies of every sampler vs DOCUMENTED_PROBS; bit-identity of the dead=None paths with the v1 / ds2
    functions; checks that every vector is downward and zero on uz-restrained nodes."""
    import glob, types
    rep = {}; Y2R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    files = []
    for fam in FAMS:
        files += [(fam, f) for f in sorted(glob.glob(f"{root}/sprint_x_{fam}_het/truss_train/*.npz"))[:n_struct]]
    # 1. identity of the dead=None paths
    nbad = ncase = 0
    for fi, (fam, f) in enumerate(files):
        z = np.load(f); dk = LC.Deck(z["pos"].astype(np.float64), z["bc_mask_dof"].astype(np.float64))
        pr = DL.prange(z) if "ds2_P_des" in z.files else LC.P_RANGE[fam]
        for samp in ("R0", "R1", "R2"):
            r1, r2 = np.random.default_rng([fi, 11]), np.random.default_rng([fi, 11])
            for _ in range(20):
                a_, ma = sample_train(dk, r1, pr, samp)
                if samp == "R2":
                    zz = {"ds2_P_des": np.float32(pr[0] / DL.F_LO)} if "ds2_P_des" in z.files else None
                    b_, mb = (DL.sample_train(dk, r2, z, "R1", 0.15) if zz is not None else
                              (DL.draw_lines(dk, r2, pr) if r2.random() < 0.15 else EL.sample_train(dk, r2, pr, "R1")))
                else:
                    b_, mb = EL.sample_train(dk, r2, pr, samp)
                ncase += 1
                same = (a_ is None and b_ is None) or (a_ is not None and b_ is not None and a_.tobytes() == b_.tobytes())
                nbad += int(not same or json.dumps(ma, default=str) != json.dumps(mb, default=str))
            nbad += int(r1.bit_generator.state != r2.bit_generator.state)
    rep["dead_none_identity"] = dict(cases=ncase, mismatches=nbad)
    # 2. empirical kind frequencies
    emp = {}
    for samp in ("R0", "R1", "R2"):
        for dead_on in (False, True):
            cnt = {}; n = 0; viol = 0
            for fi, (fam, f) in enumerate(files):
                z = np.load(f); dk = LC.Deck(z["pos"].astype(np.float64), z["bc_mask_dof"].astype(np.float64)); bc = z["bc_mask_dof"]
                if dead_on and "ds2_dead_load_vec" not in z.files: continue
                pr = DL.prange(z) if "ds2_P_des" in z.files else LC.P_RANGE[fam]
                dead = zero_restrained(z["ds2_dead_load_vec"][:, 2], bc) if dead_on else None
                rs = np.random.default_rng([fi, 5, int(dead_on), ("R0", "R1", "R2").index(samp)])
                for _ in range(n_draw):
                    fz, m = sample_train(dk, rs, pr, samp, dead); cnt[m["kind"]] = cnt.get(m["kind"], 0) + 1; n += 1
                    if fz is not None: viol += int(fz.max() > 0 or np.abs(fz[bc[:, 2] > 0.5]).max(initial=0) > 0 or fz.min() >= 0)
            if not n: continue
            doc = documented_probs(samp, dead_on)
            e_ = {k: cnt.get(k, 0) / n for k in sorted(set(doc) | set(cnt))}
            se = {k: float(np.sqrt(doc.get(k, 0) * (1 - doc.get(k, 0)) / n)) for k in e_}
            emp[f"{samp}_dead{'real' if dead_on else 'none'}"] = dict(n=n, documented=doc, empirical=e_, max_abs_dev=max(abs(e_[k] - doc.get(k, 0)) for k in e_),
                                                                     max_z=max(abs(e_[k] - doc.get(k, 0)) / max(se[k], 1e-12) for k in e_), violations=viol)
    rep["kind_frequencies"] = emp
    if out:
        os.makedirs(os.path.dirname(out), exist_ok=True); json.dump(rep, open(out, "w"), indent=1)
    return rep


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--selfcheck", action="store_true"); ap.add_argument("--root", required=True)
    ap.add_argument("--n_struct", type=int, default=30); ap.add_argument("--n_draw", type=int, default=400); ap.add_argument("--out", default="")
    A = ap.parse_args()
    if A.selfcheck: print(json.dumps(selfcheck(A.root, A.n_struct, A.n_draw, A.out or None), indent=1))
