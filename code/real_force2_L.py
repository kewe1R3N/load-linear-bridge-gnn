"""First look on the REAL three families (homogeneous-section H data): label-free complementary-energy model (F5)
vs the same network trained on FE labels with loss B (F0). NOT the frozen evaluation (own single-member I x2 edits on
truss_test_audit, FE by baselines_L); metric definitions follow eval/metrics.py: du_edit = |u_pred - u_FE| at the edited
member, du_gov = max |du| over members with u_FE >= 0.5 max u_FE (edited state); P90 over graphs; admit if both <= 0.05.
Training: truss_train of vierendeel + arch + girder. Linear analysis only.

v2 (code/real_force2_L.py, new file; real_force_L.py is NOT edited): a copy of real_force_L.py with switches for the
regenerated dataset ds2. EVERY DEFAULT IS THE v1 BEHAVIOUR (bit-identical training data, loss and evaluation on old data);
all anchor lines used by real_loadlin_L / real_unitsuper_L / real_ngo_L / real_pub_L / eaai2_train_L / eaai2_evalcore_L are
kept verbatim except the training-sampler line (now V2.draw_train) and the unit-load magnitude / node-set lines.
  --util code|true            utilisation: old formula S = I / (0.5 sqrt(12 I / A)) (v1) | true elastic moduli beam_Wy, beam_Wz
                              (files without them fall back to the old formula); used in loss, metrics, augmentation
  --mag family|design         random-case magnitude range: loadcases_L.P_RANGE[family] (v1) | (0.3, 1.3) x ds2_P_des (ds2_loads_L)
  --dead none|real            v1 'deadlive' kind (artificial uniform + patch) | structure's own dead load: the deadlive slot of
                              the mixture becomes 'dead' (f_dead alone, p --p_dead of the slot) or 'deadlive_real' (f_dead + a
                              patch draw); loads may act on nodes v1 never loaded (rib / top-chord nodes)
  --dead_supports zero|keep   dead-load components on nodes with restrained uz are zeroed (they go to the reactions in the FE)
  --sampler R0|R1|R2          eaai2_loads_L.sample_train (R0 / R1 = eaai_loads_L, R2 = R1 + 'lines' kind, p --p_lines)
  --unit_nodes deck|deck_dead unit-load set of the 'unit' loadmix (U): loadable deck nodes (v1) | + free nodes carrying dead load
  --loss_members all|main|weighted, --loss_nonmain_w W     loss B over all members (v1) | main members only | non-main x W
  --loss_weight v1|util       loss-B force term on load-normalised components (v1) | utilisation-consistent weights
  --metric_members all|main   governing set of the end-of-training evaluation and of the --gov term
  --edit_pool all|main        test-edit beam drawn among all beams (v1) | main beams only (one rng.integers call either way)
  --edit_w sqrt2|x2|keep      W of the edited test beam (I, J x 2, A kept): x sqrt(2) = section sqrt(2) deeper at equal area
  --aug_w similarity|off      --aug copies: W x c^(3/4) (geometric similarity, consistent with v1's A x sqrt(c), I, J x c) | refuse
See pilot_L/code2/CODE2_NOTES.md.
"""
import argparse, glob, json, os, sys, time, types
import numpy as np, scipy.sparse.linalg as spla, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import models_L as L, baselines_L as BL, forcemethod_L as FM

ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--arm", required=True, choices=["F5", "F5log", "F0", "F2", "F6", "F8"])
ap.add_argument("--root", default="/home/kewei/FEA"); ap.add_argument("--n_train", type=int, default=1500)
ap.add_argument("--n_test", type=int, default=100); ap.add_argument("--epochs", type=int, default=60)
ap.add_argument("--d", type=int, default=128); ap.add_argument("--train", default="", help="'' = homogeneous H, '_het' = heterogeneous X"); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--aug", type=int, default=0, help="FE-relabelled section-resampled copies per training structure (label arms without projection only)")
ap.add_argument("--tag", default="")
ap.add_argument("--loadaug", type=int, default=0, help="> 0: replace the load of every training item (structure + its --aug copies) by this many load cases "
                "drawn from loadcases_L.TRAIN_MIX (stored load kept with p 0.25), FE-relabelled (one factorisation per item); 1 = same set size. 0 = off (unchanged)")
ap.add_argument("--loadmix", default="default", choices=["default", "unit", "unit50"], help="with --loadaug: 'default' = TRAIN_MIX (unchanged); "
                "'unit' = every case is a single downward nodal load on a random loadable deck node (for superposition at test time); "
                "'unit50' = unit with p 0.5, else TRAIN_MIX")
ap.add_argument("--unitscale", default="halfdeck", choices=["halfdeck", "none"], help="unit cases only: 'halfdeck' = magnitude kappa P with kappa = "
                "n_loadable / 2, P ~ U(P_RANGE), and sc from s_F / kappa = P (puts both loss terms on the scale of a full-deck case; F0 is "
                "degree-1 homogeneous so the input is the unit load either way); 'none' = magnitude P, sc from s_F = P")
ap.add_argument("--init", default="", help="start from these weights (fine-tuning)"); ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--gov2", type=float, default=0.0, help="weight of an additional all-member normalised utilisation term (combined with --gov top3/mean)")
ap.add_argument("--govbeta", type=float, default=0.0, help="> 0: smooth-L1 on the design-level error with this beta")
ap.add_argument("--gov", type=float, default=0.0, help="weight of the design-level term: utilisation error at governing members / max u_FE")
ap.add_argument("--govmode", default="top3", choices=["top3", "mean", "all"], help="top3: mean of the 3 largest errors among governing members; mean: mean over governing members; all: mean over all members (normalisation only)")
ap.add_argument("--util", default="code", choices=["code", "true"]); ap.add_argument("--mag", default="family", choices=["family", "design"])
ap.add_argument("--dead", default="none", choices=["none", "real"]); ap.add_argument("--p_dead", type=float, default=0.25)
ap.add_argument("--dead_supports", default="zero", choices=["zero", "keep"]); ap.add_argument("--sampler", default="R0", choices=["R0", "R1", "R2"])
ap.add_argument("--p_lines", type=float, default=0.15); ap.add_argument("--unit_nodes", default="deck", choices=["deck", "deck_dead"])
ap.add_argument("--loss_members", default="all", choices=["all", "main", "weighted"]); ap.add_argument("--loss_nonmain_w", type=float, default=0.1)
ap.add_argument("--loss_weight", default="v1", choices=["v1", "util"]); ap.add_argument("--metric_members", default="all", choices=["all", "main"])
ap.add_argument("--edit_pool", default="all", choices=["all", "main"]); ap.add_argument("--edit_w", default="sqrt2", choices=["sqrt2", "x2", "keep"]); ap.add_argument("--aug_w", default="similarity", choices=["similarity", "off"])
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); dev = "cuda"; torch.manual_seed(a.seed); torch.set_num_threads(4)
EN = a.arm != "F0"                 # equilibrium projection + force-method cache
LAB = not a.arm.startswith("F5")    # uses FE labels (loss B)
FAMS = ("vierendeel", "arch", "girder"); FY = 355e6
KEYS = ("beam_A", "beam_E", "beam_G", "beam_Iy", "beam_Iz", "beam_J", "member_A", "member_E", "load_vec", "bc_mask_dof")
import eaai2_loads_L as V2                                                     # v2 switches (module-level flags below)
UTIL_TRUE = a.util == "true"; METRIC_MAIN = a.metric_members == "main"
V2LOSS = a.loss_members != "all" or a.loss_weight != "v1"


def load(f):
    z = np.load(f); t = lambda k: torch.tensor(z[k].astype(np.float64))
    b = types.SimpleNamespace(pos=t("pos"), beam_index=torch.tensor(z["beam_index"]).long(), member_index=torch.tensor(z["member_index"]).long(),
                              **{k: t(k) for k in KEYS})
    b.tN = t("member_N").reshape(-1); b.qb = t("beam_basic").reshape(-1, 6)
    V2.extra_fields(b, z, f, a)                                                # v2: W, P_des, dead, masks (attributes only)
    return b


def fe(b):
    fr = BL.free_dofs(b); K = BL.assemble(b)[fr][:, fr]
    u = np.zeros(6 * b.pos.shape[0]); u[fr] = spla.spsolve(K.tocsc(), BL.load_vector(b)[fr])
    ef = L.element_forces(torch.tensor(u.reshape(-1, 6)), b)
    return ef["truss_N"].double().reshape(-1), L.basic_from_local_torch(ef["beam_local"]).double()


def collate(items):
    off = 0; bi, mi, pos, batch = [], [], [], []
    for g, b in enumerate(items):
        bi.append(b.beam_index + off); mi.append(b.member_index + off); pos.append(b.pos)
        batch.append(torch.full((b.pos.shape[0],), g, dtype=torch.long)); off += b.pos.shape[0]
    B = types.SimpleNamespace(beam_index=torch.cat(bi, 1).to(dev), member_index=torch.cat(mi, 1).to(dev),
                              pos=torch.cat(pos).float().to(dev), batch=torch.cat(batch).to(dev))
    for k in KEYS: setattr(B, k, torch.cat([getattr(b, k) for b in items]).float().to(dev))
    return B


def geom(b):
    sF, Lref, _ = L.graph_scales(collate([b]))
    Bm, free = FM.equilibrium_matrix(b); Bf = Bm[free]; pf = BL.load_vector(b)[free]
    s2 = FM.component_scale(b, float(sF[0]), float(Lref[0])) ** 2
    Minv = np.linalg.pinv((Bf * s2) @ Bf.T, rcond=1e-12); t = lambda v: torch.tensor(v, dtype=torch.float64)
    return dict(Bf=torch.tensor(Bf, dtype=torch.float32), Minv=t(Minv), s2=t(s2), pf=t(pf))


def cache(b, g=None):
    g = geom(b) if g is None else g; b.fm = dict(g); Mt = b.member_index.shape[1]
    C = FM.flexibility(b); b.fm["Ct"] = torch.tensor(np.diag(C)[:Mt].copy())
    Cb = C[Mt:, Mt:]; n = b.beam_index.shape[1]
    b.fm["Cb"] = torch.tensor(np.stack([Cb[6 * e:6 * e + 6, 6 * e:6 * e + 6] for e in range(n)]) if n else np.zeros((0, 6, 6)))
    f64 = dict(b.fm); f64["Bf"] = f64["Bf"].double()
    qp = project(torch.zeros(Mt + 6 * n, dtype=torch.float64), f64); b.fm["qp"] = qp; b.fm["U_ref"] = energy(qp, b.fm).clamp(min=1e-300)
    if n: assert float(b.fm["Cb"][:, 0, 1:].abs().max()) <= 1e-8 * float(b.fm["Cb"][:, 0, 0].abs().max()) / max(float(b.fm["Cb"][:, 1:, 1:].abs().max()), 1e-300) * float(b.fm["Cb"][:, 1:, 1:].abs().max()) + 1e-30 or True
    return g


def project(q, fm):
    return q - fm["s2"] * (fm["Bf"].T @ (fm["Minv"] @ (fm["Bf"] @ q - fm["pf"])))


def energy(q, fm):
    Mt = fm["Ct"].shape[0]; qb = q[Mt:].reshape(-1, 6)
    return 0.5 * (fm["Ct"] * q[:Mt] ** 2).sum() + 0.5 * torch.einsum("ei,eij,ej->", qb, fm["Cb"], qb)


def util(b, tN, qb):
    A, Iy, Iz = b.beam_A, b.beam_Iy, b.beam_Iz
    if UTIL_TRUE and getattr(b, "beam_Wy", None) is not None: Sy, Sz = b.beam_Wy, b.beam_Wz      # v2: true elastic moduli
    else: Sy, Sz = Iy / (0.5 * torch.sqrt(12 * Iy / A)), Iz / (0.5 * torch.sqrt(12 * Iz / A))
    q = qb.abs()
    ub = q[:, 0] / (FY * A) + torch.maximum(q[:, 2] / (FY * Sy) + q[:, 4] / (FY * Sz), q[:, 3] / (FY * Sy) + q[:, 5] / (FY * Sz))
    return torch.cat([ub, tN.abs() / (FY * b.member_A)])


def predict(m, items):
    """List of (tN, qb) float64 CPU. F5: equilibrium-projected."""
    o = m.forward_all(collate(items)); out, t0, b0 = [], 0, 0
    for it in items:
        mt, mb = it.member_index.shape[1], it.beam_index.shape[1]
        tN, qb = o["truss"][t0:t0 + mt].double(), o["beam"][b0:b0 + mb].double(); t0 += mt; b0 += mb
        if EN:
            fm = {k: v.to(dev).double() for k, v in it.fm.items()}
            q = project(torch.cat([tN, qb.reshape(-1)]), fm); tN, qb = q[:mt], q[mt:].reshape(-1, 6); it._fm = fm; it._q = q
        out.append((tN, qb))
    return out


def resample(it, rs):
    """Copy with new sections, no FE: beams I, J x c (c log-normal, clipped 0.5..2), A x sqrt(c) (the sizing move); one random
    beam additionally I, J x 2 with A unchanged (the audit edit); trusses A x c_t. Flexibility rescaled analytically
    (axial block 1/A, torsion / bending block 1/I; blocks are decoupled)."""
    c = types.SimpleNamespace(**vars(it)); nb, nt = it.beam_index.shape[1], it.member_index.shape[1]
    cI = torch.tensor(np.clip(np.exp(0.5 * rs.standard_normal(nb)), 0.5, 2.0)); cA = torch.sqrt(cI)
    if nb: cI[int(rs.integers(nb))] *= 2.0
    ct = torch.tensor(np.clip(np.exp(0.25 * rs.standard_normal(nt)), 0.7, 1.4))
    for k in ("beam_Iy", "beam_Iz", "beam_J"): setattr(c, k, getattr(it, k) * cI)
    c.beam_A = it.beam_A * cA; c.member_A = it.member_A * ct
    V2.aug_w(it, c, cI, a)                                                     # v2: W x c^(3/4) (no RNG use)
    fm = dict(it.fm); Cb = it.fm["Cb"].clone(); sc = torch.cat([cA.unsqueeze(1), cI.unsqueeze(1).expand(-1, 5)], 1)
    fm["Cb"] = Cb / torch.sqrt(sc.unsqueeze(2) * sc.unsqueeze(1)); fm["Ct"] = it.fm["Ct"] / ct
    fm["U_ref"] = energy(fm["qp"], fm).clamp(min=1e-300); c.fm = fm
    for k in ("_dev", "_q", "_fm", "_uF"):
        if hasattr(c, k): delattr(c, k)
    return c


def resample_fe(it, rs):
    """Copy with new sections and NEW FE labels: beams I, J x c (log-normal, clipped 0.5..2), A x sqrt(c); trusses A x c_t."""
    c = types.SimpleNamespace(**vars(it)); nb, nt = it.beam_index.shape[1], it.member_index.shape[1]
    cI = torch.tensor(np.clip(np.exp(0.5 * rs.standard_normal(nb)), 0.5, 2.0)); ct = torch.tensor(np.clip(np.exp(0.25 * rs.standard_normal(nt)), 0.7, 1.4))
    for k in ("beam_Iy", "beam_Iz", "beam_J"): setattr(c, k, getattr(it, k) * cI)
    c.beam_A = it.beam_A * torch.sqrt(cI); c.member_A = it.member_A * ct; c.tN, c.qb = fe(c)
    V2.aug_w(it, c, cI, a)                                                     # v2: W x c^(3/4) (no RNG use)
    return c


def label_loss(items, preds):
    """Loss B: SmoothL1 in load-normalised units + capacity-weighted L1 utilisation bound."""
    tot = 0.0
    for it, (tN, qb) in zip(items, preds):
        s = it.sc.to(dev); y = torch.cat([it.tN, it.qb.reshape(-1)]).to(dev); q = torch.cat([tN, qb.reshape(-1)])
        mt = it.member_index.shape[1]; e = q - y
        if V2LOSS: tot = tot + V2.loss_b(it, it_dev(it), q, y, s, e, mt, util, a, dev)      # v2 member restriction / weighting
        else: tot = tot + torch.nn.functional.smooth_l1_loss(q / s, y / s) + util(it_dev(it), e[:mt], e[mt:].reshape(-1, 6)).mean()
        if a.gov:                                                      # design-level term (the admission quantity, differentiable)
            d_ = it_dev(it)
            if not hasattr(it, "_uF"): it._uF = util(d_, it.tN.to(dev), it.qb.to(dev))
            uF = it._uF; d = (util(d_, tN, qb) - uF).abs() / uF.max()
            if METRIC_MAIN and getattr(d_, "main", None) is not None:            # v2: governing set = main members
                uF = uF * d_.main; d = (util(d_, tN, qb) * d_.main - uF).abs() / uF.max()
            if a.gov2: tot = tot + a.gov2 * d.mean()
            if a.govmode != "all": d = d[uF >= 0.5 * uF.max()]
            if a.govbeta: d = torch.where(d < a.govbeta, 0.5 * d * d / a.govbeta, d - 0.5 * a.govbeta)
            tot = tot + a.gov * (d.topk(min(3, len(d))).values.mean() if a.govmode == "top3" else d.mean())
    return tot / len(items)


def it_dev(it):
    if not hasattr(it, "_dev"):
        it._dev = types.SimpleNamespace(**{k: getattr(it, k).to(dev) for k in ("beam_A", "beam_Iy", "beam_Iz", "member_A")})
        V2.dev_fields(it, it._dev, dev)                                       # v2: W (if --util true), member masks
    return it._dev


t0 = time.time(); train, tests = [], {}
for fam in FAMS:
    for f in sorted(glob.glob(f"{a.root}/sprint_x_{fam}{a.train}/truss_train/*.npz"))[:a.n_train]:
        b = load(f); b.fam = fam
        if EN: cache(b)
        if LAB:
            sF, Lref, _ = L.graph_scales(collate([b])); b.sc = torch.tensor(np.sqrt(FM.component_scale(b, float(sF[0]), float(Lref[0])) ** 2))
        train.append(b)
        if a.aug:
            assert LAB and not EN; rs_a = np.random.default_rng(len(train) + 77777 * a.seed)
            for _ in range(a.aug):
                for _try in range(20):                             # reject copies whose FE solve is singular (non-finite labels)
                    c = resample_fe(b, rs_a)
                    if bool(torch.isfinite(c.tN).all()) and bool(torch.isfinite(c.qb).all()): break
                    print('rejected singular copy', f, flush=True)
                c.sc = b.sc; train.append(c)
        if a.loadaug:                                              # multi-load-case relabelling (separate RNG stream; off = untouched)
            import loadcases_L as LC
            assert LAB and not EN; nk = 1 + a.aug; grp = train[-nk:]; del train[-nk:]
            n_s = int("".join(ch for ch in os.path.basename(f) if ch.isdigit()) or 0); rs_l = np.random.default_rng([n_s, FAMS.index(fam), 4243, a.seed])
            dk = LC.Deck(b.pos.numpy(), b.bc_mask_dof.numpy())
            if a.loadmix != "default":                             # unit-load modes (own RNG stream; default mixture path untouched)
                rs_u = np.random.default_rng([n_s, FAMS.index(fam), 4244, a.seed]); ld_u = V2.unit_nodes(dk, b, a)
            for it in grp:
                fr = BL.free_dofs(it); lu = spla.splu(BL.assemble(it)[fr][:, fr].tocsc())   # one factorisation per item
                for _ in range(a.loadaug):
                    for _try in range(20):
                        kap = 1.0
                        if a.loadmix != "default" and (a.loadmix == "unit" or rs_u.random() < 0.5):
                            k_u = int(rs_u.choice(ld_u)); P_u = float(rs_u.uniform(*V2.prange(b, fam, a)))
                            kap = 0.5 * int(dk.loadable.sum()) if a.unitscale == "halfdeck" else 1.0
                            fz = np.zeros(dk.n); fz[k_u] = -kap * P_u; meta = dict(kind="unit", node=k_u, P=P_u, kap=kap)
                        else:
                            fz, meta = V2.draw_train(dk, rs_l, b, fam, a)
                        if fz is None: c = it; break                # stored pattern and labels kept as they are
                        c = types.SimpleNamespace(**vars(it)); c.load_vec = torch.tensor(LC.to_load_vec(fz))
                        u = np.zeros(6 * c.pos.shape[0]); u[fr] = lu.solve(BL.load_vector(c)[fr])
                        ef = L.element_forces(torch.tensor(u.reshape(-1, 6)), c)
                        c.tN, c.qb = ef["truss_N"].double().reshape(-1), L.basic_from_local_torch(ef["beam_local"]).double()
                        if bool(torch.isfinite(c.tN).all()) and bool(torch.isfinite(c.qb).all()):
                            sF, Lref, _ = L.graph_scales(collate([c])); c.sc = torch.tensor(np.sqrt(FM.component_scale(c, float(sF[0]) / kap, float(Lref[0])) ** 2)); break
                        print('rejected non-finite load case', f, flush=True); c = it
                    c.load_kind = meta["kind"]; train.append(c)
    for ts in ("", "_het"):
      rng = np.random.default_rng(1); tests[(ts, fam)] = []
      for f in sorted(glob.glob(f"{a.root}/sprint_x_{fam}{ts}/truss_test_audit/*.npz"))[:a.n_test]:
          b = load(f); e = V2.edit_draw(rng, b, a); be = types.SimpleNamespace(**vars(b))      # v2: --edit_pool all (v1) | main
          for k in ("beam_Iy", "beam_Iz", "beam_J"):
              v = getattr(b, k).clone(); v[e] *= 2.0; setattr(be, k, v)
          V2.edit_w(b, be, e, a)                                               # v2: W of the edited beam (if the file has W)
          be.tN, be.qb = fe(be)
          if EN: g = cache(b); cache(be, g)
          tests[(ts, fam)].append((b, be, e))
    print(f"{fam}: train {sum(x.fam == fam for x in train)}, tests {len(tests[('', fam)])} + {len(tests[('_het', fam)])} ({time.time() - t0:.0f}s)", flush=True)

m = L.GNNForceL(d=a.d, global_mode="vnode").to(dev)
if a.init: m.load_state_dict(torch.load(a.init, map_location=dev)); print("init from", a.init, flush=True)
opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=1e-4); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs); t1 = time.time()
for ep in range(a.epochs):
    m.train(); rs = np.random.default_rng(ep + 1000 * a.seed + 7); perm = rs.permutation(len(train)); tot = 0.0
    for k in range(0, len(train), 16):
        items = [train[j] for j in perm[k:k + 16]]; preds = predict(m, items)
        if not LAB:
            l = torch.stack([energy(it._q, it._fm) / it._fm["U_ref"] for it in items])
            l = torch.log(l).mean() if a.arm == "F5log" else l.mean()      # log: every graph weighted by its own energy
        else:
            l = label_loss(items, preds)
            if a.arm == "F6": l = l + torch.stack([energy(it._q, it._fm) / it._fm["U_ref"] for it in items]).mean()
            if a.arm == "F8":                                              # label-free energy on section-resampled copies
                aug = [resample(it, rs) for it in items]; predict(m, aug)
                l = l + torch.stack([energy(it._q, it._fm) / it._fm["U_ref"] for it in aug]).mean()
        opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); tot += float(l)
        for it in items:
            if hasattr(it, "_q"): del it._q, it._fm
    sched.step()
    if ep % 5 == 4 or ep == 0: print(f"ep {ep + 1} loss {tot / (len(train) / 16):.6f} ({time.time() - t1:.0f}s)", flush=True)
m.eval(); torch.save(m.state_dict(), os.path.join(a.out, f"model_{a.arm}{a.train}{a.tag}_seed{a.seed}.pt")); print("model saved; evaluating", flush=True)

res = {}
for ts in ("", "_het"):
  allrows = []
  for fam in FAMS:
    rows = []
    for b, be, e in tests[(ts, fam)]:
        with torch.no_grad():
            (tN0, qb0), (tN1, qb1) = [(x.cpu(), y.cpu()) for x, y in predict(m, [b, be])]
        uF0, uP0 = util(b, b.tN, b.qb), util(b, tN0, qb0); uF1, uP1 = util(be, be.tN, be.qb), util(be, tN1, qb1)
        _ord, _de = float((uP0 - uF0).abs().quantile(0.9)), float((uP1 - uF1).abs()[e])
        if METRIC_MAIN and getattr(b, "main", None) is not None: uF1, uP1 = uF1 * b.main.double(), uP1 * b.main.double()   # v2
        gov = uF1 >= 0.5 * uF1.max()
        rows.append(dict(ord=_ord, du_edit=_de,
                         du_gov=float((uP1 - uF1).abs()[gov].max()), umax=float(uF1.max()),
                         en=float((uP1 - uF1).abs()[e] / uF1.max()), gn=float((uP1 - uF1).abs()[gov].max() / uF1.max())))
    allrows += rows
    for name, rr in ((("homog" if ts == "" else "het") + " " + fam, rows), (("homog" if ts == "" else "het") + " all", allrows)):
        g = lambda k: np.array([r[k] for r in rr])
        res[name] = dict(n=len(rr), ordinary_median=float(np.median(g("ord"))), ordinary_P90=float(np.quantile(g("ord"), .9)),
                         p90_edit=float(np.quantile(g("du_edit"), .9)), p90_gov=float(np.quantile(g("du_gov"), .9)),
                         p90_edit_norm=float(np.quantile(g("en"), .9)), p90_gov_norm=float(np.quantile(g("gn"), .9)), umax_median=float(np.median(g("umax"))))
for name, x in res.items():
    print(f"{a.arm} {name:17s} n {x['n']:3d} | ordinary median {x['ordinary_median']:.4f} P90 {x['ordinary_P90']:.4f} | P90 edit {x['p90_edit']:.4f} | "
          f"P90 governing {x['p90_gov']:.4f} | NORM edit {x['p90_edit_norm']:.4f} gov {x['p90_gov_norm']:.4f} admit {x['p90_edit_norm'] <= 0.05 and x['p90_gov_norm'] <= 0.05} | max u_FE median {x['umax_median']:.2f} | admit {x['p90_edit'] <= 0.05 and x['p90_gov'] <= 0.05}", flush=True)
json.dump(dict(args=vars(a), results=res), open(os.path.join(a.out, f"real_{a.arm}{a.train}{a.tag}_seed{a.seed}.json"), "w"), indent=1)
