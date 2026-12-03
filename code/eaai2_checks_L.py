"""EAAI v2 verification checks (new file; development / pilot data only, never sealed splits). Outputs eaai_v2/checks/<name>.json.

  labels     every ds2 pilot file (3 families x homog / het): loader FE (real_force2_L.fe) vs stored labels member_N / beam_basic;
             dead labels: FE of the (uz-restrained-zeroed) dead vector vs ds2_dead_member_N / ds2_dead_beam_basic; stored-case
             utilisation real_force2_L.util (--util true) vs ds2_util_true and (--util code) vs ds2_util_code; main / transverse
             mask counts; dead load on rib / top-chord nodes (outside the v1 loadable set).
  linearity  untrained networks (seeded) of every linear model (L, G, U/J via superposition, abl local / global, matched and
             unmatched) and, as a contrast, N, F, S: relative additivity / homogeneity error on ds2 pilot structures with loads that
             include rib-node dead load: ||f(a x + b y) - a f(x) - b f(y)|| / ||f(a x + b y)||.
  mask       main-member masking in metrics: synthetic and real cases; eaai2_evalcore_L.gn (validator) vs eaai2_metrics_L.Pred2
             zeroing vs a direct implementation; v1 identity with mask None / all ones.
  sampler    eaai2_loads_L.selfcheck on the ds2 pilot root and on /home/kewei/FEA (kind frequencies vs documented, dead=None
             identity with eaai_loads_L / ds2_loads_L, sign / support checks).
  python code/eaai2_checks_L.py labels|linearity|mask|sampler [--n N]
"""
import argparse, glob, json, os, sys, time, types
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); Y2R = os.path.dirname(HERE); sys.path.insert(0, HERE)
import eaai2_common_L as EC  # noqa: E402

PILOT = f"{Y2R}/pilot_L/ds2/data/compat_root_zone"
OUT = f"{EC.EAAI2}/checks"
SETS = [(fam, ts) for fam in ("vierendeel", "arch", "girder") for ts in ("", "_het")]


ROOT, SPLITS, STRIDE = PILOT, ("truss_train",), 1


def files(n=None):
    return [(fam, ts, f) for fam, ts in SETS for sp in SPLITS for f in sorted(glob.glob(f"{ROOT}/sprint_x_{fam}{ts}/{sp}/*.npz"))[::STRIDE][:n]]


def check_labels(n=None):
    import eaai2_evalcore_L as C
    C.init("true"); torch = C.torch; RF = C.RF
    rows = {}
    for fam, ts, f in files(n):
        z = np.load(f); b = C.load_npz(f); tN, qb = C.fe(b)
        sc = float(max(b.qb.abs().max(), b.tN.abs().max() if b.tN.numel() else 0))
        r = dict(label=float(max((qb - b.qb).abs().max(), (tN - b.tN).abs().max() if tN.numel() else 0) / sc))
        d = types.SimpleNamespace(**vars(b)); X = np.zeros((b.pos.shape[0], 3)); X[:, 2] = b.dead; d.load_vec = torch.tensor(X)
        tD, qD = C.fe(d); qs = z["ds2_dead_beam_basic"].astype(np.float64); ts_ = z["ds2_dead_member_N"].astype(np.float64)
        scd = max(np.abs(qs).max(), np.abs(ts_).max() if ts_.size else 0)
        r["dead_label"] = float(max(np.abs(qD.numpy() - qs).max(), np.abs(tD.numpy() - ts_).max() if ts_.size else 0) / scd)
        ut = C.util(b, b.tN, b.qb).numpy(); r["util_true_vs_stored"] = float(np.abs(ut - z["ds2_util_true"]).max() / z["ds2_util_true"].max())
        RF["UTIL_TRUE"] = False; uc = C.util(b, b.tN, b.qb).numpy(); RF["UTIL_TRUE"] = True
        r["util_code_vs_stored"] = float(np.abs(uc - z["ds2_util_code"]).max() / z["ds2_util_code"].max())
        r["ucode_over_utrue_max"] = float(uc.max() / ut.max())
        import loadcases_L as LC
        dk = LC.Deck(b.pos.numpy(), b.bc_mask_dof.numpy()); bc = b.bc_mask_dof.numpy()
        r["n_main"], r["n_trans"], r["n_members"] = int(b.main.sum()), int(b.trans.sum()), int(len(b.main))
        r["dead_nodes_outside_loadable"] = int(((np.abs(b.dead) > 0) & ~dk.loadable).sum()); r["n_loadable"] = int(dk.loadable.sum())
        r["dead_on_restrained_raw"] = float(np.abs(z["ds2_dead_load_vec"][:, 2][bc[:, 2] > 0.5]).sum() / np.abs(z["ds2_dead_load_vec"][:, 2]).sum())
        rows.setdefault(f"{fam}{ts}", []).append(r)
    rep = {k: {m: dict(max=float(np.max([x[m] for x in v])), median=float(np.median([x[m] for x in v]))) for m in v[0]} | dict(n=len(v)) for k, v in rows.items()}
    return rep


def _items(C, n_per=4):
    """ds2 pilot structures (homog + het) with load pairs x, y that include rib-node dead load."""
    import eaai2_loads_L as V2, loadcases_L as LC, ds2_loads_L as DL
    out = []
    for fam, ts, f in files(n_per):
        b = C.load_npz(f); dk = LC.Deck(b.pos.numpy(), b.bc_mask_dof.numpy()); rs = np.random.default_rng(len(out))
        z = np.load(f); pr = DL.prange(z)
        x = b.dead + dk.draw("patch", rs, pr)[0]; y = V2.sample_train(dk, rs, pr, "R2", b.dead)[0]
        y = y if y is not None else b.load_vec.numpy()[:, 2]
        out.append((fam + ts, b, x, y))
    return out


def check_linearity(n_per=4):
    import torch
    import eaai2_evalcore_L as C
    C.init("true"); torch.manual_seed(0)
    import abl14_models_L as AB, abl14m_models_L as ABM, eaai2_loads_L as V2
    nets = {k: EC.build_model(k) for k in ("L", "N", "F", "G", "S")}
    for a in ("local", "global"):
        nets[f"abl_{a}_matched"] = ABM.GNNLoadLinAblM(d=256, ablate=a); nets[f"abl_{a}_unmatched"] = AB.GNNLoadLinAbl(d=256, ablate=a)
    items = _items(C, n_per); rep = {}
    S = nets["S"]                                       # StructGNN max-abs normalisers (fit on a few items so the scale is sane)
    S.fit_norm([C.collate([it[1] for it in items])]); S.fit_norm_targets([it[1] for it in items])
    for name, m in list(nets.items()) + [("U/J (F0 superposed)", nets["F"])]:
        m.eval(); route = "super" if name.startswith("U/J") else "direct"
        P = C.Predictor.__new__(C.Predictor); P.m = m; P.route = route; P.device = "cpu"
        add, hom = [], []
        for _, b, x, y in items:
            ld = V2.eval_unit_nodes(b, C.deck(b), np.vstack([x, y])) if route == "super" else None
            F = np.vstack([x, y, 0.7 * x + 1.9 * y, 2.5 * x])
            tN, qb = P.predict(b, F, ld); q = torch.cat([tN, qb.reshape(len(F), -1)], 1)
            add.append(float((q[2] - 0.7 * q[0] - 1.9 * q[1]).norm() / q[2].norm())); hom.append(float((q[3] - 2.5 * q[0]).norm() / q[3].norm()))
        rep[name] = dict(additivity_max=max(add), additivity_median=float(np.median(add)), homogeneity_max=max(hom), n=len(add),
                         n_params=int(sum(p.numel() for p in m.parameters())), route=route)
        print(name, rep[name], flush=True)
    rep["n_nodes_loaded_outside_loadable"] = [int(((np.abs(x) > 0) & ~C.deck(b).loadable).sum()) for _, b, x, y in items]
    return rep


def check_mask():
    import torch
    import eaai2_evalcore_L as C
    import eaai2_metrics_L as M2, eaai_metrics_L as M
    C.init("true"); rep = {}
    # synthetic: largest error on a non-main member
    uF = torch.tensor([1.0, 0.8, 0.2, 2.0, 0.6], dtype=torch.float64); uP = torch.tensor([1.05, 0.7, 0.2, 1.0, 0.6], dtype=torch.float64)
    mk = torch.tensor([1, 1, 1, 0, 1], dtype=torch.float64)
    direct = max(abs(0.05), abs(0.1)) / 1.0                               # governing main members: uF >= 0.5 -> ids 0, 1, 4
    rep["synthetic"] = dict(gn_all=C.gn(uP, uF), gn_main=C.gn(uP, uF, mk), expected_main=direct, expected_all=1.0 / 2.0,
                            ok=abs(C.gn(uP, uF, mk) - direct) < 1e-15 and abs(C.gn(uP, uF) - 0.5) < 1e-15,
                            v1_identity=C.gn(uP, uF) == C.gn(uP, uF, torch.ones(5, dtype=torch.float64)) == M.gn(uP.numpy(), uF.numpy()))
    # metrics masking on a real prediction file vs a direct main-member computation
    pf = sorted(glob.glob(f"{EC.EAAI2}/checks/pred_*.npz"))
    if pf:
        P = M2.Pred2(pf[0], "main"); Pa = M2.Pred2(pf[0], "all"); worst = 0.0; n = 0; diff_seen = 0
        for i in range(min(P.nb, 200)):
            B, Ba = P.block(i), Pa.block(i); r, _ = P.roles(i); mn = r == 1
            for j in range(len(B["kinds"])):
                ufm, upm = Ba["uF"][j][mn], Ba["uP"][j][mn]; Mm = ufm.max(); g = ufm >= 0.5 * Mm
                d = float(np.abs(upm - ufm)[g].max() / Mm); worst = max(worst, abs(d - M.gn(B["uP"][j], B["uF"][j]))); n += 1
                diff_seen += int(abs(M.gn(Ba["uP"][j], Ba["uF"][j]) - d) > 1e-12)
        rep["pred_file"] = dict(file=pf[0], cases=n, max_abs_diff_masked_vs_direct=worst, cases_where_all_differs_from_main=diff_seen)
    return rep


def check_sampler(n_struct=30, n_draw=400):
    import eaai2_loads_L as V2
    return dict(ds2_pilot=V2.selfcheck(PILOT, n_struct, n_draw), old_root=V2.selfcheck(EC.V1_ROOT, n_struct, n_draw))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("what", choices=["labels", "linearity", "mask", "sampler"]); ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--root", default=PILOT); ap.add_argument("--splits", default="truss_train"); ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--tag", default="")
    A = ap.parse_args(); t0 = time.time(); os.makedirs(OUT, exist_ok=True)
    ROOT, SPLITS, STRIDE = A.root, tuple(A.splits.split(",")), A.stride
    for sp in SPLITS: assert sp in ("truss_train", "truss_test_audit"), "train / development splits only"
    fn = dict(labels=lambda: check_labels(A.n), linearity=lambda: check_linearity(A.n or 4), mask=check_mask,
              sampler=lambda: check_sampler(A.n or 30))[A.what]
    rep = fn(); rep["wall_s"] = time.time() - t0; rep["time"] = EC.now()
    rep["root"], rep["splits"], rep["stride"] = ROOT, SPLITS, STRIDE
    json.dump(rep, open(f"{OUT}/{A.what}{A.tag}.json", "w"), indent=1, default=float); print(json.dumps(rep, indent=1, default=float)[:6000])
