"""split15 pre-training checks (CPU; development test structures + training file list geometry; nothing sealed).
DEVELOPMENT SET, EXPLORATORY.
  python code/split15_checks_L.py [--split CKPT] [--twob CKPT] [--n 5] [--out pilot_L/split15/checks.json] [--skip_train]
 (0) parameter counts of L / L-split / L-2branch; init identity (same torch seed): every parameter shared with L equals
     L's initial value; L-split and L-2branch have identical state_dicts at init.
 (1) mirror map: in-model R (split15_models_L.mirror_perm on the collated float32 positions) vs diag13's float64 Mirror
     (diag13_common_L.Mirror) on the loadable nodes of all 600 dev test structures; counts of partnered / centre /
     unpartnered nodes; batched (several graphs collated) == per-graph; R(R(i)) = i; Fy sign reversal under R.
 (2) model checks on n structures per dev test set (state edit; loads = the 50 stored Fz cases + 10 random 3-component
     loads on all nodes with Fx, Fy, Fz ~ N(0,1) x P_ref):
     d_sum   = rel(q(f), q(P_s f) + q(P_a f))
     d_sgrp  = rel(q_[s-group only](f), q(P_s f)),   d_agrp = rel(q_[a-group only](f), q(P_a f))
     sym     : for f_sym = P_s f: max |a-group state| over all rounds and max |a-group read-out| (expect exactly 0 for
               L-split); antisym: f_anti = P_a f -> s-group (expect exactly 0 for L-split)
     batch   : collated batch of all structures of a set vs one-by-one (rel)
     rel(A, B) = max|A - B| / max|B| over the full output vector [truss N | beam basic x 6].
 (3) training structures (all files of eaai_common_L.train_file_list_hash(root, '_het', 1500)): number of graphs whose
     loadable deck nodes are not all mirror-partnered (identity fallback for those nodes), unpartnered node counts,
     and whether stored load_vec has non-zero Fx / Fy anywhere.
"""
import argparse, glob, json, os, sys, time, types
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="eaai_v1/checkpoints_dev/split15_smoke_split/ckpt_LOADLIN_pct100_step225.pt")
ap.add_argument("--twob", default="eaai_v1/checkpoints_dev/split15_smoke_2branch/ckpt_LOADLIN_pct100_step225.pt")
ap.add_argument("--n", type=int, default=5); ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--out", default="pilot_L/split15/checks.json"); ap.add_argument("--skip_train", action="store_true")
ap.add_argument("--root", default="/home/kewei/FEA")
A = ap.parse_args(); sys.argv = [sys.argv[0]]
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import diag13_common_L as M  # noqa: E402
import models_loadlin_L as LL  # noqa: E402
import split15_models_L as SP  # noqa: E402
import eaai_common_L as EC  # noqa: E402
C = M.C; torch = C.torch; C.set_threads(A.threads); Y2R = C.Y2R
R = {}; t0 = time.time()
npar = lambda m: sum(p.numel() for p in m.parameters())
ab = lambda p: p if os.path.isabs(p) else f"{Y2R}/{p}"

# ---------------------------------------------------------------- (0)
torch.manual_seed(0); mL = LL.GNNLoadLin(d=256)
torch.manual_seed(0); mS = SP.GNNLoadLinSplit(d=256, mode="split")
torch.manual_seed(0); m2 = SP.GNNLoadLinSplit(d=256, mode="2branch")
sL, sS, s2 = mL.state_dict(), mS.state_dict(), m2.state_dict()
shared = [k for k in sS if k in sL]
per_mod = lambda m, nm: sum(npar(x) for x in getattr(m, nm))
R["params"] = dict(L=npar(mL), split=npar(mS), twobranch=npar(m2), diff_L_minus_split=npar(mL) - npar(mS),
                   basis_modules_L={nm: per_mod(mL, nm) for nm in ("edge_mix", "self_mix", "gather", "scatter")},
                   basis_modules_split={nm: per_mod(mS, nm) for nm in ("edge_mix", "self_mix", "gather", "scatter")})
R["init_identity"] = dict(shared_with_L=len(shared), n_tensors_split=len(sS),
                          shared_equal_L=all(torch.equal(sS[k], sL[k]) for k in shared),
                          split_eq_2branch=sorted(sS) == sorted(s2) and all(torch.equal(sS[k], s2[k]) for k in sS))
print("(0)", json.dumps(R["params"]), json.dumps(R["init_identity"]), flush=True)


def rel(a, b):
    a = np.asarray(a, dtype=np.float64); b = np.asarray(b, dtype=np.float64); return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-300))


def flat(o):
    return C.flat(o["truss"].double().numpy(), o["beam"].double().numpy())


# ---------------------------------------------------------------- (1) mirror on the 600 dev structures
mm = dict(n=0, diag13_valid=0, agree_loadable=0, involution=0, nodes=0, partnered=0, self_centre=0, self_unpartnered=0,
          loadable=0, loadable_unpartnered=0, batched_equal_per_graph=True)
per_set_items = {}
for ts, gi, G, b, be, ld, H in M.iter_structs():
    mir = M.Mirror(b, ld); B1 = C.collate([be])
    Rm, st = SP.mirror_perm(B1.pos, B1.batch, 1, return_stats=True); Rm = Rm.numpy()
    mm["n"] += 1; mm["diag13_valid"] += int(mir.valid)
    if mir.valid: mm["agree_loadable"] += int(np.array_equal(Rm[ld], ld[mir.perm]))
    mm["involution"] += int(np.array_equal(Rm[Rm], np.arange(len(Rm))))
    for k in ("partnered", "self_centre", "self_unpartnered"): mm[k] += st[k]
    mm["nodes"] += st["n_nodes"]; mm["loadable"] += len(ld)
    unp = (Rm == np.arange(len(Rm))) & ~st["on_centre"].numpy(); mm["loadable_unpartnered"] += int(unp[ld].sum())
    if gi < A.n: per_set_items.setdefault(ts, []).append((G, b, be, ld))
for ts, its in per_set_items.items():
    Bb = C.collate([x[2] for x in its]); Rb = SP.mirror_perm(Bb.pos, Bb.batch).numpy(); off = 0
    for G, b, be, ld in its:
        Rg = SP.mirror_perm(C.collate([be]).pos, torch.zeros(be.pos.shape[0], dtype=torch.long)).numpy()
        mm["batched_equal_per_graph"] &= bool(np.array_equal(Rb[off:off + len(Rg)] - off, Rg)); off += len(Rg)
# Fy sign check on one structure
G, b, be, ld = per_set_items["homog_arch"][0]; B1 = C.collate([be]); Rm = SP.mirror_perm(B1.pos, B1.batch)
F = torch.zeros(1, be.pos.shape[0], 3, dtype=torch.float64); i = int(ld[0]); j = int(Rm[i]); F[0, i] = torch.tensor([1.0, 2.0, 3.0])
RF = SP.apply_R(F, Rm)
mm["Fy_check"] = dict(node=i, partner=j, f_i=F[0, i].tolist(), Rf_at_partner=RF[0, j].tolist(),
                      RRf_equals_f=bool(torch.equal(SP.apply_R(RF, Rm), F)), partner_y=float(be.pos[j, 1]), node_y=float(be.pos[i, 1]))
R["mirror_dev600"] = mm; print("(1)", json.dumps(mm), f"{time.time() - t0:.0f}s", flush=True)


# ---------------------------------------------------------------- (2) model checks
def model_checks(mode, ckpt):
    m = SP.GNNLoadLinSplit(d=256, mode=mode)
    src = "random init (seed 0)"
    if ckpt and os.path.exists(ab(ckpt)):
        m.load_state_dict(torch.load(ab(ckpt), map_location="cpu")); src = ckpt
    else:
        torch.manual_seed(0); m = SP.GNNLoadLinSplit(d=256, mode=mode)
    m.eval(); out = dict(model=src, d_sum=0.0, d_sgrp=0.0, d_agrp=0.0, sym_a_state_max=0.0, sym_a_out_max=0.0, sym_s_out_rel=0.0,
                        anti_s_state_max=0.0, anti_s_out_max=0.0, batch_rel=0.0, n_struct=0, n_loads=0)
    rs = np.random.default_rng(15)
    with torch.no_grad():
        for ts, its in per_set_items.items():
            outs1 = []; Fs = []
            for G, b, be, ld in its:
                n = be.pos.shape[0]; Fz = np.asarray(G["states"]["edit"]["Fz"])
                F = np.zeros((len(Fz) + 10, n, 3)); F[:len(Fz), :, 2] = Fz
                F[len(Fz):] = rs.normal(size=(10, n, 3)) * G["P_ref"]
                F = torch.tensor(F, dtype=torch.float32)
                B1 = C.collate([be]); S = m.structure(B1)
                RF = SP.apply_R(F, S["Rmir"]); Fsym = 0.5 * (F + RF); Fant = 0.5 * (F - RF)
                q = flat(m.loads(S, F)); qs = flat(m.loads(S, Fsym)); qa = flat(m.loads(S, Fant))
                out["d_sum"] = max(out["d_sum"], rel(qs + qa, q))
                out["d_sgrp"] = max(out["d_sgrp"], rel(flat(m.loads(S, F, groups=(0,))), qs))
                out["d_agrp"] = max(out["d_agrp"], rel(flat(m.loads(S, F, groups=(1,))), qa))
                o = m.loads(S, Fsym, return_states=True)
                out["sym_a_state_max"] = max(out["sym_a_state_max"], max(float(st[1].abs().max()) for st in o["states"]))
                out["sym_a_out_max"] = max(out["sym_a_out_max"], float(np.abs(flat(m.loads(S, Fsym, groups=(1,)))).max()))
                out["sym_s_out_rel"] = max(out["sym_s_out_rel"], rel(flat(m.loads(S, Fsym, groups=(0,))), qs))
                o = m.loads(S, Fant, return_states=True)
                out["anti_s_state_max"] = max(out["anti_s_state_max"], max(float(st[0].abs().max()) for st in o["states"]))
                out["anti_s_out_max"] = max(out["anti_s_out_max"], float(np.abs(flat(m.loads(S, Fant, groups=(0,)))).max()))
                outs1.append(q); Fs.append(F); out["n_struct"] += 1; out["n_loads"] += F.shape[0]
            # batched: same loads, all structures of the set collated (pad loads per structure into one case axis)
            Bb = C.collate([x[2] for x in its]); Fb = torch.cat([f[:50] for f in Fs], 1)
            ob = m.forward_multi(Bb, Fb); tb, bb = ob["truss"].double().numpy(), ob["beam"].double().numpy(); ot = obb = 0
            for (G, b, be, ld), q in zip(its, outs1):
                mt, mb = be.member_index.shape[1], be.beam_index.shape[1]
                qb_ = C.flat(tb[:, ot:ot + mt], bb[:, obb:obb + mb]); ot += mt; obb += mb
                out["batch_rel"] = max(out["batch_rel"], rel(qb_, q[:50]))
    return out


R["model_checks"] = {"split": model_checks("split", A.split), "2branch": model_checks("2branch", A.twob)}
print("(2)", json.dumps(R["model_checks"]), f"{time.time() - t0:.0f}s", flush=True)

# ---------------------------------------------------------------- (3) training structures
if not A.skip_train:
    tr = dict(n_files=0, graphs_loadable_all_partnered=0, graphs_with_unpartnered_loadable=0, graphs_with_unpartnered_any_node=0,
              nodes=0, unpartnered_nodes=0, loadable=0, unpartnered_loadable=0, files_Fx_nonzero=0, files_Fy_nonzero=0, examples=[])
    flh, nf = EC.train_file_list_hash(A.root, "_het", 1500); tr["train_file_list_sha256"] = flh
    for fam in ("vierendeel", "arch", "girder"):
        for f in sorted(glob.glob(f"{A.root}/sprint_x_{fam}_het/truss_train/*.npz"))[:1500]:
            b = C.load(f); B1 = C.collate([b]); ld = C.loadable(b)
            Rm, st = SP.mirror_perm(B1.pos, B1.batch, 1, return_stats=True)
            unp = ((Rm == torch.arange(len(Rm))) & ~st["on_centre"]).numpy()
            tr["n_files"] += 1; tr["nodes"] += len(Rm); tr["unpartnered_nodes"] += int(unp.sum())
            tr["loadable"] += len(ld); tr["unpartnered_loadable"] += int(unp[ld].sum())
            if unp[ld].any():
                tr["graphs_with_unpartnered_loadable"] += 1
                if len(tr["examples"]) < 10: tr["examples"].append(dict(file=os.path.basename(f), fam=fam, unpartnered_loadable=int(unp[ld].sum())))
            else:
                tr["graphs_loadable_all_partnered"] += 1
            tr["graphs_with_unpartnered_any_node"] += int(unp.any())
            lv = b.load_vec.numpy(); tr["files_Fx_nonzero"] += int(np.abs(lv[:, 0]).max() > 0); tr["files_Fy_nonzero"] += int(np.abs(lv[:, 1]).max() > 0)
    assert tr["n_files"] == nf
    R["train_structures"] = tr; print("(3)", json.dumps(tr), f"{time.time() - t0:.0f}s", flush=True)
R["seconds"] = time.time() - t0
os.makedirs(os.path.dirname(ab(A.out)), exist_ok=True)
json.dump(R, open(ab(A.out), "w"), indent=1); print("written", A.out)
