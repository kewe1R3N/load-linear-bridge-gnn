"""op16 step 1 (DEVELOPMENT SET, EXPLORATORY, seed 0, 120 structures, inference only, CPU): operator-level data.

For 20 structures per dev test group (homog/het x vierendeel/arch/girder; pilot_L/multiload/test_*.pkl = truss_test_audit[:100],
edit state as diag13: one random beam with I, J x 2), fixed choice numpy default_rng(16):
  H      exact FE unit-response operator, pilot_L/diag10/feH_edit.pkl (diag10_common_L.fe_unit: SuperLU float64, -1 N at each
         loadable node, rows = loadable nodes, columns q = [truss N | beam basic x 6]); q(a) = a @ H, a >= 0 downward [N].
  Hhat   model unit responses, same convention. L_R0 / U / Jft seed 0: reused from pilot_L/diag13/H/{L0,U0,Jft0}.pkl (float32,
         produced by eaai_evalcore_L.Predictor.unit_responses on the validation-selected checkpoint; ckpt checked). L_R1 seed 0:
         computed here with the same Predictor on eaai_v1/checkpoints/L_R1_e75_lr0.0003_s0 (selected checkpoint, sha checked).
  checks linearity (L_R0, L_R1: direct forward of combined loads vs a @ Hhat; additivity f+g, scaling 2.7 f) on the first structure
         of every group; FE: a @ H vs stored dev labels (51 cases incl. stored pattern) and vs a direct FE solve (real_force_L.fe)
         for every 5th selected structure.
  C      second moments of the training loads on that structure's deck: sampler R0 (eaai_loads_L.sample_train(..,'R0') =
         Deck.draw_mix), R1 (sample_train(..,'R1')), NDRAW draws each, stream default_rng([16, set, fam, gi, sampler]);
         'orig' draws (None) use the structure's own stored pattern. Two versions: 'norm' = E[(a/s_F)(a/s_F)^T] with s_F = largest
         nodal load magnitude of the case (what the SmoothL1 term of loss B sees: target / prediction divided by component_scale
         (s_F, L_ref)); 'raw' = E[a a^T] in N^2. Unit scheme: a = kappa P e_k, k uniform over loadable nodes, sc = P -> C_norm =
         kappa^2 / n I (isotropic).
  family loads: diag13_common_L.load_set rows (alpha rows) for item 6, with direct L forward predictions.
Output: pilot_L/op16/ops.pkl, pilot_L/op16/build.json.
"""
import json, os, pickle, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import diag13_common_L as M
import eaai_evalcore_L as E
import eaai_loads_L as EL
import gen_het as GH
C = M.C
Y2R = M.Y2R; OUT = f"{Y2R}/pilot_L/op16"; os.makedirs(OUT, exist_ok=True)
NPER, SEL_SEED, NDRAW = 20, 16, 4000
E.torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))


def select():
    rs = np.random.default_rng(SEL_SEED)
    return {ts: sorted(int(i) for i in rs.choice(100, NPER, replace=False)) for ts in M.TESTSETS}


def sampler_C(dk, ld, stored_a, fam, kind, seed):
    rs = np.random.default_rng(seed); n = len(ld); Cn = np.zeros((n, n)); Cr = np.zeros((n, n)); kinds = {}
    for _ in range(NDRAW):
        fz, meta = EL.sample_train(dk, rs, EL.P_RANGE[fam], kind)
        if fz is None:
            a = stored_a
        else:
            off = np.delete(fz, ld); assert np.abs(off).max(initial=0) == 0 and fz.max() <= 0, meta
            a = -fz[ld]
        sF = np.abs(a).max(); an = a / sF
        Cn += np.outer(an, an); Cr += np.outer(a, a); kinds[meta["kind"]] = kinds.get(meta["kind"], 0) + 1
    return Cn / NDRAW, Cr / NDRAW, kinds


def main():
    sel = select(); cache = M.fe_cache()
    pre = {}
    for tag in ("L0", "U0", "Jft0"):
        d = pickle.load(open(f"{M.OUT}/H/{tag}.pkl", "rb")); pre[tag] = d
    ck = {"L0": "hist_L_R0_e75_s0", "U0": "hist_U_unit_e75_s0", "Jft0": "Jft_R0_e36_lr0.0001_s0"}
    prov = {}
    for tag, run in ck.items():
        v = json.load(open(f"{Y2R}/eaai_v1/checkpoints/{run}/validation.json"))["selected"]
        assert os.path.abspath(pre[tag]["ckpt"]) == os.path.abspath(v["ckpt"]), (tag, pre[tag]["ckpt"], v["ckpt"])
        prov[tag] = dict(run=run, ckpt=v["ckpt"], sha256=v["sha256"], pct=v["pct"], source=f"pilot_L/diag13/H/{tag}.pkl")
    v = json.load(open(f"{Y2R}/eaai_v1/checkpoints/L_R1_e75_lr0.0003_s0/validation.json"))["selected"]
    ckR1 = v["ckpt"] if os.path.isabs(v["ckpt"]) else f"{Y2R}/{v['ckpt']}"; assert E.sha256_file(ckR1) == v["sha256"]
    prov["L_R1"] = dict(run="L_R1_e75_lr0.0003_s0", ckpt=ckR1, sha256=v["sha256"], pct=v["pct"], source="computed here")
    vR0 = json.load(open(f"{Y2R}/eaai_v1/checkpoints/hist_L_R0_e75_s0/validation.json"))["selected"]
    PR0 = E.Predictor("L", vR0["ckpt"], route="super"); PR1 = E.Predictor("L", ckR1, route="super")

    recs = []; lin = []; fechk = []; t0 = time.time(); k = 0
    for ts in M.TESTSETS:
        D = M.multiload(ts); st_, fam = ts.split("_")
        for j, gi in enumerate(sel[ts]):
            G = D["graphs"][gi]; c = cache[ts][gi]; assert G["file"] == c["file"] and G["e"] == c["e"]
            b = C.load(G["file"]); be = C.edited(b, G["e"]); ld = C.loadable(b); assert np.array_equal(ld, c["ld"])
            H = c["H"]; n = len(ld); Mt = be.member_index.shape[1]
            mir = M.Mirror(b, ld); assert mir.valid
            tN, qb = PR1.unit_responses(be, ld); HR1 = C.flat(tN.numpy(), qb.numpy())
            Hh = dict(L_R0=pre["L0"]["H"][ts][gi].astype(np.float64), L_R1=HR1,
                      U=pre["U0"]["H"][ts][gi].astype(np.float64), Jft=pre["Jft0"]["H"][ts][gi].astype(np.float64))
            if j == 0:      # check that the stored diag13 L0 Hhat equals a fresh computation, and linearity of L_R0 / L_R1
                tN0, qb0 = PR0.unit_responses(be, ld); H0 = C.flat(tN0.numpy(), qb0.numpy())
                rsl = np.random.default_rng(99); A = rsl.uniform(0, 1, (3, n)) * G["P_ref"]; A[2] = A[0] + A[1]
                row = dict(ts=ts, gi=gi, L_R0_stored_vs_fresh=float(np.abs(H0 - Hh["L_R0"]).max() / np.abs(H0).max()))
                for nm, P_, Hm in (("L_R0", PR0, H0), ("L_R1", PR1, HR1)):
                    Fz = np.zeros((4, be.pos.shape[0])); Fz[:3, ld] = -A; Fz[3, ld] = -2.7 * A[0]
                    t_, q_ = P_.forward(be, Fz); Qd = C.flat(t_.numpy(), q_.numpy())
                    Qs = np.vstack([A, 2.7 * A[:1]]) @ Hm
                    row[f"{nm}_direct_vs_superposed"] = float(np.abs(Qd - Qs).max() / np.abs(Qs).max())
                    row[f"{nm}_additivity"] = float(np.abs(Qd[2] - Qd[0] - Qd[1]).max() / np.abs(Qd[2]).max())
                    row[f"{nm}_scaling"] = float(np.abs(Qd[3] - 2.7 * Qd[0]).max() / np.abs(Qd[3]).max())
                lin.append(row)
            if j % 5 == 0:  # FE: a @ H vs stored labels, and vs direct FE solve for 2 random combined loads
                Y = C.labels(G, be, "edit"); a, kinds = C.case_matrix(G, be, "edit", ld)
                r1 = float((np.abs(a @ H - Y).max(1) / np.abs(Y).max(1)).max())
                import types
                rsl = np.random.default_rng(7); r2 = 0.0
                for _ in range(2):
                    aa = rsl.uniform(0, 1, n) * G["P_ref"]; cc = types.SimpleNamespace(**vars(be)); fz = np.zeros(be.pos.shape[0]); fz[ld] = -aa
                    cc.load_vec = C.torch.tensor(C.LC.to_load_vec(fz)); tF, qF = C.fe(cc); Qd = C.flat(tF[None].numpy(), qF[None].numpy())[0]
                    r2 = max(r2, float(np.abs(Qd - aa @ H).max() / np.abs(Qd).max()))
                fechk.append(dict(ts=ts, gi=gi, n_cases=len(a), max_rel_vs_stored_labels=r1, max_rel_vs_direct_fe=r2))
            # training second moments
            dk = C.LC.Deck(b.pos.numpy(), b.bc_mask_dof.numpy())
            stored_a = -b.load_vec.numpy()[:, 2][ld]; assert np.abs(np.delete(b.load_vec.numpy()[:, 2], ld)).max(initial=0) == 0
            Cs = {}
            for sk, sid in (("R0", 0), ("R1", 1)):
                Cn, Cr, kinds_ = sampler_C(dk, ld, stored_a, fam, sk, [SEL_SEED, M.TESTSETS.index(ts), gi, sid])
                Cs[sk] = dict(norm=Cn, raw=Cr, kinds=kinds_)
            kap = 0.5 * n; Pm = np.mean(EL.P_RANGE[fam]); P2 = np.mean(np.random.default_rng(0).uniform(*EL.P_RANGE[fam], 100000) ** 2)
            Cs["unit"] = dict(norm=kap ** 2 / n * np.eye(n), raw=kap ** 2 * P2 / n * np.eye(n), kinds={"unit": NDRAW})
            # output weights: loss B SmoothL1 term = component_scale(s_F=1, L_ref) (axial 1, T / M by L_ref); utilisation weights
            sF, Lref, _ = C.L.graph_scales(C.collate([be])); Lref = float(Lref[0])
            w_loss = 1.0 / C.G_["FM"].component_scale(be, 1.0, Lref)
            # 7a member roles (gen_het role rules, geometry only; checked against stored roles on het files)
            P_ = be.pos.numpy().astype(np.float64); bi_ = be.beam_index.numpy(); mi_ = be.member_index.numpy()
            brole = np.array([GH.ROLE_IDS[GH.beam_role(fam, P_[i], P_[j_])] for i, j_ in bi_.T], dtype=int)
            trole = np.array([GH.ROLE_IDS[GH.truss_role(fam, P_[i], P_[j_])] for i, j_ in mi_.T], dtype=int)
            z_ = np.load(G["file"]); role_ok = None
            if "beam_role" in z_.files:
                role_ok = bool(np.array_equal(z_["beam_role"], brole) and np.array_equal(z_["member_role"], trole))
            # 7c flexibility at the loadable vertical dofs (linear FE solve, float64) + stiffness symmetry
            fr = C.BL.free_dofs(be); Kf = C.BL.assemble(be)[fr][:, fr].tocsc(); nn = be.pos.shape[0]
            Ksym = float(abs(Kf - Kf.T).max() / abs(Kf).max())
            lu = C.spla.splu(Kf); Fu = np.zeros((n, nn, 6)); Fu[np.arange(n), ld, 2] = -1.0; Fu = Fu.reshape(n, -1)[:, fr].T
            Uu = np.zeros((n, 6 * nn)); Uu[:, fr] = lu.solve(np.ascontiguousarray(Fu)).T
            Flex = -Uu.reshape(n, nn, 6)[:, ld, 2]          # Flex[k, i] = downward displacement at i for unit downward load at k
            # family loads (diag13) + direct L forward for item 6
            F = 0.4 * n * G["P_ref"]; rows, A = M.load_set(mir, F); al = np.array([r["comp"] == "alpha" for r in rows])
            fam_rows = [r for r, m in zip(rows, al) if m]; Afam = A[al]
            Fz = np.zeros((len(Afam), be.pos.shape[0])); Fz[:, ld] = -Afam; direct = {}
            for nm, P_ in (("L_R0", PR0), ("L_R1", PR1)):
                t_, q_ = P_.forward(be, Fz); direct[nm] = C.flat(t_.numpy(), q_.numpy()).astype(np.float32)
            recs.append(dict(ts=ts, set=st_, fam=fam, gi=gi, file=G["file"], e=G["e"], n_ld=n, Mt=Mt, Mb=be.beam_index.shape[1],
                             H=H, Hh=Hh, C=Cs, Lref=Lref, w_loss=w_loss, w_util=C.weights(be), perm=mir.perm, P_ref=G["P_ref"], brole=brole, trole=trole, role_ok=role_ok, Flex=Flex, Ksym=Ksym,
                             beam_A=be.beam_A.numpy(), beam_I=be.beam_Iy.numpy(), member_A=be.member_A.numpy(), beam_index=bi_, member_index=mi_,
                             F_tot=F, fam_rows=fam_rows, Afam=Afam, direct=direct))
            k += 1
            if k % 20 == 0: print(k, ts, f"{time.time() - t0:.0f}s", flush=True)
    pickle.dump(dict(recs=recs, sel=sel, prov=prov), open(f"{OUT}/ops.pkl", "wb"))
    summ = dict(note="DEVELOPMENT SET, EXPLORATORY, seed 0, 120 structures", selection=sel, sel_seed=SEL_SEED, ndraw=NDRAW, provenance=prov,
                linearity=lin, fe_checks=fechk,
                fe_summary=dict(max_rel_vs_stored_labels=max(r["max_rel_vs_stored_labels"] for r in fechk),
                                max_rel_vs_direct_fe=max(r["max_rel_vs_direct_fe"] for r in fechk), n_structures=len(fechk)),
                lin_summary={k_: max(r[k_] for r in lin) for k_ in lin[0] if k_ not in ("ts", "gi")}, wall_s=time.time() - t0)
    json.dump(summ, open(f"{OUT}/build.json", "w"), indent=1, default=float)
    print(json.dumps(dict(fe=summ["fe_summary"], lin=summ["lin_summary"]), indent=1))


if __name__ == "__main__":
    main()
