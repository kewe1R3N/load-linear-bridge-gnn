"""Batch-3 unit checks (new file; CPU; training data truss_train only). Writes a JSON report.

  r3     sampler R3 (eaai2_b3_lib_L.make_draw_train_r3 around the unchanged eaai2_loads_L.draw_train, ds2 profile switches):
         (a) reproducible: two streams with the same seed give identical cases; (b) every non-'single' case is bit-identical to
         eaai2_loads_L.draw_train on a twin stream that consumed the one extra rs.random(); (c) every 'single' case has exactly one
         non-zero entry, on a loadable deck node, downward, |f| in the run's magnitude range; (d) kind frequencies vs
         0.15 single + 0.85 x documented R2 (dead real); (e) eaai2_loads_L.draw_train itself is not modified.
  tors   torsion-weighted loss: with W = 1 identical to loss_b; loss_b with --loss_members all --loss_weight v1 equals real_force2_L's
         v1 expression; with W = 100 the result equals an independent element-wise implementation (weights W on the torsion
         entries of the smooth-L1 vector), for loss_members all and weighted.

  python code/eaai2_b3_checks_L.py --out eaai_v2/smoke_batch3/checks/b3_checks.json [--n_struct 10 --n_draw 300]
"""
import argparse, glob, json, os, sys, types

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np  # noqa: E402


def check_r3(root, n_struct, n_draw):
    import loadcases_L as LC
    import eaai2_loads_L as V2
    import eaai2_b3_lib_L as B3L
    a = types.SimpleNamespace(mag="design", dead="real", sampler="R2", p_dead=0.25, p_lines=0.15, dead_supports="zero")
    orig = V2.draw_train; r3 = B3L.make_draw_train_r3(V2.draw_train, V2.prange, 0.15, "node")
    nbad_rep = nbad_twin = nbad_single = n = 0; cnt = {}
    for fi, fam in enumerate(B3L.FAMS):
        for j, f in enumerate(sorted(glob.glob(f"{root}/sprint_x_{fam}_het/truss_train/*.npz"))[:n_struct]):
            z = np.load(f); b = types.SimpleNamespace(bc_mask_dof=z["bc_mask_dof"]); V2.extra_fields(b, z, f, a)
            dk = LC.Deck(z["pos"].astype(np.float64), z["bc_mask_dof"].astype(np.float64)); pr = V2.prange(b, fam, a)
            seed = [j, fi, 4243, 0]; r1, r2, rt = (np.random.default_rng(seed) for _ in range(3))
            for _ in range(n_draw):
                fz1, m1 = r3(dk, r1, b, fam, a); fz2, m2 = r3(dk, r2, b, fam, a); n += 1
                same = (fz1 is None and fz2 is None) or (fz1 is not None and fz2 is not None and fz1.tobytes() == fz2.tobytes())
                nbad_rep += int(not same or json.dumps(m1, default=str) != json.dumps(m2, default=str))
                cnt[m1["kind"]] = cnt.get(m1["kind"], 0) + 1
                u = rt.random()
                if u < 0.15:
                    P = rt.uniform(*pr); ld = np.flatnonzero(dk.loadable); k = int(ld[rt.integers(len(ld))])
                    nz = np.flatnonzero(fz1)
                    ok = (m1["kind"] == "single" and len(nz) == 1 and nz[0] == k and dk.loadable[k] and fz1[k] < 0
                          and pr[0] <= -fz1[k] <= pr[1] and abs(-fz1[k] - P) == 0.0)
                    nbad_single += int(not ok)
                else:
                    fzt, mt = orig(dk, rt, b, fam, a)
                    same = (fz1 is None and fzt is None) or (fz1 is not None and fzt is not None and fz1.tobytes() == fzt.tobytes())
                    nbad_twin += int(not same or json.dumps(m1, default=str) != json.dumps(mt, default=str) or m1["kind"] == "single")
            nbad_rep += int(r1.bit_generator.state != r2.bit_generator.state); nbad_twin += int(r1.bit_generator.state != rt.bit_generator.state)
    doc = {k: 0.85 * v for k, v in V2.documented_probs("R2", True).items()}; doc["single"] = 0.15
    emp = {k: cnt.get(k, 0) / n for k in sorted(set(doc) | set(cnt))}
    z = {k: (emp[k] - doc.get(k, 0)) / max(np.sqrt(doc.get(k, 0) * (1 - doc.get(k, 0)) / n), 1e-12) for k in emp}
    return dict(n_draws=n, reproducible_mismatches=nbad_rep, twin_R2_mismatches=nbad_twin, single_violations=nbad_single,
                documented=doc, empirical=emp, max_abs_dev=max(abs(emp[k] - doc.get(k, 0)) for k in emp), max_abs_z=max(abs(v) for v in z.values()),
                draw_train_unmodified=V2.draw_train is orig)


def check_tors(root, n_items=6):
    import eaai2_evalcore_L as C
    RF = C.init("true", "cpu", 2); torch, L, FM = RF["torch"], RF["L"], RF["FM"]
    import eaai2_loads_L as V2
    import eaai2_b3_lib_L as B3L
    a = RF["a"]; out = []
    items = []
    for fam in B3L.FAMS:
        for f in sorted(glob.glob(f"{root}/sprint_x_{fam}_het/truss_train/*.npz"))[:n_items // 3]:
            b = RF["load"](f); sF, Lref, _ = L.graph_scales(RF["collate"]([b])); b.sc = torch.tensor(np.sqrt(FM.component_scale(b, float(sF[0]), float(Lref[0])) ** 2))
            items.append(b)
    g = torch.Generator().manual_seed(0)
    for members in ("all", "weighted"):
        a.loss_members, a.loss_weight = members, "v1"
        for it in items:
            mt = it.member_index.shape[1]; s = it.sc; y = torch.cat([it.tN, it.qb.reshape(-1)])
            q = y + 0.05 * s * torch.randn(y.shape, generator=g, dtype=y.dtype); e = q - y; d = RF["it_dev"](it)
            lb = V2.loss_b(it, d, q, y, s, e, mt, RF["util"], a, "cpu")
            l1 = B3L.make_loss_b_tors(V2.loss_b, 1.0)(it, d, q, y, s, e, mt, RF["util"], a, "cpu")
            lw = B3L.make_loss_b_tors(V2.loss_b, 100.0)(it, d, q, y, s, e, mt, RF["util"], a, "cpu")
            # independent element-wise implementation
            l = torch.nn.functional.smooth_l1_loss(q / s, y / s, reduction="none"); wt = torch.ones_like(l); wt[mt + 1::6] = 100.0
            mb = it.beam_index.shape[1]
            if members == "all":
                ft = (wt * l).mean(); u = RF["util"](d, e[:mt], e[mt:].reshape(-1, 6)).mean()
                v1 = float(torch.nn.functional.smooth_l1_loss(q / s, y / s) + RF["util"](d, e[:mt], e[mt:].reshape(-1, 6)).mean())
            else:
                wm = d.main + a.loss_nonmain_w * (1 - d.main); wq = torch.cat([wm[mb:], wm[:mb].repeat_interleave(6)])
                ft = (wq * wt * l).sum() / wq.sum(); uu = RF["util"](d, e[:mt], e[mt:].reshape(-1, 6)); u = (wm * uu).sum() / wm.sum(); v1 = None
            ind = float(ft + u)
            out.append(dict(members=members, fam=it.fam if hasattr(it, "fam") else None, loss_b=float(lb), w1=float(l1), w100=float(lw), independent_w100=ind,
                            v1_expression=v1, rel_w1_vs_loss_b=abs(float(l1) - float(lb)) / float(lb), rel_w100_vs_independent=abs(float(lw) - ind) / ind,
                            rel_loss_b_vs_v1=(abs(float(lb) - v1) / v1) if v1 is not None else None, torsion_share_w1=float((B3L.torsion_term(it, d, q, y, s, mt, a)) / lb)))
    a.loss_members, a.loss_weight = "all", "v1"
    return dict(cases=out, max_rel_w1_vs_loss_b=max(r["rel_w1_vs_loss_b"] for r in out), max_rel_w100_vs_independent=max(r["rel_w100_vs_independent"] for r in out),
                max_rel_loss_b_vs_v1=max(r["rel_loss_b_vs_v1"] for r in out if r["rel_loss_b_vs_v1"] is not None))


def check_s3(dev_dir, n=1):
    """S3 model: (a) scale_io 0 + resid_ln 0 reproduces baselines_pub_L.StructGNNPub exactly (same weights); (b) scale_io 1 is
    degree-1 homogeneous in the load: f(c x) = c f(x); (c) parameter counts."""
    import pickle
    import eaai2_evalcore_L as C
    RF = C.init("true", "cpu", 2); torch = RF["torch"]
    import baselines_pub_L as PUB, eaai2_s3model_L as S3M
    pk = sorted(glob.glob(os.path.join(dev_dir, "test_het_arch.pkl")))[0]; C.guard(pk); D = pickle.load(open(pk, "rb")); G = D["graphs"][0]
    b = C.edited(C.load_npz(C.resolve_file(G["file"], None)), G["e"], D["meta"].get("edit_w", "sqrt2")); Fz = np.asarray(G["states"]["edit"]["Fz"])[:6]; del D
    torch.manual_seed(0); ref = PUB.StructGNNPub(hidden=900)
    sd = torch.load("eaai_v2/checkpoints/S_R2_e75_lr0.0003_s0/ckpt_SG-aligned_pct060_step50625.pt", map_location="cpu"); ref.load_state_dict(sd)
    m0 = S3M.StructGNNS3(hidden=900, scale_io=False, resid_ln=False); m0.load_state_dict(sd)
    P = lambda m, F: C.Predictor.__new__(C.Predictor)
    def fwd(m, F):
        p = C.Predictor.__new__(C.Predictor); p.m = m.eval(); p.route = "direct"; p.device = "cpu"; t, q = p.forward(b, F); return torch.cat([t.reshape(len(F), -1), q.reshape(len(F), -1)], 1)
    a0, a1 = fwd(ref, Fz), fwd(m0, Fz); ident = float((a0 - a1).abs().max() / a0.abs().max())
    out = dict(identity_off_off_max_rel=ident)
    for ln in (False, True):
        torch.manual_seed(1); m = S3M.StructGNNS3(hidden=900, scale_io=True, resid_ln=ln)
        y1, y2 = fwd(m, Fz), fwd(m, 3.7 * Fz)
        out[f"homog_defect_sio_ln{int(ln)}"] = float((y2 - 3.7 * y1).abs().max() / (3.7 * y1).abs().max()); out[f"n_params_sio_ln{int(ln)}"] = S3M.n_params(m)
    out["n_params_S"] = S3M.n_params(ref)
    yS1, yS2 = fwd(ref, Fz), fwd(ref, 3.7 * Fz); out["homog_defect_S_trained"] = float((yS2 - 3.7 * yS1).abs().max() / (3.7 * yS1).abs().max())
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--root", default="/home/kewei/FEA_ds2")
    ap.add_argument("--n_struct", type=int, default=10); ap.add_argument("--n_draw", type=int, default=300); ap.add_argument("--only", default="r3,tors,s3")
    A = ap.parse_args(); rep = {}
    if "r3" in A.only: rep["r3"] = check_r3(A.root, A.n_struct, A.n_draw); print("r3", json.dumps({k: v for k, v in rep["r3"].items() if k not in ("documented", "empirical")}), flush=True)
    if "tors" in A.only: rep["tors"] = check_tors(A.root); print("tors", json.dumps({k: v for k, v in rep["tors"].items() if k != "cases"}), flush=True)
    if "s3" in A.only: rep["s3"] = check_s3("eaai_v2/data/dev"); print("s3", json.dumps(rep["s3"]), flush=True)
    if os.path.exists(A.out):
        old = json.load(open(A.out)); old.update(rep); rep = old
    os.makedirs(os.path.dirname(A.out), exist_ok=True); json.dump(rep, open(A.out, "w"), indent=1, default=str); print("written", A.out)


if __name__ == "__main__":
    main()
