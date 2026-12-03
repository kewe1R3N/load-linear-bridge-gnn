"""Batch-3 CPU check (new file): fixed-batch fitting of S (published max-abs normalisation, normalisers of the trained
S_R2_e75_lr0.0003_s0 run), S3 variants (eaai2_s3model_L) and F on the SAME 16 ds2 training items with loss B (real_force2_L's
label_loss, v1 weighting) and the training optimiser (AdamW wd 1e-4, clip 1.0, constant lr). Reports the loss curve and, at the
end, per-component relative error / gain on the batch. Training data (truss_train) only.

  python code/eaai2_sfit_L.py --out eaai_v2/smoke_batch3/sdiag/sfit.json --steps 100
"""
import argparse, glob, json, os, sys, time, types

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import eaai2_evalcore_L as C  # noqa: E402


def items16(RF, root, n_per=(6, 5, 5), seed=5):
    import loadcases_L as LC
    import eaai2_loads_L as V2
    torch, L, FM = RF["torch"], RF["L"], RF["FM"]; a = RF["a"]; a.mag, a.dead, a.sampler = "design", "real", "R2"
    out = []
    for fam, n in zip(("vierendeel", "arch", "girder"), n_per):
        for j, f in enumerate(sorted(glob.glob(f"{root}/sprint_x_{fam}_het/truss_train/*.npz"))[:n]):
            b = RF["load"](f); b.fam = fam
            if j % 2:                                                  # every second item: one R2 load case, FE-relabelled
                dk = LC.Deck(b.pos.numpy(), b.bc_mask_dof.numpy()); rs = np.random.default_rng([j, seed])
                for _ in range(20):
                    fz, meta = V2.draw_train(dk, rs, b, fam, a)
                    if fz is not None: break
                b = types.SimpleNamespace(**vars(b)); b.load_vec = torch.tensor(LC.to_load_vec(fz)); b.tN, b.qb = RF["fe"](b)
            sF, Lref, _ = L.graph_scales(RF["collate"]([b])); b.sc = torch.tensor(np.sqrt(FM.component_scale(b, float(sF[0]), float(Lref[0])) ** 2))
            out.append(b)
    return out


def comp_err(items, preds):
    r = {}
    for c, sl in (("beam_N", [0]), ("T", [1]), ("My", [2, 3]), ("Mz", [4, 5])):
        y = np.concatenate([it.qb[:, sl].numpy().ravel() for it in items]); p = np.concatenate([q.detach().cpu().numpy()[:, sl].ravel() for _, q in preds])
        r[f"rel_{c}"] = float(np.linalg.norm(p - y) / np.linalg.norm(y)); r[f"gain_{c}"] = float((p * y).sum() / (y * y).sum())
    return r


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--threads", type=int, default=4); ap.add_argument("--root", default="/home/kewei/FEA_ds2")
    ap.add_argument("--s_ckpt", default="eaai_v2/checkpoints/S_R2_e75_lr0.0003_s0/ckpt_SG-aligned_pct010_step8438.pt")
    ap.add_argument("--variants", default="S,S3io,S3io_ln,F")
    A = ap.parse_args(); RF = C.init("true", "cpu", A.threads); torch = RF["torch"]
    import baselines_pub_L as PUB, eaai2_s3model_L as S3M, models_L as ML
    items = items16(RF, A.root); print("items", len(items), flush=True)
    res = dict(n_items=len(items), steps=A.steps, lr=A.lr, note="same 16 items, full batch, loss B (v1), AdamW wd 1e-4, clip 1.0, constant lr", runs={})
    for v in A.variants.split(","):
        torch.manual_seed(0)
        if v == "F":
            m = ML.GNNForceL(d=256, global_mode="vnode")
        elif v == "S":
            m = PUB.StructGNNPub(hidden=900); sd = torch.load(A.s_ckpt, map_location="cpu")
            for k, t in sd.items():
                if k.startswith("s_"): getattr(m, k).copy_(t)               # normalisers of the real training set
        else:
            m = S3M.StructGNNS3(hidden=900, scale_io=True, resid_ln=v.endswith("_ln"))
            m.fit_norm([RF["collate"](items)]); m.fit_norm_targets(items)
        opt = torch.optim.AdamW(m.parameters(), lr=A.lr, weight_decay=1e-4); curve = []; t0 = time.time()
        for st in range(1, A.steps + 1):
            m.train(); preds = RF["predict"](m, items); l = RF["label_loss"](items, preds)
            opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
            if st in (1, 2, 5) or st % 10 == 0: curve.append((st, float(l))); print(v, st, float(l), f"{time.time() - t0:.0f}s", flush=True)
        m.eval()
        with torch.no_grad(): preds = RF["predict"](m, items); lf = float(RF["label_loss"](items, preds))
        res["runs"][v] = dict(n_params=sum(p.numel() for p in m.parameters()), curve=curve, final_loss_eval=lf, final_components=comp_err(items, preds),
                              s_per_step=(time.time() - t0) / A.steps)
        print(v, json.dumps(res["runs"][v]["final_components"]), flush=True)
        os.makedirs(os.path.dirname(A.out), exist_ok=True); json.dump(res, open(A.out, "w"), indent=1)


if __name__ == "__main__":
    main()
