"""Y2R training (one run). Adapted copy of structfm/train/finetune_basic_force.py + finetune_gnn_force.py
(originals unchanged). Decisions: ../IMPLEMENTATION_NOTES.md (B1-B9, C1-C2).

Example:
  python train_y2r.py --variant TL --output_form N --data_dir /home/kewei/FEA/sprint_x_arch_het \
      --family arch --seed 42 --save_dir ../runs/X-TL-N-arch-s42
"""
from __future__ import annotations
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")          # B8, before CUDA init
import argparse, hashlib, json, sys, time
from pathlib import Path
import numpy as np
import torch
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark = False
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR

sys.path.insert(0, str(Path(__file__).resolve().parent))
import models_y2r as MY                                               # noqa: E402  (sets REPO paths)
from torch_geometric.data import Data                                 # noqa: E402
from torch_geometric.loader import DataLoader                         # noqa: E402
from multi_family_dataset_v2 import collate_v2                        # noqa: E402
from finetune_basic_force import FrameDS, make_subset, BEAM_KEYS      # noqa: E402
from lora_wrapper import count_trainable                              # noqa: E402

LR_DEFAULT = {"G": 1e-3, "TL": 1e-3, "TE": 1e-3, "TF": 3e-4, "TS": 3e-4, "GK": 1e-3, "GD": 1e-3}
GNN_VARIANTS = ("G", "GK", "GD")
P_RMS = Path(__file__).resolve().parent / "p_rms.json"
K_REFS = Path(__file__).resolve().parent / "k_refs.json"   # addendum K (GK)


class CachedFrameDS(FrameDS):
    """FrameDS with the raw npz arrays cached in RAM (identical tensors; B8)."""
    _cache: dict = {}

    def _raw(self, path):
        r = self._cache.get(path)
        if r is None:
            z = np.load(path, allow_pickle=True); r = {k: z[k] for k in z.files}; self._cache[path] = r
        return r

    def __getitem__(self, idx):                                     # MultiFamilyDatasetV2 + FrameDS, verbatim logic
        fpath, fid = self.records[idx]
        raw = self._raw(fpath)
        pos = torch.from_numpy(raw["pos"]).float(); pos = pos - pos.mean(dim=0, keepdim=True)
        n = pos.shape[0]
        data = Data(pos=pos, x=torch.from_numpy(raw["x"]).float(), y=torch.from_numpy(raw["y"]).float(),
                    edge_index=torch.from_numpy(raw["edge_index"]).long(),
                    edge_type=torch.from_numpy(raw["edge_type"]).long(),
                    bc_mask=torch.from_numpy(raw["bc_mask"]).float(), load_vec=torch.from_numpy(raw["load_vec"]).float(),
                    stress=(torch.from_numpy(raw["stress"]).float() / 1e6 if "stress" in raw else torch.zeros(n, 7)),
                    material_section=(torch.from_numpy(raw["material_section"]).float() if "material_section" in raw
                                      else torch.zeros(n, 7, dtype=torch.float32)),
                    member_index=torch.from_numpy(raw["member_index"]).long(),
                    member_A=torch.from_numpy(raw["member_A"]).float(),
                    member_N=torch.from_numpy(raw["member_N"]).float())
        data.family_id = torch.tensor([fid], dtype=torch.long)
        data.bc_mask_dof = (torch.from_numpy(raw["bc_mask_dof"]).float() if "bc_mask_dof" in raw
                            else data.bc_mask.unsqueeze(-1).expand(n, 6).float())
        data.member_E = (torch.from_numpy(raw["member_E"]).float() if "member_E" in raw
                         else torch.full((data.member_index.shape[1],), 2e11))
        for k in BEAM_KEYS:
            setattr(data, k, torch.from_numpy(raw[k]).float() if raw[k].dtype != np.int64
                    else torch.from_numpy(raw[k]).long())
        return data


class CachedFrameDSTheta(CachedFrameDS):
    """Addendum K, GD only: CachedFrameDS + nodal rotations theta (auxiliary displacement target)."""
    def __getitem__(self, idx):
        data = super().__getitem__(idx)
        data.theta = torch.from_numpy(self._raw(self.records[idx][0])["theta"]).float()
        return data


class FrameDSTheta(FrameDS):
    def __getitem__(self, idx):
        data = super().__getitem__(idx)
        data.theta = torch.from_numpy(np.load(self.records[idx][0], allow_pickle=True)["theta"]).float()
        return data


def subset(records, cache, theta=False):
    if theta:                                                    # addendum K, GD only
        cls = CachedFrameDSTheta if cache else FrameDSTheta
        ds = cls.__new__(cls); ds.records = list(records); ds.attach_family_id = True
        return ds
    if not cache:
        return make_subset(records)
    ds = CachedFrameDS.__new__(CachedFrameDS); ds.records = list(records); ds.attach_family_id = True
    return ds


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def compute_stats(records, output_form, family, device):
    """N: original train-record mean/std of stiffness-normalised targets. P: fixed per-family RMS (p_rms.json).
    Also returns the truss-degeneracy flag for checkpoint selection (B6), from the training records."""
    ts, bn_all, tN, bq = [], [], [], []
    for path, _ in records:
        raw = np.load(path, allow_pickle=True)
        EA = np.clip(raw["member_E"] * raw["member_A"], 1e3, None)
        ts.append(raw["member_N"] / EA)
        L = np.clip(raw["beam_L"], 1e-3, None)
        bs = np.stack([np.clip(raw["beam_E"] * raw["beam_A"], 1e3, None),
                       np.clip(raw["beam_G"] * raw["beam_J"] / L, 1e3, None),
                       np.clip(raw["beam_E"] * raw["beam_Iy"] / L, 1e3, None),
                       np.clip(raw["beam_E"] * raw["beam_Iy"] / L, 1e3, None),
                       np.clip(raw["beam_E"] * raw["beam_Iz"] / L, 1e3, None),
                       np.clip(raw["beam_E"] * raw["beam_Iz"] / L, 1e3, None)], axis=-1)
        bn_all.append(raw["beam_basic"] / bs)
        tN.append(raw["member_N"].astype(np.float64)); bq.append(raw["beam_basic"].astype(np.float64))
    tN = np.concatenate(tN); bq = np.concatenate(bq, 0)
    rms = np.concatenate([[np.sqrt((tN ** 2).mean()) if tN.size else 0.0], np.sqrt((bq ** 2).mean(0))])
    truss_degenerate = bool(rms[0] <= 1e-6 * rms.max())
    if output_form == "P":
        pr = json.load(open(P_RMS))[family]["rms"]
        stat = {"t_mean": 0.0, "t_std": float(pr[0]),
                "b_mean": torch.zeros(6, dtype=torch.float32, device=device),
                "b_std": torch.tensor(pr[1:], dtype=torch.float32, device=device)}
    else:
        ts = np.concatenate(ts); bn_all = np.concatenate(bn_all, axis=0)
        stat = {"t_mean": float(ts.mean()), "t_std": float(ts.std() + 1e-12),
                "b_mean": torch.tensor(bn_all.mean(0), dtype=torch.float32, device=device),
                "b_std": torch.tensor(bn_all.std(0) + 1e-12, dtype=torch.float32, device=device)}
    stat["output_form"] = output_form
    return stat, truss_degenerate


def compact_state(model, variant):
    sd = model.state_dict()
    if variant in ("TL", "TE"):
        keep = {n for n, p in model.named_parameters(remove_duplicate=False) if p.requires_grad}
        keep |= {n for n, _ in model.named_buffers(remove_duplicate=False)}
        fmt = "lora_compact"
    elif variant in ("TF", "TS"):
        keep = {k for k in sd if not k.startswith(MY.NOT_FORCE_PATH)}
        fmt = "full_minus_unused"
    else:
        keep = set(sd); fmt = "full"
    return {k: v.detach().cpu().clone() for k, v in sd.items() if k in keep}, fmt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=["G", "TL", "TE", "TF", "TS", "GK", "GD"])
    ap.add_argument("--output_form", default="N", choices=["N", "P"])
    ap.add_argument("--member_feats", type=int, default=1)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--family", required=True, choices=["vierendeel", "arch", "girder"])
    ap.add_argument("--data_tag", default="", help="H or X (bookkeeping only)")
    ap.add_argument("--K", type=int, default=1000)
    ap.add_argument("--n_train", type=int, default=None, help="B7: first n of the K-split training records")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--stop_after", type=int, default=None, help="smoke only: stop after this many epochs")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=None, help="default 2*rank (B4)")
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--val_frac", type=float, default=0.10)
    ap.add_argument("--lambda_beam", type=float, default=1.0)
    ap.add_argument("--n_layers", type=int, default=5)
    ap.add_argument("--d_hidden", type=int, default=None, help="default 256 (G, GK), 128 (GD)")
    ap.add_argument("--lambda_disp", type=float, default=1.0, help="GD: weight of the displacement loss")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no_cache", action="store_true")
    ap.add_argument("--save_dir", required=True)
    args = ap.parse_args()
    if args.lr is None:
        args.lr = LR_DEFAULT[args.variant]
    if args.alpha is None:
        args.alpha = 2.0 * args.rank
    if args.d_hidden is None:
        args.d_hidden = 128 if args.variant == "GD" else 256
    args.model_type = "gnn" if args.variant in GNN_VARIANTS else "transformer"
    args.from_scratch = args.variant == "TS"; args.full_finetune = args.variant == "TF"
    args.y2r = True

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.save_dir, exist_ok=True)
    print("=" * 64); print(f"  Y2R {args.variant}/{args.output_form} fam={args.family} data={args.data_dir} "
                           f"seed={args.seed} lr={args.lr} rank={args.rank} n_train={args.n_train}"); print("=" * 64)

    pool = FrameDS(args.data_dir, ["truss"], split="train", max_per_family=args.K, seed=args.seed)
    nval = max(1, int(round(args.val_frac * len(pool))))
    tr_rec = pool.records[nval:]
    if args.n_train is not None:
        tr_rec = tr_rec[:args.n_train]
    gd = args.variant == "GD"
    train_ds = subset(tr_rec, not args.no_cache, gd); val_ds = subset(pool.records[:nval], not args.no_cache, gd)
    print(f"K={args.K}: train={len(train_ds)} val={len(val_ds)}")
    stat, truss_degenerate = compute_stats(train_ds.records, args.output_form, args.family, device)
    print(f"stat: t_mean={stat['t_mean']:.3e} t_std={stat['t_std']:.3e} b_std={stat['b_std'].cpu().numpy()} "
          f"truss_degenerate={truss_degenerate}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_v2, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_v2)

    d_cond = MY.D_COND if args.member_feats else 0
    if args.variant == "G":
        model = MY.GNNForceY2R(d_hidden=args.d_hidden, n_layers=args.n_layers, dropout=args.dropout,
                               d_cond=d_cond).to(device)
        base = None
    elif args.variant == "GK":
        kr = json.load(open(K_REFS))["refs"][args.family]["median"]
        args.k_ref = kr
        model = MY.GNNForceK(d_hidden=args.d_hidden, n_layers=args.n_layers, dropout=args.dropout,
                             d_cond=d_cond, k_ref=kr).to(device)
        base = None
    elif args.variant == "GD":
        model = MY.GNNForceGD(d_hidden=args.d_hidden, n_blocks=args.n_layers, dropout=args.dropout,
                              d_cond=d_cond).to(device)
        gst = MY.gd_input_stats(train_ds.records, lambda r: subset(r, not args.no_cache, True), collate_v2)
        model.set_stats(gst["node_mu"], gst["node_sd"], gst["edge_mu"], gst["edge_sd"], gst["disp_rms"])
        print(f"GD stats: disp_rms={gst['disp_rms'].numpy()}")
        base = None
    else:
        model = MY.build_transformer(args.variant, device, rank=args.rank, alpha=args.alpha,
                                     dropout=args.dropout, d_cond=d_cond)
        base = None if args.variant == "TS" else {"path": MY.B2_CKPT, "sha256": sha256(MY.B2_CKPT)}
        if base:
            assert base["sha256"] == MY.B2_SHA256, "B2 checkpoint changed"
    pc = count_trainable(model)
    print(f"[params] trainable={pc['trainable']/1e6:.3f}M total={pc['total']/1e6:.2f}M")

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
    sched = CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)
    huber = torch.nn.SmoothL1Loss(beta=1.0)

    fwd = model.forward_all if gd else model.forward_force
    vdisp = [0.0]

    def run_eval():
        model.eval(); Pt, Gt, Pb, Gb = [], [], [], []; vl = 0.0; nvb = 0; fp = None; vdisp[0] = 0.0
        with torch.no_grad():
            for b in val_loader:
                b = b.to(device)
                pred = fwd(b); tt, tb = MY.targets(b, stat)
                if gd:
                    vdisp[0] += float(huber(pred["node"], model.disp_targets(b)).item())
                if fp is None:
                    fp = {"truss": pred["truss"].cpu().numpy().tolist(), "beam": pred["beam"].cpu().numpy().tolist()}
                l = b.pos.new_zeros(())
                if b.member_index.shape[1] > 0:
                    Pt.append(pred["truss"].cpu().numpy()); Gt.append(tt.cpu().numpy()); l = l + huber(pred["truss"], tt)
                if b.beam_index.shape[1] > 0:
                    Pb.append(pred["beam"].cpu().numpy()); Gb.append(tb.cpu().numpy())
                    l = l + args.lambda_beam * huber(pred["beam"], tb)
                vl += float(l.item()); nvb += 1
        def r2(p, g): return float(1 - ((p - g) ** 2).sum() / max(((g - g.mean()) ** 2).sum(), 1e-12))
        rt = r2(np.concatenate(Pt), np.concatenate(Gt)) if Pt else float("nan")
        rb = r2(np.concatenate(Pb).reshape(-1), np.concatenate(Gb).reshape(-1)) if Pb else float("nan")
        return rt, rb, vl / max(nvb, 1), fp

    best = -1e18; best_ep = 0; hist = []; t0 = time.time()
    n_ep = args.epochs if args.stop_after is None else min(args.epochs, args.stop_after)
    for ep in range(1, n_ep + 1):
        te = time.time(); model.train(); tl = 0.0; nb = 0
        for b in train_loader:
            b = b.to(device)
            pred = fwd(b); tt, tb = MY.targets(b, stat)
            loss = pred["truss"].new_zeros(())
            if b.member_index.shape[1] > 0:
                loss = loss + huber(pred["truss"], tt)
            if b.beam_index.shape[1] > 0:
                loss = loss + args.lambda_beam * huber(pred["beam"], tb)
            if gd:
                loss = loss + args.lambda_disp * huber(pred["node"], model.disp_targets(b))
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0); opt.step()
            tl += float(loss.item()); nb += 1
        sched.step()
        rt, rb, vloss, fp = run_eval()
        if args.variant in GNN_VARIANTS:
            score = -vloss                                        # B6: original GNN rule
        else:
            score = rb if (truss_degenerate or not np.isfinite(rt)) else 0.5 * (rt + rb)   # B6
        sec = time.time() - te
        hist.append({"epoch": ep, "loss": tl / max(nb, 1), "val_loss": vloss, "val_r2_truss_std": rt,
                     "val_r2_beam_std": rb, "score": score, "sec": round(sec, 2)})
        if gd:
            hist[-1]["val_disp_loss"] = vdisp[0] / max(len(val_loader), 1)
        print(f"ep {ep:2d}/{args.epochs} L={tl/max(nb,1):.6f} vloss={vloss:.6f} R2t={rt:+.4f} R2b={rb:+.4f} "
              f"score={score:+.5f} ({sec:.1f}s)", flush=True)
        if score > best:
            best = score; best_ep = ep
            state, fmt = compact_state(model, args.variant)
            torch.save({"epoch": ep, "model": state, "t_mean": stat["t_mean"], "t_std": stat["t_std"],
                        "b_mean": stat["b_mean"].cpu().numpy().tolist(), "b_std": stat["b_std"].cpu().numpy().tolist(),
                        "args": vars(args),
                        "y2r": {"format": fmt, "base": base, "output_form": args.output_form,
                                "truss_degenerate": truss_degenerate, "fingerprint": fp,
                                "val_files": [r[0] for r in val_ds.records[:args.batch_size]]}},
                       os.path.join(args.save_dir, "best.pth"))
    json.dump({"K": args.K, "seed": args.seed, "best_score": best, "best_epoch": best_ep, "history": hist,
               "wall_min": round((time.time() - t0) / 60, 2), "args": vars(args),
               "peak_mem_gb": (torch.cuda.max_memory_reserved() / 1e9 if torch.cuda.is_available() else None)},
              open(os.path.join(args.save_dir, "history.json"), "w"), indent=2)
    print(f"=== done best score={best:+.5f} ep {best_ep} ({round((time.time()-t0)/60, 2)} min) ===")


if __name__ == "__main__":
    main()
