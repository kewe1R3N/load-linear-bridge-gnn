"""Y2R evaluation loader (IMPLEMENTATION_NOTES C3). Same signatures as structfm/eval/eqproj_gate.py:
    load_model(ckpt_path, device) -> (model, args, stat)
    predict_physical(model, b, stat) -> (truss N (Mt,), beam basic (Mb, 6)) float64 numpy, physical units
Legacy checkpoints (no "y2r" key) are delegated unchanged to eqproj_gate.load_model / predict_physical.
Every returned model has forward_force(b) and is in eval() mode.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import models_y2r as MY                                                # noqa: E402

REPO = MY.REPO
for p in [f"{REPO}/structfm/physics", f"{REPO}/structfm/eval"]:
    if p not in sys.path:
        sys.path.insert(0, p)


def _legacy():
    import eqproj_gate as G
    return G


def load_model(ckpt_path, device, check_base_sha=False):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    A = ck["args"]
    if "y2r" not in ck:
        m, A2, stat = _legacy().load_model(ckpt_path, device)
        stat["output_form"] = "legacy"
        return m, A2, stat
    meta = ck["y2r"]; v = A["variant"]; d_cond = MY.D_COND if A.get("member_feats", 1) else 0
    if v == "G":
        model = MY.GNNForceY2R(d_hidden=A["d_hidden"], n_layers=A["n_layers"], dropout=A["dropout"],
                               d_cond=d_cond).to(device)
        model.load_state_dict(ck["model"], strict=True)
    elif v == "GK":                              # addendum K: k_log_ref buffer comes from the checkpoint (strict)
        model = MY.GNNForceK(d_hidden=A["d_hidden"], n_layers=A["n_layers"], dropout=A["dropout"],
                             d_cond=d_cond).to(device)
        model.load_state_dict(ck["model"], strict=True)
    elif v == "GD":                              # addendum K: z-score / disp_rms buffers from the checkpoint (strict)
        model = MY.GNNForceGD(d_hidden=A["d_hidden"], n_blocks=A["n_layers"], dropout=A["dropout"],
                              d_cond=d_cond).to(device)
        model.load_state_dict(ck["model"], strict=True)
    else:
        if meta["base"] is not None:
            assert meta["base"]["path"] == MY.B2_CKPT
            if check_base_sha:
                from train_y2r import sha256
                assert sha256(MY.B2_CKPT) == meta["base"]["sha256"]
        model = MY.build_transformer(v, device, rank=A["rank"], alpha=A["alpha"], dropout=A["dropout"],
                                     d_cond=d_cond, load_base=meta["base"] is not None)
        msg = model.load_state_dict(ck["model"], strict=False)
        assert not msg.unexpected_keys, msg.unexpected_keys[:5]
        missing = set(msg.missing_keys)
        if v in ("TF", "TS"):
            bad = [k for k in missing if not k.startswith(MY.NOT_FORCE_PATH)]
        else:                                   # TL/TE: every trainable tensor must come from the checkpoint
            trainable = {n for n, p in model.named_parameters(remove_duplicate=False) if p.requires_grad}
            bad = sorted(missing & trainable)
        assert not bad, f"force-path keys missing from checkpoint: {bad[:5]}"
    model = model.to(device).eval()
    stat = dict(t_mean=ck["t_mean"], t_std=ck["t_std"],
                b_mean=torch.tensor(ck["b_mean"], device=device), b_std=torch.tensor(ck["b_std"], device=device),
                output_form=meta["output_form"])
    return model, A, stat


def predict_physical(model, b, stat):
    if stat.get("output_form") == "legacy":
        return _legacy().predict_physical(model, b, stat)
    with torch.no_grad():
        pred = model.forward_force(b)
        tN, bq = MY.invert(pred, b, stat)
    return tN.cpu().numpy().astype(np.float64), bq.cpu().numpy().astype(np.float64)


def check_fingerprint(ckpt_path, device):
    """Reload through this loader and compare the stored first-val-batch standardised predictions."""
    from torch_geometric.loader import DataLoader
    from multi_family_dataset_v2 import collate_v2
    from finetune_basic_force import make_subset
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model, A, stat = load_model(ckpt_path, device, check_base_sha=True)
    ds = make_subset([(f, 0) for f in ck["y2r"]["val_files"]])
    b = next(iter(DataLoader(ds, batch_size=len(ds), shuffle=False, collate_fn=collate_v2))).to(device)
    with torch.no_grad():
        pred = model.forward_force(b)
    fp = ck["y2r"]["fingerprint"]
    dt = float(np.abs(pred["truss"].cpu().numpy() - np.array(fp["truss"], dtype=np.float32)).max()) if fp["truss"] else 0.0
    db = float(np.abs(pred["beam"].cpu().numpy() - np.array(fp["beam"], dtype=np.float32)).max())
    tN, bq = predict_physical(model, b, stat)
    return dict(max_abs_diff_truss=dt, max_abs_diff_beam=db, phys_finite=bool(np.isfinite(bq).all() and np.isfinite(tN).all()))
