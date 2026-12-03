"""Smoke checks: deterministic reruns (A vs B, cache vs no-cache) and evaluation-loader reload (fingerprint)."""
import json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_y2r  # noqa: F401  (deterministic mode)
import y2r_load as L
from torch_geometric.loader import DataLoader
from multi_family_dataset_v2 import collate_v2
from finetune_basic_force import make_subset
Y = Path(__file__).resolve().parents[1]; A = Y / "runs_smoke_a"; B = Y / "runs_smoke_b"
dev = torch.device("cuda")
out = {}
def same_ckpt(p, q):
    a = torch.load(p, map_location="cpu", weights_only=False); b = torch.load(q, map_location="cpu", weights_only=False)
    ka, kb = set(a["model"]), set(b["model"])
    if ka != kb: return False, float("nan")
    d = max(float((a["model"][k].float() - b["model"][k].float()).abs().max()) if a["model"][k].numel() else 0.0 for k in ka)
    return d == 0.0, d
for d in sorted(A.iterdir()):
    if not d.is_dir(): continue
    ha = json.load(open(d / "history.json"))["history"]; hb = json.load(open(B / d.name / "history.json"))["history"]
    keys = ["loss", "val_loss", "val_r2_truss_std", "val_r2_beam_std"]
    hist_eq = all(ha[i][k] == hb[i][k] for i in range(len(ha)) for k in keys)
    ck_eq, dmax = same_ckpt(d / "best.pth", B / d.name / "best.pth")
    fp = L.check_fingerprint(str(d / "best.pth"), dev)
    # evaluation loader on 3 held-out X/H test graphs, physical units
    ck = torch.load(d / "best.pth", map_location="cpu", weights_only=False)
    m, args, stat = L.load_model(str(d / "best.pth"), dev)
    ds = make_subset([(f"{args['data_dir']}/truss_test_final/truss_{i:05d}.npz", 0) for i in range(3)])
    errs = []
    for b in DataLoader(ds, batch_size=1, collate_fn=collate_v2):
        b = b.to(dev); tN, bq = L.predict_physical(m, b, stat)
        errs.append(float(np.abs(bq - b.beam_basic.cpu().numpy()).max() / np.abs(b.beam_basic.cpu().numpy()).max()))
    out[d.name] = dict(history_bitwise_equal=hist_eq, ckpt_bitwise_equal=ck_eq, ckpt_max_abs_diff=dmax,
                       ckpt_MB=round((d / "best.pth").stat().st_size / 1e6, 1), format=ck["y2r"]["format"],
                       output_form=stat["output_form"], reload_fingerprint=fp,
                       test_beam_maxrel_err_after_1ep=[round(e, 3) for e in errs])
    print(d.name, json.dumps(out[d.name]))
nc = B / "X-TL-N-vierendeel-s42-nocache"; c = A / "X-TL-N-vierendeel-s42"
hn = json.load(open(nc / "history.json"))["history"]; hc = json.load(open(c / "history.json"))["history"]
out["cache_vs_nocache"] = dict(history_equal=hn[0]["loss"] == hc[0]["loss"] and hn[0]["val_loss"] == hc[0]["val_loss"],
                               ckpt_equal=same_ckpt(nc / "best.pth", c / "best.pth")[0])
print("cache_vs_nocache", out["cache_vs_nocache"])
# legacy delegation sanity
leg = "/home/kewei/GeoPhysicsMAE/structfm/exp_outputs/sprint_x_vierendeel/basic_K1000_seed42/best.pth"
m, a, s = L.load_model(leg, dev); out["legacy_delegation"] = dict(ok=s["output_form"] == "legacy", ckpt=leg)
print("legacy", out["legacy_delegation"])
json.dump(out, open(Y / "smoke" / "smoke_check.json", "w"), indent=1)
