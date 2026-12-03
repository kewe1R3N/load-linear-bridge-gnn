"""abl14: interleaved GPU step-time benchmark of L / L-local / L-global (same batch of 16 het training structures with
their stored loads; step = zero_grad + forward_all + backward of a scaled squared-output loss + clip 1.0 + AdamW step).
Rounds alternate between the models so that background GPU load affects all three alike. Reports median ms per step.
  python code/abl14_steptime_L.py [--rounds 6 --steps 40] [--out pilot_L/abl14/steptime.json]
"""
import argparse, glob, json, os, sys, time
ap = argparse.ArgumentParser(); ap.add_argument("--rounds", type=int, default=6); ap.add_argument("--steps", type=int, default=40)
ap.add_argument("--out", default="pilot_L/abl14/steptime.json"); A = ap.parse_args(); sys.argv = [sys.argv[0]]
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import eaai_validate_L as EV  # noqa: E402
import models_loadlin_L as LL  # noqa: E402
import abl14_models_L as AB  # noqa: E402
ev = EV.Evaluator("cuda", 4, None, 0); torch = ev.torch
files = []
for fam in ("vierendeel", "arch", "girder"):
    files += sorted(glob.glob(f"/home/kewei/FEA/sprint_x_{fam}_het/truss_train/*.npz"))[:6]
items = [ev.load(f) for f in files[:16]]
B = ev.collate(items)
models = {}
for k in ("L", "local", "global"):
    torch.manual_seed(0); models[k] = (LL.GNNLoadLin(d=256) if k == "L" else AB.GNNLoadLinAbl(d=256, ablate=k)).cuda().train()
opts = {k: torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=1e-4) for k, m in models.items()}


def step(k):
    m, o = models[k], opts[k]; o.zero_grad()
    out = m.forward_all(B); l = sum((v.float() / 1e6).pow(2).mean() for v in out.values())
    l.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); o.step()


for k in models:
    for _ in range(5): step(k)
torch.cuda.synchronize(); T = {k: [] for k in models}
for r in range(A.rounds):
    for k in models:
        torch.cuda.synchronize(); t = time.perf_counter()
        for _ in range(A.steps): step(k)
        torch.cuda.synchronize(); T[k].append(1e3 * (time.perf_counter() - t) / A.steps)
res = {k: dict(median_ms=float(np.median(v)), all_ms=v, params=sum(p.numel() for p in models[k].parameters())) for k, v in T.items()}
res["note"] = "GPU shared with the running formal training queue; interleaved rounds; batch = 16 het training structures"
print(json.dumps(res, indent=1)); json.dump(res, open(os.path.join(EV.Y2R, A.out), "w"), indent=1)
