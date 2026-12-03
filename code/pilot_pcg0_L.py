"""Control for pilot_synth_L: block-Jacobi PCG from a zero start (no network) on the same synthetic test set."""
import os, sys, json, types
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import models_L as L
from pilot_synth_L import sample, edited, forces, utilisation
test = [sample(900_000 + i) for i in range(200)]
rng = np.random.default_rng(1)
edits = [int(rng.integers(b.beam_index.shape[1])) for b in test]
test_e = [edited(b, e) for b, e in zip(test, edits)]
res = {}
for k in (2, 4, 8, 16, 32):
    do, de = [], []
    for b, be, e in zip(test, test_e, edits):
        for g in (b, be): g.batch = torch.zeros(g.pos.shape[0], dtype=torch.long)
        u = L.pcg_refine(torch.zeros_like(b.u), b, k); ue = L.pcg_refine(torch.zeros_like(be.u), be, k)
        do.append(float((utilisation(b, *forces(u, b)) - utilisation(b, *forces(b.u, b))).abs().quantile(0.9)))
        de.append(float((utilisation(be, *forces(ue, be)) - utilisation(be, *forces(be.u, be))).abs()[e]))
    res[f"PCG{k} from zero"] = [float(np.median(do)), float(np.quantile(de, 0.9))]
    print(f"PCG{k:2d} from zero: ordinary du P90 (median) {res[f'PCG{k} from zero'][0]:.4f} | edited-member du P90 {res[f'PCG{k} from zero'][1]:.4f}", flush=True)
json.dump(res, open(sys.argv[1], "w"), indent=1)
