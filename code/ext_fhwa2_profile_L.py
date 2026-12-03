import sys, json, numpy as np
sys.path.insert(0, "code"); d = sys.argv[1]; models = sys.argv[2]; sys.argv = ["x"]
import eaai2_common_L as EC, eaai2_evalcore_L as C, eaai2_validate_L as EV
ev = EV.Evaluator("cpu", 3, d, 1, "true", "main"); torch = C.torch; G = ev.sets[0][1][0]
s, uF, mk, kinds = G["s"], G["uF"], G["mask"], G["kinds"]; ii = np.flatnonzero(np.isin(kinds, EV.SWEEP_KINDS)); EF = uF[ii].max(0).values
Mb = s.beam_index.shape[1]; pos = s.pos.numpy(); bi = s.beam_index.numpy(); xm = 0.5 * (pos[bi[0], 0] + pos[bi[1], 0]); ym = 0.5 * (pos[bi[0], 1] + pos[bi[1], 1])
main = np.flatnonzero(mk.numpy()[:Mb] > 0.5); ys = np.unique(np.round(ym[main], 3)); M = float((EF * mk).max()); print("girder lines y", ys, "max FE env", M)
res = {}
for item in models.split(","):
    name, spec = item.split("=", 1); kind, ck = spec.split(":", 1)
    m = EC.build_model(kind, "sqrt_rin"); m.load_state_dict(torch.load(ck, map_location="cpu")); P = C.Predictor.__new__(C.Predictor); P.m = m.eval(); P.route = "direct"; P.device = "cpu"
    t, b = P.forward(s, np.asarray(G["Fz"])[ii]); EP = C.util_batch(s, t, b).max(0).values; print(name, "gn", round(C.gn(EP, EF, mk), 4))
    res[name] = EP
for y in ys:
    e = main[np.abs(ym[main] - y) < 1e-2]; e = e[np.argsort(xm[e])]
    print(f"\nline y={y:.2f}  (x mid | FE env / max | signed error / max per model: {', '.join(res)})")
    for k in e:
        print(f"  x {xm[k]:6.1f} | {float(EF[k]) / M:5.2f} | " + "  ".join(f"{(float(r[k]) - float(EF[k])) / M:+.3f}" for r in res.values()))
