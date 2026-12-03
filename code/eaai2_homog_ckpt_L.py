"""Degree-1 homogeneity of the SELECTED checkpoints in the load (FREEZE_CHECKLIST_v2 item D; new file, 2026-11-23).
DEVELOPMENT data only (eaai_v2/data/dev; no sealed path, eaai2_common_L.guard_v2 unchanged).

For every run of a freeze list (draft or approved file given by --freeze) whose label is in the risk-evaluation list
(eaai2_final_L.RISK_LABELS, or --labels), the selected checkpoint is rebuilt exactly as for prediction
(eaai2_posttrain_L.build + eaai2_evalcore_L.Predictor) and evaluated on the first --n structures of every development pickle
(edit state, the first --cases stored load cases):
    err(a) = max |f(a F) - a f(F)| / max |f(a F)|     for a in (0.37, 2.9), truss forces and beam basic forces together
    add    = max |f(F1 + F2) - f(F1) - f(F2)| / max |f(F1 + F2)|   (additivity; reported, not required by the triage rule)
Superposition-route models (U, J) are linear in the load by construction (the prediction is a load-weighted sum of unit-load
responses); they are listed as such and not evaluated.

  python code/eaai2_homog_ckpt_L.py --freeze eaai_v2/protocol/FREEZE_v2_DRAFT_20261122.json --out eaai_v2/checks/homog_selected_20261123.json
"""
import argparse, glob, json, os, pickle, sys
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import eaai2_common_L as EC  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--freeze", required=True); ap.add_argument("--out", required=True); ap.add_argument("--labels", default="")
    ap.add_argument("--n", type=int, default=2); ap.add_argument("--cases", type=int, default=6); ap.add_argument("--threads", type=int, default=4)
    A = ap.parse_args(); EC.guard_v2(A.out)
    import eaai2_final_L as FL, eaai2_predictx_L as PXX, eaai2_evalcore_L as C
    PT = PXX.PT; F = json.load(open(A.freeze)); runs = [r["run"] for r in F["runs"]]; PXX.register(runs); sel = PT.selection(runs)
    want = [x for x in A.labels.split(",") if x] or FL.RISK_LABELS
    C.init("true", "cpu", A.threads); torch = C.torch; S = []
    for pk in sorted(glob.glob(os.path.join(EC.V2_DEV, "test_*.pkl"))):
        D = pickle.load(open(C.guard(pk), "rb")); ew = D["meta"].get("edit_w", "sqrt2")
        for g in D["graphs"][:A.n]:
            b = C.load_npz(C.resolve_file(g["file"], None)); s = C.edited(b, g["e"], ew)
            S.append((os.path.basename(pk), s, np.asarray(g["states"]["edit"]["Fz"], dtype=np.float64)[:A.cases]))
    out = dict(doc=__doc__, freeze=os.path.abspath(A.freeze), freeze_sha256=EC.sha256_file(A.freeze), n_structures=len(S), cases=A.cases, per_run={})
    cat = lambda o: torch.cat([o[0].reshape(len(o[0]), -1), o[1].reshape(len(o[1]), -1)], 1)
    for r in sel:
        if r["label"] not in want: continue
        key = f"{r['label']}:{r['seed']}"
        if EC.MODELS[r["model"]]["superpose"]:
            out["per_run"][key] = dict(route="super", note="linear by construction (superposition of unit-load responses)"); print(key, "superposition", flush=True); continue
        assert r["sha_ok"]; P = C.Predictor(r["model"], r["selected"]["ckpt"], g_moment=r["g_moment"], model=PT.build(r)); e = {0.37: [], 2.9: []}; add = []
        for _, s, Fz in S:
            y = cat(P.predict(s, Fz))
            for a in e:
                ya = cat(P.predict(s, a * Fz)); e[a].append(float((ya - a * y).abs().max() / ya.abs().max()))
            y12 = cat(P.predict(s, Fz[:-1] + Fz[1:])); add.append(float((y12 - y[:-1] - y[1:]).abs().max() / y12.abs().max()))
        out["per_run"][key] = dict(route="direct", ckpt=r["selected"]["ckpt"], ckpt_sha256=r["selected"]["sha256"], homog_max={str(a): max(v) for a, v in e.items()},
                                   homog_median={str(a): float(np.median(v)) for a, v in e.items()}, additivity_max=max(add), additivity_median=float(np.median(add)))
        print(key, {a: f"{max(v):.1e}" for a, v in e.items()}, f"additivity {max(add):.1e}", flush=True)
        json.dump(out, open(A.out, "w"), indent=1)
    json.dump(out, open(A.out, "w"), indent=1); print("saved", A.out)


if __name__ == "__main__":
    main()
