"""EAAI v1.1 validation and checkpoint selection (work package T, spec 3.3). New file.

Validation set: the existing development test sets pilot_L/multiload/test_{homog,het}_{vierendeel,arch,girder}.pkl
(600 structures), state 'edit' (single member I, J x2), FE labels from the pickles.
Validation metric (per checkpoint): moving-load envelope over both sweeps (sw_patch + sw_axle2 = 40 positions):
  U_env = max over the 40 positions, per member (FE and prediction); env_gn = max over envelope-governing members
  (U_FE_env >= 0.5 max) of |U_pred_env - U_FE_env| / max U_FE_env  -- exactly eval_multiload_L.py's 'env_sw_both';
  P90 over the 300 homog structures (homog_all) and over the 300 het structures (het_all); VAL = (homog_all + het_all) / 2.
Prediction: direct (one batched forward over the 50 cases of a structure, as eval_multiload_L / _loadlin / _ngo) for
L, N, F, G, S; superposition for U and J (one batched forward over unit loads -1 N at every loadable deck node, then
q = sum_k (-f_k) q(-e_k) in float64, as eval_multiload_super_L.py). util / load / collate are real_force_L.py's own
(prefix exec, as the existing evaluation scripts do).
Selection: minimum VAL over the run's checkpoints; ties -> the earlier step. extension_eligible = the selected
checkpoint lies in the last 10 % of the steps (i.e. it is the 100 % checkpoint).

  python code/eaai_validate_L.py --run eaai_v1/checkpoints/<run>          (model etc. from <run>/run_record.json)
  python code/eaai_validate_L.py --model L --ckpt A.pt [B.pt ...] --out x.json
  python code/eaai_validate_L.py --consistency                             (spec 3.5: three historical final models)
  options: --device cpu|cuda (default cpu; cuda changes float32 round-off only) --threads 4 --n_graphs N (smoke subset)
           --g_moment sqrt_rin|lumped (G)
"""
import argparse, glob, json, os, pickle, re, sys, time, types

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import eaai_common_L as EC  # noqa: E402

Y2R = EC.Y2R
SWEEP_KINDS = ("sw_patch", "sw_axle2")
HIST = [("L", "pilot_L/loadlin/model_LOADLIN_het_d256_aug3_e75_la1_seed0.pt", "pilot_L/loadlin/eval_LOADLIN_la1.json", None, (0.0271, 0.0574)),
        ("U", "pilot_L/unitload/model_F0_het_d256_aug3_e75_la1unit_lr3e-4_seed0.pt",
         "pilot_L/unitload/evalsuper_model_F0_het_d256_aug3_e75_la1unit_lr3e-4_seed0.json", "super", (0.0397, 0.0727)),
        ("G", "pilot_L/ngo/model_NGO_het_d256_aug3_e75_la1_seed0.pt", "pilot_L/ngo/eval_NGO_la1.json", None, (0.082, 0.131))]


class Evaluator:
    def __init__(self, device="cpu", threads=4, data_dir=None, n_graphs=None):
        if device == "cpu": os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
        src = open(f"{HERE}/real_force_L.py").read().split("\n")
        defs = "\n".join(src[:next(i for i, l in enumerate(src) if l.startswith("t0 = time.time(); train"))]).replace('dev = "cuda"', f'dev = "{device}"')
        argv = sys.argv; sys.argv = ["real_force_L.py", "--out", "/tmp", "--arm", "F0", "--train", "_het", "--d", "256"]
        g = {"__file__": f"{HERE}/real_force_L.py", "__name__": "rfl"}; exec(compile(defs, f"{HERE}/real_force_L.py", "exec"), g); sys.argv = argv
        self.torch, self.util, self.collate, self.load = (g[k] for k in ("torch", "util", "collate", "load"))
        self.torch.set_num_threads(threads); self.device = device
        import loadcases_L as LC
        self.sets = []; t0 = time.time(); data_dir = data_dir or f"{Y2R}/pilot_L/multiload"
        for path in sorted(glob.glob(f"{data_dir}/test_*.pkl")):
            name = os.path.basename(path)[5:-4]; D = pickle.load(open(path, "rb")); G_ = []
            for G in D["graphs"][:n_graphs]:
                b = self.load(G["file"]); be = types.SimpleNamespace(**vars(b))
                for k in ("beam_Iy", "beam_Iz", "beam_J"):
                    v = getattr(b, k).clone(); v[G["e"]] *= 2.0; setattr(be, k, v)
                S = G["states"]["edit"]; kinds = np.array(G["kinds"])
                uF = [self.util(be, self.torch.tensor(S["tN"][k]).double(), self.torch.tensor(S["qb"][k]).double()) for k in range(len(kinds))]
                ld = np.flatnonzero(LC.Deck(b.pos.numpy(), b.bc_mask_dof.numpy()).loadable)
                G_.append(dict(file=G["file"], s=be, Fz=S["Fz"], kinds=kinds, uF=uF, ld=ld))
            self.sets.append((name, G_))
        self.load_s = time.time() - t0

    def _forward(self, m, s, Fz):
        torch = self.torch; items = []
        for fz in Fz:
            c = types.SimpleNamespace(**vars(s)); X = np.zeros((len(fz), 3)); X[:, 2] = fz; c.load_vec = torch.tensor(X); items.append(c)
        with torch.no_grad():
            o = m.forward_all(self.collate(items))
        C, mt, mb = len(items), s.member_index.shape[1], s.beam_index.shape[1]
        return o["truss"].double().cpu().reshape(C, mt), o["beam"].double().cpu().reshape(C, mb, 6)

    def predict(self, m, G, superpose):
        if not superpose:
            return self._forward(m, G["s"], G["Fz"])
        ld = G["ld"]; U = np.zeros((len(ld), G["s"].pos.shape[0])); U[np.arange(len(ld)), ld] = -1.0
        H = self._forward(m, G["s"], U); Fz = np.asarray(G["Fz"], dtype=np.float64)
        assert np.abs(np.delete(Fz, ld, axis=1)).max(initial=0) == 0 and Fz.max() <= 0
        c = self.torch.tensor(-Fz[:, ld])
        return c @ H[0], self.torch.einsum("ck,kbj->cbj", c, H[1])

    @staticmethod
    def gn(uP, uF):
        M = uF.max(); gov = uF >= 0.5 * M; return float((uP - uF).abs()[gov].max() / M)

    def evaluate(self, m, superpose):
        torch = self.torch; m.eval(); out = {}; t0 = time.time()
        for name, G_ in self.sets:
            rows = []
            for G in G_:
                tN, qb = self.predict(m, G, superpose); kinds = G["kinds"]
                uP = [self.util(G["s"], tN[k], qb[k]) for k in range(len(kinds))]; r = {}
                for sw, kk in (("sw_both", SWEEP_KINDS), ("sw_patch", ("sw_patch",)), ("sw_axle2", ("sw_axle2",))):
                    ii = np.flatnonzero(np.isin(kinds, kk))
                    EF = torch.stack([G["uF"][k] for k in ii]).max(0).values; EP = torch.stack([uP[k] for k in ii]).max(0).values
                    r["env_" + sw] = self.gn(EP, EF)
                for kd in np.unique(kinds):
                    r["case_" + kd] = [self.gn(uP[k], G["uF"][k]) for k in np.flatnonzero(kinds == kd)]
                rows.append(r)
            out[name] = rows
        summ = {}
        for grp in [n for n, _ in self.sets] + ["homog_all", "het_all"]:
            R = out[grp] if grp in out else [r for n, rr in out.items() if n.startswith(grp.split("_")[0] + "_") for r in rr]
            if not R: continue
            s = {k: float(np.quantile([r[k] for r in R], .9)) for k in ("env_sw_both", "env_sw_patch", "env_sw_axle2")}
            for kd in sorted({k for r in R for k in r if k.startswith("case_")}):
                s[kd + "_P90"] = float(np.quantile(np.concatenate([r[kd] for r in R]), .9))
            s["n"] = len(R); summ[grp] = s
        val = 0.5 * (summ["homog_all"]["env_sw_both"] + summ["het_all"]["env_sw_both"]) if "homog_all" in summ and "het_all" in summ else None
        return dict(val=val, summary=summ, eval_s=time.time() - t0)


def load_model(model, ckpt, g_moment, device):
    import torch
    m = EC.build_model(model, g_moment); m.load_state_dict(torch.load(ckpt, map_location="cpu")); return m.to(device).eval()


def step_of(p):
    mm = re.search(r"_pct(\d+)_step(\d+)\.pt$", p)
    return (int(mm.group(2)), int(mm.group(1))) if mm else (None, None)


def validate_run(run, ev, device, out=None):
    rec = json.load(open(os.path.join(run, "run_record.json"))); at = rec["attempts"][-1]
    model, gm = at["model"], at.get("g_moment") or "sqrt_rin"
    cks = sorted(glob.glob(os.path.join(run, "ckpt_*_pct*_step*.pt")), key=lambda p: step_of(p)[0])
    if not cks: cks = sorted(glob.glob(os.path.join(run, "model_*.pt")))
    total = json.load(open(os.path.join(run, "data_record.json")))["total_steps"] if os.path.exists(os.path.join(run, "data_record.json")) else None
    res = validate_ckpts(model, cks, gm, ev, device, total)
    res.update(run=run, run_status=rec.get("status"))
    out = out or os.path.join(run, "validation.json")
    json.dump(res, open(out, "w"), indent=1)
    rid = os.path.basename(os.path.normpath(run)); os.makedirs(f"{EC.EAAI}/results/validation", exist_ok=True)
    json.dump(res, open(f"{EC.EAAI}/results/validation/val_{rid}.json", "w"), indent=1)
    with open(f"{EC.EAAI}/results/validation/val_{rid}.csv", "w") as f:
        f.write("ckpt,step,pct,homog_all,het_all,val\n")
        for c in res["curve"]: f.write(f"{os.path.basename(c['ckpt'])},{c['step']},{c['pct']},{c['homog_all']},{c['het_all']},{c['val']}\n")
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        xs = [c["pct"] if c["pct"] is not None else 100 for c in res["curve"]]
        plt.figure(figsize=(5, 3.2))
        for k in ("homog_all", "het_all", "val"): plt.plot(xs, [c[k] for c in res["curve"]], "o-", label=k)
        plt.xlabel("% of total optimiser steps"); plt.ylabel("env sw_both P90 (edit)"); plt.title(rid, fontsize=8); plt.legend(); plt.tight_layout()
        plt.savefig(f"{EC.EAAI}/results/validation/val_{rid}.png", dpi=120); plt.close()
    except Exception as ex:
        print("plot skipped:", ex)
    return res


def validate_ckpts(model, cks, g_moment, ev, device, total=None):
    sup = EC.MODELS[model]["superpose"]; curve = []
    for p in cks:
        m = load_model(model, p, g_moment, device); r = ev.evaluate(m, sup); st, pct = step_of(p)
        if st is None and total and os.path.basename(p).startswith("model_"): st, pct = total, 100     # final model only
        c = dict(ckpt=p, sha256=EC.sha256_file(p), step=st, pct=pct, homog_all=r["summary"].get("homog_all", {}).get("env_sw_both"),
                 het_all=r["summary"].get("het_all", {}).get("env_sw_both"), val=r["val"], summary=r["summary"], eval_s=r["eval_s"])
        curve.append(c); print(f"{os.path.basename(p)}: homog {c['homog_all']} het {c['het_all']} VAL {c['val']} ({r['eval_s']:.0f}s)", flush=True)
    ok = [c for c in curve if c["val"] is not None]
    best = min(ok, key=lambda c: (c["val"], c["step"] if c["step"] is not None else 1 << 60)) if ok else None
    elig = None
    if best is not None and best["step"] is not None and total:
        elig = best["step"] > int(0.9 * total + 0.5)      # strictly after the 90 % checkpoint (i.e. the 100 % one)
    return dict(model=model, superpose=sup, g_moment=g_moment if model == "G" else None, device=device, metric="VAL = mean(homog_all, het_all) of env_sw_both P90, state edit",
                curve=curve, selected=best and dict(ckpt=best["ckpt"], sha256=best["sha256"], step=best["step"], pct=best["pct"], val=best["val"]),
                total_steps=total, extension_eligible=elig, n_graphs=sum(len(g) for _, g in ev.sets), time=EC.now(), code_sha256=EC.code_hashes())


def consistency(ev, device):
    rows = []
    for model, ck, ej, mode, spec in HIST:
        r = validate_ckpts(model, [f"{Y2R}/{ck}"], "sqrt_rin", ev, device)["curve"][0]
        E = json.load(open(f"{Y2R}/{ej}"))["summary"]; E = E[mode] if mode else E
        hist = (E["homog_all"]["edit"]["env_sw_both"]["P90"], E["het_all"]["edit"]["env_sw_both"]["P90"])
        new = (r["homog_all"], r["het_all"])
        rows.append(dict(model=model, ckpt=ck, eval_json=ej, new=new, historical_json=hist, spec_rounded=spec,
                         max_abs_diff_vs_json=max(abs(a - b) for a, b in zip(new, hist)),
                         matches_spec_rounding=all(round(a, len(str(s).split(".")[1])) == s for a, s in zip(new, spec))))
        print(json.dumps(rows[-1]), flush=True)
    out = f"{EC.EAAI}/results/consistency_3_5.json"; os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(dict(device=device, rows=rows, time=EC.now()), open(out, "w"), indent=1); print("saved", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default=""); ap.add_argument("--model", default=""); ap.add_argument("--ckpt", nargs="*", default=[])
    ap.add_argument("--out", default=""); ap.add_argument("--consistency", action="store_true"); ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=4); ap.add_argument("--n_graphs", type=int, default=None); ap.add_argument("--dir", default=None)
    ap.add_argument("--g_moment", default="sqrt_rin")
    A = ap.parse_args()
    ev = Evaluator(A.device, A.threads, A.dir, A.n_graphs); print(f"validation data loaded ({ev.load_s:.0f}s)", flush=True)
    if A.consistency:
        consistency(ev, A.device)
    elif A.run:
        validate_run(A.run, ev, A.device, A.out or None)
    else:
        res = validate_ckpts(A.model, A.ckpt, A.g_moment, ev, A.device)
        if A.out: json.dump(res, open(A.out, "w"), indent=1)
