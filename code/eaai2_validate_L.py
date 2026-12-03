"""EAAI v2 validation and checkpoint selection (new file; eaai_validate_L.py is NOT edited; same definitions).

VAL (identical definition to v1): moving-load envelope over both sweeps (sw_patch + sw_axle2 = 40 positions), state 'edit';
U_env = per-member max over the 40 positions (FE and prediction separately, after recovering every case's utilisation);
env_gn = max over envelope-governing members (U_FE_env >= 0.5 max) of |U_pred_env - U_FE_env| / max U_FE_env; P90 over the
homog structures (homog_all) and over the het structures (het_all); VAL = (homog_all + het_all) / 2. Selection: minimum VAL,
ties -> earlier step; extension_eligible = selected checkpoint strictly after the 90 % checkpoint.
v2 options (defaults from the run's record; --util / --members / --dir override):
  --util code|true      utilisation definition (v1: code)
  --members all|main    governing set / normaliser restricted to main members (ds2_main_*) for VAL and every gn (v1: all)
  --dir                 development pickles (v1: pilot_L/multiload; ds2: eaai_v2/data/dev, built by eaai2_build_dev_L.py)
Additional summaries (not used for selection): envelope over dead + sweeps (env_dl_sw_both), per-kind case P90 for every kind
in the data (incl. dead, d13_*, hl93_service / hl93_strength), and transverse members (tr_*: max |dU| over transverse members
/ max main U_FE, P90; transverse U_FE level with / without the analytic own-span correction ds2_Mcorr).
Prediction: direct for L, N, F, G, S; superposition for U, J over eaai2_loads_L.eval_unit_nodes (v1 loadable nodes first,
then every further loaded node).

  python code/eaai2_validate_L.py --run eaai_v2/checkpoints/<run>
  python code/eaai2_validate_L.py --model L --ckpt A.pt [...] --out x.json [--util code --members all --dir pilot_L/multiload]
"""
import argparse, glob, json, os, pickle, re, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import eaai2_common_L as EC  # noqa: E402
import eaai2_evalcore_L as C  # noqa: E402

SWEEP_KINDS = ("sw_patch", "sw_axle2")
VAL_N_DS2 = 100      # ds2 validation subset: first 100 of the 400 development structures per (set, family) = v1's size
ENVS = {"sw_both": SWEEP_KINDS, "sw_patch": ("sw_patch",), "sw_axle2": ("sw_axle2",), "dl_sw_both": ("dl_sw_patch", "dl_sw_axle2")}


class Evaluator:
    def __init__(self, device="cpu", threads=4, data_dir=None, n_graphs=None, util="code", members="all", sealed=False, root=None):
        C.init(util, device, threads); self.torch = C.torch; self.device = device; self.util_mode = util; self.members = members
        import eaai2_loads_L as V2
        self.sets = []; t0 = time.time(); data_dir = data_dir or EC.V1_DEV; self.data_dir = data_dir
        for path in sorted(glob.glob(f"{data_dir}/test_*.pkl")):
            C.guard(path, sealed)
            name = os.path.basename(path)[5:-4]; D = pickle.load(open(path, "rb")); G_ = []; ew = D["meta"].get("edit_w", "sqrt2")
            for G in D["graphs"][:n_graphs]:
                b = C.load_npz(C.resolve_file(G["file"], root, sealed)); be = C.edited(b, G["e"], ew)
                S = G["states"]["edit"]; kinds = np.array(G["kinds"])
                uF = C.util_batch(be, self.torch.tensor(S["tN"]).double(), self.torch.tensor(S["qb"]).double())    # (C, Mb + Mt)
                ld = V2.eval_unit_nodes(b, C.deck(b), S["Fz"])
                mk = b.main if (members == "main" and getattr(b, "main", None) is not None) else None
                if members == "main" and mk is None: raise SystemExit(f"--members main but {G['file']} has no ds2_main_* mask")
                tr = b.trans if (getattr(b, "trans", None) is not None and float(b.trans.sum()) > 0) else None
                du = None
                if tr is not None:
                    du = self.torch.zeros_like(uF)
                    for k, p in enumerate(G["params"]):
                        d_ = C.mcorr_du(b, be, V2.mcorr_fac(p))
                        if d_ is not None: du[k] = d_
                G_.append(dict(file=G["file"], s=be, b=b, Fz=S["Fz"], kinds=kinds, uF=uF, ld=ld, mask=mk, tr=tr, du=du))
            self.sets.append((name, G_))
        self.load_s = time.time() - t0

    def evaluate(self, m, superpose):
        torch = self.torch; m.eval(); out = {}; t0 = time.time()
        P = C.Predictor.__new__(C.Predictor); P.m = m; P.route = "super" if superpose else "direct"; P.device = self.device
        for name, G_ in self.sets:
            rows = []
            for G in G_:
                tN, qb = P.predict(G["s"], G["Fz"], G["ld"]); kinds = G["kinds"]; mk = G["mask"]
                uP = C.util_batch(G["s"], tN, qb); uF = G["uF"]; r = {}
                for env, kk in ENVS.items():
                    if not all(x in kinds for x in kk): continue
                    ii = np.flatnonzero(np.isin(kinds, kk))
                    EF = uF[ii].max(0).values; EP = uP[ii].max(0).values
                    r["env_" + env] = C.gn(EP, EF, mk)
                    if G["tr"] is not None:
                        Mm = float((EF * mk).max()) if mk is not None else float(EF.max()); t = G["tr"] > 0
                        r["tr_env_" + env] = float((EP - EF).abs()[t].max() / Mm)
                g_all = C.gn_batch(uP, uF, mk)
                for kd in np.unique(kinds):
                    r["case_" + kd] = list(g_all[kinds == kd])
                if G["tr"] is not None:
                    t = G["tr"] > 0; Mm = (uF * mk).max(1).values if mk is not None else uF.max(1).values
                    r["tr_case"] = dict(err=((uP - uF).abs()[:, t].max(1).values / Mm).tolist(), level=(uF[:, t].max(1).values / Mm).tolist(),
                                        level_corr=((uF + G["du"])[:, t].max(1).values / Mm).tolist(), kinds=list(kinds))
                rows.append(r)
            out[name] = rows
        summ = {}
        for grp in [n for n, _ in self.sets] + ["homog_all", "het_all"]:
            R = out[grp] if grp in out else [r for n, rr in out.items() if n.startswith(grp.split("_")[0] + "_") for r in rr]
            if not R: continue
            s = {}
            for k in ["env_" + e for e in ENVS] + ["tr_env_" + e for e in ENVS]:
                v = [r[k] for r in R if k in r]
                if v: s[k] = float(np.quantile(v, .9))
            for kd in sorted({k for r in R for k in r if k.startswith("case_")}):
                s[kd + "_P90"] = float(np.quantile(np.concatenate([r[kd] for r in R if kd in r]), .9))
            T = [r["tr_case"] for r in R if "tr_case" in r]
            if T:
                for kd in sorted({k for t in T for k in t["kinds"]}):
                    e = np.concatenate([[x for x, kk in zip(t["err"], t["kinds"]) if kk == kd] for t in T])
                    lv = np.concatenate([[x for x, kk in zip(t["level"], t["kinds"]) if kk == kd] for t in T])
                    lc = np.concatenate([[x for x, kk in zip(t["level_corr"], t["kinds"]) if kk == kd] for t in T])
                    s[f"tr_case_{kd}"] = dict(err_P90=float(np.quantile(e, .9)), level_median=float(np.median(lv)), level_corr_median=float(np.median(lc)))
            s["n"] = len(R); summ[grp] = s
        val = 0.5 * (summ["homog_all"]["env_sw_both"] + summ["het_all"]["env_sw_both"]) if "homog_all" in summ and "het_all" in summ else None
        return dict(val=val, summary=summ, eval_s=time.time() - t0)


def load_model(model, ckpt, g_moment, device):
    import torch
    m = EC.build_model(model, g_moment); m.load_state_dict(torch.load(ckpt, map_location="cpu")); return m.to(device).eval()


def step_of(p):
    mm = re.search(r"_pct(\d+)_step(\d+)\.pt$", p)
    return (int(mm.group(2)), int(mm.group(1))) if mm else (None, None)


def validate_ckpts(model, cks, g_moment, ev, device, total=None):
    sup = EC.MODELS[model]["superpose"]; curve = []
    for p in cks:
        m = load_model(model, p, g_moment, device); r = ev.evaluate(m, sup); st, pct = step_of(p)
        if st is None and total and os.path.basename(p).startswith("model_"): st, pct = total, 100
        c = dict(ckpt=p, sha256=EC.sha256_file(p), step=st, pct=pct, homog_all=r["summary"].get("homog_all", {}).get("env_sw_both"),
                 het_all=r["summary"].get("het_all", {}).get("env_sw_both"), val=r["val"], summary=r["summary"], eval_s=r["eval_s"])
        curve.append(c); print(f"{os.path.basename(p)}: homog {c['homog_all']} het {c['het_all']} VAL {c['val']} ({r['eval_s']:.0f}s)", flush=True)
    ok = [c for c in curve if c["val"] is not None]
    best = min(ok, key=lambda c: (c["val"], c["step"] if c["step"] is not None else 1 << 60)) if ok else None
    elig = None
    if best is not None and best["step"] is not None and total:
        elig = best["step"] > int(0.9 * total + 0.5)
    return dict(model=model, superpose=sup, g_moment=g_moment if model == "G" else None, device=device, util=ev.util_mode, members=ev.members,
                data_dir=ev.data_dir, metric="VAL = mean(homog_all, het_all) of env_sw_both P90, state edit" + (" (main members)" if ev.members == "main" else ""),
                curve=curve, selected=best and dict(ckpt=best["ckpt"], sha256=best["sha256"], step=best["step"], pct=best["pct"], val=best["val"]),
                total_steps=total, extension_eligible=elig, n_graphs=sum(len(g) for _, g in ev.sets), time=EC.now(), code_sha256=EC.code_hashes())


def run_settings(run):
    rec = json.load(open(os.path.join(run, "run_record.json"))); at = rec["attempts"][-1]; sw = at.get("v2_switches") or {}
    prof = at.get("profile", "v1")
    v1 = prof == "v1" and sw.get("util", "code") == "code"
    return rec, at, dict(util=sw.get("util", "code"), members=sw.get("metric_members", "all"), dir=EC.V1_DEV if v1 else EC.V2_DEV,
                         n_graphs=None if v1 else VAL_N_DS2)


def thin(cks, max_ckpts):
    """Smoke tests only: keep the first and the last checkpoints (max_ckpts >= 2); 0 = all (formal default)."""
    if not max_ckpts or len(cks) <= max_ckpts: return cks
    return cks[:max_ckpts - 1] + cks[-1:]


def validate_run(run, ev, device, out=None, outdir=None, max_ckpts=0):
    rec, at, _ = run_settings(run)
    model, gm = at["model"], at.get("g_moment") or "sqrt_rin"
    cks = sorted(glob.glob(os.path.join(run, "ckpt_*_pct*_step*.pt")), key=lambda p: step_of(p)[0])
    if not cks: cks = sorted(glob.glob(os.path.join(run, "model_*.pt")))
    cks = thin(cks, max_ckpts)
    dr = os.path.join(run, "data_record.json"); total = json.load(open(dr))["total_steps"] if os.path.exists(dr) else None
    res = validate_ckpts(model, cks, gm, ev, device, total); res.update(run=run, run_status=rec.get("status"))
    out = out or os.path.join(run, "validation.json"); json.dump(res, open(out, "w"), indent=1)
    rid = os.path.basename(os.path.normpath(run)); od = outdir or os.path.join(EC.EAAI2, "results", "validation"); os.makedirs(od, exist_ok=True)
    json.dump(res, open(f"{od}/val_{rid}.json", "w"), indent=1)
    with open(f"{od}/val_{rid}.csv", "w") as f:
        f.write("ckpt,step,pct,homog_all,het_all,val\n")
        for c in res["curve"]: f.write(f"{os.path.basename(c['ckpt'])},{c['step']},{c['pct']},{c['homog_all']},{c['het_all']},{c['val']}\n")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default=""); ap.add_argument("--model", default=""); ap.add_argument("--ckpt", nargs="*", default=[])
    ap.add_argument("--out", default=""); ap.add_argument("--device", default="cpu"); ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--n_graphs", type=int, default=None); ap.add_argument("--dir", default=None); ap.add_argument("--g_moment", default="sqrt_rin")
    ap.add_argument("--util", default=None, choices=[None, "code", "true"]); ap.add_argument("--members", default=None, choices=[None, "all", "main"])
    ap.add_argument("--root", default=None, help="remap structure paths recorded under /home/kewei/FEA"); ap.add_argument("--outdir", default=None)
    ap.add_argument("--max_ckpts", type=int, default=0, help="smoke tests only: validate the first max_ckpts-1 and the last checkpoint")
    A = ap.parse_args()
    st = run_settings(A.run)[2] if A.run else dict(util="code", members="all", dir=EC.V1_DEV, n_graphs=None)
    util, members, ddir = A.util or st["util"], A.members or st["members"], A.dir or st["dir"]
    ev = Evaluator(A.device, A.threads, ddir, A.n_graphs if A.n_graphs is not None else st["n_graphs"], util, members, root=A.root)
    print(f"validation data loaded ({ev.load_s:.0f}s): {ddir}, util {util}, members {members}", flush=True)
    if A.run:
        validate_run(A.run, ev, A.device, A.out or None, A.outdir, A.max_ckpts)
    else:
        res = validate_ckpts(A.model, A.ckpt, A.g_moment, ev, A.device)
        if A.out: json.dump(res, open(A.out, "w"), indent=1)
