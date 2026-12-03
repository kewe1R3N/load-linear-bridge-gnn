"""EAAI v2 post-training rehearsal pipeline on DEVELOPMENT data only (new file). One command:

  python code/eaai2_posttrain_L.py --runs RUNLIST --out eaai_v2/results/posttrain_dev [--device cuda] [--max_graphs N]

RUNLIST: text file (one run directory per line, '#' comments) or comma list. Steps (each writes into --out):
  1. selection table   per run: label, model, sampler, seed, status, selected checkpoint (validation.json: path, SHA-256 re-checked
                       on disk, step, pct, VAL, extension_eligible)                         -> selection.json / .md
  2. predictions       eaai2_predict_L (in-process) of every selected checkpoint on the development set (default eaai_v2/data/dev,
                       all 400 structures per set and family unless --max_graphs), --util from the run record, states --states,
                       ablations rebuilt from abl_meta.json; reused if the file exists with the same checkpoint SHA-256
                                                                                             -> predictions/<label>_s<seed>.npz
  3. endpoint tables   eaai2_metrics_L --members main: primary env_sw_both P90 and the pre-declared secondary endpoints
                       (dead + live sweep envelope; worst-of-kind P90 for random axles / patch / dead + live / full, one-sided,
                       offset, HL-93 service, HL-93 Strength I) per model x seed and the mean over seeds, edit state,
                       homog_all / het_all and per family                                    -> metrics.json, endpoints.json
  4. paired statistics eaai2_stats_L (v1 bootstrap code): per-seed and mean-over-seeds differences with 95 % intervals for the
                       protocol comparisons present in the run list (L-N primary; L-Jft, L-U, L-Lloc, L-Lglob, Lutil-L,
                       L-L_R0, L-L_R1, L-Jscr, L-F, L-G, L-S)                                -> stats.json
                       + eaai2_paired_dev_L (structure-level paired table, ref L)           -> paired/
  5. risk rehearsal    eaai2_risk_L --dev_split (simulated test = structure index [0, 200), calibration = [250, 400) per
                       (set, family); with --max_graphs the split is scaled to the available indices)    -> risk.json
  6. summary           SUMMARY.md (selection, primary table, secondary table, comparisons, risk headline numbers)
Model labels from run directory names: L_R2 -> L, N_R2 -> N, U_unit -> U, Jft_R2 -> Jft, ablm_local_R2 -> Lloc, ablm_global_R2 ->
Lglob, L_R2 + lwutil -> Lutil, J_R0 -> Jscr, L_R0 / L_R1 -> L_R0 / L_R1, F_R2 -> F, S_R2 -> S, G -> G; 150-epoch extension runs get
the suffix _e150 and are reported next to their 75-epoch parents (both runs reported, ENDPOINTS_v2 §8).
Everything here is EXPLORATORY development evaluation; the sealed final test is not touched (no --sealed option exists here).
Testing options: --max_graphs N (first N structures per pickle), --use_last (use the run's last checkpoint instead of the
selected one; only for smoke runs whose selected file was deleted), --skip_predict.
"""
import argparse, glob, json, os, re, subprocess, sys, time, types
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); Y2R = os.path.dirname(HERE); sys.path.insert(0, HERE)
import eaai2_common_L as EC  # noqa: E402

BASE_LABEL = {"L_R2": "L", "N_R2": "N", "U_unit": "U", "Jft_R2": "Jft", "ablm_local_R2": "Lloc", "ablm_global_R2": "Lglob", "J_R0": "Jscr",
              "L_R0": "L_R0", "L_R1": "L_R1", "F_R2": "F", "S_R2": "S", "J_R2": "J"}
SMOKE_LABEL = {"J": "Jft", "ablm_local": "Lloc", "ablm_global": "Lglob", "L_lwutil": "Lutil"}
COMPARE = ["L-N", "L-Jft", "L-U", "L-Lloc", "L-Lglob", "Lutil-L", "L-L_R0", "L-L_R1", "L-Jscr", "L-F", "L-G", "L-S"]
SECONDARY = [("env_dl_sw_both", "dead + live sweep envelope"), ("rand_axles", "random axles"), ("rand_patch", "random patch"),
             ("rand_deadlive", "dead + live"), ("rand_full", "full"), ("ch_oneside", "one-sided"), ("ch_offset", "offset"),
             ("hl93_service", "HL-93 service"), ("hl93_strength", "HL-93 Strength I")]
GROUPS = ["homog_all", "het_all", "homog_arch", "homog_girder", "homog_vierendeel", "het_arch", "het_girder", "het_vierendeel"]


def label_of(run):
    rid = os.path.basename(os.path.normpath(run))
    m = re.match(r"^(?P<base>.+?)_e(?P<ep>\d+)_(?:lr[\d.]+|sel)(?:_(?P<gm>sqrt_rin|lumped))?(?:_(?P<tag>[a-z]+))?_s(?P<seed>\d+)$", rid)
    if not m: return SMOKE_LABEL.get(rid, rid)
    base = m.group("base"); lab = "G" if base.startswith("G_") else BASE_LABEL.get(base, base)
    if m.group("tag") == "lwutil": lab = "Lutil"
    if m.group("ep") == "150": lab += "_e150"
    return lab


def selection(runs, use_last=False):
    rows = []
    for run in runs:
        rec = json.load(open(os.path.join(run, "run_record.json"))); at = rec["attempts"][-1]
        V = json.load(open(os.path.join(run, "validation.json"))); sel = dict(V["selected"]) if V.get("selected") else None
        if use_last:
            cks = sorted(glob.glob(os.path.join(run, "ckpt_*_pct*_step*.pt")), key=lambda p: int(re.search(r"_step(\d+)", p).group(1)))
            sel = dict(ckpt=cks[-1], sha256=EC.sha256_file(cks[-1]), step=None, pct=100, val=None, note="--use_last (test only)")
        ok = sel is not None and os.path.exists(sel["ckpt"]) and EC.sha256_file(sel["ckpt"]) == sel["sha256"]
        am = os.path.join(run, "abl_meta.json")
        rows.append(dict(run=run, label=label_of(run), model=at["model"], sampler=at.get("sampler"), seed=at.get("seed"), status=rec.get("status"),
                         util=(at.get("v2_switches") or {}).get("util", "code"), g_moment=at.get("g_moment") or "sqrt_rin",
                         ablation=json.load(open(am)) if os.path.exists(am) else None, selected=sel, sha_ok=ok,
                         extension_eligible=V.get("extension_eligible"), val_members=V.get("members"), val_util=V.get("util")))
    return rows


def build(row):
    import torch
    if row["ablation"]:
        import abl14_models_L as AB, abl14m_models_L as ABM
        a = row["ablation"]; m = ABM.GNNLoadLinAblM(d=256, ablate=a["ablate"]) if a["matched"] else AB.GNNLoadLinAbl(d=256, ablate=a["ablate"])
    else:
        m = EC.build_model(row["model"], row["g_moment"])
    m.load_state_dict(torch.load(row["selected"]["ckpt"], map_location="cpu")); return m


def predict_all(rows, out, dev, device, states, max_graphs, threads):
    import eaai2_predict_L as PR, eaai2_evalcore_L as C
    utils = {r["util"] for r in rows}; assert len(utils) == 1, f"mixed --util in one run list: {utils}"
    os.makedirs(os.path.join(out, "predictions"), exist_ok=True); paths = {}
    for r in rows:
        p = os.path.join(out, "predictions", f"{r['label']}_s{r['seed']}.npz"); paths[(r["label"], r["seed"])] = p
        if os.path.exists(p) and json.loads(str(np.load(p)["meta_json"]))["ckpt_sha256"] == r["selected"]["sha256"]:
            print("reuse", p, flush=True); continue
        A = types.SimpleNamespace(kind=r["model"], ckpt=r["selected"]["ckpt"], data=[dev], out=p, root=None, states=states, single=1, route="",
                                  util=r["util"], g_moment=r["g_moment"], threads=threads, device=device, sealed=False, smoke=False, max_graphs=max_graphs or 0)
        rr = C.RunRecord(PR.__file__, A); t0 = time.time()
        C.run_guarded(rr, lambda: PR.main(A, C, rr, model=build(r))); print(f"predicted {r['label']} s{r['seed']} ({time.time() - t0:.0f}s)", flush=True)
    return paths


def endpoint_tables(M):
    """From eaai2_metrics_L output: per model -> per seed and mean; primary + secondary; edit state."""
    T = {}
    for key, pf in M["per_file"].items():
        lab, seed = key.split(":"); S = pf["summary"].get("edit", {})
        for g in GROUPS:
            if g not in S: continue
            r = S[g]; d = T.setdefault(lab, {}).setdefault(g, {})
            d.setdefault("env_sw_both", {})[seed] = r.get("env_sw_both", {}).get("P90")
            for k, _ in SECONDARY:
                v = r.get(k, {}).get("P90") if k.startswith("env_") else r.get(k, {}).get("P90_graph_worst")
                d.setdefault(k, {})[seed] = v
    for lab in T:
        for g in T[lab]:
            for k, v in T[lab][g].items():
                vals = [x for x in v.values() if x is not None]; v["mean"] = float(np.mean(vals)) if vals else None
    return T


def fmt(x): return "–" if x is None else f"{x:.4f}"


def summary_md(out, sel, T, ST, RK, args):
    L = [f"# Post-training development evaluation (EXPLORATORY, development data only)\n",
         f"Generated {EC.now()} by `code/eaai2_posttrain_L.py`; runs: {len(sel)}; development set `{args.dev}`"
         + (f" (first {args.max_graphs} structures per set and family)" if args.max_graphs else " (all 400 per set and family)") + f"; states {args.states}.",
         "Utilisation with true moduli; governing set = main members; edit state. Values are P90 over structures. "
         "Secondary random / challenge / HL-93 values: per structure the worst case of the kind. Development results are not endpoints of the protocol.\n",
         "## 1. Checkpoint selection\n", "| label | seed | model | sampler | status | selected | pct | VAL | SHA ok | ext. eligible |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in sel:
        s = r["selected"] or {}
        L.append(f"| {r['label']} | {r['seed']} | {r['model']} | {r['sampler']} | {r['status']} | {os.path.basename(s.get('ckpt', '–'))} | {s.get('pct')} | {fmt(s.get('val'))} | {r['sha_ok']} | {r['extension_eligible']} |")
    models = list(T)
    for title, keys in (("2. Primary endpoint quantity: live sweep envelope (env_sw_both)", [("env_sw_both", "envelope")]), ("3. Pre-declared secondary quantities", SECONDARY)):
        L += [f"\n## {title}\n"]
        for k, name in keys:
            L += [f"\n**{name}** (`{k}`): per seed / mean\n", "| model | " + " | ".join(GROUPS) + " |", "|---|" + "---|" * len(GROUPS)]
            for m in models:
                cells = []
                for g in GROUPS:
                    d = T[m].get(g, {}).get(k)
                    cells.append("–" if not d else " / ".join(fmt(d[s]) for s in sorted(x for x in d if x != "mean")) + f" (**{fmt(d['mean'])}**)")
                L.append(f"| {m} | " + " | ".join(cells) + " |")
    L += ["\n## 4. Paired comparisons (eaai2_stats_L, base-geometry bootstrap; mean over paired seeds; 95 % interval)\n",
          "| metric | group | comparison | seeds | diff (A - B) | 95 % CI | rel. reduction |", "|---|---|---|---|---|---|---|"]
    for met, mo in ST["metrics"].items():
        for g in ("homog_all", "het_all"):
            for c, d in mo.get(g, {}).get("compare", {}).items():
                v = d.get("mean_over_seeds")
                if v: L.append(f"| {met} | {g} | {c} | {','.join(d['paired_seeds'])} | {v['diff']:+.4f} | [{v['diff_ci95'][0]:+.4f}, {v['diff_ci95'][1]:+.4f}] | {v['rel_reduction']:+.3f} |")
    L += ["\n## 5. Risk-acceptance rehearsal (simulated test / calibration split of development structures; FS, alpha 0.05, floor on)\n",
          "| run | score | n test / cal | realised miss (all) | accept @ L 0.95 | accept @ L 1.02 (missed exceedance) | G miss |", "|---|---|---|---|---|---|---|"]
    for lab, o in RK["per_run"].items():
        for sc in ("envelope", "dl_envelope", "hl93_strength", "single"):
            if sc not in o: continue
            d = o[sc]["schemes"]["FS"]["0.05"]
            L.append(f"| {lab} | {sc} | {o['n_test']} / {o['n_cal']} | {d['realised']['all']['miss']:.3f} | {d['efficiency']['0.95']['all']['accept']:.3f} | "
                     f"{d['efficiency']['1.02']['all']['accept']:.3f} | {o[sc]['schemes']['G']['0.05']['realised']['all']['miss']:.3f} |")
    L += ["\nFiles: selection.json, metrics.json, endpoints.json, stats.json, paired/, risk.json, predictions/."]
    open(os.path.join(out, "SUMMARY.md"), "w").write("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True); ap.add_argument("--out", default=os.path.join(EC.EAAI2, "results", "posttrain_dev"))
    ap.add_argument("--dev", default=EC.V2_DEV); ap.add_argument("--device", default="cpu"); ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--states", default="edit,base"); ap.add_argument("--max_graphs", type=int, default=0); ap.add_argument("--use_last", action="store_true")
    ap.add_argument("--skip_predict", action="store_true"); ap.add_argument("--nboot", type=int, default=2000)
    ap.add_argument("--risk_split", default="", help="override the simulated test / cal index ranges 't0:t1,c0:c1' (default 0:200,250:400)")
    A = ap.parse_args(); t0 = time.time(); os.makedirs(A.out, exist_ok=True)
    import eaai2_freeze_L as FR
    runs = FR.read_runs(A.runs); sel = selection(runs, A.use_last)
    json.dump(sel, open(os.path.join(A.out, "selection.json"), "w"), indent=1)
    bad = [r["run"] for r in sel if not r["sha_ok"]]
    if bad: raise SystemExit(f"selected checkpoint missing or hash mismatch: {bad}")
    labs = [(r["label"], r["seed"]) for r in sel]; assert len(set(labs)) == len(labs), f"duplicate label/seed: {labs}"
    paths = predict_all(sel, A.out, A.dev, A.device, A.states, A.max_graphs, A.threads) if not A.skip_predict else \
        {(r["label"], r["seed"]): os.path.join(A.out, "predictions", f"{r['label']}_s{r['seed']}.npz") for r in sel}
    specs = [f"{lab}:{seed}={p}" for (lab, seed), p in paths.items()]
    py = sys.executable; env = dict(os.environ, CUDA_VISIBLE_DEVICES=os.environ.get("CUDA_VISIBLE_DEVICES", "") if A.device == "cpu" else os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
    subprocess.run([py, f"{HERE}/eaai2_metrics_L.py", "--pred", *specs, "--out", os.path.join(A.out, "metrics.json"), "--members", "main", "--quiet"], check=True, env=env)
    M = json.load(open(os.path.join(A.out, "metrics.json"))); T = endpoint_tables(M); json.dump(T, open(os.path.join(A.out, "endpoints.json"), "w"), indent=1)
    import eaai2_stats_L as ST
    present = {l for l, _ in labs}; comps = [c for c in COMPARE if set(c.split("-")) <= present]
    comps += [f"{l}-{l[:-5]}" for l in present if l.endswith("_e150") and l[:-5] in present]
    S = ST.run_stats([(l, str(s), p) for (l, s), p in paths.items()], comps, list(ST.DEFAULT_METRICS), GROUPS, nboot=A.nboot)
    json.dump(S, open(os.path.join(A.out, "stats.json"), "w"), indent=1)
    if "L" in present and len(present) > 1:
        subprocess.run([py, f"{HERE}/eaai2_paired_dev_L.py", "--pred", *specs, "--ref", "L", "--vs", ",".join(sorted(present - {"L"})),
                        "--out", os.path.join(A.out, "paired")], check=True, env=env)
    if A.risk_split: split = A.risk_split
    elif A.max_graphs and A.max_graphs < 400:
        n = A.max_graphs; split = f"0:{n // 2},{n // 2}:{n}"
    else: split = "0:200,250:400"
    risk_specs = [f"{lab}:{seed}={p}" for (lab, seed), p in paths.items()]
    subprocess.run([py, f"{HERE}/eaai2_risk_L.py", "--dev_split", split, "--run", *risk_specs, "--out", os.path.join(A.out, "risk.json")], check=True, env=env)
    RK = json.load(open(os.path.join(A.out, "risk.json")))
    summary_md(A.out, sel, T, S, RK, A)
    json.dump(dict(args=vars(A), runs=runs, comparisons=comps, risk_split=split, wall_s=time.time() - t0, time=EC.now(), code_sha256=EC.code_hashes()),
              open(os.path.join(A.out, "posttrain_record.json"), "w"), indent=1, default=str)
    print("done", os.path.join(A.out, "SUMMARY.md"), f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
