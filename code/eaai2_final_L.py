"""EAAI v2 FINAL evaluation driver (new file, 2026-11-23; no existing file is edited).

One gated entry point for everything that is computed on the sealed final test / calibration case sets. It only orchestrates
existing, unchanged code:
  predictions   eaai2_predict_L.main (one file per model, seed and case-set pickle), models rebuilt by eaai2_posttrain_L.build
                after the registrations of eaai2_predictx_L.register (T, SD, label Snat)
  per-structure eaai_metrics_L.per_block(Pred2(members='main'), eaai2_metrics_L.ENVS), computed per prediction file and
  tables        concatenated in sorted file-name order (block indices shifted); eaai2_risk_L.rows_from for the risk rows
  statistics    eaai2_stats_L.run_stats / metric_table (paired base-geometry bootstrap, ENDPOINTS_v2 section 6)
  breakdowns    eaai_metrics_L.summarise on the concatenated per-block values (every state, group, case kind, envelope,
                secondary metric, original freeze rule) + the transverse-member table of eaai2_metrics_L.transverse
  decisions     eaai2_decision_L.process_file / group_stats / seed_mean (decision-level measures; all structures)
  risk          eaai2_risk_L.evaluate (= eaai_risk_L.analyse), test rows vs calibration rows of the SAME checkpoint

MODES
  sealed (default)  requires eaai2_freeze_L.require_freeze(): an author-approved eaai_v2/protocol/FREEZE_v2.json whose listed
                    checkpoints all exist with the listed SHA-256. The run list IS the freeze list (no other run can be given),
                    data = eaai_v2/data/sealed/{test,cal}_*.pkl, output = eaai_v2/results/sealed/final_v2/. No path option is
                    accepted. Every prediction additionally passes eaai2_predict_L's own gate (checkpoint listed in the freeze).
                    Both the data and the output directory carry a sealed path marker, so every development script refuses them.
  --rehearsal       development / dry-run data only: --freeze_draft (a non-approved draft, never the gate path), --data_dir,
                    --out are required and must NOT carry a sealed marker (eaai2_common_L.guard_v2 is applied unchanged, so a
                    sealed path cannot be read in this mode). Used to test the whole code path before the freeze.

COMMANDS (--set test | cal where it applies)
  predict   [--part K/N] [--labels a,b] [--states ..] [--device cpu]   default states: test edit,base; cal edit
            default labels: test = every frozen run; cal = the risk models (RISK_BASE, 75 and 150 epochs)
            an existing prediction file is reused only if its checkpoint SHA-256 matches (each frozen checkpoint is predicted once);
            every new file is appended to <out>/prediction_log.jsonl with its SHA-256
  tables    [--workers W] [--labels]    -> <out>/tables_<set>/<label>_s<seed>.pkl
  stats                                 -> <out>/stats_test.json     (comparisons: COMPARE below, fixed before the freeze)
  metrics                               -> <out>/metrics_test.json, endpoints_test.json
  decision  [--workers W]               -> <out>/decision_test.json, decision_test.md
  risk                                  -> <out>/risk.json           (every seed calibrated separately; fresh rng(RISK_SEED) per run)
Fixed settings: members = main, state of the endpoints = edit, 2000 bootstrap replicates, bootstrap seed 20261114 (statistics),
20261113 (risk intervals; eaai2_risk_L default), margin floor on.

Rehearsal-only options: --pred_dirs D1,D2 (read existing development chunk predictions <D>/predictions_chunks/ instead of
<out>/pred_<set>/), --prefix (pickle name prefix in --data_dir), --max_graphs, --rehearsal_split t0:t1,c0:c1 (risk: simulated
test / calibration parts of the SAME table by structure index), --nboot.

  python code/eaai2_final_L.py predict --set test --part 0/4
  python code/eaai2_final_L.py tables --set test ; ... stats ; metrics ; decision ; risk
"""
import argparse, glob, json, os, pickle, sys, time, types
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import eaai2_common_L as EC  # noqa: E402
import eaai2_freeze_L as FR  # noqa: E402
import eaai_metrics_L as EM  # noqa: E402
import eaai2_metrics_L as M2  # noqa: E402

SEALED_DATA = os.path.join(EC.EAAI2, "data", "sealed")
SEALED_OUT = os.path.join(EC.EAAI2, "results", "sealed", "final_v2")
BOOT_SEED, RISK_SEED, NBOOT = 20261114, 20261113, 2000
ORDER = ["L", "Lutil", "L_R1", "L_R0", "N", "N_R0", "T", "F", "U", "Jft", "Jscr", "G", "Lloc", "Lglob", "S", "Snat", "SD"]
ORDER = ORDER + [x + "_e150" for x in ORDER]
RISK_BASE = ("L", "N", "U", "Jft", "Lloc", "Lglob", "Lutil", "G", "F", "S")
RISK_LABELS = [x for x in ORDER if x in RISK_BASE or (x.endswith("_e150") and x[:-5] in RISK_BASE)]
# comparisons A-B (difference A - B; relative reduction = (B - A) / B). PRIMARY first; then the pre-declared secondary list for
# both training lengths (models with one length only are compared with both L lengths); then 150 vs 75 epochs of every model.
PRIMARY = ["L_e150-N_e150", "L-N"]
_SEC = ["L-Jft", "L-U", "L-Lloc", "L-Lglob", "Lutil-L", "L-L_R0", "L-L_R1", "L-Jscr", "L-F", "L-G", "L-S", "L-T", "L-Snat", "L-SD",
        "N-T", "L_R0-N_R0"]
_ONE_LEN = ("Jft", "Jscr", "S", "Snat", "SD")
COMPARE = list(PRIMARY)
for _c in _SEC:
    _a, _b = _c.split("-")
    for _x in (_c, "-".join(s if s in _ONE_LEN else s + "_e150" for s in (_a, _b))):
        if _x not in COMPARE: COMPARE.append(_x)
COMPARE += [f"{x}_e150-{x}" for x in ORDER if not x.endswith("_e150") and x not in _ONE_LEN]


class Ctx:
    pass


def setup(A):
    c = Ctx(); c.rehearsal = bool(A.rehearsal)
    if A.rehearsal:
        assert A.freeze_draft and A.out and (A.data_dir or A.pred_dirs), "--rehearsal needs --freeze_draft, --out and --data_dir or --pred_dirs"
        assert os.path.abspath(A.freeze_draft) != os.path.abspath(FR.FREEZE_PATH), "the rehearsal never reads the gate path"
        for p in [A.out, A.data_dir] + [x for x in A.pred_dirs.split(",") if x]:
            if p: EC.guard_v2(p)                                  # a sealed marker in a rehearsal path is refused
        c.F = json.load(open(A.freeze_draft)); c.sealed = False; c.data = A.data_dir; c.out = A.out
        c.pred_dirs = [x for x in A.pred_dirs.split(",") if x]; c.freeze_file = os.path.abspath(A.freeze_draft)
    else:
        bad = [k for k in ("freeze_draft", "out", "data_dir", "pred_dirs", "prefix", "rehearsal_split") if getattr(A, k)]
        assert not bad and not A.max_graphs and A.nboot == NBOOT, f"sealed mode accepts no rehearsal option: {bad}"
        c.F = FR.require_freeze(); c.sealed = True; c.data = SEALED_DATA; c.out = SEALED_OUT; c.pred_dirs = []
        c.freeze_file = FR.FREEZE_PATH
        g = EC.guard_v2                                           # the gate has passed: paths are read as sealed from here on
        EC.guard_v2 = lambda p, sealed=False: g(p, True)
    c.freeze_sha256 = EC.sha256_file(c.freeze_file); os.makedirs(c.out, exist_ok=True)
    return c


def G(c, path):
    return EC.guard_v2(path, c.sealed)


def selection(c):
    """Selection rows of the frozen runs (eaai2_posttrain_L.selection), checked against the freeze record."""
    import eaai2_predictx_L as PXX
    PT = PXX.PT; runs = [r["run"] for r in c.F["runs"]]; PXX.register(runs); sel = PT.selection(runs)
    for r, f in zip(sel, c.F["runs"]):
        assert r["sha_ok"], f"selected checkpoint missing or changed: {r['run']}"
        assert r["selected"]["sha256"] == f["selected"]["sha256_on_disk"] and os.path.abspath(r["selected"]["ckpt"]) == os.path.abspath(f["selected"]["ckpt"]), r["run"]
        assert "-" not in r["label"], r["label"]
    keys = [(r["label"], r["seed"]) for r in sel]; assert len(set(keys)) == len(keys), "duplicate label / seed in the freeze list"
    return sorted(sel, key=lambda r: (ORDER.index(r["label"]) if r["label"] in ORDER else 999, r["label"], r["seed"])), PT


def pick(sel, labels, default=None):
    want = [x for x in labels.split(",") if x] or default
    if want:
        missing = set(want) - {r["label"] for r in sel}
        assert not ([x for x in labels.split(",") if x] and missing), f"labels not in the freeze list: {missing}"
        sel = [r for r in sel if r["label"] in want]
    return sel


def pickles(c, A):
    fs = sorted(glob.glob(os.path.join(c.data, f"{A.prefix or A.set}_*.pkl")))
    assert len(fs) == 6, f"expected 6 case-set pickles ({A.prefix or A.set}_*.pkl) in {c.data}, found {len(fs)}"
    return [G(c, f) for f in fs]


def pred_files(c, A, r, need=6):
    k = f"{r['label']}_s{r['seed']}"
    dirs = [os.path.join(d, "predictions_chunks") for d in c.pred_dirs] or [os.path.join(c.out, f"pred_{A.set}")]
    for d in dirs:
        fs = sorted(f for f in glob.glob(os.path.join(d, k + "__*.npz")) if not f.endswith(".tmp.npz"))
        if fs:
            assert len(fs) == need, f"{k}: {len(fs)} prediction files in {d}, expected {need}"
            return [G(c, f) for f in fs]
    for d in c.pred_dirs:                                             # rehearsal only: one whole-model development file
        f = os.path.join(d, "predictions", k + ".npz")
        if os.path.exists(f): return [G(c, f)]
    return []


def record(c, A, name, **kw):
    d = os.path.join(c.out, "records"); os.makedirs(d, exist_ok=True)
    code = dict(EC.code_hashes()); code.update({f: EC.sha256_file(os.path.join(HERE, f)) for f in FR.POST_CODE + (
        "eaai2_final_L.py", "eaai2_decision_L.py", "eaai2_predictx_L.py", "eaai2_posttrainx_L.py", "eaai2_gt_validate_L.py", "eaai2_gtmodel_L.py",
        "eaai2_sgdisp_L.py") if os.path.exists(os.path.join(HERE, f))})
    rec = dict(command=name, cmdline=" ".join([sys.executable] + sys.argv), mode="rehearsal" if c.rehearsal else "SEALED", freeze_file=c.freeze_file,
               freeze_sha256=c.freeze_sha256, time=EC.now(), host=os.uname().nodename, code_sha256=code, **kw)
    json.dump(rec, open(os.path.join(d, f"{name}_{time.strftime('%Y%m%dT%H%M%S')}_{os.getpid()}.json"), "w"), indent=1, default=str)


# ------------------------------------------------------------------ predict
def cmd_predict(c, A):
    import eaai2_predict_L as PR, eaai2_evalcore_L as C
    sel, PT = selection(c); rows = pick(sel, A.labels, RISK_LABELS if A.set == "cal" else None)
    k, n = map(int, A.part.split("/")); rows = rows[k::n]; pks = pickles(c, A)
    states = A.states or ("edit,base" if A.set == "test" else "edit")
    d = os.path.join(c.out, f"pred_{A.set}"); os.makedirs(d, exist_ok=True); log = os.path.join(c.out, "prediction_log.jsonl"); done = []
    print("mode", "REHEARSAL" if c.rehearsal else "SEALED", "| set", A.set, "| part", A.part, "| states", states, "|", [(r["label"], r["seed"]) for r in rows], flush=True)
    for r in rows:
        for pk in pks:
            p = os.path.join(d, f"{r['label']}_s{r['seed']}__{os.path.basename(pk)[:-4]}.npz")
            if os.path.exists(p):
                sha = json.loads(str(np.load(p)["meta_json"]))["ckpt_sha256"]
                assert sha == r["selected"]["sha256"], f"{p} exists with another checkpoint: refusing to predict twice"
                print("reuse", p, flush=True); continue
            a = types.SimpleNamespace(kind=r["model"], ckpt=r["selected"]["ckpt"], data=[pk], out=p + ".tmp.npz", root=None, states=states, single=1,
                                      route="", util=r["util"], g_moment=r["g_moment"], threads=A.threads, device=A.device, sealed=c.sealed, smoke=False,
                                      max_graphs=A.max_graphs or 0)
            rr = C.RunRecord(PR.__file__, a); t0 = time.time(); C.run_guarded(rr, lambda: PR.main(a, C, rr, model=PT.build(r)))
            os.replace(p + ".tmp.npz", p)
            e = dict(set=A.set, label=r["label"], seed=r["seed"], run=r["run"], ckpt=r["selected"]["ckpt"], ckpt_sha256=r["selected"]["sha256"],
                     data=pk, data_sha256=EC.sha256_file(pk), out=p, out_sha256=EC.sha256_file(p), states=states, device=A.device, threads=A.threads,
                     wall_s=time.time() - t0, time=EC.now(), mode="rehearsal" if c.rehearsal else "SEALED", freeze_sha256=c.freeze_sha256)
            with open(log, "a") as f: f.write(json.dumps(e) + "\n")
            done.append(p); print(f"predicted {r['label']} s{r['seed']} {os.path.basename(pk)} ({time.time() - t0:.0f}s)", flush=True)
    record(c, A, f"predict_{A.set}", part=A.part, n_new=len(done), states=states, device=A.device); print("part done", A.part, flush=True)


# ------------------------------------------------------------------ per-structure tables
def _table_job(job):
    key, files, out, sealed = job
    import eaai2_risk_L as RK
    t0 = time.time(); bs, env, case, single, fz, rows, edit_main, trans, metas, off = [], None, {}, [], [], [], [], {}, [], 0
    for path in files:
        P = M2.Pred2(EC.guard_v2(path, sealed), "main"); pb = EM.per_block(P, M2.ENVS); metas.append(P.meta)
        env = {k: (env[k] if env else []) + v for k, v in pb["env"].items()}
        for kd, d in pb["case"].items(): case.setdefault(kd, {}).update({i + off: v for i, v in d.items()})
        single += pb["single"]; fz += pb["freeze_single"]; bs.append({k: np.array(v) for k, v in P.b.items()})
        rows += RK.rows_from(P); edit_main += [bool(P.roles(i)[0][int(P.b["e"][i])] == 1) for i in range(P.nb)]
        for i in range(P.nb):                                        # raw values of eaai2_metrics_L.transverse (same formulas)
            if str(P.b["state"][i]) != "edit": continue
            B = EM.Pred.block(P, i); r, uc = P.roles(i); t, mn = r == 2, r == 1
            if not t.any() or not mn.any(): continue
            g = f"{P.b['set'][i]}_all"
            for j, kd in enumerate(B["kinds"]):
                Mm = B["uF"][j][mn].max(); d = trans.setdefault(g, {}).setdefault(str(kd), dict(err=[], lev=[], levc=[]))
                d["err"].append(float(np.abs(B["uP"][j] - B["uF"][j])[t].max() / Mm)); d["lev"].append(float(B["uF"][j][t].max() / Mm))
                d["levc"].append(float((B["uF"][j] + uc[j])[t].max() / Mm))
        off += P.nb; del P, pb
    sh = {m["ckpt_sha256"] for m in metas}; assert len(sh) == 1, f"{key}: prediction files of different checkpoints"
    T = dict(key=key, files=files, files_sha256=[EC.sha256_file(f) for f in files], meta=metas[0], ckpt_sha256=sh.pop(),
             b={k: np.concatenate([b[k] for b in bs]) for k in bs[0]}, pb=dict(env=env, case=case, single=single, freeze_single=fz),
             rows=rows, edit_main=edit_main, trans=trans)
    pickle.dump(T, open(out + ".tmp", "wb"), protocol=4); os.replace(out + ".tmp", out)
    return key, len(edit_main), time.time() - t0


def table_path(c, set_, r):
    return os.path.join(c.out, f"tables_{set_}", f"{r['label']}_s{r['seed']}.pkl")


def cmd_tables(c, A):
    sel, _ = selection(c); rows = pick(sel, A.labels, RISK_LABELS if A.set == "cal" else None)
    os.makedirs(os.path.join(c.out, f"tables_{A.set}"), exist_ok=True); jobs, missing = [], []
    for r in rows:
        fs = pred_files(c, A, r); p = table_path(c, A.set, r)
        if not fs: missing.append(f"{r['label']}_s{r['seed']}"); continue
        assert all(json.loads(str(np.load(f)["meta_json"]))["ckpt_sha256"] == r["selected"]["sha256"] for f in fs), f"{r['label']} s{r['seed']}: prediction of another checkpoint"
        if os.path.exists(p) and pickle.load(open(p, "rb"))["files"] == fs: print("reuse", p, flush=True); continue
        jobs.append((f"{r['label']}_s{r['seed']}", fs, p, c.sealed))
    assert c.rehearsal or not missing, f"predictions missing: {missing}"
    with Pool(A.workers, maxtasksperchild=1) as pool:
        for key, nb, s in pool.imap_unordered(_table_job, jobs): print(f"table {key}: {nb} blocks, {s:.0f}s", flush=True)
    record(c, A, f"tables_{A.set}", n_new=len(jobs), missing=missing)


class Tab:
    """Light stand-in for a prediction file: block arrays + the stored per-block values."""

    def __init__(self, c, path):
        T = pickle.load(open(G(c, path), "rb")); self.path = path; self.T = T; self.b = T["b"]; self.pb = T["pb"]; self.meta = T["meta"]
        self.nb = len(self.b["src"])

    def key(self, i):
        return (str(self.b["src"][i]), int(self.b["gidx"][i]), str(self.b["state"][i]))


def tables(c, set_, labels="", default=None):
    sel, PT = selection(c); out = []
    for r in pick(sel, labels, default):
        p = table_path(c, set_, r)
        if os.path.exists(p): out.append((r, p))
        else: assert c.rehearsal, f"table missing: {p}"
    return out, PT


_per_block = EM.per_block
EM.per_block = lambda P, envelopes=EM.ENVELOPES: P.pb if isinstance(P, Tab) else _per_block(P, envelopes)


# ------------------------------------------------------------------ statistics
def cmd_stats(c, A):
    import eaai2_stats_L as ST
    tabs, PT = tables(c, "test", A.labels); metrics = list(ST.DEFAULT_METRICS); TT = {}
    for r, p in tabs:
        T = Tab(c, p); T.tab = ST.metric_table(T, metrics, "edit"); del T.pb, T.T; TT[p] = T    # unchanged metric_table on the stored values
    ST.M2 = types.SimpleNamespace(Pred2=lambda p, members: TT[p], ENVS=M2.ENVS)
    ST.metric_table = lambda P, mets, state: {m: P.tab[m] for m in mets}
    present = {r["label"] for r, _ in tabs}; comps = [x for x in COMPARE if set(x.split("-")) <= present]
    S = ST.run_stats([(r["label"], str(r["seed"]), p) for r, p in tabs], comps, metrics, PT.GROUPS, members="main", state="edit", nboot=A.nboot,
                     boot_seed=BOOT_SEED, sealed=c.sealed)
    S.update(driver="eaai2_final_L.py stats (eaai2_stats_L.run_stats and metric_table unchanged; per-block values from the tables)",
             mode="rehearsal" if c.rehearsal else "SEALED", primary=PRIMARY, comparisons=comps, freeze_sha256=c.freeze_sha256,
             ckpt_sha256={f"{r['label']}:{r['seed']}": r["selected"]["sha256"] for r, _ in tabs})
    o = os.path.join(c.out, "stats_test.json"); json.dump(S, open(o, "w"), indent=1); record(c, A, "stats", out=o, out_sha256=EC.sha256_file(o))
    for g in ("homog_all", "het_all"):
        mo = S["metrics"]["env_sw_both"][g]; print("env_sw_both", g, {m: round(v["mean"], 4) for m, v in mo["per_model"].items()})
        for x in PRIMARY:
            v = mo["compare"].get(x, {}).get("mean_over_seeds")
            if v: print(f"  {x}: rel. reduction {v['rel_reduction']:+.3f} [{v['rel_reduction_ci95'][0]:+.3f}, {v['rel_reduction_ci95'][1]:+.3f}]")
    print("saved", o)


# ------------------------------------------------------------------ breakdown tables
def cmd_metrics(c, A):
    tabs, PT = tables(c, "test", A.labels); res = dict(definitions=M2.__doc__, members="main", per_file={}, main_table={}, freeze_sha256=c.freeze_sha256,
                                                      mode="rehearsal" if c.rehearsal else "SEALED")
    for r, p in tabs:
        T = Tab(c, p); S = EM.summarise(T, pb=T.pb, envelopes=M2.ENVS)
        tr = {g: {kd: dict(n=len(v["err"]), err_P90=float(np.quantile(v["err"], .9)), level_median=float(np.median(v["lev"])),
                           level_corr_median=float(np.median(v["levc"]))) for kd, v in d.items()} for g, d in T.T["trans"].items()}
        res["per_file"][f"{r['label']}:{r['seed']}"] = dict(path=p, files=T.T["files"], meta=T.meta, summary=S, transverse=tr,
                                                            edit_on_main=float(np.mean(T.T["edit_main"])))
        rows = res["main_table"].setdefault(r["label"], dict(per_seed={}, n_seeds=0)); rows["n_seeds"] += 1
        rows["per_seed"][str(r["seed"])] = {st: {g: {k: S[st][g][k]["P90"] for k in ("env_sw_both", "env_dl_sw_both", "hl93_service", "hl93_strength") if k in S[st][g]}
                                                 for g in S[st]} for st in S}
        print("summarised", r["label"], r["seed"], flush=True); del T
    o = os.path.join(c.out, "metrics_test.json"); json.dump(res, open(o, "w"), indent=1)
    e = os.path.join(c.out, "endpoints_test.json"); json.dump(PT.endpoint_tables(res), open(e, "w"), indent=1)
    record(c, A, "metrics", out=o, out_sha256=EC.sha256_file(o), endpoints_sha256=EC.sha256_file(e)); print("saved", o, e)


# ------------------------------------------------------------------ decision-level measures
def cmd_decision(c, A):
    import eaai2_decision_L as D
    D.ORDER = ORDER; sel, _ = selection(c); t0 = time.time(); R = []
    for r in pick(sel, A.labels):
        fs = pred_files(c, types.SimpleNamespace(set="test"), r)
        if fs: R.append((r["label"], int(r["seed"]), fs))
        else: assert c.rehearsal, f"predictions missing: {r['label']} s{r['seed']}"
    jobs = [f for _, _, fs in R for f in fs]; done = {}
    with Pool(A.workers, maxtasksperchild=1) as pool:
        for x in pool.imap_unordered(D.process_file, sorted(jobs, key=lambda f: -os.path.getsize(f))):
            done[x["path"]] = x; print(f"done {os.path.basename(x['path'])}: {len(x['recs'])} structures, {x['secs']:.0f}s, elapsed {time.time() - t0:.0f}s", flush=True)
    res = {}
    for lab, seed, fs in R:
        recs = [x for f in fs for x in done[f]["recs"]]; gs = {k: v for k, v in D.group_stats(recs).items() if k.startswith("all|")}
        gs["_edit_on_main_share"] = float(np.mean([x["edit_on_main"] for x in recs]))
        res.setdefault(lab, dict(per_seed={}, files={}))["per_seed"][str(seed)] = gs; res[lab]["files"][str(seed)] = fs
    for lab in res:
        res[lab]["n_seeds"] = len(res[lab]["per_seed"]); res[lab]["seed_mean"] = D.seed_mean(res[lab]["per_seed"])
    out = dict(note="decision-level measures, eaai2_decision_L definitions unchanged; every structure of the set (no index subset)",
               mode="rehearsal" if c.rehearsal else "SEALED", definitions=D.__doc__, model_order=ORDER, results=res, freeze_sha256=c.freeze_sha256)
    o = os.path.join(c.out, "decision_test.json"); json.dump(out, open(o, "w"), indent=1)
    L = ["# Decision-level measures (" + ("REHEARSAL, development data" if c.rehearsal else "sealed final test set") + ")", "",
         "Definitions: `code/eaai2_decision_L.py`. Means over the seeds available; rates in %. Edit state, main members.", ""]
    L += D.table(res, "Check: P90 env_sw_both gn", [("gn P90", ("env_sw_both", "gn_P90"), "f")], "all")
    for env in D.ENV_SETS:
        L += D.table(res, f"Governing-member miss rate (%), {env}", [("strict", (env, "miss_strict"), "pct"), ("tol 0.1%", (env, "miss_tol999"), "pct"),
                                                                    ("tol 1%", (env, "miss_tol99"), "pct"), ("tol 5%", (env, "miss_tol95"), "pct")], "all")
        L += D.table(res, f"Signed error of the structure maximum utilisation, {env}",
                     [("med", (env, "signed_median"), "f"), ("P10", (env, "signed_P10"), "f"), ("P90", (env, "signed_P90"), "f"),
                      ("<-5%", (env, "under5"), "pct"), ("<-10%", (env, "under10"), "pct"), (">+5%", (env, "over5"), "pct"), (">+10%", (env, "over10"), "pct")], "all")
        L += D.table(res, f"Check flip at u = 1.0, {env}", [("FE max med", (env, "maxF_median"), "f"), ("n |maxFE-1|<=0.1", (env, "n_near_limit"), "n"),
                                                           ("flip %", (env, "flip_rate"), "pct"), ("flip % of near-limit", (env, "flip_rate_near_limit"), "pct"),
                                                           ("unsafe flip %", (env, "unsafe_flip_rate"), "pct")], "all")
    open(os.path.join(c.out, "decision_test.md"), "w").write("\n".join(L) + "\n")
    record(c, A, "decision", out=o, out_sha256=EC.sha256_file(o)); print("saved", o, f"{time.time() - t0:.0f}s")


# ------------------------------------------------------------------ risk-acceptance evaluation
def cmd_risk(c, A):
    import eaai2_risk_L as RK
    tt, _ = tables(c, "test", A.labels, RISK_LABELS)
    OUT = dict(definitions=RK.__doc__, members="main", margin_floor=True, boot_seed=RISK_SEED, rng="np.random.default_rng(boot_seed) created anew for every run",
               mode="rehearsal" if c.rehearsal else "SEALED", rehearsal_split=A.rehearsal_split or None, freeze_sha256=c.freeze_sha256, per_run={})
    for r, p in tt:
        Tt = pickle.load(open(G(c, p), "rb")); lab = f"{r['label']}:{r['seed']}"
        if A.rehearsal_split:
            (t0, t1), (c0, c1) = [tuple(map(int, x.split(":"))) for x in A.rehearsal_split.split(",")]
            T = [x for x in Tt["rows"] if t0 <= x["gidx"] < t1]; Cc = [x for x in Tt["rows"] if c0 <= x["gidx"] < c1]; o = dict(test=p, cal=p)
        else:
            pc = table_path(c, "cal", r)
            if not os.path.exists(pc):
                assert c.rehearsal, f"calibration table missing: {pc}"
                continue
            Tc = pickle.load(open(G(c, pc), "rb")); assert Tc["ckpt_sha256"] == Tt["ckpt_sha256"], f"{lab}: test and calibration predictions from different checkpoints"
            T, Cc = Tt["rows"], Tc["rows"]; o = dict(test=p, cal=pc)
        o.update(ckpt=Tt["meta"]["ckpt"], ckpt_sha256=Tt["ckpt_sha256"], n_test=len(T), n_cal=len(Cc))
        o.update(RK.evaluate(T, Cc, np.random.default_rng(RISK_SEED), 1)); OUT["per_run"][lab] = o
        d = o["envelope"]["schemes"]["FS"]["0.05"]
        print(f"{lab:14s} envelope FS a=.05: miss all {d['realised']['all']['miss']:.3f} | acc0.95 {d['efficiency']['0.95']['all']['accept']:.3f} | n test {len(T)} cal {len(Cc)}", flush=True)
    o = os.path.join(c.out, "risk.json"); json.dump(OUT, open(o, "w"), indent=1, default=float); record(c, A, "risk", out=o, out_sha256=EC.sha256_file(o)); print("saved", o)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["predict", "tables", "stats", "metrics", "decision", "risk"]); ap.add_argument("--set", default="test", choices=["test", "cal"])
    ap.add_argument("--part", default="0/1"); ap.add_argument("--labels", default=""); ap.add_argument("--states", default=""); ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=4); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--rehearsal", action="store_true"); ap.add_argument("--freeze_draft", default=""); ap.add_argument("--out", default="")
    ap.add_argument("--data_dir", default=""); ap.add_argument("--pred_dirs", default=""); ap.add_argument("--prefix", default="")
    ap.add_argument("--max_graphs", type=int, default=0); ap.add_argument("--rehearsal_split", default=""); ap.add_argument("--nboot", type=int, default=NBOOT)
    A = ap.parse_args(); c = setup(A)
    dict(predict=cmd_predict, tables=cmd_tables, stats=cmd_stats, metrics=cmd_metrics, decision=cmd_decision, risk=cmd_risk)[A.what](c, A)


if __name__ == "__main__":
    main()
