"""EAAI v2 freeze record and sealed-data gate (new file).

1. ASSEMBLE (author's tool; not run for real yet):
     python code/eaai2_freeze_L.py assemble --runs RUNLIST --out eaai_v2/protocol/FREEZE_v2.json
   RUNLIST = text file with one run directory per line (or a comma list). For every run: model / sampler / seed / profile /
   v2 switches (run_record.json, last attempt), status, data hashes (data_record.json), the validation rule output
   (validation.json: selected checkpoint path, SHA-256, step, pct, VAL, extension_eligible) and the SHA-256 of the selected
   file recomputed on disk (must equal validation.json's). Plus: code SHA-256 (eaai2_common_L.CODE_FILES + the post-training
   entry points), protocol file SHA-256, development-set manifest SHA-256, environment versions. The file is written with
   "approved_by_author": false; it only becomes a valid freeze when the author sets it to true (and records the date).
   Refuses to overwrite an existing file. Runs that are not completed or have no selection make the assembly fail
   (--allow_incomplete lists them as dropped instead).
2. GATE (used by every entry point that may read sealed data: eaai2_build_final_L, eaai2_predict_L, eaai2_final_checks_L,
   eaai2_risk_L, eaai2_stats_L): require_freeze(ckpt=None) refuses unless
     eaai_v2/protocol/FREEZE_v2.json exists, has approved_by_author == true, lists >= 1 selected checkpoint, every listed
     checkpoint exists with the listed SHA-256, and (if ckpt is given) ckpt's SHA-256 is one of the listed ones.
   The path is fixed (FREEZE_PATH); require_freeze(path=...) exists only for the unit test.
     python code/eaai2_freeze_L.py check [--ckpt X]          (prints the gate decision)
     python code/eaai2_freeze_L.py selftest                  (refusal / acceptance test on temporary files)
"""
import argparse, json, os, platform, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import eaai2_common_L as EC  # noqa: E402

FREEZE_PATH = os.path.join(EC.EAAI2, "protocol", "FREEZE_v2.json")
POST_CODE = ("eaai2_predict_L.py", "eaai2_build_final_L.py", "eaai2_final_checks_L.py", "eaai2_risk_L.py", "eaai2_stats_L.py",
             "eaai2_paired_dev_L.py", "eaai2_posttrain_L.py", "eaai2_freeze_L.py", "eaai_risk_L.py", "eaai_stats_L.py", "eaai_metrics_L.py")


class FreezeError(RuntimeError):
    pass


def require_freeze(ckpt=None, path=FREEZE_PATH):
    if not os.path.exists(path):
        raise FreezeError(f"sealed access refused: {path} does not exist (protocol v2 not frozen)")
    F = json.load(open(path))
    if F.get("approved_by_author") is not True:
        raise FreezeError(f"sealed access refused: {path} is not approved by the author (approved_by_author != true)")
    sel = [r["selected"] for r in F.get("runs", []) if r.get("selected")]
    if not sel: raise FreezeError("sealed access refused: FREEZE lists no selected checkpoint")
    for s in sel:
        if not os.path.exists(s["ckpt"]): raise FreezeError(f"sealed access refused: listed checkpoint missing: {s['ckpt']}")
        h = EC.sha256_file(s["ckpt"])
        if h != s["sha256_on_disk"]: raise FreezeError(f"sealed access refused: checkpoint changed since freeze: {s['ckpt']}")
    if ckpt is not None:
        h = EC.sha256_file(ckpt)
        if h not in {s["sha256_on_disk"] for s in sel}: raise FreezeError(f"sealed access refused: {ckpt} is not a frozen selected checkpoint")
    return F


def gate(sealed, ckpt=None):
    """Entry-point helper: no-op unless sealed."""
    if sealed: require_freeze(ckpt)


def read_runs(spec):
    if os.path.exists(spec) and not os.path.isdir(spec):
        return [l.strip() for l in open(spec) if l.strip() and not l.startswith("#")]
    return [x for x in spec.split(",") if x]


def assemble(runs, out, allow_incomplete=False):
    if os.path.exists(out): raise SystemExit(f"{out} exists: refusing to overwrite")
    R, dropped = [], []
    for run in runs:
        rec = json.load(open(os.path.join(run, "run_record.json"))); at = rec["attempts"][-1]
        vp = os.path.join(run, "validation.json"); V = json.load(open(vp)) if os.path.exists(vp) else None
        if rec.get("status") != "completed" or not V or not V.get("selected"):
            if not allow_incomplete: raise SystemExit(f"{run}: not completed / not validated")
            dropped.append(dict(run=run, status=rec.get("status"), validated=bool(V))); continue
        s = dict(V["selected"]); s["sha256_on_disk"] = EC.sha256_file(s["ckpt"])
        if s["sha256_on_disk"] != s["sha256"]: raise SystemExit(f"{run}: selected checkpoint hash differs from validation.json")
        dr = os.path.join(run, "data_record.json"); D = json.load(open(dr)) if os.path.exists(dr) else {}
        am = os.path.join(run, "abl_meta.json")
        R.append(dict(run=os.path.abspath(run), model=at.get("model"), sampler=at.get("sampler"), seed=at.get("seed"), profile=at.get("profile"),
                      v2_switches=at.get("v2_switches"), ablation=json.load(open(am)) if os.path.exists(am) else None, init=at.get("init"),
                      status=rec.get("status"), epochs=at.get("epochs"), lr=at.get("lr"),
                      data_hashes={k: D.get(k) for k in ("train_tensor_sha256", "train_tensor_sha256_v2ext", "train_file_list_sha256", "total_steps")},
                      validation=dict(path=os.path.abspath(vp), sha256=EC.sha256_file(vp), metric=V.get("metric"), members=V.get("members"), util=V.get("util"),
                                      data_dir=V.get("data_dir"), n_graphs=V.get("n_graphs"), extension_eligible=V.get("extension_eligible")),
                      selected=s))
    import glob
    code = {f: EC.sha256_file(os.path.join(HERE, f)) for f in dict.fromkeys(EC.CODE_FILES + POST_CODE) if os.path.exists(os.path.join(HERE, f))}
    prot = {os.path.basename(p): EC.sha256_file(p) for p in sorted(glob.glob(os.path.join(EC.EAAI2, "protocol", "*"))) if os.path.basename(p) != os.path.basename(out)}
    dm = os.path.join(EC.EAAI2, "data", "dev", "dev_manifest.json")
    import numpy, scipy, torch
    F = dict(format="eaai2_freeze_v1", created=EC.now(), approved_by_author=False, approval_note="set approved_by_author to true and add the date to freeze",
             runs=R, dropped=dropped, code_sha256=code, protocol_sha256=prot, dev_manifest_sha256=EC.sha256_file(dm) if os.path.exists(dm) else None,
             env=dict(python=platform.python_version(), numpy=numpy.__version__, scipy=scipy.__version__, torch=torch.__version__),
             sealed_sets=dict(note="built after approval by eaai2_build_final_L.py --set test/cal --sealed --split_audit_ok; hashes added then"))
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True); json.dump(F, open(out, "w"), indent=1)
    return F


def selftest(runs):
    """Gate refusal / acceptance on temporary FREEZE files (never touches FREEZE_PATH)."""
    rep = {}; d = tempfile.mkdtemp(prefix="freeze_test_", dir=os.environ.get("EAAI2_TMP")); p = os.path.join(d, "FREEZE_v2.json")
    def outcome(**kw):
        try:
            require_freeze(**kw); return "accepted"
        except FreezeError as e:
            return "refused: " + str(e)[:90]
    rep["missing_file"] = outcome(path=p)
    F = assemble(runs, p); rep["assembled_runs"] = len(F["runs"])
    rep["not_approved"] = outcome(path=p)
    F["approved_by_author"] = True; json.dump(F, open(p, "w")); rep["approved"] = outcome(path=p)
    ck = F["runs"][0]["selected"]["ckpt"]; rep["approved_listed_ckpt"] = outcome(path=p, ckpt=ck)
    import glob, subprocess
    listed = {x["selected"]["sha256_on_disk"] for x in F["runs"]}
    other = [c for c in sorted(glob.glob(os.path.join(EC.EAAI2, "smoke", "*", "ckpt_*.pt"))) if EC.sha256_file(c) not in listed]
    if other: rep["approved_unlisted_ckpt"] = outcome(path=p, ckpt=other[0])
    G = json.loads(json.dumps(F)); G["runs"][0]["selected"]["sha256_on_disk"] = "0" * 64; json.dump(G, open(p, "w")); rep["hash_mismatch"] = outcome(path=p)
    rep["real_path_gate"] = outcome()           # the real FREEZE_v2.json must not exist now -> refused
    # entry points: every --sealed use must stop at the gate (FreezeError) before any sealed file is opened
    py = sys.executable; ck = F["runs"][0]["selected"]["ckpt"]; ent = {}
    for name, cmd in (("predict", [py, f"{HERE}/eaai2_predict_L.py", "--kind", "U", "--ckpt", ck, "--data", os.path.join(EC.EAAI2, "data", "sealed"), "--out", os.path.join(d, "x.npz"), "--sealed"]),
                      ("build_final", [py, f"{HERE}/eaai2_build_final_L.py", "--set", "test", "--sealed", "--split_audit_ok", "--out", os.path.join(d, "bf")]),
                      ("final_checks", [py, f"{HERE}/eaai2_final_checks_L.py", "--target", "final_test", "--sealed"]),
                      ("risk", [py, f"{HERE}/eaai2_risk_L.py", "--run", "X:0=a.npz,b.npz", "--out", os.path.join(d, "r.json"), "--sealed"]),
                      ("stats", [py, f"{HERE}/eaai2_stats_L.py", "--pred", "X:0=a.npz", "--out", os.path.join(d, "s.json"), "--sealed"])):
        if not os.path.exists(cmd[1]): ent[name] = "entry point missing"; continue
        r = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
        t = r.stdout + r.stderr; ent[name] = ("refused by gate" if "FreezeError" in t and "sealed access refused" in t and r.returncode != 0
                                              else f"NOT REFUSED BY GATE (rc {r.returncode}): {t[-200:]}")
    rep["entry_points"] = ent
    rep["ok"] = (rep["missing_file"].startswith("refused") and rep["not_approved"].startswith("refused") and rep["approved"] == "accepted"
                 and rep["approved_listed_ckpt"] == "accepted" and rep.get("approved_unlisted_ckpt", "refused").startswith("refused")
                 and rep["hash_mismatch"].startswith("refused") and rep["real_path_gate"].startswith("refused")
                 and all(v == "refused by gate" for v in ent.values()))
    rep["tmp"] = d
    return rep


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["assemble", "check", "selftest"]); ap.add_argument("--runs", default="")
    ap.add_argument("--out", default=FREEZE_PATH); ap.add_argument("--ckpt", default=None); ap.add_argument("--allow_incomplete", action="store_true")
    A = ap.parse_args()
    if A.what == "assemble":
        F = assemble(read_runs(A.runs), A.out, A.allow_incomplete); print(f"written {A.out}: {len(F['runs'])} runs, {len(F['dropped'])} dropped, approved_by_author=false")
    elif A.what == "check":
        try:
            require_freeze(A.ckpt); print("gate: ACCEPTED")
        except FreezeError as e:
            print("gate:", e); sys.exit(2)
    else:
        print(json.dumps(selftest(read_runs(A.runs)), indent=1))
