"""EAAI v1 package D, spec v1.1 sec. 4.1: inventory of existing checkpoints, evaluation results and training logs.
Read-only; status is decided from the files only (never from expected run times).
  python code/eaai_audit_L.py [--dirs pilot_L runs eval/legacy eval/runs] [--out eaai_v1/audit/audit_manifest.json] [--smoke]

Records
  checkpoints (*.pt, *.pth): path, bytes, sha256, mtime, model id guess (L, N, F, U, J-ft, G, S, other) from the file name
    and confirmed from state-dict keys where possible ('lift.weight' = GNNLoadLin family, 'nl_bias' = nonlinear twin N,
    'phi_t*' = NGO G), seed, planned epochs (_e<k>), checkpoint epoch (_ep<k>), end-of-training record
    (<dir>/real_<stem>.json written by the training script after saving the model; its args.epochs), matched log (best
    name-token match in the same directory, same seed) and that log's last line, status:
      completed   final model file and an end-of-training json exists, or the matched log ends with evaluation output
      incomplete  intermediate checkpoint (_ep<k> with k < planned epochs) or matched log ends inside the epoch loop
      unknown     none of the above can be decided from the files
  logs (*.log): path, sha256, last non-empty line, status:
      interrupted  last line is an epoch-loss line ('ep k loss', 'epoch k loss')  [training killed mid-run]
      empty        zero bytes
      finished     anything else (evaluation table, 'saved ...', 'done', OpenSees 'Process 0 Terminating' after results)
  results (*.json with 'eval', 'real_', 'diag', 'results', 'metrics' in the path): path, sha256, bytes, 'model' field if any.
  known_interrupted: the runs listed as stopped in pilot_L/PILOT_SYNTH_NOTES.md (end) cross-checked against the files.
"""
import argparse, hashlib, json, os, re, sys, time

Y2R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EPOCH_LINE = re.compile(r"^(ep|epoch)\s+(\d+)\s+loss")


def sha(p, n=1 << 20):
    m = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(n), b""): m.update(b)
    return m.hexdigest()


def last_line(p):
    try:
        with open(p, "rb") as f:
            f.seek(0, 2); s = f.tell(); f.seek(max(0, s - 8192)); t = f.read().decode(errors="replace")
        ls = [l for l in t.splitlines() if l.strip()]
        return ls[-1].strip()[:400] if ls else ""
    except OSError:
        return ""


def log_status(p):
    if os.path.getsize(p) == 0: return "empty"
    ll = last_line(p)
    return "interrupted" if EPOCH_LINE.match(ll) else "finished"


def model_id(name, keys):
    n = name
    if "UNITSUPER" in n: mid = "J-ft" if "ftunit" in n else "J"
    elif "LOADNL" in n or "nonlin" in n: mid = "N"
    elif "LOADLIN" in n: mid = "L"
    elif "NGO" in n: mid = "G"
    elif re.search(r"SG-|StructGNN", n): mid = "S" if "aligned" in n else "S-native(not formal)"
    elif "MMPN" in n: mid = "MMPN(pub, not in spec)"
    elif "la1unit" in n: mid = "U" if re.search(r"la1unit_", n) else "U-variant"
    elif "F0" in n and "_la1" in n: mid = "F"
    elif "F0" in n: mid = "F0 single-pattern (pre-multiload)"
    else: mid = "other"
    k = keys or []
    conf = None
    if k:
        if any(x.startswith("phi_t") for x in k): conf = "NGO"
        elif "lift.weight" in k: conf = "LOADLIN+nl" if "nl_bias" in k else "LOADLIN"
        else: conf = "other_arch"
    return mid, conf


def sd_keys(p):
    try:
        import torch
        sd = torch.load(p, map_location="cpu", weights_only=False)
        if isinstance(sd, dict) and "model" in sd and isinstance(sd["model"], dict): sd = sd["model"]
        if isinstance(sd, dict) and "state_dict" in sd and isinstance(sd["state_dict"], dict): sd = sd["state_dict"]
        return sorted(sd.keys()) if isinstance(sd, dict) else None
    except Exception as e:  # noqa: BLE001
        return None


def tokens(s):
    return set(t for t in re.split(r"[_\-.]", s) if t and t not in ("model", "pt", "log", "het", "d256", "aug3"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", default=["pilot_L", "runs", "runs_smoke_a", "runs_smoke_b", "runs_smoke_t", "eval/legacy", "eval/runs"])
    ap.add_argument("--out", default=f"{Y2R}/eaai_v1/audit/audit_manifest.json"); ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--no_keys", action="store_true", help="skip loading state dicts")
    a = ap.parse_args(); t0 = time.time()
    if a.smoke: a.dirs = ["pilot_L/loadlin", "pilot_L/unitsuper"]; a.out = a.out.replace(".json", "_smoke.json")
    ck, logs, res, dirs_without_ckpt = [], [], [], []
    for d in a.dirs:
        D = os.path.join(Y2R, d)
        if not os.path.isdir(D): continue
        for dp, dns, fs in os.walk(D):
            dns[:] = [x for x in dns if x != "__pycache__"]
            rel = os.path.relpath(dp, Y2R)
            for fn in sorted(fs):
                p = os.path.join(dp, fn)
                if fn.endswith(".log"):
                    logs.append(dict(path=os.path.join(rel, fn), bytes=os.path.getsize(p), sha256=sha(p), last_line=last_line(p), status=log_status(p)))
                elif fn.endswith(".json") and re.search(r"eval|real_|diag|result|metric|cost|check", fn):
                    r = dict(path=os.path.join(rel, fn), bytes=os.path.getsize(p), sha256=sha(p))
                    if os.path.getsize(p) < 50_000_000:
                        try:
                            J = json.load(open(p))
                            if isinstance(J, dict):
                                for k in ("model", "mtype"):
                                    if isinstance(J.get(k), str): r[k] = J[k]
                                if isinstance(J.get("args"), dict):
                                    r["args"] = {k: J["args"][k] for k in ("arm", "epochs", "seed", "tag", "lr", "loadaug", "loadmix", "train", "init") if k in J["args"]}
                        except Exception:  # noqa: BLE001
                            r["parse"] = "failed"
                    res.append(r)
            if rel.startswith("runs") and os.path.isfile(os.path.join(dp, "history.json")) and not any(f.endswith((".pt", ".pth")) for f in fs):
                dirs_without_ckpt.append(rel)
    loglist = [l for l in logs]
    for d in a.dirs:
        D = os.path.join(Y2R, d)
        if not os.path.isdir(D): continue
        for dp, dns, fs in os.walk(D):
            dns[:] = [x for x in dns if x != "__pycache__"]
            rel = os.path.relpath(dp, Y2R)
            for fn in sorted(fs):
                if not fn.endswith((".pt", ".pth")): continue
                p = os.path.join(dp, fn); keys = None if a.no_keys else sd_keys(p)
                mid, conf = model_id(fn, keys)
                seed = re.search(r"seed(\d+)", fn); ep_plan = re.search(r"_e(\d+)(?=[_.])", fn); ep_ck = re.search(r"_ep(\d+)\.", fn)
                stem = fn[:-3].replace("model_", "", 1) if fn.startswith("model_") else None
                endrec = os.path.join(dp, f"real_{stem}.json") if stem else None
                er = None
                if endrec and os.path.isfile(endrec):
                    try:
                        J = json.load(open(endrec)); er = dict(path=os.path.relpath(endrec, Y2R), epochs=J.get("args", {}).get("epochs"), sha256=sha(endrec))
                    except Exception:  # noqa: BLE001
                        er = dict(path=os.path.relpath(endrec, Y2R), parse="failed")
                # log match: same dir, same seed token, max token overlap
                cands = [l for l in loglist if os.path.dirname(l["path"]) == rel and (not seed or f"seed{seed.group(1)}" in l["path"] or (seed.group(1) == "0" and "seed" not in os.path.basename(l["path"])))]
                tk = tokens(fn) | {t.replace("la1", "") for t in tokens(fn) if t.startswith("la1")}

                def score(l):
                    lt = tokens(os.path.basename(l["path"]))
                    return (len(tk & lt) - 0.5 * len(lt - tk - {"killed"}) - (5 if os.path.basename(l["path"]).startswith(("eval", "timing", "check", "test_")) else 0)
                            - (5 if "killed" in l["path"] else 0))
                best = max(cands, key=score, default=None)
                if best is not None and not (tk & tokens(os.path.basename(best["path"]))): best = None
                if ep_ck and ep_plan and int(ep_ck.group(1)) < int(ep_plan.group(1)): status = "incomplete"
                elif ep_ck: status = "incomplete" if best is None or best["status"] == "interrupted" else "unknown"
                elif er is not None: status = "completed"
                elif best is not None and best["status"] == "finished": status = "completed"
                elif best is not None and best["status"] == "interrupted": status = "incomplete"
                else: status = "unknown"
                ck.append(dict(path=os.path.join(rel, fn), bytes=os.path.getsize(p), sha256=sha(p), mtime=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(os.path.getmtime(p))),
                               model=mid, arch_from_keys=conf, n_keys=len(keys) if keys else None, seed=int(seed.group(1)) if seed else None,
                               epochs_planned=int(ep_plan.group(1)) if ep_plan else (er or {}).get("epochs"), checkpoint_epoch=int(ep_ck.group(1)) if ep_ck else None,
                               end_of_training_record=er, matched_log=best["path"] if best else None, matched_log_last_line=best["last_line"] if best else None,
                               status=status, smoke="smoke" in p))
    # known interrupted runs (PILOT_SYNTH_NOTES end) cross-checked
    def L(p): return next((l for l in logs if l["path"] == p), None)
    known = []
    for s in (0, 1, 2):
        l = L(f"pilot_L/unitload/F0_unit_lr3e-4_e150_seed{s}.log")
        m = os.path.isfile(f"{Y2R}/pilot_L/unitload/model_F0_het_d256_aug3_e150_la1unit_lr3e-4_seed{s}.pt")
        known.append(dict(run=f"U 150 epochs seed {s}", log=l and l["path"], last_line=l and l["last_line"], log_status=l and l["status"], final_model_exists=m,
                          status="incomplete" if (l and l["status"] == "interrupted" and not m) else "check"))
        l = L(f"pilot_L/unitsuper/UNITSUPER_A_seed{s}.log"); c = f"pilot_L/unitsuper/ckpt_UNITSUPER_het_d256_aug3_la1_ftunit75_lr1e-4_e36_seed{s}_ep4.pt"
        known.append(dict(run=f"J-ft (UNITSUPER arm A, 36 epochs planned) seed {s}", log=l and l["path"], last_line=l and l["last_line"], log_status=l and l["status"],
                          checkpoint=c if os.path.isfile(f"{Y2R}/{c}") else None, status="incomplete" if l and l["status"] == "interrupted" else "check"))
    de = [l for l in logs if l["path"].startswith("pilot_L/dataeff/")]
    dm = [c for c in ck if c["path"].startswith("pilot_L/dataeff/")]
    known.append(dict(run="data-efficiency pilot (25 %)", logs=[(l["path"], l["bytes"], l["last_line"]) for l in de], checkpoints=[c["path"] for c in dm],
                      status="incomplete (no training output: no checkpoint, no epoch line)" if not dm and not any(EPOCH_LINE.match(l["last_line"] or "") for l in de) else "check"))
    known.append(dict(run="diag12 follow-up", files=sorted(os.path.relpath(os.path.join(dp, f), Y2R) for dp, _, fs in os.walk(f"{Y2R}/pilot_L/diag12") for f in fs if "followup" in f),
                      status="unverified partial outputs (agent stopped); not a training run"))
    summ = dict(n_checkpoints=len(ck), by_status={s: sum(c["status"] == s for c in ck) for s in ("completed", "incomplete", "unknown")},
                by_model={m: sum(c["model"] == m for c in ck) for m in sorted(set(c["model"] for c in ck))},
                n_logs=len(logs), logs_by_status={s: sum(l["status"] == s for l in logs) for s in ("finished", "interrupted", "empty")},
                n_results=len(res), run_dirs_without_checkpoint_on_disk=len(dirs_without_ckpt))
    out = dict(doc=__doc__, created=time.strftime("%Y-%m-%d %H:%M:%S"), code_sha256=sha(os.path.abspath(__file__)), cmd=sys.argv, dirs=a.dirs,
               summary=summ, checkpoints=ck, known_interrupted=known, logs=logs, results=res, run_dirs_without_checkpoint=dirs_without_ckpt)
    os.makedirs(os.path.dirname(a.out), exist_ok=True); json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(summ, indent=1)); print("written", a.out, f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
