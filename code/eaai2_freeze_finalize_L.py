"""Completes a freeze record assembled by eaai2_freeze_L.py assemble (new file, 2026-11-23; eaai2_freeze_L.py is not edited).

Reads an assembled record (approved_by_author false) and writes a NEW file with the items of FREEZE_CHECKLIST_v2 that the
assembler does not collect:
  code_sha256_all      SHA-256 of every code/*.py module that the final-evaluation path loads (found by importing the entry
                       points and registering the models) + the files executed by prefix (already in code_sha256)
  ds2_manifest_sha256  SHA-256 of the bytes of /home/kewei/FEA_ds2/MANIFEST/* (generation-time manifests; not parsed)
  final_evaluation     driver, primary / secondary comparisons, risk labels, seeds, replicates, device, states (from
                       eaai2_final_L, i.e. exactly what the driver will run)
  amendment            the author's decisions and the deviations from the protocol (--amend JSON file, copied verbatim)
  prefreeze_checks     SHA-256 of the check outputs named in --checks
The output keeps approved_by_author = false. Approval is a separate, explicit act of the author:
  --approve "<date and words of the approval>"   sets approved_by_author = true and records the note. It is only accepted together
  with --out eaai_v2/protocol/FREEZE_v2.json (the gate path); without --approve the gate path is refused.
Never overwrites a file.

  python code/eaai2_freeze_finalize_L.py --in DRAFT.json --amend AMEND.json --checks a.json,b.json --out DRAFT2.json
"""
import argparse, glob, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import eaai2_common_L as EC  # noqa: E402
import eaai2_freeze_L as FR  # noqa: E402


def loaded_code(runs):
    import eaai2_final_L as FL, eaai2_predictx_L as PXX  # noqa: F401
    import eaai2_predict_L, eaai2_evalcore_L, eaai2_stats_L, eaai2_risk_L, eaai2_decision_L, eaai2_build_final_L, eaai2_final_checks_L  # noqa: F401
    import abl14_models_L, abl14m_models_L  # noqa: F401
    PXX.register(runs)
    fs = sorted({os.path.basename(m.__file__) for m in list(sys.modules.values()) if getattr(m, "__file__", None) and os.path.dirname(os.path.abspath(m.__file__)) == HERE})
    return {f: EC.sha256_file(os.path.join(HERE, f)) for f in fs}, FL


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", required=True); ap.add_argument("--out", required=True); ap.add_argument("--amend", required=True)
    ap.add_argument("--checks", default=""); ap.add_argument("--approve", default="")
    A = ap.parse_args(); gate = os.path.abspath(A.out) == os.path.abspath(FR.FREEZE_PATH)
    if os.path.exists(A.out): raise SystemExit(f"{A.out} exists: refusing to overwrite")
    if gate != bool(A.approve): raise SystemExit("the gate path is written only with --approve, and --approve only writes the gate path")
    F = json.load(open(A.inp)); assert F.get("approved_by_author") is False and F.get("format") == "eaai2_freeze_v1"
    for r in F["runs"]:                                               # every listed checkpoint still has the listed hash
        assert EC.sha256_file(r["selected"]["ckpt"]) == r["selected"]["sha256_on_disk"], r["run"]
    code, FL = loaded_code([r["run"] for r in F["runs"]])
    changed = {f: (F["code_sha256"][f], h) for f, h in code.items() if f in F["code_sha256"] and F["code_sha256"][f] != h}
    assert not changed, f"code changed since the record was assembled: {changed}"
    prot = {os.path.basename(p): EC.sha256_file(p) for p in sorted(glob.glob(os.path.join(EC.EAAI2, "protocol", "*"))) if os.path.basename(p) in F["protocol_sha256"]}
    pch = {k: (F["protocol_sha256"][k], v) for k, v in prot.items() if F["protocol_sha256"][k] != v}
    assert not pch, f"protocol files changed since the record was assembled: {pch}"
    F["code_sha256_all"] = code
    F["ds2_manifest_sha256"] = {os.path.basename(p): EC.sha256_file(p) for p in sorted(glob.glob(os.path.join(EC.DS2_ROOT, "MANIFEST", "*")))}
    F["final_evaluation"] = dict(driver="code/eaai2_final_L.py", primary=FL.PRIMARY, comparisons=FL.COMPARE, risk_labels=FL.RISK_LABELS, model_order=FL.ORDER,
                                 nboot=FL.NBOOT, boot_seed_stats=FL.BOOT_SEED, boot_seed_risk=FL.RISK_SEED, members="main", endpoint_state="edit",
                                 states_predicted=dict(test="edit,base", cal="edit"), device="cpu", threads=4, data=FL.SEALED_DATA, out=FL.SEALED_OUT)
    F["amendment"] = json.load(open(A.amend)); F["amendment_file"] = dict(path=os.path.abspath(A.amend), sha256=EC.sha256_file(A.amend))
    F["prefreeze_checks"] = {os.path.relpath(p, EC.Y2R): EC.sha256_file(p) for p in [x for x in A.checks.split(",") if x]}
    F["assembled_from"] = dict(path=os.path.abspath(A.inp), sha256=EC.sha256_file(A.inp)); F["finalized"] = EC.now()
    if A.approve:
        F["approved_by_author"] = True; F["approval_note"] = A.approve; F["approved"] = EC.now()
    json.dump(F, open(A.out, "w"), indent=1)
    print(f"written {A.out}: {len(F['runs'])} runs, {len(code)} code files, approved_by_author={F['approved_by_author']}")


if __name__ == "__main__":
    main()
