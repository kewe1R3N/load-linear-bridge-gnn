"""EAAI v2 batch-3 validation entry (new file; eaai2_validate_L.py is NOT edited; its Evaluator, validate_ckpts and validate_run
are used unchanged).

* Run WITHOUT a hold-out family (torsion weight, R3, training-set size, ...): exactly eaai2_validate_L.validate_run (same VAL,
  selection, validation.json, results/validation copies).
* Leave-one-family-out run (<run>/b3_meta.json "holdout": FAM): for every checkpoint the unchanged Evaluator.evaluate is run
  twice, on disjoint subsets of the SAME development structures (first 100 per set and family, state edit):
    - training families only (the two families the run was trained on): this value is the checkpoint's 'val', and the
      selection rule (minimum val, earlier step on ties) and extension_eligible use ONLY it;
    - the held-out family only: recorded per checkpoint as heldout_homog / heldout_het / heldout_val (same formula: mean of the
      homog and het P90 of the live-sweep envelope error, main members) and heldout_summary. REPORTED, NOT USED FOR SELECTION.
  homog_all / het_all / summary of each curve entry then refer to the two training families. Top level: holdout, train_families,
  val_definition, selected_heldout_val.

  python code/eaai2_b3_validate_L.py --run eaai_v2/checkpoints/L_R2_e113_lr0.0003_lofoarch_s0 [--device cuda] [--threads 4]
         [--n_graphs N] [--max_ckpts K] [--out x.json] [--outdir D]
"""
import argparse, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import eaai2_common_L as EC  # noqa: E402
import eaai2_validate_L as EV  # noqa: E402

FAMS = ("vierendeel", "arch", "girder")


def b3_meta(run):
    p = os.path.join(run, "b3_meta.json")
    return json.load(open(p)) if os.path.exists(p) else {}


class LofoEvaluator(EV.Evaluator):
    """Evaluator whose evaluate() returns the training-family result and logs the held-out-family result."""
    def set_holdout(self, holdout):
        fam_of = lambda name: name.split("_", 1)[1]
        self.all_sets = list(self.sets)
        self.train_sets = [(n, g) for n, g in self.all_sets if fam_of(n) != holdout]
        self.held_sets = [(n, g) for n, g in self.all_sets if fam_of(n) == holdout]
        assert len(self.held_sets) == 2 and len(self.train_sets) == 4, ([n for n, _ in self.all_sets], holdout)
        self.held_log = []

    def evaluate(self, m, superpose):
        try:
            self.sets = self.held_sets; rh = super().evaluate(m, superpose)
            self.sets = self.train_sets; r = super().evaluate(m, superpose)
        finally:
            self.sets = self.all_sets
        self.held_log.append(rh); r = dict(r); r["eval_s"] += rh["eval_s"]
        return r


def write(res, run, out, outdir):
    out = out or os.path.join(run, "validation.json"); json.dump(res, open(out, "w"), indent=1)
    rid = os.path.basename(os.path.normpath(run)); od = outdir or os.path.join(EC.EAAI2, "results", "validation"); os.makedirs(od, exist_ok=True)
    json.dump(res, open(f"{od}/val_{rid}.json", "w"), indent=1)
    with open(f"{od}/val_{rid}.csv", "w") as f:
        f.write("ckpt,step,pct,homog_all,het_all,val,heldout_homog,heldout_het,heldout_val\n")
        for c in res["curve"]:
            f.write(f"{os.path.basename(c['ckpt'])},{c['step']},{c['pct']},{c['homog_all']},{c['het_all']},{c['val']},"
                    f"{c.get('heldout_homog')},{c.get('heldout_het')},{c.get('heldout_val')}\n")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True); ap.add_argument("--device", default="cpu"); ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--n_graphs", type=int, default=None); ap.add_argument("--out", default=""); ap.add_argument("--outdir", default=None)
    ap.add_argument("--dir", default=None); ap.add_argument("--max_ckpts", type=int, default=0, help="smoke tests only")
    A = ap.parse_args()
    meta = b3_meta(A.run); hold = meta.get("holdout")
    rec, at, st = EV.run_settings(A.run)
    rh = (at.get("b3") or {}).get("holdout")
    assert rh == hold, f"hold-out family differs between b3_meta.json ({hold}) and run_record.json ({rh})"
    ng = A.n_graphs if A.n_graphs is not None else st["n_graphs"]
    if not hold:
        ev = EV.Evaluator(A.device, A.threads, A.dir or st["dir"], ng, st["util"], st["members"])
        print(f"validation data loaded ({ev.load_s:.0f}s): {ev.data_dir}, util {st['util']}, members {st['members']} (no hold-out family)", flush=True)
        res = EV.validate_run(A.run, ev, A.device, A.out or None, A.outdir, A.max_ckpts)
        print("selected:", json.dumps(res["selected"]), flush=True); return
    assert hold in FAMS
    ev = LofoEvaluator(A.device, A.threads, A.dir or st["dir"], ng, st["util"], st["members"]); ev.set_holdout(hold)
    print(f"validation data loaded ({ev.load_s:.0f}s): {ev.data_dir}, util {st['util']}, members {st['members']}; hold-out family {hold}: "
          f"selection sets {[n for n, _ in ev.train_sets]}, reported sets {[n for n, _ in ev.held_sets]}", flush=True)
    res = EV.validate_run(A.run, ev, A.device, A.out or None, A.outdir, A.max_ckpts)
    assert len(ev.held_log) == len(res["curve"])
    for c, h in zip(res["curve"], ev.held_log):
        hs = h["summary"]
        c.update(heldout_family=hold, heldout_homog=hs.get("homog_all", {}).get("env_sw_both"), heldout_het=hs.get("het_all", {}).get("env_sw_both"),
                 heldout_val=h["val"], heldout_summary=hs)
        print(f"{os.path.basename(c['ckpt'])}: training families VAL {c['val']} | held-out {hold} VAL {h['val']} (not used)", flush=True)
    sel = res["selected"]
    res.update(holdout=hold, train_families=[f for f in FAMS if f != hold],
               val_definition=f"VAL = mean(homog, het) of env_sw_both P90 over the TRAINING families {[f for f in FAMS if f != hold]} only "
                              f"(first {ng} development structures per set and family, state edit, main members); selection and extension rule use it",
               heldout_note=f"heldout_* = same formula on the held-out family '{hold}' only; reported, NOT used for selection",
               selected_heldout_val=next((c["heldout_val"] for c in res["curve"] if sel and c["ckpt"] == sel["ckpt"]), None))
    p = write(res, A.run, A.out or None, A.outdir)
    print("selected:", json.dumps(sel), "held-out VAL at the selected checkpoint", res["selected_heldout_val"], "| written", p, flush=True)


if __name__ == "__main__":
    main()
