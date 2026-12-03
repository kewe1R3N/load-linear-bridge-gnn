"""EAAI v2 risk-acceptance evaluation adapter (RISK_PROTOCOL_v2). New file; code/eaai_risk_L.py is imported and its
analysis (split-conformal margins with floor, schemes G / S / F / FS, alpha levels, realised miss with Clopper-Pearson and
cluster-bootstrap intervals, triage / efficiency at L = 0.90 ... 1.05, band, scenario risks, accept-vs-risk curve, KS and
bias diagnostics) is used UNCHANGED (eaai_risk_L.analyse). v2 supplies the per-structure rows:
  * prediction files of eaai2_predict_L read with eaai2_metrics_L.Pred2(members='main'): every non-main utilisation is zeroed,
    so M = max over MAIN members (true moduli as stored for ds2 runs);
  * scores (edit state): envelope (PRIMARY) = per-member max over the 40 live sweep positions (sw_patch + sw_axle2);
    dl_envelope (secondary) = over dl_sw_patch + dl_sw_axle2; hl93_strength (secondary) = per-member max over the structure's
    hl93_strength cases; single (secondary, stored pattern) as v1;
  * one rng (--boot_seed) shared in the fixed order single, envelope, dl_envelope, hl93_strength per run.
Inputs per run: test and calibration prediction files of the SAME checkpoint (asserted), no shared base geometry (asserted).
DEVELOPMENT REHEARSAL (--dev_split): one development prediction file is split into a simulated test part and a simulated
calibration part by structure index within each (set, family) pickle (default test = [0, 200), cal = [250, 400), the final-set
sizes; homog / het of index i share the geometry), so the whole calibration / test logic runs on development data only.
Sealed prediction files need --sealed AND an approved FREEZE_v2.json (eaai2_freeze_L gate).

  python code/eaai2_risk_L.py --run L:0=TEST.npz,CAL.npz [...] --out risk.json
  python code/eaai2_risk_L.py --dev_split 0:200,250:400 --run L:0=DEV.npz [...] --out risk_dev.json
"""
import argparse, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import eaai_risk_L as R1  # noqa: E402
import eaai2_metrics_L as M2  # noqa: E402
import eaai2_common_L as EC  # noqa: E402

SCORES = (("single", None), ("envelope", ("sw_patch", "sw_axle2")), ("dl_envelope", ("dl_sw_patch", "dl_sw_axle2")), ("hl93_strength", ("hl93_strength",)))


def rows_from(P, state="edit", sel=None):
    rows = []
    for i in range(P.nb):
        if str(P.b["state"][i]) != state or (sel is not None and not sel(i)): continue
        B = P.block(i); k = B["kinds"]
        r = dict(set=str(P.b["set"][i]), fam=str(P.b["fam"][i]), gh=str(P.b["base_id"][i]), f=str(P.b["file"][i]), gidx=int(P.b["gidx"][i]))
        for name, kk in SCORES:
            if kk is None:
                js = np.flatnonzero(k == "single")
                if len(js): r["uF_single"], r["uP_single"] = B["uF"][js[0]], B["uP"][js[0]]
                continue
            ii = np.flatnonzero(np.isin(k, kk))
            if len(ii) and all(x in k for x in kk): r[f"uF_{name}"], r[f"uP_{name}"] = B["uF"][ii].max(0), B["uP"][ii].max(0)
        assert "uF_envelope" in r, "primary envelope kinds (sw_patch, sw_axle2) missing"
        rows.append(r)
    return rows


def evaluate(T, Cc, rng, floor):
    sets = sorted({r["set"] for r in T + Cc}); fams = sorted({r["fam"] for r in T + Cc}); o = {}
    assert not ({r["gh"] for r in T} & {r["gh"] for r in Cc}), "calibration and test share base geometries"
    for name, _ in SCORES:
        kF, kP = f"uF_{name}", f"uP_{name}"
        if all(kF in r for r in T + Cc): o[name] = R1.analyse(T, Cc, kF, kP, rng, floor, sets, fams)
    return o


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", nargs="+", required=True); ap.add_argument("--out", required=True); ap.add_argument("--floor", type=int, default=1)
    ap.add_argument("--boot_seed", type=int, default=20261113); ap.add_argument("--members", default="main", choices=["main", "all"])
    ap.add_argument("--dev_split", default="", help="'t0:t1,c0:c1' structure-index ranges for a development rehearsal (single file per run)")
    ap.add_argument("--sealed", action="store_true"); A = ap.parse_args()
    import eaai2_freeze_L as FR
    FR.gate(A.sealed)
    rng = np.random.default_rng(A.boot_seed); OUT = dict(definitions=__doc__, members=A.members, margin_floor=bool(A.floor), dev_split=A.dev_split or None,
                                                       note="DEVELOPMENT REHEARSAL: test / calibration simulated on development structures" if A.dev_split else "", per_run={})
    for s in A.run:
        lab, paths = s.split("=", 1)
        if A.dev_split:
            (t0, t1), (c0, c1) = [tuple(map(int, x.split(":"))) for x in A.dev_split.split(",")]
            P = M2.Pred2(EC.guard_v2(paths, A.sealed), A.members)
            T = rows_from(P, sel=lambda i: t0 <= int(P.b["gidx"][i]) < t1); Cc = rows_from(P, sel=lambda i: c0 <= int(P.b["gidx"][i]) < c1)
            o = dict(source=paths, ckpt=P.meta["ckpt"], ckpt_sha256=P.meta["ckpt_sha256"], test_range=[t0, t1], cal_range=[c0, c1])
        else:
            tp, cpth = paths.split(",")
            PT, PC = M2.Pred2(EC.guard_v2(tp, A.sealed), A.members), M2.Pred2(EC.guard_v2(cpth, A.sealed), A.members)
            assert PT.meta["ckpt_sha256"] == PC.meta["ckpt_sha256"], "test and calibration predictions from different checkpoints"
            T, Cc = rows_from(PT), rows_from(PC); o = dict(test=tp, cal=cpth, ckpt=PT.meta["ckpt"], ckpt_sha256=PT.meta["ckpt_sha256"])
        o["n_test"], o["n_cal"] = len(T), len(Cc); o.update(evaluate(T, Cc, rng, A.floor)); OUT["per_run"][lab] = o
        d = o["envelope"]["schemes"]["FS"]["0.05"]
        print(f"{lab:10s} envelope FS a=.05: miss all {d['realised']['all']['miss']:.3f} | acc0.95 {d['efficiency']['0.95']['all']['accept']:.3f} "
              f"miss1.02 {d['efficiency']['1.02']['all']['accept']:.3f} | n test {len(T)} cal {len(Cc)} | scores {[k for k, _ in SCORES if k in o]}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(A.out)), exist_ok=True); json.dump(OUT, open(A.out, "w"), indent=1, default=float); print("saved", A.out)


if __name__ == "__main__":
    main()
