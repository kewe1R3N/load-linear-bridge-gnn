"""Batch-3 diagnosis of the StructGNN baseline S (new file; nothing existing is edited). CPU, development data only.

For a handful of development structures (first --n per development pickle, state 'edit', sweep cases + random cases) and a list
of checkpoints, reports per force component the relative error ||pred - FE|| / ||FE|| (pooled over the structure's cases), the
best-fit gain <pred, FE> / <FE, FE> and the correlation, the VAL-type envelope error (main members), and for every model the
load-homogeneity defect ||f(c x) - c f(x)|| / ||c f(x)|| and the relative error of the sweep cases scaled by c (labels are linear
in the load, so an exact model has the same error for every c). For S models also the fitted max-abs normalisers, the ratio of
the case's largest label / nodal load to them, and the number of slices (= applications of the shared layer).

  python code/eaai2_sdiag_L.py --out eaai_v2/smoke_batch3/sdiag/sdiag.json --n 2 \
         --model S:S_s0_sel=eaai_v2/checkpoints/S_R2_e75_lr0.0003_s0/ckpt_SG-aligned_pct060_step50625.pt \
         --model F:F_s0_sel=eaai_v2/checkpoints/F_R2_e75_lr0.0003_s0/ckpt_F0_pct090_step75938.pt
"""
import argparse, glob, json, os, pickle, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import eaai2_common_L as EC  # noqa: E402
import eaai2_evalcore_L as C  # noqa: E402

COMPS = {"truss_N": None, "beam_N": [0], "T": [1], "My": [2, 3], "Mz": [4, 5]}


def comp(tN, qb, c):
    if c == "truss_N": return tN.reshape(tN.shape[0], -1)
    return qb[:, :, COMPS[c]].reshape(qb.shape[0], -1)


def rel(p, y):
    ny = float(np.linalg.norm(y)); return float(np.linalg.norm(p - y) / ny) if ny > 0 else None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", action="append", required=True, help="KIND:LABEL=ckpt")
    ap.add_argument("--n", type=int, default=2); ap.add_argument("--dev", default=EC.V2_DEV); ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=4); ap.add_argument("--scales", default="0.25,4")
    A = ap.parse_args(); C.init("true", "cpu", A.threads); torch = C.torch
    import eaai2_loads_L as V2
    structs = []
    for pk in sorted(glob.glob(os.path.join(A.dev, "test_*.pkl"))):
        C.guard(pk); D = pickle.load(open(pk, "rb")); ew = D["meta"].get("edit_w", "sqrt2"); name = os.path.basename(pk)[5:-4]
        for G in D["graphs"][:A.n]:
            b = C.load_npz(C.resolve_file(G["file"], None)); be = C.edited(b, G["e"], ew); S = G["states"]["edit"]
            k = np.array(G["kinds"]); keep = np.flatnonzero(np.isin(k, ("sw_patch", "sw_axle2")) | np.char.startswith(k.astype(str), "rand_"))
            structs.append(dict(set=name, file=G["file"], b=b, be=be, kinds=k[keep], Fz=np.asarray(S["Fz"])[keep],
                                tN=np.asarray(S["tN"])[keep], qb=np.asarray(S["qb"])[keep], P_des=G.get("P_des")))
        del D
    print("structures", len(structs), flush=True)
    scales = [float(x) for x in A.scales.split(",") if x]
    rep = dict(n_structures=len(structs), sets=sorted({s["set"] for s in structs}), cases="sw_patch + sw_axle2 (40) + rand_* per structure, state edit",
               models={})
    for spec in A.model:
        kind, rest = spec.split(":", 1); lab, ck = rest.split("=", 1)
        P = C.Predictor(kind, ck, device="cpu"); t0 = time.time(); rows = []
        for s in structs:
            tN, qb = (x.numpy() for x in P.forward(s["be"], s["Fz"]))
            r = dict(set=s["set"])
            sw = np.isin(s["kinds"], ("sw_patch", "sw_axle2"))
            for c in COMPS:
                y, p = comp(s["tN"], s["qb"], c), comp(tN, qb, c)
                if y.size == 0: continue
                r[f"rel_{c}"] = rel(p, y); r[f"rel_{c}_sweep"] = rel(p[sw], y[sw])
                yy = float((y * y).sum()); r[f"gain_{c}"] = float((p * y).sum() / yy) if yy > 0 else None
                r[f"corr_{c}"] = float(np.corrcoef(p.ravel(), y.ravel())[0, 1]) if y.std() > 0 and p.std() > 0 else None
            # VAL-type envelope error over the 40 sweep positions (main members)
            uF = C.util_batch(s["be"], torch.tensor(s["tN"][sw]).double(), torch.tensor(s["qb"][sw]).double())
            uP = C.util_batch(s["be"], torch.tensor(tN[sw]).double(), torch.tensor(qb[sw]).double())
            mk = s["b"].main if getattr(s["b"], "main", None) is not None else None
            r["env_gn"] = C.gn(uP.max(0).values, uF.max(0).values, mk)
            # homogeneity and magnitude dependence on the sweep cases
            for cs in scales:
                t2, q2 = (x.numpy() for x in P.forward(s["be"], cs * s["Fz"][sw]))
                r[f"homog_defect_x{cs}"] = rel(np.c_[t2.reshape(t2.shape[0], -1), q2.reshape(q2.shape[0], -1)] / cs,
                                               np.c_[tN[sw].reshape(int(sw.sum()), -1), qb[sw].reshape(int(sw.sum()), -1)])
                r[f"rel_My_sweep_x{cs}"] = rel(comp(t2, q2, "My"), cs * comp(s["tN"][sw], s["qb"][sw], "My"))
            if kind == "S":
                m = P.m; bs = C.collate([s["be"]])
                with torch.no_grad(): sid, ns, *_ = m._pseudo(bs)
                r["n_slices"] = int(ns[0]); sF = np.abs(s["Fz"]).max(1)
                r["nodal_load_over_s_n_load_median"] = float(np.median(sF / float(m.s_n_load)))
                r["maxabs_My_over_s_My_median"] = float(np.median(np.abs(s["qb"][:, :, 2:4]).reshape(len(sF), -1).max(1) / float(m.s_My)))
                r["maxabs_N_over_s_N_median"] = float(np.median(np.abs(s["qb"][:, :, 0]).reshape(len(sF), -1).max(1) / float(m.s_N)))
            rows.append(r)
        agg = {}
        for k in rows[0]:
            if k == "set": continue
            v = [r[k] for r in rows if r.get(k) is not None]
            if v: agg[k] = dict(median=float(np.median(v)), p90=float(np.quantile(v, .9)), min=float(np.min(v)), max=float(np.max(v)))
        out = dict(kind=kind, ckpt=ck, sha256=EC.sha256_file(ck), per_structure=rows, aggregate=agg, wall_s=time.time() - t0)
        if kind == "S": out["normalisers"] = {k[2:]: float(v) for k, v in P.m.state_dict().items() if k.startswith("s_")}
        rep["models"][lab] = out
        print(lab, f"{time.time() - t0:.0f}s", json.dumps({k: round(v["median"], 4) for k, v in agg.items()}), flush=True)
        os.makedirs(os.path.dirname(A.out), exist_ok=True); json.dump(rep, open(A.out, "w"), indent=1)
    print("written", A.out)


if __name__ == "__main__":
    main()
