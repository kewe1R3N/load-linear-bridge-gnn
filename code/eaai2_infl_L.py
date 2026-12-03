"""EXPLORATORY development-set analysis (new file; nothing existing is edited): influence lines read from the trained models.

Idea. Model L is exactly linear in the load, so its response to a unit downward force at deck node j is the influence ordinate
of every member force for that node; any deck load is a superposition of these (checked numerically below). This script
measures how good those influence ordinates are, and whether they can be USED the way an engineer uses influence lines:
to find the worst load position and the worst loaded length.

For every structure (state 'edit') and every loadable deck node j (loadcases_L.Deck.loadable):
  FE     float64 member forces under a unit downward force (eaai2_defl_L.fe_units)                      H_F (Mq, k)
  model  forward of a -1 N force at node j (Predictor.forward; U and J: their native unit response; N, which is NOT
         linear: a force of the sweep magnitude P_ref, divided by P_ref)                                 H_P (Mq, k)
Ordinates are put in utilisation units: I = H * w, w = 1/(fy A) for N, 1/(fy W_y), 1/(fy W_z) for the end moments (torsional
moment excluded, as in the utilisation). Critical members = main members whose FE utilisation envelope over the stored
moving-load sweep (sw_patch + sw_axle2) is >= 0.5 of the largest (the primary endpoint's set).
Per critical member m (components c of m, dominant component c* = the one with the largest FE ordinate):
  il_err      max_{c, j} |I_P - I_F| / max_{c, j} |I_F|                 ordinate error relative to the member's peak ordinate
  peak_regret 1 - |I_F[c*, j_P]| / |I_F[c*, j_F]|,  j_P / j_F = node of the largest predicted / FE ordinate
              (load placed where the model says; share of the true maximum that is lost)
  pat_regret  worst loaded length: equal forces on all nodes where the ordinate has the sign of the peak. S_P / S_F = node set
              by the model / FE. 1 - sum_{S_P} I_F / sum_{S_F} I_F (true effect lost by loading the model's set)
  pat_valerr  |sum_{S_P} I_P - sum_{S_F} I_F| / sum_{S_F} I_F          error of the predicted extreme value itself
Per structure: max over critical members (and the median for il_err). unit_gn_*: the primary-endpoint error measure (gn, main
members) for each single unit force, worst and median over nodes. Tables: P90 over structures, mean over seeds.

Data: eaai_v2/data/dev/test_{homog,het}_{fam}.pkl, structures [--start, --start + --n) of each file (default 100..199, i.e. NOT
the first 100 used for checkpoint selection). Checkpoints: the selected ones of --selection (SHA-256 re-checked).
Never reads sealed data (eaai2_common_L.guard_v2 on every path); CPU only.

  python code/eaai2_infl_L.py --out eaai_v2/results/infl_dev [--labels L,U,Jft,N] [--start 100 --n 100]
"""
import argparse, json, os, pickle, sys, time, types
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); Y2R = os.path.dirname(HERE); sys.path.insert(0, HERE)
import eaai2_defl_L as DF  # noqa: E402  (sets CUDA_VISIBLE_DEVICES="" : CPU only)

FAMS = ("arch", "girder", "vierendeel"); SETS = ("homog", "het")
KEYS = ("il_err", "il_err_med", "peak_regret", "pat_regret", "pat_valerr", "unit_gn_worst", "unit_gn_med")


def weights(C, s):
    Mt, Mb = s.member_index.shape[1], s.beam_index.shape[1]; assert getattr(s, "beam_Wy", None) is not None
    g = lambda k: getattr(s, k).double().numpy(); fy = float(C.FY)
    wb = np.zeros((Mb, 6)); wb[:, 0] = 1 / (fy * g("beam_A")); wb[:, 2] = wb[:, 3] = 1 / (fy * g("beam_Wy")); wb[:, 4] = wb[:, 5] = 1 / (fy * g("beam_Wz"))
    return np.r_[1 / (fy * g("member_A")), wb.reshape(-1)]


def rows_of(m, Mt, Mb):
    """q rows of utilisation entry m (util order [beams, trusses]); torsion row left out."""
    return (Mt + 6 * m + np.array([0, 2, 3, 4, 5])) if m < Mb else np.array([m - Mb])


def member_metrics(IF, IP):
    """IF, IP (n_comp, k) ordinates of one member in utilisation units."""
    ref = np.abs(IF).max(); c = int(np.abs(IF).max(1).argmax()); f, p = IF[c], IP[c]
    jF, jP = int(np.abs(f).argmax()), int(np.abs(p).argmax()); sg = np.sign(f[jF])
    SF, SP = sg * f > 0, sg * p > 0; E = float((sg * f)[SF].sum())
    return dict(il_err=float(np.abs(IP - IF).max() / ref), peak_regret=float(1 - abs(f[jP]) / abs(f[jF])),
                pat_regret=float(1 - (sg * f)[SP].sum() / E), pat_valerr=float(abs((sg * p)[SP].sum() - E) / E))


def structure(G, path, models, A, C):
    import loadcases_L as LC
    torch = C.torch; b = C.load_npz(C.resolve_file(G["file"], None)); s = C.edited(b, G["e"], A.edit_w)
    Mt, Mb = s.member_index.shape[1], s.beam_index.shape[1]; n = s.pos.shape[0]
    dk = LC.Deck(b.pos.numpy(), s.bc_mask_dof.numpy()); T = np.flatnonzero(dk.loadable); k = len(T)
    st = G["states"]["edit"]; kinds = np.array(list(st.get("kinds", G["kinds"]))); params = list(st.get("params", G["params"]))
    sw = np.flatnonzero((kinds == "sw_patch") | (kinds == "sw_axle2")); assert len(sw) == 40
    P_ref = float(params[int(np.flatnonzero(kinds == "sw_axle2")[0])]["Q"])
    main = s.main.double() if getattr(s, "main", None) is not None else torch.ones(Mb + Mt, dtype=torch.float64)
    uS = C.util_batch(s, torch.tensor(np.asarray(st["tN"])[sw]).double(), torch.tensor(np.asarray(st["qb"])[sw]).double()) * main
    env = uS.max(0).values.numpy(); crit = np.flatnonzero(env >= 0.5 * env.max())
    _, HF = DF.fe_units(s, T); w = weights(C, s); IF = HF * w[:, None]
    uF = C.util_batch(s, torch.tensor(HF[:Mt].T), torch.tensor(HF[Mt:].T.reshape(k, Mb, 6)))
    U1 = np.zeros((k, n)); U1[np.arange(k), T] = -1.0
    fam = C.set_fam(G, path)[1]; out = []; lin = None
    for (lab, seed), P in models.items():
        scale = P_ref if lab.startswith("N") else 1.0
        tP, bP = P.forward(s, U1 * scale); tP, bP = tP / scale, bP / scale
        HP = np.concatenate([tP.numpy(), bP.numpy().reshape(k, -1)], 1).T; IP = HP * w[:, None]
        mm = [member_metrics(IF[rows_of(m, Mt, Mb)], IP[rows_of(m, Mt, Mb)]) for m in crit]
        r = {q: float(max(x[q] for x in mm)) for q in ("il_err", "peak_regret", "pat_regret", "pat_valerr")}
        r["il_err_med"] = float(np.median([x["il_err"] for x in mm]))
        g = C.gn_batch(C.util_batch(s, tP, bP), uF, main); r["unit_gn_worst"], r["unit_gn_med"] = float(g.max()), float(np.median(g))
        if lab == "L" and A.lin_check:                          # superposition of L's unit responses == L's direct forward
            Fz = np.asarray(st["Fz"], np.float64)[sw[::8]]; assert np.abs(np.delete(Fz, T, axis=1)).max(initial=0) == 0
            t2, b2 = P.forward(s, Fz); q2 = np.concatenate([t2.numpy(), b2.numpy().reshape(len(Fz), -1)], 1).T
            lin = float(np.abs(HP @ (-Fz[:, T]).T - q2).max() / np.abs(q2).max()); r["lin_check"] = lin
        out.append(dict(r, label=lab, seed=seed, fam=fam, n_nodes=k, n_crit=int(len(crit))))
    return out


def q90(x):
    x = np.asarray(x, float); return float(np.quantile(x, .9)) if len(x) else float("nan")


def report(rows, meta, A):
    labs = list(dict.fromkeys(r["label"] for r in rows)); S = {}
    for lab in labs:
        for g in [f"{hs}_all" for hs in SETS] + [f"{hs}_{f}" for hs in SETS for f in FAMS]:
            hs, f = g.split("_"); sel = [r for r in rows if r["label"] == lab and r["set"] == hs and (f == "all" or r["fam"] == f)]
            if not sel: continue
            seeds = sorted(set(r["seed"] for r in sel)); d = dict(n_structures=len(sel) // len(seeds), seeds=seeds)
            for q in KEYS:
                per = [q90([r[q] for r in sel if r["seed"] == sd]) for sd in seeds]; d[q] = dict(P90_mean=float(np.mean(per)), per_seed=per)
            for q, thr in (("peak_regret", 0.01), ("peak_regret", 0.05), ("pat_regret", 0.01), ("pat_regret", 0.05)):
                d[f"{q}_share_le_{thr}"] = float(np.mean([r[q] <= thr for r in sel]))
            S.setdefault(lab, {})[g] = d
    json.dump(dict(meta=meta, summary=S, definitions=__doc__), open(os.path.join(A.out, f"infl_summary{A.tag}.json"), "w"), indent=1)
    L = [f"# Influence lines from the trained models — EXPLORATORY, development structures {A.start}..{A.start + A.n - 1} per family and set\n",
         "P90 over structures, mean over seeds, homogeneous / heterogeneous. Definitions: `code/eaai2_infl_L.py` docstring.",
         f"Linearity check (superposed unit responses of L vs direct forward of L): max rel. dev {meta['lin_check_max']:.1e}.\n",
         "| model | ordinate error (worst critical member) | ordinate error (median member) | peak-position loss | worst-length loss | extreme-value error | single unit force, worst node | single unit force, median node |", "|---|---|---|---|---|---|---|---|"]
    f2 = lambda lab, q: " / ".join(f"{S[lab][g][q]['P90_mean']:.3f}" for g in ("homog_all", "het_all"))
    for lab in labs: L.append(f"| {lab} | " + " | ".join(f2(lab, q) for q in KEYS) + " |")
    L += ["", "Share of structures (all seeds pooled) where placing the load by the model's influence line loses at most 1 % / 5 % of the true maximum:\n",
          "| model | set | peak position ≤1 % | ≤5 % | worst loaded length ≤1 % | ≤5 % |", "|---|---|---|---|---|---|"]
    for lab in labs:
        for g in ("homog_all", "het_all"):
            d = S[lab][g]; L.append(f"| {lab} | {g[:-4]} | {d['peak_regret_share_le_0.01']:.2f} | {d['peak_regret_share_le_0.05']:.2f} | {d['pat_regret_share_le_0.01']:.2f} | {d['pat_regret_share_le_0.05']:.2f} |")
    L += ["", "By family (ordinate error, worst critical member; extreme-value error):\n", "| model | " + " | ".join(f"{hs} {f}" for hs in SETS for f in FAMS) + " |", "|---|" + "---|" * 6]
    for lab in labs:
        L.append(f"| {lab} | " + " | ".join(f"{S[lab][f'{hs}_{f}']['il_err']['P90_mean']:.3f}, {S[lab][f'{hs}_{f}']['pat_valerr']['P90_mean']:.3f}" for hs in SETS for f in FAMS) + " |")
    open(os.path.join(A.out, f"infl_tables{A.tag}.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="eaai_v2/results/infl_dev"); ap.add_argument("--labels", default="L,U,Jft,N")
    ap.add_argument("--selection", default="eaai_v2/results/posttrain_dev_batch1/selection.json"); ap.add_argument("--start", type=int, default=100)
    ap.add_argument("--n", type=int, default=100); ap.add_argument("--families", default=",".join(FAMS)); ap.add_argument("--sets", default=",".join(SETS))
    ap.add_argument("--edit_w", default="sqrt2"); ap.add_argument("--threads", type=int, default=4); ap.add_argument("--tag", default="")
    ap.add_argument("--lin_check", type=int, default=1); ap.add_argument("--report", action="store_true")
    A = ap.parse_args(); os.chdir(Y2R); os.makedirs(A.out, exist_ok=True); rf = os.path.join(A.out, f"infl_rows{A.tag}.json")
    if A.report:
        d = json.load(open(rf)); return report(d["rows"], d["meta"], A)
    import eaai2_evalcore_L as C, eaai2_common_L as EC, eaai2_posttrain_L as PT
    C.init("true", "cpu", A.threads); DF.CORE = C; torch = C.torch
    models, ck = {}, {}
    for r in json.load(open(A.selection)):
        if r["label"] not in A.labels.split(","): continue
        assert r["util"] == "true" and C.sha256_file(r["selected"]["ckpt"]) == r["selected"]["sha256"], r["run"]
        models[(r["label"], int(r["seed"]))] = C.Predictor(r["model"], None, route="direct", model=PT.build(r))
        ck[f"{r['label']}_s{r['seed']}"] = r["selected"]
    print("models", list(models), flush=True); t0 = time.time(); rows = []
    for hs in A.sets.split(","):
        for fam in A.families.split(","):
            path = C.guard(os.path.join(EC.V2_DEV, f"test_{hs}_{fam}.pkl")); D = pickle.load(open(path, "rb"))
            Gs = D["graphs"][A.start:A.start + A.n]; del D; assert Gs
            for gi, G in enumerate(Gs):
                for r in structure(G, path, models, A, C): rows.append(dict(r, set=hs, gidx=A.start + gi))
                if gi % 20 == 0: print(hs, fam, gi, f"{time.time() - t0:.0f}s", flush=True)
            del Gs
    meta = dict(start=A.start, n=A.n, state="edit", edit_w=A.edit_w, wall_s=time.time() - t0, ckpts=ck,
                lin_check_max=float(max([r["lin_check"] for r in rows if "lin_check" in r], default=float("nan"))))
    json.dump(dict(meta=meta, rows=rows), open(rf, "w"), default=float); report(rows, meta, A)


if __name__ == "__main__":
    main()
