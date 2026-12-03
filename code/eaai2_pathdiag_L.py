"""EXPLORATORY development-set diagnostics of the two propagation paths of model L (new file, 2026-11-23; nothing existing is edited).
POST HOC: written after the v2 freeze and after the sealed predictions had been started, before any sealed result was looked at.
Development data only (eaai_v2/data/dev; eaai2_common_L.guard_v2 on every path). No training. Not part of the sealed evaluation.

Computation graph of L (models_loadlin_L.GNNLoadLin.loads): the load enters once, h^0_i = A(t_i) f_i (non-zero at loaded nodes only);
round k: h <- h + M_k h + S_k h + D_k C_k h  (M_k: one-hop member-graph mixing, S_k: node-wise, D_k C_k: mean-gather into a c-dim
graph state and scatter back); read-out of member (i, j) from [h^K_i ; h^K_j]. Hence WITHOUT the global path the response of a
member to a load at node a is exactly zero unless min(hop(a, i), hop(a, j)) <= K = 8 (hop = distance in the member graph).
dist(m, a) below is that minimum; entries with dist >= K + 1 can only be reached through the global path.

For every structure (state 'edit') and every loadable deck node a (unit downward force), as in eaai2_infl_L:
  H_FE (float64 FE, eaai2_defl_L.fe_units) and H_model for every model; ordinates in utilisation units I = H * w
  (w = 1/(fy A), 1/(fy W_y), 1/(fy W_z); torsion left out), MAIN members only.
  Models: the selected checkpoints of the labels in --labels (default L_e150, Lloc_e150, Lglob_e150, N_e150; N: force of the sweep
  magnitude P_ref, divided by P_ref) and, for every L, the PATH INTERVENTION "off": same frozen weights, scatter coefficients
  d^k set to 0 (global exchange of the load stream switched off at inference; the structure encoder is untouched).
Per (member m, node a):  E2 = sum_c (I_model - I_FE)^2,  A2 = sum_c I_FE^2,  Emax = max_c |I_model - I_FE|,  ref_m = max_{c,a} |I_FE|.
Per structure and distance bin (0, 1, ..., 8, >=9):
  rel_energy  sqrt(sum E2 / sum A2)            error relative to the true response in the same bin
  rel_own     median of sqrt(E2 / A2)          entry-wise relative error (each entry divided by its own true value)
  fixed_ref   mean of Emax / ref_m             error divided by the member's own peak ordinate (same structure, same member)
  share       sum A2 / sum over all bins       share of the true response energy in the bin
Diagnostic A: curves of L, Lloc (retrained without the global path), Lglob, N; Delta(d) = err(Lloc) - err(L), paired by structure.
Diagnostic B (frozen L): r_off = I_FE - I_off, delta = I_L - I_off;
  gain = sum r_off^2 - sum (r_off - delta)^2 = sum (2 r_off delta - delta^2)   per bin, reported as gain / sum A2 and gain / sum r_off^2;
  carried = sum delta^2 / sum I_L^2   (energy ratio; NOT a share: it exceeds 1 where the local-only part opposes the full response);
  proj    = <I_L, delta> / <I_L, I_L> = (sum I_L^2 + sum delta^2 - sum I_off^2) / (2 sum I_L^2)   (signed projection share; added in the
            metric audit of 2026-11-23);
  AGGREGATION: the diagnostic-B quantities are POOLED sums over structures and seeds (energy-weighted), whereas the diagnostic-A
  curves are means over structures of per-structure values, then means over seeds. "Paired" differences pair structures; models of
  equal seed number are independent trainings. The intervention zeroes d^k in all K rounds (the gather is then unused); the
  virtual node of the structure encoder is NOT touched, so structure coefficients are identical with the path on and off.
  the same for the 40 stored moving-load cases (sw_patch + sw_axle2) over all main members (no distance bin).
Checks written to the output: max |I| of Lloc and of L-off at dist >= 9 relative to the structure's largest ordinate (must be 0).

  python code/eaai2_pathdiag_L.py --out eaai_v2/results/pathdiag_dev [--start 100 --n 100] ; ... --report
"""
import argparse, json, os, pickle, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); Y2R = os.path.dirname(HERE); sys.path.insert(0, HERE)
import eaai2_defl_L as DF  # noqa: E402  (CPU only)
import eaai2_infl_L as IL  # noqa: E402  (weights, rows_of)

FAMS = ("arch", "girder", "vierendeel"); SETS = ("homog", "het"); KMAX = 8; NB = KMAX + 2
BINS = [str(d) for d in range(KMAX + 1)] + [f">={KMAX + 1}"]


def hops(s):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import shortest_path
    n = s.pos.shape[0]; e = np.concatenate([s.member_index.numpy(), s.beam_index.numpy()], 1)
    A = coo_matrix((np.ones(e.shape[1]), (e[0], e[1])), shape=(n, n))
    return shortest_path(A, directed=False, unweighted=True)


def H_of(C, model, s, T, scale=1.0, off=False):
    """(Mq, k) member forces per unit downward force at nodes T; off: global scatter of the load stream set to zero."""
    torch = C.torch; B = C.collate([s]); k = len(T)
    with torch.no_grad():
        S = model.structure(B)
        if off: S["ds"] = [torch.zeros_like(x) for x in S["ds"]]
        F = torch.zeros(k, s.pos.shape[0], 3); F[torch.arange(k), torch.as_tensor(T), 2] = -float(scale)
        o = model.loads(S, F)
    return (torch.cat([o["truss"].double(), o["beam"].double().reshape(k, -1)], 1).numpy() / scale).T


def per_member(I, rows):
    """I (Mq, k) -> list of (n_comp, k) arrays, one per member."""
    return [I[r] for r in rows]


def binstats(IP, IF, db, ref):
    """IP, IF lists per member of (n_comp, k); db (Mm, k) bin index; ref (Mm,)."""
    E2 = np.array([((p - f) ** 2).sum(0) for p, f in zip(IP, IF)]); A2 = np.array([(f ** 2).sum(0) for f in IF])
    Em = np.array([np.abs(p - f).max(0) for p, f in zip(IP, IF)]) / ref[:, None]; P2 = np.array([(p ** 2).sum(0) for p in IP])
    out = {}
    for b in range(NB):
        m = db == b
        if not m.any(): continue
        a2 = float(A2[m].sum()); nz = A2[m] > 0
        out[BINS[b]] = dict(n=int(m.sum()), E2=float(E2[m].sum()), A2=a2, P2=float(P2[m].sum()), fixed_ref=float(Em[m].mean()),
                            rel_own=float(np.median(np.sqrt(E2[m][nz] / A2[m][nz]))) if nz.any() else None)
    return out


def structure(G, path, models, A, C):
    import loadcases_L as LC
    torch = C.torch; b = C.load_npz(C.resolve_file(G["file"], None)); s = C.edited(b, G["e"], A.edit_w)
    Mt, Mb = s.member_index.shape[1], s.beam_index.shape[1]
    dk = LC.Deck(b.pos.numpy(), s.bc_mask_dof.numpy()); T = np.flatnonzero(dk.loadable); k = len(T)
    st = G["states"]["edit"]; kinds = np.array(list(st.get("kinds", G["kinds"]))); params = list(st.get("params", G["params"]))
    sw = np.flatnonzero((kinds == "sw_patch") | (kinds == "sw_axle2")); assert len(sw) == 40
    P_ref = float(params[int(np.flatnonzero(kinds == "sw_axle2")[0])]["Q"])
    main = (s.main.numpy() > 0) if getattr(s, "main", None) is not None else np.ones(Mb + Mt, bool); mm = np.flatnonzero(main)
    rows = [IL.rows_of(int(m), Mt, Mb) for m in mm]; allrows = np.concatenate(rows)
    ends = np.concatenate([s.beam_index.numpy().T, s.member_index.numpy().T], 0)[mm]          # util order: beams, trusses
    D = hops(s); dist = np.minimum(D[ends[:, 0]][:, T], D[ends[:, 1]][:, T]); assert np.isfinite(dist).all()
    db = np.minimum(dist, KMAX + 1).astype(int)
    _, HF = DF.fe_units(s, T); w = IL.weights(C, s); IFm = HF * w[:, None]; IF = per_member(IFm, rows)
    ref = np.array([np.abs(f).max() for f in IF]); assert (ref > 0).all(); top = float(ref.max())
    A2 = np.array([(f ** 2).sum(0) for f in IF]); tot = float(A2.sum())
    Fsw = -np.asarray(st["Fz"], np.float64)[sw][:, T].T                                        # (k, 40) coefficients of the unit columns
    base = dict(fam=C.set_fam(G, path)[1], n_nodes=int(s.pos.shape[0]), n_load=int(k), n_main=int(len(mm)), diam=int(D.max()),
                share={BINS[x]: float(A2[db == x].sum() / tot) for x in range(NB) if (db == x).any()},
                n_far=int((db == KMAX + 1).sum()), n_entries=int(db.size))
    out = []
    for (lab, seed), m in models.items():
        IPm = H_of(C, m, s, T, P_ref if lab.startswith("N") else 1.0) * w[:, None]; IP = per_member(IPm, rows)
        r = dict(base, label=lab, seed=seed, bins=binstats(IP, IF, db, ref))
        far = db == KMAX + 1
        if far.any(): r["far_max_rel"] = float(max(np.abs(p[:, f]).max() for p, f in zip(IP, far) if f.any()) / top)
        if lab.split("_")[0] == "L":                                                           # path intervention on the frozen L
            IOm = H_of(C, m, s, T, off=True) * w[:, None]; IO = per_member(IOm, rows); B = {}
            if far.any(): r["off_far_max_rel"] = float(max(np.abs(p[:, f]).max() for p, f in zip(IO, far) if f.any()) / top)
            R2o = np.array([((f - o) ** 2).sum(0) for f, o in zip(IF, IO)]); R2l = np.array([((f - p) ** 2).sum(0) for f, p in zip(IF, IP)])
            D2 = np.array([((p - o) ** 2).sum(0) for p, o in zip(IP, IO)]); P2 = np.array([(p ** 2).sum(0) for p in IP])
            O2 = np.array([(o ** 2).sum(0) for o in IO])
            for x in range(NB):
                q = db == x
                if q.any(): B[BINS[x]] = dict(r_off2=float(R2o[q].sum()), r_L2=float(R2l[q].sum()), d2=float(D2[q].sum()), A2=float(A2[q].sum()), P2=float(P2[q].sum()), O2=float(O2[q].sum()))
            qF, qO, qL = IFm[allrows] @ Fsw, IOm[allrows] @ Fsw, IPm[allrows] @ Fsw             # sweep cases, main members
            B["sweep"] = dict(r_off2=float(((qF - qO) ** 2).sum()), r_L2=float(((qF - qL) ** 2).sum()), d2=float(((qL - qO) ** 2).sum()),
                              A2=float((qF ** 2).sum()), P2=float((qL ** 2).sum()), O2=float((qO ** 2).sum()))
            r["interv"] = B
        out.append(r)
    return out


def _agg(vals):
    v = np.array([x for x in vals if x is not None and np.isfinite(x)], float)
    return dict(mean=float(v.mean()), median=float(np.median(v)), n=int(len(v))) if len(v) else None


def curves(rows, lab, keyf):
    """per-structure value per bin -> mean over structures, mean over seeds."""
    seeds = sorted({r["seed"] for r in rows if r["label"] == lab}); o = {}
    for b in BINS:
        per = []
        for sd in seeds:
            a = _agg([keyf(r["bins"][b]) for r in rows if r["label"] == lab and r["seed"] == sd and b in r["bins"]])
            if a: per.append(a)
        if per: o[b] = dict(mean=float(np.mean([p["mean"] for p in per])), median=float(np.mean([p["median"] for p in per])), n=per[0]["n"])
    return o


KEYF = dict(rel_energy=lambda d: (d["E2"] / d["A2"]) ** 0.5 if d["A2"] > 0 else None, rel_own=lambda d: d["rel_own"], fixed_ref=lambda d: d["fixed_ref"])


def paired(rows, la, lb, key, sel=lambda r: True):
    """Delta = err(la) - err(lb) per structure (same set, file index, seed number), per bin: mean, share > 0."""
    ix = lambda lab: {(r["set"], r["fam"], r["gidx"], r["seed"]): r for r in rows if r["label"] == lab and sel(r)}
    Ra, Rb = ix(la), ix(lb); o = {}
    for b in BINS:
        d = []
        for kk in Ra.keys() & Rb.keys():
            if b in Ra[kk]["bins"]:
                x, y = KEYF[key](Ra[kk]["bins"][b]), KEYF[key](Rb[kk]["bins"][b])
                if x is not None and y is not None: d.append(x - y)
        if d: o[b] = dict(mean=float(np.mean(d)), median=float(np.median(d)), share_pos=float(np.mean(np.array(d) > 0)), n=len(d))
    return o


def interv(rows, lab, sel=lambda r: True):
    R = [r for r in rows if r["label"] == lab and "interv" in r and sel(r)]; o = {}
    for b in BINS + ["sweep"]:
        X = [r["interv"][b] for r in R if b in r["interv"]]
        if not X: continue
        g = np.array([x["r_off2"] - x["r_L2"] for x in X]); ro = np.array([x["r_off2"] for x in X]); a = np.array([x["A2"] for x in X])
        d2 = np.array([x["d2"] for x in X]); p2 = np.array([x["P2"] for x in X]); rl = np.array([x["r_L2"] for x in X])
        o2 = np.array([x.get("O2", np.nan) for x in X])
        o[b] = dict(n=len(X), proj=float((p2.sum() + d2.sum() - o2.sum()) / (2 * p2.sum())) if p2.sum() > 0 else None, gain_over_A2=float(g.sum() / a.sum()), gain_over_roff2=float(g.sum() / ro.sum()), share_struct_gain_pos=float(np.mean(g > 0)),
                    err_off_rel=float((ro.sum() / a.sum()) ** 0.5), err_L_rel=float((rl.sum() / a.sum()) ** 0.5), carried=float(d2.sum() / p2.sum()) if p2.sum() > 0 else None)
    return o


def report(rows, meta, A):
    labs = list(dict.fromkeys(r["label"] for r in rows)); S = dict(curves={}, delta={}, interv={}, checks={})
    for lab in labs: S["curves"][lab] = {k: curves(rows, lab, f) for k, f in KEYF.items()}
    one = [r for r in rows if r["label"] == labs[0] and r["seed"] == min(x["seed"] for x in rows if x["label"] == labs[0])]
    S["share"] = {b: float(np.mean([r["share"].get(b, 0.0) for r in one])) for b in BINS}
    S["structures"] = dict(n=len(one), with_far=int(sum(r["n_far"] > 0 for r in one)), far_entry_share=float(sum(r["n_far"] for r in one) / sum(r["n_entries"] for r in one)),
                           diam_q=[float(np.quantile([r["diam"] for r in one], q)) for q in (0, .25, .5, .75, 1)])
    dq = np.quantile([r["diam"] for r in one], [1 / 3, 2 / 3])
    strata = {"all": lambda r: True, "homog": lambda r: r["set"] == "homog", "het": lambda r: r["set"] == "het"}
    strata.update({f: (lambda r, f=f: r["fam"] == f) for f in FAMS})
    strata.update({"diam_small": lambda r: r["diam"] <= dq[0], "diam_mid": lambda r: dq[0] < r["diam"] <= dq[1], "diam_large": lambda r: r["diam"] > dq[1]})
    suf = sorted({lab.split("_", 1)[1] if "_" in lab else "" for lab in labs})
    for sx in suf:
        t = lambda x: x + ("_" + sx if sx else "")
        for a, b in (("Lloc", "L"), ("Lglob", "L"), ("N", "L")):
            if t(a) in labs and t(b) in labs:
                S["delta"][f"{t(a)}-{t(b)}"] = {k: {g: paired(rows, t(a), t(b), k, f) for g, f in strata.items()} for k in KEYF}
        if t("L") in labs: S["interv"][t("L")] = {g: interv(rows, t("L"), f) for g, f in strata.items()}
    for key in ("far_max_rel", "off_far_max_rel"):
        for lab in labs:
            v = [r[key] for r in rows if r["label"] == lab and key in r]
            if v: S["checks"][f"{key}:{lab}"] = float(max(v))
    json.dump(dict(meta=meta, summary=S, definitions=__doc__), open(os.path.join(A.out, f"pathdiag_summary{A.tag}.json"), "w"), indent=1)
    f3 = lambda x: "–" if x is None else f"{x:.3f}"
    L = [f"# Propagation-path diagnostics — EXPLORATORY, post hoc, development structures {A.start}..{A.start + A.n - 1} per family and set\n",
         "Definitions: `code/eaai2_pathdiag_L.py` docstring. dist = hop distance from the loaded node to the nearer end node of the member; "
         f"without the global path only dist <= {KMAX} can be reached.",
         f"Structures: {S['structures']['n']}; with at least one entry at dist >= {KMAX + 1}: {S['structures']['with_far']}; share of such entries: {S['structures']['far_entry_share']:.3f}; "
         f"graph diameter min/Q1/median/Q3/max: {S['structures']['diam_q']}.", "Checks (must be 0): " + ", ".join(f"{k} = {v:.1e}" for k, v in S["checks"].items()) + "\n",
         "## Share of the true response energy per distance bin\n", "| " + " | ".join(BINS) + " |", "|" + "---|" * NB, "| " + " | ".join(f3(S["share"][b]) for b in BINS) + " |"]
    for k in KEYF:
        L += ["", f"## Diagnostic A — {k} by distance (mean over structures, mean over seeds)\n", "| model | " + " | ".join(BINS) + " |", "|---|" + "---|" * NB]
        for lab in labs: L.append(f"| {lab} | " + " | ".join(f3(S["curves"][lab][k].get(b, {}).get("mean")) for b in BINS) + " |")
        for c, d in S["delta"].items():
            L += ["", f"Paired difference {c} ({k}): mean (share of structures > 0)\n", "| stratum | " + " | ".join(BINS) + " |", "|---|" + "---|" * NB]
            for g in strata:
                L.append(f"| {g} | " + " | ".join((f"{d[k][g][b]['mean']:+.3f} ({d[k][g][b]['share_pos']:.2f})" if b in d[k][g] else "–") for b in BINS) + " |")
    for lab, d in S["interv"].items():
        cols = BINS + ["sweep"]
        L += ["", f"## Diagnostic B — path intervention on the frozen {lab} (global scatter of the load stream off)\n"]
        for g in strata:
            L += [f"Stratum {g}:\n", "| quantity | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
            for q, name in (("err_off_rel", "error with the path off (rel. energy)"), ("err_L_rel", "error of L (rel. energy)"), ("gain_over_roff2", "share of the off-error removed by the path"),
                            ("gain_over_A2", "gain / true energy"), ("share_struct_gain_pos", "share of structures with gain > 0"), ("carried", "energy of the path's contribution / energy of L's response (can exceed 1)"), ("proj", "projection share <I_L, I_L - I_off> / <I_L, I_L>")):
                L.append(f"| {name} | " + " | ".join(f3(d[g].get(b, {}).get(q)) for b in cols) + " |")
            L.append("")
    open(os.path.join(A.out, f"pathdiag_tables{A.tag}.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L[:60]))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="eaai_v2/results/pathdiag_dev"); ap.add_argument("--labels", default="L_e150,Lloc_e150,Lglob_e150,N_e150")
    ap.add_argument("--freeze", default="eaai_v2/protocol/FREEZE_v2.json", help="run list only (protocol file; no sealed data is read)")
    ap.add_argument("--start", type=int, default=100); ap.add_argument("--n", type=int, default=100); ap.add_argument("--families", default=",".join(FAMS))
    ap.add_argument("--sets", default=",".join(SETS)); ap.add_argument("--edit_w", default="sqrt2"); ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--tag", default=""); ap.add_argument("--report", action="store_true")
    A = ap.parse_args(); os.chdir(Y2R); os.makedirs(A.out, exist_ok=True); rf = os.path.join(A.out, f"pathdiag_rows{A.tag}.json")
    import eaai2_common_L as EC
    EC.guard_v2(A.out)
    if A.report:
        d = json.load(open(rf)); return report(d["rows"], d["meta"], A)
    import eaai2_evalcore_L as C, eaai2_predictx_L as PXX
    PT = PXX.PT; C.init("true", "cpu", A.threads); DF.CORE = C
    runs = [r["run"] for r in json.load(open(A.freeze))["runs"]]; PXX.register(runs); models, ck = {}, {}
    for r in PT.selection(runs):
        if r["label"] not in A.labels.split(","): continue
        assert r["util"] == "true" and r["sha_ok"], r["run"]
        models[(r["label"], int(r["seed"]))] = PT.build(r).eval(); ck[f"{r['label']}_s{r['seed']}"] = r["selected"]
    print("models", list(models), flush=True); t0 = time.time(); rows = []
    for hs in A.sets.split(","):
        for fam in A.families.split(","):
            path = C.guard(os.path.join(EC.V2_DEV, f"test_{hs}_{fam}.pkl")); D = pickle.load(open(path, "rb"))
            Gs = D["graphs"][A.start:A.start + A.n]; del D; assert Gs
            for gi, G in enumerate(Gs):
                for r in structure(G, path, models, A, C): rows.append(dict(r, set=hs, gidx=A.start + gi))
                if gi % 20 == 0: print(hs, fam, gi, f"{time.time() - t0:.0f}s", flush=True)
            del Gs
    meta = dict(start=A.start, n=A.n, state="edit", edit_w=A.edit_w, wall_s=time.time() - t0, ckpts=ck, labels=A.labels, K=KMAX)
    json.dump(dict(meta=meta, rows=rows), open(rf, "w"), default=float); report(rows, meta, A)


if __name__ == "__main__":
    main()
