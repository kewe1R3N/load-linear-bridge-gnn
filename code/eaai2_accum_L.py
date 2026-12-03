"""EXPLORATORY development-set analysis (new file; nothing existing is edited): how errors of individual influence coefficients
add up at the governing moving-load placement, for the exactly load-linear models L, U, Jft and G.

Question. L predicts the moving-load utilisation envelope (sw_both) better than U, Jft and G, although its single influence
ordinates are not uniformly better (e.g. girders). Is that because L's coefficient errors are smaller (gross), or because they
cancel more under superposition (net / gross), or both?

Per structure (state 'edit'), with T = loadable deck nodes (loadcases_L.Deck.loadable), k = |T|:
  H_FE  (Mq, k)  float64 FE member forces for a unit DOWNWARD force at each node of T (eaai2_defl_L.fe_units)
  H_mod (Mq, k)  model forward of a -1 N force at each node (Predictor.forward); dH = H_mod - H_FE
  rows q = [truss N (Mt) | beam basic forces (Mb x 6: N, T, My_i, My_j, Mz_i, Mz_j)]; torsion T is not used (it is not in the
  utilisation formula).
  Sweep cases p = the 40 stored sw_patch + sw_axle2 cases of the structure (primary envelope sw_both); p_j = downward nodal
  load at deck node j (stored loads are zero off T: asserted). FE forces of case p: H_FE p (checked against the stored labels).
  Utilisation (util --true, as eaai2_evalcore_L.util_batch): beam u = |N|/(fy A) + max over ends e of (|My_e|/(fy W_y) +
  |Mz_e|/(fy W_z)); truss u = |N|/(fy A). Main members only (non-main set to 0, as the endpoint).
  Umax = max over main members and sweep cases of the FE utilisation. Critical members = main members with FE envelope
  >= 0.5 Umax (the endpoint's governing set). Governing pair (m*, p*) = argmax over (main member, case) of FE utilisation.
  Per-member results: each critical member m at its own FE-worst case p*(m).

Per (member m, case p), components c in {N, My, Mz}; for beams My / Mz are taken at the END that governs the FE utilisation
of m at p (truss: N only). Row h_F = H_FE[(m,c)], h_P = H_mod[(m,c)], dh = h_P - h_F; F_c = p . h_F; w_c = utilisation weight.
  e_j      = p_j dh_j (contribution of node j to the force error of component c)
  net      = |sum_j e_j|,  gross = sum_j |e_j|,  r = net / gross,  rs = net / sqrt(sum_j e_j^2)  (~1: random signs)
  *_rel    = net, gross / |F_c|          (only when w_c |F_c| >= 0.05 Umax, else NaN)
  *_u      = w_c net, w_c gross / Umax   (utilisation units, normalised as the endpoint)
  alpha    = argmin ||h_P - alpha h_F|| over ALL k deck nodes = h_P.h_F / h_F.h_F;  am1 = alpha - 1
  expl     = ||(alpha - 1) h_F||^2 / ||dh||^2   (share of the row's coefficient-error energy that is a pure scale error)
  scl_net  = (alpha - 1) F_c / sum_j e_j     (share of the signed force error at p that the scale error alone predicts)
  lag1     = Pearson correlation of (dh_j, dh_j') over adjacent loadable nodes j, j' of the same deck line; lag1u = the
             uncentred version sum dh_j dh_j' / sqrt(sum dh_j^2 sum dh_j'^2) (also sees a common offset)
Utilisation level (sign-linearised; the utilisation is |.|-based so it is not linear in the forces): with s_c = sign(F_c^FE)
  e^u_{c,j} = w_c s_c e_{c,j};  pooled over c and j:  u_net = |sum e^u| / Umax, u_gross = sum |e^u| / Umax, u_r, u_rs.
  sum e^u / Umax = the utilisation error at (m, p) to first order (exact unless a force changes sign or the governing end
  changes). Also stored: du_case = (u_mod - u_FE)(m, p) / Umax exact, and du_env = (env_mod - env_FE)(m) / Umax.
  dom = the component with the largest share w_c |F_c| of the FE utilisation; am1_dom, expl_dom, lag1_dom refer to it.
Per-coefficient accuracy: |dh_j| / max_j |h_F| over critical members x rows {N, My_i, My_j, Mz_i, Mz_j} x nodes; per structure
  median and P90 (coef_med, coef_p90).
Checks: (a) H_mod p == model prediction for all 40 sweep cases (L, G: direct forward of the case loads; U, Jft: their
  evaluation route, super-position at the deck nodes), max relative deviation; (b) H_FE p == stored FE labels; (c) envelope
  error env_gn (main members) recomputed from H_mod, H_FE -> P90 per group (to compare with the known endpoint values).
Aggregation: per seed, median and P90 over structures; mean over seeds. Paired: per structure seed-mean, share of structures
  where L's value is lower than the other model's.

Data: eaai_v2/data/dev/test_{homog,het}_{fam}.pkl, structures [--start, --start + --n) (default 100..199). Development data
only (eaai2_common_L.guard_v2 on every path); CPU only.

  python code/eaai2_accum_L.py --out eaai_v2/results/accum_dev --sets homog [--start 100 --n 100] --tag _homog
  python code/eaai2_accum_L.py --out eaai_v2/results/accum_dev --report --rows rowsA.json,rowsB.json
"""
import argparse, glob, json, os, pickle, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); Y2R = os.path.dirname(HERE); sys.path.insert(0, HERE)
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import eaai2_defl_L as DF  # noqa: E402  (CPU only)
import eaai2_infl_L as IN  # noqa: E402  (weights)

FAMS = ("arch", "girder", "vierendeel"); SETS = ("homog", "het"); COMPS = ("N", "My", "Mz")
CKEYS = ("net_rel", "gross_rel", "r", "rs", "net_u", "gross_u", "am1", "expl", "scl_net", "lag1", "lag1u")
UKEYS = ("u_net", "u_gross", "u_r", "u_rs", "du_case", "du_env", "du_lin", "lin_gap", "am1_dom", "expl_dom", "lag1_dom", "lag1u_dom")


def util_np(q, w, Mt, Mb):
    """q (C, Mq) -> utilisation (C, Mb + Mt) in util order [beams, trusses] (util --true)."""
    a = np.abs(q) * w; t = a[:, :Mt]; b = a[:, Mt:].reshape(len(q), Mb, 6)
    ub = b[..., 0] + np.maximum(b[..., 2] + b[..., 4], b[..., 3] + b[..., 5])
    return np.concatenate([ub, t], 1)


def lag1(d, pa, pb):
    if len(pa) < 3: return float("nan"), float("nan")
    x, y = d[pa], d[pb]; sx, sy = x.std(), y.std()
    c = float(np.mean((x - x.mean()) * (y - y.mean())) / (sx * sy)) if sx > 0 and sy > 0 else float("nan")
    den = np.sqrt((x * x).sum() * (y * y).sum()); cu = float((x * y).sum() / den) if den > 0 else float("nan")
    return c, cu


def analyse_member(m, pc, P, HF, HP, QF, w, Mt, Mb, Umax, uPc, uFc, envP, envF, pa, pb):
    p = P[pc]; qf = QF[pc]
    if m >= Mb: rows = {"N": m - Mb}
    else:
        r0 = Mt + 6 * m; aw = np.abs(qf) * w
        e = 0 if aw[r0 + 2] + aw[r0 + 4] >= aw[r0 + 3] + aw[r0 + 5] else 1
        rows = {"N": r0, "My": r0 + 2 + e, "Mz": r0 + 4 + e}
    out = {}; eu_all = []; share = {}
    for c, r in rows.items():
        hF, hP = HF[r], HP[r]; dh = hP - hF; ej = p * dh; F = float(p @ hF); S = float(ej.sum())
        net, gross, l2 = abs(S), float(np.abs(ej).sum()), float(np.sqrt((ej * ej).sum()))
        nF = float(hF @ hF); alpha = float(hP @ hF / nF) if nF > 0 else float("nan"); dd = float(dh @ dh)
        big = w[r] * abs(F) >= 0.05 * Umax; l1, l1u = lag1(dh, pa, pb)
        out[c] = dict(net_rel=net / abs(F) if big else float("nan"), gross_rel=gross / abs(F) if big else float("nan"),
                      r=net / gross if gross > 0 else float("nan"), rs=net / l2 if l2 > 0 else float("nan"),
                      net_u=w[r] * net / Umax, gross_u=w[r] * gross / Umax, am1=alpha - 1,
                      expl=(alpha - 1) ** 2 * nF / dd if dd > 0 else float("nan"),
                      scl_net=(alpha - 1) * F / S if (S != 0 and big) else float("nan"), lag1=l1, lag1u=l1u,
                      sgn_err=float(np.sign(S) * np.sign(F)))        # +1: |F| over-predicted (to first order)
        share[c] = w[r] * abs(F); eu_all.append(w[r] * np.sign(F) * ej)
    eu = np.concatenate(eu_all); S = float(eu.sum()); g = float(np.abs(eu).sum()); l2 = float(np.sqrt((eu * eu).sum()))
    dom = max(share, key=share.get)
    U = dict(u_net=abs(S) / Umax, u_gross=g / Umax, u_r=abs(S) / g if g > 0 else float("nan"), u_rs=abs(S) / l2 if l2 > 0 else float("nan"),
             du_lin=S / Umax, lin_gap=abs(S / Umax - float(uPc[m] - uFc[m]) / Umax), du_case=float(uPc[m] - uFc[m]) / Umax, du_env=float(envP[m] - envF[m]) / Umax,
             am1_dom=out[dom]["am1"], expl_dom=out[dom]["expl"], lag1_dom=out[dom]["lag1"], lag1u_dom=out[dom]["lag1u"], dom=dom,
             dom_share=share[dom] / max(sum(share.values()), 1e-300))
    return out, U


def structure(G, path, models, A, C):
    import loadcases_L as LC
    torch = C.torch; b = C.load_npz(C.resolve_file(G["file"], None)); s = C.edited(b, G["e"], A.edit_w)
    Mt, Mb = s.member_index.shape[1], s.beam_index.shape[1]; n = s.pos.shape[0]
    dk = LC.Deck(b.pos.numpy(), s.bc_mask_dof.numpy()); T = np.flatnonzero(dk.loadable); k = len(T); col = -np.ones(n, int); col[T] = np.arange(k)
    pa, pb = [], []
    for ids, *_ in dk.lines:
        cc = col[ids]
        for i in range(len(cc) - 1):
            if cc[i] >= 0 and cc[i + 1] >= 0: pa.append(cc[i]); pb.append(cc[i + 1])
    pa, pb = np.array(pa, int), np.array(pb, int)
    st = G["states"]["edit"]; kinds = np.array(list(st.get("kinds", G["kinds"])))
    sw = np.flatnonzero((kinds == "sw_patch") | (kinds == "sw_axle2")); assert len(sw) == 40
    Fz = np.asarray(st["Fz"], np.float64)[sw]; assert np.abs(np.delete(Fz, T, axis=1)).max(initial=0) == 0
    P = -Fz[:, T]
    main = (s.main.double().numpy() if getattr(s, "main", None) is not None else np.ones(Mb + Mt))
    w = IN.weights(C, s)
    _, HF = DF.fe_units(s, T); QF = P @ HF.T
    qs = np.concatenate([np.asarray(st["tN"], np.float64)[sw], np.asarray(st["qb"], np.float64)[sw].reshape(40, -1)], 1)
    fe_dev = float(np.abs(QF - qs).max() / np.abs(qs).max())
    uF = util_np(QF, w, Mt, Mb) * main
    uchk = (C.util_batch(s, torch.tensor(QF[:, :Mt]), torch.tensor(QF[:, Mt:].reshape(40, Mb, 6))).numpy() * main)
    util_dev = float(np.abs(uF - uchk).max() / uchk.max())
    envF = uF.max(0); Umax = float(envF.max()); crit = np.flatnonzero(envF >= 0.5 * Umax); mstar = int(envF.argmax())
    pw = uF.argmax(0)                                          # FE-worst case of every member
    gov = envF >= 0.5 * Umax
    # rows for coefficient accuracy: all non-torsion rows of critical members
    crows = np.concatenate([IN.rows_of(m, Mt, Mb) for m in crit])
    U1 = np.zeros((k, n)); U1[np.arange(k), T] = -1.0
    fam = C.set_fam(G, path)[1]; out = []
    for (lab, seed), Pr in models.items():
        tP, bP = Pr.forward(s, U1); HP = np.concatenate([tP.numpy(), bP.numpy().reshape(k, -1)], 1).T
        QP = P @ HP.T
        t2, b2 = Pr.predict(s, Fz, ld=T); q2 = np.concatenate([t2.numpy(), b2.numpy().reshape(40, -1)], 1)
        lin = float(np.abs(QP - q2).max() / np.abs(q2).max())
        uP = util_np(QP, w, Mt, Mb) * main; envP = uP.max(0)
        env_gn = float(np.abs(envP - envF)[gov].max() / Umax)
        u2 = util_np(q2, w, Mt, Mb) * main; env_gn_direct = float(np.abs(u2.max(0) - envF)[gov].max() / Umax)
        res = {}
        for m in crit:
            pc = int(pw[m]); res[int(m)] = analyse_member(m, pc, P, HF, HP, QF, w, Mt, Mb, Umax, uP[pc], uF[pc], envP, envF, pa, pb)
        gc, gu = res[mstar]
        rec = dict(label=lab, seed=seed, fam=fam, n_nodes=k, n_crit=int(len(crit)), mstar=mstar, pstar=int(pw[mstar]),
                   mstar_truss=bool(mstar >= Mb), lin_dev=lin, fe_dev=fe_dev, util_dev=util_dev, env_gn=env_gn, env_gn_direct=env_gn_direct,
                   gov={**{f"{c}_{q}": gc[c][q] for c in gc for q in gc[c]}, **gu})
        mem = {}
        for q in UKEYS: mem[q] = float(np.nanmedian([res[m][1][q] for m in res]))
        for c in COMPS:
            for q in CKEYS:
                v = [res[m][0][c][q] for m in res if c in res[m][0]]; mem[f"{c}_{q}"] = float(np.nanmedian(v)) if len(v) and np.isfinite(v).any() else float("nan")
        # the critical member with the largest envelope error (the one that sets env_gn)
        mw = int(crit[np.argmax(np.abs(envP - envF)[crit])]); wc, wu = res[mw]
        rec["mem_med"] = mem; rec["worst"] = {**{f"{c}_{q}": wc[c][q] for c in wc for q in wc[c]}, **{q: wu[q] for q in UKEYS}}
        rec["worst_is_mstar"] = bool(mw == mstar)
        cf = np.abs(HP[crows] - HF[crows]) / np.maximum(np.abs(HF[crows]).max(1, keepdims=True), 1e-300)
        rec["coef_med"], rec["coef_p90"] = float(np.median(cf)), float(np.quantile(cf, .9))
        out.append(rec)
    return out


# --------------------------------------------------------------------------------------------------------------- report
def qs(x, q):
    x = np.asarray(x, float); x = x[np.isfinite(x)]; return float(np.quantile(x, q)) if len(x) else float("nan")


def get(r, path):
    a, b = path.split(":")
    return r["gov"].get(b, np.nan) if a == "gov" else r["mem_med"].get(b, np.nan) if a == "mem" else r["worst"].get(b, np.nan) if a == "worst" else r.get(b, np.nan)


def metric_paths(r0):
    ps = [f"top:{q}" for q in ("env_gn", "env_gn_direct", "coef_med", "coef_p90", "lin_dev", "fe_dev")]
    ps += [f"gov:{q}" for q in r0["gov"] if q not in ("dom",)] + [f"mem:{q}" for q in r0["mem_med"]] + [f"worst:{q}" for q in r0["worst"] if q != "dom"]
    return ps


def groups():
    return [f"{hs}_all" for hs in SETS] + [f"{hs}_{f}" for hs in SETS for f in FAMS] + [f"pooled_{f}" for f in FAMS]


def in_group(r, g):
    hs, f = g.split("_"); return (hs == "pooled" or r["set"] == hs) and (f == "all" or r["fam"] == f)


def report(rows, meta, A):
    labs = [l for l in ("L", "U", "Jft", "G") if any(r["label"] == l for r in rows)]
    paths = metric_paths(rows[0]); S = {}
    for lab in labs:
        for g in groups():
            sel = [r for r in rows if r["label"] == lab and in_group(r, g)]
            if not sel: continue
            seeds = sorted(set(r["seed"] for r in sel)); d = dict(n_structures=len(sel) // len(seeds), seeds=seeds)
            for p in paths:
                med = [qs([get(r, p) for r in sel if r["seed"] == sd], .5) for sd in seeds]
                p90 = [qs([get(r, p) for r in sel if r["seed"] == sd], .9) for sd in seeds]
                d[p] = dict(median=float(np.nanmean(med)), P90=float(np.nanmean(p90)), median_per_seed=med, P90_per_seed=p90)
            for p in ("gov:am1_dom", "mem:am1_dom", "gov:My_am1", "gov:N_am1", "gov:Mz_am1"):
                v = np.array([get(r, p) for r in sel], float); v = v[np.isfinite(v)]
                d[f"{p}_share_under"] = float(np.mean(v < 0)) if len(v) else float("nan")
                d[f"{p}_abs_median"] = float(np.median(np.abs(v))) if len(v) else float("nan")
            v = np.array([get(r, "gov:du_lin") for r in sel], float); d["gov:share_du_lin_negative"] = float(np.mean(v < 0))
            v = [r["gov"]["dom"] for r in sel]; d["gov:dom_counts"] = {c: int(v.count(c)) for c in COMPS}
            S.setdefault(lab, {})[g] = d
    # paired comparisons on seed-mean per structure
    key = lambda r: (r["set"], r["fam"], r["gidx"])
    def seedmean(lab, p):
        acc = {}
        for r in rows:
            if r["label"] == lab: acc.setdefault(key(r), []).append(get(r, p))
        return {k_: float(np.nanmean(v)) for k_, v in acc.items()}
    PAIR = {}
    for other in [l for l in labs if l != "L"]:
        for p in ("gov:u_net", "gov:u_gross", "gov:u_r", "gov:u_rs", "gov:N_net_u", "gov:N_gross_u", "gov:N_r", "gov:My_net_u", "gov:My_gross_u", "gov:My_r",
                  "gov:Mz_net_u", "gov:Mz_gross_u", "gov:Mz_r", "mem:u_net", "mem:u_gross", "mem:u_r", "top:env_gn", "top:coef_med"):
            a, b = seedmean("L", p), seedmean(other, p)
            for g in groups():
                ks = [k_ for k_ in a if k_ in b and in_group(dict(set=k_[0], fam=k_[1]), g) and np.isfinite(a[k_]) and np.isfinite(b[k_])]
                if ks: PAIR.setdefault(f"L_vs_{other}", {}).setdefault(g, {})[p] = dict(share_L_lower=float(np.mean([a[k_] < b[k_] for k_ in ks])), n=len(ks))
    meta = dict(meta, n_rows=len(rows))
    json.dump(dict(exploratory=True, meta=meta, summary=S, paired=PAIR, definitions=__doc__), open(os.path.join(A.out, f"accum_summary{A.tag}.json"), "w"), indent=1, default=float)
    tables(S, PAIR, labs, meta, A)


def tables(S, PAIR, labs, meta, A):
    HG = ("homog_all", "het_all")
    f = lambda lab, p, st="median", g=HG: " / ".join(f"{S[lab][x][p][st]:.3f}" for x in g)
    L = [f"# Error accumulation at the governing moving-load placement — EXPLORATORY, development structures {meta['start']}..{meta['start'] + meta['n'] - 1} per family and set\n",
         "Definitions: `code/eaai2_accum_L.py` docstring. Values: homogeneous / heterogeneous; statistic over structures per seed, then mean over 3 seeds.",
         "Utilisation units = normalised by the structure's maximum FE utilisation (main members, sw_both), as the endpoint.\n",
         f"Checks: H_mod p vs model prediction, max rel. dev per model: " + ", ".join(f"{l} {meta['lin_dev_max'][l]:.1e}" for l in labs)
         + f"; H_FE p vs stored FE labels {meta['fe_dev_max']:.1e}; numpy util vs util_batch {meta['util_dev_max']:.1e}.\n",
         "## 1. Envelope error recomputed from the matrices (P90 over structures) vs known endpoint values\n",
         "| model | env_gn P90 (this run) | known P90 | env_gn from model's own prediction route (P90) |", "|---|---|---|---|"]
    known = dict(L="0.042 / 0.056", U="0.100 / 0.133", Jft="0.101 / 0.141", G="0.158 / 0.187")
    for lab in labs: L.append(f"| {lab} | {f(lab, 'top:env_gn', 'P90')} | {known[lab]} | {f(lab, 'top:env_gn_direct', 'P90')} |")
    L += ["", "## 2. Main table: governing pair (m*, p*), utilisation level (sign-linearised, pooled over N, My, Mz and nodes)\n",
          "Median over structures (P90 in brackets for gross and net).\n",
          "| model | gross (u) | net (u) | r = net/gross | net/sqrt(sum e^2) | alpha-1 (dom. comp.) | |alpha-1| | share alpha<1 | explained share (scale) | lag-1 corr of dH | linearisation gap (P90) |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for lab in labs:
        L.append(f"| {lab} | {f(lab, 'gov:u_gross')} ({f(lab, 'gov:u_gross', 'P90')}) | {f(lab, 'gov:u_net')} ({f(lab, 'gov:u_net', 'P90')}) | {f(lab, 'gov:u_r')} | {f(lab, 'gov:u_rs')} | "
                 f"{f(lab, 'gov:am1_dom')} | " + " / ".join(f"{S[lab][x]['gov:am1_dom_abs_median']:.3f}" for x in HG) + " | "
                 + " / ".join(f"{S[lab][x]['gov:am1_dom_share_under']:.2f}" for x in HG) + f" | {f(lab, 'gov:expl_dom')} | {f(lab, 'gov:lag1_dom')} | {f(lab, 'gov:lin_gap', 'P90')} |")
    L += ["", "## 3. By component at the governing pair (median over structures; gross_u, net_u in utilisation units; rel = / |F_c|)\n",
          "| model | comp | gross_u | net_u | gross_rel | net_rel | r | net/sqrt(sum e^2) | alpha-1 | explained | scl_net | lag-1 | lag-1 uncentred |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for lab in labs:
        for c in COMPS:
            L.append(f"| {lab} | {c} | " + " | ".join(f(lab, f"gov:{c}_{q}") for q in ("gross_u", "net_u", "gross_rel", "net_rel", "r", "rs", "am1", "expl", "scl_net", "lag1", "lag1u")) + " |")
    L += ["", "## 4. Per critical member at its own FE-worst case (median over members per structure, then median over structures)\n",
          "| model | gross (u) | net (u) | r | net/sqrt(sum e^2) | alpha-1 (dom.) | explained | lag-1 |", "|---|---|---|---|---|---|---|---|"]
    for lab in labs:
        L.append(f"| {lab} | " + " | ".join(f(lab, f"mem:{q}") for q in ("u_gross", "u_net", "u_r", "u_rs", "am1_dom", "expl_dom", "lag1_dom")) + " |")
    L += ["", "Member that sets env_gn (largest envelope error among critical members), median over structures:\n",
          "| model | gross (u) | net (u) | r | net/sqrt(sum e^2) | alpha-1 (dom.) | explained | du_env P90 |", "|---|---|---|---|---|---|---|---|"]
    for lab in labs:
        L.append(f"| {lab} | " + " | ".join(f(lab, f"worst:{q}") for q in ("u_gross", "u_net", "u_r", "u_rs", "am1_dom", "expl_dom")) + f" | {f(lab, 'worst:du_env', 'P90')} |")
    L += ["", "## 5. Per-coefficient accuracy |dH| / max|H_FE| of the row (critical members, non-torsion rows, all deck nodes)\n",
          "| model | per-structure median (median over str.) | per-structure P90 (median over str.) |", "|---|---|---|"]
    for lab in labs: L.append(f"| {lab} | {f(lab, 'top:coef_med')} | {f(lab, 'top:coef_p90')} |")
    L += ["", "## 6. By family (governing pair, utilisation level, median; homog / het)\n",
          "| model | family | gross (u) | net (u) | r | net/sqrt(sum e^2) | alpha-1 (dom.) | explained | env_gn P90 |", "|---|---|---|---|---|---|---|---|---|"]
    for lab in labs:
        for fm in FAMS:
            g = (f"homog_{fm}", f"het_{fm}")
            L.append(f"| {lab} | {fm} | " + " | ".join(f(lab, f"gov:{q}", "median", g) for q in ("u_gross", "u_net", "u_r", "u_rs", "am1_dom", "expl_dom")) + f" | {f(lab, 'top:env_gn', 'P90', g)} |")
    L += ["", "## 7. Paired comparison (seed-mean per structure): share of structures where L's value is LOWER\n",
          "| comparison | group | net (u) | gross (u) | r | net/sqrt | N net | N gross | N r | My net | My gross | My r | Mz net | Mz gross | Mz r | env_gn |", "|---|---|" + "---|" * 14]
    for cmp_, d in PAIR.items():
        for g in ("homog_all", "het_all") + tuple(f"pooled_{x}" for x in FAMS):
            if g not in d: continue
            L.append(f"| {cmp_} | {g} | " + " | ".join(f"{d[g][p]['share_L_lower']:.2f}" if p in d[g] else "-" for p in
                     ("gov:u_net", "gov:u_gross", "gov:u_r", "gov:u_rs", "gov:N_net_u", "gov:N_gross_u", "gov:N_r", "gov:My_net_u", "gov:My_gross_u", "gov:My_r", "gov:Mz_net_u", "gov:Mz_gross_u", "gov:Mz_r", "top:env_gn")) + " |")
    L += ["", "Dominant component of m* at p* (count over structures x seeds, homog+het): " + "; ".join(
        f"{lab}: " + ", ".join(f"{c} {S[lab]['homog_all']['gov:dom_counts'][c] + S[lab]['het_all']['gov:dom_counts'][c]}" for c in COMPS) for lab in labs),
          "Share of structures where the sign-linearised utilisation error at (m*, p*) is negative (under-prediction): " + "; ".join(
        f"{lab} " + " / ".join(f"{S[lab][x]['gov:share_du_lin_negative']:.2f}" for x in HG) for lab in labs)]
    open(os.path.join(A.out, f"accum_tables{A.tag}.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="eaai_v2/results/accum_dev"); ap.add_argument("--labels", default="L,U,Jft,G")
    ap.add_argument("--selection", default="eaai_v2/results/posttrain_dev_batch1/selection.json")
    ap.add_argument("--selection2", default="eaai_v2/results/posttrain_dev_batch2/selection_batch2.json")
    ap.add_argument("--start", type=int, default=100); ap.add_argument("--n", type=int, default=100); ap.add_argument("--families", default=",".join(FAMS))
    ap.add_argument("--sets", default=",".join(SETS)); ap.add_argument("--edit_w", default="sqrt2"); ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--tag", default=""); ap.add_argument("--report", action="store_true"); ap.add_argument("--rows", default=""); ap.add_argument("--rstart", type=int, default=-1); ap.add_argument("--rn", type=int, default=0)
    A = ap.parse_args(); os.chdir(Y2R); os.makedirs(A.out, exist_ok=True)
    if A.report:
        rows, metas = [], []
        for p in A.rows.split(","):
            d = json.load(open(p)); rows += d["rows"]; metas.append(d["meta"])
        if A.rstart >= 0: rows = [r for r in rows if A.rstart <= r["gidx"] < A.rstart + A.rn]
        for m_ in metas:
            if A.rstart >= 0: m_["start"], m_["n"] = A.rstart, A.rn
        labs = sorted(set(r["label"] for r in rows))
        meta = dict(parts=metas, start=min(m["start"] for m in metas), n=max(m["start"] + m["n"] for m in metas) - min(m["start"] for m in metas),
                    wall_s_parts=[m["wall_s"] for m in metas], fe_dev_max=max(r["fe_dev"] for r in rows), util_dev_max=max(r["util_dev"] for r in rows),
                    lin_dev_max={l: max(r["lin_dev"] for r in rows if r["label"] == l) for l in labs}, n_structures=len({(r["set"], r["fam"], r["gidx"]) for r in rows}))
        return report(rows, meta, A)
    import eaai2_evalcore_L as C, eaai2_common_L as EC, eaai2_posttrain_L as PT
    C.init("true", "cpu", A.threads); DF.CORE = C
    models, ck = {}, {}
    sel = json.load(open(A.selection)) + [r for r in json.load(open(A.selection2)) if r["label"] == "G"]
    for r in sel:
        if r["label"] not in A.labels.split(","): continue
        assert r["util"] == "true" and C.sha256_file(r["selected"]["ckpt"]) == r["selected"]["sha256"], r["run"]
        models[(r["label"], int(r["seed"]))] = C.Predictor(r["model"], None, model=PT.build(r))   # route: the model's evaluation route
        ck[f"{r['label']}_s{r['seed']}"] = dict(r["selected"], route=models[(r["label"], int(r["seed"]))].route)
    print("models", {k_: v.route for k_, v in models.items()}, flush=True); t0 = time.time(); rows = []
    for hs in A.sets.split(","):
        for fam in A.families.split(","):
            path = C.guard(os.path.join(EC.V2_DEV, f"test_{hs}_{fam}.pkl")); D = pickle.load(open(path, "rb"))
            Gs = D["graphs"][A.start:A.start + A.n]; del D; assert len(Gs) == A.n
            for gi, G in enumerate(Gs):
                for r in structure(G, path, models, A, C): rows.append(dict(r, set=hs, gidx=A.start + gi))
                if gi % 20 == 0: print(hs, fam, gi, f"{time.time() - t0:.0f}s", flush=True)
            del Gs
    meta = dict(start=A.start, n=A.n, sets=A.sets, state="edit", edit_w=A.edit_w, wall_s=time.time() - t0, ckpts=ck, exploratory=True)
    json.dump(dict(meta=meta, rows=rows), open(os.path.join(A.out, f"accum_rows{A.tag}.json"), "w"), default=float)
    print("done", f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
