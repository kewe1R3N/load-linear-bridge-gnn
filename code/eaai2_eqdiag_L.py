"""EXPLORATORY development-set diagnostic (new file; nothing existing is edited): would a hard EQUILIBRIUM constraint repair
model L's torsional-moment and deflection errors?

Decomposition (exact, energy-orthogonal). q = member basic forces [truss N | beam (N, T, My_i, My_j, Mz_i, Mz_j)], B = nodal
equilibrium matrix on the free DOFs (forcemethod_L.equilibrium_matrix), C = member flexibility (forcemethod_L.flexibility),
p = nodal load. FE labels satisfy B q = p (checked). For a prediction q_P with error e = q_P - q_FE:
    e_viol = C^-1 B^T (B C^-1 B^T)^-1 (B q_P - p)     the force field the residual nodal forces would produce in the structure
    e_self = e - e_viol                               self-equilibrated (B e_self = 0)
and e^T C e = e_viol^T C e_viol + e_self^T C e_self (complementary energy). q_P - e_viol is the energy-orthogonal projection of
the prediction onto the equilibrium set, i.e. the best any hard equilibrium constraint of projection type could do; its
remaining error is e_self. The projection needs one stiffness-type solve per structure, so it is a DIAGNOSTIC of the upper
benefit, not a proposed fast method.

Reported per structure (state 'edit', all stored load cases, model L, selected checkpoints), before / after projection:
  energy shares        E(e_viol) / E(e); torsion part of the energy (0.5 T^2 L / GJ terms) of e, e_viol, e_self; E_T(e) / E_T(q_FE)
  utilisation          gn (main members) per case, and the moving-load envelope error (envelope of u over sw_patch + sw_axle2)
  deflection           unit-load method at the loadable deck nodes, delta = H_virtual^T C q: (c) predicted x predicted and
                       (a) predicted real x FE virtual; error per case = max_i |delta - delta_FE| / max_i |delta_FE|.
                       Theory: with FE virtual forces the projected prediction gives the exact deflection (e_self is C-orthogonal
                       to every compatible field), and predicted x predicted becomes second order in the errors.
Data: eaai_v2/data/dev/test_{homog,het}_{fam}.pkl, structures [--start, --start + --n) (default 100..199, not the checkpoint-
selection structures). Never reads sealed data; CPU only.

  python code/eaai2_eqdiag_L.py --out eaai_v2/results/eqdiag_dev [--label L] [--start 100 --n 100]
"""
import argparse, json, os, pickle, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); Y2R = os.path.dirname(HERE); sys.path.insert(0, HERE)
import eaai2_defl_L as DF  # noqa: E402  (sets CUDA_VISIBLE_DEVICES="" : CPU only)

FAMS = ("arch", "girder", "vierendeel"); SETS = ("homog", "het")
GROUPS = {"all": None, "sweep": ("sw_patch", "sw_axle2"), "hl93_service": ("hl93_service",), "dead": ("dead",)}


def structure(G, path, models, A, C):
    import loadcases_L as LC
    torch = C.torch; FM = C.FM; b = C.load_npz(C.resolve_file(G["file"], None)); s = C.edited(b, G["e"], A.edit_w)
    Mt, Mb = s.member_index.shape[1], s.beam_index.shape[1]; n = s.pos.shape[0]; Mq = Mt + 6 * Mb
    dk = LC.Deck(b.pos.numpy(), s.bc_mask_dof.numpy()); T = np.flatnonzero(dk.loadable); k = len(T)
    st = G["states"]["edit"]; kinds = np.array(list(st.get("kinds", G["kinds"]))); Fz = np.asarray(st["Fz"], np.float64); nc = len(Fz)
    assert np.abs(Fz[:, s.bc_mask_dof.numpy()[:, 2] > 0.5]).max(initial=0) == 0
    qT = np.concatenate([np.asarray(st["tN"], np.float64), np.asarray(st["qb"], np.float64).reshape(nc, -1)], 1).T      # (Mq, nc)
    Bm, free = FM.equilibrium_matrix(s); Bf = Bm[free]; Cm = FM.flexibility(s); Ci = np.linalg.inv(Cm); BC = Bf @ Ci
    K = BC @ Bf.T; Kc = np.linalg.cholesky(K)
    viol = lambda R: BC.T @ np.linalg.solve(Kc.T, np.linalg.solve(Kc, R))
    pvec = lambda F: (lambda X: X.reshape(len(F), -1).T[free])(np.concatenate([np.zeros((len(F), n, 2)), F[:, :, None], np.zeros((len(F), n, 3))], 2))
    p = pvec(Fz); U1 = np.zeros((k, n)); U1[np.arange(k), T] = -1.0; pu = pvec(U1)
    _, HF = DF.fe_units(s, T)                                              # float64 FE virtual forces, unit downward loads
    tor = np.zeros(Mq, bool); tor[Mt + 6 * np.arange(Mb) + 1] = True
    En = lambda X, m=None: 0.5 * ((X * (Cm @ X))[m] if m is not None else X * (Cm @ X)).sum(0)
    main = s.main.double() if getattr(s, "main", None) is not None else torch.ones(Mb + Mt, dtype=torch.float64)
    ut = lambda Q: C.util_batch(s, torch.tensor(Q[:Mt].T), torch.tensor(Q[Mt:].T.reshape(Q.shape[1], Mb, 6)))
    uF = ut(qT); sw = np.flatnonzero(np.isin(kinds, GROUPS["sweep"])); dFE = HF.T @ (Cm @ qT)
    chk = dict(eq_labels=float(np.abs(Bf @ qT - p).max() / np.abs(p).max()), viol_of_labels=float(np.abs(viol(Bf @ qT) - qT).max() / np.abs(qT).max()),
               eq_fe_units=float(np.abs(Bf @ HF - pu).max()), torsion_decoupled=float(np.abs(Cm[tor][:, ~tor]).max() / np.abs(Cm[tor][:, tor]).max()))
    fam = C.set_fam(G, path)[1]; out = []
    for seed, P in models.items():
        f = lambda F: (lambda t, bq: np.concatenate([t.numpy(), bq.numpy().reshape(len(F), -1)], 1).T)(*P.forward(s, F))
        qP = f(Fz); HP = f(U1); e = qP - qT; ev = viol(Bf @ qP - p); es = e - ev; qJ = qP - ev; HJ = HP - viol(Bf @ HP - pu)
        r = dict(seed=seed, fam=fam, n_cases=nc, **chk, orth=float(np.abs((ev * (Cm @ es)).sum(0)).max() / En(e).max()))
        uP, uJ = ut(qP), ut(qJ); gP, gJ = C.gn_batch(uP, uF, main), C.gn_batch(uJ, uF, main)
        envF = (uF * main)[sw].max(0).values
        r["env_gn"], r["env_gn_proj"] = (C.gn((u * main)[sw].max(0).values, envF) for u in (uP, uJ))
        dl = lambda Hv, Q: np.abs(Hv.T @ (Cm @ Q) - dFE).max(0) / np.abs(dFE).max(0)
        D = dict(c=dl(HP, qP), c_proj=dl(HJ, qJ), a=dl(HF, qP), a_proj=dl(HF, qJ))
        for g, kd in GROUPS.items():
            m = np.ones(nc, bool) if kd is None else np.isin(kinds, kd)
            if not m.any(): continue
            E, Ev, Es = En(e)[m].sum(), En(ev)[m].sum(), En(es)[m].sum()
            ET, ETv, ETs, ETq = (En(x, tor)[m].sum() for x in (e, ev, es, qT))
            r[g] = dict(viol_share=Ev / E, self_share=Es / E, tor_share_of_err=ET / E, tor_viol=ETv / ET, tor_self=ETs / ET,
                        tor_err_rel=float(np.sqrt(ET / ETq)), tor_err_rel_proj=float(np.sqrt(ETs / ETq)), err_rel=float(np.sqrt(E / En(qT)[m].sum())),
                        err_rel_proj=float(np.sqrt(Es / En(qT)[m].sum())), gn_med=float(np.median(gP[m])), gn_proj_med=float(np.median(gJ[m])),
                        gn_max=float(gP[m].max()), gn_proj_max=float(gJ[m].max()), **{f"defl_{v}_med": float(np.median(x[m])) for v, x in D.items()},
                        **{f"defl_{v}_max": float(x[m].max()) for v, x in D.items()})
        out.append(r)
    return out


def report(rows, meta, A):
    q = lambda x, p: float(np.quantile(np.asarray(x, float), p)); S = {}
    for hs in SETS:
        for fam in ("all",) + FAMS:
            sel = [r for r in rows if r["set"] == hs and (fam == "all" or r["fam"] == fam)]
            if not sel: continue
            d = dict(n=len(sel), env_gn_P90=q([r["env_gn"] for r in sel], .9), env_gn_proj_P90=q([r["env_gn_proj"] for r in sel], .9))
            for g in GROUPS:
                x = [r[g] for r in sel if g in r]
                if x: d[g] = {k: dict(median=q([v[k] for v in x], .5), P90=q([v[k] for v in x], .9)) for k in x[0]}
            S[f"{hs}_{fam}"] = d
    ck = {k: max(r[k] for r in rows) for k in ("eq_labels", "viol_of_labels", "eq_fe_units", "torsion_decoupled", "orth")}
    json.dump(dict(meta=meta, checks_max=ck, summary=S, definitions=__doc__), open(os.path.join(A.out, f"eqdiag_summary{A.tag}.json"), "w"), indent=1)
    h = lambda g, k, p="median": " / ".join(f"{S[f'{hs}_all'][g][k][p]:.3f}" for hs in SETS)
    L = [f"# Equilibrium diagnostic of model {A.label} — EXPLORATORY, development structures {A.start}..{A.start + A.n - 1} per family and set\n",
         "Values: homogeneous / heterogeneous; structures x seeds pooled. Definitions: `code/eaai2_eqdiag_L.py` docstring.",
         "Checks (max over structures): " + ", ".join(f"{k} {v:.1e}" for k, v in ck.items()) + "\n",
         "## 1. Is the error equilibrium-violating or self-equilibrated? (all load cases, median over structures)\n",
         "| quantity | value |", "|---|---|",
         f"| share of error energy that violates equilibrium | {h('all', 'viol_share')} |",
         f"| share that is self-equilibrated | {h('all', 'self_share')} |",
         f"| torsion part of the error energy | {h('all', 'tor_share_of_err')} |",
         f"| torsion error energy: violating part / total | {h('all', 'tor_viol')} |",
         f"| torsion error energy: self-equilibrated part / total | {h('all', 'tor_self')} |",
         "\n## 2. What an ideal equilibrium projection would change (before -> after)\n", "| quantity | before | after |", "|---|---|---|",
         f"| relative force error, energy norm (median) | {h('all', 'err_rel')} | {h('all', 'err_rel_proj')} |",
         f"| relative torsional-moment error, energy norm (median) | {h('all', 'tor_err_rel')} | {h('all', 'tor_err_rel_proj')} |",
         "| moving-load envelope error, P90 over structures | " + " / ".join(f"{S[f'{hs}_all']['env_gn_P90']:.3f}" for hs in SETS) + " | "
         + " / ".join(f"{S[f'{hs}_all']['env_gn_proj_P90']:.3f}" for hs in SETS) + " |",
         f"| utilisation error per case, median case, P90 over structures | {h('all', 'gn_med', 'P90')} | {h('all', 'gn_proj_med', 'P90')} |"]
    for g in ("all", "hl93_service", "sweep"):
        L += [f"| deflection error, predicted x predicted, {g}: median case, median / P90 over structures | {h(g, 'defl_c_med')} ; {h(g, 'defl_c_med', 'P90')} | {h(g, 'defl_c_proj_med')} ; {h(g, 'defl_c_proj_med', 'P90')} |",
              f"| deflection error, predicted x predicted, {g}: worst case, P90 over structures | {h(g, 'defl_c_max', 'P90')} | {h(g, 'defl_c_proj_max', 'P90')} |"]
    L += [f"| deflection error, predicted real x FE virtual, all: worst case, P90 | {h('all', 'defl_a_max', 'P90')} | {h('all', 'defl_a_proj_max', 'P90')} |",
          "\n## 3. By family (all load cases; median over structures)\n", "| group | violating share | torsion error before -> after | envelope error P90 before -> after | deflection (pred x pred) worst case P90 before -> after |", "|---|---|---|---|---|"]
    for g, d in S.items():
        a = d["all"]; L.append(f"| {g} | {a['viol_share']['median']:.3f} | {a['tor_err_rel']['median']:.3f} -> {a['tor_err_rel_proj']['median']:.3f} | {d['env_gn_P90']:.3f} -> {d['env_gn_proj_P90']:.3f} | {a['defl_c_max']['P90']:.3f} -> {a['defl_c_proj_max']['P90']:.3f} |")
    open(os.path.join(A.out, f"eqdiag_tables{A.tag}.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="eaai_v2/results/eqdiag_dev"); ap.add_argument("--label", default="L")
    ap.add_argument("--selection", default="eaai_v2/results/posttrain_dev_batch1/selection.json"); ap.add_argument("--start", type=int, default=100)
    ap.add_argument("--n", type=int, default=100); ap.add_argument("--families", default=",".join(FAMS)); ap.add_argument("--sets", default=",".join(SETS))
    ap.add_argument("--edit_w", default="sqrt2"); ap.add_argument("--threads", type=int, default=4); ap.add_argument("--tag", default="")
    ap.add_argument("--report", action="store_true")
    A = ap.parse_args(); os.chdir(Y2R); os.makedirs(A.out, exist_ok=True); rf = os.path.join(A.out, f"eqdiag_rows{A.tag}.json")
    if A.report:
        d = json.load(open(rf)); return report(d["rows"], d["meta"], A)
    import eaai2_evalcore_L as C, eaai2_common_L as EC, eaai2_posttrain_L as PT
    C.init("true", "cpu", A.threads); DF.CORE = C
    models, ck = {}, {}
    for r in json.load(open(A.selection)):
        if r["label"] != A.label: continue
        assert r["util"] == "true" and C.sha256_file(r["selected"]["ckpt"]) == r["selected"]["sha256"], r["run"]
        models[int(r["seed"])] = C.Predictor(r["model"], None, route="direct", model=PT.build(r)); ck[f"s{r['seed']}"] = r["selected"]
    print("models", A.label, list(models), flush=True); t0 = time.time(); rows = []
    for hs in A.sets.split(","):
        for fam in A.families.split(","):
            path = C.guard(os.path.join(EC.V2_DEV, f"test_{hs}_{fam}.pkl")); D = pickle.load(open(path, "rb"))
            Gs = D["graphs"][A.start:A.start + A.n]; del D; assert Gs
            for gi, G in enumerate(Gs):
                for r in structure(G, path, models, A, C): rows.append(dict(r, set=hs, gidx=A.start + gi))
                if gi % 20 == 0:
                    r = rows[-1]; print(hs, fam, gi, f"{time.time() - t0:.0f}s checks {r['eq_labels']:.1e} {r['viol_of_labels']:.1e} {r['orth']:.1e} viol share {r['all']['viol_share']:.3f}", flush=True)
            del Gs
    meta = dict(label=A.label, start=A.start, n=A.n, state="edit", edit_w=A.edit_w, wall_s=time.time() - t0, ckpts=ck)
    json.dump(dict(meta=meta, rows=rows), open(rf, "w"), default=float); report(rows, meta, A)


if __name__ == "__main__":
    main()
