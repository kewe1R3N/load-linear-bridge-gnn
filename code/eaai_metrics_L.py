"""EAAI v1 (spec v1.1 sec. 5.2, 5.3): all metrics from prediction files of code/eaai_predict_L.py.

  python code/eaai_metrics_L.py --pred MODEL:SEED=path.npz [MODEL:SEED=path.npz ...] --out results.json [--quiet]

Every prediction file (one model, one seed) is evaluated on its own; nothing is averaged before a metric is computed.
The main table lists per seed the P90 values and their mean over the seeds of a model.

Definitions (identical to code/eval_multiload_*_L.py where a historical metric exists; u = real_force_L.util):
  gn(uP, uF)      = max over governing members (uF >= 0.5 max uF) of |uP - uF| / max uF  (normalised governing error)
  per case        gn per (structure, case); reported per case kind as P90 / median over all (structure x case) pairs and
                  the P90 over structures of the worst case of that kind.
  envelope        ENVELOPES[name] = set of case kinds (default sw_patch; sw_axle2; sw_both = both sweeps, 40 positions).
                  U_env = per-member max over the cases of those kinds, computed separately for FE and prediction AFTER
                  recovering every case's utilisation; env gn = gn(U_env_pred, U_env_FE); P90 over structures.
                  id_exact: FE envelope at argmax U_env_pred is the maximum (rel. tol 1e-6); id_2pct: within 2 %.
                  Only computed for a structure if every kind of the envelope is present in its cases.
  single          stored pattern (case kind 'single'): edit state gn (real_force_L p90_gov_norm); base state ordinary P90
                  (P90 over members of |uP - uF|, real_force_L ordinary_P90), as eval_multiload_*.
Secondary (new; defined in eaai_v1/protocol/ENDPOINTS.md):
  em_err          end-moment error: max over beams and the four end moments (My_i, My_j, Mz_i, Mz_j) of |M_pred - M_FE|
                  divided by max |M_FE| (per case); envelope version on per-component max |M| over the envelope cases.
  under           max_e U_pred < max_e U_FE (per case and per envelope): share of structures (cases) where the maximum
                  utilisation is under-estimated.
  govset_{50,90}  governing set T = {e: U_FE >= th max U_FE}, P = {e: U_pred >= th max U_pred}; recall |T & P| / |T| and
                  Jaccard |T & P| / |T | P| per structure (envelope sw_both), mean over structures; th = 0.5 and 0.9.
Original freeze rule (spec 5.1, reported separately whatever its outcome): absolute errors, edited state,
  du_gov = max over governing members of |uP - uF| and du_edit = |uP - uF| at the edited beam; P90 over structures;
  admit iff both P90 <= 0.05. Computed for the stored single pattern (the original definition, real_force_L) and, as an
  extension, for the envelope sw_both.
Groups: every set x family present in the data ('{set}_{fam}'), every set ('{set}_all'), every family ('{fam}'), 'all'.
"""
import argparse, json, os, sys
import numpy as np

ENVELOPES = {"sw_patch": ("sw_patch",), "sw_axle2": ("sw_axle2",), "sw_both": ("sw_patch", "sw_axle2")}
GOV_TH = (0.5, 0.9)


class Pred:
    def __init__(self, path):
        z = np.load(path, allow_pickle=False); self.path = path
        self.meta = json.loads(str(z["meta_json"]))
        self.b = {k[4:]: z[k] for k in z.files if k.startswith("blk_")}
        self.c = {k[5:]: z[k] for k in z.files if k.startswith("case_")}
        self.q_pred, self.q_true, self.u_pred, self.u_true = z["q_pred"], z["q_true"], z["u_pred"], z["u_true"]
        self.nb = len(self.b["src"])

    def key(self, i):
        return (str(self.b["src"][i]), int(self.b["gidx"][i]), str(self.b["state"][i]))

    def block(self, i):
        """dict(kinds (C,), uP (C, Mb+Mt), uF, qP (C, Mt+6Mb), qF, Mt, Mb, e)."""
        c0, n = int(self.b["case0"][i]), int(self.b["ncase"][i]); Mt, Mb = int(self.b["Mt"][i]), int(self.b["Mb"][i])
        nu, nq = Mt + Mb, Mt + 6 * Mb; u0, q0 = int(self.c["u0"][c0]), int(self.c["q0"][c0])
        return dict(kinds=self.c["kind"][c0:c0 + n].astype(str), Mt=Mt, Mb=Mb, e=int(self.b["e"][i]),
                    uP=self.u_pred[u0:u0 + n * nu].reshape(n, nu), uF=self.u_true[u0:u0 + n * nu].reshape(n, nu),
                    qP=self.q_pred[q0:q0 + n * nq].reshape(n, nq).astype(np.float64), qF=self.q_true[q0:q0 + n * nq].reshape(n, nq).astype(np.float64))


def gn(uP, uF):
    M = uF.max(); gov = uF >= 0.5 * M; return float(np.abs(uP - uF)[gov].max() / M)


def moments(q, Mt):
    """(K, Mt + 6 Mb) -> (K, Mb, 4) end moments My_i, My_j, Mz_i, Mz_j."""
    return q[:, Mt:].reshape(len(q), -1, 6)[:, :, 2:6]


def em_err(Mp, Mf):
    d = np.abs(Mf).max()
    return float(np.abs(Mp - Mf).max() / d) if d > 0 else float("nan")


def per_block(P, envelopes=ENVELOPES):
    """Per-(structure, state) values. Returns dict of lists aligned with block index, and per-case lists."""
    out = dict(env={k: [] for k in envelopes}, case={}, single=[], freeze_single=[])
    for i in range(P.nb):
        B = P.block(i); k = B["kinds"]; uP, uF = B["uP"], B["uF"]; st = str(P.b["state"][i])
        # per case
        mP, mF = moments(B["qP"], B["Mt"]), moments(B["qF"], B["Mt"])
        for kd in np.unique(k):
            if kd == "single": continue
            ii = np.flatnonzero(k == kd)
            out["case"].setdefault(kd, {})[i] = dict(gn=[gn(uP[j], uF[j]) for j in ii],
                                                     em=[em_err(mP[j], mF[j]) for j in ii] if B["Mb"] else [],
                                                     under=[bool(uP[j].max() < uF[j].max()) for j in ii])
        for name, kk in envelopes.items():
            if not all(x in k for x in kk): out["env"][name].append(None); continue
            ii = np.flatnonzero(np.isin(k, kk)); EF, EP = uF[ii].max(0), uP[ii].max(0); M = float(EF.max()); j = int(EP.argmax())
            gov = EF >= 0.5 * EF.max()
            r = dict(gn=gn(EP, EF), id_exact=bool(EF[j] >= (1 - 1e-6) * M), id_2pct=bool(EF[j] >= 0.98 * M), n_pos=int(len(ii)),
                     under=bool(EP.max() < M), du_gov_abs=float(np.abs(EP - EF)[gov].max()), du_edit_abs=float(abs(EP[B["e"]] - EF[B["e"]])),
                     Mmax_true=M, Mmax_pred=float(EP.max()))
            if B["Mb"]:
                r["em"] = em_err(np.abs(mP[ii]).max(0), np.abs(mF[ii]).max(0))
            for th in GOV_TH:
                T, Pp = EF >= th * EF.max(), EP >= th * EP.max()
                r[f"govset{int(th * 100)}_recall"] = float((T & Pp).sum() / T.sum()); r[f"govset{int(th * 100)}_jacc"] = float((T & Pp).sum() / (T | Pp).sum())
            out["env"][name].append(r)
        if "single" in k:
            j = int(np.flatnonzero(k == "single")[0]); u1, f1 = uP[j], uF[j]
            out["single"].append(gn(u1, f1) if st == "edit" else float(np.quantile(np.abs(u1 - f1), 0.9)))
            gov = f1 >= 0.5 * f1.max()
            out["freeze_single"].append(dict(du_gov_abs=float(np.abs(u1 - f1)[gov].max()), du_edit_abs=float(abs(u1[B["e"]] - f1[B["e"]]))))
        else:
            out["single"].append(None); out["freeze_single"].append(None)
    return out


def groups_of(P):
    st, fm = P.b["set"].astype(str), P.b["fam"].astype(str)
    G = {}
    for s in sorted(set(st)):
        for f in sorted(set(fm)):
            m = (st == s) & (fm == f)
            if m.any(): G[f"{s}_{f}"] = m
        G[f"{s}_all"] = st == s
    for f in sorted(set(fm)): G[f] = fm == f
    G["all"] = np.ones(P.nb, bool)
    return G


def q90(x): return float(np.quantile(x, 0.9))


def summarise(P, pb=None, envelopes=ENVELOPES):
    pb = pb or per_block(P, envelopes); G = groups_of(P); states = sorted(set(P.b["state"].astype(str)))
    out = {}
    for st in states:
        sm = P.b["state"].astype(str) == st; o = {}
        for g, gm in G.items():
            sel = np.flatnonzero(gm & sm)
            if not len(sel): continue
            r = dict(n_structures=int(len(sel)))
            for kd, d in pb["case"].items():
                per = [d[i] for i in sel if i in d]
                if not per: continue
                flat = np.concatenate([x["gn"] for x in per]); em = np.concatenate([x["em"] for x in per]) if per[0]["em"] else np.array([np.nan])
                r[kd] = dict(n_cases=int(len(flat)), P90=q90(flat), median=float(np.median(flat)), P90_graph_worst=q90([max(x["gn"]) for x in per]),
                             em_P90=float(np.nanquantile(em, .9)) if np.isfinite(em).any() else None,
                             under_share=float(np.mean(np.concatenate([x["under"] for x in per]))))
            for name in envelopes:
                E = [pb["env"][name][i] for i in sel if pb["env"][name][i] is not None]
                if not E: continue
                v = lambda k: np.array([x[k] for x in E], dtype=float)
                e = dict(n=len(E), n_pos=sorted({x["n_pos"] for x in E}), P90=q90(v("gn")), median=float(np.median(v("gn"))),
                         id_exact=float(v("id_exact").mean()), id_2pct=float(v("id_2pct").mean()), under_share=float(v("under").mean()),
                         du_gov_abs_P90=q90(v("du_gov_abs")), du_edit_abs_P90=q90(v("du_edit_abs")))
                e["freeze_rule_admit"] = bool(e["du_gov_abs_P90"] <= 0.05 and e["du_edit_abs_P90"] <= 0.05)
                if "em" in E[0]: e["em_P90"] = q90(v("em"))
                for th in GOV_TH:
                    t = int(th * 100); e[f"govset{t}_recall_mean"] = float(v(f"govset{t}_recall").mean()); e[f"govset{t}_jacc_mean"] = float(v(f"govset{t}_jacc").mean())
                r["env_" + name] = e
            sv = [pb["single"][i] for i in sel if pb["single"][i] is not None]
            if sv:
                r["single"] = dict(n=len(sv), P90=q90(sv), what="gn edited (real_force_L p90_gov_norm)" if st == "edit" else "ordinary P90 (real_force_L ordinary_P90)")
                fz = [pb["freeze_single"][i] for i in sel if pb["freeze_single"][i] is not None]
                if st == "edit":
                    pg, pe = q90([x["du_gov_abs"] for x in fz]), q90([x["du_edit_abs"] for x in fz])
                    r["freeze_rule_single"] = dict(p90_gov=pg, p90_edit=pe, admit=bool(pg <= 0.05 and pe <= 0.05))
            o[g] = r
        out[st] = o
    return out


def parse_spec(s):
    lab, path = s.split("=", 1); model, seed = (lab.split(":", 1) + ["0"])[:2]
    return model, seed, path


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--pred", nargs="+", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--quiet", action="store_true"); A = ap.parse_args()
    import eaai_evalcore_L as C
    rr = C.RunRecord(__file__, A, extra_code=("eaai_metrics_L.py",))

    def run():
        res = dict(definitions=__doc__, per_file={}, main_table={})
        files = [parse_spec(s) for s in A.pred]; rr.set_data([p for _, _, p in files])
        for model, seed, path in files:
            P = Pred(C.guard(path)); res["per_file"][f"{model}:{seed}"] = dict(path=path, meta=P.meta, summary=summarise(P))
        # main table: per seed P90 of the envelope sw_both, edit state, homog_all / het_all, and the mean over seeds
        for model in dict.fromkeys(m for m, _, _ in files):
            rows = {}
            for (m, seed, _) in files:
                if m != model: continue
                S = res["per_file"][f"{m}:{seed}"]["summary"]
                rows[seed] = {st: {g: S[st][g]["env_sw_both"]["P90"] for g in S[st] if "env_sw_both" in S[st][g]} for st in S}
            mean = {}
            for st in next(iter(rows.values())):
                mean[st] = {g: float(np.mean([rows[s][st][g] for s in rows])) for g in next(iter(rows.values()))[st]}
            res["main_table"][model] = dict(per_seed=rows, mean_over_seeds=mean, n_seeds=len(rows))
        os.makedirs(os.path.dirname(os.path.abspath(A.out)), exist_ok=True); json.dump(res, open(A.out, "w"), indent=1)
        rr.rec["output"] = os.path.abspath(A.out)
        if not A.quiet:
            print("envelope sw_both normalised governing error P90 (state edit): homog_all / het_all")
            for model, t in res["main_table"].items():
                for s, r in t["per_seed"].items():
                    e = r.get("edit", {}); print(f"  {model:10s} seed {s}: {e.get('homog_all', float('nan')):.4f} / {e.get('het_all', float('nan')):.4f}")
                e = t["mean_over_seeds"].get("edit", {}); print(f"  {model:10s} mean   : {e.get('homog_all', float('nan')):.4f} / {e.get('het_all', float('nan')):.4f}")
        print("saved", A.out)
    C.run_guarded(rr, run)


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); main()
