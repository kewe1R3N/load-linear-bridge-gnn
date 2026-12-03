"""EAAI v1 (spec v1.1 sec. 5.6): mechanism analysis for any checkpoint (reuses code/diag10_common_L.py and
code/diag11_common_L.py; no new theory).

  python code/eaai_mechanism_L.py --kind {L,N,F,U,J,G,S} --ckpt MODEL.pt --data PKL|DIR [...] --out mech.json
         [--state edit] [--nB 2000] [--max_graphs N] [--smoke] [--repro_diag11 l0]

Per structure (state --state): exact FE unit responses H (diag10_common_L.fe_unit: -1 N at every loadable deck node, float64)
and the model's unit responses H_hat (one batched forward over the unit loads; for a nonlinear model (N, F) this is its
response to unit loads only, i.e. the linear part seen through superposition, not its direct prediction).
FIXED physical weights w = diag10_common_L.weights (utilisation units: truss 1/(fy A); beam [1/(fy A), 0, 1/(fy S_y) x 2,
1/(fy S_z) x 2]; torsion 0). E_w = (H_hat - H) w, H_w = H w (rows = loadable nodes).
  A  unit-response error per column ||E_w[j]|| / ||H_w[j]||; ||E_w||_F / ||H_w||_F                    (diag11 A)
  B  load-distribution-weighted error sqrt(tr(E S E^T) / tr(H S H^T)), S = E[a a^T] of unit-norm loads a from
     diag11_common_L.sample_dist, nB samples, RNG default_rng([set index, graph index, 2200 + index in diag11 B_DISTS])
     (set index = position in diag10 TESTSETS for the development test sets, so the draws equal diag11's)   (diag11 B)
  X  cross terms on the data's own cases (by case kind): cancellation c = ||sum a_j q_j|| / sum |a_j| ||q_j|| (weighted),
     c_gov (rows of the governing members), relative error ||a E_w|| / ||a H_w|| and gn of the superposed H_hat
     (truth = a H, exact superposition)                                                                       (diag11 E)
--repro_diag11 TAG: compare A and B with pilot_L/diag11/raw_<set>.pkl entries for model TAG (e.g. l0, u0, n0).
"""
import argparse, json, os, pickle, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

B_USE = ("mix", "full", "patch", "axles", "deadlive", "orig", "iid_pos", "alt", "single", "sin_pos")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--kind", required=True); ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", nargs="+", required=True); ap.add_argument("--out", required=True); ap.add_argument("--root", default="/home/kewei/FEA")
    ap.add_argument("--state", default="edit"); ap.add_argument("--nB", type=int, default=2000); ap.add_argument("--max_graphs", type=int, default=0)
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--repro_diag11", default=""); ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--nl_norm", default="none")
    A = ap.parse_args()
    import eaai_evalcore_L as C
    import diag10_common_L as D10
    import diag11_common_L as D11
    rr = C.RunRecord(__file__, A, extra_code=("eaai_mechanism_L.py", "diag10_common_L.py", "diag11_common_L.py"))

    def run():
        C.torch.set_num_threads(A.threads)
        files = C.data_files(A.data); rr.set_data(files)
        P = C.Predictor(A.kind, A.ckpt, dict(nl_norm=A.nl_norm), route="direct")
        nmax = 3 if A.smoke else (A.max_graphs or None); recs = []; t0 = time.time(); rep = []
        for fi, path in enumerate(files):
            Dd = pickle.load(open(C.guard(path), "rb")); raw = None
            for gi, G in enumerate(Dd["graphs"][:nmax]):
                f = C.resolve_file(G["file"], A.root); b = C.load_npz(f); s = C.edited(b, G["e"]) if A.state == "edit" else b
                st_, fam = C.set_fam(G, path); grp = f"{st_}_{fam}"
                si = D10.TESTSETS.index(grp) if grp in D10.TESTSETS else 100 + fi
                if A.repro_diag11 and raw is None and grp in D10.TESTSETS and os.path.exists(f"{C.Y2R}/pilot_L/diag11/raw_{grp}.pkl"):
                    raw = pickle.load(open(f"{C.Y2R}/pilot_L/diag11/raw_{grp}.pkl", "rb"))
                ld = C.loadable(b); n = len(ld); Mt, Mb = s.member_index.shape[1], s.beam_index.shape[1]
                H = D10.fe_unit(s, ld); tH, bH = P.unit_responses(s, ld); Hm = D10.flat(tH.numpy(), bH.numpy())
                w = D10.weights(s); Hw, Ew = H * w, (Hm - H) * w
                qn = np.linalg.norm(Hw, axis=1)
                rec = dict(src=os.path.basename(path), gidx=gi, group=grp, file=G["file"], n_ld=n,
                           A_col=(np.linalg.norm(Ew, axis=1) / qn).tolist(), A_fro=float(np.linalg.norm(Ew) / np.linalg.norm(Hw)), B={})
                Ge, Gq = Ew @ Ew.T, Hw @ Hw.T
                geo = D11.Geo(s, ld); a_orig = -s.load_vec.numpy()[ld, 2].astype(np.float64)
                for dn in B_USE:
                    di = D11.B_DISTS.index(dn); rs = np.random.default_rng([si, gi, 2200 + di])
                    if dn == "single": S = np.eye(n) / n
                    else:
                        As = D11.sample_dist(dn, geo, rs, A.nB, fam, a_orig); S = As.T @ As / len(As)
                    rec["B"][dn] = float(np.sqrt(np.trace(Ge @ S) / np.trace(Gq @ S)))
                # X: cross terms on the data's cases
                S_ = G["states"][A.state]; kinds = np.array(list(S_.get("kinds", G["kinds"]))); Fz = np.asarray(S_["Fz"])
                assert np.abs(np.delete(Fz, ld, axis=1)).max(initial=0) == 0 and Fz.max() <= 0
                a = -Fz[:, ld]; uf = D11.util_w(s); Qt = a @ H; QtW = Qt * w; uF = uf(Qt); gov = uF >= 0.5 * uF.max(1, keepdims=True)
                grow = D11.gov_rows(gov, Mt, Mb); c = np.linalg.norm(QtW, axis=1) / (np.abs(a) @ qn)
                cg = np.array([np.linalg.norm(QtW[i, grow[i]]) / (np.abs(a[i]) @ np.linalg.norm(Hw[:, grow[i]], axis=1)) for i in range(len(a))])
                Pq = a @ Hm; rel = np.linalg.norm((Pq - Qt) * w, axis=1) / np.linalg.norm(QtW, axis=1); g_ = D11.gn_batch(uf(Pq), uF)[0]
                rec["X"] = {kd: dict(c=c[kinds == kd].tolist(), c_gov=cg[kinds == kd].tolist(), rel=rel[kinds == kd].tolist(), gn=g_[kinds == kd].tolist())
                            for kd in np.unique(kinds)}
                if raw is not None and A.repro_diag11:
                    h = raw[gi]; assert h["file"] == G["file"]
                    rep.append(dict(A_col=float(np.abs(np.array(rec["A_col"]) - h["A_col"][A.repro_diag11]).max()),
                                    B=max(abs(rec["B"][d] - h["B"][A.repro_diag11][d]) for d in B_USE)))
                recs.append(rec)
            print(os.path.basename(path), len(recs), f"{time.time() - t0:.0f}s", flush=True)
        summ = {}
        for grp in sorted({r["group"] for r in recs}) + ["all"]:
            R = [r for r in recs if grp in ("all", r["group"])]; ac = np.concatenate([r["A_col"] for r in R])
            o = dict(n=len(R), A_col_median=float(np.median(ac)), A_col_P90=float(np.quantile(ac, .9)), A_fro_median=float(np.median([r["A_fro"] for r in R])),
                     B_median={d: float(np.median([r["B"][d] for r in R])) for d in B_USE}, X={})
            for kd in sorted({k for r in R for k in r["X"]}):
                cc = np.concatenate([r["X"][kd]["c"] for r in R if kd in r["X"]]); re = np.concatenate([r["X"][kd]["rel"] for r in R if kd in r["X"]])
                gg = np.concatenate([r["X"][kd]["gn"] for r in R if kd in r["X"]])
                o["X"][kd] = dict(c_median=float(np.median(cc)), rel_median=float(np.median(re)), gn_super_P90=float(np.quantile(gg, .9)))
            summ[grp] = o
        out = dict(definitions=__doc__, kind=A.kind, ckpt=A.ckpt, state=A.state, nB=A.nB, summary=summ, per_structure=recs)
        if rep:
            out["repro_diag11"] = dict(tag=A.repro_diag11, n=len(rep), max_abs_A_col=max(r["A_col"] for r in rep), max_abs_B=max(r["B"] for r in rep))
            print("REPRO diag11", json.dumps(out["repro_diag11"]))
        os.makedirs(os.path.dirname(os.path.abspath(A.out)), exist_ok=True); json.dump(out, open(A.out, "w"), indent=1)
        rr.rec["output"] = os.path.abspath(A.out)
        print("A_col median / P90 (all):", f"{summ['all']['A_col_median']:.4f} / {summ['all']['A_col_P90']:.4f}", "B median:",
              json.dumps({k: round(v, 4) for k, v in summ['all']['B_median'].items()}))
        print("saved", A.out)
    C.run_guarded(rr, run)


if __name__ == "__main__":
    main()
