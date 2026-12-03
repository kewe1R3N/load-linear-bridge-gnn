"""EAAI v2 metrics from prediction files (eaai_pred_v1 or eaai_pred_v2). New file; eaai_metrics_L.py is imported, NOT edited.

Every definition is eaai_metrics_L's (per-case gn, envelopes, single, freeze rule, end-moment error, under-estimation,
governing-set recall / Jaccard, groups). v2 adds:
  --members all | main   main: the utilisation of every non-main member (u_role != 1) is set to 0 in BOTH prediction and FE before
                         any metric, i.e. governing sets, normalisers and errors are restricted to the main members (ds2_main_*).
                         du_edit of an edited non-main beam is then 0 (reported share: edit_on_main). End-moment errors use all beams.
  envelopes              sw_patch, sw_axle2, sw_both (v1) + dl_sw_both (dead + 40 sweep positions) when present.
  HL-93                  case kinds hl93_service / hl93_strength appear as their own case groups (P90 over structure x case and
                         worst case per structure), reported as the separate HL-93 endpoint.
  transverse             per case kind: P90 over (structure x case) of max over transverse members (u_role == 2) of |dU| / max main
                         U_FE, and the median transverse U_FE level / max main U_FE without and with the own-span correction u_corr.

  python code/eaai2_metrics_L.py --pred MODEL:SEED=path.npz [...] --out results.json [--members main]
"""
import argparse, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import eaai_metrics_L as M  # noqa: E402

ENVS = dict(M.ENVELOPES, dl_sw_both=("dl_sw_patch", "dl_sw_axle2"))


class Pred2(M.Pred):
    def __init__(self, path, members="all"):
        super().__init__(path); z = np.load(path, allow_pickle=False); self.members = members
        self.u_role = z["u_role"] if "u_role" in z.files else np.ones_like(self.u_true, dtype=np.int8)
        self.u_corr = z["u_corr"] if "u_corr" in z.files else np.zeros_like(self.u_true, dtype=np.float32)

    def roles(self, i):
        c0, n = int(self.b["case0"][i]), int(self.b["ncase"][i]); nu = int(self.b["Mt"][i]) + int(self.b["Mb"][i]); u0 = int(self.c["u0"][c0])
        return self.u_role[u0:u0 + nu], self.u_corr[u0:u0 + n * nu].reshape(n, nu).astype(np.float64)

    def block(self, i):
        B = super().block(i)
        if self.members == "main":
            r, _ = self.roles(i); mk = (r == 1).astype(np.float64)
            B["uP"], B["uF"] = B["uP"] * mk, B["uF"] * mk
        return B


def transverse(P):
    out = {}
    for i in range(P.nb):
        if str(P.b["state"][i]) != "edit": continue
        B = M.Pred.block(P, i); r, uc = P.roles(i); t, mn = r == 2, r == 1
        if not t.any() or not mn.any(): continue
        g = f"{P.b['set'][i]}_all"
        for j, kd in enumerate(B["kinds"]):
            Mm = B["uF"][j][mn].max()
            d = out.setdefault(g, {}).setdefault(kd, dict(err=[], lev=[], levc=[]))
            d["err"].append(float(np.abs(B["uP"][j] - B["uF"][j])[t].max() / Mm)); d["lev"].append(float(B["uF"][j][t].max() / Mm))
            d["levc"].append(float((B["uF"][j] + uc[j])[t].max() / Mm))
    return {g: {kd: dict(n=len(v["err"]), err_P90=float(np.quantile(v["err"], .9)), level_median=float(np.median(v["lev"])),
                         level_corr_median=float(np.median(v["levc"]))) for kd, v in d.items()} for g, d in out.items()}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--pred", nargs="+", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--members", default="main", choices=["all", "main"]); ap.add_argument("--quiet", action="store_true")
    A = ap.parse_args()
    import eaai2_evalcore_L as C
    rr = C.RunRecord(__file__, A)

    def run():
        res = dict(definitions=__doc__, members=A.members, per_file={}, main_table={})
        files = [M.parse_spec(s) for s in A.pred]; rr.set_data([p for _, _, p in files])
        for model, seed, path in files:
            P = Pred2(C.guard(path), A.members); S = M.summarise(P, envelopes=ENVS)
            edit_main = [bool(P.roles(i)[0][int(P.b["e"][i])] == 1) for i in range(P.nb)]
            res["per_file"][f"{model}:{seed}"] = dict(path=path, meta=P.meta, summary=S, transverse=transverse(P), edit_on_main=float(np.mean(edit_main)))
        for model in dict.fromkeys(m for m, _, _ in files):
            rows = {}
            for (m, seed, _) in files:
                if m != model: continue
                S = res["per_file"][f"{m}:{seed}"]["summary"]
                rows[seed] = {st: {g: {k: S[st][g][k]["P90"] for k in ("env_sw_both", "env_dl_sw_both", "hl93_service", "hl93_strength") if k in S[st][g]}
                                   for g in S[st]} for st in S}
            res["main_table"][model] = dict(per_seed=rows, n_seeds=len(rows))
        os.makedirs(os.path.dirname(os.path.abspath(A.out)), exist_ok=True); json.dump(res, open(A.out, "w"), indent=1)
        if not A.quiet:
            for model, t in res["main_table"].items():
                for s, r in t["per_seed"].items():
                    e = r.get("edit", {})
                    print(f"{model} seed {s} ({A.members}): " + " | ".join(f"{g}: " + ", ".join(f"{k} {v:.4f}" for k, v in e[g].items()) for g in ("homog_all", "het_all") if g in e))
        print("saved", A.out)
    C.run_guarded(rr, run)


if __name__ == "__main__":
    main()
