"""diag11 follow-up (no new model inference): (1) the B3(iii) 'alt' distribution split by its 12 sub-patterns, per family;
(2) arch test-set patch cases (sw_patch + rand_patch) split by patch length / span and by longitudinal half-span confinement.
  python code/diag11_alt_L.py
(1) The pattern index of each of the 50 alt samples per structure is regenerated from the same RNG as diag11_samples_L
    (default_rng([set, graph, 1100 + E_DISTS.index('alt')]); first call = pattern index) and checked against the stored
    samples. Per sample: gn (from raw_<set>.pkl; mixture F0 = direct predictions) and global rel = ||a E_w|| / ||a H_w||
    (mixture F0: from the stored direct predictions in models/*.pkl). Additionally, for the linear models and the exact
    un-jittered pattern p of every structure: gn and the distribution-weighted error sqrt(tr(E S E^T)/tr(H S H^T)) with
    S = p p^T * (1 1^T + I/48) (second moment of p times the U(0.75,1.25) node factor, before normalisation).
(2) Patch cases from the stored params (xa, l, sides). lfrac = l / span; 'one half only' = patch inside [x0, x0 + span/2]
    or [x0 + span/2, x1] (tolerance 1e-6 span). Linear models: gn vs truth a @ H (as diag11). Mixture F0 direct: gn per case
    from pilot_L/diag10/d3_evalsuper_<model>.json (direct, state edit, vs stored labels).
Outputs: pilot_L/diag11/alt_patch.json, pilot_L/diag11/alt_patch_tables.md
"""
import json, pickle
import numpy as np
import diag10_common_L as C
import diag11_common_L as D

Y = C.Y2R; OUT = f"{Y}/pilot_L/diag11"
PAT = ["half_left", "half_right", "thirds_1+3 (end thirds)", "third_2 (middle third)", "quarters_1+3", "quarters_2+4",
       "parity_even (alternate stations)", "parity_odd", "checker_half_A (L lines left half, R lines right half)",
       "checker_half_B (L right, R left)", "checker_parity_A (L even, R odd)", "checker_parity_B (L odd, R even)"]
LIN = {"u0": "model_F0_het_d256_aug3_e75_la1unit_lr3e-4_seed0", "u1": "model_F0_het_d256_aug3_e75_la1unit_lr3e-4_seed1",
       "u2": "model_F0_het_d256_aug3_e75_la1unit_lr3e-4_seed2", "l0": "model_LOADLIN_het_d256_aug3_e75_la1_seed0",
       "l1": "model_LOADLIN_het_d256_aug3_e75_la1_seed1", "l2": "model_LOADLIN_het_d256_aug3_e75_la1_seed2",
       "n0": "model_NGO_het_d256_aug3_e75_la1_seed0"}
MIX = {"m0": "model_F0_het_d256_aug3_e75_la1_seed0", "m1": "model_F0_het_d256_aug3_e75_la1_lr3e-4_seed1", "m2": "model_F0_het_d256_aug3_e75_la1_seed2"}
FAMS = {"unitF0": ["u0", "u1", "u2"], "LOADLIN": ["l0", "l1", "l2"], "NGO": ["n0"], "mixF0_direct": ["m0", "m1", "m2"]}
cache = pickle.load(open(f"{Y}/pilot_L/diag10/feH_edit.pkl", "rb")); SMP = pickle.load(open(f"{OUT}/samples_DE.pkl", "rb"))
MOD = {k: pickle.load(open(f"{OUT}/models/{v}.pkl", "rb"))["res"] for k, v in {**LIN, **MIX}.items()}
D3 = {m: json.load(open(f"{Y}/pilot_L/diag10/d3_evalsuper_{v}.json"))["raw"] for m, v in MIX.items()}
ALLM = list(LIN) + list(MIX); DI = D.E_DISTS.index("alt")

alt = {ts: {m: {"gn": [[] for _ in PAT], "rel": [[] for _ in PAT]} for m in ALLM} for ts in C.TESTSETS}
altx = {ts: {m: {"gn": [[] for _ in PAT], "Bw": [[] for _ in PAT]} for m in LIN} for ts in C.TESTSETS}
patch = {ts: [] for ts in C.TESTSETS if ts.endswith("arch")}
for si, ts in enumerate(C.TESTSETS):
    RAW = pickle.load(open(f"{OUT}/raw_{ts}.pkl", "rb"))
    for k, ((gi, G, b, be, ld), ch) in enumerate(zip(C.iter_testset(ts, len(cache[ts])), cache[ts])):
        s = be; H = ch["H"]; w = C.weights(s); Hw = H * w; uf = D.util_w(s); geo = D.Geo(s, ld); assert len(geo.pats) == 12
        rs = np.random.default_rng([si, gi, 1100 + DI]); idx = rs.integers(0, 12, 50)
        a = SMP[ts][k]["alt"]; a_chk = geo.pats[idx] * rs.uniform(0.75, 1.25, (50, len(ld))); a_chk /= np.linalg.norm(a_chk, axis=1, keepdims=True)
        assert np.allclose(a, a_chk, rtol=0, atol=1e-12)
        Q = a @ H; qn = np.linalg.norm(Q * w, axis=1); r = RAW[k]["E"]["alt"]
        Hm = {m: MOD[m][ts][k]["Hm"].astype(np.float64) for m in LIN}
        for m in ALLM:
            gn = r["gn"][m] if m in LIN else r["gn_direct"][m]
            P = a @ Hm[m] if m in LIN else MOD[m][ts][k]["direct"]["alt"].astype(np.float64)
            rel = np.linalg.norm((P - Q) * w, axis=1) / qn
            for i in range(50):
                alt[ts][m]["gn"][idx[i]].append(float(gn[i])); alt[ts][m]["rel"][idx[i]].append(float(rel[i]))
        # exact patterns (linear models)
        Pn = geo.pats / np.linalg.norm(geo.pats, axis=1, keepdims=True); Qx = Pn @ H; uFx = uf(Qx)
        for m in LIN:
            Ew = (Hm[m] - H) * w; gx = D.gn_batch(uf(Pn @ Hm[m]), uFx)[0]
            for j, p in enumerate(geo.pats):
                S = np.outer(p, p) * (1 + np.eye(len(p)) / 48)
                altx[ts][m]["gn"][j].append(float(gx[j])); altx[ts][m]["Bw"][j].append(float(np.sqrt(np.trace(Ew @ Ew.T @ S) / np.trace(Hw @ Hw.T @ S))))
        # arch patch cases
        if ts in patch:
            ac, kinds = C.case_matrix(G, s, "edit", ld); x0, span = geo.dk.x0, geo.dk.span; mid = x0 + span / 2; tol = 1e-6 * span
            Qc = ac @ H; uFc = uf(Qc); gnl = {m: D.gn_batch(uf(ac @ Hm[m]), uFc)[0] for m in LIN}
            relc = {m: np.linalg.norm((ac @ Hm[m] - Qc) * w, axis=1) / np.linalg.norm(Qc * w, axis=1) for m in LIN}
            for kd in ("sw_patch", "rand_patch"):
                ii = np.flatnonzero(kinds[:50] == kd)
                gmix = {m: D3[m][ts]["direct"]["edit"]["case"][kd][k] for m in MIX}
                for jj, i in enumerate(ii):
                    pr = G["params"][i]; assert pr["kind"] == {"sw_patch": "sw_patch", "rand_patch": "patch"}[kd]
                    xa, l = pr["xa"], pr["l"]; half = (xa + l <= mid + tol) or (xa >= mid - tol)
                    patch[ts].append(dict(kind=kd, lfrac=l / span, half=bool(half), sides=pr.get("sides", "both"),
                                          gn={**{m: float(gnl[m][i]) for m in LIN}, **{m: float(gmix[m][jj]) for m in MIX}},
                                          rel={m: float(relc[m][i]) for m in LIN}))
    print(ts, "done", flush=True)


def q(x, p): x = np.asarray(x, float); return float(np.quantile(x, p)) if len(x) else float("nan")


def cell(vals, fmt="{:.3f}"):
    v = [x for x in vals if np.isfinite(x)]
    if not v: return "–"
    return fmt.format(v[0]) if len(v) == 1 else fmt.format(np.mean(v)) + " [" + fmt.format(min(v)) + "–" + fmt.format(max(v)) + "]"


FG = {"vierendeel": ["homog_vierendeel", "het_vierendeel"], "arch": ["homog_arch", "het_arch"], "girder": ["homog_girder", "het_girder"]}
GROUPS = {f"{h}_{f}": [f"{h}_{f}"] for h in ("homog", "het") for f in ("vierendeel", "arch", "girder")}
summ = {"alt": {}, "alt_exact": {}, "patch": {}}
L = ["# diag11 follow-up: alt sub-patterns and arch patch cases (code/diag11_alt_L.py)", ""]
for g, sets in GROUPS.items():
    summ["alt"][g] = {}; summ["alt_exact"][g] = {}
    L += [f"### alt by sub-pattern: {g}", "", "gn P90 over (graph x sample) with n samples; rel = median per-sample global relative error. Exact = un-jittered pattern, one per structure (100): gn P90 and median of sqrt(tr ESE^T / tr HSH^T).", "",
          "| pattern | n | unitF0 gn P90 | LOADLIN gn P90 | NGO gn P90 | mixF0 dir gn P90 | unitF0 rel med | LOADLIN rel med | NGO rel med | mixF0 rel med | exact: unitF0 gn P90 | LOADLIN gn P90 | unitF0 Bw med | LOADLIN Bw med |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for j, nm in enumerate(PAT):
        st = {m: dict(gn_P90=q(sum((alt[t][m]["gn"][j] for t in sets), []), .9), rel_med=q(sum((alt[t][m]["rel"][j] for t in sets), []), .5),
                      n=len(sum((alt[t][m]["gn"][j] for t in sets), []))) for m in ALLM}
        sx = {m: dict(gn_P90=q(sum((altx[t][m]["gn"][j] for t in sets), []), .9), Bw_med=q(sum((altx[t][m]["Bw"][j] for t in sets), []), .5)) for m in LIN}
        summ["alt"][g][nm] = st; summ["alt_exact"][g][nm] = sx
        L.append(f"| {nm} | {st['u0']['n']} | " + " | ".join(cell([st[m]["gn_P90"] for m in FAMS[f]]) for f in FAMS) + " | " +
                 " | ".join(cell([st[m]["rel_med"] for m in FAMS[f]]) for f in FAMS) + " | " +
                 " | ".join(cell([sx[m][kk] for m in FAMS[f]]) for kk in ("gn_P90", "Bw_med") for f in ("unitF0", "LOADLIN")) + " |")
    L.append("")
BL = [("<0.25", 0, 0.25), ("0.25-0.5", 0.25, 0.5), ("0.5-0.75", 0.5, 0.75), (">0.75", 0.75, 9)]
for ts, rows in patch.items():
    summ["patch"][ts] = {}
    L += [f"### arch patch cases: {ts} (sw_patch: l = 0.2 span, 20 per structure; rand_patch: l ~ U(0.1, 1) span, 3 per structure)", "",
          "gn P90 over cases (and median global rel for the linear models). 'one half' = patch inside one longitudinal half-span. mixF0 = direct (diag10 D3 json, vs stored labels).", "",
          "| subset | n | unitF0 gn P90 | LOADLIN gn P90 | NGO gn P90 | mixF0 dir gn P90 | unitF0 rel med | LOADLIN rel med | NGO rel med |", "|---|---|---|---|---|---|---|---|---|"]
    subsets = [("sw_patch (l = 0.2)", lambda r: r["kind"] == "sw_patch"), ("sw_patch, one half only", lambda r: r["kind"] == "sw_patch" and r["half"]),
               ("sw_patch, crossing midspan", lambda r: r["kind"] == "sw_patch" and not r["half"])]
    for bn, lo, hi in BL:
        subsets.append((f"rand_patch l/span {bn}", lambda r, lo=lo, hi=hi: r["kind"] == "rand_patch" and lo <= r["lfrac"] < hi))
    subsets += [("rand_patch, one half only", lambda r: r["kind"] == "rand_patch" and r["half"]), ("rand_patch, crossing midspan", lambda r: r["kind"] == "rand_patch" and not r["half"]),
                ("rand_patch, one half only, l/span 0.25-0.5", lambda r: r["kind"] == "rand_patch" and r["half"] and 0.25 <= r["lfrac"] < 0.5),
                ("rand_patch, both lateral sides", lambda r: r["kind"] == "rand_patch" and r["sides"] == "both"),
                ("rand_patch, one lateral side (L or R lines only)", lambda r: r["kind"] == "rand_patch" and r["sides"] != "both"),
                ("all patch cases (sw + rand)", lambda r: True), ("all patch, one half only", lambda r: r["half"])]
    for nm, fn in subsets:
        rr = [r for r in rows if fn(r)]
        st = {m: dict(gn_P90=q([r["gn"][m] for r in rr], .9), rel_med=q([r["rel"][m] for r in rr], .5) if m in LIN else float("nan")) for m in ALLM}
        summ["patch"][ts][nm] = dict(n=len(rr), **st)
        L.append(f"| {nm} | {len(rr)} | " + " | ".join(cell([st[m]["gn_P90"] for m in FAMS[f]]) for f in FAMS) + " | " +
                 " | ".join(cell([st[m]["rel_med"] for m in FAMS[f]]) for f in ("unitF0", "LOADLIN", "NGO")) + " |")
    L.append("")
json.dump(summ, open(f"{OUT}/alt_patch.json", "w"), indent=1)
open(f"{OUT}/alt_patch_tables.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
