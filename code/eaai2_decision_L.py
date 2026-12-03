"""EAAI v2, EXPLORATORY development analysis (development set truss_test_audit only): decision-level error measures from the
stored prediction files (new file; no existing file is edited).

Reads (development only, every path through eaai2_common_L.guard_v2):
  batch 1  eaai_v2/results/posttrain_dev_batch1/predictions/<label>_s<seed>.npz  (selection.json)
  batch 2  eaai_v2/results/posttrain_dev_batch2/predictions_chunks/<label>_s<seed>__<pickle>.npz  (selection_batch2.json)
Arrays are STREAMED block by block straight from the .npy members of the .npz zip (no full array in memory); case_params is
never read. State "edit" only.

Definitions reused from the project (so that they agree with the primary endpoint):
  envelopes   eaai2_metrics_L.ENVS (sw_both = sw_patch + sw_axle2); U_env(e) = max over the envelope's cases of u_k(e),
              separately for prediction and FE (eaai_metrics_L.per_block).
  main        u_role == 1 (eaai2_metrics_L.Pred2.block with --members main: non-main utilisations set to 0 in BOTH arrays).
  gn          eaai_metrics_L.gn (normalised governing error); check: P90 over structures of env_sw_both gn, edit state.
  u layout    [beams (Mb), trusses (Mt)];  q layout per case: truss N (Mt) | beams Mb x [N, T, My_i, My_j, Mz_i, Mz_j], N and N m.
Decision measures, per structure, for the envelope sw_both and for the "worst case" of the kinds ch_oneside, ch_offset,
hl93_strength (= the per-member envelope over the cases of that kind; its structure maximum is the maximum over the cases):
  1  miss_strict   FE U_env at the member with the largest predicted U_env < (1 - 1e-6) x max FE U_env (main members)
                   [the 1e-6 tolerance is eaai_metrics_L id_exact; it only removes exact FE ties of symmetric members]
     miss_argmax   argmax index differs (raw, ties counted as misses; JSON only)
     miss_tol95    FE U_env at the predicted governing member < 0.95 x max FE U_env (also 0.999 and 0.99: miss_tol999, miss_tol99)
  2  signed        (max_main U_env,pred - max_main U_env,FE) / max_main U_env,FE
  3  flip          max FE and max pred on different sides of 1.0 (u = elastic first-yield utilisation, fy = 355 MPa)
Force components, all stored cases of the edit state (incl. the appended 'single' case), main members only:
  4  torsion T (beams): per structure max |T_P - T_F| and max |T_F| (kN m); err / max(|My|, |Mz|) FE over main beams and cases;
     the 10 % main beams with the largest max_c |T_F| (at least 1): |T_P - T_F| / |T_F| at that member's worst FE case.
  5  max |N| (main trusses + main beams; not applicable when FE max |N| < 1 kN, i.e. girders) and max end moment |My|, |Mz| (main beams) per structure: (pred - FE) / FE.
Groups: set (homog / het) x family (all, arch, girder, vierendeel) x subset (all structures; gidx >= 100, i.e. without the 100
per family and set used for checkpoint selection). Per seed, then the mean over the seeds available.

  python code/eaai2_decision_L.py [--labels L,N] [--workers 4] [--out eaai_v2/results/decision_dev]
"""
import argparse, glob, json, math, os, re, resource, sys, time, zipfile
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); Y2R = os.path.dirname(HERE); sys.path.insert(0, HERE)
import eaai2_common_L as EC  # noqa: E402  (guard_v2)
import eaai_metrics_L as M  # noqa: E402  (gn, ENVELOPES)
import eaai2_metrics_L as M2  # noqa: E402  (ENVS)

B1 = os.path.join(Y2R, "eaai_v2/results/posttrain_dev_batch1")
B2 = os.path.join(Y2R, "eaai_v2/results/posttrain_dev_batch2")
ORDER = ["L", "Lutil", "L_R1", "L_R0", "N", "T", "F", "U", "Jft", "Jscr", "G", "Lloc", "Lglob", "S", "Snat", "SD"]
ENV_SETS = {"env_sw_both": tuple(M2.ENVS["sw_both"]), "ch_oneside": ("ch_oneside",), "ch_offset": ("ch_offset",),
            "hl93_strength": ("hl93_strength",)}
FAMS = ("arch", "girder", "vierendeel")
MISS_TIES = 1e-6


# ------------------------------------------------------------------ streaming reader
class NpyStream:
    """Sequential reader of one 1-D .npy member of an .npz (zip) file."""

    def __init__(self, zf, name):
        self.f = zf.open(name + ".npy"); v = np.lib.format.read_magic(self.f)
        rd = np.lib.format.read_array_header_1_0 if v == (1, 0) else np.lib.format.read_array_header_2_0
        shape, fortran, self.dt = rd(self.f); assert len(shape) == 1 and not fortran, (name, shape)
        self.n, self.pos, self.isz = shape[0], 0, self.dt.itemsize

    def _bytes(self, nb):
        out = bytearray()
        while len(out) < nb:
            c = self.f.read(min(nb - len(out), 1 << 26))
            if not c: raise EOFError
            out += c
        return bytes(out)

    def read(self, start, count):
        while self.pos < start:                     # skip (decompress and drop)
            k = min(start - self.pos, (1 << 26) // self.isz); self._bytes(k * self.isz); self.pos += k
        assert start == self.pos, (start, self.pos)
        a = np.frombuffer(self._bytes(count * self.isz), dtype=self.dt); self.pos += count
        return a


def small(zf, name):
    with zf.open(name + ".npy") as f:
        return np.lib.format.read_array(f, allow_pickle=False)


# ------------------------------------------------------------------ per structure
def env_rec(uP, uF, kinds, kk):
    if not all(x in kinds for x in kk): return None
    ii = np.flatnonzero(np.isin(kinds, kk)); EF, EP = uF[ii].max(0), uP[ii].max(0)
    mF, mP = float(EF.max()), float(EP.max()); jP, jF = int(EP.argmax()), int(EF.argmax())
    return dict(n_cases=len(ii), maxF=mF, maxP=mP, signed=(mP - mF) / mF, gn=M.gn(EP, EF),
                miss_strict=bool(EF[jP] < (1 - MISS_TIES) * mF), miss_argmax=bool(jP != jF), miss_tol999=bool(EF[jP] < 0.999 * mF), miss_tol99=bool(EF[jP] < 0.99 * mF), miss_tol95=bool(EF[jP] < 0.95 * mF),
                flip=bool((mF > 1.0) != (mP > 1.0)), unsafe_flip=bool(mF > 1.0 and mP <= 1.0))


def force_rec(qP, qF, Mt, Mb, role):
    rb, rt = role[:Mb] == 1, role[Mb:] == 1
    n = len(qP); tP, tF = qP[:, :Mt][:, rt], qF[:, :Mt][:, rt]
    bP, bF = qP[:, Mt:].reshape(n, Mb, 6)[:, rb], qF[:, Mt:].reshape(n, Mb, 6)[:, rb]
    r = dict(n_main_beams=int(rb.sum()), n_main_trusses=int(rt.sum()))
    NF = np.concatenate([np.abs(tF).ravel(), np.abs(bF[..., 0]).ravel()]); NP = np.concatenate([np.abs(tP).ravel(), np.abs(bP[..., 0]).ravel()])
    # girder grillages carry no axial force under vertical load (FE max |N| = 0): N not applicable when FE max |N| < 1 kN
    r["N_signed"] = float((NP.max() - NF.max()) / NF.max()) if NF.size and NF.max() >= 1e3 else float("nan")
    r["N_maxF_kN"] = float(NF.max() / 1e3) if NF.size else float("nan")
    if rb.sum() == 0:
        r.update(M_signed=float("nan"), T_err_kNm=float("nan"), T_maxF_kNm=float("nan"), T_err_fracM=float("nan"), M_maxF_kNm=float("nan"), T_top10_rel=[])
        return r
    MF, MP = np.abs(bF[..., 2:6]).max(), np.abs(bP[..., 2:6]).max()
    r["M_signed"] = float((MP - MF) / MF) if MF > 0 else float("nan"); r["M_maxF_kNm"] = float(MF / 1e3)
    TF, TP = bF[..., 1], bP[..., 1]; err = np.abs(TP - TF)
    r["T_err_kNm"] = float(err.max() / 1e3); r["T_maxF_kNm"] = float(np.abs(TF).max() / 1e3)
    r["T_err_fracM"] = float(err.max() / MF) if MF > 0 else float("nan")
    r["T_maxF_fracM"] = float(np.abs(TF).max() / MF) if MF > 0 else float("nan")
    tm = np.abs(TF).max(0); k = max(1, int(math.ceil(0.1 * len(tm)))); top = np.argsort(-tm)[:k]
    cs = np.abs(TF[:, top]).argmax(0); f = np.abs(TF[cs, top]); e = np.abs(TP[cs, top] - TF[cs, top])
    r["T_top10_rel"] = [float(x) for x in (e[f > 0] / f[f > 0])]
    return r


def process_file(path):
    """One prediction file -> list of per-structure records (edit state)."""
    EC.guard_v2(path); t0 = time.time()
    zf = zipfile.ZipFile(path)
    b = {k: small(zf, "blk_" + k) for k in ("gidx", "set", "fam", "state", "Mt", "Mb", "case0", "ncase", "e", "src")}
    ck, q0, u0 = small(zf, "case_kind").astype(str), small(zf, "case_q0"), small(zf, "case_u0")
    S = {k: NpyStream(zf, k) for k in ("u_pred", "u_true", "u_role", "q_pred", "q_true")}
    out = []
    for i in range(len(b["gidx"])):
        if str(b["state"][i]) != "edit": continue
        c0, n = int(b["case0"][i]), int(b["ncase"][i]); Mt, Mb = int(b["Mt"][i]), int(b["Mb"][i]); nu, nq = Mt + Mb, Mt + 6 * Mb
        a_u, a_q = int(u0[c0]), int(q0[c0])
        assert np.all(np.diff(u0[c0:c0 + n]) == nu) and np.all(np.diff(q0[c0:c0 + n]) == nq)
        uP = S["u_pred"].read(a_u, n * nu).reshape(n, nu).astype(np.float64); uF = S["u_true"].read(a_u, n * nu).reshape(n, nu).astype(np.float64)
        role = S["u_role"].read(a_u, n * nu).reshape(n, nu)[0]
        qP = S["q_pred"].read(a_q, n * nq).reshape(n, nq).astype(np.float64); qF = S["q_true"].read(a_q, n * nq).reshape(n, nq).astype(np.float64)
        mk = (role == 1).astype(np.float64); uPm, uFm = uP * mk, uF * mk     # = Pred2.block(members="main")
        kinds = ck[c0:c0 + n]
        r = dict(set=str(b["set"][i]), fam=str(b["fam"][i]), gidx=int(b["gidx"][i]), src=str(b["src"][i]), e=int(b["e"][i]),
                 edit_on_main=bool(role[int(b["e"][i])] == 1), n_cases=n)
        r["env"] = {name: env_rec(uPm, uFm, kinds, kk) for name, kk in ENV_SETS.items()}
        r["force"] = force_rec(qP, qF, Mt, Mb, role)
        out.append(r)
    return dict(path=path, recs=out, secs=time.time() - t0, maxrss_MB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)


# ------------------------------------------------------------------ aggregation
def qs(x, p): x = np.asarray(x, float); x = x[np.isfinite(x)]; return float(np.quantile(x, p)) if len(x) else None


def stats(recs):
    o = dict(n_structures=len(recs))
    for name in ENV_SETS:
        E = [r["env"][name] for r in recs if r["env"][name] is not None]
        if not E: o[name] = None; continue
        v = lambda k: np.array([x[k] for x in E], float)
        s, mF = v("signed"), v("maxF"); near = np.abs(mF - 1.0) <= 0.10
        o[name] = dict(n=len(E), n_cases_per_structure=sorted({x["n_cases"] for x in E}),
                       gn_P90=qs(v("gn"), .9), miss_strict=float(v("miss_strict").mean()), miss_argmax=float(v("miss_argmax").mean()),
                       miss_tol999=float(v("miss_tol999").mean()), miss_tol99=float(v("miss_tol99").mean()), miss_tol95=float(v("miss_tol95").mean()),
                       signed_median=qs(s, .5), signed_P10=qs(s, .1), signed_P90=qs(s, .9),
                       under5=float((s < -0.05).mean()), under10=float((s < -0.10).mean()), over5=float((s > 0.05).mean()), over10=float((s > 0.10).mean()),
                       maxF_median=qs(mF, .5), maxF_P10=qs(mF, .1), maxF_P90=qs(mF, .9), share_maxF_gt1=float((mF > 1).mean()),
                       n_near_limit=int(near.sum()), flip_rate=float(v("flip").mean()), unsafe_flip_rate=float(v("unsafe_flip").mean()),
                       flip_rate_near_limit=float(v("flip")[near].mean()) if near.any() else None)
    F = [r["force"] for r in recs]; g = lambda k: np.array([x.get(k, np.nan) for x in F], float)
    top = [y for x in F for y in x["T_top10_rel"]]; topw = [max(x["T_top10_rel"]) for x in F if x["T_top10_rel"]]
    o["torsion"] = dict(n=int(np.isfinite(g("T_err_kNm")).sum()), units="kN m (stored N m / 1e3)",
                        T_err_kNm_median=qs(g("T_err_kNm"), .5), T_err_kNm_P90=qs(g("T_err_kNm"), .9),
                        T_maxF_kNm_median=qs(g("T_maxF_kNm"), .5), T_maxF_kNm_P90=qs(g("T_maxF_kNm"), .9),
                        M_maxF_kNm_median=qs(g("M_maxF_kNm"), .5),
                        T_err_fracM_median=qs(g("T_err_fracM"), .5), T_err_fracM_P90=qs(g("T_err_fracM"), .9),
                        T_maxF_fracM_median=qs(g("T_maxF_fracM"), .5),
                        top10_rel_median=qs(top, .5), top10_rel_P90=qs(top, .9), top10_n=len(top),
                        top10_rel_worst_per_structure_median=qs(topw, .5), top10_rel_worst_per_structure_P90=qs(topw, .9))
    o["axial"] = dict(median=qs(g("N_signed"), .5), P10=qs(g("N_signed"), .1), P90=qs(g("N_signed"), .9), maxF_kN_median=qs(g("N_maxF_kN"), .5))
    o["moment"] = dict(median=qs(g("M_signed"), .5), P10=qs(g("M_signed"), .1), P90=qs(g("M_signed"), .9))
    return o


def group_stats(recs):
    out = {}
    for sub, keep in (("all", lambda r: True), ("gidx100", lambda r: r["gidx"] >= 100)):
        for st in ("homog", "het"):
            for fam in ("all",) + FAMS:
                R = [r for r in recs if keep(r) and r["set"] == st and (fam == "all" or r["fam"] == fam)]
                if R: out[f"{sub}|{st}|{fam}"] = stats(R)
    return out


def seed_mean(per_seed):
    """Mean over seeds of every numeric leaf (None / missing ignored)."""
    seeds = list(per_seed.values())

    def rec(xs):
        xs = [x for x in xs if x is not None]
        if not xs: return None
        if isinstance(xs[0], dict): return {k: rec([x.get(k) for x in xs]) for k in xs[0]}
        if isinstance(xs[0], bool) or isinstance(xs[0], (int, float)):
            v = [float(x) for x in xs if x is not None and np.isfinite(float(x))]
            return float(np.mean(v)) if v else None
        return xs[0]
    return rec(seeds)


# ------------------------------------------------------------------ inputs
def runs(labels):
    """[(label, seed, [files])] from the selection files, in ORDER."""
    R = []
    for s in json.load(open(os.path.join(B1, "selection.json"))):
        f = os.path.join(B1, "predictions", f"{s['label']}_s{s['seed']}.npz")
        if os.path.exists(f): R.append((s["label"], int(s["seed"]), [f]))
    for s in json.load(open(os.path.join(B2, "selection_batch2.json"))):
        fs = sorted(glob.glob(os.path.join(B2, "predictions_chunks", f"{s['label']}_s{s['seed']}__*.npz")))
        fs = [f for f in fs if re.match(rf"{re.escape(s['label'])}_s{s['seed']}__test_(homog|het)_[a-z]+\.npz$", os.path.basename(f))]
        if fs: R.append((s["label"], int(s["seed"]), fs))
    R = [r for r in R if not labels or r[0] in labels]
    return sorted(R, key=lambda r: (ORDER.index(r[0]) if r[0] in ORDER else 99, r[1]))


# ------------------------------------------------------------------ tables
def fmt(x, pct=False, d=3):
    if x is None: return "–"
    if d == 0: return f"{x:.0f}"
    return f"{100 * x:.1f}" if pct else f"{x:.{d}f}"


def table(res, title, cols, sub, fam="all", note=""):
    L = [f"### {title}" + (f" — {note}" if note else ""), "",
         "| model | n seeds | " + " | ".join(f"{h} homog" for h, _, _ in cols) + " | " + " | ".join(f"{h} het" for h, _, _ in cols) + " |",
         "|---|---|" + "---|" * (2 * len(cols))]
    for lab in [l for l in ORDER if l in res]:
        m = res[lab]["seed_mean"]; row = [lab, str(res[lab]["n_seeds"])]
        for st in ("homog", "het"):
            g = m.get(f"{sub}|{st}|{fam}") or {}
            for _, path, kind in cols:
                v = g
                for p in path:
                    v = v.get(p) if isinstance(v, dict) else None
                row.append(fmt(v, pct=(kind == "pct"), d=(1 if kind == "kNm" else 0 if kind == "n" else 3)))
        L.append("| " + " | ".join(row) + " |")
    return L + [""]


def tables_md(res):
    L = ["# Decision-level error measures (EXPLORATORY, development set)", "",
         "Development data only (`truss_test_audit`, 400 per family and set; state `edit`; main members). Exploratory analysis, not a protocol endpoint.",
         "Values are means over the available seeds (n seeds column; T, Jscr, Snat, SD have one seed). Rates and shares in %.",
         "'gidx >= 100' excludes the first 100 structures per family and set (used for checkpoint selection).",
         "Definitions: `code/eaai2_decision_L.py` docstring and `pilot_L/DECISION_NOTES_20261120.md`.", ""]
    for sub, sname in (("all", "all structures (1200 homog / 1200 het)"), ("gidx100", "structures with gidx >= 100 (900 / 900)")):
        L += [f"## Pooled over families, {sname}", ""]
        L += table(res, "Check: P90 env_sw_both gn (primary endpoint metric)", [("gn P90", ("env_sw_both", "gn_P90"), "f")], sub)
        for env in ENV_SETS:
            L += table(res, f"M1 governing-member miss rate (%), {env}",
                       [("strict", (env, "miss_strict"), "pct"), ("tol 0.1%", (env, "miss_tol999"), "pct"), ("tol 1%", (env, "miss_tol99"), "pct"), ("tol 5%", (env, "miss_tol95"), "pct")], sub)
            L += table(res, f"M2 signed error of structure max utilisation, {env}",
                       [("med", (env, "signed_median"), "f"), ("P10", (env, "signed_P10"), "f"), ("P90", (env, "signed_P90"), "f"),
                        ("<-5%", (env, "under5"), "pct"), ("<-10%", (env, "under10"), "pct"), (">+5%", (env, "over5"), "pct"), (">+10%", (env, "over10"), "pct")], sub)
            L += table(res, f"M3 check flip at u = 1.0, {env}",
                       [("FE max med", (env, "maxF_median"), "f"), ("n |maxFE-1|<=0.1", (env, "n_near_limit"), "n"),
                        ("flip %", (env, "flip_rate"), "pct"), ("flip % of near-limit", (env, "flip_rate_near_limit"), "pct"), ("unsafe flip %", (env, "unsafe_flip_rate"), "pct")], sub)
        L += table(res, "M4 torsion (all stored edit cases, main beams)",
                   [("|dT|max med kNm", ("torsion", "T_err_kNm_median"), "kNm"), ("|dT|max P90 kNm", ("torsion", "T_err_kNm_P90"), "kNm"),
                    ("|T_FE|max med kNm", ("torsion", "T_maxF_kNm_median"), "kNm"), ("|T_FE|max P90 kNm", ("torsion", "T_maxF_kNm_P90"), "kNm"), ("|dT|/Mmax med", ("torsion", "T_err_fracM_median"), "f"),
                    ("|dT|/Mmax P90", ("torsion", "T_err_fracM_P90"), "f"), ("top10% rel med", ("torsion", "top10_rel_median"), "f"),
                    ("top10% rel P90", ("torsion", "top10_rel_P90"), "f")], sub)
        L += table(res, "M5 signed error of structure max |N| and max |M| (all stored edit cases, main members)",
                   [("N med", ("axial", "median"), "f"), ("N P10", ("axial", "P10"), "f"), ("N P90", ("axial", "P90"), "f"),
                    ("M med", ("moment", "median"), "f"), ("M P10", ("moment", "P10"), "f"), ("M P90", ("moment", "P90"), "f")], sub)
    L += ["## Per family (all structures), envelope sw_both and torsion", ""]
    for fam in FAMS:
        L += table(res, f"{fam}: M1 / M2 on env_sw_both",
                   [("miss strict", ("env_sw_both", "miss_strict"), "pct"), ("miss tol1%", ("env_sw_both", "miss_tol99"), "pct"), ("miss tol5%", ("env_sw_both", "miss_tol95"), "pct"),
                    ("signed med", ("env_sw_both", "signed_median"), "f"), ("P10", ("env_sw_both", "signed_P10"), "f"),
                    ("<-5%", ("env_sw_both", "under5"), "pct")], "all", fam)
        L += table(res, f"{fam}: M4 torsion",
                   [("|dT|max med kNm", ("torsion", "T_err_kNm_median"), "kNm"), ("|T_FE|max med kNm", ("torsion", "T_maxF_kNm_median"), "kNm"),
                    ("|dT|/Mmax med", ("torsion", "T_err_fracM_median"), "f"), ("top10% rel med", ("torsion", "top10_rel_median"), "f")], "all", fam)
    return "\n".join(L)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--labels", default=""); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(Y2R, "eaai_v2/results/decision_dev")); ap.add_argument("--files", nargs="*", default=None)
    A = ap.parse_args(); os.makedirs(A.out, exist_ok=True); t0 = time.time()
    log = open(os.path.join(A.out, "run.log"), "a")

    def P(*a):
        s = " ".join(str(x) for x in a); print(s, flush=True); log.write(s + "\n"); log.flush()
    if A.files:                                     # memory / speed probe on single files
        for f in A.files:
            r = process_file(f); P("probe", f, len(r["recs"]), "edit structures", f"{r['secs']:.0f}s", f"maxrss {r['maxrss_MB']:.0f} MB")
        return
    R = runs([x for x in A.labels.split(",") if x]); P("EXPLORATORY development analysis; runs:", [(l, s, len(f)) for l, s, f in R])
    jobs = [f for _, _, fs in R for f in fs]
    with Pool(A.workers, maxtasksperchild=1) as pool:
        done = {}
        for r in pool.imap_unordered(process_file, sorted(jobs, key=lambda f: -os.path.getsize(f))):
            done[r["path"]] = r; P(f"done {os.path.relpath(r['path'], Y2R)}: {len(r['recs'])} edit structures, {r['secs']:.0f}s, worker maxrss {r['maxrss_MB']:.0f} MB, elapsed {time.time() - t0:.0f}s")
    res = {}
    for lab, seed, fs in R:
        recs = [x for f in fs for x in done[f]["recs"]]
        res.setdefault(lab, dict(per_seed={}, files={}))
        res[lab]["per_seed"][str(seed)] = group_stats(recs); res[lab]["files"][str(seed)] = [os.path.relpath(f, Y2R) for f in fs]
        res[lab]["per_seed"][str(seed)]["_edit_on_main_share"] = float(np.mean([x["edit_on_main"] for x in recs]))
    for lab in res:
        res[lab]["n_seeds"] = len(res[lab]["per_seed"]); res[lab]["seed_mean"] = seed_mean(res[lab]["per_seed"])
    peak_child = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024
    out = dict(note="EXPLORATORY development-set analysis (truss_test_audit); not a protocol endpoint; no sealed data read.",
               definitions=__doc__, model_order=ORDER, results=res,
               check_primary_L={k: res["L"]["seed_mean"].get(f"all|{k}|all", {}).get("env_sw_both", {}).get("gn_P90") for k in ("homog", "het")} if "L" in res else None,
               runtime_s=time.time() - t0, peak_worker_maxrss_MB=peak_child)
    json.dump(out, open(os.path.join(A.out, "decision_summary.json"), "w"), indent=1)
    open(os.path.join(A.out, "decision_tables.md"), "w").write(tables_md(res))
    P("check L env_sw_both P90 (seed mean, all structures):", out["check_primary_L"], "expected 0.0417 / 0.0560")
    P(f"total {time.time() - t0:.0f}s, peak worker maxrss {peak_child:.0f} MB; saved {A.out}")


if __name__ == "__main__":
    main()
