"""EAAI v1 package D, spec v1.1 sec. 4.4: algebraic and numerical audit on the development test set (no training,
no sealed data). Reuses the diag10 helpers (diag10_common_L: real_force_L's own load / fe / util / collate, CPU).
  python code/eaai_algebra_L.py [--n 20] [--threads 8] [--out eaai_v1/audit/numerical_audit.csv] [--smoke]
            [--L ckpt] [--N ckpt] [--F ckpt] [--U ckpt] [--J ckpt] [--G ckpt]   (defaults: seed-0 models listed below)

Usages (how each model produces member forces for a load f, f = vertical nodal loads Fz (Nn,), N, downward < 0):
  L  GNNLoadLin direct forward                         (strictly linear in f by construction)
  N  GNNLoadLin(nonlin=True, nl_norm='none') direct    (control: nonlinear twin)
  F  GNNForceL (F0, vnode) direct, multi-load trained  (control)
  U  GNNForceL unit-load model, superposition: q(f) = sum_j a_j q_hat(e_j), a_j = -Fz_j over the loadable nodes,
     q_hat(e_j) = forward with a single -1 N load at node j (as eval_multiload_super_L / diag10)
  J  same superposition with the UNITSUPER checkpoint (ONLY epoch-4 checkpoints of the interrupted J-ft run exist; no
     J-scratch model exists; the row tests the usage, not a finished model)
  G  GNNGreenNGO (r 64, d_t 128, a_hid 8, psi spline, A mlp, out direct) direct
Sample: first --n structures of each dev test set pilot_L/multiload/test_{homog,het}_{fam}.pkl (state 'edit').
Test loads per structure: the 10 random cases + sweep positions 0, 9, 19 of each sweep (16 cases), all downward.
Properties (deviation d per (structure, case) = max|A - B| / max|B| over the full signed member vector
[truss N (Mt), beam basic forces (Mb x 6)] in raw units; reported max and median over all pairs):
  scale_a      model(a f) vs a model(f), a in {0.25, 4, 0.3, 3.7}     (positive scaling; powers of 2 are exact in float)
  sign         model(-f) vs -model(f)                                  (global sign reversal; -f is an upward load)
  additivity   model(f1 + f2) vs model(f1) + model(f2), f1, f2 = consecutive test cases
  zero         max|model(0)| / median over cases of max|model(f)|  (one value per structure; nan = model returns non-finite)
  single_node  direct model(P e_j) vs P model(e_j) at 5 loadable nodes, P in {1 N, 1e5 N} (single-node consistency of the
               direct forward; for U and J the 'direct' path is the F0 forward itself, i.e. this is the F0 degree-1
               homogeneity that their superposition relies on)
  permutation  random permutation of node, beam and truss order (np.random.default_rng([gi, set, 99])); output of the
               permuted structure mapped back vs output of the original, same loads
FE (exact operator, float64, all 600 dev test structures, states edit and base):
  fe_super_vs_direct64  sum_j a_j H_FE e_j (SuperLU, one factorisation) vs an independent float64 direct solve of each
                        combined case (scipy spsolve on a fresh assembly): solver/round-off level
  fe_super_vs_labels    same superposition vs the stored float32 labels of the 50 cases (storage precision 6e-8 x scale)
Tolerance reading (no fixed threshold): float32 forward ~ 1e-7 relative per operation; a strictly linear model is
expected at 1e-7..1e-5 (accumulation over ~10 layers and the scale chain); anything >= 1e-3 is a structural non-linearity.
FE in float64: ~1e-12..1e-9 (condition of K, see NULLSPACE_AUDIT); vs float32 labels ~1e-7.
"""
import argparse, csv, json, os, sys, time, types
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=20); ap.add_argument("--threads", type=int, default=8); ap.add_argument("--smoke", action="store_true")
ap.add_argument("--out", default=""); ap.add_argument("--fe_n", type=int, default=100, help="structures per dev test set for the FE rows")
ap.add_argument("--models", default="L,N,F,U,J,G")
P0 = "pilot_L"
DEF = dict(L=f"{P0}/loadlin/model_LOADLIN_het_d256_aug3_e75_la1_seed0.pt", N=f"{P0}/loadlin/model_LOADNL_het_d256_aug3_e75_la1_nonlin_seed0.pt",
           F=f"{P0}/multiload/model_F0_het_d256_aug3_e75_la1_lr3e-4_seed0.pt", U=f"{P0}/unitload/model_F0_het_d256_aug3_e75_la1unit_lr3e-4_seed0.pt",
           J=f"{P0}/unitsuper/ckpt_UNITSUPER_het_d256_aug3_la1_ftunit75_lr1e-4_e36_seed0_ep4.pt", G=f"{P0}/ngo/model_NGO_het_d256_aug3_e75_la1_seed0.pt")
for k, v in DEF.items(): ap.add_argument(f"--{k}", default=v)
A, _rest = ap.parse_known_args()
sys.argv = [sys.argv[0]]                                  # diag10_common_L execs real_force_L with its own argv
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import diag10_common_L as C  # noqa: E402
torch = C.torch; C.set_threads(A.threads)
Y2R = C.Y2R
if A.smoke: A.n, A.fe_n = 2, 2
OUT = A.out or f"{Y2R}/eaai_v1/audit/numerical_audit{'_smoke' if A.smoke else ''}.csv"
import hashlib  # noqa: E402


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def build(kind, path):
    sd = torch.load(path if os.path.isabs(path) else f"{Y2R}/{path}", map_location="cpu")
    if kind in ("L", "N"):
        import models_loadlin_L as LL
        assert "lift.weight" in sd and (any(k.startswith("nl_") for k in sd) == (kind == "N")), kind
        m = LL.GNNLoadLin(d=256, **(dict(nonlin=True, nl_norm="none") if kind == "N" else {}))
    elif kind == "G":
        import models_ngo_L as NG
        assert any(k.startswith("phi_t") for k in sd)
        m = NG.GNNGreenNGO(d=256, r=64, d_t=128, a_hid=8, psi="spline", A_mode="mlp", out="direct")
    else:
        m = C.L.GNNForceL(d=256, global_mode="vnode")
    m.load_state_dict(sd); m.eval(); return m


def forward(m, s, Fz):
    """Direct forward for each row of Fz (C, Nn) -> (C, D) float64."""
    Fz = np.atleast_2d(Fz); items = []
    for fz in Fz:
        c = types.SimpleNamespace(**vars(s)); X = np.zeros((len(fz), 3)); X[:, 2] = fz; c.load_vec = torch.tensor(X); items.append(c)
    out = []
    for k in range(0, len(items), 64):
        with torch.no_grad():
            o = m.forward_all(C.collate(items[k:k + 64]))
        n, mt, mb = len(items[k:k + 64]), s.member_index.shape[1], s.beam_index.shape[1]
        out.append(C.flat(o["truss"].double().reshape(n, mt).numpy(), o["beam"].double().reshape(n, mb, 6).numpy()))
    return np.concatenate(out)


class Usage:
    def __init__(self, kind, m):
        self.kind, self.m, self.sup = kind, m, kind in ("U", "J"); self._H = {}

    def __call__(self, s, Fz, key=None):
        Fz = np.atleast_2d(Fz)
        if not self.sup: return forward(self.m, s, Fz)
        ld = C.loadable(s)
        assert np.abs(np.delete(Fz, ld, axis=1)).max(initial=0) == 0
        if key is None or key not in self._H:
            U = np.zeros((len(ld), s.pos.shape[0])); U[np.arange(len(ld)), ld] = -1.0; H = forward(self.m, s, U)
            if key is not None: self._H[key] = H
        else:
            H = self._H[key]
        return (-Fz[:, ld]) @ H

    def direct(self, s, Fz):
        return forward(self.m, s, Fz)


def rel(Pa, Pb):
    den = np.abs(Pb).max(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.abs(Pa - Pb).max(1) / den


def permuted(s, rs):
    n, nb, nt = s.pos.shape[0], s.beam_index.shape[1], s.member_index.shape[1]
    p = rs.permutation(n); inv = np.argsort(p); qb = rs.permutation(nb); qt = rs.permutation(nt)
    c = types.SimpleNamespace(**vars(s)); ti = lambda a: torch.as_tensor(a)
    c.pos = s.pos[ti(p)]; c.load_vec = s.load_vec[ti(p)]; c.bc_mask_dof = s.bc_mask_dof[ti(p)]
    c.beam_index = ti(inv)[s.beam_index[:, ti(qb)]]; c.member_index = ti(inv)[s.member_index[:, ti(qt)]]
    for k in ("beam_A", "beam_E", "beam_G", "beam_Iy", "beam_Iz", "beam_J"): setattr(c, k, getattr(s, k)[ti(qb)])
    for k in ("member_A", "member_E"): setattr(c, k, getattr(s, k)[ti(qt)])
    c.tN = s.tN[ti(qt)]; c.qb = s.qb[ti(qb)]
    for k in ("fm", "_dev", "_q", "_fm", "_uF"):
        if hasattr(c, k): delattr(c, k)
    Mt = nt
    back = np.concatenate([qt, Mt + (6 * qb[:, None] + np.arange(6)).reshape(-1)])   # new vector position -> old position
    return c, p, back


rows = []                                                  # (property, model, n, max, median, note)


def add(prop, model, vals, note=""):
    v = np.asarray(vals, float); fin = v[np.isfinite(v)]
    rows.append(dict(property=prop, model=model, n=len(v), n_nonfinite=int((~np.isfinite(v)).sum()),
                     max=float(fin.max()) if len(fin) else float("nan"), median=float(np.median(fin)) if len(fin) else float("nan"), note=note))
    print(f"{prop:22s} {model:2s} n {len(v):6d} nonfinite {rows[-1]['n_nonfinite']:4d} max {rows[-1]['max']:.3e} median {rows[-1]['median']:.3e} {note}", flush=True)


t0 = time.time()
models = [k for k in A.models.split(",") if k]
meta = dict(models={k: dict(path=getattr(A, k), sha256=sha(getattr(A, k) if os.path.isabs(getattr(A, k)) else f"{Y2R}/{getattr(A, k)}")) for k in models})
for kind in models:
    us = Usage(kind, build(kind, getattr(A, kind))); R = {k: [] for k in ("scale_0.25", "scale_4", "scale_0.3", "scale_3.7", "sign", "additivity", "zero", "single_1N", "single_1e5N", "permutation")}
    for si, ts in enumerate(C.TESTSETS):
        for gi, G, b, be, ld in C.iter_testset(ts, A.n):
            s = be; Fz = G["states"]["edit"]["Fz"]; sel = list(range(40, 50)) + [0, 9, 19, 20, 29, 39]; F = Fz[sel]; key = (ts, gi)
            P = us(s, F, key)
            for al in (0.25, 4.0, 0.3, 3.7): R[f"scale_{al:g}"] += rel(us(s, al * F, key), al * P).tolist()
            R["sign"] += rel(us(s, -F, key), -P).tolist()
            R["additivity"] += rel(us(s, F[:-1] + F[1:], key), P[:-1] + P[1:]).tolist()
            Z = us(s, np.zeros((1, F.shape[1])), key); R["zero"].append(float(np.abs(Z).max() / np.median(np.abs(P).max(1))) if np.isfinite(Z).all() else np.nan)
            js = ld[np.unique(np.round(np.linspace(0, len(ld) - 1, 5)).astype(int))]
            E = np.zeros((len(js), F.shape[1])); E[np.arange(len(js)), js] = -1.0; H1 = us.direct(s, E)
            for Pm, tag in ((1.0, "single_1N"), (1e5, "single_1e5N")): R[tag] += rel(us.direct(s, Pm * E), Pm * H1).tolist()
            c, p, back = permuted(s, np.random.default_rng([gi, si, 99]))
            Pp = us(c, F[:, p]); Pb = np.empty_like(Pp); Pb[:, back] = Pp
            R["permutation"] += rel(Pb, P).tolist()
    note = {"J": "epoch-4 checkpoint of the interrupted J-ft run (no finished J model exists)", "U": "superposition of F0 unit responses"}.get(kind, "")
    for k, v in R.items(): add(k, kind, v, note)
    print(kind, f"{time.time() - t0:.0f}s", flush=True)

# ---- exact FE: superposition of unit responses vs independent direct solve and vs stored labels
import scipy.sparse.linalg as spla  # noqa: E402
d_dir, d_lab, d_single = [], [], []
for ts in C.TESTSETS:
    for gi, G, b, be, ld in C.iter_testset(ts, A.fe_n):
        for st, s in (("edit", be), ("base", b)):
            H = C.fe_unit(s, ld); a, kinds = C.case_matrix(G, s, st, ld); Q = a @ H; Y = C.labels(G, s, st)
            d_lab += rel(Q[:50], Y[:50]).tolist(); d_single.append(float(rel(Q[50:], Y[50:])[0]))
            fr = C.BL.free_dofs(s); K = C.BL.assemble(s)[fr][:, fr].tocsc(); n = s.pos.shape[0]
            Fz = G["states"][st]["Fz"]; D = []
            for k in range(0, 50, 7):                    # 8 of the 50 cases per state, independent spsolve
                f = np.zeros((n, 6)); f[:, 2] = Fz[k]; u = np.zeros(6 * n); u[fr] = spla.spsolve(K, f.ravel()[fr])
                ef = C.L.element_forces(torch.tensor(u.reshape(-1, 6)), s)
                D.append(np.concatenate([ef["truss_N"].double().reshape(-1).numpy(), C.L.basic_from_local_torch(ef["beam_local"]).double().numpy().reshape(-1)]))
                d_dir.append(float(rel(Q[k:k + 1], np.array(D[-1:]))[0]))
add("fe_super_vs_direct64", "FE", d_dir, "8 cases/state, float64 both sides")
add("fe_super_vs_labels32", "FE", d_lab, "50 cases/state vs stored float32 pickles")
add("fe_super_vs_fe_single", "FE", d_single, "stored single pattern vs real_force_L.fe (float64)")

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
json.dump(dict(doc=__doc__, args=vars(A), meta=meta, code_sha256=sha(os.path.abspath(__file__)), rows=rows, seconds=time.time() - t0),
          open(OUT.replace(".csv", ".json"), "w"), indent=1)
print("written", OUT, f"{time.time() - t0:.0f}s")
