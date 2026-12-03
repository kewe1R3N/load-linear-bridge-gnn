"""EAAI v1.1 load module (work package T, spec section 3.1). New file; loadcases_L.py is imported, not modified.

PUBLIC INTERFACE (numpy only; no torch import)
---------------------------------------------
Constants
  KINDS_R0      = loadcases_L.TRAIN_MIX = (("orig",.25),("full",.10),("patch",.25),("axles",.20),("deadlive",.20))
  KINDS_R1      = (("R0", 0.8), ("oneside_patch", 0.1), ("offset_patch", 0.1))   (R0 part keeps its own proportions)
  KINDS_R1_FLAT = effective proportions of R1 (orig .20, full .08, patch .20, axles .16, deadlive .16, oneside .10, offset .10)
  P_RANGE       = loadcases_L.P_RANGE (N): vierendeel/arch U(40,250) kN, girder U(30,200) kN
  FAMS          = ("vierendeel", "arch", "girder")
Deck / helpers
  deck(pos, bc_mask_dof) -> loadcases_L.Deck       (deck = lowest-z nodes, loadable = deck & free uz, sides L/R)
  deck_from_npz(path)    -> (Deck, stored load_vec (Nn,3) float64)
  p_ref(dk, load_vec)    -> generator P fitted from the stored load (as build_multiload_L)
  main_seed(gi, fam, het)-> [gi, family index, 0|1, 2027]   (the dev-test seed rule of build_multiload_L; het = 0 homog / 1 het)
  case_seed(gi, fam, het, which, salt=0) -> [gi, fam index, het, BASE[which] + salt]; BASE = main 2027, challenge 3031, unseen 3037
Training sampler
  sample_train(dk, rs, prange, sampler="R0") -> (fz (Nn,) float64 or None, meta dict with meta["kind"])
      R0: EXACTLY dk.draw_mix(rs, prange) (bit-identical outputs and RNG consumption; None = keep the stored load, kind "orig")
      R1: u = rs.random(); u < 0.8 -> dk.draw_mix(rs, prange); u < 0.9 -> oneside_patch; else offset_patch
  draw_oneside(dk, rs, prange, side=None), draw_offset(dk, rs, prange, mirror=None) -> (fz, meta)
Deterministic test-case generators (each returns (Fz (C, Nn) float64, records list of C dicts))
  main50(dk, P_ref, fam, seed)   20 sw_patch + 20 sw_axle2 + 10 random (rand_full, rand_patch x3, rand_axles x3, rand_deadlive x3);
                                 with seed = main_seed(...) this reproduces pilot_L/multiload/test_*.pkl Fz bit for bit.
  challenge20(dk, fam, seed)     10 ch_oneside (5 L, 5 R) + 10 ch_offset (5 plain, 5 mirrored)
  unseen30(dk, fam, seed)        10 unseen_iid + 10 unseen_sin + 10 unseen_alt (diag11 iid_pos / sin_pos / alt definitions,
                                 alt WITHOUT the two checkerboard-halves patterns, which are offset_patch forms; any remaining
                                 case that is still an offset form is relabelled unseen_alt_offsetlike)
  all_test_cases(dk, P_ref, fam, gi, het, salt=0) -> dict(main=..., challenge=..., unseen=...) with the standard seeds
Records: dict(kind, side, pos, length, mag, raw) JSON-serialisable; pos/length in m (x = pos[:,0]), mag in N.
  case_hash(Fz, records) -> sha256 hex over float64 bytes of Fz + canonical JSON of records.
  is_offset_form(dk, fz) -> True if the loaded set is: both sides loaded, each side a contiguous x-run of loadable nodes,
                            and the two runs disjoint in x.
Sign convention: Fz <= 0 (downward, N) on loadable deck nodes only; vector load = to_load_vec(Fz) (z column).
Self-check: python code/eaai_loads_L.py --selfcheck [--root /home/kewei/FEA] [--n 200] [--out eaai_v1/logs/loads_selfcheck.json]
"""
import argparse, glob, hashlib, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import loadcases_L as LC  # noqa: E402

FAMS = ("vierendeel", "arch", "girder")
P_RANGE = LC.P_RANGE
KINDS_R0 = LC.TRAIN_MIX
KINDS_R1 = (("R0", 0.8), ("oneside_patch", 0.1), ("offset_patch", 0.1))
KINDS_R1_FLAT = tuple((k, 0.8 * w) for k, w in KINDS_R0) + (("oneside_patch", 0.1), ("offset_patch", 0.1))
RAND_KINDS = ["full", "patch", "patch", "patch", "axles", "axles", "axles", "deadlive", "deadlive", "deadlive"]   # build_multiload_L
SEED_BASE = dict(main=2027, challenge=3031, unseen=3037)
ALT_NAMES = ("half_lo", "half_hi", "thirds_13", "thirds_2", "quarters_13", "quarters_24", "parity_even", "parity_odd",
             "chk_half_a", "chk_half_b", "chk_parity_a", "chk_parity_b")
ALT_OFFSET = ("chk_half_a", "chk_half_b")     # one side on one half, other side on the other half = offset_patch form
to_load_vec = LC.to_load_vec


def deck(pos, bc_mask_dof):
    return LC.Deck(pos, bc_mask_dof)


def deck_from_npz(path):
    z = np.load(path)
    return LC.Deck(z["pos"].astype(np.float64), z["bc_mask_dof"].astype(np.float64)), z["load_vec"].astype(np.float64)


def p_ref(dk, load_vec):
    return LC.check_original(dk, np.asarray(load_vec, dtype=np.float64))[0]


def main_seed(gi, fam, het):
    return [int(gi), FAMS.index(fam), int(het), 2027]


def case_seed(gi, fam, het, which, salt=0):
    return [int(gi), FAMS.index(fam), int(het), SEED_BASE[which] + int(salt)]


def _rng(seed):
    return seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)


def _f(x):
    if isinstance(x, (list, tuple)): return [_f(v) for v in x]
    if isinstance(x, (np.floating, float)): return float(x)
    if isinstance(x, (np.integer,)): return int(x)
    return x


def record(kind, side=None, pos=None, length=None, mag=None, raw=None):
    return dict(kind=kind, side=side, pos=_f(pos), length=_f(length), mag=_f(mag), raw={k: _f(v) for k, v in (raw or {}).items()})


def case_hash(Fz, records):
    h = hashlib.sha256(np.ascontiguousarray(np.asarray(Fz, dtype=np.float64)).tobytes())
    h.update(json.dumps(records, sort_keys=True, default=str).encode()); return h.hexdigest()


# ---------------------------------------------------------------------------------------------------------------------
# new training kinds
def _loaded_x(dk, fz, side):
    m = (fz < 0) & dk.loadable & (dk.side == side); return np.sort(np.unique(np.round(_x(dk)[m], 9)))


def _x(dk):
    if not hasattr(dk, "_xall"):
        x = np.zeros(dk.n)
        for ids, xl, *_ in dk.lines: x[ids] = xl
        dk._xall = x
    return dk._xall


def _patch_seg(dk, rs):
    """(xa, l) with the distribution of the existing patch: l ~ U(0.1, 1.0) span, xa ~ U(x_min, x_max - l)."""
    l = float(rs.uniform(0.1, 1.0)) * dk.span; xa = float(rs.uniform(dk.x0, dk.x1 - l)); return xa, l


def draw_oneside(dk, rs, prange, side=None):
    """Patch on ONE deck side only (factor 1), side L/R with p 1/2 unless given; xa, l, q as the existing patch."""
    for _ in range(100):
        q = float(rs.uniform(*prange)); xa, l = _patch_seg(dk, rs)
        sd = side if side is not None else ("L" if rs.random() < 0.5 else "R")
        fz = dk.patch(xa, l, q, sd, 1.0)
        if np.abs(fz).max() > 1e-6 * q:
            return fz, dict(kind="oneside_patch", q=q, xa=xa, l=l, sides=sd, asym=1.0)
    raise RuntimeError("oneside_patch: no non-zero load drawn")


def draw_offset(dk, rs, prange, mirror=None):
    """One side loaded on one segment, the other side on a NON-overlapping segment (disjoint also at node level).
    Segments: two independent draws of the existing patch (xa, l) distribution, rejected until the loaded node x-ranges
    of the two sides are disjoint (i.e. the patch distribution conditioned on non-overlap). Intensity q ~ U(P range) on
    both, R side times asym ~ U(0.7, 1.3) (as the existing 'both'-sides patch). mirror False: the lower-x segment is on
    side L; True: on side R; p 1/2 each unless given."""
    q = float(rs.uniform(*prange)); asym = float(rs.uniform(0.7, 1.3))
    mir = bool(rs.random() < 0.5) if mirror is None else bool(mirror)
    for _ in range(5000):
        s1, s2 = _patch_seg(dk, rs), _patch_seg(dk, rs)
        lo, hi = sorted([s1, s2])
        sl, sh = ("R", "L") if mir else ("L", "R")
        fz = dk.patch(lo[0], lo[1], q * (asym if sl == "R" else 1.0), sl, 1.0) + dk.patch(hi[0], hi[1], q * (asym if sh == "R" else 1.0), sh, 1.0)
        xl, xh = _loaded_x(dk, fz, sl), _loaded_x(dk, fz, sh)
        if len(xl) and len(xh) and xl.max() < xh.min() - 1e-9 * dk.span:
            return fz, dict(kind="offset_patch", q=q, asym=asym, mirror=mir, xa_lo=lo[0], l_lo=lo[1], side_lo=sl, xa_hi=hi[0], l_hi=hi[1], side_hi=sh)
    raise RuntimeError("offset_patch: no admissible draw")


def sample_train(dk, rs, prange, sampler="R0"):
    """One training load case. R0 = dk.draw_mix verbatim (bit-identical). Returns (fz or None, meta)."""
    if sampler == "R0":
        return dk.draw_mix(rs, prange)
    if sampler == "R1":
        u = rs.random()
        if u < 0.8: return dk.draw_mix(rs, prange)
        return draw_oneside(dk, rs, prange) if u < 0.9 else draw_offset(dk, rs, prange)
    raise ValueError(sampler)


# ---------------------------------------------------------------------------------------------------------------------
# deterministic test-case generators
def _rec_from_meta(kind, m):
    k = m["kind"]
    if k == "sw_patch": return record(kind, "both", m["xa"], m["l"], m["q"], m)
    if k == "sw_axle2": return record(kind, "both", m["xs"], m["s"], m["Q"], m)
    if k == "full": return record(kind, "both", None, None, m["P"], m)
    if k == "patch": return record(kind, m["sides"], m["xa"], m["l"], m["q"], m)
    if k == "axles": return record(kind, m["sides"], m["xs"], None, m["Qs"], m)
    if k == "deadlive": return record(kind, m["sides"], m["xa"], m["l"], m["P"], m)
    if k == "oneside_patch": return record(kind, m["sides"], m["xa"], m["l"], m["q"], m)
    if k == "offset_patch":
        return record(kind, f"{m['side_lo']}lo/{m['side_hi']}hi", [m["xa_lo"], m["xa_hi"]], [m["l_lo"], m["l_hi"]], m["q"], m)
    raise ValueError(k)


def main50(dk, P_ref, fam, seed):
    """Same rule (and, with seed = main_seed(gi, fam, het), same numbers) as build_multiload_L.cases."""
    rs = _rng(seed)
    out = dk.sweep_patch(P_ref, 0.2, 20) + dk.sweep_axles(P_ref, 20) + [dk.draw(k, rs, P_RANGE[fam]) for k in RAND_KINDS]
    kinds = [o[1]["kind"] if o[1]["kind"] not in RAND_KINDS else "rand_" + o[1]["kind"] for o in out]
    return np.array([o[0] for o in out]), [_rec_from_meta(k, o[1]) for k, o in zip(kinds, out)]


def challenge20(dk, fam, seed):
    rs = _rng(seed); Fz, R = [], []
    for i in range(10):
        fz, m = draw_oneside(dk, rs, P_RANGE[fam], side="L" if i % 2 == 0 else "R"); Fz.append(fz); R.append(_rec_from_meta("ch_oneside", m))
    for i in range(10):
        fz, m = draw_offset(dk, rs, P_RANGE[fam], mirror=bool(i % 2)); Fz.append(fz); R.append(_rec_from_meta("ch_offset", m))
    return np.array(Fz), R


class _Geo:
    """diag11_common_L.Geo restricted to what is needed (same xi, line, parity, side, pattern order); pattern names kept."""
    def __init__(self, dk):
        self.dk = dk; ld = np.flatnonzero(dk.loadable); self.ld = ld; n = len(ld)
        self.xi = (_x(dk)[ld] - dk.x0) / dk.span
        pos_in = {int(v): k for k, v in enumerate(ld)}
        self.line = np.full(n, -1); self.par = np.zeros(n, int); self.sideR = np.zeros(n, bool)
        for li, (ids, xl, lo, hi, sd) in enumerate(dk.lines):
            for st, nid in enumerate(ids):
                if int(nid) in pos_in:
                    k = pos_in[int(nid)]; self.line[k] = li; self.par[k] = st % 2; self.sideR[k] = sd == "R"
        assert (self.line >= 0).all(); self.nlines = len(dk.lines)
        xi = self.xi; seg3 = np.minimum((3 * xi).astype(int), 2); seg4 = np.minimum((4 * xi).astype(int), 3); half = xi >= 0.5
        pats = [~half, half, seg3 != 1, seg3 == 1, seg4 % 2 == 0, seg4 % 2 == 1, self.par == 0, self.par == 1,
                np.where(self.sideR, half, ~half), np.where(self.sideR, ~half, half),
                np.where(self.sideR, self.par == 1, self.par == 0), np.where(self.sideR, self.par == 0, self.par == 1)]
        keep = [i for i, p in enumerate(pats) if p.any()]
        self.pats_all = np.array([pats[i].astype(float) for i in keep]); self.names_all = [ALT_NAMES[i] for i in keep]
        k2 = [j for j, nm in enumerate(self.names_all) if nm not in ALT_OFFSET]
        self.pats = self.pats_all[k2]; self.names = [self.names_all[j] for j in k2]


def unseen30(dk, fam, seed):
    """10 iid non-negative fields, 10 positive sine shapes, 10 alternating patterns (diag11 definitions); every vector is
    scaled so that its largest nodal load equals q, q ~ U(P range) (the peak nodal load range of the existing patch)."""
    g = _Geo(dk); ld, nl = g.ld, len(g.ld); base = list(seed) if not isinstance(seed, (int, np.integer)) else [int(seed)]
    Fz, R = [], []

    def emit(kind, A, q, extra):
        for a, qq, ex in zip(A, q, extra):
            fz = np.zeros(dk.n); fz[ld] = -qq * a / a.max(); Fz.append(fz)
            k = kind
            if kind == "unseen_alt" and is_offset_form(dk, fz): k = "unseen_alt_offsetlike"
            R.append(record(k, ex.get("side", "both"), None, None, qq, ex))
    rs = np.random.default_rng(base + [0])                                   # iid_pos (diag11 sample_dist, n = 10)
    A = rs.uniform(0, 1, (10, nl)) + 1e-12; emit("unseen_iid", A, rs.uniform(*P_RANGE[fam], 10), [dict(form="iid_pos")] * 10)
    rs = np.random.default_rng(base + [1])                                   # sin_pos
    m = rs.integers(1, 4, 10); c = rs.uniform(0.7, 1.3, (10, g.nlines))[:, g.line]; A = c * (1.0 + np.sin(m[:, None] * np.pi * g.xi[None]))
    emit("unseen_sin", A, rs.uniform(*P_RANGE[fam], 10), [dict(form="sin_pos", m=int(mm)) for mm in m])
    rs = np.random.default_rng(base + [2])                                   # alt (offset-form patterns excluded)
    idx = rs.integers(0, len(g.pats), 10); A = g.pats[idx] * rs.uniform(0.75, 1.25, (10, nl))
    emit("unseen_alt", A, rs.uniform(*P_RANGE[fam], 10), [dict(form="alt", pattern=g.names[i]) for i in idx])
    return np.array(Fz), R


def all_test_cases(dk, P_ref, fam, gi, het, salt=0, main_rule="dev"):
    """main: seed main_seed (dev rule) if main_rule == 'dev', else case_seed(..., 'main', salt)."""
    sm = main_seed(gi, fam, het) if main_rule == "dev" else case_seed(gi, fam, het, "main", salt)
    return dict(main=main50(dk, P_ref, fam, sm), challenge=challenge20(dk, fam, case_seed(gi, fam, het, "challenge", salt)),
                unseen=unseen30(dk, fam, case_seed(gi, fam, het, "unseen", salt)))


def is_offset_form(dk, fz):
    x = _x(dk); runs = []
    for sd in ("L", "R"):
        on = dk.loadable & (dk.side == sd); ld = on & (fz < 0)
        if not ld.any(): return False
        lo, hi = x[ld].min(), x[ld].max()
        if (on & ~ld & (x >= lo - 1e-9) & (x <= hi + 1e-9)).any(): return False      # gap inside the run
        runs.append((lo, hi))
    (a0, a1), (b0, b1) = runs
    return bool(a1 < b0 - 1e-9 * dk.span or b1 < a0 - 1e-9 * dk.span)


def check_vec(dk, fz):
    """True iff fz <= 0 everywhere and zero off the loadable nodes and not all zero."""
    fz = np.asarray(fz); return bool(fz.max() <= 0 and np.abs(fz[~dk.loadable]).max(initial=0) == 0 and fz.min() < 0)


# ---------------------------------------------------------------------------------------------------------------------
def _selfcheck(root, n, out):
    import pickle, time
    Y2R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); t0 = time.time(); rep = {}
    # 1. R0 bit identity vs draw_mix (outputs, metas, RNG state afterwards), training files, the real_force_L stream keys
    nbad = ncase = 0
    for fi, fam in enumerate(FAMS):
        for f in sorted(glob.glob(f"{root}/sprint_x_{fam}_het/truss_train/*.npz"))[:n]:
            dk, _ = deck_from_npz(f); n_s = int("".join(ch for ch in os.path.basename(f) if ch.isdigit()) or 0)
            r1, r2 = np.random.default_rng([n_s, fi, 4243, 0]), np.random.default_rng([n_s, fi, 4243, 0])
            for _ in range(4):
                a, ma = sample_train(dk, r1, P_RANGE[fam], "R0"); b, mb = dk.draw_mix(r2, P_RANGE[fam]); ncase += 1
                same = (a is None and b is None) or (a is not None and b is not None and a.tobytes() == b.tobytes())
                nbad += int(not same or json.dumps(ma, default=str) != json.dumps(mb, default=str))
            nbad += int(r1.bit_generator.state != r2.bit_generator.state)
    rep["R0_vs_draw_mix"] = dict(cases=ncase, mismatches=nbad)
    # 2. load statistics: existing patch (all / one-sided subset / both-sides subset) vs oneside_patch / offset_patch; R1 kinds
    st = {k: dict(total=[], peak=[], nload=[]) for k in ("patch_all", "patch_onesided", "patch_both", "oneside_patch", "offset_patch")}
    kinds = {}; nviol = 0; nchk = 0
    for fi, fam in enumerate(FAMS):
        for j, f in enumerate(sorted(glob.glob(f"{root}/sprint_x_{fam}_het/truss_train/*.npz"))[:n]):
            dk, _ = deck_from_npz(f); rs = np.random.default_rng([j, fi, 99])
            for _ in range(10):
                for nm, (fz, m) in (("patch", dk.draw("patch", rs, P_RANGE[fam])), ("oneside_patch", draw_oneside(dk, rs, P_RANGE[fam])),
                                    ("offset_patch", draw_offset(dk, rs, P_RANGE[fam]))):
                    nchk += 1; nviol += int(not check_vec(dk, fz))
                    if nm == "offset_patch": nviol += int(not is_offset_form(dk, fz))
                    keys = ["patch_all", "patch_both" if m.get("sides") == "both" else "patch_onesided"] if nm == "patch" else [nm]
                    for k in keys:
                        st[k]["total"].append(-fz.sum() / 1e3); st[k]["peak"].append(-fz.min() / 1e3); st[k]["nload"].append(int((fz < 0).sum()))
            rs2 = np.random.default_rng([j, fi, 4243, 0])
            for _ in range(20):
                fz, m = sample_train(dk, rs2, P_RANGE[fam], "R1"); kinds[m["kind"]] = kinds.get(m["kind"], 0) + 1
                if fz is not None: nchk += 1; nviol += int(not check_vec(dk, fz))
    q = lambda v: dict(n=len(v), mean=float(np.mean(v)), p10=float(np.quantile(v, .1)), median=float(np.median(v)), p90=float(np.quantile(v, .9)))
    rep["load_stats_kN"] = {k: {s: q(v[s]) for s in v} for k, v in st.items()}
    tot = sum(kinds.values()); rep["R1_kind_fractions"] = {k: round(v / tot, 4) for k, v in sorted(kinds.items())}; rep["R1_draws"] = tot
    # 3. main50 reproduces the dev test pickles; challenge / unseen sanity; alt offset overlap
    nmis = ngr = 0; chk = dict(main=0, challenge=0, unseen=0); viol = dict(main=0, challenge=0, unseen=0); flagged = 0; excl_off = [0, 0]; uk = {}
    for het, hs in ((0, "homog"), (1, "het")):
        for fam in FAMS:
            D = pickle.load(open(f"{Y2R}/pilot_L/multiload/test_{hs}_{fam}.pkl", "rb"))
            for gi, G in enumerate(D["graphs"]):
                dk, lv = deck_from_npz(G["file"]); P = p_ref(dk, lv); ngr += 1
                tc = all_test_cases(dk, P, fam, gi, het)
                Fz, R = tc["main"]; nmis += int(not (Fz.tobytes() == G["states"]["base"]["Fz"].tobytes() == G["states"]["edit"]["Fz"].tobytes()
                                                     and [r["kind"] for r in R] == list(G["kinds"]) and P == G["P_ref"]))
                for k, (F_, R_) in tc.items():
                    for fz in F_: chk[k] += 1; viol[k] += int(not check_vec(dk, fz))
                for fz, r in zip(*tc["challenge"]):
                    viol["challenge"] += int(r["kind"] == "ch_offset" and not is_offset_form(dk, fz))
                for r in tc["unseen"][1]: uk[r["kind"]] = uk.get(r["kind"], 0) + 1; flagged += int(r["kind"] == "unseen_alt_offsetlike")
                g = _Geo(dk)
                for nm, p in zip(g.names_all, g.pats_all):
                    if nm in ALT_OFFSET:
                        fz = np.zeros(dk.n); fz[g.ld] = -p; excl_off[0] += 1; excl_off[1] += int(is_offset_form(dk, fz))
                assert case_hash(*tc["challenge"]) == case_hash(*challenge20(dk, fam, case_seed(gi, fam, het, "challenge")))
    rep["main50_vs_dev_pickles"] = dict(graphs=ngr, mismatches=nmis)
    rep["test_generators"] = dict(vectors_checked=chk, violations=viol, unseen_kinds=uk, alt_flagged_offsetlike=flagged,
                                  excluded_checkerboard_halves_patterns=excl_off[0], of_which_offset_form=excl_off[1])
    # 4. _Geo identical to diag11_common_L.Geo on the 600 dev graphs' alt patterns (first 20 per set)
    try:
        import diag11_common_L as D11, torch  # noqa: F401
        nd = 0; nG = 0
        for hs in ("homog", "het"):
            for fam in FAMS:
                D = pickle.load(open(f"{Y2R}/pilot_L/multiload/test_{hs}_{fam}.pkl", "rb"))
                for G in D["graphs"][:20]:
                    b = D11.C.load(G["file"]); ld = D11.C.loadable(b); g1 = D11.Geo(b, ld); dk, _ = deck_from_npz(G["file"]); g2 = _Geo(dk); nG += 1
                    nd += int(not (np.array_equal(g1.pats, g2.pats_all) and np.array_equal(g1.xi, g2.xi) and np.array_equal(g1.line, g2.line)))
        rep["geo_vs_diag11"] = dict(graphs=nG, mismatches=nd)
    except Exception as ex:                                                   # pragma: no cover
        rep["geo_vs_diag11"] = dict(error=repr(ex))
    rep["wall_s"] = time.time() - t0
    os.makedirs(os.path.dirname(out), exist_ok=True); json.dump(rep, open(out, "w"), indent=1); print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--selfcheck", action="store_true"); ap.add_argument("--root", default="/home/kewei/FEA")
    ap.add_argument("--n", type=int, default=200); ap.add_argument("--out", default="eaai_v1/logs/loads_selfcheck.json")
    A = ap.parse_args()
    if A.selfcheck: _selfcheck(A.root, A.n, A.out)
