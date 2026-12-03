"""Shared helpers for diag11 (operator error matrices of linear load->member-force surrogates). New file; nothing existing
is modified. Builds on diag10_common_L (which execs the real_force_L.py prefix, so load / util / collate / fe are the
evaluation's own functions) and on the exact FE unit-response cache pilot_L/diag10/feH_edit.pkl (state edit, 600 test
structures, H rows = loadable nodes, columns = member end forces, -1 N downward unit load).

Conventions (as diag10):
  * coefficient vectors a (n_ld,) on the loadable nodes; a_j > 0 means a DOWNWARD load of magnitude a_j (a = -Fz[ld]).
  * all norms in utilisation-weighted units w (diag10_common_L.weights, torsion weight 0).
  * every sampled load vector is normalised to unit Euclidean norm over the loadable nodes (scale-free).
Load distributions (sample_dist):
  mix                 loadcases_L.Deck.draw_mix (TRAIN_MIX: orig 0.25 / full 0.10 / patch 0.25 / axles 0.20 / deadlive 0.20),
                      P range of the family; 'orig' = the structure's stored load vector.
  full, patch, axles, deadlive   Deck.draw(kind) (training components).
  orig                the stored pattern (one vector; S = a a^T exactly).
  iid_pos             a_j ~ U(0, 1) i.i.d.
  rand_sign           a_j = s_j m_j, m_j ~ U(0, 1), s_j = +-1 with p 1/2.
  alt                 one of 12 alternating patterns, uniformly, times an i.i.d. node factor U(0.75, 1.25):
                      halves (xi < 1/2 | xi >= 1/2), thirds (segments 1+3 | 2), quarters (1+3 | 2+4), station parity
                      along each deck line (even | odd), and the two 'checkerboard' versions (halves and parity) where the
                      R-side lines take the complementary set. xi = (x - x_min) / span. Patterns that load no loadable
                      node are dropped.
  single              a = e_j, j uniform over loadable nodes (S = I / n_ld exactly).
  sin_pos[_m]         a_j = c_line (1 + sin(m pi xi_j)), m uniform in {1, 2, 3} (or fixed m), c_line ~ U(0.7, 1.3) per deck line.
  sin_sgn[_m]         a_j = c_line sin(m pi xi_j) (signed).
"""
import numpy as np
import diag10_common_L as C

LC = C.LC
SAMPLED = ("mix", "full", "patch", "axles", "deadlive", "iid_pos", "rand_sign", "alt", "sin_pos", "sin_sgn",
           "sin_pos_1", "sin_pos_2", "sin_pos_3", "sin_sgn_1", "sin_sgn_2", "sin_sgn_3")
EXACT = ("orig", "single")
B_DISTS = ("mix", "orig", "full", "patch", "axles", "deadlive", "iid_pos", "rand_sign", "alt", "single", "sin_pos", "sin_sgn",
           "sin_pos_1", "sin_pos_2", "sin_pos_3", "sin_sgn_1", "sin_sgn_2", "sin_sgn_3")
D_DISTS = ("iid_pos", "alt", "sin_pos")                 # downward-only B3 distributions used for the governing metric (D)
E_DISTS = ("iid_pos", "rand_sign", "alt", "single", "sin_pos", "sin_sgn")   # B3 distributions used in E


class Geo:
    """Per-structure deck geometry restricted to the loadable nodes."""
    def __init__(self, s, ld):
        self.dk = LC.Deck(s.pos.numpy(), s.bc_mask_dof.numpy()); self.ld = ld; n = len(ld)
        x = s.pos.numpy()[ld, 0].astype(np.float64); self.xi = (x - self.dk.x0) / self.dk.span
        pos_in = {int(v): k for k, v in enumerate(ld)}
        self.line = np.full(n, -1); self.par = np.zeros(n, int); self.sideR = np.zeros(n, bool)
        for li, (ids, xl, lo, hi, sd) in enumerate(self.dk.lines):
            for st, nid in enumerate(ids):
                if int(nid) in pos_in:
                    k = pos_in[int(nid)]; self.line[k] = li; self.par[k] = st % 2; self.sideR[k] = sd == "R"
        assert (self.line >= 0).all()
        self.nlines = len(self.dk.lines)
        xi = self.xi; seg3 = np.minimum((3 * xi).astype(int), 2); seg4 = np.minimum((4 * xi).astype(int), 3); half = xi >= 0.5
        pats = [~half, half, seg3 != 1, seg3 == 1, seg4 % 2 == 0, seg4 % 2 == 1, self.par == 0, self.par == 1,
                np.where(self.sideR, half, ~half), np.where(self.sideR, ~half, half),
                np.where(self.sideR, self.par == 1, self.par == 0), np.where(self.sideR, self.par == 0, self.par == 1)]
        self.pats = np.array([p.astype(float) for p in pats if p.any()])


def _norm(A):
    A = np.atleast_2d(np.asarray(A, dtype=np.float64)); nr = np.linalg.norm(A, axis=1, keepdims=True)
    assert (nr > 0).all(); return A / nr


def sample_dist(name, geo, rs, n, fam, a_orig):
    """(n, n_ld) unit-norm coefficient vectors (positive = downward)."""
    ld, nl = geo.ld, len(geo.ld); pr = LC.P_RANGE[fam]
    if name == "orig":
        return _norm(a_orig)
    if name in ("mix", "full", "patch", "axles", "deadlive"):
        out = []
        for _ in range(n):
            fz, meta = geo.dk.draw_mix(rs, pr) if name == "mix" else geo.dk.draw(name, rs, pr)
            a = a_orig if fz is None else -fz[ld]
            assert fz is None or np.abs(np.delete(fz, ld)).max(initial=0) == 0
            out.append(a)
        A = np.array(out); assert (A >= 0).all(); return _norm(A)
    if name == "iid_pos":
        return _norm(rs.uniform(0, 1, (n, nl)) + 1e-12)
    if name == "rand_sign":
        return _norm((rs.uniform(0, 1, (n, nl)) + 1e-12) * rs.choice([-1.0, 1.0], (n, nl)))
    if name == "alt":
        idx = rs.integers(0, len(geo.pats), n); return _norm(geo.pats[idx] * rs.uniform(0.75, 1.25, (n, nl)))
    if name == "single":
        A = np.zeros((n, nl)); A[np.arange(n), rs.integers(0, nl, n)] = 1.0; return A
    if name.startswith("sin_"):
        parts = name.split("_"); signed = parts[1] == "sgn"
        m = rs.integers(1, 4, n) if len(parts) == 2 else np.full(n, int(parts[2]))
        c = rs.uniform(0.7, 1.3, (n, geo.nlines))[:, geo.line]
        sh = np.sin(m[:, None] * np.pi * geo.xi[None])
        A = c * (sh if signed else 1.0 + sh)
        bad = np.linalg.norm(A, axis=1) < 1e-9                  # e.g. signed m with all nodes on sine zeros (not expected)
        A[bad] = 1.0
        return _norm(A)
    raise ValueError(name)


def S_of(name, geo, rs, n, fam, a_orig):
    """Second-moment matrix E[a a^T] (n_ld x n_ld) of the unit-normalised distribution; exact for orig / single."""
    if name == "single":
        return np.eye(len(geo.ld)) / len(geo.ld), 0
    A = sample_dist(name, geo, rs, n, fam, a_orig)
    return A.T @ A / len(A), len(A)


def util_w(s):
    """Vectorised util in the exact form of real_force_L.util (same S_y, S_z): returns f(Q) for Q (K, Mt + 6 Mb)
    -> (K, Mb + Mt) utilisations ordered [beams, trusses] as util."""
    w = C.weights(s); Mt = s.member_index.shape[1]
    def f(Q):
        Q = np.abs(np.atleast_2d(Q)) * w; tq = Q[:, :Mt]; bq = Q[:, Mt:].reshape(len(Q), -1, 6)
        ub = bq[:, :, 0] + np.maximum(bq[:, :, 2] + bq[:, :, 4], bq[:, :, 3] + bq[:, :, 5])
        return np.concatenate([ub, tq], 1)
    return f


def gn_batch(uP, uF):
    """Normalised governing error (eval_multiload_*): per row, max over u_F >= 0.5 max u_F of |uP - uF| / max u_F."""
    M = uF.max(1, keepdims=True); gov = uF >= 0.5 * M
    return np.where(gov, np.abs(uP - uF), -np.inf).max(1) / M[:, 0], gov


def gov_rows(gov, Mt, Mb):
    """Member-level governing mask (K, Mb + Mt) in util order -> row mask (K, Mt + 6 Mb) in q order."""
    gb, gt = gov[:, :Mb], gov[:, Mb:]
    return np.concatenate([gt, np.repeat(gb, 6, axis=1)], 1)
