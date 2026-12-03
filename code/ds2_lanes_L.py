"""ds2 point 6: how much of the HL-93 load energy the training-sampler load space covers, with and without the optional
'lines' kind of ds2_loads_L (sampler code itself unchanged). Per structure (homog sets; the load space depends only on geometry):
  HL-93 vectors = all live vectors of the generator (lane configurations x lane patterns, and lane + vehicle at every position),
  restricted to the loadable nodes, normalised. Sampler: N = 2000 draws of ds2_loads_L.sample_train(R1) (stored load for
  'orig'), p_lines = 0 (existing behaviour) or 0.15, normalised; C = mean f f^T.
  span_cov   = energy fraction of HL-93 vectors inside the linear span of the draws (rank tol 1e-8);
  pc_cov     = energy fraction inside the principal subspace holding 99.9 % of trace(C);
  excit      = h^T C h / lambda_max(C) (how strongly the sampler excites the HL-93 direction; 1 = as strongly as its top mode).
Medians over HL-93 vectors per structure. -> pilot_L/ds2/lanes.json ; usage: ds2_lanes_L.py
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import diag10_common_L as C
import loadcases_L as LC
import ds2_loads_L as DL
import ds2_hl93eval_L as HE
import ds2_check_L as DC


def metrics(Hv, Fs):
    Fs = Fs / np.linalg.norm(Fs, axis=1, keepdims=True); Hv = Hv / np.linalg.norm(Hv, axis=1, keepdims=True)
    U, s, _ = np.linalg.svd(Fs.T, full_matrices=False); r = int((s > 1e-8 * s[0]).sum()); Us = U[:, :r]
    Cm = Fs.T @ Fs / len(Fs); w, V = np.linalg.eigh(Cm); w, V = w[::-1], V[:, ::-1]; k = int(np.searchsorted(np.cumsum(w) / w.sum(), 0.999) + 1)
    span = ((Hv @ Us) ** 2).sum(1); pc = ((Hv @ V[:, :k]) ** 2).sum(1); ex = np.einsum("ij,jk,ik->i", Hv, Cm, Hv) / w[0]
    return dict(span_cov=float(np.median(span)), span_cov_min=float(span.min()), pc_cov=float(np.median(pc)), pc_cov_min=float(pc.min()),
                excit=float(np.median(ex)), excit_min=float(ex.min()), rank=r, n_ld=Fs.shape[1], pc_k=k)


def main():
    C.set_threads(1); out = {}
    for fam, st in (("girder", "zone_homog"), ("arch", "arch_homog"), ("vierendeel", "vier_homog")):
        rows = []
        for k, f in enumerate(DC.files(fam, st)[:100 if fam == "girder" else 30]):
            z = np.load(f); b = C.load(f); P = b.pos.numpy(); dk = LC.Deck(P, b.bc_mask_dof.numpy()); ld = np.flatnonzero(dk.loadable)
            _, p, top, lv = HE.live_of(z); N = len(P)
            Hv = np.concatenate([(lv["LANE"] + lv["PED"][None]).reshape(-1, N), (lv["LANE"][:, :1] + lv["VEH"].reshape(lv["VEH"].shape[0], -1, N)).reshape(-1, N)])[:, ld]
            Hv = Hv[np.abs(Hv).sum(1) > 0]; row = dict(k=k, n_lines=len(dk.lines))
            for pl in (0.0, 0.15):
                rs = np.random.default_rng([k, 6, 2027]); Fs = []
                while len(Fs) < 2000:
                    fz, m = DL.sample_train(dk, rs, z, "R1", p_lines=pl)
                    Fs.append((b.load_vec.numpy()[:, 2] if fz is None else fz)[ld])
                row[f"p{pl}"] = metrics(-Hv, -np.array(Fs))
            rows.append(row)
        out[fam] = rows
        for nl in sorted(set(r["n_lines"] for r in rows)):
            R = [r for r in rows if r["n_lines"] == nl]
            print(fam, "lines", nl, len(R), {pl: {m: round(float(np.median([r[pl][m] for r in R])), 4) for m in ("span_cov", "span_cov_min", "pc_cov", "pc_cov_min", "excit", "excit_min")} for pl in ("p0.0", "p0.15")}, flush=True)
    json.dump(out, open(f"{C.Y2R}/pilot_L/ds2/lanes.json", "w"), indent=1)


if __name__ == "__main__":
    main()
