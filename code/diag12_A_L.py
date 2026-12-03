"""diag12 Part A3: far-field blocks of LOADLIN's H_theta vs exact FE H, and verification of the algebraic form.
  python code/diag12_A_L.py [--n 100] [--threads 4]
Per test structure (state edit, all 6 test sets, first --n graphs):
 * hop distances on the member graph; graph diameter; loadable-set diameter; share of (loadable node, member) pairs with
   distance > K (= 8) and > K/2 (= 4)
 * for LOADLIN seeds 0-2: explicit float64 operator (diag12_common_L.loadlin_explicit) vs GNNLoadLin.influence (float32),
   telescoping identity H - H_loc = sum_k X_k Y_k, max |H_loc| on pairs with distance > K (must be exactly 0)
 * far-field rectangular blocks, threshold tau in {K, K/2}: column node set = prefix or suffix (along the span axis =
   coordinate of largest extent) of the candidate nodes; rows = utilisation-weighted rows (w > 0, torsion excluded) of
   members whose hop distance to EVERY chosen node is > tau; the prefix/suffix maximising min(#cols, #rows) is used
   (ties -> more columns). Two column spaces:
     ldz   = downward unit loads at loadable deck nodes (the in-distribution load space; FE from feH_edit.pkl)
     alldof= unit loads at every free translational DOF (out of distribution for the model; FE computed here)
   numerical rank (sigma_i > tol sigma_1, tol 1e-6 and 1e-3) and effective rank (99 % / 99.9 % of block energy) of the FE
   block and of each LOADLIN seed's block; bound Kc = 256.
Output: pilot_L/diag12/A_rank.json
"""
import argparse, json, pickle, time, os
import numpy as np
import diag12_common_L as D

C = D.C
ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=100); ap.add_argument("--threads", type=int, default=4)
A = ap.parse_args(); C.set_threads(A.threads)
OUT = f"{C.Y2R}/pilot_L/diag12"; os.makedirs(OUT, exist_ok=True)
cache = pickle.load(open(f"{C.Y2R}/pilot_L/diag10/feH_edit.pkl", "rb"))
models = {k: D.load_model(v)[0] for k, v in D.MODELS.items() if k.startswith("LOADLIN")}
K = 8; CDIM = 32; BOUND = K * CDIM; TAUS = (K, K // 2)


def best_block(nodes_sorted, dist_nm, ncols_per_node, nrows_per_member, tau):
    """nodes_sorted: candidate nodes in span order; dist_nm (len, M). Returns (chosen node positions, far member mask)."""
    best = (-1, -1, None, None)
    for order in (np.arange(len(nodes_sorted)), np.arange(len(nodes_sorted))[::-1]):
        mind = np.full(dist_nm.shape[1], np.inf)
        for p, i in enumerate(order):
            mind = np.minimum(mind, dist_nm[i]); far = mind > tau
            nc = int(ncols_per_node[order[:p + 1]].sum()); nr = int(nrows_per_member[far].sum())
            sc = (min(nc, nr), nc)
            if sc > best[:2]: best = (sc[0], sc[1], order[:p + 1].copy(), far.copy())
    return best[2], best[3]


raw = {}; t0 = time.time()
for ts in C.TESTSETS:
    R = []
    for (gi, G, b, be, ld), ch in zip(C.iter_testset(ts, A.n), cache[ts]):
        assert ch["file"] == G["file"] and np.array_equal(ch["ld"], ld)
        s = be; n = s.pos.shape[0]; Mt, Mb = s.member_index.shape[1], s.beam_index.shape[1]
        Dm, mem = D.hops(s); rowm = D.rows_of_members(Mt, Mb); w = C.weights(s); keep = w > 0
        dld = D.node_member_dist(Dm, mem, ld)                                  # (n_ld, M)
        r = dict(file=G["file"], n=n, n_ld=len(ld), M=int(mem.shape[1]), diam=float(Dm.max()), diam_ld=float(Dm[np.ix_(ld, ld)].max()),
                 share_gtK=float((dld > K).mean()), share_gtK2=float((dld > K // 2).mean()))
        # FE energy share of far pairs (ldz, weighted)
        Hf = (ch["H"] * w)                                                     # (n_ld, D)
        dr = dld[:, rowm]
        r["fe_energy_share_gtK"] = float((Hf[:, keep] ** 2 * (dr[:, keep] > K)).sum() / (Hf[:, keep] ** 2).sum())
        r["fe_energy_share_gtK2"] = float((Hf[:, keep] ** 2 * (dr[:, keep] > K // 2)).sum() / (Hf[:, keep] ** 2).sum())
        # model operators
        Hm = {}; ver = {}
        for mk, m in models.items():
            E = D.loadlin_explicit(m, s, terms=True); Hi = D.influence_flat(m, s)
            far_all = np.repeat(D.node_member_dist(Dm, mem, np.arange(n)), 3, axis=0)[:, rowm].T > K   # (D, 3n)
            Ssum = sum(X @ Y for X, Y in E["terms"])
            ver[mk] = dict(explicit_vs_influence=float(np.abs(E["H"] - Hi).max() / np.abs(Hi).max()),
                           telescoping=float(np.abs(E["H"] - E["H_loc"] - Ssum).max() / np.abs(E["H"]).max()),
                           Hloc_far_max=float(np.abs(E["H_loc"][far_all]).max()) if far_all.any() else None,
                           term_rank_max=int(max(np.linalg.matrix_rank(X @ Y) for X, Y in E["terms"])),
                           full_rank_ldz=int(np.linalg.matrix_rank((E["H"][:, 3 * ld + 2] * w[:, None])[keep])))
            Hm[mk] = E["H"]                                                    # (D, 3n), +1 N columns
        r["verify"] = ver
        # columns: ldz
        span = int(np.argmax(np.ptp(s.pos.numpy(), 0))); xs = s.pos.numpy()[:, span]
        ftd = D.free_trans_dofs(s); ftn = np.unique(ftd // 6)
        Hall = None
        blocks = {}
        for tau in TAUS:
            # ldz
            o = np.argsort(xs[ld], kind="stable"); nodes = ld[o]
            nrow_mem = np.bincount(rowm[keep], minlength=mem.shape[1])
            sel, far = best_block(nodes, dld[o], np.ones(len(nodes), int), nrow_mem, tau)
            rsel = keep & far[rowm]; cols_pos = o[sel]                         # positions in ld
            bl = dict(n_cols=len(sel), n_rows=int(rsel.sum()))
            if bl["n_rows"] > 0:
                Bfe = (ch["H"][cols_pos][:, rsel] * w[rsel]).T
                bl["fe"] = D.rank_info(Bfe)
                bl["model"] = {mk: D.rank_info((-Hm[mk][:, 3 * ld[cols_pos] + 2] * w[:, None])[rsel]) for mk in Hm}
                bl["model_relerr"] = {mk: float(np.linalg.norm((-Hm[mk][:, 3 * ld[cols_pos] + 2] * w[:, None])[rsel] - Bfe) / np.linalg.norm(Bfe)) for mk in Hm}
            blocks[f"ldz_tau{tau}"] = bl
            # alldof
            o2 = np.argsort(xs[ftn], kind="stable"); nodes2 = ftn[o2]
            ncol_node = np.array([int(((ftd // 6) == a).sum()) for a in nodes2])
            sel2, far2 = best_block(nodes2, D.node_member_dist(Dm, mem, nodes2), ncol_node, nrow_mem, tau)
            rsel2 = keep & far2[rowm]; cdofs = ftd[np.isin(ftd // 6, nodes2[sel2])]
            bl = dict(n_cols=int(len(cdofs)), n_rows=int(rsel2.sum()))
            if bl["n_rows"] > 0:
                if Hall is None:
                    Hall = D.fe_cols(s, ftd)                                   # (n_ftd, D)
                ci = np.searchsorted(ftd, cdofs); mcol = 3 * (cdofs // 6) + cdofs % 6
                Bfe = (Hall[ci][:, rsel2] * w[rsel2]).T
                bl["fe"] = D.rank_info(Bfe)
                bl["model"] = {mk: D.rank_info((Hm[mk][:, mcol] * w[:, None])[rsel2]) for mk in Hm}
            blocks[f"alldof_tau{tau}"] = bl
        r["blocks"] = blocks
        R.append(r)
    raw[ts] = R; print(ts, len(R), f"{time.time() - t0:.0f}s", flush=True)


# ------------------------------------------------------------------ summaries (per family; homog/het pooled and separate)
def q(x, p):
    x = np.asarray([v for v in x if v is not None], float); return float(np.quantile(x, p)) if len(x) else None


def stats(x):
    x = [v for v in x if v is not None]
    return dict(n=len(x), min=q(x, 0), median=q(x, .5), P90=q(x, .9), max=q(x, 1)) if x else dict(n=0)


groups = [(t, [t]) for t in C.TESTSETS] + [("homog_all", C.TESTSETS[:3]), ("het_all", C.TESTSETS[3:])] + \
         [(f"fam_{f}", [f"homog_{f}", f"het_{f}"]) for f in C.FAMS]
summ = {}
for gname, sets in groups:
    rs = [r for t in sets for r in raw[t]]; o = dict(n_structures=len(rs))
    for k in ("n", "n_ld", "diam", "diam_ld", "share_gtK", "share_gtK2", "fe_energy_share_gtK", "fe_energy_share_gtK2"):
        o[k] = stats([r[k] for r in rs])
    o["diam_hist"] = {int(d): int(c) for d, c in zip(*np.unique([r["diam"] for r in rs], return_counts=True))}
    o["verify"] = {k: max(r["verify"][mk][k] for r in rs for mk in r["verify"] if r["verify"][mk][k] is not None)
                   for k in ("explicit_vs_influence", "telescoping", "Hloc_far_max", "term_rank_max")}
    o["model_full_rank_ldz_eq_nld"] = float(np.mean([r["verify"][mk]["full_rank_ldz"] == r["n_ld"] for r in rs for mk in r["verify"]]))
    for bk in [f"{sp}_tau{t}" for sp in ("ldz", "alldof") for t in TAUS]:
        B = [r["blocks"][bk] for r in rs]; Bn = [x for x in B if x["n_rows"] > 0 and x.get("fe")]
        ob = dict(n_with_block=len(Bn), n_cols=stats([x["n_cols"] for x in Bn]), n_rows=stats([x["n_rows"] for x in Bn]),
                  minside=stats([min(x["n_cols"], x["n_rows"]) for x in Bn]),
                  frac_minside_gt_bound=float(np.mean([min(x["n_cols"], x["n_rows"]) > BOUND for x in Bn])) if Bn else None)
        for f in ("rank_1e-06", "rank_0.001", "eff_0.99", "eff_0.999"):
            ob[f"fe_{f}"] = stats([x["fe"][f] for x in Bn])
            ob[f"model_{f}"] = stats([x["model"][mk][f] for x in Bn for mk in x["model"]])
            ob[f"frac_fe_{f}_gt_bound"] = float(np.mean([x["fe"][f] > BOUND for x in Bn])) if Bn else None
            ob[f"frac_model_{f}_gt_bound"] = float(np.mean([x["model"][mk][f] > BOUND for x in Bn for mk in x["model"]])) if Bn else None
        ob["frac_fe_full_rank_1e-06"] = float(np.mean([x["fe"]["rank_1e-06"] == x["fe"]["minside"] for x in Bn])) if Bn else None
        ob["frac_model_full_rank_1e-06"] = float(np.mean([x["model"][mk]["rank_1e-06"] == x["model"][mk]["minside"] for x in Bn for mk in x["model"]])) if Bn else None
        if bk.startswith("ldz"):
            ob["model_block_relerr"] = stats([v for x in Bn for v in x["model_relerr"].values()])
        o[bk] = ob
    summ[gname] = o

json.dump(dict(args=vars(A), doc=__doc__, K=K, c=CDIM, bound=BOUND, summary=summ, raw=raw), open(f"{OUT}/A_rank.json", "w"))
for g in [f"fam_{f}" for f in C.FAMS] + ["homog_all", "het_all"]:
    o = summ[g]; print(g, "diam", o["diam"], "share>K", o["share_gtK"]["median"], "verify", o["verify"])
    for bk in ("ldz_tau8", "ldz_tau4", "alldof_tau8", "alldof_tau4"):
        x = o[bk]; print(f"  {bk}: n {x['n_with_block']} minside {x['minside'].get('median')}/{x['minside'].get('max')} fe r6 {x['fe_rank_1e-06'].get('median')} eff99 {x['fe_eff_0.99'].get('median')}/{x['fe_eff_0.99'].get('max')} model r6 {x['model_rank_1e-06'].get('median')} eff99 {x['model_eff_0.99'].get('median')}")
print(f"done {time.time() - t0:.0f}s")
