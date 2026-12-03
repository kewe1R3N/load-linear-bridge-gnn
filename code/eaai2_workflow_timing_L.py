"""Workflow benchmark (new file; nothing existing is edited): moving-load placement on steel bridge frames, surrogate-assisted
versus finite-element-only, in time AND accuracy. Development data only (eaai_v2/data/dev, structures >= --start per family and
set; the first 100 were used for checkpoint selection). Sealed data are refused (eaai2_common_L.guard_v2 on every path).

Problem. For one structure (state 'edit', as in the dev evaluation) and a candidate set of C live-load placements, find for every
main member the placement that maximises its utilisation and the envelope value (true-moduli utilisation, f_y = 355 MPa, as in
ENDPOINTS_v2 s.2). Candidates: the project sweep definition of the primary envelope sw_both (loadcases_L.Deck.sweep_patch(P_ref,
0.2, npos) + sweep_axles(P_ref, npos), P_ref = the stored sweep magnitude). npos = C / 2; C = 40 reproduces the stored sw_both
loads exactly (checked), larger C = the same two sweeps with finer position steps. All candidates load only the loadable deck
nodes T (|T| = n_deck), so every candidate is a coefficient row W (C, n_deck) of downward nodal forces.

Workflows (everything a workflow needs is inside its timer; untimed: reading the npz / pickle, building W):
  A      FE only, optimised: assemble K (baselines_L.assemble, float64), SuperLU factorisation once, ONE solve with all C
         right-hand sides, vectorised member-force recovery (models_L.beam_local_forces / local_frames broadcast over the
         cases, no per-case Python loop), vectorised utilisation, envelope (max / argmax over candidates).
  A_loop the previous FE recovery (build_multiload_L.fe_multi / eaai2_fe_timing_L: models_L.element_forces per case in a
         Python loop) - kept only to quantify the speed-up; C <= --loop_max.
  B      FE influence coefficients: assemble, factorise once, solve n_deck unit right-hand sides, vectorised recovery -> exact
         influence matrix H (Mq, n_deck); every candidate by superposition (W @ H^T, one matrix product), utilisation, envelope.
  B_dev  B with the superposition / utilisation / envelope done by the surrogate's padded batched code on --device (float32;
         FE influence matrices from CPU float64, transferred). This is the fair baseline for a GPU surrogate run: the large-C work
         (candidate superposition and envelope) is identical for an exact and a learned influence matrix. On CPU it runs with
         --fe_threads threads.
  A_mp, B_mp  A / B with a multiprocessing pool over structures (--fe_procs workers, 1 thread each, fork; pool started before
         timing; dispatch + result pickling included).
  C_<lab>  surrogate only. L: structure stream once per structure, load stream on the n_deck unit loads (exact for L, which is
         load-linear) = cached operator H_L; structures batched (sorted by n_deck, at most --sur_budget unit-cases x nodes and
         --sur_chunk graphs per forward - on the CPU large batches are slower per structure, measured; case k loads the k-th deck node
         of every graph at once - graphs are disconnected and s_F is per graph, so this equals the single-structure operator,
         checked); candidates by padded batched matrix products on the model device, utilisation, envelope; envelope + argmax
         back to the host. U: unit responses by U's own superposition route (one collated copy per (structure, deck node),
         forward_all), then the same superposition / envelope code. Includes collate (host -> device), padding / index
         construction, W transfer.
         For L the load stream uses loads_fast (basis sums re-associated, equal to the model's loads up to float32 round-off,
         checked); Corig_L = the same workflow with the model's own loads().
  Cstd_L, Cmul_L  slow reference paths for L (C <= --std_max / --mul_max): Cstd = Predictor.forward route (one collated
         structure copy per candidate: the structure encoder runs C times - this is what eaai2_fe_timing_L timed); Cmul =
         forward_multi (encoder once, load stream on all C candidates).
  D_<lab>_k<k>  surrogate-screened FE: C_<lab> ranking (top k candidates per main member by predicted utilisation), the union
         of the selected candidates per structure is evaluated by FE (assemble, factorise, solve only those right-hand sides,
         vectorised recovery), envelope from the FE values of the selected candidates.
Accuracy (against the exact FE envelope over all C candidates; critical members = main members with U_env,FE >= 0.5 max):
  C:  per structure max over critical members |u_pred - u_FE| / max u_FE  (= env_gn of the endpoint, on this candidate set)
  D:  per structure max over critical members (u_FE,best - u_FE,selected) / max u_FE (loss of the true maximum); also the
      mean number of FE right-hand sides used.
Timing protocol: data and candidates are loaded / generated first, models loaded, pools started, every workflow run once as a
warm-up (excluded), then --reps timed repetitions per batch (gc.collect() before each; torch.cuda.synchronize() before start and
stop on CUDA). Timed set: the first --n_time structures of the pool (round-robin over family x set; cyclic re-use if the pool
is smaller, flagged), split into consecutive batches of S structures (S > n_time: one batch of S), so every S times the same
structures; warm-up on the first batch of each (workflow, C, S). Per-structure time = sum over batches of (best | median over
reps) / structures timed. Threads: surrogate --threads (torch.set_num_threads); in-process FE --fe_threads (torch threads during FE and OPENBLAS/MKL env at start; SuperLU is
sequential); FE pool workers 1 thread each. The FE side is always CPU float64; the network is float32 on --device.

  CUDA_VISIBLE_DEVICES="" python code/eaai2_workflow_timing_L.py --device cpu --threads 4 --n_struct 5 --cands 40,200,1000,5000 \
      --S 1,16,30 --n_time 30 --topk 1,3,10 --labels L,U --seeds 0,1,2 --start 100 --trial --out eaai_v2/results/workflow_timing/trial_cpu
Outputs: <out>/workflow_timing.json, <out>/workflow_timing.md.
"""
import argparse, gc, json, os, platform, pickle, resource, sys, time, types

HERE = os.path.dirname(os.path.abspath(__file__)); Y2R = os.path.dirname(HERE); sys.path.insert(0, HERE)
FAMS = ("arch", "girder", "vierendeel"); SETS = ("homog", "het")


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cpu"); ap.add_argument("--threads", type=int, default=4, help="surrogate torch threads")
    ap.add_argument("--fe_threads", type=int, default=1, help="in-process FE threads"); ap.add_argument("--fe_procs", type=int, default=None,
                    help="FE pool workers (default --threads; 0 = no pool)")
    ap.add_argument("--n_struct", type=int, default=5, help="structures per family and set (pool = 6 x n_struct)")
    ap.add_argument("--start", type=int, default=100); ap.add_argument("--cands", default="40,200,1000,5000")
    ap.add_argument("--S", default="1,16,128,1024", help="structures processed together")
    ap.add_argument("--n_time", type=int, default=128, help="timed structure set: the first n_time of the pool (cyclic), split into batches of S")
    ap.add_argument("--topk", default="1,3,10"); ap.add_argument("--labels", default="L,U"); ap.add_argument("--seeds", default="0")
    ap.add_argument("--workflows", default="A,A_loop,B,B_dev,A_mp,B_mp,C,Corig,Cstd,Cmul,D")
    ap.add_argument("--reps", type=int, default=3); ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--loop_max", type=int, default=1000); ap.add_argument("--std_max", type=int, default=200); ap.add_argument("--mul_max", type=int, default=1000)
    ap.add_argument("--slow_S_max", type=int, default=16, help="A_loop / Cstd / Cmul only for S <= this")
    ap.add_argument("--sur_chunk", type=int, default=1024, help="max graphs per surrogate forward")
    ap.add_argument("--sur_budget", type=int, default=None, help="max (unit cases x nodes) per surrogate forward (default cpu 10000, cuda 200000)")
    ap.add_argument("--u_chunk", type=int, default=None, help="collated unit copies per forward (U; default cpu 32, cuda 4096)")
    ap.add_argument("--c_chunk", type=int, default=1000, help="candidates per superposition block"); ap.add_argument("--case_chunk", type=int, default=256)
    ap.add_argument("--selection", default="eaai_v2/results/posttrain_dev_batch1/selection.json"); ap.add_argument("--edit_w", default="sqrt2")
    ap.add_argument("--checks", type=int, default=3, help="structures used by the correctness checks (0 = skip)")
    ap.add_argument("--trial", action="store_true", help="label every number as a trial under concurrent load")
    ap.add_argument("--out", required=True)
    return ap


if __name__ == "__main__":
    ARGS = build_parser().parse_args()
    os.environ["OMP_NUM_THREADS"] = str(ARGS.threads); os.environ["MKL_NUM_THREADS"] = str(ARGS.threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(ARGS.fe_threads)          # numpy / scipy BLAS (FE side)
    if ARGS.device == "cpu": os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np  # noqa: E402

C = torch = L = BL = spla = None       # set in main (eaai2_evalcore_L.init)
STRUCTS = []                            # pool of structures (module global: shared with forked FE workers)
FY = None


# ============================================================================================== FE (CPU, float64)
def fe_factor(s):
    fr = BL.free_dofs(s); K = BL.assemble(s)[fr][:, fr].tocsc(); return fr, spla.splu(K)


def recover(s, Uf, fr):
    """Vectorised member forces. Uf (n_free, P) free-DOF displacements -> q (P, Mq) = [truss N (Mt) | beam basic (Mb x 6)]."""
    n = s.pos.shape[0]; P = Uf.shape[1]
    U = np.zeros((P, 6 * n)); U[:, fr] = Uf.T; U = torch.from_numpy(U).view(P, n, 6)
    pos = s.pos.double(); out = []
    mi = s.member_index.long()
    if mi.shape[1] > 0:
        d = pos[mi[1]] - pos[mi[0]]; Lt = d.norm(dim=-1); ex = d / Lt.unsqueeze(-1)
        out.append((s.member_E * s.member_A).double() / Lt * torch.einsum("pmk,mk->pm", U[:, mi[1], :3] - U[:, mi[0], :3], ex))
    bi = s.beam_index.long()
    if bi.shape[1] > 0:
        vecxz = getattr(s, "beam_vecxz", None)
        vecxz = L.default_vecxz(pos[bi[1]] - pos[bi[0]]) if vecxz is None else vecxz.double()
        R, Lb = L.local_frames(pos, bi, vecxz)
        rot = lambda x: torch.einsum("mij,pmj->pmi", R, x)
        dl = torch.cat([rot(U[:, bi[0], :3]), rot(U[:, bi[0], 3:]), rot(U[:, bi[1], :3]), rot(U[:, bi[1], 3:])], -1)
        g = lambda k: getattr(s, k).double()
        fl = L.beam_local_forces(dl, Lb, g("beam_E"), g("beam_G"), g("beam_A"), g("beam_Iy"), g("beam_Iz"), g("beam_J"))
        out.append(fl[..., [6, 9, 4, 10, 5, 11]].reshape(P, -1))
    return torch.cat(out, 1).numpy()


def util_w(s):
    """Utilisation weights (numpy) of real_force2_L.util --util true."""
    g = lambda k: getattr(s, k).double().numpy()
    return dict(t=1 / (FY * g("member_A")), a=1 / (FY * g("beam_A")), y=1 / (FY * g("beam_Wy")), z=1 / (FY * g("beam_Wz")),
                main=s.main.double().numpy(), Mt=s.member_index.shape[1], Mb=s.beam_index.shape[1])


def util_np(w, q):
    """q (P, Mq) -> utilisation (P, Mb + Mt) in util order [beams, trusses], non-main members set to 0."""
    Mt, Mb = w["Mt"], w["Mb"]; qb = np.abs(q[:, Mt:]).reshape(len(q), Mb, 6)
    ub = qb[..., 0] * w["a"] + np.maximum(qb[..., 2] * w["y"] + qb[..., 4] * w["z"], qb[..., 3] * w["y"] + qb[..., 5] * w["z"])
    return np.concatenate([ub, np.abs(q[:, :Mt]) * w["t"]], 1) * w["main"]


def rhs_rows(s, fr, T):
    r = np.searchsorted(fr, 6 * T + 2); assert np.array_equal(fr[r], 6 * T + 2); return r


def fe_A(s, T, W):
    """W (P, n_deck) downward magnitudes -> envelope (Mu,), argmax (Mu,)."""
    fr, lu = fe_factor(s); r = rhs_rows(s, fr, T)
    F = np.zeros((len(fr), len(W))); F[r] = -np.asarray(W, np.float64).T
    u = util_np(util_w(s), recover(s, lu.solve(F), fr))
    return u.max(0), u.argmax(0)


def fe_B(s, T, W):
    fr, lu = fe_factor(s); r = rhs_rows(s, fr, T)
    F = np.zeros((len(fr), len(T))); F[r, np.arange(len(T))] = -1.0
    H = recover(s, lu.solve(F), fr)                                     # (n_deck, Mq): response to -1 N at deck node k
    u = util_np(util_w(s), np.asarray(W, np.float64) @ H)
    return u.max(0), u.argmax(0)


def fe_A_loop(s, T, W):
    """Previous recovery: per-case models_L.element_forces loop (as build_multiload_L.fe_multi, float64)."""
    fr, lu = fe_factor(s); r = rhs_rows(s, fr, T); n = s.pos.shape[0]
    F = np.zeros((len(fr), len(W))); F[r] = -np.asarray(W, np.float64).T
    Uf = lu.solve(F); U = np.zeros((len(W), 6 * n)); U[:, fr] = Uf.T; q = []
    for u in U:
        ef = L.element_forces(torch.tensor(u.reshape(-1, 6)), s)
        q.append(np.r_[ef["truss_N"].double().reshape(-1).numpy(), L.basic_from_local_torch(ef["beam_local"]).double().numpy().reshape(-1)])
    u = util_np(util_w(s), np.array(q)); return u.max(0), u.argmax(0)


FE_FN = dict(A=fe_A, B=fe_B, A_loop=fe_A_loop)


def _worker_init():
    torch.set_num_threads(1)


def _worker(job):
    wf, i, Cn = job; st = STRUCTS[i]; return FE_FN[wf](st["s"], st["T"], st["W"][Cn])


# ============================================================================================== surrogate (float32, device)
def loads_fast(self, S, F):
    """models_loadlin_L.GNNLoadLin.loads (linear model, nonlin=False) with the basis sums re-associated: sum_r a_r (W_r h) ->
    (sum_r a_r W_r) h, i.e. one c x c matrix per edge / node and round (structure-only), applied to all cases with bmm. Same
    operations otherwise (lift, mean aggregation, virtual node, readout, s_F scaling); equal up to float32 round-off (checked
    against self.loads and the standard forward). R c^2 -> c^2 multiply-adds per node and case for each basis."""
    import models_loadlin_L as LL
    assert not self.nonlin
    C_ = F.shape[0]; batch, G = S["batch"], S["G"]
    fmag = F.norm(dim=-1)
    sF = fmag.new_zeros(C_, G).scatter_reduce(1, batch.expand(C_, -1), fmag, reduce="amax", include_self=True).clamp(min=1e-9)
    h = torch.einsum("nab,Cnb->Cna", S["lift"], F / sF[:, batch].unsqueeze(-1))
    src, dst, n = S["src"], S["dst"], S["n"]
    hT = h.permute(1, 2, 0).contiguous()                                  # (n, c, C)
    for k in range(self.K):
        Ae = torch.einsum("er,rab->eab", S["ae"][k], self.edge_mix[k].W)  # (E, c, c)
        m_ = LL._scatter_mean(torch.bmm(Ae, hT[src]), dst, n, 0)
        s_ = torch.bmm(torch.einsum("nr,rab->nab", S["bs"][k], self.self_mix[k].W), hT)
        gG = LL._scatter_mean(torch.bmm(torch.einsum("nr,rab->nab", S["cg"][k], self.gather[k].W), hT), batch, G, 0)
        gout = torch.bmm(torch.einsum("nr,rab->nab", S["ds"][k], self.scatter[k].W), gG[batch])
        hT = hT + m_ + s_ + gout
    h = hT.permute(2, 0, 1)
    M, Mt = S["M"], S["Mt"]
    hm = torch.cat([h[:, src[:M]], h[:, dst[:M]]], -1)
    qt = torch.einsum("moc,Cmc->Cmo", S["Rt"], hm[:, :Mt]).squeeze(-1)
    qb = torch.einsum("moc,Cmc->Cmo", S["Rb"], hm[:, Mt:])
    gm = S["gm"]; Lr = S["Lref"]
    sb = sF[:, gm[Mt:]].unsqueeze(-1)
    return {"truss": qt * sF[:, gm[:Mt]], "beam": qb * torch.cat([sb, sb * Lr[gm[Mt:]].view(1, -1, 1).expand(C_, -1, 5)], -1)}


class Sur:
    """Unit-response operator of a model for a batch of structures + padded superposition / envelope / top-k."""

    def __init__(self, label, model, dev, A, fast=True):
        self.label, self.m, self.dev, self.A, self.fast = label, model, dev, A, fast
        self.kind = "FE" if label == "FE" else ("L" if label.startswith("L") else "U")

    def layout(self, idx):
        """Host-side index / weight construction for a chunk of structures (inside the timer)."""
        ss = [STRUCTS[i] for i in idx]; G = len(ss)
        Mt = [x["s"].member_index.shape[1] for x in ss]; Mb = [x["s"].beam_index.shape[1] for x in ss]; nT = [len(x["T"]) for x in ss]
        Mtx, Mbx, nTx = max(Mt), max(Mb), max(nT)
        gt = np.repeat(np.arange(G), Mt); lt = np.concatenate([np.arange(k) for k in Mt])
        gb = np.repeat(np.arange(G), Mb); lb = np.concatenate([np.arange(k) for k in Mb])
        wt = np.zeros((G, Mtx), np.float32); wa = np.zeros((G, Mbx), np.float32); wy = np.zeros_like(wa); wz = np.zeros_like(wa)
        mk = np.zeros((G, Mbx + Mtx), np.float32)
        for g, x in enumerate(ss):
            w = util_w(x["s"]); wt[g, :Mt[g]] = w["t"]; wa[g, :Mb[g]] = w["a"]; wy[g, :Mb[g]] = w["y"]; wz[g, :Mb[g]] = w["z"]
            mk[g, :Mb[g]] = w["main"][:Mb[g]]; mk[g, Mbx:Mbx + Mt[g]] = w["main"][Mb[g]:]
        D = lambda a: torch.from_numpy(a).to(self.dev)
        return dict(G=G, Mt=Mt, Mb=Mb, nT=nT, Mtx=Mtx, Mbx=Mbx, nTx=nTx, gt=gt, lt=lt, gb=gb, lb=lb,
                    wt=D(wt), wa=D(wa), wy=D(wy), wz=D(wz), mk=D(mk))

    def operator(self, idx, lay, prof=None):
        """Padded unit responses Ht (G, nTx, Mtx), Hb (G, nTx, Mbx * 6) on the device (response to -1 N at deck node k)."""
        ss = [STRUCTS[i] for i in idx]; G, nTx = lay["G"], lay["nTx"]
        if self.kind == "FE":                                                   # exact FE influence coefficients (CPU float64)
            Mt, Mb = lay["Mt"], lay["Mb"]; ot = torch.zeros(nTx, sum(Mt), dtype=torch.float64); ob = torch.zeros(nTx, sum(Mb), 6, dtype=torch.float64)
            o_t = np.cumsum([0] + Mt); o_b = np.cumsum([0] + Mb)
            for g, x in enumerate(ss):
                fr, lu = fe_factor(x["s"]); r = rhs_rows(x["s"], fr, x["T"]); F = np.zeros((len(fr), len(x["T"]))); F[r, np.arange(len(x["T"]))] = -1.0
                H = torch.from_numpy(recover(x["s"], lu.solve(F), fr)); k = len(x["T"])
                ot[:k, o_t[g]:o_t[g + 1]] = H[:, :Mt[g]]; ob[:k, o_b[g]:o_b[g + 1]] = H[:, Mt[g]:].reshape(k, Mb[g], 6)
            ot, ob = ot.float().to(self.dev), ob.float().to(self.dev)
        elif self.kind == "L":
            items = []
            for x in ss:
                c = types.SimpleNamespace(**vars(x["s"])); c.load_vec = x["zero_load"]; items.append(c)
            if prof is not None: sync = (lambda: torch.cuda.synchronize()) if str(self.dev).startswith("cuda") else (lambda: None); sync(); t0 = time.perf_counter()
            B = C.collate(items)
            if prof is not None: sync(); t1 = time.perf_counter(); prof["L_collate"] = prof.get("L_collate", 0) + t1 - t0
            S = self.m.structure(B)
            if prof is not None: sync(); t2 = time.perf_counter(); prof["L_structure_stream"] = prof.get("L_structure_stream", 0) + t2 - t1
            off = np.cumsum([0] + [x["s"].pos.shape[0] for x in ss])[:-1]
            ci = np.concatenate([np.arange(len(x["T"])) for x in ss]); ni = np.concatenate([o + x["T"] for o, x in zip(off, ss)])
            F = torch.zeros(nTx, B.pos.shape[0], 3, device=self.dev); F[torch.from_numpy(ci).to(self.dev), torch.from_numpy(ni).to(self.dev), 2] = -1.0
            o = loads_fast(self.m, S, F) if self.fast else self.m.loads(S, F); ot, ob = o["truss"], o["beam"]   # (nTx, sum Mt), (nTx, sum Mb, 6)
            if prof is not None: sync(); prof["L_load_stream_unit_cases"] = prof.get("L_load_stream_unit_cases", 0) + time.perf_counter() - t2
        else:
            ots, obs = [], []
            jobs = [(g, k) for g, x in enumerate(ss) for k in range(len(x["T"]))]
            for a in range(0, len(jobs), self.A.u_chunk):
                items = []
                for g, k in jobs[a:a + self.A.u_chunk]:
                    x = ss[g]; c = types.SimpleNamespace(**vars(x["s"])); X = torch.zeros(x["s"].pos.shape[0], 3, dtype=torch.float64)
                    X[x["T"][k], 2] = -1.0; c.load_vec = X; items.append(c)
                o = self.m.forward_all(C.collate(items)); ots.append(o["truss"]); obs.append(o["beam"])
            ot, ob = torch.cat(ots), torch.cat(obs)                                 # concatenated over (g, k) copies
            # reorder copies -> (nTx, sum Mt) layout with zeros for padding cases
            Mt, Mb = lay["Mt"], lay["Mb"]; t2 = torch.zeros(nTx, sum(Mt), device=self.dev); b2 = torch.zeros(nTx, sum(Mb), 6, device=self.dev)
            ot0 = np.cumsum([0] + Mt); ob0 = np.cumsum([0] + Mb); D = lambda a: torch.from_numpy(a).to(self.dev)
            rt = np.concatenate([np.full(Mt[g], k) for g, k in jobs]); ct = np.concatenate([ot0[g] + np.arange(Mt[g]) for g, k in jobs])
            rb = np.concatenate([np.full(Mb[g], k) for g, k in jobs]); cb = np.concatenate([ob0[g] + np.arange(Mb[g]) for g, k in jobs])
            t2[D(rt), D(ct)] = ot; b2[D(rb), D(cb)] = ob
            ot, ob = t2, b2
        Ht = torch.zeros(G, lay["Mtx"], nTx, device=self.dev); Hb = torch.zeros(G, lay["Mbx"], 6, nTx, device=self.dev)
        Ht[torch.from_numpy(lay["gt"]).to(self.dev), torch.from_numpy(lay["lt"]).to(self.dev)] = ot.T
        Hb[torch.from_numpy(lay["gb"]).to(self.dev), torch.from_numpy(lay["lb"]).to(self.dev)] = ob.permute(1, 2, 0)
        return Ht.transpose(1, 2), Hb.reshape(G, -1, nTx).transpose(1, 2)        # (G, nTx, Mtx), (G, nTx, Mbx * 6)

    def wpad(self, idx, Cn, lay):
        Wp = np.zeros((lay["G"], Cn, lay["nTx"]), np.float32)
        for g, i in enumerate(idx): W = STRUCTS[i]["W"][Cn]; Wp[g, :, :W.shape[1]] = W
        return torch.from_numpy(Wp).to(self.dev)

    def util(self, lay, Wc, Ht, Hb):
        """Wc (G, c, nTx) -> utilisation (G, c, Mbx + Mtx), main-masked."""
        G, c = Wc.shape[:2]; qt = torch.bmm(Wc, Ht).abs(); qb = torch.bmm(Wc, Hb).view(G, c, lay["Mbx"], 6).abs()
        a, y, z = lay["wa"][:, None], lay["wy"][:, None], lay["wz"][:, None]
        ub = qb[..., 0] * a + torch.maximum(qb[..., 2] * y + qb[..., 4] * z, qb[..., 3] * y + qb[..., 5] * z)
        return torch.cat([ub, qt * lay["wt"][:, None]], -1) * lay["mk"][:, None]

    def run(self, idx, Cn, k=0, prof=None):
        """Chunked over structures and candidates. Returns per structure (env (Mu,), arg (Mu,), top (k, Mu) or None) on host.
        prof (dict or None): accumulate phase times (layout / operator / superposition+envelope incl. transfers), with syncs."""
        out = [None] * len(idx); sync = (lambda: torch.cuda.synchronize()) if str(self.dev).startswith("cuda") else (lambda: None)
        tick = lambda: (sync(), time.perf_counter())[1]
        for pos_ch in self.chunks(idx):
            ch = [idx[p] for p in pos_ch]; t0 = tick() if prof is not None else 0; lay = self.layout(ch)
            if prof is not None: t1 = tick(); prof["layout"] = prof.get("layout", 0) + t1 - t0
            with torch.no_grad():
                Ht, Hb = self.operator(ch, lay, prof)
                if prof is not None: t2 = tick(); prof["operator"] = prof.get("operator", 0) + t2 - t1
                Wp = self.wpad(ch, Cn, lay)
                env = arg = tv = ti = None
                for c0 in range(0, Cn, self.A.c_chunk):
                    u = self.util(lay, Wp[:, c0:c0 + self.A.c_chunk], Ht, Hb)
                    e, j = u.max(1); j = j + c0
                    if env is None: env, arg = e, j
                    else: upd = e > env; env = torch.where(upd, e, env); arg = torch.where(upd, j, arg)
                    if k:
                        kk = min(k, u.shape[1]); v, i = torch.topk(u, kk, dim=1); i = i + c0
                        if tv is not None: v, i = torch.cat([tv, v], 1), torch.cat([ti, i], 1)
                        kk = min(k, v.shape[1]); v2, p = torch.topk(v, kk, dim=1); tv, ti = v2, torch.gather(i, 1, p)
            env, arg = env.cpu().numpy(), arg.cpu().numpy(); ti = ti.cpu().numpy() if k else None
            if prof is not None: prof["superpose_envelope"] = prof.get("superpose_envelope", 0) + tick() - t2
            for g in range(lay["G"]):
                Mb, Mt, Mbx = lay["Mb"][g], lay["Mt"][g], lay["Mbx"]; sel = np.r_[np.arange(Mb), Mbx + np.arange(Mt)]
                out[pos_ch[g]] = (env[g, sel].astype(np.float64), arg[g, sel], ti[g][:, sel] if k else None)
        return out

    def chunks(self, idx):
        """Positions in idx grouped for one forward: sorted by n_deck (less case padding: every graph of a chunk gets
        max n_deck unit cases), greedy up to --sur_budget (cases x nodes) and --sur_chunk graphs. Host-side, inside the timer."""
        order = sorted(range(len(idx)), key=lambda p: (STRUCTS[idx[p]]["n_deck"], STRUCTS[idx[p]]["n_nodes"]))
        out, cur, nT, nn = [], [], 0, 0
        for p in order:
            x = STRUCTS[idx[p]]; t2, n2 = max(nT, x["n_deck"]), nn + x["n_nodes"]
            if cur and (len(cur) >= self.A.sur_chunk or t2 * n2 > self.A.sur_budget):
                out.append(cur); cur, nT, nn = [], 0, 0; t2, n2 = x["n_deck"], x["n_nodes"]
            cur.append(p); nT, nn = t2, n2
        if cur: out.append(cur)
        return out

    # ---------------- slow reference paths (L only), one structure at a time
    def c_std(self, i, Cn):
        x = STRUCTS[i]; W = x["W"][Cn]; n = x["s"].pos.shape[0]; qs = []
        for a in range(0, Cn, self.A.case_chunk):
            items = []
            for w in W[a:a + self.A.case_chunk]:
                c = types.SimpleNamespace(**vars(x["s"])); X = torch.zeros(n, 3, dtype=torch.float64); X[x["T"], 2] = -torch.from_numpy(w.astype(np.float64))
                c.load_vec = X; items.append(c)
            with torch.no_grad():
                o = self.m.forward_all(C.collate(items))
            m = len(items); qs.append(torch.cat([o["truss"].reshape(m, -1), o["beam"].reshape(m, -1)], 1).double().cpu().numpy())
        u = util_np(util_w(x["s"]), np.concatenate(qs)); return u.max(0), u.argmax(0)

    def c_mul(self, i, Cn):
        x = STRUCTS[i]; W = x["W"][Cn]; n = x["s"].pos.shape[0]; qs = []
        it = types.SimpleNamespace(**vars(x["s"])); it.load_vec = x["zero_load"]
        with torch.no_grad():
            B = C.collate([it]); S = self.m.structure(B); Tt = torch.from_numpy(x["T"]).to(self.dev)
            for a in range(0, Cn, self.A.case_chunk):
                w = torch.from_numpy(W[a:a + self.A.case_chunk]).to(self.dev); F = torch.zeros(len(w), n, 3, device=self.dev); F[:, Tt, 2] = -w
                o = self.m.loads(S, F); m = len(w)
                qs.append(torch.cat([o["truss"].reshape(m, -1), o["beam"].reshape(m, -1)], 1).double().cpu().numpy())
        u = util_np(util_w(x["s"]), np.concatenate(qs)); return u.max(0), u.argmax(0)


def d_select(top, Mu_main):
    """Union of the top-k candidates over main members."""
    return np.unique(top[:, Mu_main])


# ============================================================================================== data
def load_structures(A):
    import loadcases_L as LC, eaai2_common_L as EC
    groups = []
    for hs in SETS:
        for fam in FAMS:
            path = C.guard(os.path.join(EC.V2_DEV, f"test_{hs}_{fam}.pkl")); D = pickle.load(open(path, "rb"))
            Gs = D["graphs"][A.start:A.start + A.n_struct]; del D
            assert len(Gs) == A.n_struct, (path, len(Gs)); assert A.start >= 100, "structures < 100 were used for checkpoint selection"
            rows = []
            for gi, G in enumerate(Gs):
                st = G["states"]["edit"]; kinds = np.array(list(st.get("kinds", G["kinds"]))); params = list(st.get("params", G["params"]))
                sw = np.flatnonzero((kinds == "sw_patch") | (kinds == "sw_axle2")); assert len(sw) == 40
                P_ref = float(params[int(np.flatnonzero(kinds == "sw_axle2")[0])]["Q"])
                b = C.load_npz(C.resolve_file(G["file"], None)); s = C.edited(b, G["e"], A.edit_w)
                dk = LC.Deck(b.pos.numpy(), s.bc_mask_dof.numpy()); T = np.flatnonzero(dk.loadable)
                Wd, gen_s = {}, {}
                for Cn in A.cands:
                    t0 = time.perf_counter(); npos = Cn // 2
                    Fz = np.array([o[0] for o in dk.sweep_patch(P_ref, 0.2, npos) + dk.sweep_axles(P_ref, npos)])
                    assert np.abs(np.delete(Fz, T, axis=1)).max(initial=0) == 0 and Fz.max() <= 0
                    if Cn == 40: assert np.array_equal(Fz, np.asarray(st["Fz"])[sw]), "C = 40 must reproduce the stored sw_both loads"
                    Wd[Cn] = (-Fz[:, T]).astype(np.float32); gen_s[Cn] = time.perf_counter() - t0
                if 40 in A.cands:
                    ref40 = (np.asarray(st["tN"], np.float64)[sw], np.asarray(st["qb"], np.float64)[sw])
                else:
                    ref40 = None
                rows.append(dict(fam=fam, set=hs, gidx=A.start + gi, file=G["file"], s=s, T=T, W=Wd, gen_s=gen_s, ref40=ref40,
                                 zero_load=torch.zeros(b.pos.shape[0], 3, dtype=torch.float64),
                                 n_nodes=int(b.pos.shape[0]), n_deck=int(len(T)), Mt=int(s.member_index.shape[1]), Mb=int(s.beam_index.shape[1]),
                                 n_free=int(len(BL.free_dofs(s))), n_main=int(s.main.sum())))
            groups.append(rows); del Gs
            print(f"loaded {hs} {fam}: {len(rows)}", flush=True)
    return [g[i] for i in range(A.n_struct) for g in groups]           # round-robin over family x set


def load_models(A):
    import eaai2_posttrain_L as PT
    sel = json.load(open(os.path.join(Y2R, A.selection))); out = {}
    for lab in A.labels:
        for sd in A.seeds:
            r = [x for x in sel if x["label"] == lab and int(x["seed"]) == sd]; assert len(r) == 1, (lab, sd)
            r = r[0]; assert r["util"] == "true" and C.sha256_file(r["selected"]["ckpt"]) == r["selected"]["sha256"], r["run"]
            assert r["model"] in ("L", "U") and not r["ablation"], "only L-type (operator) and U-type (unit superposition) models"
            m = PT.build(r).to(A.device).eval(); out[(lab, sd)] = (m, r["model"], r["selected"])
    return out


# ============================================================================================== checks
def rel(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64); return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-300))


def checks(A, models):
    res = {}; n = min(A.checks, len(STRUCTS)); idx = list(range(n)); Cs = sorted(A.cands)
    torch.set_num_threads(A.fe_threads)
    ab, al, lab40 = [], [], []
    for i in idx:
        x = STRUCTS[i]
        for Cn in Cs[:2]:
            eA, jA = fe_A(x["s"], x["T"], x["W"][Cn]); eB, jB = fe_B(x["s"], x["T"], x["W"][Cn]); eL, _ = fe_A_loop(x["s"], x["T"], x["W"][Cn])
            ab.append(rel(eB, eA)); al.append(rel(eL, eA))
        if x["ref40"] is not None:                                              # vectorised FE forces vs stored float32 labels
            fr, lu = fe_factor(x["s"]); r = rhs_rows(x["s"], fr, x["T"]); F = np.zeros((len(fr), 40)); F[r] = -x["W"][40].astype(np.float64).T
            q = recover(x["s"], lu.solve(F), fr); qs = np.concatenate([x["ref40"][0], x["ref40"][1].reshape(40, -1)], 1); lab40.append(rel(q, qs))
    fd = Sur("FE", None, A.device, A); bd = fd.run(idx, Cs[0])
    res["FE_Bdev_f32_vs_A_env"] = max(rel(o[0], fe_A(STRUCTS[i]["s"], STRUCTS[i]["T"], STRUCTS[i]["W"][Cs[0]])[0]) for i, o in zip(idx, bd))
    res["FE_A_vs_B_env"] = max(ab); res["FE_A_vs_loop_env"] = max(al); res["FE_A_forces_vs_stored_f32_labels_C40"] = max(lab40) if lab40 else None
    torch.set_num_threads(A.threads)
    for (lab, sd), (m, kind, _) in models.items():
        S = Sur(lab, m, A.device, A); c40 = Cs[0]; d = {}
        bud = A.sur_budget; A.sur_budget = 10 ** 9; batched = S.run(idx, c40, k=c40); A.sur_budget = bud     # all check structures in one forward
        single = [S.run([i], c40, k=c40)[0] for i in idx]
        d["batched_vs_single_structure_env"] = max(rel(b[0], s_[0]) for b, s_ in zip(batched, single))
        # operator superposition (per candidate forces) vs the standard forward of the same candidates
        devs, devm = [], []
        for i in idx:
            x = STRUCTS[i]; W = x["W"][c40]; n_ = x["s"].pos.shape[0]; Fz = np.zeros((c40, n_)); Fz[:, x["T"]] = -W.astype(np.float64)
            P = C.Predictor(kind, None, model=m, device=A.device)
            if kind == "L": tP, bP = P.forward(x["s"], Fz)
            else: tP, bP = P.predict(x["s"], Fz, x["T"])
            q_std = np.concatenate([tP.numpy(), bP.numpy().reshape(c40, -1)], 1)
            lay = S.layout([i])
            with torch.no_grad():
                Ht, Hb = S.operator([i], lay)
                Wt = torch.from_numpy(W).to(A.device)
                q_op = torch.cat([Wt @ Ht[0], Wt @ Hb[0]], 1).cpu().double().numpy()
            Mt, Mb = x["Mt"], x["Mb"]; q_op = np.concatenate([q_op[:, :Mt], q_op[:, lay["Mtx"]:lay["Mtx"] + 6 * Mb]], 1)
            devs.append(rel(q_op, q_std))
            if kind == "L":
                eM, _ = S.c_mul(i, c40); eS, _ = S.c_std(i, c40); devm.append(max(rel(eM, eS), rel(single[idx.index(i)][0], eS)))
        d["operator_vs_standard_forward_forces"] = max(devs)
        if kind == "L":
            So = Sur(lab, m, A.device, A, fast=False); fo = []
            for i in idx:
                lay = So.layout([i])
                with torch.no_grad(): a1, b1 = So.operator([i], lay); a2, b2 = S.operator([i], lay)
                fo.append(max(rel(a2.cpu().numpy(), a1.cpu().numpy()), rel(b2.cpu().numpy(), b1.cpu().numpy())))
            d["fast_loads_vs_model_loads_operator"] = max(fo)
        if devm: d["forward_multi_and_operator_env_vs_standard_env"] = max(devm)
        # D with k = C equals A
        torch.set_num_threads(A.fe_threads); dd = []
        for i, (env, arg, top) in zip(idx, single):
            x = STRUCTS[i]; selc = d_select(top, np.flatnonzero(util_w(x["s"])["main"] > 0))
            eD, _ = fe_A(x["s"], x["T"], x["W"][c40][selc]); eA, _ = fe_A(x["s"], x["T"], x["W"][c40])
            dd.append(rel(eD, eA)); assert len(selc) == c40
        torch.set_num_threads(A.threads)
        d["D_kC_vs_A_env"] = max(dd); res[f"{lab}_s{sd}"] = d
    return res


# ============================================================================================== accuracy (untimed)
def accuracy(A, models, exact):
    out = {}; idx = list(range(len(STRUCTS))); kmax = max(A.topk)
    torch.set_num_threads(A.threads)
    for (lab, sd), (m, kind, _) in models.items():
        S = Sur(lab, m, A.device, A)
        for Cn in A.cands:
            res = S.run(idx, Cn, k=kmax); rows = []
            torch.set_num_threads(A.fe_threads)
            for i, (env, arg, top) in zip(idx, res):
                x = STRUCTS[i]; eF, aF = exact[(i, Cn)]; Mm = eF.max(); crit = eF >= 0.5 * Mm
                r = dict(i=i, set=x["set"], fam=x["fam"], c_err=float(np.abs(env - eF)[crit].max() / Mm),
                         c_argmax_same=float(np.mean(arg[crit] == aF[crit])))
                mainm = np.flatnonzero(util_w(x["s"])["main"] > 0)
                for k in A.topk:
                    selc = d_select(top[:min(k, Cn)], mainm); eS, _ = fe_A(x["s"], x["T"], x["W"][Cn][selc])
                    r[f"d_loss_k{k}"] = float(((eF - eS)[crit]).max() / Mm); r[f"d_nsel_k{k}"] = int(len(selc))
                rows.append(r)
            torch.set_num_threads(A.threads)
            sm = lambda key, sub=None: [r[key] for r in rows if sub is None or r["set"] == sub]
            agg = {}
            for sub in (None, "homog", "het"):
                g = sub or "all"; ce = sm("c_err", sub)
                a = dict(n=len(ce), C_err_median=float(np.median(ce)), C_err_P90=float(np.quantile(ce, .9)), C_err_max=float(np.max(ce)),
                         C_argmax_same_mean=float(np.mean(sm("c_argmax_same", sub))))
                for k in A.topk:
                    dl = np.array(sm(f"d_loss_k{k}", sub))
                    a[f"D_k{k}"] = dict(loss_median=float(np.median(dl)), loss_P90=float(np.quantile(dl, .9)), loss_max=float(dl.max()),
                                        share_gt_1pct=float(np.mean(dl > 0.01)), share_gt_5pct=float(np.mean(dl > 0.05)),
                                        n_fe_rhs_mean=float(np.mean(sm(f"d_nsel_k{k}", sub))))
                agg[g] = a
            out[f"{lab}_s{sd}_C{Cn}"] = dict(label=lab, seed=sd, C=Cn, summary=agg, rows=rows)
            print(f"accuracy {lab} s{sd} C={Cn}: C_err P90 {agg['all']['C_err_P90']:.4f}; " +
                  "; ".join(f"D k{k} loss P90 {agg['all'][f'D_k{k}']['loss_P90']:.4f} (rhs {agg['all'][f'D_k{k}']['n_fe_rhs_mean']:.1f})" for k in A.topk), flush=True)
    return out


# ============================================================================================== timing
def main(A):
    global C, torch, L, BL, spla, FY, STRUCTS
    A.cands = [int(x) for x in A.cands.split(",")]; A.S = [int(x) for x in A.S.split(",")]; A.topk = [int(x) for x in A.topk.split(",")]
    A.labels = A.labels.split(",") if A.labels else []; A.seeds = [int(x) for x in A.seeds.split(",")]; A.workflows = A.workflows.split(",")
    A.fe_procs = A.threads if A.fe_procs is None else A.fe_procs
    if A.u_chunk is None: A.u_chunk = 4096 if A.device.startswith("cuda") else 32
    if A.sur_budget is None: A.sur_budget = 200000 if A.device.startswith("cuda") else 10000
    assert all(c % 2 == 0 for c in A.cands)
    os.chdir(Y2R); os.makedirs(A.out, exist_ok=True)
    import scipy, scipy.sparse.linalg as _spla
    import eaai2_evalcore_L as _C
    _C.init("true", A.device, A.threads); C = _C; torch, L, BL, FY = C.torch, C.L, C.BL, float(C.FY); spla = _spla
    torch.set_num_threads(A.threads)
    cuda = A.device.startswith("cuda")
    sync = (lambda: torch.cuda.synchronize()) if cuda else (lambda: None)
    load0 = os.getloadavg(); t_wall = time.time()

    # ---------------- data (untimed), then FE pool (fork, before any model / CUDA work)
    t0 = time.time(); STRUCTS = load_structures(A); t_load = time.time() - t0; N = len(STRUCTS)
    print(f"{N} structures, candidates generated ({t_load:.0f}s)", flush=True)
    pool = None
    if A.fe_procs > 0 and any(w in A.workflows for w in ("A_mp", "B_mp")):
        import multiprocessing as mp
        pool = mp.get_context("fork").Pool(A.fe_procs, initializer=_worker_init)
        pool.map(_worker, [("A", i % N, A.cands[0]) for i in range(2 * A.fe_procs)])     # warm-up
    models = load_models(A) if A.labels else {}
    print("models", list(models), flush=True)

    res = dict(args=vars(A), trial_under_load=bool(A.trial))
    # ---------------- correctness checks
    if A.checks:
        t0 = time.time(); res["checks"] = checks(A, models); print("checks", json.dumps(res["checks"], indent=1), f"({time.time() - t0:.0f}s)", flush=True)

    # ---------------- exact FE envelopes (workflow A, untimed pass) -> accuracy reference
    torch.set_num_threads(A.fe_threads); exact = {}
    for i in range(N):
        for Cn in A.cands: exact[(i, Cn)] = fe_A(STRUCTS[i]["s"], STRUCTS[i]["T"], STRUCTS[i]["W"][Cn])
    torch.set_num_threads(A.threads)
    res["accuracy"] = accuracy(A, models, exact) if models else {}

    # ---------------- timing
    def batches(Sn):
        Nt = max(A.n_time, Sn); ids = [i % N for i in range(Nt)]
        return [ids[a:a + Sn] for a in range(0, Nt - Sn + 1, Sn)], Nt > N

    first = {}
    for (lab, sd), v in models.items(): first.setdefault(lab, v)                 # timing: first seed of each label
    surs = {lab: Sur(lab, v[0], A.device, A) for lab, v in first.items()}
    fe_dev = Sur("FE", None, A.device, A)
    surs_orig = {lab: Sur(lab, v[0], A.device, A, fast=False) for lab, v in first.items()}

    def jobs_for(Cn, Sn):
        J = []
        for wf in ("A", "B", "A_loop"):
            if wf not in A.workflows: continue
            if wf == "A_loop" and (Cn > A.loop_max or Sn > A.slow_S_max): continue
            J.append((wf, "fe", lambda b, wf=wf: [FE_FN[wf](STRUCTS[i]["s"], STRUCTS[i]["T"], STRUCTS[i]["W"][Cn]) for i in b]))
        for wf in ("A_mp", "B_mp"):
            if wf in A.workflows and pool is not None:
                J.append((wf, "pool", lambda b, wf=wf: pool.map(_worker, [(wf[0], i, Cn) for i in b], chunksize=max(1, len(b) // (4 * A.fe_procs)))))
        if "B_dev" in A.workflows:                                              # B with the superposition / envelope on the device
            J.append(("B_dev", "fedev", lambda b: fe_dev.run(b, Cn)))
        for lab, S in surs.items():
            if "C" in A.workflows: J.append((f"C_{lab}", "sur", lambda b, S=S: S.run(b, Cn)))
            if lab.startswith("L") and S.kind == "L":
                if "Cstd" in A.workflows and Cn <= A.std_max and Sn <= A.slow_S_max: J.append((f"Cstd_{lab}", "sur", lambda b, S=S: [S.c_std(i, Cn) for i in b]))
                if "Corig" in A.workflows: J.append((f"Corig_{lab}", "sur", lambda b, S=surs_orig[lab]: S.run(b, Cn)))
                if "Cmul" in A.workflows and Cn <= A.mul_max and Sn <= A.slow_S_max: J.append((f"Cmul_{lab}", "sur", lambda b, S=S: [S.c_mul(i, Cn) for i in b]))
            if "D" in A.workflows:
                for k in A.topk:
                    def dfun(b, S=S, k=k):
                        r = S.run(b, Cn, k=k); torch.set_num_threads(A.fe_threads)
                        out = [fe_A(STRUCTS[i]["s"], STRUCTS[i]["T"], STRUCTS[i]["W"][Cn][d_select(top, STRUCTS[i]["mainidx"])]) for i, (e, a, top) in zip(b, r)]
                        torch.set_num_threads(A.threads); return out
                    J.append((f"D_{lab}_k{k}", "sur", dfun))
        return J

    for x in STRUCTS: x["mainidx"] = np.flatnonzero(util_w(x["s"])["main"] > 0)
    T = {}
    for Sn in A.S:
        bl, reuse = batches(Sn)
        for Cn in A.cands:
            for wf, typ, fn in jobs_for(Cn, Sn):
                torch.set_num_threads(A.fe_threads if typ in ("fe", "fedev") else A.threads)
                best, med, allr = [], [], []
                for bi_, b in enumerate(bl):
                    if bi_ == 0:
                        for _ in range(A.warmup): fn(b); sync()
                    ts = []
                    for _ in range(A.reps):
                        gc.collect(); sync(); t0 = time.perf_counter(); fn(b); sync(); ts.append(time.perf_counter() - t0)
                    best.append(min(ts)); med.append(float(np.median(ts))); allr.append(ts)
                ns = sum(len(b) for b in bl)
                T[f"{wf}|C{Cn}|S{Sn}"] = dict(workflow=wf, C=Cn, S=Sn, n_batches=len(bl), structures_reused=reuse, n_timed=ns,
                                              mean_n_deck=float(np.mean([STRUCTS[i]["n_deck"] for b in bl for i in b])),
                                              mean_n_nodes=float(np.mean([STRUCTS[i]["n_nodes"] for b in bl for i in b])),
                                              per_struct_best_ms=1e3 * sum(best) / ns, per_struct_median_ms=1e3 * sum(med) / ns, reps_s=allr,
                                              threads=(A.fe_threads if typ in ("fe", "fedev") else (1 if typ == "pool" else A.threads)),
                                              procs=(A.fe_procs if typ == "pool" else 1))
                print(f"S={Sn:5d} C={Cn:5d} {wf:12s} best {T[f'{wf}|C{Cn}|S{Sn}']['per_struct_best_ms']:9.2f} ms/structure  "
                      f"median {T[f'{wf}|C{Cn}|S{Sn}']['per_struct_median_ms']:9.2f}", flush=True)
            torch.set_num_threads(A.threads)
    if pool is not None: pool.close(); pool.join()
    res["timing"] = T
    # ---------------- phase breakdown of the surrogate-only workflow (separate pass with syncs between phases; ms per structure)
    PB = {}
    for lab, S in surs.items():
        for Sn in A.S:
            bl, _ = batches(Sn); ns = sum(len(b) for b in bl)
            for Cn in (min(A.cands), max(A.cands)):
                runs = []
                for _ in range(A.reps):
                    pr = {}
                    for b in bl: S.run(b, Cn, prof=pr)
                    runs.append(pr)
                PB[f"C_{lab}|C{Cn}|S{Sn}"] = {k: 1e3 * float(np.median([r[k] for r in runs])) / ns for k in runs[0]}
    res["phase_breakdown_ms"] = PB

    # ---------------- environment and data description
    cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), platform.processor())
    res["env"] = dict(host=platform.node(), cpu=cpu, logical_cpus=os.cpu_count(), python=platform.python_version(), numpy=np.__version__,
                      scipy=scipy.__version__, torch=torch.__version__, torch_threads=A.threads, fe_threads=A.fe_threads, fe_procs=A.fe_procs,
                      env_threads={k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "CUDA_VISIBLE_DEVICES")},
                      device=A.device, gpu=torch.cuda.get_device_name(0) if cuda else None, cuda=torch.version.cuda,
                      loadavg_start=load0, loadavg_end=os.getloadavg(), peak_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6,
                      wall_s=time.time() - t_wall, data_load_s=t_load)
    res["models"] = {f"{k[0]}_s{k[1]}": v[2] for k, v in models.items()}
    res["structures"] = [{k: x[k] for k in ("fam", "set", "gidx", "file", "n_nodes", "n_deck", "Mt", "Mb", "n_free", "n_main")} | dict(gen_s=x["gen_s"]) for x in STRUCTS]
    res["code_sha256"] = C.sha256_file(__file__); res["definitions"] = __doc__
    json.dump(res, open(os.path.join(A.out, "workflow_timing.json"), "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    report(res, A)


def report(res, A):
    T = res["timing"]; E = res["env"]; L_ = []
    ban = ("**TRIAL UNDER CONCURRENT LOAD (GPU training queue and other analysis jobs running) - timings are contaminated, NOT results.**"
           if res["trial_under_load"] else "Clean run (check the load averages below).")
    L_ += [f"# Workflow timing: moving-load placement, surrogate vs FE ({A.device}, {A.threads} surrogate threads)\n", ban + "\n",
           f"Structures: {len(res['structures'])} dev structures ({A.n_struct} per family x set, indices {A.start}..{A.start + A.n_struct - 1}), state edit. "
           f"Per-structure time in ms, best / median of {A.reps} reps (after {A.warmup} warm-up). FE: CPU float64, in-process {A.fe_threads} thread(s); "
           f"_mp: pool of {A.fe_procs} single-thread workers. Surrogate: float32 on {A.device}, {A.threads} threads. "
           f"Load average at start / end: {E['loadavg_start']} / {E['loadavg_end']}.\n"]
    wfs = list(dict.fromkeys(v["workflow"] for v in T.values())); Ss = sorted({v["S"] for v in T.values()}); Cs = sorted({v["C"] for v in T.values()})
    for Sn in Ss:
        v0 = next(v for v in T.values() if v["S"] == Sn)
        L_ += [f"\n## S = {Sn}" + (" (structures re-used cyclically)" if v0["structures_reused"] else "") +
               f"\n\n{v0['n_batches']} batch(es), {v0['n_timed']} structures timed (mean nodes {v0['mean_n_nodes']:.1f}, mean deck nodes {v0['mean_n_deck']:.1f}).\n",
               "| workflow | " + " | ".join(f"C={c}" for c in Cs) + " |", "|---|" + "---|" * len(Cs)]
        for wf in wfs:
            cells = [(f"{T[k]['per_struct_best_ms']:.2f} / {T[k]['per_struct_median_ms']:.2f}" if (k := f"{wf}|C{c}|S{Sn}") in T else "–") for c in Cs]
            if any(c != "–" for c in cells): L_.append(f"| {wf} | " + " | ".join(cells) + " |")
    # fastest FE vs fastest surrogate, median
    L_ += ["\n## Fastest FE vs surrogate workflows (median ms per structure; ratio = surrogate / fastest FE, < 1 means surrogate faster)\n",
           "| S | C | fastest FE (wf) | C_<lab> | ratio | best D k=1 | ratio |", "|---|---|---|---|---|---|---|"]
    cross = []
    for Sn in Ss:
        for c in Cs:
            fe = [(T[k]["per_struct_median_ms"], wf) for wf in ("A", "B", "B_dev", "A_mp", "B_mp") if (k := f"{wf}|C{c}|S{Sn}") in T]
            if not fe: continue
            f0 = min(fe); cc = [(T[k]["per_struct_median_ms"], k.split("|")[0]) for k in T if k.startswith("C_") and k.endswith(f"|C{c}|S{Sn}")]
            dd = [(T[k]["per_struct_median_ms"], k.split("|")[0]) for k in T if k.startswith("D_") and "_k1|" in k and k.endswith(f"|C{c}|S{Sn}")]
            c0 = min(cc) if cc else None; d0 = min(dd) if dd else None
            L_.append(f"| {Sn} | {c} | {f0[0]:.2f} ({f0[1]}) | " + (f"{c0[0]:.2f} ({c0[1]}) | {c0[0] / f0[0]:.2f}" if c0 else "– | –") + " | " +
                      (f"{d0[0]:.2f} ({d0[1]}) | {d0[0] / f0[0]:.2f}" if d0 else "– | –") + " |")
            for v, w in (cc + dd):
                if v < f0[0]: cross.append(f"S={Sn}, C={c}: {w} {v:.2f} ms < {f0[1]} {f0[0]:.2f} ms")
    L_.append("\nSurrogate faster than the fastest FE workflow in: " + ("; ".join(cross) if cross else "none of the measured (C, S) settings") + ".\n")
    # accuracy
    acc = res["accuracy"]
    if acc:
        ks = A.topk
        L_ += ["\n## Accuracy against the exact FE envelope over all C candidates (all pooled structures)\n",
               "C error = max over critical members |u_pred - u_FE| / max u_FE per structure; D loss = max over critical members "
               "(u_FE,best - u_FE,selected) / max u_FE. rhs = mean FE right-hand sides used by D.\n",
               "| model | C | C err median / P90 / max | argmax agreement | " + " | ".join(f"D k={k}: loss median / P90 / >1 % / >5 % / rhs" for k in ks) + " |",
               "|---|---|---|---|" + "---|" * len(ks)]
        for key, d in acc.items():
            a = d["summary"]["all"]
            L_.append(f"| {d['label']} s{d['seed']} | {d['C']} | {a['C_err_median']:.4f} / {a['C_err_P90']:.4f} / {a['C_err_max']:.4f} | {a['C_argmax_same_mean']:.2f} | " +
                      " | ".join(f"{a[f'D_k{k}']['loss_median']:.4f} / {a[f'D_k{k}']['loss_P90']:.4f} / {a[f'D_k{k}']['share_gt_1pct']:.2f} / "
                                 f"{a[f'D_k{k}']['share_gt_5pct']:.2f} / {a[f'D_k{k}']['n_fe_rhs_mean']:.1f}" for k in ks) + " |")
    if res.get("phase_breakdown_ms"):
        L_ += ["\n## Surrogate-only phase breakdown (median ms per structure; separate pass with synchronisation between phases)\n", "| run | phases |", "|---|---|"]
        for k, v in res["phase_breakdown_ms"].items(): L_.append(f"| {k} | " + ", ".join(f"{p} {t:.2f}" for p, t in v.items()) + " |")
    if res.get("checks"):
        L_ += ["\n## Correctness checks (max relative deviation)\n", "```", json.dumps(res["checks"], indent=1), "```"]
    st = res["structures"]
    L_ += [f"\nStructure sizes (median): nodes {np.median([x['n_nodes'] for x in st]):.0f}, deck nodes {np.median([x['n_deck'] for x in st]):.0f}, "
           f"members {np.median([x['Mt'] + x['Mb'] for x in st]):.0f}, free DOFs {np.median([x['n_free'] for x in st]):.0f}.",
           f"\nEnvironment: {json.dumps(E, default=str)}\n", "Definitions: docstring of `code/eaai2_workflow_timing_L.py`."]
    open(os.path.join(A.out, "workflow_timing.md"), "w").write("\n".join(L_) + "\n"); print("\n".join(L_), flush=True)


if __name__ == "__main__":
    main(ARGS)
