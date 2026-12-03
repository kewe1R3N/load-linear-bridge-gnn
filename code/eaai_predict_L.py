"""EAAI v1 (spec v1.1 sec. 5.3): predictions of one checkpoint on one data set -> one compressed prediction file.

  python code/eaai_predict_L.py --kind {L,N,F,U,J,G,S} --ckpt MODEL.pt --data PKL|DIR|GLOB [...] --out eaai_v1/predictions/<..>.npz
         [--root /home/kewei/FEA] [--states edit,base] [--single 1] [--route direct|super] [--nl_norm none]
         [--ngo_r 64 --ngo_psi spline --ngo_ahid 8 ...] [--threads 4] [--device cpu] [--smoke] [--max_graphs N]

Data: pickles in the format of code/build_multiload_L.py (dict(meta, graphs=[dict(file, e, kinds, params,
states={state: dict(Fz (C, Nn), tN (C, Mt), qb (C, Mb, 6))})])). Case kinds, states and the number of cases are read from
the data (S['kinds'] if a state carries its own list, else G['kinds']). set / family from G['set'] / G['fam'] if present,
else from the pickle name *_{homog|het}_{fam}.pkl, else from the structure path. Base geometry id = G['base_id'] if
present, else G['base_geom'] (package D's field), else diag8's ghash (md5 of rounded pos + beam_index). Every input path (pickles and structure files) passes
eaai_seal_L.guard_path BEFORE it is opened: anything under eaai_v1/data/sealed/ is refused unless
eaai_v1/protocol/FREEZE.json exists.

Per (structure, state) and case: signed member forces q = [truss N (Mt), beam basic forces (Mb x 6: N, T, My_i, My_j,
Mz_i, Mz_j), row-major] for prediction and FE truth, and the recovered utilisations u = real_force_L.util (order
[beams (Mb), trusses (Mt)]) of both. With --single 1 the structure's stored load pattern is appended as case kind
'single' (truth = real_force_L.fe on that state, float64), as in eval_multiload_*_L.py.
Routes: L, N, F, G direct (one batched forward over the data cases; the stored pattern in a separate call, as
eval_multiload_loadlin_L.py); U, J superposition of unit responses (eval_multiload_super_L.py), all cases at once.
u is computed from the float64 prediction BEFORE q is stored as float32, so metrics from the file equal the historical
evaluation's.

File format (numpy .npz, savez_compressed), FORMAT = "eaai_pred_v1":
  meta_json         str: format, kind, route, ckpt, ckpt_sha256, data files + sha256, states, code sha256, root, created
  block level (B = structure x state):  blk_src (pickle basename), blk_gidx (index in pickle), blk_set, blk_fam,
                    blk_group (= set_fam), blk_file (structure file as recorded), blk_base_id, blk_e (edited beam),
                    blk_state, blk_Mt, blk_Mb, blk_case0, blk_ncase
  case level (C):   case_blk, case_kind, case_params (JSON), case_q0, case_u0 (offsets into the flat arrays)
  values:           q_pred, q_true float32 (sum over cases of Mt + 6 Mb); u_pred, u_true float64 (sum of Mb + Mt)
Read back with eaai_metrics_L.Pred(path).
"""
import argparse, json, os, pickle, sys, time, datetime
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

FORMAT = "eaai_pred_v1"


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True); ap.add_argument("--ckpt", required=True); ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--root", default="/home/kewei/FEA"); ap.add_argument("--states", default="")
    ap.add_argument("--single", type=int, default=1); ap.add_argument("--route", default="", choices=("", "direct", "super"))
    ap.add_argument("--d", type=int, default=256); ap.add_argument("--nl_norm", default="none")
    ap.add_argument("--ngo_r", type=int, default=64); ap.add_argument("--ngo_dt", type=int, default=128); ap.add_argument("--ngo_ahid", type=int, default=8)
    ap.add_argument("--ngo_psi", default="spline"); ap.add_argument("--ngo_A", default="mlp"); ap.add_argument("--ngo_out", default="direct")
    ap.add_argument("--threads", type=int, default=4); ap.add_argument("--device", default="cpu")
    ap.add_argument("--smoke", action="store_true", help="first 3 structures per pickle"); ap.add_argument("--max_graphs", type=int, default=0)
    return ap.parse_args()


def main(A, C, rr):
    torch = C.torch; torch.set_num_threads(A.threads)
    files = C.data_files(A.data); rr.set_data(files); rr.write()
    opts = dict(d=A.d, nl_norm=A.nl_norm, r=A.ngo_r, d_t=A.ngo_dt, a_hid=A.ngo_ahid, psi=A.ngo_psi, A_mode=A.ngo_A, out=A.ngo_out)
    P = C.Predictor(A.kind, A.ckpt, opts, route=A.route or None, device=A.device)
    nmax = 3 if A.smoke else (A.max_graphs or None)
    blk = {k: [] for k in ("src", "gidx", "set", "fam", "group", "file", "base_id", "e", "state", "Mt", "Mb", "case0", "ncase")}
    cas = {k: [] for k in ("blk", "kind", "params", "q0", "u0")}
    qP, qT, uP, uT = [], [], [], []; nq = nu = 0; t0 = time.time(); lin = []
    for path in files:
        D = pickle.load(open(C.guard(path), "rb"))
        for gi, G in enumerate(D["graphs"][:nmax]):
            f = C.resolve_file(G["file"], A.root); b = C.load_npz(f); be = C.edited(b, G["e"])
            st_, fam = C.set_fam(G, path); bid = str(G.get("base_id") or G.get("base_geom") or C.ghash(f))
            ld = C.loadable(b) if P.route == "super" else None
            for st in [s for s in G["states"] if not A.states or s in A.states.split(",")]:
                s = be if st == "edit" else b; S = G["states"][st]
                kinds = list(S.get("kinds", G["kinds"])); params = list(S.get("params", G["params"]))
                Fz = np.asarray(S["Fz"], dtype=np.float64); assert len(Fz) == len(kinds) == len(S["tN"])
                tT = torch.tensor(S["tN"]).double(); bT = torch.tensor(S["qb"]).double()
                if P.route == "super":
                    Fall = np.vstack([Fz, s.load_vec.numpy()[:, 2][None]]) if A.single else Fz
                    tP, bP = P.predict(s, Fall, ld=ld)
                else:
                    tP, bP = P.predict(s, Fz)
                    if A.single:
                        t1, b1 = P.predict(s, [s.load_vec.numpy()[:, 2]]); tP = torch.cat([tP, t1]); bP = torch.cat([bP, b1])
                if A.single:
                    tF, qF = C.fe(s); tT = torch.cat([tT, tF[None]]); bT = torch.cat([bT, qF[None]])
                    kinds = kinds + ["single"]; params = params + [dict(kind="single", what="stored load pattern of the structure file")]
                Mt, Mb = s.member_index.shape[1], s.beam_index.shape[1]
                for k, v in (("src", os.path.basename(path)), ("gidx", gi), ("set", st_), ("fam", fam), ("group", f"{st_}_{fam}"),
                             ("file", G["file"]), ("base_id", bid), ("e", int(G["e"])), ("state", st), ("Mt", Mt), ("Mb", Mb),
                             ("case0", len(cas["blk"])), ("ncase", len(kinds))):
                    blk[k].append(v)
                bi = len(blk["src"]) - 1
                for k in range(len(kinds)):
                    up = C.util(s, tP[k], bP[k]); ut = C.util(s, tT[k], bT[k])
                    cas["blk"].append(bi); cas["kind"].append(str(kinds[k])); cas["params"].append(json.dumps(params[k], default=float))
                    cas["q0"].append(nq); cas["u0"].append(nu)
                    qP.append(torch.cat([tP[k], bP[k].reshape(-1)]).numpy().astype(np.float32))
                    qT.append(torch.cat([tT[k], bT[k].reshape(-1)]).numpy().astype(np.float32))
                    uP.append(up.numpy()); uT.append(ut.numpy()); nq += Mt + 6 * Mb; nu += Mt + Mb
        print(os.path.basename(path), len(blk["src"]), f"{time.time() - t0:.0f}s", flush=True)
    meta = dict(format=FORMAT, kind=A.kind, route=P.route, ckpt=os.path.abspath(A.ckpt), ckpt_sha256=C.sha256_file(A.ckpt),
                data=rr.rec["data_files"], data_manifest_sha256=rr.rec["data_manifest_sha256"], root=A.root,
                states=sorted(set(blk["state"])), single=bool(A.single), smoke=bool(A.smoke), max_graphs=nmax,
                model_opts=opts, code_sha256=rr.rec["code_sha256"], created=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                q_layout="truss N (Mt) then beam basic forces (Mb x [N, T, My_i, My_j, Mz_i, Mz_j]); N, N m; signed",
                u_layout="real_force_L.util: [beams (Mb), trusses (Mt)], fy = 355 MPa")
    os.makedirs(os.path.dirname(os.path.abspath(A.out)), exist_ok=True)
    arr = {f"blk_{k}": np.array(v) for k, v in blk.items()}
    arr.update({f"case_{k}": np.array(v) for k, v in cas.items()})
    np.savez_compressed(A.out, meta_json=np.array(json.dumps(meta)), q_pred=np.concatenate(qP), q_true=np.concatenate(qT),
                        u_pred=np.concatenate(uP), u_true=np.concatenate(uT), **arr)
    rr.rec.update(output=os.path.abspath(A.out), output_sha256=C.sha256_file(A.out), n_blocks=len(blk["src"]), n_cases=len(cas["blk"]))
    print("saved", A.out, len(blk["src"]), "blocks", len(cas["blk"]), "cases", f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    A = parse()
    import eaai_evalcore_L as C
    rr = C.RunRecord(__file__, A, extra_code=("eaai_predict_L.py",))
    C.run_guarded(rr, lambda: main(A, C, rr))
