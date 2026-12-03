"""EAAI v2: predictions of one checkpoint on one data set -> one compressed prediction file (new file; eaai_predict_L.py is
NOT edited). Format "eaai_pred_v2" = v1's "eaai_pred_v1" (every v1 array, same meaning, readable by eaai_metrics_L.Pred) plus
  u_role   int8 per utilisation entry: 1 main member (ds2_main_*), 2 transverse member, 0 other; all 1 for files without masks
  u_corr   float32 per utilisation entry: analytic own-span correction of transverse beams for that case (ds2_Mcorr, factors by
           case: dead / dead + live 1,1,1,0; HL-93 service 1,1,1,1; HL-93 Strength I 1.25,1.25,1.5,1.75; otherwise 0)
  meta_json additionally: util, edit_w, members of the masks, unit-node rule.
u = real_force2_L.util with --util code|true (the v1 formula for 'code'), computed from the float64 prediction before storage.
Routes: L, N, F, G, S direct; U, J superposition over eaai2_loads_L.eval_unit_nodes (v1 loadable nodes + further loaded nodes).
Every path passes eaai2_common_L.guard_v2 (sealed splits refused unless --sealed, which must not be used in development);
--sealed additionally requires eaai2_freeze_L.require_freeze(ckpt): an author-approved eaai_v2/protocol/FREEZE_v2.json that
lists this checkpoint with matching SHA-256.

  python code/eaai2_predict_L.py --kind {L,N,F,U,J,G,S} --ckpt MODEL.pt --data PKL|DIR [...] --out eaai_v2/predictions/<..>.npz
         [--util true] [--root R] [--states edit,base] [--single 1] [--device cpu] [--smoke] [--max_graphs N]
"""
import argparse, glob, json, os, pickle, sys, time, datetime
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

FORMAT = "eaai_pred_v2"


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True); ap.add_argument("--ckpt", required=True); ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--root", default=None); ap.add_argument("--states", default="")
    ap.add_argument("--single", type=int, default=1); ap.add_argument("--route", default="", choices=("", "direct", "super"))
    ap.add_argument("--util", default="code", choices=("code", "true")); ap.add_argument("--g_moment", default="sqrt_rin")
    ap.add_argument("--threads", type=int, default=4); ap.add_argument("--device", default="cpu"); ap.add_argument("--sealed", action="store_true")
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--max_graphs", type=int, default=0)
    return ap.parse_args()


def data_files(specs, sealed):
    import eaai2_evalcore_L as C
    out = []
    for s in specs:
        C.guard(s, sealed)
        out += sorted(glob.glob(os.path.join(s, "test_*.pkl"))) if os.path.isdir(s) else [s]
    assert out, specs
    return out


def main(A, C, rr, model=None):
    import eaai2_loads_L as V2, eaai2_freeze_L as FR
    FR.gate(A.sealed, A.ckpt)                      # --sealed only with an approved FREEZE_v2.json listing this checkpoint
    C.init(A.util, A.device, A.threads); torch = C.torch
    files = data_files(A.data, A.sealed); rr.set_data(files); rr.write()
    P = C.Predictor(A.kind, A.ckpt, route=A.route or None, device=A.device, g_moment=A.g_moment, model=model)
    nmax = 3 if A.smoke else (A.max_graphs or None)
    blk = {k: [] for k in ("src", "gidx", "set", "fam", "group", "file", "base_id", "e", "state", "Mt", "Mb", "case0", "ncase")}
    cas = {k: [] for k in ("blk", "kind", "params", "q0", "u0")}
    qP, qT, uP, uT, uR, uC = [], [], [], [], [], []; nq = nu = 0; t0 = time.time()
    for path in files:
        D = pickle.load(open(C.guard(path, A.sealed), "rb")); ew = D["meta"].get("edit_w", "sqrt2")
        for gi, G in enumerate(D["graphs"][:nmax]):
            f = C.resolve_file(G["file"], A.root, A.sealed); b = C.load_npz(f); be = C.edited(b, G["e"], ew)
            st_, fam = C.set_fam(G, path); bid = str(G.get("base_id") or G.get("base_geom") or C.ghash(f))
            role = np.ones(b.beam_index.shape[1] + b.member_index.shape[1], np.int8)
            if getattr(b, "main", None) is not None:
                role = np.where(b.main.numpy() > 0, 1, np.where(b.trans.numpy() > 0, 2, 0)).astype(np.int8)
            for st in [s for s in G["states"] if not A.states or s in A.states.split(",")]:
                s = be if st == "edit" else b; S = G["states"][st]
                kinds = list(S.get("kinds", G["kinds"])); params = list(S.get("params", G["params"]))
                Fz = np.asarray(S["Fz"], dtype=np.float64); assert len(Fz) == len(kinds) == len(S["tN"])
                tT = torch.tensor(S["tN"]).double(); bT = torch.tensor(S["qb"]).double()
                Fall = np.vstack([Fz, s.load_vec.numpy()[:, 2][None]]) if A.single else Fz
                ld = V2.eval_unit_nodes(b, C.deck(b), Fall) if P.route == "super" else None
                if P.route == "super":
                    tP, bP = P.predict(s, Fall, ld)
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
                UP, UT = C.util_batch(s, tP, bP), C.util_batch(s, tT, bT)
                for k in range(len(kinds)):
                    up, ut = UP[k], UT[k]
                    du = C.mcorr_du(b, s, V2.mcorr_fac(params[k])) if getattr(b, "trans", None) is not None else None
                    cas["blk"].append(bi); cas["kind"].append(str(kinds[k])); cas["params"].append(json.dumps(params[k], default=float))
                    cas["q0"].append(nq); cas["u0"].append(nu)
                    qP.append(torch.cat([tP[k], bP[k].reshape(-1)]).numpy().astype(np.float32))
                    qT.append(torch.cat([tT[k], bT[k].reshape(-1)]).numpy().astype(np.float32))
                    uP.append(up.numpy()); uT.append(ut.numpy()); uR.append(role)
                    uC.append(du.numpy().astype(np.float32) if du is not None else np.zeros(Mb + Mt, np.float32)); nq += Mt + 6 * Mb; nu += Mt + Mb
        print(os.path.basename(path), len(blk["src"]), f"{time.time() - t0:.0f}s", flush=True)
    meta = dict(format=FORMAT, kind=A.kind, route=P.route, ckpt=os.path.abspath(A.ckpt), ckpt_sha256=C.sha256_file(A.ckpt),
                data=rr.rec["data_files"], data_manifest_sha256=rr.rec["data_manifest_sha256"], root=A.root, util=A.util,
                states=sorted(set(blk["state"])), single=bool(A.single), smoke=bool(A.smoke), max_graphs=nmax, code_sha256=rr.rec["code_sha256"],
                created=datetime.datetime.now(datetime.timezone.utc).isoformat(), unit_nodes="eaai2_loads_L.eval_unit_nodes",
                q_layout="truss N (Mt) then beam basic forces (Mb x [N, T, My_i, My_j, Mz_i, Mz_j]); N, N m; signed",
                u_layout=f"real_force2_L.util (--util {A.util}): [beams (Mb), trusses (Mt)], fy = 355 MPa", u_role="1 main, 2 transverse, 0 other")
    os.makedirs(os.path.dirname(os.path.abspath(A.out)), exist_ok=True)
    arr = {f"blk_{k}": np.array(v) for k, v in blk.items()}; arr.update({f"case_{k}": np.array(v) for k, v in cas.items()})
    np.savez_compressed(A.out, meta_json=np.array(json.dumps(meta)), q_pred=np.concatenate(qP), q_true=np.concatenate(qT),
                        u_pred=np.concatenate(uP), u_true=np.concatenate(uT), u_role=np.concatenate(uR), u_corr=np.concatenate(uC), **arr)
    rr.rec.update(output=os.path.abspath(A.out), output_sha256=C.sha256_file(A.out), n_blocks=len(blk["src"]), n_cases=len(cas["blk"]))
    print("saved", A.out, len(blk["src"]), "blocks", len(cas["blk"]), "cases", f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    A = parse()
    import eaai2_evalcore_L as C
    rr = C.RunRecord(__file__, A)
    C.run_guarded(rr, lambda: main(A, C, rr))
