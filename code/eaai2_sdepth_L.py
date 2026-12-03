"""Batch-3 CPU check (new file): how much load information survives the repeated shared StructGNN layer.

For a few development structures (first --n per pickle, state edit) and two different load cases of the SAME structure (sweep
positions 0 and 10 of sw_patch), the node states h_i after every application i of the shared layer are compared:
    sep_i = ||h_i(case A) - h_i(case B)|| / ||h_i(case A)||   over the structural nodes,
i.e. 0 means the node states no longer depend on where the load is. Reported for an untrained network (same initialisation
as training, torch seed 0) and for trained checkpoints (S, S3 variants). Also the median number of applications (slices).

  python code/eaai2_sdepth_L.py --out eaai_v2/smoke_batch3/sdiag/sdepth.json --n 1 \
         --model S:S_s0_sel=eaai_v2/checkpoints/S_R2_e75_lr0.0003_s0/ckpt_SG-aligned_pct060_step50625.pt --model S:S_init= \
         --model S3io:S3io_init= --model S3io_ln:S3io_ln_init=
"""
import argparse, glob, json, os, pickle, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import eaai2_common_L as EC  # noqa: E402
import eaai2_evalcore_L as C  # noqa: E402


def states(m, b, F):
    torch = C.torch; import torch.nn.functional as Fn
    items = []
    for fz in F:
        import types
        c = types.SimpleNamespace(**vars(b)); X = np.zeros((len(fz), 3)); X[:, 2] = fz; c.load_vec = torch.tensor(X); items.append(c)
    bb = C.collate(items)
    with torch.no_grad():
        x, src, dst, e, r, gnode = m._features(bb); h = m.encoder(x); n_layers = r["ns"].clamp(max=m.max_layers); out = [h]
        for i in range(int(n_layers.max())):
            active = (n_layers[gnode] > i).unsqueeze(-1); hn = Fn.relu(m.conv(h, src, dst, e))
            if getattr(m, "resid_ln", False): hn = m.ln(h + hn)
            h = torch.where(active, hn, h); out.append(h)
    n = b.pos.shape[0]; G = len(F)
    return [hh[:n * G].reshape(G, n, -1) for hh in out], int(r["ns"][0])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", action="append", required=True, help="KIND:LABEL=ckpt (empty ckpt = untrained)")
    ap.add_argument("--norm_from", default="eaai_v2/checkpoints/S_R2_e75_lr0.0003_s0/ckpt_SG-aligned_pct010_step8438.pt",
                    help="untrained networks get the fitted max-abs input normalisers of this trained S (S3: n_load = 1, loads are per-graph scaled)")
    ap.add_argument("--n", type=int, default=1); ap.add_argument("--dev", default=EC.V2_DEV); ap.add_argument("--out", required=True)
    A = ap.parse_args(); C.init("true", "cpu", 4); torch = C.torch
    import baselines_pub_L as PUB, eaai2_s3model_L as S3M
    S = []
    for pk in sorted(glob.glob(os.path.join(A.dev, "test_*.pkl"))):
        C.guard(pk); D = pickle.load(open(pk, "rb"))
        for G in D["graphs"][:A.n]:
            b = C.edited(C.load_npz(C.resolve_file(G["file"], None)), G["e"], D["meta"].get("edit_w", "sqrt2"))
            k = np.array(G["kinds"]); ii = np.flatnonzero(k == "sw_patch"); Fz = np.asarray(G["states"]["edit"]["Fz"])
            S.append((os.path.basename(pk)[5:-4], b, Fz[[ii[0], ii[10]]]))
        del D
    rep = {}
    for spec in A.model:
        kind, rest = spec.split(":", 1); lab, ck = rest.split("=", 1); torch.manual_seed(0)
        m = PUB.StructGNNPub(hidden=900) if kind == "S" else S3M.StructGNNS3(hidden=900, scale_io=True, resid_ln=kind.endswith("_ln"))
        if ck: m.load_state_dict(torch.load(ck, map_location="cpu"))
        else:
            for k_, t_ in torch.load(A.norm_from, map_location="cpu").items():
                if k_.startswith("s_"): getattr(m, k_).copy_(t_)
            if kind != "S": m.s_n_load.fill_(1.0)
        m.eval(); rows = []
        for name, b, F in S:
            hs, ns = states(m, b, F)
            sep = [float((h[0] - h[1]).norm() / h[0].norm().clamp(min=1e-30)) for h in hs]
            nrm = [float(h[0].norm() / np.sqrt(h[0].numel())) for h in hs]
            rows.append(dict(set=name, n_slices=ns, sep_after_encoder=sep[0], sep_after_layers=sep[ns], sep_curve=sep, rms_curve=nrm))
        rep[lab] = dict(kind=kind, ckpt=ck or "untrained (torch seed 0)", median_sep_after_encoder=float(np.median([r["sep_after_encoder"] for r in rows])),
                        median_sep_after_layers=float(np.median([r["sep_after_layers"] for r in rows])), rows=rows)
        print(lab, "sep after encoder", round(rep[lab]["median_sep_after_encoder"], 4), "after all layers", f"{rep[lab]['median_sep_after_layers']:.3e}",
              "| n_slices", [r["n_slices"] for r in rows], flush=True)
    os.makedirs(os.path.dirname(A.out), exist_ok=True); json.dump(rep, open(A.out, "w"), indent=1); print("written", A.out)


if __name__ == "__main__":
    main()
