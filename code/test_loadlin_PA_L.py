"""Property tests of the two controls GNNLoadLinP / GNNLoadLinA (untrained, CPU). New file."""
import glob, json, os, sys, time, copy
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import types
import build_multiload_L as BM, models_loadlin_K_L as LK, models_loadlin_PA_L as PA, models_loadlin_L as LL
KEYS = ["bc_mask_dof", "load_vec", "member_A", "member_E", "member_N", "beam_E", "beam_G", "beam_A", "beam_Iy", "beam_Iz", "beam_J", "beam_basic"]


class RF:
    @staticmethod
    def collate(items):                                                   # as real_force2_L.collate (that module parses argv on import)
        off = 0; bi, mi, pos, batch = [], [], [], []
        for g, b in enumerate(items):
            bi.append(b.beam_index + off); mi.append(b.member_index + off); pos.append(b.pos)
            batch.append(torch.full((b.pos.shape[0],), g, dtype=torch.long)); off += b.pos.shape[0]
        B = types.SimpleNamespace(beam_index=torch.cat(bi, 1), member_index=torch.cat(mi, 1), pos=torch.cat(pos).float(), batch=torch.cat(batch))
        for k in KEYS:
            if all(hasattr(b, k) for b in items): setattr(B, k, torch.cat([getattr(b, k) for b in items]).float())
        return B


EXT = os.path.join(os.path.dirname(HERE), "eaai_v2", "external", "fhwa_ex2"); ROOT = "/home/kewei/FEA_ds2"
rel = lambda a, b: float((a - b).abs().max() / b.abs().max().clamp(min=1e-30))

def main():
    torch.manual_seed(0); torch.set_num_threads(2); out = {}
    fs = [sorted(glob.glob(f"{ROOT}/sprint_x_{f}/truss_test_audit/*.npz"))[k] for f in ("girder", "arch", "vierendeel") for k in (150, 151)]
    items = [BM.load(f) for f in fs]; B = RF.collate(items); n = B.pos.shape[0]
    g = torch.Generator().manual_seed(1); free = (1 - B.bc_mask_dof.float())[:, 2]
    F1 = torch.zeros(1, n, 3); F2 = torch.zeros(1, n, 3); F1[0, :, 2] = -torch.rand(n, generator=g) * free; F2[0, :, 2] = torch.randn(n, generator=g) * free
    mP = PA.GNNLoadLinP().eval(); mA = PA.GNNLoadLinA().eval()
    out["params"] = dict(P=sum(p.numel() for p in mP.parameters()), A=sum(p.numel() for p in mA.parameters()), L=sum(p.numel() for p in LL.GNNLoadLin().parameters()))
    with torch.no_grad():
        for name, m in (("P", mP), ("A", mA)):
            S = m.structure(B); o1, o2, o12 = m.loads(S, F1), m.loads(S, F2), m.loads(S, F1 + F2)
            out[f"{name}_linearity"] = dict(add=rel(o12["beam"], o1["beam"] + o2["beam"]), scale=rel(m.loads(S, -2.5 * F1)["beam"], -2.5 * o1["beam"]),
                                            shapes=[list(o1["truss"].shape), list(o1["beam"].shape)], expected=[B.member_index.shape[1], B.beam_index.shape[1]])
            # batch consistency: first graph alone vs inside the batch
            b0 = RF.collate([items[0]]); n0 = b0.pos.shape[0]; ob = m.forward_multi(B, F1); o0 = m.forward_multi(b0, F1[:, :n0])
            out[f"{name}_batch_consistency"] = rel(ob["beam"][:, :b0.beam_index.shape[1]], o0["beam"])
        ba = RF.collate([BM.load(os.path.join(EXT, "diag", "base", "truss_00000.npz"))]); bb = RF.collate([BM.load(os.path.join(EXT, "diag", "brace", "truss_00000.npz"))])
        na = ba.pos.shape[0]; F = torch.zeros(2, na, 3); F[:, :, 2] = -torch.rand(2, na, generator=g) * (1 - ba.bc_mask_dof.float())[:, 2]
        for name, m in (("P", mP), ("A", mA)):
            oa, ob = m.forward_multi(ba, F), m.forward_multi(bb, F)
            out[f"{name}_ext_brace"] = dict(beam_rel_diff=rel(ob["beam"], oa["beam"]), truss_abs_max=float(ob["truss"].abs().max()))
    # A: training mode with augmentation, forward + backward on the batch, several draws
    mA.train(); stats = []; t0 = time.time()
    for k in range(12):
        mech = LK.mechanics(B); b2, flag, keep_t = mA._augment(B, mech); m2 = LK.mechanics(b2); Mt2 = b2.member_index.shape[1]
        n_keep = int(keep_t.sum()); added = Mt2 - n_keep
        ok_added = bool((~m2["keep"][n_keep:Mt2]).all()) if added else True
        ok_flag = bool((m2["keep"].float() == flag).all())
        o = mA.forward_all(B); loss = o["beam"].pow(2).mean() + o["truss"].pow(2).mean(); mA.zero_grad(); loss.backward()
        gn = float(sum(p.grad.norm() for p in mA.parameters() if p.grad is not None))
        stats.append(dict(orig_trusses=int(B.member_index.shape[1]), kept=n_keep, added=added, added_zero_coupling=ok_added, flag_matches_mechanics=ok_flag,
                          shapes_ok=o["truss"].shape[0] == B.member_index.shape[1] and o["beam"].shape[0] == B.beam_index.shape[1], grad_finite=gn == gn and gn > 0))
    out["A_train"] = dict(draws=stats, s_per_step_cpu=(time.time() - t0) / 12)
    mP.train(); o = mP.forward_all(B); (o["beam"].pow(2).mean()).backward(); out["P_train_backward_ok"] = True
    print(json.dumps(out, indent=1)); json.dump(out, open(os.path.join(EXT, "stage0_tests_PA.json"), "w"), indent=1)

if __name__ == "__main__":
    main()
