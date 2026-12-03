"""Stage-0 property tests of models_loadlin_K_L.GNNLoadLinK (untrained weights, eval mode, CPU, float32). New file.
  T1 exact linearity in the load (additivity, scaling incl. sign) on three families
  T2 zero-coupling members: FHWA Example 2 without / with deck-plane bracing (identical loads) -> identical beam outputs, truss = 0
  T3 development girder bridge with its bracing removed from the file -> identical beam outputs
  T4 restraints of inactive DOFs changed -> identical outputs
  T5 the frozen-architecture L (untrained) on T2 / T3 for contrast
  T6 pruning statistics per family, parameter counts, time per forward
"""
import glob, json, os, sys, time, types
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np, torch

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import build_multiload_L as BM  # noqa: E402
import models_loadlin_L as LL  # noqa: E402
import models_loadlin_K_L as LK  # noqa: E402

EXT = os.path.join(os.path.dirname(HERE), "eaai_v2", "external", "fhwa_ex2")
ROOT = "/home/kewei/FEA_ds2"


def batch_of(b):
    if getattr(b, "batch", None) is None: b.batch = torch.zeros(b.pos.shape[0], dtype=torch.long)
    b.pos = b.pos.float()
    return b


def drop_trusses(b):
    import copy
    c = copy.copy(b)
    c.member_index = b.member_index[:, :0]; c.member_A = b.member_A[:0]; c.member_E = b.member_E[:0]
    return c


def rel(a, b_):
    return float((a - b_).abs().max() / b_.abs().max().clamp(min=1e-30))


def main():
    torch.manual_seed(0); torch.set_num_threads(2); out = {}
    mK = LK.GNNLoadLinK().eval(); mL = LL.GNNLoadLin().eval()
    out["params"] = dict(K=sum(p.numel() for p in mK.parameters()), L=sum(p.numel() for p in mL.parameters()))
    fams = {f: sorted(glob.glob(f"{ROOT}/sprint_x_{f}/truss_test_audit/*.npz"))[150] for f in ("girder", "arch", "vierendeel")}
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for fam, f in fams.items():                                         # T1, T6
            b = batch_of(BM.load(f)); n = b.pos.shape[0]; mech = LK.mechanics(b)
            F1 = torch.zeros(1, n, 3); F2 = torch.zeros(1, n, 3); F1[0, :, 2] = -torch.rand(n, generator=g); F2[0, :, 2] = torch.randn(n, generator=g)
            free = (1 - b.bc_mask_dof.float())[:, 2]; F1[0, :, 2] *= free; F2[0, :, 2] *= free
            S = mK.structure(b); t0 = time.time(); o1 = mK.loads(S, F1); o2 = mK.loads(S, F2); o12 = mK.loads(S, F1 + F2); o3 = mK.loads(S, -3.7 * F1); dt = time.time() - t0
            add = max(rel(o12[k], o1[k] + o2[k]) for k in ("beam",)); sc = rel(o3["beam"], -3.7 * o1["beam"])
            out[f"T1_{fam}"] = dict(additivity=add, scaling=sc, members=int(mech["M"]), kept=int(mech["keep"].sum()), trusses=int(mech["Mt"]),
                                    kept_trusses=int(mech["keep"][:mech["Mt"]].sum()), active_dofs_per_node=float(mech["P"].sum() / n),
                                    active_pattern=mech["P"].amax(0).tolist(), out_scale=float(o1["beam"].abs().max()), loads_4x_s=dt)
        # T2: external bridge without / with bracing
        ba = batch_of(BM.load(os.path.join(EXT, "diag", "base", "truss_00000.npz"))); bb = batch_of(BM.load(os.path.join(EXT, "diag", "brace", "truss_00000.npz")))
        n = ba.pos.shape[0]; F = torch.zeros(3, n, 3); F[:, :, 2] = -torch.rand(3, n, generator=g) * (1 - ba.bc_mask_dof.float())[:, 2]
        for name, m in (("K", mK), ("L", mL)):
            oa = m.forward_multi(ba, F); ob = m.forward_multi(bb, F)
            out[f"T2_{name}"] = dict(beam_rel_diff=rel(ob["beam"], oa["beam"]), truss_abs_max=float(ob["truss"].abs().max()), beam_scale=float(oa["beam"].abs().max()))
        # T3: development girder bridge, bracing removed
        b = batch_of(BM.load(fams["girder"])); b0 = drop_trusses(b); n = b.pos.shape[0]
        F = torch.zeros(3, n, 3); F[:, :, 2] = -torch.rand(3, n, generator=g) * (1 - b.bc_mask_dof.float())[:, 2]
        for name, m in (("K", mK), ("L", mL)):
            oa = m.forward_multi(b, F); ob = m.forward_multi(b0, F)
            out[f"T3_{name}"] = dict(beam_rel_diff=rel(ob["beam"], oa["beam"]), truss_abs_max_with=float(oa["truss"].abs().max()))
        # T4: in-plane restraints changed (all bearings restrained in x and y)
        import copy
        b2 = copy.copy(b); bc = b.bc_mask_dof.clone(); sup = bc[:, 2] > 0.5; bc[sup, 0] = 1; bc[sup, 1] = 1; b2.bc_mask_dof = bc
        for name, m in (("K", mK), ("L", mL)):
            out[f"T4_{name}"] = dict(beam_rel_diff=rel(m.forward_multi(b2, F)["beam"], m.forward_multi(b, F)["beam"]))
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(os.path.dirname(HERE), "eaai_v2", "external", "fhwa_ex2", "stage0_tests.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
