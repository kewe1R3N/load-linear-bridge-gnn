"""Superposed unit-response prediction for the plain F0 network (helper for code/real_unitsuper_L.py).

    q_phi(G, f) = sum_j (-f_j) U_phi(G, -e_j),      j over the loaded nodes of the item (f_j != 0)

U_phi(G, -e_j) = L.GNNForceL.forward_all on the graph G with a single downward unit load (-1 N, z component) at node j:
the same convention as code/eval_multiload_super_L.py (unit_responses + superpose), there with j over all loadable deck
nodes (the coefficient of an unloaded node is 0, so the two definitions coincide). Loads must be vertical (x, y = 0).
The k_i unit copies of every item of a mini-batch are collated into ONE batch (graph-major: item order, then loaded node
ascending, exactly the layout real_force_L.collate gives for the list of unit copies), one forward_all, and the outputs
are combined per item in float64 (coefficients float64, network outputs float32 -> .double(), as in the evaluation).
Gradients flow through every unit response. With chunk > 0 the items are split into groups of <= chunk unit graphs and
each group runs under torch.utils.checkpoint (activations recomputed in backward; same values, less memory).
"""
import types
import torch
from torch.utils.checkpoint import checkpoint


class UnitSuper:
    def __init__(self, keys, dev, chunk=0):
        self.keys, self.dev, self.chunk = tuple(k for k in keys if k != "load_vec"), dev, int(chunk)
        self.reset()

    def reset(self):
        self.n_items = 0; self.n_graphs = 0; self.n_nodes = 0; self.n_calls = 0

    def _prep(self, it):
        """CPU float32 cache on the item: loaded nodes, coefficients (-f_j, float64)."""
        if not hasattr(it, "_us"):
            F = it.load_vec
            assert float(F[:, :2].abs().max()) == 0.0, "unit superposition implemented for vertical nodal loads only"
            ld = torch.nonzero(F[:, 2] != 0).flatten()
            assert len(ld) > 0, "item without load"
            it._us = dict(ld=ld, cf=(-F[ld, 2]).double(), N=it.pos.shape[0], mt=it.member_index.shape[1], mb=it.beam_index.shape[1])
        return it._us

    def collate_units(self, items):
        """Equivalent to real_force_L.collate([unit copies of item 0 ..., unit copies of item 1 ...])."""
        bi, mi, pos, batch, lv, kv = [], [], [], [], [], {k: [] for k in self.keys}
        off = 0; g0 = 0
        for it in items:
            u = self._prep(it); k, N = len(u["ld"]), u["N"]
            sh = off + N * torch.arange(k)
            bi.append((it.beam_index.unsqueeze(1) + sh.view(1, k, 1)).reshape(2, -1))
            mi.append((it.member_index.unsqueeze(1) + sh.view(1, k, 1)).reshape(2, -1))
            pos.append(it.pos.repeat(k, 1))
            batch.append(torch.arange(g0, g0 + k).repeat_interleave(N))
            X = torch.zeros(k * N, 3, dtype=torch.float64); X[N * torch.arange(k) + u["ld"], 2] = -1.0; lv.append(X)
            for kk in self.keys:
                t = getattr(it, kk); kv[kk].append(t.repeat(k, *([1] * (t.dim() - 1))))
            off += k * N; g0 += k
        dev = self.dev
        B = types.SimpleNamespace(beam_index=torch.cat(bi, 1).to(dev), member_index=torch.cat(mi, 1).to(dev),
                                  pos=torch.cat(pos).float().to(dev), batch=torch.cat(batch).to(dev))
        for kk in self.keys: setattr(B, kk, torch.cat(kv[kk]).float().to(dev))
        B.load_vec = torch.cat(lv).float().to(dev)
        return B, g0, off

    def _group_forward(self, m, items):
        B, G, Nn = self.collate_units(items)
        o = m.forward_all(B)
        return o["truss"], o["beam"]

    def unit_responses(self, m, items):
        """Per item: (H_truss (k, Mt), H_beam (k, Mb, 6)) float64 on dev."""
        groups, cur, n = [], [], 0
        for it in items:
            k = len(self._prep(it)["ld"])
            if self.chunk and cur and n + k > self.chunk: groups.append(cur); cur, n = [], 0
            cur.append(it); n += k
        groups.append(cur)
        out = []
        for gr in groups:
            if self.chunk and torch.is_grad_enabled() and len(groups) > 1:
                tr, be = checkpoint(self._group_forward, m, gr, use_reentrant=False)
            else:
                tr, be = self._group_forward(m, gr)
            t0 = b0 = 0
            for it in gr:
                u = it._us; k = len(u["ld"])
                out.append((tr[t0:t0 + k * u["mt"]].double().view(k, u["mt"]), be[b0:b0 + k * u["mb"]].double().view(k, u["mb"], 6)))
                t0 += k * u["mt"]; b0 += k * u["mb"]
                self.n_items += 1; self.n_graphs += k; self.n_nodes += k * u["N"]
            self.n_calls += 1
        return out

    def predict(self, m, items):
        """List of (tN (Mt,), qb (Mb, 6)) float64 on dev — drop-in for real_force_L.predict (EN = False)."""
        res = []
        for it, (Ht, Hb) in zip(items, self.unit_responses(m, items)):
            c = it._us["cf"].to(Ht.device)
            res.append((c @ Ht, torch.einsum("k,kbj->bj", c, Hb)))
        return res
