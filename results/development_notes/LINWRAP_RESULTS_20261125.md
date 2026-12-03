# Linear wrapper of the non-linear twin (2026-11-25; exploratory, development set, frozen checkpoints, no training)

Script `code/eaai2_linwrap_L.py` (definitions and the reading rule are in its docstring, written before the run); raw
`linwrap_dev_LN150.json`. Development structures 100-199 per set and family (not the checkpoint-selection subset), 150 epochs,
seeds 0 / 1 / 2. Envelope sw_both, edit state, main members; P90 over 300 structures per set (homog / het).

| | direct vs FE | influence-superposed vs FE | superposed vs own direct |
|---|---|---|---|
| L s0 | 0.0280 / 0.0380 | 0.0280 / 0.0380 | 0 |
| L s1 | 0.0300 / 0.0372 | 0.0300 / 0.0372 | 0 |
| L s2 | 0.0282 / 0.0397 | 0.0282 / 0.0397 | 0 |
| N s0 | 0.0441 / 0.0559 | 0.0875 / 0.1028 | 0.0919 / 0.0917 |
| N s1 | 0.0474 / 0.0619 | 0.0758 / 0.0826 | 0.0648 / 0.0659 |
| N s2 | 0.0430 / 0.0568 | 0.0745 / 0.0926 | 0.0713 / 0.0872 |
| mean L | 0.0287 / 0.0383 | 0.0287 / 0.0383 | 0 |
| mean N | 0.0448 / 0.0582 | 0.0793 / 0.0927 | 0.0760 / 0.0816 |

- N is positively homogeneous of degree 1 by construction (models_loadlin_L.py, nl_norm), so N(0) = 0 and the extraction
  amplitude has no effect (four amplitudes give identical numbers); the whole difference is non-additivity.
- Reading rule: wrapped N is 2.8 x / 2.4 x the error of L (limit 1.1 x) -> the simple wrapper is NOT a sufficient substitute.
  Its envelope differs from N's own direct envelope by 7-9 % of the maximum utilisation (limit for "negligible": 1 %).
- By family the penalty is concentrated in girder bridges (N 0.03-0.04 direct -> 0.09-0.12 superposed); arches change little.
- Scope: one extraction convention (single-node forces, which are not in the training load sampler: axles are split over two
  adjacent nodes); other wrappers (e.g. columns from axle-pair probes, least-squares fits) are not tested.

## Second wrapper: least-squares operator fitted on loads of the training kinds (2026-11-25, later the same day)

Script `code/eaai2_linwrap_fit_L.py` (definition and reading rule in its docstring, written before the run); raw
`linwrap_fit_dev_LN150.json`. Same structures, checkpoints and metric. Probes: 5 n loads (n = loadable nodes) of kinds axles /
patch / full, fit H by least squares, reuse H on the sweep cases; n held-out probes.

| | direct vs FE | fitted operator vs FE | fitted vs own direct | held-out fit error |
|---|---|---|---|---|
| L s0 | 0.0280 / 0.0380 | 0.0280 / 0.0380 | 0 | 0 |
| N s0 | 0.0441 / 0.0559 | 0.0400 / 0.0529 | 0.0251 / 0.0250 | 0.024 / 0.029 |
| N s1 | 0.0474 / 0.0619 | 0.0450 / 0.0595 | 0.0245 / 0.0227 | 0.021 / 0.023 |
| N s2 | 0.0430 / 0.0568 | 0.0387 / 0.0530 | 0.0293 / 0.0280 | 0.025 / 0.030 |
| mean N | 0.0448 / 0.0582 | 0.0412 / 0.0551 | 0.0263 / 0.0252 | |

- With in-distribution probes the wrapped N is not worse than direct N; it is slightly better (5-8 %) in every seed.
  The near-doubling found with single-node probes was caused by the out-of-distribution probes, not by linearisation itself.
- Reading rule: wrapped N is 1.44 x / 1.44 x L (limit 1.1 x) -> still not a sufficient substitute, but the remaining gap is
  the direct accuracy gap between N and L (1.56 x / 1.52 x), not a wrapper penalty.
- The fitted operator does not reproduce N: 2.3-2.9 % of the maximum utilisation away from N's own envelope (limit 1 %).
- Cost of the wrapper: 5 n model queries and one least-squares solve per structure; L needs none.
- 74 of 300 structures per set had a rank-deficient probe matrix (some load directions not excited by these kinds); L is still
  reproduced exactly on the sweep cases, so the sweep loads lie in the excited subspace.
- Consequence for wording: do NOT write that a non-linear surrogate cannot be turned into a usable influence operator. What
  holds: (a) L is more accurate than N directly and after the best wrapper tried; (b) L's operator is exact and comes from one
  forward pass, N's needs a per-structure fit and is 2-3 % inconsistent with N itself; (c) a naive single-node extraction
  from N fails (2.4-2.8 x L).
