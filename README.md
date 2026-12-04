# Learning structural dependence with exact load superposition

Code, frozen evaluation protocol, summary results and manuscript sources for the paper
*Learning structural dependence with exact load superposition: graph neural surrogates for multi-load bridge analysis*
(submitted to *Engineering Applications of Artificial Intelligence*).

The proposed model **L** is a structure-conditioned graph neural network whose member-force prediction is exactly linear in the
nodal load, ŝ = H_φ(θ) f. It is compared with a matched nonlinear twin **N** on a sealed test of 1,200 frame instances
(600 held-out base geometries of tied arches, multi-girder grillages and Vierendeel frames, each in a heterogeneous and a
homogeneous section regime).

## Contents

| Folder | What it holds |
|---|---|
| `code/` | Data generation, FE labelling, models (L, N and all comparison models), training, checkpoint selection, prediction, metrics, statistics and the gated sealed-test driver. The main entry points are `eaai2_train_L.py`, `eaai2_validate_L.py`, `eaai2_posttrain_L.py` (development evaluation) and `eaai2_final_L.py` (sealed evaluation). |
| `protocol/` | The evaluation protocol frozen before the sealed test was opened (`ENDPOINTS_v2.md`, `TRAINING_PROTOCOL_v2.md`, `RISK_PROTOCOL_v2.md`), the freeze record with checkpoint and code hashes (`FREEZE_v2.json`), its amendment and the approval log. |
| `results/sealed_final/` | Sealed-test statistics (`stats_test.json`: P90 endpoints, paired cluster-bootstrap intervals), decision-level measures and the prediction log with checkpoint hashes. |
| `results/sealed_decision_ci/` | Paired intervals of the decision-level measures (computed after the test was opened). |
| `results/posthoc_20261125/` | Post hoc analyses on the sealed frames (linear fit to N, train/test independence). |
| `results/posthoc_seeds_20261203/` | Post hoc seeds 3 and 4 of L and N on the sealed test. |
| `results/development_notes/` | Plans and results of the exploratory development-set analyses (penalty, operator-level errors, structural variations, extended data). |
| `paper/` | LaTeX sources, figures, highlights and the compiled PDFs (`main.pdf` with appendices, `supplementary.pdf` with Supplementary Material S1–S7, `main_noappendix.pdf`). Main paper and supplement reference each other: build with `latexmk -pdf main.tex`, `latexmk -pdf supplementary.tex`, then `latexmk -g -pdf main.tex`. Figure scripts are in `paper/figures/`; they read the project's result files. |

## Not included

The generated bridge-frame datasets with their finite-element labels (about 5 GB), the trained checkpoints (about 15 GB) and
the per-frame prediction files (several hundred GB) exceed the repository limits. They are available from the corresponding
author on reasonable request.

## Environment

Python 3.11 with PyTorch (CUDA), NumPy, SciPy and OpenSeesPy for the FE labels. Scripts contain absolute paths of the
original machine (`/home/kewei/...`); adjust them to your setup.
