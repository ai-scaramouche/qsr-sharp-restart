# Quantum steady states under resetting: code and data

Code and data for the paper

> Daniel Freedman, *Quantum steady states under resetting: sharp restart is optimal*, [arXiv:2612.35658](https://arxiv.org/abs/2612.35658) (2026).

The scripts reproduce every figure and every number in the paper and its Supplemental Material. All models are two qubits in discrete time, one step being $U = e^{-iH}$. Stationary states are computed exactly, as filters on the eigenphase differences of $U$, so no sum over ages is truncated.

## Requirements

Python 3 with NumPy, SciPy and Matplotlib:

```
pip install -r requirements.txt
```

Tested with Python 3.13, NumPy 2.5, SciPy 1.18 and Matplotlib 3.11.

## Quick start

The scan results are saved in `code/data/`, so the figures and the summary statistics take seconds:

```
cd code
python3 make_figs.py   # Figs. 1, 2, S1, S2, written to ../figures/
python3 summary.py     # statistics quoted in the text
```

## Full reproduction

```
cd code
python3 compute_cw.py            # Carollo-Wald scans, about 30 s
python3 compute_murauer.py all   # Murauer scans, about 6 min
python3 toy.py
python3 checks.py
python3 checks2.py
python3 check_murauer_published.py
python3 ceilings.py
python3 summary.py
python3 make_figs.py
```

`compute_cw.py` and `compute_murauer.py` overwrite the files in `code/data/`; rerunning them reproduces those files exactly.

## Contents

| File | What it computes | In the paper |
|---|---|---|
| `qsr.py` | Models, stationary states (constant reset probability, fixed period, any age law), concurrence, quantum Fisher information | Supplemental Material, Numerical method |
| `batch.py` | Vectorized stationary states and the searches over reset probabilities and periods | Supplemental Material, Numerical method |
| `toy.py` | Two-qubit example $H = J\,\sigma^x\otimes\sigma^x$: closed forms, optimum of sharp restart, reset-budget envelope | Fig. 1; End Matter |
| `compute_cw.py` | Carollo–Wald model: scan over $V$; reset-budget curves and the optimal pair of periods | Fig. 2; Table S4 |
| `compute_murauer.py` | Murauer model: $(\Omega, J)$ plane, QFI along $\Omega = 1$; 300 random two-qubit Hamiltonians | Figs. S1, S2; Two-qubit values |
| `checks.py` | Single-trajectory simulation, aperiodic waiting times, the inequality chain, non-convex example | Table S1; Validation; Non-convex example |
| `checks2.py` | Aperiodic waiting times near sharp restart; optimum of the non-convex example | Table S2; Non-convex example |
| `check_murauer_published.py` | Reproduction of the published two-qubit values of Murauer *et al.* | Table S3 |
| `ceilings.py` | Weak-field limit of the Murauer model; Hamiltonians $H_A$ and $H_B$ | Two-qubit values |
| `summary.py` | Statistics quoted in the text, from the saved scans | Letter; Supplemental Material |
| `make_figs.py` | Figures | Figs. 1, 2, S1, S2 |

Saved data (`code/data/`, NumPy `.npz`):

| File | Contents |
|---|---|
| `cw_vscan.npz` | Carollo–Wald model, 121 values of $V$: best constant rate, best fixed period, optimal period |
| `cw_budget_V1.npz`, `cw_budget_V2.npz` | Carollo–Wald model at $V = 1, 2$: fixed periods, constant rates, reset-budget envelope, schedule values |
| `murauer_plane.npz` | Murauer model on a $120\times200$ grid of $(\Omega, J)$: best constant rate, best fixed period, optimal period |
| `murauer_line.npz` | Murauer model along $\Omega = 1$, 400 values of $J$: concurrence and QFI, best constant rate and best fixed period |
| `random_two_qubit.npz` | 300 random two-qubit Hamiltonians: best constant rate and best fixed period |

## Conventions

From age $s-1$ the next step resets with probability $r(s)$; otherwise it applies $U$ and the age becomes $s$. The stationary age law is $w_a = S(a)/\mathbb{E}[N]$, with $S(a)$ the probability that a cycle lasts more than $a$ steps. See the docstring of `qsr.py`.

## AI assistance

The code was written with AI assistance (Claude, Anthropic); see the AI use disclosure in the paper.

## License

MIT; see `LICENSE`. To cite this code, use GitHub's "Cite this repository" button, which reads `CITATION.cff`.
