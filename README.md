# gcqschrod

Runge–Kutta **generalized convolution quadrature (gCQ) on graded meshes** for
the one-dimensional Schrödinger equation with point interactions, in a
reference form and a fast and oblivious form.

This repository accompanies the article

> F. Awawdeh and R. Saleh, *Fast Oblivious Convolution Quadrature on Graded
> Meshes for Schrödinger Equations with Point Interactions* (submitted).

and contains the code, the scripts and the data needed to reproduce every
table and figure of its numerical section.

## The problem

For two point interactions at $x_{1,2}=\mp a$, the Schrödinger equation
$\mathrm{i}\psi_t=-\psi_{xx}+\sum_m V_m\,\delta(x-x_m)\,\psi$ reduces to a
Volterra system for $q_j(t)=\psi(t,x_j)$,

$$
q_j(t)+\int_0^t\bigl[k(t-s,0)\,h_j(s)+k(t-s,2a)\,h_{3-j}(s)\bigr]\,\mathrm{d}s=r_j(t),
\qquad k(t,d)=\mathrm{i}(4\pi\mathrm{i}t)^{-1/2}\mathrm{e}^{\mathrm{i}d^2/(4t)},
$$

with $h_m$ the corrected coupling term. The self-interaction kernel
($d=0$) is sectorial; the cross-interaction kernel ($d>0$) is not.

## What is implemented

* **Reference gCQ**: the weights $W_{n,j}$ are the blocks of $K(\mathbf D,d)$,
  where $\mathbf D$ is the Radau IIA discrete derivative on the mesh and
  $K(z,d)$ the Laplace transform of the kernel; no contour quadrature is
  needed, and both kernels are handled exactly.
* **Fast and oblivious gCQ on arbitrary meshes**: truncated real-axis
  quadrature for the history (one scalar recursion per site), an adaptive
  local window chosen from a computable bound on the discarded contour
  integral, and exact local weights from matrix functions on blocks of steps.
* **Initial corrections** of first and second order, with closed forms of
  $\int_0^t k(s,d)\,\mathrm ds$ and $\int_0^t k(t-s,d)\,s\,\mathrm ds$.
* Linear problems (time-harmonic correction) and the nonlinear coupling
  $V_m=\eta|q_m|^{2\sigma}$ (frozen-coefficient fixed-point iteration).
* Test problems: the two-bound-state datum with exact solution, and the
  validation example of Banjai and López-Fernández.

## Installation

Python 3.10 or later.

```bash
git clone https://github.com/fadiawawdeh1975/gcqschrod.git
cd gcqschrod
pip install -e ".[figures,test]"
```

## Quick start

```python
from gcqschrod import model, meshes, fast

m = model.twodelta_model(sigma=0.0, order=2)        # linear two-delta problem, exact solution known
t = meshes.graded_mesh(T=500.0, N=1024, gamma=2.0)  # t_n = T (n/N)^gamma
q, info = fast.solve_fast(m, t, xi=100.0, tol_w=1e-11)

# q[n, j, -1] approximates q_j(t_{n+1}) at site j = 0 (x = -a) and j = 1 (x = +a)
err = abs(q[:, :, -1].T - m.exact(t[1:])).max()
print(f"max error {err:.2e}, mean window {info['window'].mean():.1f}")
```

Nonlinear runs use `model.twodelta_model(sigma=0.5)`; with
`normalization='site'` the interaction strengths are chosen per site so that
the datum is compatible with the interface conditions at $t=0$, and
`order=2` selects the second-order initial correction. Meshes that are
graded near $t=0$ and uniform afterwards (recommended for long times) are
available as `meshes.composite_mesh`.
The reference solver `direct.solve_direct(m, t)` has the same interface and
needs $O(N^2)$ memory.

## Tests

```bash
pytest
```

The tests (about one minute) check the order of the reference weights, that
the exact two-delta solution satisfies the Volterra system, that the fast
and the reference solver agree, and that the second-order correction with
$\gamma=2$ gives order three.

## Reproducing the article

```bash
sh experiments/run_all.sh                      # about 1.5 hours on two cores
python experiments/make_figures.py validation linear timing nonlinear
```

Each script writes `results/<name>.json`. The results used in the article
are included, so the figures can be regenerated without rerunning the
experiments.

| Script | Content in the article |
| --- | --- |
| `exp2_linear.py` | fast vs. reference solver (Table 1), beating (Figure 2) |
| `exp0_convolution.py` | single self-/cross-interaction convolutions (Table 2) |
| `exp1_validation.py` | validation example (Figure 1) |
| `exp2b_initial.py` | linear problem on the initial layer (Table 3) |
| `exp6_composite.py` | uniform, graded and composite meshes (Table 4) |
| `exp4_timing.py` | cost (Figure 3) |
| `exp7_compatible.py` | nonlinear problem, orders for both normalizations (Table 5) |
| `exp8_compatible_long.py`, `exp9_sigma09_compatible.py` | nonlinear long-time runs (Table 6, Figure 4) |

`exp3_nonlinear.py`, `exp3b_sigma09.py` and `exp5_spectral.py` reproduce
supplementary computations with the normalization of Banjai and
López-Fernández and the spectral quantities of the two-delta Hamiltonian;
they are not needed for the article.

## Repository layout

```
gcqschrod/        the package
  rk.py           Radau IIA data and stability functions
  kernel.py       kernel, Laplace transform, real-axis density, closed-form moments
  meshes.py       graded and composite meshes
  matfun.py       gCQ weights as matrix functions of the discrete derivative
  problems.py     two-delta bound states, exact solution, free evolution; validation example
  model.py        problem definitions with first- or second-order correction
  stepping.py     step equation (linear solve or fixed-point iteration)
  direct.py       reference solver
  quadrature.py   real-axis quadrature on [0, xi]
  window.py       adaptive local window
  fast.py         fast and oblivious solver
tests/            pytest tests
experiments/      scripts for the article; run_all.sh
results/          JSON results used in the article
figures/          figures of the article (PDF)
```

## Acknowledgement and license

The treatment of the non-sectorial cross-interaction kernel, the real-axis
quadrature and the free evolution of the two-bound-state datum follow the
MATLAB code of L. Banjai and M. López-Fernández for uniform steps,
[fastCQSchroedinger](https://github.com/lehelb/fastCQSchroedinger) (GPL-3.0),
accompanying *Numerical approximation of the Schrödinger equation with
concentrated potential*, J. Comput. Phys. 405 (2020) 109155. The function
`problems.free_evolution_twodelta` is a port of their `freesol.m`.

This code is distributed under the GNU General Public License v3.0 or later;
see [LICENSE](LICENSE). If you use it, please cite the article above
(see also [CITATION.cff](CITATION.cff)).
