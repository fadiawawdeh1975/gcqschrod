# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Fadi Awawdeh and Remah Saleh
"""Quick checks (about one minute):
1. reference gCQ weights converge with order 3 for f(s)=s at the final time;
2. the exact two-delta solution satisfies the Volterra system;
3. the fast solver agrees with the reference solver;
4. second-order correction + graded mesh gives order 3 for the linear problem.
Run:  pytest   (or: python tests/test_basic.py)
"""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scipy.integrate import quad
from gcqschrod import kernel, meshes, matfun, problems, model, direct, fast


def test_weights_order():
    T, d = 2.0, 0.0
    errs = []
    for N in [16, 32, 64]:
        t = meshes.graded_mesh(T, N, 2.0)
        W = matfun.weights_full(np.diff(t), [d])[0]
        U = np.einsum('njab,jb->na', W, meshes.stage_times(t))
        ex = 1j * (4j * np.pi) ** -0.5 * (4 / 3) * T ** 1.5
        errs.append(abs(U[-1, -1] - ex))
    rates = np.log2(np.array(errs[:-1]) / np.array(errs[1:]))
    print('weights: rates', np.round(rates, 2)); assert rates[-1] > 2.8


def test_exact_solution_satisfies_volterra():
    td = problems.TwoDelta(-0.5, 3.0); al, be = 0.1, np.sqrt(0.99); eta, d = td.eta, 6.0
    def q(s, w): return problems.exact_twodelta(td, al, be, s)[w]
    def dq(s, w):
        x = -td.a if w == 0 else td.a
        return 1j*td.lf*al*td.phi_f(x)*np.exp(1j*td.lf*s) + 1j*td.le*be*td.phi_e(x)*np.exp(1j*td.le*s)
    def conv(t, dd, w):
        F = lambda u: kernel.k_primitive(np.array([u]), dd)[0]
        g = lambda u: F(u) * dq(t - u, w)
        return F(t)*q(0, w) + quad(lambda u: g(u).real, 0, t, limit=500)[0] + 1j*quad(lambda u: g(u).imag, 0, t, limit=500)[0]
    t = 2.0
    pm, pp = problems.free_evolution_twodelta(td, al, be, np.array([t]))
    res = abs(q(t, 0) + eta*(conv(t, 0, 0) + conv(t, d, 1)) - pm[0])
    print('Volterra residual of exact solution:', f'{res:.1e}'); assert res < 1e-7


def test_fast_vs_direct_and_order():
    m = model.twodelta_model(0.0, order=2)
    t = meshes.graded_mesh(50.0, 128, 2.0)
    qd, _ = direct.solve_direct(m, t)
    qf, info = fast.solve_fast(m, t, xi=100.0, tol_w=1e-11)
    diff = np.max(np.abs(qf - qd)); print('fast vs direct:', f'{diff:.1e}'); assert diff < 1e-10
    errs = []
    for N in [32, 64, 128]:
        t = meshes.graded_mesh(10.0, N, 2.0)
        q, _ = fast.solve_fast(m, t, xi=100.0, tol_w=1e-11)
        errs.append(np.max(np.abs(q[:, :, -1].T - m.exact(t[1:]))))
    rates = np.log2(np.array(errs[:-1]) / np.array(errs[1:]))
    print('linear two-delta on [0,10], gamma=2, 2nd-order correction: rates', np.round(rates, 2)); assert rates[-1] > 2.8


def test_compatible_nonlinear_order():
    m = model.twodelta_model(0.5, order=2, normalization='site')
    T = 2.0
    qr, _ = direct.solve_direct(m, meshes.graded_mesh(T, 256, 2.0))
    errs = []
    for N in [32, 64]:
        q, _ = direct.solve_direct(m, meshes.graded_mesh(T, N, 2.0))
        errs.append(np.max(np.abs(q[:, :, -1] - qr[256//N-1::256//N, :, -1])))
    rate = np.log2(errs[0] / errs[1])
    print('compatible nonlinear, 2nd-order correction: rate', round(rate, 2)); assert rate > 2.7


if __name__ == '__main__':
    test_weights_order(); test_exact_solution_satisfies_volterra(); test_fast_vs_direct_and_order()
    test_compatible_nonlinear_order()
    print('all checks passed')
