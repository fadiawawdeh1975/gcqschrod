# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Fadi Awawdeh and Remah Saleh
"""Real-axis quadrature on [0, xi_max] for the history integrals.

[0, L0]: Gauss-Jacobi with weight lambda^{-1/2};
[L0, xi_max]: geometric panels with Gauss-Legendre (factor lambda^{-1/2} kept
in the integrand).  Returns nodes x, weights w with
int_0^xi lambda^{-1/2} g dlambda ~ sum_{x_k <= xi} w_k g(x_k)  for every panel
edge xi; also returns the panel edges and, for each node, the index of the
panel edge at its right end (so truncation at an edge is a mask).
"""
import numpy as np
from scipy.special import roots_jacobi, roots_legendre


def real_axis_rule(xi_max, L0, B=1.0, n_gj=30, n_gl=30):
    L0 = min(L0, xi_max)
    u, wu = roots_jacobi(n_gj, 0.0, -0.5)
    x = [(u + 1) * L0 / 2]
    w = [wu * np.sqrt(L0 / 2)]
    edges = [L0]
    right = [np.zeros(n_gj, dtype=int)]
    if xi_max > L0:
        J = max(1, int(np.ceil(np.log(xi_max / L0) / np.log(1 + B))))
        e = L0 * (xi_max / L0) ** (np.arange(J + 1) / J)
        v, wv = roots_legendre(n_gl)
        for i, (a, b) in enumerate(zip(e[:-1], e[1:])):
            xx = (v + 1) * (b - a) / 2 + a
            x.append(xx)
            w.append(wv * (b - a) / 2 / np.sqrt(xx))
            right.append(np.full(n_gl, i + 1, dtype=int))
        edges = list(e)
    return np.concatenate(x), np.concatenate(w), np.array(edges), np.concatenate(right)
