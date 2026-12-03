# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Fadi Awawdeh and Remah Saleh
"""Reference gCQ solver: all weights from the matrix function K(D) (O(N^2))."""
import numpy as np
from . import rk, matfun, meshes
from .stepping import step_solve

s = rk.s


def solve_direct(model, t, tol_fp=1e-13, maxit=200):
    tau = np.diff(t)
    N = len(tau)
    W0, W1 = matfun.weights_full(tau, [0.0, model.d12])
    ts = meshes.stage_times(t)
    q = np.zeros((N, 2, s), dtype=complex)
    h = np.zeros((N, 2, s), dtype=complex)
    iters = np.zeros(N, dtype=int)
    for n in range(N):
        hist = np.zeros((2, s), dtype=complex)
        if n > 0:
            hist[0] = np.einsum('jab,jb->a', W0[n, :n], h[:n, 0]) + np.einsum('jab,jb->a', W1[n, :n], h[:n, 1])
            hist[1] = np.einsum('jab,jb->a', W0[n, :n], h[:n, 1]) + np.einsum('jab,jb->a', W1[n, :n], h[:n, 0])
        guess = q[n-1] if n > 0 else np.repeat(model.q0[:, None], s, axis=1)
        q[n], h[n], iters[n] = step_solve(model, ts[n], W0[n, n], W1[n, n], hist, guess, tol_fp, maxit)
    return q, iters
