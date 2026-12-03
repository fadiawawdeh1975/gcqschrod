# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Fadi Awawdeh and Remah Saleh
"""Solution of the step equation  q + Wnn (F(q) - c) = r - hist  (two sites)."""
import numpy as np
from . import rk
s = rk.s


def step_solve(model, tn, W0nn, W1nn, hist, guess, tol=1e-13, maxit=200):
    c = model.c(tn)
    rhs = model.r(tn) - hist
    Z = np.zeros((s, s))
    if model.linear:
        V = model.coef(tn)
        Mat = np.block([[np.eye(s) + W0nn @ np.diag(V[0]), W1nn @ np.diag(V[1])],
                        [W1nn @ np.diag(V[0]), np.eye(s) + W0nn @ np.diag(V[1])]])
        b = np.concatenate([rhs[0] + W0nn @ c[0] + W1nn @ c[1],
                            rhs[1] + W0nn @ c[1] + W1nn @ c[0]])
        x = np.linalg.solve(Mat, b)
        q = x.reshape(2, s)
        h = model.F(q, tn) - c
        return q, h, 1
    # nonlinear: frozen-coefficient fixed-point iteration of [BLF2020]
    eta, sig = model.eta, model.sigma
    b = np.concatenate([rhs[0] + W0nn @ c[0] + W1nn @ c[1],
                        rhs[1] + W0nn @ c[1] + W1nn @ c[0]])
    q = guess.copy()
    for it in range(1, maxit + 1):
        V = np.reshape(eta, (-1, 1)) * np.abs(q) ** (2 * sig)
        Mat = np.block([[np.eye(s) + W0nn @ np.diag(V[0]), W1nn @ np.diag(V[1])],
                        [W1nn @ np.diag(V[0]), np.eye(s) + W0nn @ np.diag(V[1])]])
        qn = np.linalg.solve(Mat, b).reshape(2, s)
        err = np.max(np.abs(qn - q))
        q = qn
        if err < tol * max(1.0, np.max(np.abs(q))):
            break
    h = model.F(q, tn) - c
    return q, h, it
