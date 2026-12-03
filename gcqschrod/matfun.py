# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Fadi Awawdeh and Remah Saleh
"""Reference gCQ weights via the operational calculus of Lopez-Fernandez & Sauter.

For a mesh 0=t_0<...<t_N with steps tau_n, the Runge--Kutta discrete derivative
D (size sN x sN) is block lower bidiagonal with
    D_{nn}     = (tau_n A)^{-1},
    D_{n,n-1}  = -(tau_n A)^{-1} 1 e_s^T .
The gCQ approximation of u = k * f at the stages is U = K(D) f, so the weight
W_{n,j} is the (n,j) block of K(D).  Because D is block lower triangular, the
block of K(D) for a contiguous range of indices equals K applied to the
corresponding principal submatrix.

K(M,d) = (1/2) X^{-1} expm(-d X),  X = e^{-i pi/4} sqrtm(M)  (principal sqrt).
"""
import numpy as np
from scipy.linalg import sqrtm, expm, solve
from .rk import Ainv, one, es, s


def discrete_derivative(tau):
    """Block lower bidiagonal discrete derivative for steps tau (length m)."""
    m = len(tau)
    D = np.zeros((s * m, s * m))
    E = np.outer(one, es)
    for n in range(m):
        Bn = Ainv / tau[n]
        D[s*n:s*n+s, s*n:s*n+s] = Bn
        if n > 0:
            D[s*n:s*n+s, s*(n-1):s*n] = -Bn @ E
    return D


def K_of_matrix(M, ds):
    """Return [K(M,d) for d in ds] using a single sqrtm."""
    X = np.exp(-1j * np.pi / 4) * sqrtm(M.astype(complex))
    Xinv = solve(X, np.eye(X.shape[0]))
    out = []
    for d in ds:
        if d == 0:
            out.append(0.5 * Xinv)
        else:
            out.append(0.5 * Xinv @ expm(-d * X))
    return out


def weights_full(tau, ds):
    """All weights: list over d of arrays W[n,j] (s x s), j<=n, shape (N,N,s,s)."""
    N = len(tau)
    D = discrete_derivative(tau)
    Ks = K_of_matrix(D, ds)
    out = []
    for KM in Ks:
        W = KM.reshape(N, s, N, s).transpose(0, 2, 1, 3)
        out.append(W)
    return out


def weights_window(tau_win, ds):
    """Weights for a window of consecutive steps: last block row only.

    Returns list over d of arrays of shape (m, s, s): W_{n, n-m+1+i}, i=0..m-1,
    where n is the last step of the window.
    """
    m = len(tau_win)
    D = discrete_derivative(tau_win)
    Ks = K_of_matrix(D, ds)
    out = []
    for KM in Ks:
        row = KM[s*(m-1):, :]                      # (s, s m)
        out.append(row.reshape(s, m, s).transpose(1, 0, 2))
    return out
