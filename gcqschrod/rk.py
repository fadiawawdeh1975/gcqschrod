# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Fadi Awawdeh and Remah Saleh
"""Two-stage Radau IIA (order 3, stage order 2)."""
import numpy as np

A = np.array([[5/12, -1/12], [3/4, 1/4]])
b = np.array([3/4, 1/4])
c = np.array([1/3, 1.0])
s = 2
Ainv = np.linalg.inv(A)
one = np.ones(s)
es = np.array([0.0, 1.0])
# eigen-decomposition of A (used for fast resolvent evaluation)
muA, VA = np.linalg.eig(A)
VAinv = np.linalg.inv(VA)


def R(z):
    """Scalar stability function R(z) = 1 + z b^T (I - zA)^{-1} 1."""
    z = np.asarray(z, dtype=complex)
    return 2 * (3 + z) / (6 - 4 * z + z * z)


def Rvec(z):
    """Vector stability function (I - zA)^{-1} 1, shape z.shape + (s,)."""
    z = np.asarray(z, dtype=complex)
    # (I - zA)^{-1} = VA diag(1/(1 - z mu)) VA^{-1}
    d = 1.0 / (1.0 - z[..., None] * muA)            # (...,s)
    w = VAinv @ one                                   # (s,)
    return (d * w) @ VA.T


def stage_resolvent(z, tau):
    """tau * A (I - tau z A)^{-1}, shape z.shape + (s,s)."""
    z = np.asarray(z, dtype=complex)
    d = tau * muA / (1.0 - tau * z[..., None] * muA)  # (...,s)
    return np.einsum('ik,...k,kj->...ij', VA, d, VAinv)
