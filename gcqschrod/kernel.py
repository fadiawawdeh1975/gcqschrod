# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Fadi Awawdeh and Remah Saleh
"""Kernel of the 1D Schroedinger point-interaction problem.

k(t,d) = i (4 pi i t)^{-1/2} exp(i d^2/(4t))   (Green's function of (1/i)d_t - d_xx)
K(z,d) = exp(-d sqrt(z/i)) / (2 sqrt(z/i)),     sqrt(z/i) := e^{-i pi/4} sqrt(z)
G(l,d) = (K(l e^{-i pi},d) - K(l e^{i pi},d)) / (2 pi i)
       = e^{i pi/4} cosh(d e^{i pi/4} sqrt(l)) / (2 pi sqrt(l))
"""
import numpy as np
from scipy.special import erf

E4 = np.exp(1j * np.pi / 4)


def k_time(t, d):
    t = np.asarray(t, dtype=float)
    return 1j * (4j * np.pi * t) ** -0.5 * np.exp(1j * d * d / (4 * t))


def K(z, d):
    z = np.asarray(z, dtype=complex)
    w = np.sqrt(z) / E4
    return np.exp(-d * w) / (2 * w)


def G(lam, d):
    lam = np.asarray(lam, dtype=float)
    return E4 * np.cosh(d * E4 * np.sqrt(lam)) / (2 * np.pi * np.sqrt(lam))


def k_primitive(t, d):
    """int_0^t k(s,d) ds  (closed form, used for the initial-value correction)."""
    t = np.asarray(t, dtype=float)
    out = np.zeros(t.shape, dtype=complex)
    pos = t > 0
    tt = t[pos]
    if d == 0:
        out[pos] = E4 * np.sqrt(tt / np.pi)
    else:
        out[pos] = (E4 / (2 * np.sqrt(np.pi))) * (
            2 * np.sqrt(tt) * np.exp(1j * d * d / (4 * tt))
            + np.exp(3j * np.pi / 4) * np.sqrt(np.pi) * d
            * erf(np.exp(3j * np.pi / 4) * d / np.sqrt(4 * tt))
            - np.exp(-1j * np.pi / 4) * np.sqrt(np.pi) * d)
    return out


def k_moment1(t, d):
    """J(t,d) = int_0^t u k(u,d) du.
    With beta = d^2/4 and c0 = i (4 pi i)^{-1/2}:
    J = (2/3) [c0 t^{3/2} e^{i beta/t} + i beta F(t,d)],  F = k_primitive."""
    t = np.asarray(t, dtype=float)
    c0 = 1j * (4j * np.pi) ** -0.5
    beta = d * d / 4
    out = np.zeros(t.shape, dtype=complex)
    pos = t > 0
    tt = t[pos]
    out[pos] = (2 / 3) * (c0 * tt ** 1.5 * np.exp(1j * beta / tt)
                          + 1j * beta * k_primitive(tt, d))
    return out


def k_conv_linear(t, d):
    """int_0^t k(t-s,d) s ds = t F(t,d) - J(t,d)."""
    t = np.asarray(t, dtype=float)
    return t * k_primitive(t, d) - k_moment1(t, d)
