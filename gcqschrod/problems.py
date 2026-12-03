# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Fadi Awawdeh and Remah Saleh
"""Test problems.

Conventions: (1/i) psi_t = (d_xx - sum_m V_m delta(x-x_m)) psi, i.e.
i psi_t = -psi_xx + sum_m V_m delta(x-x_m) psi;  V_m < 0 is attractive.
Volterra system: q_j(t) + sum_m int_0^t k(t-s,d_jm) V_m(s) q_m(s) ds = phi(t,x_j),
with phi the free evolution of psi_0.
"""
import numpy as np
from scipy.optimize import brentq
from scipy.special import erf


# ---------------------------------------------------------------- two deltas
class TwoDelta:
    """Bound states of H = -d_xx + eta (delta(x-a) + delta(x+a)), eta < -1/a."""

    def __init__(self, eta=-0.5, a=3.0):
        self.eta, self.a = eta, a
        self.kf = brentq(lambda k: -2*k/(1+np.exp(-2*k*a)) - eta, 1e-12, 100)
        self.ke = brentq(lambda k: -2*k/(1-np.exp(-2*k*a)) - eta, 1e-12, 100)
        self.lf, self.le = self.kf**2, self.ke**2
        # Phi_f = Nf (g(x-a)+g(x+a)), Phi_e = Ne (g(x+a)-g(x-a)), g = e^{-k|x|}/(2k)
        self.Nf = 1 / np.sqrt(self._norm2(self.kf, +1))
        self.Ne = 1 / np.sqrt(self._norm2(self.ke, -1))

    def _norm2(self, k, sgn):
        a = self.a
        # int (g(x-a) + sgn g(x+a))^2 dx, g = e^{-k|x|}/(2k)
        # int g^2 = 1/(4k^3);  int g(x-a) g(x+a) = (1+2ka) e^{-2ka}/(4k^3)
        return (2 + 2*sgn*(1 + 2*k*a)*np.exp(-2*k*a)) / (4*k**3)

    def phi_f(self, x):
        k, a = self.kf, self.a
        return self.Nf*(np.exp(-k*abs(x-a)) + np.exp(-k*abs(x+a)))/(2*k)

    def phi_e(self, x):
        k, a = self.ke, self.a
        return self.Ne*(np.exp(-k*abs(x+a)) - np.exp(-k*abs(x-a)))/(2*k)


def free_evolution_twodelta(td, alpha, beta, t):
    """phi(t, -a), phi(t, +a) for psi_0 = alpha Phi_f + beta Phi_e.

    Python port of freesol.m from the fastCQSchroedinger code of L. Banjai and
    M. Lopez-Fernandez (https://github.com/lehelb/fastCQSchroedinger, GPL-3.0)."""
    a = td.a
    t = np.asarray(t, dtype=float)

    def IA(la, t):
        return np.pi/np.sqrt(la)*np.exp(1j*la*t)*(1 - erf(np.sqrt(1j*la*t)))

    def IB(la, t):
        with np.errstate(divide='ignore', invalid='ignore'):
            r = a/np.sqrt(1j*t)
        return np.pi/(2*np.sqrt(la))*np.exp(1j*la*t)*(
            np.exp(2*a*np.sqrt(la))*(1 - erf(np.sqrt(1j*la*t) + r))
            + np.exp(-2*a*np.sqrt(la))*(1 - erf(np.sqrt(1j*la*t) - r)))
    Nf, Ne, lf, le = td.Nf, td.Ne, td.lf, td.le
    Af, Bf, Ae, Be = IA(lf, t), IB(lf, t), IA(le, t), IB(le, t)
    pm = (alpha*Nf*(Af + Bf) + beta*Ne*(Ae - Be))/(2*np.pi)
    pp = (alpha*Nf*(Af + Bf) - beta*Ne*(Ae - Be))/(2*np.pi)
    return pm, pp


def exact_twodelta(td, alpha, beta, t):
    """Exact q(t) at x=-a and x=+a for the linear problem (V = eta)."""
    t = np.asarray(t, dtype=float)
    qm = alpha*td.phi_f(-td.a)*np.exp(1j*td.lf*t) + beta*td.phi_e(-td.a)*np.exp(1j*td.le*t)
    qp = alpha*td.phi_f(td.a)*np.exp(1j*td.lf*t) + beta*td.phi_e(td.a)*np.exp(1j*td.le*t)
    return qm, qp


# ------------------------------------------------- BLF linear validation test
class BLFLinear:
    """Example of [BLF2020, fastCQSchroedinger/linear_example]: x = -1, 1,
    psi_0 the bound state of V = -c at both sites (omega = 1), and
    V_1(t) = -c(1+sin t), V_2(t) = -c(1-sin t) for t > 0."""
    def __init__(self):
        self.c = 1 + np.tanh(1)
        self.x = np.array([-1.0, 1.0])
        self.omega = 1.0
        self.Vbar = np.array([-self.c, -self.c])

    def psi0(self, x):
        x = np.asarray(x, dtype=float)
        return np.where(abs(x) <= 1, np.cosh(x)/np.cosh(1), np.exp(1-abs(x)))

    def V(self, t):
        return np.stack([-self.c*(1+np.sin(t)), -self.c*(1-np.sin(t))])
