# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Fadi Awawdeh and Remah Saleh
"""Problem specification shared by the direct and fast solvers.

Two-site Volterra system (j = 1, 2; other(j) = 3 - j):
    q_j(t) + int_0^t [k(t-s,0) h_j(s) + k(t-s,d12) h_other(s)] ds = r_j(t),
    h_m(s) = F_m(s, q_m(s)) - c_m(s).
The correction c_m is chosen so that h_m vanishes at s = 0 to first order
(order=1: h_m = O(s)) or to second order (order=2: h_m = O(s^2) for smooth,
compatible data). Its polynomial part c0 + c1 s is convolved with k exactly:
    int_0^t k(t-s,d) (c0 + c1 s) ds = c0 F(t,d) + c1 F2(t,d).
"""
import numpy as np
from . import kernel, problems


class Model:
    pass


def _poly_correction(t, d12, c0, c1):
    """(2,len(t)) array: sum_m int k(t-s,d_jm)(c0_m + c1_m s) ds."""
    F0, Fd = kernel.k_primitive(t, 0.0), kernel.k_primitive(t, d12)
    G0, Gd = kernel.k_conv_linear(t, 0.0), kernel.k_conv_linear(t, d12)
    return np.stack([c0[0]*F0 + c0[1]*Fd + c1[0]*G0 + c1[1]*Gd,
                     c0[1]*F0 + c0[0]*Fd + c1[1]*G0 + c1[0]*Gd])


def blf_linear_model(order=1):
    """Linear validation example of [BLF2020] with the time-harmonic correction;
    order=2 additionally subtracts V_m'(0) psi_0(x_m) s."""
    p = problems.BLFLinear()
    m = Model()
    m.name = f'BLF linear example (correction order {order})'
    m.d12 = abs(p.x[1] - p.x[0])
    m.linear = True
    psi0x = p.psi0(p.x)
    dV0 = np.array([-p.c, p.c])                         # V_m'(0)
    c1 = dV0 * psi0x if order == 2 else np.zeros(2)
    m.coef = lambda t: p.V(t)
    m.c = lambda t: (p.Vbar*psi0x)[:, None]*np.exp(1j*p.omega*t)[None, :] + c1[:, None]*t[None, :]
    m.r = lambda t: psi0x[:, None]*np.exp(1j*p.omega*t)[None, :] - _poly_correction(t, m.d12, np.zeros(2), c1)
    m.q0 = psi0x.astype(complex)
    m.F = lambda q, t: p.V(t) * q
    return m


def twodelta_model(sigma=0.0, eta=None, a=3.0, eta_lin=-0.5,
                   alpha=np.sqrt(0.01), beta=np.sqrt(0.99), order=1,
                   normalization='mean'):
    """psi_0 = alpha Phi_f + beta Phi_e (bound states of the linear problem with
    coupling eta_lin); coupling V_m = eta_m |q_m|^{2 sigma}.

    If eta is None it is chosen by `normalization`:
      'mean' : one strength for both sites, as in [BLF2020]:
               eta (|psi0(a)|^{2s} + |psi0(-a)|^{2s}) = 2 eta_lin;
      'site' : per-site strengths eta_m = eta_lin / |psi0(x_m)|^{2s}, so that both
               initial effective couplings equal eta_lin and psi_0 satisfies the
               interface conditions at t = 0 (compatible data).
    order=2 uses q'(0) = i psi_0''(x_m) (valid for compatible data)."""
    td = problems.TwoDelta(eta_lin, a)
    qm0, qp0 = problems.exact_twodelta(td, alpha, beta, 0.0)
    q0 = np.array([qm0, qp0], dtype=complex)
    if eta is None:
        if normalization == 'site':
            eta = eta_lin/np.abs(q0)**(2*sigma)
        else:
            eta = 2*eta_lin/np.sum(np.abs(q0)**(2*sigma))
    eta = np.broadcast_to(np.asarray(eta, dtype=float), (2,)).copy()
    m = Model()
    m.name = f'two-delta, sigma={sigma}, correction order {order}, eta={np.round(eta, 4)}'
    m.td, m.alpha, m.beta = td, alpha, beta
    m.sigma, m.eta, m.d12 = sigma, eta, 2*a
    m.q0 = q0
    xs = np.array([-a, a])
    dq0 = 1j*(alpha*td.lf*td.phi_f(xs) + beta*td.le*td.phi_e(xs))   # q'(0)
    g0 = np.abs(q0)**(2*sigma)*q0
    if order == 2:
        # d/ds |q|^{2s} q at s=0 = |q0|^{2s} q' + 2s |q0|^{2s-2} q0 Re(conj(q0) q')
        dg0 = np.abs(q0)**(2*sigma)*dq0 + 2*sigma*np.abs(q0)**(2*sigma-2)*q0*np.real(np.conj(q0)*dq0)
        c1 = eta*dg0
    else:
        c1 = np.zeros(2, dtype=complex)
    c0 = eta*g0
    m.linear = (sigma == 0)
    m.coef = lambda t: np.repeat(eta[:, None], len(t), axis=1).astype(complex)
    m.F = lambda q, t: eta[:, None]*np.abs(q)**(2*sigma)*q
    m.c = lambda t: c0[:, None] + c1[:, None]*t[None, :]

    def r(t):
        pm, pp = problems.free_evolution_twodelta(td, alpha, beta, t)
        return np.stack([pm, pp]) - _poly_correction(t, m.d12, c0, c1)
    m.r = r
    m.exact = (lambda t: np.stack(problems.exact_twodelta(td, alpha, beta, t))) if m.linear else None
    return m
