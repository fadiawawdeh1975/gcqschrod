# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Fadi Awawdeh and Remah Saleh
"""Fast and oblivious gCQ on general (graded) meshes for the two-site system.

History (steps < H):  real-axis quadrature on [0, xi] of
    int G(l,d) Rvec(-tau_n l) prod_{l'=H}^{n-1} R(-tau_l' l) y_H(l) dl,
with the oblivious scalar recursion
    y_{k+1}(l) = R(-tau_k l) y_k(l) + tau_k b^T (I + tau_k l A)^{-1} h_k .
Window (steps H..n): exact weights from K(D_window) (matfun.weights_window).
H = H(n) is chosen by window.WindowRule; it is non-decreasing in n.
"""
import numpy as np, time
from . import rk, kernel, matfun, meshes, quadrature
from .window import WindowRule
from .stepping import step_solve

s = rk.s


def _bT_resolvent(tau, lam):
    """Row vectors tau b^T (I + tau lam A)^{-1}, shape (len(lam), s)."""
    d = tau / (1.0 + tau * lam[:, None] * rk.muA[None, :])          # (Q,s)
    return (rk.b @ rk.VA)[None, :] * d @ rk.VAinv


def solve_fast(model, t, xi_max=None, xi_min=10.0, tol_w=1e-10, B=1.0, n_gj=30, n_gl=30,
               tol_fp=1e-13, maxit=200, verbose=False, xi=None):
    tau = np.diff(t)
    N = len(tau)
    T = t[-1]
    d = model.d12
    if xi is not None:                       # fixed truncation point
        xi_max, xi_min = xi, xi
    if xi_max is None:
        # keep exp(d sqrt(xi/2)) moderate: d sqrt(xi_max/2) <= 150
        xi_max = min(2 * (150.0 / max(d, 1e-12)) ** 2, 1e6)
    lam, wq, edges, right = quadrature.real_axis_rule(xi_max, 1.0 / T, B, n_gj, n_gl)
    sl = np.sqrt(lam)
    G0 = wq * sl * kernel.G(lam, 0.0)
    Gd = wq * sl * kernel.G(lam, d)
    cand = np.where(edges >= min(xi_min, edges[-1]) * (1 - 1e-12))[0]
    rule = WindowRule(edges[cand], d, tol_w, tau.min())
    xi_used = np.zeros(N)
    ts = meshes.stage_times(t)
    q = np.zeros((N, 2, s), dtype=complex)
    h = np.zeros((N, 2, s), dtype=complex)     # only window entries are needed;
    iters = np.zeros(N, dtype=int)              # kept here for convenience
    win = np.zeros(N, dtype=int)
    y = np.zeros((2, len(lam)), dtype=complex)
    Hcur = 0
    blk_a, blk_b, KM0, KMd = -1, -2, None, None
    nblocks = 0
    t0 = time.time()
    for n in range(N):
        H, ic = rule.choose(tau, n, Hcur)
        mask = right <= cand[ic]                 # nodes in [0, xi_n]
        xi_used[n] = edges[cand[ic]]
        for k in range(Hcur, H):                # advance oblivious history
            Rk = rk.R(-tau[k] * lam)
            bt = _bT_resolvent(tau[k], lam)    # (Q,s)
            y = Rk[None, :] * y + np.einsum('qs,ms->mq', bt, h[k])
        Hcur = H
        win[n] = n - H + 1
        hist = np.zeros((2, s), dtype=complex)
        if H > 0:
            P = np.ones(len(lam), dtype=complex)
            for k in range(H, n):
                P *= rk.R(-tau[k] * lam)
            Rv = rk.Rvec(-tau[n] * lam)          # (Q,s)
            a0 = G0 * P * mask
            ad = Gd * P * mask
            hist[0] = (a0 * y[0] + ad * y[1]) @ Rv
            hist[1] = (a0 * y[1] + ad * y[0]) @ Rv
        # local weights: rows of K(D) on a block [blk_a, blk_b] containing [H, n]
        if not (blk_a <= H and n <= blk_b):
            w = n - H + 1
            blk_a, blk_b = H, min(N - 1, H + max(2 * w, w + 32))
            KM0, KMd = matfun.K_of_matrix(matfun.discrete_derivative(tau[blk_a:blk_b + 1]), [0.0, d])
            nblocks += 1
        r0 = s * (n - blk_a)
        c0, c1 = s * (H - blk_a), s * (n - blk_a + 1)
        row0 = KM0[r0:r0 + s, c0:c1].reshape(s, -1, s).transpose(1, 0, 2)   # (w,s,s)
        rowd = KMd[r0:r0 + s, c0:c1].reshape(s, -1, s).transpose(1, 0, 2)
        Wl0, Wld = row0, rowd
        if n > H:
            hl = h[H:n]                                            # (w-1,2,s)
            hist[0] += np.einsum('jab,jb->a', Wl0[:-1], hl[:, 0]) + np.einsum('jab,jb->a', Wld[:-1], hl[:, 1])
            hist[1] += np.einsum('jab,jb->a', Wl0[:-1], hl[:, 1]) + np.einsum('jab,jb->a', Wld[:-1], hl[:, 0])
        guess = q[n - 1] if n > 0 else np.repeat(model.q0[:, None], s, axis=1)
        q[n], h[n], iters[n] = step_solve(model, ts[n], Wl0[-1], Wld[-1], hist, guess, tol_fp, maxit)
    info = dict(window=win, nodes=len(lam), xi=xi_used, time=time.time() - t0, iters=iters,
                nblocks=nblocks)
    return q, info
