# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Fadi Awawdeh and Remah Saleh
"""Adaptive local window and truncation point.

For the history weights (steps j < H) the contour is deformed into the two
banks of the cut on [-xi, 0] (kept: real-axis quadrature) and the line
Re z = -xi (discarded).  On that line the integrand is bounded by
  |K(z,d)| ||Rvec(tau_n z)|| prod_{l=H}^{n-1} |R(tau_l z)| |y_H(z)|,
and |y_H(z)| <= C T ||h||_inf by A-stability.  For each candidate xi (a panel
edge of the real-axis rule) we find the largest H with
  B(n,H;xi) = (1/2pi) int |K(-xi+iy,d)| ||Rvec(tau_n z)|| prod |R(tau_l z)| dy <= tol,
and use the candidate giving the largest H (shortest window).
"""
import numpy as np
from . import rk, kernel


class WindowRule:
    def __init__(self, xis, d, tol, tau_min, ny=400):
        self.xis, self.d, self.tol = np.asarray(xis), d, tol
        self.z, self.base = [], []
        for xi in self.xis:
            ymax = 1e6 / tau_min + 1e3 * xi
            ya = np.geomspace(1e-6 * xi, ymax, ny)
            y = np.concatenate([-ya[::-1], ya])
            dy = np.gradient(y)
            z = -xi + 1j * y
            base = np.maximum(np.abs(kernel.K(z, d)), np.abs(kernel.K(z, 0.0))) * np.abs(dy) / (2 * np.pi)
            self.z.append(z)
            self.base.append(base)

    def _H_for(self, i, tau, n, Hprev):
        z = self.z[i]
        acc = self.base[i] * np.linalg.norm(rk.Rvec(tau[n] * z), axis=-1)
        H = n
        while H > Hprev:
            if acc.sum() <= self.tol:
                return H
            H -= 1
            acc = acc * np.abs(rk.R(tau[H] * z))
        return Hprev

    def choose(self, tau, n, Hprev):
        """Return (H, index of xi).  History = steps < H; window = steps H..n."""
        best_H, best_i = Hprev, 0
        for i in range(len(self.xis)):
            H = self._H_for(i, tau, n, max(Hprev, best_H))
            if H > best_H:
                best_H, best_i = H, i
        return best_H, best_i
