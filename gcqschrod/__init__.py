# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Fadi Awawdeh and Remah Saleh
"""Runge--Kutta generalized convolution quadrature (gCQ) on graded meshes
for the 1D Schroedinger equation with point interactions.

Modules
-------
rk          Radau IIA data and stability functions
kernel      Laplace transform K(z,d), real-axis density G(lambda,d)
meshes      graded meshes
matfun      reference gCQ weights as blocks of K(discrete derivative)
problems    test problems (data, exact solutions, free evolution)
direct      reference O(N^2) gCQ solvers (linear / nonlinear)
fast        fast and oblivious gCQ solver (adaptive local window +
            truncated real-axis history quadrature)
"""
