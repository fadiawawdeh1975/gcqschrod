# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Fadi Awawdeh and Remah Saleh
"""Errors on the initial interval [0,10] (two-delta linear, exact solution)."""
import numpy as np
from common import *
from gcqschrod import model, fast, direct, meshes
T = 10.0
Ns = [32, 64, 128, 256, 512, 1024]
m = {1: model.twodelta_model(0.0, order=1), 2: model.twodelta_model(0.0, order=2)}
conv = {}
for (gamma, order) in [(1.0, 1), (2.0, 1), (3.0, 1), (1.0, 2), (1.5, 2), (2.0, 2), (2.5, 2)]:
    errs = []
    for N in Ns:
        t = meshes.graded_mesh(T, N, gamma)
        q, _ = direct.solve_direct(m[order], t)
        errs.append(np.max(np.abs(q[:, :, -1].T - m[order].exact(t[1:]))))
    conv[f'{gamma}_{order}'] = errs
    e = np.array(errs); print(gamma, order, e, np.round(np.log2(e[:-1]/e[1:]), 2), flush=True)
save('exp2b', dict(N=Ns, errs=conv))
