# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Fadi Awawdeh and Remah Saleh
"""Linear validation example of [BLF2020] on [0,40]."""
import numpy as np, time
from common import *
from gcqschrod import model, fast, meshes
T = 40.0
out = {}
# trajectories: graded gamma=2 N=256 (order 2) vs uniform CQ h=0.1 (order 1, as in BLF)
m2, m1 = model.blf_linear_model(order=2), model.blf_linear_model(order=1)
t = meshes.graded_mesh(T, 256, 2.0); q, info = fast.solve_fast(m2, t, xi=XI, tol_w=TOLW)
out['graded'] = dict(t=t[1:], absq=np.abs(q[:, :, -1]))
t = meshes.graded_mesh(T, 400, 1.0); q, info = fast.solve_fast(m1, t, xi=XI, tol_w=TOLW)
out['uniform'] = dict(t=t[1:], absq=np.abs(q[:, :, -1]))
# convergence: self-convergence against N_ref = 8192 on the same mesh family
Ns = [32, 64, 128, 256, 512]; Nref = 4096
conv = {}
for (gamma, order) in [(1.0, 1), (2.0, 1), (2.0, 2), (3.0, 1)]:
    m = model.blf_linear_model(order=order)
    tr = meshes.graded_mesh(T, Nref, gamma); t0 = time.time()
    qref, _ = fast.solve_fast(m, tr, xi=XI, tol_w=TOLW)
    errs = []
    for N in Ns:
        tt = meshes.graded_mesh(T, N, gamma)
        qN, _ = fast.solve_fast(m, tt, xi=XI, tol_w=TOLW)
        st = Nref // N
        errs.append(np.max(np.abs(qN[:, :, -1] - qref[st-1::st, :, -1])))
    conv[f'{gamma}_{order}'] = errs
    print(gamma, order, np.array(errs), np.log2(np.array(errs[:-1])/np.array(errs[1:])), f'{time.time()-t0:.0f}s', flush=True)
out['conv'] = dict(N=Ns, Nref=Nref, errs=conv)
save('exp1', out)
