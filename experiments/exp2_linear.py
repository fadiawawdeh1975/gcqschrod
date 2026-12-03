# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Fadi Awawdeh and Remah Saleh
"""Two-delta linear problem with exact solution on [0,500]."""
import numpy as np, time
from common import *
from gcqschrod import model, fast, direct, meshes
T = 500.0
out = {}
m2 = model.twodelta_model(0.0, order=2)
m1 = model.twodelta_model(0.0, order=1)
# trajectories and error in time, N = 512, gamma = 2
for N in [512]:
    t = meshes.graded_mesh(T, N, 2.0)
    q, info = fast.solve_fast(m2, t, xi=XI, tol_w=TOLW)
    ex = m2.exact(t[1:])
    out[f'traj{N}'] = dict(t=t[1:], pop=np.abs(q[:, :, -1])**2, popex=(np.abs(ex)**2).T,
                         err_pop=np.abs(np.abs(ex.T)**2 - np.abs(q[:, :, -1])**2),
                         err_q=np.abs(ex.T - q[:, :, -1]),
                         sumdev=np.abs(np.sum(np.abs(q[:, :, -1])**2, 1) - np.sum(np.abs(ex)**2, 0)))
# convergence for several gradings
Ns = [128, 256, 512, 1024, 2048, 4096]
conv = {}
for (gamma, order) in [(1.0, 2), (1.5, 2), (2.0, 2), (2.5, 2), (2.0, 1)]:
    m = m2 if order == 2 else m1
    errs, times, wmax, wmean = [], [], [], []
    for N in Ns:
        t = meshes.graded_mesh(T, N, gamma)
        q, info = fast.solve_fast(m, t, xi=XI, tol_w=TOLW)
        errs.append(np.max(np.abs(q[:, :, -1].T - m.exact(t[1:]))))
        times.append(info['time']); wmax.append(info['window'].max()); wmean.append(info['window'].mean())
    conv[f'{gamma}_{order}'] = dict(errs=errs, times=times, wmax=wmax, wmean=wmean)
    e = np.array(errs)
    print(gamma, order, e, np.round(np.log2(e[:-1]/e[1:]), 2), np.round(times, 1), wmax, flush=True)
out['conv'] = dict(N=Ns, data=conv)
# fast vs direct
fd = []
for N in [128, 256, 512]:
    t = meshes.graded_mesh(T, N, 2.0)
    qd, _ = direct.solve_direct(m2, t)
    row = [N, float(np.max(np.abs(qd[:, :, -1].T - m2.exact(t[1:]))))]
    for tol in [1e-6, 1e-8, 1e-11]:
        qf, info = fast.solve_fast(m2, t, xi=XI, tol_w=tol)
        row.append(float(np.max(np.abs(qf - qd))))
    fd.append(row); print('fast-direct', row, flush=True)
out['fast_vs_direct'] = fd
save('exp2', out)
