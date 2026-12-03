# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Fadi Awawdeh and Remah Saleh
"""Nonlinear two-delta problem on [0,500] for several sigma."""
import numpy as np, time, sys
from common import *
from gcqschrod import model, fast, meshes
T = 500.0
sig = float(sys.argv[1])
out = {}
m = model.twodelta_model(sig, order=1)
res = {}
for N in [1024, 2048, 4096]:
    t = meshes.graded_mesh(T, N, 2.0)
    q, info = fast.solve_fast(m, t, xi=XI, tol_w=TOLW, maxit=500)
    res[N] = (t, q, info)
    print(sig, N, f'{info["time"]:.0f}s iters max {info["iters"].max()} mean {info["iters"].mean():.1f}', flush=True)
t1, q1, i1 = res[2048]; t2, q2, i2 = res[4096]; t0_, q0_, i0 = res[1024]
d12 = np.max(np.abs(q1[:, :, -1] - q2[1::2, :, -1]))
d01 = np.max(np.abs(q0_[:, :, -1] - q1[1::2, :, -1]))
out = dict(sigma=sig, eta=m.eta[0], eta_eff0=(m.eta*np.abs(m.q0)**(2*sig)), q0=cplx(m.q0),
           t=t2[1:], pop=np.abs(q2[:, :, -1])**2, diff_1024_2048=d01, diff_2048_4096=d12,
           iters_max=[int(i0['iters'].max()), int(i1['iters'].max()), int(i2['iters'].max())],
           iters_mean=[float(i0['iters'].mean()), float(i1['iters'].mean()), float(i2['iters'].mean())],
           times=[i0['time'], i1['time'], i2['time']])
print('diffs', d01, d12, flush=True)
save(f'exp3_sigma{sig}', out)
