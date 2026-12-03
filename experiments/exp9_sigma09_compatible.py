# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Fadi Awawdeh and Remah Saleh
"""sigma = 0.9 with compatible data (per-site strengths), second-order correction:
(a) [0,60], graded on [0,1] then uniform steps h (h = 0.01, 0.005, 0.0025);
(b) [0,500], composite meshes N = 1024, 2048, 4096 (convergence check)."""
import numpy as np
from common import *
from gcqschrod import model, fast, meshes
m = model.twodelta_model(0.9, order=2, normalization='site')
out = {'eta': m.eta}
res = {}
for h in [0.01, 0.005, 0.0025]:
    t = meshes.composite_mesh(60.0, 1.0, int(round(0.5 / h)), h)
    q, info = fast.solve_fast(m, t, xi=XI, tol_w=TOLW, maxit=500)
    res[h] = (t, q); print('h', h, f'{info["time"]:.0f}s iters max {info["iters"].max()}', flush=True)
    out[f'h{h}'] = dict(t=t[1:], pop=np.abs(q[:, :, -1])**2, iters_max=int(info['iters'].max()))
diffs = {}
for h1, h2 in [(0.01, 0.005), (0.005, 0.0025)]:
    t1, q1 = res[h1]; t2, q2 = res[h2]
    idx = np.searchsorted(t2, t1[1:]); ok = np.abs(t2[np.minimum(idx, len(t2)-1)] - t1[1:]) < 1e-9
    d = np.abs(q1[ok, :, -1] - q2[idx[ok]-1, :, -1]).max(1); tt = t1[1:][ok]
    diffs[f'{h1}_{h2}'] = {f'{a}_{b}': float(d[(tt > a) & (tt <= b)].max()) for a, b in [(0, 20), (20, 30), (30, 45), (45, 60)]}
    print(h1, h2, diffs[f'{h1}_{h2}'], flush=True)
out['diffs'] = diffs
long = {}
for N in [1024, 2048, 4096]:
    t = meshes.composite_mesh(500.0, 10.0, N // 32, 490.0 / (N - N // 32))
    q, info = fast.solve_fast(m, t, xi=XI, tol_w=TOLW, maxit=500)
    long[N] = (t, q)
def dl(Na, Nb):
    ta, qa = long[Na]; tb, qb = long[Nb]
    idx = np.searchsorted(tb, ta[1:])
    d = np.abs(qa[:, :, -1] - qb[idx - 1, :, -1]).max(1)
    return float(d.max()), float(ta[1 + np.argmax(d > 1e-3)]) if np.any(d > 1e-3) else None
out['long'] = {'1024_2048': dl(1024, 2048), '2048_4096': dl(2048, 4096)}
print('long', out['long'], flush=True)
save('exp9', out)
