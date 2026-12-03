# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Fadi Awawdeh and Remah Saleh
import numpy as np, time
from common import *
from gcqschrod import model, fast, direct, meshes
T = 500.0
m = model.twodelta_model(0.0, order=2)
rows = []
for N in [128, 256, 512, 1024]:
    t = meshes.graded_mesh(T, N, 2.0)
    t0 = time.time(); direct.solve_direct(m, t); td = time.time() - t0
    rows.append(('direct', N, td, 0, 0)); print('direct', N, td, flush=True)
for N in [128, 256, 512, 1024, 2048, 4096, 8192]:
    t = meshes.graded_mesh(T, N, 2.0)
    q, info = fast.solve_fast(m, t, xi=XI, tol_w=TOLW)
    rows.append(('fast', N, info['time'], int(info['window'].max()), float(info['window'].mean())))
    print('fast', N, info['time'], info['window'].max(), info['window'].mean(), info['nodes'], flush=True)
    if N == 4096:
        save('exp4_window', dict(t=t[1:], window=info['window']))
save('exp4', dict(rows=rows, nodes=info['nodes']))
