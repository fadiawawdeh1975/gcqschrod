# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Fadi Awawdeh and Remah Saleh
"""sigma = 0.9 on [0,60] with composite meshes (graded on [0,1], uniform after)."""
import numpy as np
from common import *
from gcqschrod import model, fast, meshes
m = model.twodelta_model(0.9)
T = 60.0; out = {}
for h in [0.005, 0.0025]:
    t = meshes.composite_mesh(T, 1.0, int(round(0.5 / h)), h)
    q, info = fast.solve_fast(m, t, xi=XI, tol_w=TOLW, maxit=500)
    out[str(h)] = dict(t=t[1:], pop=np.abs(q[:, :, -1])**2, iters_max=int(info['iters'].max()),
                       time=info['time'], wmean=float(info['window'].mean()))
    print(h, info['time'], flush=True)
out['eta'] = m.eta; out['eta_eff0'] = m.eta*np.abs(m.q0)**1.8
save('exp3b', out)
