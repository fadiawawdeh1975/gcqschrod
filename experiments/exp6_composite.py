"""Linear two-delta problem on [0,500]: uniform, graded (gamma=2) and composite
meshes (graded on [0,t1] with gamma=2, uniform afterwards) at equal total N.
Errors are measured on [0,10] and on [0,500] in the same runs."""
import numpy as np
from common import *
from gcqschrod import model, fast, meshes
T, t1, g = 500.0, 10.0, 2.0
Ns = [128, 256, 512, 1024, 2048, 4096]
out = {'N': Ns}
for order in [1, 2]:
    m = model.twodelta_model(0.0, order=order)
    for kind in ['uniform', 'graded', 'composite']:
        e10, e500, Nact = [], [], []
        for N in Ns:
            if kind == 'uniform':
                t = meshes.graded_mesh(T, N, 1.0)
            elif kind == 'graded':
                t = meshes.graded_mesh(T, N, g)
            else:
                N1 = max(2, int(round(N * g * t1 / (T - t1 + g * t1))))
                h = (T - t1) / (N - N1)
                t = meshes.composite_mesh(T, t1, N1, h, gamma=g)
            q, info = fast.solve_fast(m, t, xi=XI, tol_w=TOLW)
            err = np.max(np.abs(q[:, :, -1].T - m.exact(t[1:])), axis=0)
            tt = t[1:]
            e10.append(err[tt <= t1].max()); e500.append(err.max()); Nact.append(len(t) - 1)
        out[f'{kind}_{order}'] = dict(e10=e10, e500=e500, N=Nact)
        r10 = np.log2(np.array(e10[:-1]) / np.array(e10[1:]))
        print(order, kind, 'e10', np.array2string(np.array(e10), precision=2), np.round(r10, 2),
              '| e500', np.array2string(np.array(e500), precision=2), flush=True)
save('exp6', out)
