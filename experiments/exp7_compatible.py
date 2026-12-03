"""Nonlinear two-delta problem with compatible data (per-site strengths):
orders of convergence on [0,5] by self-convergence (reference N=1024)."""
import numpy as np, sys
from common import *
from gcqschrod import model, direct, meshes
T, Nref, Ns = 5.0, 1024, [32, 64, 128, 256]
out = {'N': Ns, 'Nref': Nref}
for sig in [float(x) for x in sys.argv[1:]]:
    for norm, order, gamma in [('mean', 1, 2.0), ('site', 1, 2.0), ('site', 2, 1.0), ('site', 2, 2.0)]:
        m = model.twodelta_model(sig, order=order, normalization=norm)
        qr, _ = direct.solve_direct(m, meshes.graded_mesh(T, Nref, gamma))
        errs = []
        for N in Ns:
            q, it = direct.solve_direct(m, meshes.graded_mesh(T, N, gamma))
            st = Nref // N
            errs.append(np.max(np.abs(q[:, :, -1] - qr[st-1::st, :, -1])))
        key = f'{sig}_{norm}_{order}_{gamma}'
        out[key] = errs
        e = np.array(errs)
        print(key, np.array2string(e, precision=2), np.round(np.log2(e[:-1]/e[1:]), 2), flush=True)
    save(f'exp7_sigma{sig}', out)
