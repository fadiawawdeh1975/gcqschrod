"""Nonlinear two-delta problem on [0,500] with compatible data (per-site strengths),
second-order correction, composite mesh (graded gamma=2 on [0,10] with N/32 steps,
uniform afterwards; meshes nested under N -> 2N)."""
import numpy as np, sys
from common import *
from gcqschrod import model, fast, meshes
T, t1 = 500.0, 10.0
sig = float(sys.argv[1])
m = model.twodelta_model(sig, order=2, normalization='site')
res = {}
for N in [1024, 2048, 4096]:
    N1 = N // 32
    t = meshes.composite_mesh(T, t1, N1, (T - t1) / (N - N1))
    q, info = fast.solve_fast(m, t, xi=XI, tol_w=TOLW, maxit=500)
    res[N] = (t, q, info)
    print(sig, N, f'{info["time"]:.0f}s iters max {info["iters"].max()}', flush=True)
def diff(Na, Nb):
    ta, qa, _ = res[Na]; tb, qb, _ = res[Nb]
    idx = np.searchsorted(tb, ta[1:]); assert np.allclose(tb[idx], ta[1:])
    return float(np.max(np.abs(qa[:, :, -1] - qb[idx - 1, :, -1])))
t2, q2, i2 = res[4096]
out = dict(sigma=sig, eta=m.eta, eta_eff0=m.eta*np.abs(m.q0)**(2*sig), t=t2[1:], pop=np.abs(q2[:, :, -1])**2,
           diff_1024_2048=diff(1024, 2048), diff_2048_4096=diff(2048, 4096),
           iters_max=[int(res[N][2]['iters'].max()) for N in res])
print('diffs', out['diff_1024_2048'], out['diff_2048_4096'], flush=True)
save(f'exp8_sigma{sig}', out)
