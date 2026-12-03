# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Fadi Awawdeh and Remah Saleh
"""Single convolutions u = k(.,d) * f with f(s) = s^beta exp(i 0.08 s) on [0,10]:
self-interaction (d=0) versus cross-interaction (d=6) kernel; reference weights."""
import numpy as np, warnings
from scipy.integrate import quad
from common import *
from gcqschrod import kernel, meshes, matfun
warnings.filterwarnings('ignore')
lam, T = 0.08, 10.0
Ns = [32, 64, 128, 256]
fs = {1: (lambda s: s*np.exp(1j*lam*s), lambda s: (1 + 1j*lam*s)*np.exp(1j*lam*s)),
      2: (lambda s: s*s*np.exp(1j*lam*s), lambda s: (2*s + 1j*lam*s*s)*np.exp(1j*lam*s))}
out = {}
for d in [0.0, 6.0]:
    for beta, (f, df) in fs.items():
        cache = {}
        def exact(t):
            if t not in cache:
                F = lambda u: kernel.k_primitive(np.array([u]), d)[0]
                g = lambda u: F(u)*df(t - u)          # f(0) = 0
                pts = [x for x in [0.1, 0.3, 1, 3] if x < t]
                cache[t] = (quad(lambda u: g(u).real, 0, t, limit=800, points=pts)[0]
                            + 1j*quad(lambda u: g(u).imag, 0, t, limit=800, points=pts)[0])
            return cache[t]
        for gamma in [1.0, 2.0, 3.0]:
            errs = []
            for N in Ns:
                t = meshes.graded_mesh(T, N, gamma)
                W = matfun.weights_full(np.diff(t), [d])[0]
                U = np.einsum('njab,jb->na', W, f(meshes.stage_times(t)))[:, -1]
                errs.append(np.max(np.abs(U - np.array([exact(x) for x in t[1:]]))))
            out[f'{d}_{beta}_{gamma}'] = errs
            e = np.array(errs); print(d, beta, gamma, e, np.round(np.log2(e[:-1]/e[1:]), 2), flush=True)
save('exp0', dict(N=Ns, errs=out))
