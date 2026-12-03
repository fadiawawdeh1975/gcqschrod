# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Fadi Awawdeh and Remah Saleh
import numpy as np
from scipy.integrate import quad
from common import *
from gcqschrod import problems
a = 3.0
td0 = problems.TwoDelta(-0.5, a)
etas = np.linspace(-4, -0.3, 600)
dl, ce2 = [], []
for eta in etas:
    kf = __import__('scipy.optimize', fromlist=['brentq']).brentq(lambda k: -2*k/(1+np.exp(-2*k*a)) - eta, 1e-12, 100)
    if eta < -1/a:
        td = problems.TwoDelta(eta, a)
        dl.append(td.lf - td.le)
        ip = quad(lambda x: td0.phi_e(x)*td.phi_e(x), 0, 400, points=[a], limit=400)[0]*2
        ce2.append(0.99*ip**2)
    else:
        dl.append(np.nan); ce2.append(0.0)
save('exp5', dict(eta=etas, dl=dl, ce2=ce2))
dl = np.array(dl); i = np.nanargmax(dl)
print('max dl', dl[i], 'at', etas[i])
