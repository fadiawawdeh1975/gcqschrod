# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Fadi Awawdeh and Remah Saleh
import sys, json, os, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
RES = os.path.join(ROOT, 'results')
XI, TOLW = 100.0, 1e-11


def save(name, obj):
    def conv(o):
        if isinstance(o, np.ndarray): return o.tolist()
        if isinstance(o, (np.floating,)): return float(o)
        if isinstance(o, (np.integer,)): return int(o)
        if isinstance(o, complex): return [o.real, o.imag]
        raise TypeError(type(o))
    with open(os.path.join(RES, name + '.json'), 'w') as f:
        json.dump(obj, f, default=conv)


def cplx(a):
    a = np.asarray(a)
    return np.stack([a.real, a.imag], -1)
