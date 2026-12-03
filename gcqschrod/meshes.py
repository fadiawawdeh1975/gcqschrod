# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Fadi Awawdeh and Remah Saleh
import numpy as np


def graded_mesh(T, N, gamma):
    """t_n = T (n/N)^gamma, n = 0..N."""
    return T * (np.arange(N + 1) / N) ** gamma


def stage_times(t):
    from .rk import c
    tau = np.diff(t)
    return t[:-1, None] + c[None, :] * tau[:, None]      # (N, s)


def composite_mesh(T, t1, N1, h, gamma=2.0):
    """Graded mesh t = t1 (n/N1)^gamma on [0, t1], then uniform steps ~h on [t1, T].
    The first uniform step is not smaller than the last graded step."""
    tg = t1 * (np.arange(N1 + 1) / N1) ** gamma
    M = int(np.ceil((T - t1) / h))
    tu = t1 + (T - t1) * np.arange(1, M + 1) / M
    return np.concatenate([tg, tu])
