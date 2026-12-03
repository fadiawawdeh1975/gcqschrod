# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Fadi Awawdeh and Remah Saleh
"""Figures for the numerical section (vector PDF)."""
import json, os, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, 'results'); FIG = os.path.join(ROOT, 'figures')
os.makedirs(FIG, exist_ok=True)
C = ['#257de0', '#f47230', '#00b894', '#f2a600', '#6a4ce2']   # fixed categorical order
MK = ['o', 's', '^', 'D', 'v']
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.6,
                     'lines.linewidth': 1.6, 'legend.frameon': False, 'savefig.bbox': 'tight',
                     'axes.edgecolor': '#666666', 'xtick.color': '#444444', 'ytick.color': '#444444'})
L = lambda n: json.load(open(os.path.join(RES, n + '.json')))


def nticks(ax, N):
    ax.set_xticks(N); ax.set_xticklabels([str(n) for n in N]); ax.minorticks_off()
    ax.set_xticks([], minor=True)


def ref_slope(ax, N, e0, p, label, N0=None):
    N = np.asarray(N, float); N0 = N[0] if N0 is None else N0
    ax.loglog(N, e0 * (N / N0) ** (-p), ls=':', color='#666666', lw=1)
    ax.text(N[-1], e0 * (N[-1] / N0) ** (-p), label, fontsize=8, color='#444444', va='top')


def fig_validation():
    d = L('exp1')
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    g, u = d['graded'], d['uniform']
    for j in range(2):
        ax.plot(g['t'], np.array(g['absq'])[:, j], color=C[j], label=f'$|q_{j+1}|$, gCQ, graded, $N=256$')
        ax.plot(u['t'], np.array(u['absq'])[:, j], color='#191919', ls=(0, (2, 2)), lw=1.0,
                label='uniform CQ, $h=0.1$' if j == 0 else None)
    ax.set_xlabel('$t$'); ax.set_ylabel('$|q_j(t)|$'); ax.set_xlim(0, 40); ax.legend(fontsize=8)
    fig.savefig(f'{FIG}/fig_validation_traj.pdf'); plt.close(fig)
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    N = d['conv']['N']
    lab = {'1.0_1': r'$\gamma=1$, first-order corr.', '2.0_1': r'$\gamma=2$, first-order corr.',
           '3.0_1': r'$\gamma=3$, first-order corr.', '2.0_2': r'$\gamma=2$, second-order corr.'}
    for i, k in enumerate(['1.0_1', '2.0_1', '3.0_1', '2.0_2']):
        ax.loglog(N, d['conv']['errs'][k], marker=MK[i], color=C[i], ms=5, label=lab[k])
    e = d['conv']['errs']['2.0_2']; ref_slope(ax, N, e[0] * 0.5, 3, r'$N^{-3}$')
    nticks(ax, N); ax.set_xlabel('$N$'); ax.set_ylabel('max. error on $[0,40]$'); ax.legend(fontsize=7.5)
    fig.savefig(f'{FIG}/fig_validation_conv.pdf'); plt.close(fig)


def fig_linear():
    d = L('exp2'); tr = d['traj512']
    t = np.array(tr['t'])
    fig, ax = plt.subplots(figsize=(6.2, 2.8))
    for j in range(2):
        ax.plot(t, np.array(tr['pop'])[:, j], color=C[j], label=f'$|q_{j+1}^n|^2$ (gCQ)')
        ax.plot(t, np.array(tr['popex'])[:, j], color='#191919', ls=(0, (1, 2)), lw=1.0,
                label='exact' if j == 0 else None)
    ax.set_xlabel('$t$'); ax.set_ylabel('$|q_j|^2$'); ax.set_xlim(0, 500)
    ax.legend(fontsize=8, ncol=3, loc='lower center', bbox_to_anchor=(0.5, 1.0))
    fig.savefig(f'{FIG}/fig_linear_beating.pdf'); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.2, 2.6))
    for j in range(2):
        ax.semilogy(t, np.array(tr['err_q'])[:, j], color=C[j], label=f'$|q_{j+1}(t_n)-q_{j+1}^n|$')
    ax.set_xlabel('$t$'); ax.set_ylabel('error'); ax.set_xlim(0, 500); ax.legend(fontsize=8)
    fig.savefig(f'{FIG}/fig_linear_error_time.pdf'); plt.close(fig)
    # convergence: [0,500] and [0,10]
    b = L('exp2b')
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.3))
    ax = axs[0]; N = d['conv']['N']
    keys = [('1.0_2', r'$\gamma=1$'), ('1.5_2', r'$\gamma=1.5$'), ('2.0_2', r'$\gamma=2$'), ('2.5_2', r'$\gamma=2.5$'), ('2.0_1', r'$\gamma=2$, 1st-order corr.')]
    for i, (k, lb) in enumerate(keys):
        ax.loglog(N, d['conv']['data'][k]['errs'], marker=MK[i], color=C[i], ms=4.5, label=lb)
    ref_slope(ax, N, d['conv']['data']['2.0_2']['errs'][0] * 2, 3, r'$N^{-3}$')
    nticks(ax, N); ax.tick_params(axis='x', labelrotation=45)
    ax.set_title('$[0,500]$', fontsize=10); ax.set_xlabel('$N$'); ax.set_ylabel(r'$\max_n |q_j(t_n)-q_j^n|$'); ax.legend(fontsize=7)
    ax = axs[1]; N = b['N']
    keys = [('1.0_1', r'$\gamma=1$, 1st'), ('2.0_1', r'$\gamma=2$, 1st'), ('3.0_1', r'$\gamma=3$, 1st'), ('1.0_2', r'$\gamma=1$, 2nd'), ('2.0_2', r'$\gamma=2$, 2nd')]
    for i, (k, lb) in enumerate(keys):
        ax.loglog(N, b['errs'][k], marker=MK[i], color=C[i], ms=4.5, ls='-' if k.endswith('_2') else '--', label=lb)
    ref_slope(ax, N, b['errs']['2.0_2'][0] * 0.3, 3, r'$N^{-3}$')
    nticks(ax, N); ax.tick_params(axis='x', labelrotation=45)
    ax.set_title('$[0,10]$', fontsize=10); ax.set_xlabel('$N$'); ax.legend(fontsize=7)
    fig.savefig(f'{FIG}/fig_linear_conv.pdf'); plt.close(fig)


def fig_timing():
    d = L('exp4'); rows = d['rows']
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.0))
    ax = axs[0]
    for i, kind in enumerate(['direct', 'fast']):
        r = [x for x in rows if x[0] == kind]
        ax.loglog([x[1] for x in r], [x[2] for x in r], marker=MK[i], color=C[i], ms=5,
                  label='direct (all weights)' if kind == 'direct' else 'fast and oblivious')
    r = [x for x in rows if x[0] == 'fast']; Nf = np.array([x[1] for x in r], float)
    ax.loglog(Nf, r[-1][2] * (Nf / Nf[-1]) * np.log(Nf) / np.log(Nf[-1]), ':', color='#666666', lw=1)
    ax.text(Nf[2], r[-1][2] * (Nf[2] / Nf[-1]) * np.log(Nf[2]) / np.log(Nf[-1]) * 1.6, r'$N\log N$', fontsize=8, color='#444444')
    ax.set_xlabel('$N$'); ax.set_ylabel('wall-clock time [s]'); ax.legend(fontsize=8)
    w = L('exp4_window'); ax = axs[1]
    ax.semilogx(np.array(w['t']), w['window'], color=C[0], lw=1.2)
    ax.set_xlabel('$t_n$ ($N=4096$)'); ax.set_ylabel('window size $n-H(n)+1$')
    fig.savefig(f'{FIG}/fig_timing.pdf'); plt.close(fig)


def fig_spectral():
    d = L('exp5'); eta = np.array(d['eta']); dl = np.array(d['dl'], float); ce = np.array(d['ce2'])
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.8))
    ax = axs[0]; ax.plot(eta, dl, color=C[0])
    ax.axhline(2*np.pi/500, color='#666666', lw=0.8, ls=':'); ax.text(-3.9, 2*np.pi/500*1.15, r'$2\pi/500$', fontsize=8, color='#444444')
    ax.axvline(-1/3, color='#666666', lw=0.8, ls='--'); ax.axvline(-1.88, color=C[1], lw=0.8, ls='--')
    ax.text(-1.85, 0.06, r'$\eta\approx-1.88$', fontsize=8, color='#444444')
    ax.set_xlabel(r'$\eta$'); ax.set_ylabel(r'$\Delta\lambda=\lambda_f-\lambda_e$'); ax.set_xlim(-4, 0)
    ax = axs[1]; ax.plot(eta, ce, color=C[0]); ax.axvline(-1/3, color='#666666', lw=0.8, ls='--')
    ax.set_xlabel(r'$\eta$'); ax.set_ylabel(r'$|C_e(\eta)|^2$'); ax.set_xlim(-4, 0)
    fig.savefig(f'{FIG}/fig_spectral.pdf'); plt.close(fig)


def fig_nonlinear():
    """Per-site normalization, second-order correction: sigma=0.3,0.5,0.7 on [0,500], sigma=0.9 on [0,60]."""
    fig, axs = plt.subplots(2, 2, figsize=(7.4, 5.0))
    for ax, s_ in zip(axs.flat[:3], [0.3, 0.5, 0.7]):
        d = L(f'exp8_sigma{s_}'); t = np.array(d['t']); p = np.array(d['pop'])
        ax.plot(t, p[:, 0], color=C[0], lw=0.9, label=r'$|q_1^n|^2$')
        ax.plot(t, p[:, 1], color=C[1], lw=0.9, label=r'$|q_2^n|^2$')
        ax.set_title(rf'$\sigma={s_}$', fontsize=10); ax.set_xlim(0, 500); ax.set_xlabel('$t$')
    d = L('exp9')['h0.0025']; t = np.array(d['t']); p = np.array(d['pop']); ax = axs[1, 1]
    ax.plot(t, p[:, 0], color=C[0], lw=0.8); ax.plot(t, p[:, 1], color=C[1], lw=0.8)
    ax.set_title(r'$\sigma=0.9$', fontsize=10); ax.set_xlim(0, 60); ax.set_xlabel('$t$')
    for ax in axs[:, 0]: ax.set_ylabel('$|q_j^n|^2$')
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.legend(h, l, loc='lower center', ncol=2, fontsize=8)
    fig.savefig(f'{FIG}/fig_nonlinear.pdf'); plt.close(fig)


def fig_compatible():
    fig, axs = plt.subplots(1, 3, figsize=(7.6, 2.6), sharey=False)
    for ax, s_ in zip(axs, [0.3, 0.5, 0.7]):
        d = L(f'exp8_sigma{s_}'); t = np.array(d['t']); p = np.array(d['pop'])
        ax.plot(t, p[:, 0], color=C[0], lw=0.9, label=r'$|q_1^n|^2$')
        ax.plot(t, p[:, 1], color=C[1], lw=0.9, label=r'$|q_2^n|^2$')
        ax.set_title(rf'$\sigma={s_}$', fontsize=10); ax.set_xlim(0, 500); ax.set_xlabel('$t$')
    axs[0].set_ylabel('$|q_j^n|^2$')
    h, l = axs[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.legend(h, l, loc='lower center', ncol=2, fontsize=8)
    fig.savefig(f'{FIG}/fig_nonlinear_compatible.pdf'); plt.close(fig)


if __name__ == '__main__':
    import sys
    for name in sys.argv[1:]:
        globals()['fig_' + name]()
        print('made', name)
