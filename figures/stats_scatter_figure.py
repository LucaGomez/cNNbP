#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
stats_scatter_figure.py

Builds Fig. 9 of the paper: for each test set, a log-log scatter of the
averaged precision <Delta> against the averaged accuracy <bias>, with the
colour encoding the foreground model used for training and the marker
encoding the architecture. The traditional methods (parametric and ILC) are
included as reference points.

Metric definitions, taken from the paper:
    Delta = (p83 - p17) / 2        half-width of the 68% interval
    bias  = |median - 1|           NOT divided by Delta or sigma
both averaged over 50 < ell < 260.

One figure is produced per test set. Only the architecture/training-model
combinations that actually exist as .npz files for that test set are
included.
"""
import os
import re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

DATA_DIR = '/home/lgomez/CNN_correction'
TEST_FMS = ['GP', 'd11s6', 'RP', 'd12s7', 'd4s2']
TRAIN_FMS = ['GP', 'd11s6', 'RP']

TRAIN_COLORS = {'GP': 'tab:blue', 'd11s6': 'tab:orange', 'RP': 'tab:green'}
ARCH_MARKERS = {'L3': 'o', 'UB': '^', 'UN': 's'}

# Metodos de referencia (no "entrenados" en un FM particular) -- Cls_{METHOD}_test{testFM}.npz
REF_COLORS = {'Par': 'tab:red', 'ILC': 'tab:purple'}
REF_LABELS = {'Par': 'Parametric', 'ILC': 'ILC'}
REF_TESTFM_ALIAS = {'d11': 'd11s6'}  # los archivos de referencia abrevian d11s6 -> d11

LMIN_ELL, LMAX_ELL = 50, 260  # multipole range used for all averaged metrics


def stats_rat_l(rat):
    """Median and half-width of the 68% interval (17th/83rd percentiles), per bin."""
    median = np.median(rat, axis=0)
    low = np.percentile(rat, 17, axis=0)
    high = np.percentile(rat, 83, axis=0)
    err = ((median - low) + (high - median)) / 2
    return median, err


def bias_X(median):
    """Accuracy equation of the paper: bias = |Med - 1|, NOT divided by Delta or sigma
    (that would be Nsigma, a different metric)."""
    return np.abs(median - 1)


def delta_and_bias(Xr, Xt, ll):
    """<Delta> y <bias> promediados en LMIN_ELL<ell<LMAX_ELL."""
    rat = Xr / Xt
    median, err = stats_rat_l(rat)
    bias = bias_X(median)
    mask = (ll >= LMIN_ELL) & (ll <= LMAX_ELL)
    return np.mean(err[mask]), np.mean(bias[mask])


'''Discover which architecture/training-FM/test-FM combinations actually exist
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
'''
pattern = re.compile(r'^Cls_rt_([A-Za-z0-9]+)_([A-Za-z0-9]+)_test([A-Za-z0-9]+)\.npz$')
ref_pattern = re.compile(r'^Cls_(Par|ILC)_test([A-Za-z0-9]+)\.npz$')
entries = []  # (arch, train_fm, test_fm, filepath)
ref_entries = []  # (method, test_fm, filepath)
for fname in sorted(os.listdir(DATA_DIR)):
    m = pattern.match(fname)
    if m:
        arch, train_fm, test_fm = m.groups()
        if arch not in ARCH_MARKERS:  # ignora UNBN u otras arquitecturas no pedidas
            continue
        entries.append((arch, train_fm, test_fm, os.path.join(DATA_DIR, fname)))
        continue
    m = ref_pattern.match(fname)
    if m:
        method, test_fm = m.groups()
        test_fm = REF_TESTFM_ALIAS.get(test_fm, test_fm)
        ref_entries.append((method, test_fm, os.path.join(DATA_DIR, fname)))

'''One figure per test set
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
'''
for test_fm in TEST_FMS:
    subset = [e for e in entries if e[2] == test_fm and e[1] in TRAIN_FMS]
    if not subset:
        print(f'{test_fm}: no hay datos, se salta')
        continue

    archs_present = sorted({e[0] for e in subset}, key=lambda a: list(ARCH_MARKERS).index(a) if a in ARCH_MARKERS else 99)

    pts_e, pts_b = [], []
    for arch, train_fm, _, fpath in subset:
        d = np.load(fpath)
        ll = d['ll']
        delta_e, bias_e = delta_and_bias(d['e_r'], d['e_t'], ll)
        delta_b, bias_b = delta_and_bias(d['b_r'], d['b_t'], ll)
        color = TRAIN_COLORS[train_fm]
        marker = ARCH_MARKERS.get(arch, '.')
        pts_e.append((delta_e, bias_e, color, marker, 120))
        pts_b.append((delta_b, bias_b, color, marker, 120))
        print(f'test={test_fm}  {arch}-{train_fm}: Delta_E={delta_e:.3e} bias_E={bias_e:.3e}  '
              f'Delta_B={delta_b:.3e} bias_B={bias_b:.3e}')

    refs_present = []
    for method, ref_test_fm, fpath in ref_entries:
        if ref_test_fm != test_fm:
            continue
        d = np.load(fpath)
        ll = d['ll']
        delta_e, bias_e = delta_and_bias(d['e_r'], d['e_t'], ll)
        delta_b, bias_b = delta_and_bias(d['b_r'], d['b_t'], ll)
        color = REF_COLORS[method]
        pts_e.append((delta_e, bias_e, color, '.', 60))
        pts_b.append((delta_b, bias_b, color, '.', 60))
        refs_present.append(method)
        print(f'test={test_fm}  {method}: Delta_E={delta_e:.3e} bias_E={bias_e:.3e}  '
              f'Delta_B={delta_b:.3e} bias_B={bias_b:.3e}')

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)

    ax = axes[0]
    for a, b, color, marker, s in pts_e:
        ax.scatter(a, b, color=color, marker=marker, s=s)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel(r"$\langle \Delta^E_\ell \rangle$", fontsize=16)
    ax.set_ylabel(r"$\langle {\rm bias}^E_\ell \rangle$", fontsize=16, labelpad=10)
    ax.grid(True)
    ax.tick_params(axis='both', which='major', labelsize=16)
    ax.tick_params(axis='both', which='minor', labelsize=14)

    ax = axes[1]
    for a, b, color, marker, s in pts_b:
        ax.scatter(a, b, color=color, marker=marker, s=s)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel(r"$\langle \Delta^B_\ell \rangle$", fontsize=16)
    ax.set_ylabel(r"$\langle {\rm bias}^B_\ell \rangle$", fontsize=16, labelpad=10)
    ax.grid(True)
    ax.tick_params(axis='both', which='major', labelsize=16)
    ax.tick_params(axis='both', which='minor', labelsize=16)

    if test_fm == 'GP':  # the legend is drawn only on the GP figure, which comes first
                          # in the paper; the point ordering is identical in the others
        legend_train = [
            Line2D([0], [0], marker='o', color=TRAIN_COLORS[fm], linestyle='None',
                   label=f'Trained on {fm}', markersize=10)
            for fm in TRAIN_FMS
        ] + [
            Line2D([0], [0], marker='.', color=REF_COLORS[m], linestyle='None',
                   label=REF_LABELS[m], markersize=10)
            for m in ['Par', 'ILC'] if m in refs_present
        ]
        legend_arch = [
            Line2D([0], [0], marker=ARCH_MARKERS[a], color='k', linestyle='None',
                   label=a, markersize=10)
            for a in archs_present
        ]
        axes[0].legend(handles=legend_train, loc='best', fontsize=14)
        axes[1].legend(handles=legend_arch, loc='best', fontsize=16)

    outpath = os.path.join(DATA_DIR, f'Stats_on_{test_fm}.pdf')
    fig.savefig(outpath)
    plt.close(fig)
    print(f'guardado: {outpath}\n')
