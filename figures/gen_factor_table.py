#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gen_factor_table.py

Computes the Generalization Factor table (Table III of the paper) from the
saved cross-model power spectra.

Definition, following the table caption:

    GF_X[M1,M2;M3] = <X(M1->M3)> - <X(M2->M3)>

for X in {bias^E, Delta^E, bias^B, Delta^B}, averaged over 50 < ell < 260.
A negative value means that the network trained on M1 generalizes better
than the one trained on M2 when both are tested on M3.
"""
import os
import re
import numpy as np

DATA_DIR = '/home/lgomez/CNN_correction'
ARCHS = ['L3', 'UN']
FMS = ['GP', 'd11s6', 'RP']
LMIN_ELL, LMAX_ELL = 50, 260


def stats_rat_l(rat):
    median = np.median(rat, axis=0)
    low = np.percentile(rat, 17, axis=0)
    high = np.percentile(rat, 83, axis=0)
    # Delta is the half-width of the 68% interval, (p83-p17)/2. Early drafts of
    # the paper wrote this equation as (p17+p83)/2, which was a typo: that sum
    # gives something close to the centre rather than the width, and contradicts
    # the surrounding text describing it as a scatter. The difference is used,
    # consistent with the rest of the paper.
    err = (high - low) / 2
    return median, err


def bias_X(median):
    # Accuracy equation of the paper: bias = |Med - 1|, NOT divided by Delta or sigma
    return np.abs(median - 1)


def delta_and_bias(Xr, Xt, ll):
    rat = Xr / Xt
    median, err = stats_rat_l(rat)
    bias = bias_X(median)
    mask = (ll >= LMIN_ELL) & (ll <= LMAX_ELL)
    return np.mean(err[mask]), np.mean(bias[mask])


'''Descubrir combinaciones arch/train_fm/test_fm disponibles
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
'''
pattern = re.compile(r'^Cls_rt_([A-Za-z0-9]+)_([A-Za-z0-9]+)_test([A-Za-z0-9]+)\.npz$')
results = {}  # (arch, train_fm, test_fm) -> (delta_e, bias_e, delta_b, bias_b)

for fname in sorted(os.listdir(DATA_DIR)):
    m = pattern.match(fname)
    if not m:
        continue
    arch, train_fm, test_fm = m.groups()
    if arch not in ARCHS or train_fm not in FMS or test_fm not in FMS:
        continue
    d = np.load(os.path.join(DATA_DIR, fname))
    ll = d['ll']
    delta_e, bias_e = delta_and_bias(d['e_r'], d['e_t'], ll)
    delta_b, bias_b = delta_and_bias(d['b_r'], d['b_t'], ll)
    results[(arch, train_fm, test_fm)] = (delta_e, bias_e, delta_b, bias_b)
    print(f'{arch:3s} {train_fm:6s} -> test {test_fm:6s}:  '
          f'Delta_E={delta_e:.4e}  bias_E={bias_e:.4e}  Delta_B={delta_b:.4e}  bias_B={bias_b:.4e}')

'''Las 3 columnas de la tabla: [M1,M2;M3]
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
'''
COLUMNS = [('d11s6', 'RP', 'GP'), ('RP', 'GP', 'd11s6'), ('GP', 'd11s6', 'RP')]

print('\n\n=== Tabla de Generalization Factor (re-entrenadas) ===\n')
for arch in ARCHS:
    print(f'--- {arch} ---')
    for metric_idx, metric_name in enumerate(['bias^E', 'Delta^E', 'bias^B', 'Delta^B']):
        row = []
        for m1, m2, m3 in COLUMNS:
            r1 = results.get((arch, m1, m3))
            r2 = results.get((arch, m2, m3))
            if r1 is None or r2 is None:
                row.append('N/A')
                continue
            # orden de delta_and_bias: (delta_e, bias_e, delta_b, bias_b)
            idx_map = {'bias^E': 1, 'Delta^E': 0, 'bias^B': 3, 'Delta^B': 2}
            v1 = r1[idx_map[metric_name]]
            v2 = r2[idx_map[metric_name]]
            gf = v1 - v2
            row.append(f'{gf:.3g}')
        print(f'  GF {metric_name:8s}:  ' + '   '.join(f'[{m1},{m2};{m3}]={v}'
              for (m1, m2, m3), v in zip(COLUMNS, row)))
    print()
