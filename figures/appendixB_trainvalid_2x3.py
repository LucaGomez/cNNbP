#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
appendixB_trainvalid_2x3.py

Appendix B figure: a 2x3 panel with the training and validation loss curves,
the three UNet models on the top row and the three L3 models on the bottom
row, with the columns ordered GP | d11s6 | RP.

Each panel marks with a dashed vertical line the iteration of the best
validation checkpoint. That checkpoint is the only set of weights saved by
S2L.py and the only one loaded by S4L_compare.py, so it is the model behind
every power spectrum reported in the paper.

Note on file naming: S2L.py writes the diagnostics as
'training_diagnostics_{dust}{sync}.npz' inside Results/, without the
architecture in the filename. The architecture is therefore defined by the
directory the file was downloaded from, which is why DIAG below maps
architecture and foreground model to an explicit path.
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE = '/home/lgomez/CNN_correction'
OUTNAME = os.path.join(BASE, 'Fig_AppB_trainvalid')

# architecture -> foreground model -> path of the training_diagnostics .npz.
# On the cluster the filenames DO carry the architecture and the foreground
# model is given by the directory (YP=GP, d11=d11s6, Pat=RP), so the six
# names are unique and can live together in a single flat New_diag/ folder.
DIAG = {
    'UN': {
        'GP':    f'{BASE}/New_diag/training_diagnostics_UN_d1s1.npz',
        'd11s6': f'{BASE}/New_diag/training_diagnostics_UN_d11s6.npz',
        'RP':    f'{BASE}/New_diag/training_diagnostics_UN_d1s2.npz',
    },
    'L3': {
        'GP':    f'{BASE}/New_diag/training_diagnostics_L3_d1s1.npz',
        'd11s6': f'{BASE}/New_diag/training_diagnostics_L3_d11s6.npz',
        'RP':    f'{BASE}/New_diag/training_diagnostics_L3_d1s2.npz',
    },
}

# Fallback to older .npz files already on disk, only to test the layout.
# DO NOT use for the final figure: the UNet ones are the runs made before
# retraining, which diverge and flatten out at ~1e-1.
FALLBACK = {
    ('UN', 'GP'):    f'{BASE}/UN-GP/training_diagnostics_UN_d1s1.npz',
    ('UN', 'd11s6'): f'{BASE}/UN-d11s6/training_diagnostics_UN_d11s6.npz',
    ('UN', 'RP'):    f'{BASE}/UN-RP/training_diagnostics_UN_d1s2.npz',
    ('L3', 'GP'):    f'{BASE}/L3-GP/training_diagnostics_L3_d1s1.npz',
    ('L3', 'd11s6'): f'{BASE}/L3-d11s6/training_diagnostics_L3_d11s6.npz',
    ('L3', 'RP'):    f'{BASE}/L3-RP/training_diagnostics_L3_d1s2.npz',
}

ARCHS = ['UN', 'L3']
FMS = ['GP', 'd11s6', 'RP']

C_TRAIN, C_VALID, C_BEST = 'tab:blue', 'tab:orange', 'k'


def resolve(arch, fm):
    """Return (path, is_final). is_final=False if it fell back to an old .npz."""
    p = DIAG[arch][fm]
    if os.path.exists(p):
        return p, True
    fb = FALLBACK[(arch, fm)]
    if os.path.exists(fb):
        return fb, False
    return None, False


fig, axes = plt.subplots(2, 3, figsize=(15, 7.6), constrained_layout=True)
provisional = []

for i, arch in enumerate(ARCHS):
    for j, fm in enumerate(FMS):
        ax = axes[i, j]
        path, is_final = resolve(arch, fm)
        if path is None:
            ax.text(0.5, 0.5, f'{arch}-{fm}\n(no data)', ha='center', va='center',
                    transform=ax.transAxes, fontsize=13, color='tab:red')
            ax.set_xticks([]); ax.set_yticks([])
            provisional.append(f'{arch}-{fm}: MISSING')
            continue
        if not is_final:
            provisional.append(f'{arch}-{fm}: using old .npz {os.path.relpath(path, BASE)}')

        d = np.load(path)
        lt, lv = d['loss_train'], d['loss_valid']
        it = np.arange(len(lt))
        i_best = int(np.argmin(lv))

        ax.plot(it, lt, color=C_TRAIN, linewidth=0.6, alpha=0.85, label='Train')
        ax.plot(it, lv, color=C_VALID, linewidth=0.6, alpha=0.85, label='Validation')
        ax.axvline(i_best, color=C_BEST, linestyle='--', linewidth=1.3,
                   label='Best checkpoint')
        ax.set_yscale('log')
        ax.tick_params(axis='both', which='major', labelsize=11)
        ax.set_title(f'{arch}-{fm}', fontsize=14)
        if i == len(ARCHS) - 1:
            ax.set_xlabel('Iteration', fontsize=13)
        if j == 0:
            ax.set_ylabel('Loss', fontsize=13)

# Same vertical scale within each row, so the foreground models can be compared
for i in range(len(ARCHS)):
    lims = [ax.get_ylim() for ax in axes[i] if ax.get_yscale() == 'log']
    if lims:
        lo = min(l[0] for l in lims)
        hi = max(l[1] for l in lims)
        for ax in axes[i]:
            if ax.get_yscale() == 'log':
                ax.set_ylim(lo, hi)

axes[0, 0].legend(fontsize=11, loc='upper right')

plt.savefig(OUTNAME + '.pdf')
plt.savefig(OUTNAME + '.png', dpi=150)
plt.close()
print(f'guardado: {OUTNAME}.pdf')
if provisional:
    print('\n*** PROVISIONAL FIGURE -- panels not final: ***')
    for p in provisional:
        print('   ' + p)
