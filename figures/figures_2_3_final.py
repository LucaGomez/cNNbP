#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
figures_2_3_final.py

Builds Figs. 2, 3 and 4 of the paper from the .npy/.npz arrays written by
Entropy/model_stats_BB_full.py:

  1) C_ell^BB mean and 68% probability interval for the GP modifications
  2) the same quantity for GP, d11s6 and RP
  3) the pixel-level distributions of variance, skewness and Shannon entropy,
     as a 1x3 panel, for both groups of models

Colour convention used throughout the paper: GP blue, d11s6 orange, RP green,
GP-W3 cyan, GP-W8 red, GP-W8M brown. GP-W6 is deliberately excluded from the
published figures: with five GP curves the histograms become unreadable.
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, MaxNLocator

DATA_DIR = '/home/lgomez/CNN_correction/Statistical/outputs'
OUT_DIR = DATA_DIR

GP_LABELS = ['baseline', 'W3', 'W6', 'W8', 'W8_multi']
GP_DISPLAY = {'baseline': 'GP', 'W3': 'GPW3', 'W6': 'GPW6', 'W8': 'GPW8', 'W8_multi': 'GPW8M'}
GP_COLORS = {'baseline': 'tab:blue', 'W3': 'tab:cyan', 'W6': 'tab:purple',
             'W8': 'tab:red', 'W8_multi': 'tab:brown'}


def load(name):
    return np.load(os.path.join(DATA_DIR, name))


'''Fig. 2 -- C_ell^BB bands for the GP configurations
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
'''
d = np.load(os.path.join(DATA_DIR, 'clbb_data_block11_all.npz'))
ell = d['ell']
sel = (ell > 50) & (ell < 260)

CLBB_LABELS = ['baseline', 'W3', 'W8', 'W8_multi']  # W6 excluded: it overlapped heavily with W8/W8_multi

band_data = {}
for label in CLBB_LABELS:
    cl = d[f'clbb_{label}']
    media = cl.mean(axis=0)
    p16, p84 = np.percentile(cl, [16, 84], axis=0)
    band_data[label] = (media, p16, p84)

# Fixed drawing order, reversed with respect to the natural one: the widest
# bands (W8M/W8) go first and at the back with higher alpha, GP last and on top
order = list(reversed(CLBB_LABELS))
band_alphas = np.linspace(0.4, 0.2, len(order))

fig, ax = plt.subplots(figsize=(7, 4))
for label, a in zip(order, band_alphas):
    media, p16, p84 = band_data[label]
    c = GP_COLORS[label]
    ax.fill_between(ell[sel], p16[sel], p84[sel], color=c, alpha=a, zorder=1)
for label in order:  # las lineas de la media, encima de todas las bandas
    media, p16, p84 = band_data[label]
    ax.plot(ell[sel], media[sel], color=GP_COLORS[label], zorder=2)
ax.set_xlabel(r'$\ell$', fontsize=14)
ax.set_ylabel(r'$C_\ell^{BB}\ [\mu\mathrm{K}^2]$', fontsize=14)
ax.set_yscale('log')
# Legend in the ORIGINAL order (GP->W8M), not the width-sorted drawing order
legend_handles = [Line2D([0], [0], color=GP_COLORS[l], label=GP_DISPLAY[l]) for l in CLBB_LABELS]
ax.legend(handles=legend_handles, fontsize=13)
ax.tick_params(labelsize=12)
plt.tight_layout()
fname = 'ClBB_foregrounds_GPwidths_block11.pdf'
plt.savefig(os.path.join(OUT_DIR, fname))
plt.savefig(os.path.join(OUT_DIR, fname.replace('.pdf', '.png')), dpi=150)
plt.close()
print(f'guardado: {fname}')


'''Fig. 4 (upper panel) -- Variance | Skewness | Entropy of P, 1x3 panel
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
'''


def curve_width(arr, xlog):
    a = arr.ravel()
    if xlog:
        a = a[a > 0]
        return np.log10(a.max()) - np.log10(a.min())
    return a.max() - a.min()


def hist_panel(ax, curves, xlog, xlabel, entropy_ref=None, ylabel=None, sort_by_width=False,
               alpha_range=(1.0, 0.65)):
    # la primera se dibuja atras con alpha=1, las siguientes encima con
    # slightly lower alpha each time. With sort_by_width=True the order is
    # recomputed IN EACH PANEL from the actual width of each curve, since which
    # curve is widest can change between variance, skewness and entropy.
    # Otherwise the fixed order given in 'curves' is kept.
    if sort_by_width:
        curves_draw = sorted(curves, key=lambda c: curve_width(c[1], xlog), reverse=True)
    else:
        curves_draw = curves
    alphas = np.linspace(alpha_range[0], alpha_range[1], len(curves_draw))
    for (label, arr, color), a in zip(curves_draw, alphas):
        bins_ = np.logspace(np.log10(arr.min()), np.log10(arr.max()), 50) if xlog else 50
        ax.hist(arr.ravel(), bins=bins_, alpha=a, log=True, label=label, color=color)
    for label, arr, color in curves:
        ax.axvline(np.mean(arr), linestyle='dotted', linewidth=2, color=color)
    if entropy_ref is not None:
        ax.axvline(entropy_ref, linestyle='dotted', color='black')
    if xlog:
        ax.set_xscale('log')
        ax.xaxis.set_major_locator(LogLocator(base=10, numticks=6))
    else:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=6))
    ax.set_xlabel(xlabel, fontsize=14)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=14)
    ax.tick_params(axis='both', which='major', labelsize=12)
    # Legend handles in the ORIGINAL order, not the width-sorted drawing order
    return [Patch(facecolor=color, label=label) for label, arr, color in curves]


# --- GP/d11s6/RP ---
var_patch = load('var_patch_p_block11.npy')
var_d11 = load('var_d11_p_block11.npy')
var_gp = load('var_YP_p_baseline_block11.npy')
skew_patch = load('skew_patch_p_block11.npy')
skew_d11 = load('skew_d11_p_block11.npy')
skew_gp = load('skew_YP_p_baseline_block11.npy')
ent_patch = load('entropy_patch_p_block11.npy')
ent_d11 = load('entropy_d11_p_block11.npy')
ent_gp = load('entropy_YP_p_baseline_block11.npy')

# R (number of bins in compute_entropy) = num//fact = 1000//10 = 100, the same
# as in model_stats_BB_full.py. log(R) is the theoretical maximum entropy.
ENTROPY_REF = np.log(100)

curves_var = [('GP', var_gp, 'tab:blue'), ('d11s6', var_d11, 'tab:orange'), ('RP', var_patch, 'tab:green')]
curves_skew = [('GP', skew_gp, 'tab:blue'), ('d11s6', skew_d11, 'tab:orange'), ('RP', skew_patch, 'tab:green')]
curves_ent = [('d11s6', ent_d11, 'tab:orange'), ('GP', ent_gp, 'tab:blue'), ('RP', ent_patch, 'tab:green')]

# Higher alpha floor (0.85 instead of 0.65) so that tab:orange does not look
# washed out. This applies only to the GP/d11s6/RP figure; the width figure
# needs a wider alpha range to separate its curves.
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), constrained_layout=True)
legend_handles = hist_panel(axes[0], curves_var, xlog=True, xlabel='Variance', ylabel='N pixels',
                             alpha_range=(1.0, 0.85))
hist_panel(axes[1], curves_skew, xlog=False, xlabel='Skewness', alpha_range=(1.0, 0.85))
hist_panel(axes[2], curves_ent, xlog=False, xlabel='Shannon Entropy', alpha_range=(1.0, 0.85))  # no entropy_ref here; only in the width figure
axes[0].legend(handles=legend_handles, fontsize=12)
fname = 'Fig3_VarSkewEntropy_block11.pdf'
plt.savefig(os.path.join(OUT_DIR, fname))
plt.savefig(os.path.join(OUT_DIR, fname.replace('.pdf', '.png')), dpi=150)
plt.close()
print(f'guardado: {fname}')


'''Fig. 4 (lower panel) -- same statistics for the GP configurations
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
'''
FIG3_LABELS = ['baseline', 'W3', 'W8', 'W8_multi']  # W6 excluded, same as CLBB_LABELS

var_by_label = {l: load(f'var_YP_p_{l}_block11.npy') for l in FIG3_LABELS}
skew_by_label = {l: load(f'skew_YP_p_{l}_block11.npy') for l in FIG3_LABELS}
ent_by_label = {l: load(f'entropy_YP_p_{l}_block11.npy') for l in FIG3_LABELS}

# NATURAL order here; the drawing order is recomputed from the actual width
# inside hist_panel, panel by panel (see sort_by_width=True below), because
# which curve is widest changes between variance, skewness and entropy.
curves_var_gp = [(GP_DISPLAY[l], var_by_label[l], GP_COLORS[l]) for l in FIG3_LABELS]
curves_skew_gp = [(GP_DISPLAY[l], skew_by_label[l], GP_COLORS[l]) for l in FIG3_LABELS]
curves_ent_gp = [(GP_DISPLAY[l], ent_by_label[l], GP_COLORS[l]) for l in FIG3_LABELS]

fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), constrained_layout=True)
hist_panel(axes[0], curves_var_gp, xlog=True, xlabel='Variance', ylabel='N pixels', sort_by_width=True)
hist_panel(axes[1], curves_skew_gp, xlog=False, xlabel='Skewness', sort_by_width=True)
hist_panel(axes[2], curves_ent_gp, xlog=False, xlabel='Shannon Entropy', entropy_ref=ENTROPY_REF, sort_by_width=True)
# legend en el orden NATURAL (GP->W8_multi), no el de dibujo
legend_handles = [Patch(facecolor=GP_COLORS[l], label=GP_DISPLAY[l]) for l in FIG3_LABELS]
axes[0].legend(handles=legend_handles, fontsize=11)
fname = 'Fig3_VarSkewEntropy_GPwidths_block11.pdf'
plt.savefig(os.path.join(OUT_DIR, fname))
plt.savefig(os.path.join(OUT_DIR, fname.replace('.pdf', '.png')), dpi=150)
plt.close()
print(f'guardado: {fname}')

print('DONE.')
