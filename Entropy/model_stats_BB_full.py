#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
model_stats_BB_full.py

Pixel-level statistics and B-mode power spectra of the foreground models.

Produces, for each foreground model, the per-pixel variance, skewness and
Shannon entropy of the polarization amplitude P = sqrt(Q^2 + U^2) at 220 GHz
across realizations, and the distribution of C_ell^BB over realizations.
These are the quantities shown in Figs. 2-4 and Table II of the paper.

Covers the seven models used in the paper: RP, d11s6 and the five GP
configurations (baseline GP, GP-W3, GP-W6, GP-W8 and GP-W8M).

Conventions (must be preserved to reproduce the published figures):
  - Everything is computed in block_11, the QUBIC patch.
  - Mask: a plain disc centred at (RA, Dec) = (316, -56) degrees with a
    radius of 14 degrees, apodized over 0.5 degrees with the "Smooth"
    scheme. This is NOT the Gaussian coverage_map mask used elsewhere in
    the pipeline.
  - The Shannon entropy uses histogram bins that are shared by all pixels.
    The global bin range is derived from RP + d11s6 + GP-baseline only: if
    the wide GP configurations were included, their much larger spread would
    stretch the range and dilute the resolution for the other three models.
    The wide configurations are then binned with those same bins
    (compute_entropy clips to [0, R-1]).
  - R = 1000 realizations and N_bins = 100, so the maximum attainable
    entropy is ln(100) ~ 4.6 nats.

Each GP configuration is generated into its own directory, because
foreg_generator creates a hard-coded sub-folder inside the current working
directory; running the configurations from a common parent would make them
overwrite one another.

Requires pysm3, healpy and pymaster. It does not require cmbfscnn.
"""
import os
import time
import numpy as np
import matplotlib.pyplot as plt

import healpy as hp
import pysm3 as pysm
import pysm3.units as u
import pymaster as nmt

from scipy.stats import skew

from spherical import sphere2piecePlane, piecePlane2blocks, Block2Full
from cmbfscnn.utils import get_mask_for_block
from cmbfscnn.CMBFS import CMBFSCNN
from simulation import foreg_generator
from matplotlib.ticker import LogLocator, MaxNLocator

num = 1000
fact = 10
NSIDE = 128
nside = NSIDE

BASE_DIR = '/n/holylabs/LABS/protopapas_lab/Users/lgomez/cNNbP_rep/'
OUT_DIR = os.path.dirname(os.path.abspath(__file__)) if '__file__' in dir() else '.'
os.chdir(OUT_DIR)

GP_LABELS = ['baseline', 'W3', 'W6', 'W8', 'W8_multi']
GP_DISPLAY = {'baseline': 'GP', 'W3': 'GPW3', 'W6': 'GPW6', 'W8': 'GPW8', 'W8_multi': 'GPW8M'}
GP_COLORS = {'baseline': 'tab:blue', 'W3': 'tab:cyan', 'W6': 'tab:purple',
             'W8': 'tab:red', 'W8_multi': 'tab:brown'}

# Configs de variabilidad de GP -- identicas a las de model_stats_4_widths.py
DATA_CONFIGS = {
    'baseline': {'syn_spectralindex_random': (0.05, 'one'), 'syn_amplitude_random': (0.1, 'one'),
                 'dust_spectralindex_random': (0.05, 'one'), 'dust_amplitude_random': (0.1, 'one'),
                 'dust_temp_random': (0.05, 'multi'),
                 'ame_amplitude_random': (0, 'one'), 'Random_types_of_cosmological_parameters': 'Uniform'},
    'W3': {'syn_spectralindex_random': (0.15, 'one'), 'syn_amplitude_random': (0.3, 'one'),
           'dust_spectralindex_random': (0.15, 'one'), 'dust_amplitude_random': (0.3, 'one'),
           'dust_temp_random': (0.15, 'multi'),
           'ame_amplitude_random': (0, 'one'), 'Random_types_of_cosmological_parameters': 'Uniform'},
    'W6': {'syn_spectralindex_random': (0.3, 'one'), 'syn_amplitude_random': (0.6, 'one'),
           'dust_spectralindex_random': (0.3, 'one'), 'dust_amplitude_random': (0.6, 'one'),
           'dust_temp_random': (0.3, 'multi'),
           'ame_amplitude_random': (0, 'one'), 'Random_types_of_cosmological_parameters': 'Uniform'},
    'W8': {'syn_spectralindex_random': (0.4, 'one'), 'syn_amplitude_random': (0.8, 'one'),
           'dust_spectralindex_random': (0.4, 'one'), 'dust_amplitude_random': (0.8, 'one'),
           'dust_temp_random': (0.4, 'multi'),
           'ame_amplitude_random': (0, 'one'), 'Random_types_of_cosmological_parameters': 'Uniform'},
    'W8_multi': {'syn_spectralindex_random': (0.4, 'multi'), 'syn_amplitude_random': (0.8, 'multi'),
                 'dust_spectralindex_random': (0.4, 'multi'), 'dust_amplitude_random': (0.8, 'multi'),
                 'dust_temp_random': (0.4, 'multi'),
                 'ame_amplitude_random': (0, 'one'), 'Random_types_of_cosmological_parameters': 'Uniform'},
}

# d11s6: FM y parametros fijos del pipeline real
D11_DUST_MODEL, D11_SYNC_MODEL = 'd11', 's6'
FREQS_CMB_S4 = np.array([220])
COLORS = {'d11s6': 'tab:orange', 'RP': 'tab:green', **{GP_DISPLAY[l]: GP_COLORS[l] for l in GP_LABELS}}

# ============================================================
# ===================== PATCH SECTOR (RP) ====================
# block_11, as in model_stats_BB.py (NOT block_4)
# ============================================================
PRESETS = ["d1", "s2"]

print("RP: generando cielo pysm3 d1+s2...", flush=True)
sky = pysm.Sky(nside=NSIDE, preset_strings=PRESETS)
map_sky = sky.get_emission(220 * u.GHz)
map_sky = map_sky.to(u.uK_CMB, equivalencies=u.cmb_equivalencies(220 * u.GHz))
temp_q = map_sky.value[1]
temp_u = map_sky.value[2]


def map_rotator(orig_map, lon, lat):
    rot = hp.Rotator(deg=True, rot=[lon, lat, 0])
    return rot.rotate_map_pixel(orig_map)


blocks_q, blocks_u = [], []
stack_maps_RP = []  # (block_q, block_u), reused for the C_ell^BB step without reprojecting
t0 = time.time()
while len(blocks_q) < num:
    lon = np.random.uniform(0, 360)
    lat = np.random.uniform(-90, 90)
    rot_map_q = map_rotator(temp_q, lon, lat)
    rot_map_u = map_rotator(temp_u, lon, lat)
    plane_q = sphere2piecePlane(rot_map_q, nside=NSIDE)
    plane_u = sphere2piecePlane(rot_map_u, nside=NSIDE)
    block_q = piecePlane2blocks(plane_q, nside=NSIDE)['block_11']
    block_u = piecePlane2blocks(plane_u, nside=NSIDE)['block_11']
    if np.max(block_q) < 40 and np.max(block_u) < 40:
        blocks_q.append(block_q)
        blocks_u.append(block_u)
        stack_maps_RP.append((block_q, block_u))
        if len(blocks_q) % 100 == 0 or len(blocks_q) == num:
            print(f"RP: {len(blocks_q)}/{num}  ({time.time() - t0:.0f}s)", flush=True)

stack_pat_q = np.stack(blocks_q, axis=0)
stack_pat_u = np.stack(blocks_u, axis=0)
stack_pat_p = np.sqrt(stack_pat_q**2 + stack_pat_u**2)
np.save('stack_pat_q_block11.npy', stack_pat_q)
np.save('stack_pat_u_block11.npy', stack_pat_u)

var_patch_q = np.var(stack_pat_q, axis=0)
var_patch_u = np.var(stack_pat_u, axis=0)
var_patch_p = np.var(stack_pat_p, axis=0)
skew_patch_q = skew(stack_pat_q, axis=0, bias=False)
skew_patch_u = skew(stack_pat_u, axis=0, bias=False)
skew_patch_p = skew(stack_pat_p, axis=0, bias=False)
np.save('var_patch_q_block11.npy', var_patch_q)
np.save('var_patch_u_block11.npy', var_patch_u)
np.save('var_patch_p_block11.npy', var_patch_p)
np.save('skew_patch_q_block11.npy', skew_patch_q)
np.save('skew_patch_u_block11.npy', skew_patch_u)
np.save('skew_patch_p_block11.npy', skew_patch_p)
print(f"RP listo -- {time.time() - t0:.0f}s total", flush=True)


# ============================================================
# ====================== ENTROPY FUNC ========================
# ============================================================
def compute_entropy(stack, bins):
    M, nx, ny = stack.shape
    R = len(bins) - 1
    Npix = nx * ny
    digitized = np.digitize(stack, bins) - 1
    digitized = np.clip(digitized, 0, R - 1)
    digitized = digitized.reshape(M, Npix)
    pixel_ids = np.arange(Npix)
    combined = (digitized * Npix + pixel_ids).ravel()
    counts = np.bincount(combined, minlength=R * Npix).reshape(R, Npix)
    p = counts / M
    entropy = -np.sum(np.where(p > 0, p * np.log(p), 0), axis=0)
    return entropy.reshape(nx, ny)


# ============================================================
# ======================= d11s6 SECTOR ========================
# Fixed model, independent of the GP configuration. GENERATED FROM SCRATCH: no
# earlier cache is reused, because everything previous had been generated together
# with an RP run in block_4.
# ============================================================
# foreg_generator crea su PROPIA subcarpeta 'd11s6' (=dust_model+sync_model,
# hard-coded, not configurable) inside the current working directory, so the call
# is made from a fresh parent directory ('block11_regen/') to keep it from
# escribiendo en 'block11_regen/d11s6/', sin colisionar con el 'Entropy/
# colliding with the older 'd11s6/' folder or anything else.
d11_parent = os.path.join(OUT_DIR, 'block11_regen')
os.makedirs(d11_parent, exist_ok=True)
os.chdir(d11_parent)
d11_dir = os.path.join(d11_parent, 'd11s6')
last_file = os.path.join(d11_dir, f'{num - 1}fg.npz')
if os.path.exists(last_file):
    print(f"\nd11s6: reusing {{i}}fg.npz already generated in {d11_dir} (this same run).", flush=True)
else:
    print(f"\nd11s6: generating {num} realizations from scratch in {d11_dir}...", flush=True)
    t0 = time.time()
    foreg_generator(num, nside, FREQS_CMB_S4, D11_DUST_MODEL, D11_SYNC_MODEL, False)
    print(f"d11s6: generacion lista ({time.time() - t0:.0f}s)", flush=True)
os.chdir(OUT_DIR)

print("d11s6: cargando {i}fg.npz...", flush=True)
t0 = time.time()
arrays = []
for i in range(num):
    arrays.append(np.load(os.path.join(d11_dir, f'{i}fg.npz'))['foreg_block_qu'].astype(float))
    if (i + 1) % 200 == 0 or i == num - 1:
        print(f"  d11s6: {i + 1}/{num}  ({time.time() - t0:.0f}s)", flush=True)

stack_d11_full = np.stack(arrays, axis=0)
stack_d11_q = stack_d11_full[:, 0, 0, :, :]
stack_d11_u = stack_d11_full[:, 0, 1, :, :]
stack_d11_p = np.sqrt(stack_d11_q**2 + stack_d11_u**2)
np.save('stack_d11_q_block11.npy', stack_d11_q)
np.save('stack_d11_u_block11.npy', stack_d11_u)

var_d11_q = np.var(stack_d11_q, axis=0)
var_d11_u = np.var(stack_d11_u, axis=0)
var_d11_p = np.var(stack_d11_p, axis=0)
skew_d11_q = skew(stack_d11_q, axis=0, bias=False)
skew_d11_u = skew(stack_d11_u, axis=0, bias=False)
skew_d11_p = skew(stack_d11_p, axis=0, bias=False)
np.save('var_d11_q_block11.npy', var_d11_q)
np.save('var_d11_u_block11.npy', var_d11_u)
np.save('var_d11_p_block11.npy', var_d11_p)
np.save('skew_d11_q_block11.npy', skew_d11_q)
np.save('skew_d11_u_block11.npy', skew_d11_u)
np.save('skew_d11_p_block11.npy', skew_d11_p)
print(f"d11s6 listo -- {time.time() - t0:.0f}s total", flush=True)


# ============================================================
# ======================= GP SECTOR ===========================
# GENERATED FROM SCRATCH (Entropy_{label}/ from earlier runs is not reused
# anteriores): carpetas nuevas Entropy_block11_{label}/, una por config.
# ============================================================
block_n = 'block_11'
ilc_mask = get_mask_for_block(block_n, nside)
dataset_type = ['traing_set', 'validation_set', 'testing_set']

stack_yp_q_by_label, stack_yp_u_by_label, stack_yp_p_by_label = {}, {}, {}
var_YP_by_label, skew_YP_by_label = {}, {}  # {label: {'q':.., 'u':.., 'p':..}}

for config_idx, label in enumerate(GP_LABELS, 1):
    disp = GP_DISPLAY[label]
    print(f"\n=== {disp} ({label}) -- config {config_idx}/{len(GP_LABELS)} ===", flush=True)
    save_data_dir = os.path.join(BASE_DIR, f'Entropy_block11_{label}') + '/'
    gp_obs_dir = os.path.join(save_data_dir, 'observed_flat_block_map', 'training_set')

    if os.path.exists(os.path.join(gp_obs_dir, 'cmb', f'cmb{num - 1}.npy')):
        print(f"  {disp}: reusing simulations already generated in {save_data_dir} (this same run).", flush=True)
    else:
        print(f"  {disp}: simulando en {save_data_dir} (data_simulation + data_preprocessing)...", flush=True)
        Data_parameters = {
            'data_config_random': DATA_CONFIGS[label],
            'freqs': FREQS_CMB_S4, "output_freq": 220, "beams": np.zeros_like(FREQS_CMB_S4),
            "output_beam": 13.0, "sens": np.zeros_like(FREQS_CMB_S4), "nside": nside,
            "save_data_dir": save_data_dir, "save_result_dir": 'DATA_results/',
            "is_half_split_map": True, "is_polarization_data": True,
            'is_fullsky': False, "block_n": block_n, 'padding': False,
            "dataset_type": dataset_type, "N_sky_maps": [num, 1, 1],
            "N_noise_maps": [1, 1, 1], "N_threads_preprocessing": 1, "component": 'QU'
        }
        ILC_parameters = {"using_ilc_cmbmap": False, "ilc_mask": ilc_mask, "ILC_N_threads": 1}
        Training_CNN_parameters = {"iteration": 3e1, "batch_size": 1, "learning_rate": 0.01,
                                    "device_ids": [0], "CNN_model": 'CMBFSCNN_level3'}
        conf_paras = {**Data_parameters, **ILC_parameters, **Training_CNN_parameters}

        t0 = time.time()
        cmbfcnn = CMBFSCNN(conf_paras)
        cmbfcnn.data_simulation()
        print(f"  {disp}: data_simulation lista ({time.time() - t0:.0f}s), arrancando data_preprocessing...", flush=True)
        t0 = time.time()
        cmbfcnn.data_preprocessing()
        print(f"  {disp}: data_preprocessing lista ({time.time() - t0:.0f}s)", flush=True)

    t0 = time.time()
    fore = []
    for i in range(num):
        cmb = np.load(os.path.join(gp_obs_dir, 'cmb', f'cmb{i}.npy'))
        total = np.load(os.path.join(gp_obs_dir, 'total', f'total{i}.npy'))
        fore.append(total - cmb)
        if (i + 1) % 200 == 0 or i == num - 1:
            print(f"  {disp}: {i + 1}/{num}  ({time.time() - t0:.0f}s)", flush=True)

    stack_full = np.stack(fore, axis=0)
    sq = stack_full[:, 0, 0, :, :]
    su = stack_full[:, 0, 1, :, :]
    sp = np.sqrt(sq**2 + su**2)
    np.save(f'stack_yp_q_{label}_block11.npy', sq)
    np.save(f'stack_yp_u_{label}_block11.npy', su)

    v = {'q': np.var(sq, axis=0), 'u': np.var(su, axis=0), 'p': np.var(sp, axis=0)}
    s = {'q': skew(sq, axis=0, bias=False), 'u': skew(su, axis=0, bias=False), 'p': skew(sp, axis=0, bias=False)}
    for comp in ('q', 'u', 'p'):
        np.save(f'var_YP_{comp}_{label}_block11.npy', v[comp])
        np.save(f'skew_YP_{comp}_{label}_block11.npy', s[comp])

    stack_yp_q_by_label[label] = sq
    stack_yp_u_by_label[label] = su
    stack_yp_p_by_label[label] = sp
    var_YP_by_label[label] = v
    skew_YP_by_label[label] = s
    print(f"{disp} listo -- {time.time() - t0:.0f}s total", flush=True)


# ============================================================
# ====================== ENTROPIAS ===========================
# Global bins derived from RP + d11s6 + GP-baseline ONLY (the three models in
# the paper). Including W3..W8_multi here would stretch the global range with
# their much larger spread and dilute the resolution for
# RP/d11s6/baseline. W3..W8_multi are then binned with these same bins
# (compute_entropy already clips to [0, R-1]).
#
# ============================================================
print("\nCalculando entropia (RP, d11s6, y las 5 configs de GP)...", flush=True)
M = num
R = M // fact
global_min = min(stack_pat_p.min(), stack_d11_p.min(), stack_yp_p_by_label['baseline'].min())
global_max = max(stack_pat_p.max(), stack_d11_p.max(), stack_yp_p_by_label['baseline'].max())
bins = np.linspace(global_min, global_max, R + 1)

# Q, U and P, using the SAME bins (derived from P alone) for the three.
# This is a quirk of the original script rather than a bug being fixed here;
# it is reproduced as-is so that the published figure can be recovered.
entropy_patch = {c: compute_entropy(s, bins) for c, s in
                  [('q', stack_pat_q), ('u', stack_pat_u), ('p', stack_pat_p)]}
entropy_d11 = {c: compute_entropy(s, bins) for c, s in
               [('q', stack_d11_q), ('u', stack_d11_u), ('p', stack_d11_p)]}
for comp in ('q', 'u', 'p'):
    np.save(f'entropy_patch_{comp}_block11.npy', entropy_patch[comp])
    np.save(f'entropy_d11_{comp}_block11.npy', entropy_d11[comp])

entropy_YP_by_label = {}
for label in GP_LABELS:
    ent = {'q': compute_entropy(stack_yp_q_by_label[label], bins),
           'u': compute_entropy(stack_yp_u_by_label[label], bins),
           'p': compute_entropy(stack_yp_p_by_label[label], bins)}
    for comp in ('q', 'u', 'p'):
        np.save(f'entropy_YP_{comp}_{label}_block11.npy', ent[comp])
    entropy_YP_by_label[label] = ent
    print(f"  entropia lista: {GP_DISPLAY[label]}", flush=True)
print("Entropia lista.", flush=True)


# ============================================================
# ========= FIGURAS Entropy/Variance/Skewness (P) =============
# GP-baseline, d11s6 and RP only: the three models that appear in the paper,
# with the same style as model_stats_4.py (bins=50, font size 16, decreasing
# los 5 widths entre si o contra RP/d11s6, usar plot_widths_comparisons.py
# alpha).
# ============================================================
ENTROPY_REF = np.log(R)


def hist_group(curves, xlog, fname, xlabel=None, entropy_ref=None):
    plt.figure()
    alphas = [1.0, 0.85, 0.7]
    for (label, arr, color), a in zip(curves, alphas):
        bins_ = np.logspace(np.log10(arr.min()), np.log10(arr.max()), 50) if xlog else 50
        plt.hist(arr.ravel(), bins=bins_, alpha=a, log=True, label=label, color=color)
    for label, arr, color in curves:
        plt.axvline(np.mean(arr), linestyle='dotted', linewidth=2, color=color)
    if entropy_ref is not None:
        plt.axvline(entropy_ref, linestyle='dotted', color='black')
    if xlog:
        plt.xscale('log')
    ax = plt.gca()
    if xlog:
        ax.xaxis.set_major_locator(LogLocator(base=10, numticks=10))
    else:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=10))
    if xlabel:
        plt.xlabel(xlabel)
    plt.tick_params(axis='both', which='major', labelsize=16)
    plt.legend(fontsize=16)
    plt.tight_layout()
    plt.savefig(fname)
    plt.close()
    print(f'guardado: {fname}', flush=True)


for comp, ent_yp, ent_d11, ent_pat, v_yp, v_d11, v_pat, s_yp, s_d11, s_pat in [
    ('Q', entropy_YP_by_label['baseline']['q'], entropy_d11['q'], entropy_patch['q'],
     var_YP_by_label['baseline']['q'], var_d11_q, var_patch_q,
     skew_YP_by_label['baseline']['q'], skew_d11_q, skew_patch_q),
    ('U', entropy_YP_by_label['baseline']['u'], entropy_d11['u'], entropy_patch['u'],
     var_YP_by_label['baseline']['u'], var_d11_u, var_patch_u,
     skew_YP_by_label['baseline']['u'], skew_d11_u, skew_patch_u),
    ('P', entropy_YP_by_label['baseline']['p'], entropy_d11['p'], entropy_patch['p'],
     var_YP_by_label['baseline']['p'], var_d11_p, var_patch_p,
     skew_YP_by_label['baseline']['p'], skew_d11_p, skew_patch_p),
]:
    curves_entropy = [('GP', ent_yp, COLORS['GP']), ('d11s6', ent_d11, COLORS['d11s6']),
                       ('RP', ent_pat, COLORS['RP'])]
    curves_var = [('GP', v_yp, COLORS['GP']), ('d11s6', v_d11, COLORS['d11s6']),
                  ('RP', v_pat, COLORS['RP'])]
    curves_skew = [('GP', s_yp, COLORS['GP']), ('d11s6', s_d11, COLORS['d11s6']),
                   ('RP', s_pat, COLORS['RP'])]

    hist_group(curves_entropy, xlog=False, fname=f'Entropy{comp}_block11.pdf',
               xlabel='Shannon Entropy', entropy_ref=ENTROPY_REF)
    hist_group(curves_var, xlog=True, fname=f'Variance{comp}_block11.pdf')
    hist_group(curves_skew, xlog=False, fname=f'Skewness{comp}_block11.pdf')


# ============================================================
# ==================== BB SPECTRA ============================
# Identical to the original: plain disc mask, Block2Full(.T), nlb=12.
# Extended to the five GP configurations (the original did GP-baseline only).
# ============================================================
print("\nBuilding the mask and the NaMaster workspace for C_ell^BB...", flush=True)
_vec = hp.ang2vec(316., -56., lonlat=True)
_ipix = hp.query_disc(nside, _vec, np.radians(14.))
_mask_raw = np.zeros(12 * nside**2)
_mask_raw[_ipix] = 1.0
mask = nmt.mask_apodization(_mask_raw, aposize=0.5, apotype='Smooth')

b = nmt.NmtBin.from_nside_linear(nside, nlb=12)
ell = b.get_effective_ells()


def make_field(q, u):
    return nmt.NmtField(mask, [q, u], purify_b=True)


f0 = make_field(np.zeros(12 * nside**2), np.zeros(12 * nside**2))
w = nmt.NmtWorkspace()
w.compute_coupling_matrix(f0, f0, b)
del f0


def clbb(q_healpix, u_healpix):
    f = make_field(q_healpix, u_healpix)
    cl = w.decouple_cell(nmt.compute_coupled_cell(f, f))
    return cl[3]


def patch_to_healpix(patch_128x128, block_n=11):
    return Block2Full(patch_128x128.T, block_n=block_n).full()


def clbb_batch(name, q_stack, u_stack):
    t0 = time.time()
    n = len(q_stack)
    print(f"\nBB {name} ({n} realizations)...", flush=True)
    out = np.zeros((n, len(ell)))
    for i in range(n):
        out[i] = clbb(patch_to_healpix(q_stack[i]), patch_to_healpix(u_stack[i]))
        if (i + 1) % 200 == 0 or i == n - 1:
            print(f"  {name}: {i + 1}/{n}  ({time.time() - t0:.0f}s)", flush=True)
    return out


clbb_RP = clbb_batch('RP', [q for q, u in stack_maps_RP], [u for q, u in stack_maps_RP])
clbb_d11 = clbb_batch('d11s6', stack_d11_q, stack_d11_u)
clbb_by_label = {label: clbb_batch(GP_DISPLAY[label], stack_yp_q_by_label[label], stack_yp_u_by_label[label])
                  for label in GP_LABELS}

sel = (ell > 50) & (ell < 260)
print("\n=== Scatter relativo <sigma/mean> (50 < ell < 260) ===", flush=True)
all_cls = [('RP', clbb_RP), ('d11s6', clbb_d11)] + [(GP_DISPLAY[l], clbb_by_label[l]) for l in GP_LABELS]
for nombre, cl in all_cls:
    media = cl.mean(axis=0)
    rel_scat = np.mean(cl.std(axis=0)[sel] / (media[sel] + 1e-30))
    print(f"  {nombre:6s}: {rel_scat:.4f}", flush=True)

# --- main paper figure: GP, d11s6, RP ---
fig, ax = plt.subplots(figsize=(7, 4))
for nombre, cl in [('GP', clbb_by_label['baseline']), ('d11s6', clbb_d11), ('RP', clbb_RP)]:
    media = cl.mean(axis=0)
    p16, p84 = np.percentile(cl, [16, 84], axis=0)
    ax.plot(ell[sel], media[sel], color=COLORS[nombre], label=nombre)
    ax.fill_between(ell[sel], p16[sel], p84[sel], color=COLORS[nombre], alpha=0.3)
ax.set_xlabel(r'$\ell$', fontsize=14)
ax.set_ylabel(r'$C_\ell^{BB}\ [\mu\mathrm{K}^2]$', fontsize=14)
ax.set_yscale('log')
ax.legend(fontsize=13)
ax.tick_params(labelsize=12)
plt.tight_layout()
plt.savefig('ClBB_foregrounds_block11.pdf')
plt.close()
print("\nFigura guardada: ClBB_foregrounds_block11.pdf", flush=True)

# --- guardado de TODOS los Cl^BB (7 grupos), array completo por
# per realization, so that any percentile or multipole window can be replotted
# recalcular ---
save_dict = {'ell': ell, 'clbb_RP': clbb_RP, 'clbb_d11s6': clbb_d11}
for label in GP_LABELS:
    save_dict[f'clbb_{label}'] = clbb_by_label[label]
np.savez('clbb_data_block11_all.npz', **save_dict)
print("Datos guardados: clbb_data_block11_all.npz (RP, d11s6, y las 5 configs de GP)", flush=True)
print("\nDONE.", flush=True)
