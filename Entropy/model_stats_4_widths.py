# ============================================================
# model_stats_4_widths.py
#
# Variant of model_stats_4.py that compares the entropy, variance and skewness of
# GP con distintos niveles de variabilidad (baseline, W3, W6, W8,
# W8_multi) against the fixed d11s6 and RP models, which do not depend on the GP
# se calculan una sola vez y se reusan).
#
# Morphological complexity is not included: the wavelet-based calculation is very
# expensive and is not needed for this comparison. It can be added later
# following the same pattern if required.
#
# Each GP configuration is simulated in its OWN folder (Entropy_{label}/) so that
# the configurations do not overwrite one another, following the same convention
# as FYP/FYPt elsewhere in the pipeline.
#
# Besides the three comparison figures, the per-pixel arrays are saved as .npy
# VarianceP_widths.pdf, SkewnessP_widths.pdf), todos los arrays
# derivados por config (entropy_YP_p_{label}.npy, var_YP_p_{label}.npy,
# so the histograms can be replotted without recomputing them.
# ============================================================

import os
import sys
import time
import numpy as np
import matplotlib.pyplot as plt

import healpy as hp
import pysm3 as pysm
import pysm3.units as u

from scipy.stats import skew

from spherical import sphere2piecePlane, piecePlane2blocks
from cmbfscnn.utils import *
from cmbfscnn.CMBFS import CMBFSCNN

from matplotlib.ticker import LogLocator, MaxNLocator

num = 1000
fact = 10
NSIDE = 128
nside = NSIDE

BASE_DIR = '/n/holylabs/LABS/protopapas_lab/Users/lgomez/cNNbP_rep/'
OUT_DIR = os.path.dirname(os.path.abspath(__file__)) if '__file__' in dir() else '.'

"""
model_stats_4_widths.py

Pixel-level variance, skewness and Shannon entropy of the GP width variants
(GP-W3, GP-W6, GP-W8 and GP-W8M) compared against the fixed d11s6 and RP
models, which do not depend on the GP configuration.

Each GP configuration is simulated in its own directory (Entropy_{label}/)
so that the configurations do not overwrite one another.

Besides the three comparison figures, the per-pixel arrays are saved as .npy
so that the histograms can be replotted without recomputing them.

Two conventions matter for reproducibility:
  - The entropy binning is global and derived from RP + d11s6 + GP-baseline
    only. Including the wide configurations in the range calculation would
    stretch it and artificially lower the entropy of the other three.
    Values outside the range fall in the extreme bin (compute_entropy clips
    to [0, R-1]).
  - A cached realization stack is reused only if it contains exactly `num`
    realizations. A stale cache with fewer realizations silently corrupts
    the skewness and entropy, so the shape is validated before reuse.
"""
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
CONFIG_COLORS = {'baseline': 'tab:gray', 'W3': 'tab:blue', 'W6': 'tab:cyan',
                  'W8': 'tab:orange', 'W8_multi': 'tab:red'}


def gp_display_label(label):
    # 'baseline' is the standard GP model ('one', 0.05/0.1); it is labelled simply 'GP'
    return 'GP' if label == 'baseline' else f'GP-{label}'


def map_rotator(orig_map, lon, lat):
    rot = hp.Rotator(deg=True, rot=[lon, lat, 0])
    return rot.rotate_map_pixel(orig_map)


# ============================================================
# ===================== RP (patch) SECTOR =====================
# Fixed model, independent of the GP configuration: computed or reused only once
# ============================================================

os.chdir(OUT_DIR)
# Reuse the cache ONLY if it holds exactly 'num' realizations. A stale cache with
# fewer realizations (for instance from a quick test) silently produced wrong
# (skew/entropy) muy ruidosas por bajo n, sin ningun aviso.
_cache_ok = False
if os.path.exists('stack_pat_q.npy') and os.path.exists('stack_pat_u.npy'):
    _cached_q = np.load('stack_pat_q.npy')
    if _cached_q.shape[0] == num:
        _cache_ok = True
    else:
        print(f"RP: stack_pat_q.npy encontrado pero con {_cached_q.shape[0]} "
              f"realizations (expected {num}); discarding the cache and regenerating.", flush=True)

if _cache_ok:
    print("RP: reusando stack_pat_q.npy / stack_pat_u.npy existentes.", flush=True)
    stack_pat_q = _cached_q
    stack_pat_u = np.load('stack_pat_u.npy')
else:
    print("RP: generando desde cero.", flush=True)
    PRESETS = ["d1", "s2"]
    sky = pysm.Sky(nside=NSIDE, preset_strings=PRESETS)
    map_sky = sky.get_emission(220 * u.GHz)
    map_sky = map_sky.to(u.uK_CMB, equivalencies=u.cmb_equivalencies(220 * u.GHz))
    temp_q = map_sky.value[1]
    temp_u = map_sky.value[2]

    blocks_q, blocks_u = [], []
    while len(blocks_q) < num:
        lon = np.random.uniform(0, 360)
        lat = np.random.uniform(-90, 90)
        rot_map_q = map_rotator(temp_q, lon, lat)
        rot_map_u = map_rotator(temp_u, lon, lat)
        plane_q = sphere2piecePlane(rot_map_q, nside=NSIDE)
        plane_u = sphere2piecePlane(rot_map_u, nside=NSIDE)
        block_q = piecePlane2blocks(plane_q, nside=NSIDE)['block_4']
        block_u = piecePlane2blocks(plane_u, nside=NSIDE)['block_4']
        if np.max(block_q) < 40 and np.max(block_u) < 40:
            blocks_q.append(block_q)
            blocks_u.append(block_u)
            if len(blocks_q) % 100 == 0 or len(blocks_q) == num:
                print(f"RP: {len(blocks_q)}/{num}", flush=True)

    stack_pat_q = np.stack(blocks_q, axis=0)
    stack_pat_u = np.stack(blocks_u, axis=0)
    np.save('stack_pat_q.npy', stack_pat_q)
    np.save('stack_pat_u.npy', stack_pat_u)

stack_pat_p = np.sqrt(stack_pat_q**2 + stack_pat_u**2)
var_patch_p = np.var(stack_pat_p, axis=0)
skew_patch_p = skew(stack_pat_p, axis=0, bias=False)
np.save('var_patch_p.npy', var_patch_p)
np.save('skew_patch_p.npy', skew_patch_p)


# ============================================================
# ======================= d11s6 SECTOR =========================
# Fixed model, independent of the GP configuration: reuses existing {i}fg.npz
# ============================================================

os.chdir(OUT_DIR)
folder_name = 'd11s6'  # los {i}fg.npz viven en Entropy/d11s6/ (ver model_stats_4.py L349-360)
os.chdir(folder_name)
arrays = [np.load(f"{i}fg.npz")['foreg_block_qu'].astype(float) for i in range(num)]
os.chdir(OUT_DIR)

stack_d11_full = np.stack(arrays, axis=0)
stack_d11_q = stack_d11_full[:, 0, 0, :, :]
stack_d11_u = stack_d11_full[:, 0, 1, :, :]
stack_d11_p = np.sqrt(stack_d11_q**2 + stack_d11_u**2)
var_d11_p = np.var(stack_d11_p, axis=0)
skew_d11_p = skew(stack_d11_p, axis=0, bias=False)
np.save('var_d11_p.npy', var_d11_p)
np.save('skew_d11_p.npy', skew_d11_p)


# ============================================================
# ==================== GP: una vez por config ====================
# ============================================================

freqs_CMB_S4 = np.array([220])
Beams_CMB_S4 = np.zeros_like(freqs_CMB_S4)
Sens_CMB_S4 = np.zeros_like(freqs_CMB_S4)
block_n = 'block_11'
dataset_type = ['traing_set', 'validation_set', 'testing_set']
ilc_mask = get_mask_for_block(block_n, nside)

stack_yp_p_by_config = {}
var_YP_p_by_config = {}
skew_YP_p_by_config = {}

for config_idx, (label, data_config) in enumerate(DATA_CONFIGS.items(), 1):
    t_config_start = time.time()
    print(f"\n=== GP config {config_idx}/{len(DATA_CONFIGS)}: {label} ===", flush=True)
    save_data_dir = f'{BASE_DIR}Entropy_{label}/'  # one folder per configuration

    Data_parameters = {
        'data_config_random': data_config,
        'freqs': freqs_CMB_S4, "output_freq": 220, "beams": Beams_CMB_S4,
        "output_beam": 13.0, "sens": Sens_CMB_S4, "nside": nside,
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

    yp_obs_dir = save_data_dir + 'observed_flat_block_map/training_set/'
    yp_last_file = os.path.join(yp_obs_dir, 'cmb', f'cmb{num-1}.npy')

    if os.path.exists(yp_last_file):
        print(f"  reusando simulaciones existentes en {yp_obs_dir}", flush=True)
    else:
        print(f"  simulando en {save_data_dir} (data_simulation + data_preprocessing)...", flush=True)
        t0 = time.time()
        cmbfcnn = CMBFSCNN(conf_paras)
        cmbfcnn.data_simulation()
        print(f"  data_simulation listo ({time.time()-t0:.0f}s), arrancando data_preprocessing...", flush=True)
        t0 = time.time()
        cmbfcnn.data_preprocessing()
        print(f"  data_preprocessing listo ({time.time()-t0:.0f}s)", flush=True)

    os.chdir(yp_obs_dir)
    print(f"  cargando {num} pares cmb/total...", flush=True)
    t0 = time.time()
    fore = []
    for i in range(num):
        fore.append(np.load(f'total/total{i}.npy') - np.load(f'cmb/cmb{i}.npy'))
        if (i + 1) % 200 == 0 or i == num - 1:
            print(f"    {i+1}/{num}  ({time.time()-t0:.0f}s)", flush=True)
    os.chdir(OUT_DIR)

    stack_yp_full = np.stack(fore, axis=0)
    stack_yp_q = stack_yp_full[:, 0, 0, :, :]
    stack_yp_u = stack_yp_full[:, 0, 1, :, :]
    stack_yp_p = np.sqrt(stack_yp_q**2 + stack_yp_u**2)

    var_YP_p = np.var(stack_yp_p, axis=0)
    skew_YP_p = skew(stack_yp_p, axis=0, bias=False)

    np.save(f'var_YP_p_{label}.npy', var_YP_p)
    np.save(f'skew_YP_p_{label}.npy', skew_YP_p)

    stack_yp_p_by_config[label] = stack_yp_p
    var_YP_p_by_config[label] = var_YP_p
    skew_YP_p_by_config[label] = skew_YP_p

    print(f"  config {label} lista -- {time.time()-t_config_start:.0f}s total", flush=True)


# ============================================================
# ====================== ENTROPY FUNC ========================
# (identica a model_stats_4.py)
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


# Global binning derived from RP + d11s6 + GP-baseline ONLY (the three models in
# the paper). Including W3..W8_multi in the range calculation would stretch it
# variabilidad mucho mayor estira el rango global y diluye la resolucion
# and artificially lower the entropy of RP/d11s6/baseline. Values of
# W3..W8_multi falling outside the range end up in the extreme bin
# (compute_entropy already clips to [0, R-1]).
all_p_stacks = [stack_pat_p, stack_d11_p, stack_yp_p_by_config['baseline']]
global_min = min(s.min() for s in all_p_stacks)
global_max = max(s.max() for s in all_p_stacks)
M = num
R = M // fact
bins = np.linspace(global_min, global_max, R + 1)
print("\nGlobal bin range:", global_min, global_max, " N bins:", R, flush=True)

print("Calculando entropia (patch, d11s6, y las 5 configs de GP)...", flush=True)
entropy_patch_p = compute_entropy(stack_pat_p, bins)
entropy_d11_p = compute_entropy(stack_d11_p, bins)
np.save('entropy_patch_p.npy', entropy_patch_p)
np.save('entropy_d11_p.npy', entropy_d11_p)
entropy_YP_p_by_config = {}
for label, s in stack_yp_p_by_config.items():
    entropy_YP_p_by_config[label] = compute_entropy(s, bins)
    np.save(f'entropy_YP_p_{label}.npy', entropy_YP_p_by_config[label])
    print(f"  entropia lista: {label}", flush=True)

print("Outputs por config guardados (entropy_YP_p_*.npy, var_YP_p_*.npy, skew_YP_p_*.npy).", flush=True)


# ============================================================
# ============================ PLOTS =========================
# 7 curvas: d11s6, RP (fijas) + 5 configs de GP
# ============================================================

# Entropy P
plt.figure()
plt.hist(entropy_d11_p.ravel(), bins=50, alpha=0.9, log=True, label='d11s6', color='black')
plt.hist(entropy_patch_p.ravel(), bins=50, alpha=0.9, log=True, label='RP', color='tab:green')
for label, arr in entropy_YP_p_by_config.items():
    plt.hist(arr.ravel(), bins=50, alpha=0.55, log=True, label=gp_display_label(label), color=CONFIG_COLORS[label])
plt.axvline(np.mean(entropy_d11_p), linestyle='dotted', linewidth=2, color='black')
plt.axvline(np.mean(entropy_patch_p), linestyle='dotted', linewidth=2, color='tab:green')
for label, arr in entropy_YP_p_by_config.items():
    plt.axvline(np.mean(arr), linestyle='dotted', linewidth=2, color=CONFIG_COLORS[label])
plt.xlabel('Shannon Entropy')
ax = plt.gca()
ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
plt.tick_params(axis='both', which='major', labelsize=14)
plt.legend(fontsize=10)
plt.tight_layout()
plt.savefig('EntropyP_widths.pdf')
plt.close()

# Variance of P (log-log, as in the original)


def log_bins(x, n=50):
    return np.logspace(np.log10(x.min()), np.log10(x.max()), n)


plt.figure()
plt.hist(var_d11_p.ravel(), bins=log_bins(var_d11_p), alpha=0.9, log=True, label='d11s6', color='black')
plt.hist(var_patch_p.ravel(), bins=log_bins(var_patch_p), alpha=0.9, log=True, label='RP', color='tab:green')
for label, arr in var_YP_p_by_config.items():
    plt.hist(arr.ravel(), bins=log_bins(arr), alpha=0.55, log=True, label=gp_display_label(label), color=CONFIG_COLORS[label])
plt.axvline(np.mean(var_d11_p), linestyle='dotted', linewidth=2, color='black')
plt.axvline(np.mean(var_patch_p), linestyle='dotted', linewidth=2, color='tab:green')
for label, arr in var_YP_p_by_config.items():
    plt.axvline(np.mean(arr), linestyle='dotted', linewidth=2, color=CONFIG_COLORS[label])
plt.xscale('log')
plt.yscale('log')
ax = plt.gca()
ax.xaxis.set_major_locator(LogLocator(base=10, numticks=10))
ax.yaxis.set_major_locator(LogLocator(base=10, numticks=10))
plt.tick_params(axis='both', which='major', labelsize=14)
plt.legend(fontsize=10)
plt.tight_layout()
plt.savefig('VarianceP_widths.pdf')
plt.close()

# Skewness P
plt.figure()
plt.hist(skew_d11_p.ravel(), bins=50, alpha=0.9, log=True, label='d11s6', color='black')
plt.hist(skew_patch_p.ravel(), bins=50, alpha=0.9, log=True, label='RP', color='tab:green')
for label, arr in skew_YP_p_by_config.items():
    plt.hist(arr.ravel(), bins=50, alpha=0.55, log=True, label=gp_display_label(label), color=CONFIG_COLORS[label])
plt.axvline(np.mean(skew_d11_p), linestyle='dotted', linewidth=2, color='black')
plt.axvline(np.mean(skew_patch_p), linestyle='dotted', linewidth=2, color='tab:green')
for label, arr in skew_YP_p_by_config.items():
    plt.axvline(np.mean(arr), linestyle='dotted', linewidth=2, color=CONFIG_COLORS[label])
ax = plt.gca()
ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
plt.tick_params(axis='both', which='major', labelsize=14)
plt.legend(fontsize=10)
plt.tight_layout()
plt.savefig('SkewnessP_widths.pdf')
plt.close()

print("DONE.", flush=True)
