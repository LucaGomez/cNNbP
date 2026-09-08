#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
S3_extra_FM.py

Builds the test sets (and only the test sets) for the additional dust/sync
model combinations used to probe generalization to foreground models that
were never seen during training, namely d4s2 and d12s7.

The geometry is identical to that of Pat/, YP/ and d11/ (same block_11
patch, same mask), so that the resulting test sets are directly comparable
with the ones used for the training models.

Run it from the parent directory that contains Pat/, YP/ and d11/ as
siblings. It creates one new folder per combination (for example 'd12s7/'
and 'd4s2/') with the same internal structure as the others, and does not
modify Pat/, YP/ or d11/: those are used only as the source of the shared
modules, which are identical in all three.
"""
import os
import sys
import pickle
import random
import numpy as np
import healpy as hp
import pymaster as nmt
from tqdm import tqdm

sys.path.insert(0, 'd11')
from simulation import (Cls_gen, params, coverage_map, reduct_tools_from_coverage,
                         frequency_blocks_test, block_upgrade)
from spherical import blockPlane2sphere_mult
from nah_master import nah_master

'''Combinaciones a generar (dust_model, sync_model) -- presets estandar de
PySM3 with custom_foreg=False, following the same logic as d11s6/S3L.py
pero sin el modelo custom).
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
'''
EXTRA_FMS = [('d12', 's7'), ('d4', 's2')]

'''Geometry parameters, identical to Pat/YP/d11 (same block_11 patch and
same mask) so that the test sets are comparable with one another.
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
'''
nside = 256
freqs = np.array([30, 40, 85, 95, 145, 155, 220, 270])
beams = np.array([72.8, 72.8, 25.5, 22.7, 25.5, 22.7, 13, 13]) / 60
sens = np.array([3.74, 4.73, 0.93, 0.82, 1.25, 1.34, 3.48, 8.08])
lks = np.array([60, 60, 60, 60, 65, 65, 65, 65])
aks = np.array([-2.2, -2.2, -2.2, -2.2, -3.1, -3.1, -3.1, -3.1])
out_freq_i = 6
custom = False
r = 0
rad_std = 6
rad_max = 14
rad_num = 50
cent_vec = hp.ang2vec(2.548, 5.515)
cent = (316, -56)
max_hit = 20
lmax = 3 * nside - 1
lmin = int(np.pi / np.radians(rad_max))
ap = 0.5
nlb = 12
num_test = 300
random.seed(7)

pars = params()
Cls, ell = Cls_gen(pars, r, lmax)
coverage = coverage_map(nside, cent_vec, rad_std, rad_max, rad_num, max_hit)
coverage[coverage != hp.UNSEEN] = 1
tools = reduct_tools_from_coverage(coverage)
mask = np.ones(hp.nside2npix(nside))
mask[coverage == hp.UNSEEN] = 0
mask = nmt.mask_apodization(mask, aposize=ap, apotype="Smooth")

'''One test set per combination, each in its own new folder
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
'''
for dust_model, sync_model in EXTRA_FMS:
    folder_name = dust_model + sync_model
    print(f'--- Generando test set: {folder_name} ---')

    os.makedirs(os.path.join(folder_name, 'Results', 'Test_set'), exist_ok=True)
    np.save(os.path.join(folder_name, 'Results', 'mask.npy'), mask)
    np.save(os.path.join(folder_name, 'Results', 'tools.npy'), tools)

    for j in tqdm(range(num_test)):
        box_cont, box_cmb, fact, fgmaps, ilcmaps = frequency_blocks_test(
            nside, freqs, out_freq_i, beams, sens, lks, aks, coverage, tools,
            dust_model, sync_model, lmax, lmin, Cls, custom_foreg=custom)

        cmb_block = block_upgrade(box_cmb * fact, tools, nside)
        sp_tar_q = blockPlane2sphere_mult(cmb_block[0], nside=nside, block_n='block_11')
        sp_tar_u = blockPlane2sphere_mult(cmb_block[1], nside=nside, block_n='block_11')
        mp_qu_tar = [sp_tar_q, sp_tar_u]

        ll, clsn_tar = nah_master(mp_qu_tar, mask, bl=None, nside=nside, nlb=nlb)
        clee_tar = clsn_tar[0]
        clbb_tar = clsn_tar[3]

        np.savez(
            os.path.join(folder_name, 'Results', 'Test_set', f'{j}te.npz'),
            box_cont=box_cont, box_cmb=box_cmb, fact=fact, ell=np.arange(lmax + 1),
            ll=ll, clee_tar=clee_tar, clbb_tar=clbb_tar, fgmaps=fgmaps, ilcmaps=ilcmaps
        )

    sim_params = {
        'nside': nside, 'freqs': freqs, 'out_freq_i': out_freq_i, 'beams': beams,
        'sens': sens, 'lks': lks, 'aks': aks, 'dust': dust_model, 'sync': sync_model,
        'custom_foreg': custom, 'r': r, 'rad_std': rad_std, 'rad_max': rad_max,
        'rad_num': rad_num, 'cent_vec': cent_vec, 'cent': cent, 'max_hit': max_hit,
        'ap': ap, 'nlb': nlb, 'lmax': lmax, 'lmin': lmin, 'YP': False,
        'num_test': num_test,
    }
    with open(os.path.join(folder_name, 'sim_params.pkl'), 'wb') as f:
        pickle.dump(sim_params, f)

print('Listo.')
