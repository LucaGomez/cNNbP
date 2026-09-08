#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
S4L_W8_extra_FMs.py

Evaluates the GP-W8 network against the two foreground models that are never
seen during training, d12s7 and d4s2, in a single pass per test set.

The architecture is the same L3 with n_feats=128 used everywhere else; only
the test set changes. Each test set brings its own NaMaster mask, so a
separate workspace is built for each.

Run it from the parent directory that contains Pat/, YP/, d11/, d12s7/ and
d4s2/ as siblings, the same place as S4L_compare.py.
"""
import os
import sys
import pickle
import numpy as np
import torch
import matplotlib.pyplot as plt
import pymaster as nmt
from tqdm import tqdm

'''Configuracion
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
'''
CHECKPOINT = os.path.join('YP', 'Results', 'L3_d1s1_W8.pth')
LABEL = 'L3_d1s1_W8'
TEST_FMS = ['d12s7', 'd4s2']
FM_TO_FOLDER = {'d12s7': 'd12s7', 'd4s2': 'd4s2'}
COLORS = {'d12s7': 'tab:purple', 'd4s2': 'tab:brown'}

FILTS = 128

# simulation.py/spherical.py/model_LV3net.py son los mismos en todas las
# carpetas -- se importan desde d12s7 (podria ser cualquiera).
sys.path.insert(0, FM_TO_FOLDER['d12s7'])
from simulation import block_upgrade
from spherical import blockPlane2sphere_mult
from model_LV3net import CMBFSCNN_lv3_2o

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(device)

'''Load the network ONCE: the same architecture is used for both test sets
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
'''
if not os.path.exists(CHECKPOINT):
    raise FileNotFoundError(f"No encuentro {CHECKPOINT}")

# freqs is needed for in_channels; it is read from the d12s7 sim_params,
# es la misma config de bandas en todas las carpetas
with open(os.path.join(FM_TO_FOLDER['d12s7'], 'sim_params.pkl'), 'rb') as f:
    _sp = pickle.load(f)
freqs = _sp['freqs']

net = CMBFSCNN_lv3_2o(in_channels=2 * len(freqs), out_channels=2, n_feats=FILTS).to(device)
net.load_state_dict(torch.load(CHECKPOINT, map_location=device))
net.eval()
print(f'cargado: {CHECKPOINT}')

'''Loop por test set
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
'''
results = {}

for test_fm in TEST_FMS:
    test_folder = FM_TO_FOLDER[test_fm]
    print(f'\n=== test set: {test_fm} ===')

    with open(os.path.join(test_folder, 'sim_params.pkl'), 'rb') as fh:
        sim_params = pickle.load(fh)
    nside = sim_params['nside']
    nlb = sim_params['nlb']
    rad_max = sim_params['rad_max']
    num_test = sim_params.get('num_test', 300)
    lmax = 3 * nside - 1
    lmin = np.pi / np.radians(rad_max)

    mask = np.load(os.path.join(test_folder, 'Results', 'mask.npy'))
    tools = np.load(os.path.join(test_folder, 'Results', 'tools.npy'))

    # NaMaster con workspace cacheado (ver S4L_compare.py)
    b_nmt = nmt.NmtBin.from_nside_linear(nside, nlb=nlb, is_Dell=False)
    f_dummy = nmt.NmtField(mask, [np.zeros_like(mask), np.zeros_like(mask)],
                            beam=None, purify_b=True, purify_e=False)
    w_nmt = nmt.NmtWorkspace()
    w_nmt.compute_coupling_matrix(f_dummy, f_dummy, b_nmt)
    ll_nmt = b_nmt.get_effective_ells()

    def nah_master_fast(cmb_qu):
        f_qu = nmt.NmtField(mask, cmb_qu, beam=None, purify_b=True, purify_e=False)
        cl_coupled = nmt.compute_coupled_cell(f_qu, f_qu)
        dl_22 = w_nmt.decouple_cell(cl_coupled)
        return ll_nmt, dl_22

    res = {'ll': None, 'e_r': [], 'e_t': [], 'b_r': [], 'b_t': [],
           'ratio_EE': [], 'ratio_BB': [],
           'Q_mean': [], 'Q_max': [], 'U_mean': [], 'U_max': [], 'lmin': lmin, 'lmax': lmax}

    for j in tqdm(range(num_test)):
        data = np.load(os.path.join(test_folder, 'Results', 'Test_set', f'{j}te.npz'))
        box_cont = data['box_cont']
        box_cmb = data['box_cmb']
        fact = data['fact']
        clee_tar = data['clee_tar']
        clbb_tar = data['clbb_tar']

        inp_q = torch.tensor(box_cont[:, 0])
        inp_u = torch.tensor(box_cont[:, 1])
        inp = torch.cat((inp_q, inp_u), dim=0).unsqueeze(0).to(torch.float32).to(device)

        tar_q = box_cmb[0] * fact
        tar_u = box_cmb[1] * fact
        tar = np.array([tar_q, tar_u])

        with torch.no_grad():
            pred = net(inp).squeeze()
        rec = pred.cpu().numpy() * fact
        res_diff = rec - tar

        resq, resu = res_diff[0], res_diff[1]
        histq = resq[resq != 0]
        histu = resu[resu != 0]
        res['Q_mean'].append(np.mean(np.abs(histq)))
        res['Q_max'].append(np.max(np.abs(histq)))
        res['U_mean'].append(np.mean(np.abs(histu)))
        res['U_max'].append(np.max(np.abs(histu)))

        cmb_block_rec = block_upgrade(rec, tools, nside)
        sp_rec_q = blockPlane2sphere_mult(cmb_block_rec[0], nside=nside, block_n='block_11')
        sp_rec_u = blockPlane2sphere_mult(cmb_block_rec[1], nside=nside, block_n='block_11')
        mp_qu_rec = [sp_rec_q, sp_rec_u]

        ll, clsn_rec = nah_master_fast(mp_qu_rec)
        clee_rec = clsn_rec[0]
        clbb_rec = clsn_rec[3]

        res['ll'] = ll
        res['e_r'].append(clee_rec)
        res['e_t'].append(clee_tar)
        res['b_r'].append(clbb_rec)
        res['b_t'].append(clbb_tar)
        res['ratio_EE'].append(clee_rec / clee_tar)
        res['ratio_BB'].append(clbb_rec / clbb_tar)

    results[test_fm] = res

    np.savez(
        f'Cls_rt_width_{LABEL}_test{test_fm}.npz',
        ll=res['ll'],
        e_r=np.array(res['e_r']),
        e_t=np.array(res['e_t']),
        b_r=np.array(res['b_r']),
        b_t=np.array(res['b_t']),
    )
    print(f'--- {LABEL} sobre {test_fm} ---')
    print('Mean/Max Q residual:', np.mean(res['Q_mean']), np.mean(res['Q_max']))
    print('Mean/Max U residual:', np.mean(res['U_mean']), np.mean(res['U_max']))

'''Comparison figure: d12s7 vs d4s2, same network
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
'''
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharex=True)

for test_fm in TEST_FMS:
    res = results[test_fm]
    ll = res['ll']
    num_test = len(res['ratio_EE'])
    ratio_EE = np.array(res['ratio_EE'])
    ratio_BB = np.array(res['ratio_BB'])

    ee_mean = np.mean(ratio_EE, axis=0)
    ee_err = np.std(ratio_EE, axis=0) / np.sqrt(num_test)
    bb_mean = np.mean(ratio_BB, axis=0)
    bb_err = np.std(ratio_BB, axis=0) / np.sqrt(num_test)

    axes[0].errorbar(ll, ee_mean, yerr=ee_err, fmt='o', markersize=3, capsize=3,
                      color=COLORS[test_fm], label=f'{LABEL} -- test {test_fm}')
    axes[1].errorbar(ll, bb_mean, yerr=bb_err, fmt='o', markersize=3, capsize=3,
                      color=COLORS[test_fm], label=f'{LABEL} -- test {test_fm}')

axes[0].axhline(1, color='k', linestyle='--', linewidth=0.8)
axes[1].axhline(1, color='k', linestyle='--', linewidth=0.8)
axes[0].set_title('EE')
axes[1].set_title('BB')
for ax in axes:
    ax.set_xlabel(r'$\ell$')
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.legend(fontsize=9)
axes[0].set_ylabel(r'$\langle C_\ell^{\rm Rec}/C_\ell^{\rm True} \rangle$')
fig.suptitle(f'{LABEL} -- d12s7 vs d4s2')

plt.tight_layout()
plt.savefig(f'Cls_ratio_comparison_width_{LABEL}_d12s7_d4s2.png', dpi=150)
plt.close()
print(f'Figure saved: Cls_ratio_comparison_width_{LABEL}_d12s7_d4s2.png')
