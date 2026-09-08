#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
S4L_compare_widths.py

Variant of S4L_compare.py for the GP width experiment. It evaluates the
networks trained on the different GP variability configurations against a
single test set (TEST_FM, either 'd11s6' or 'RP') in one pass.

All the checkpoints share the same architecture (L3, n_feats=128); what
differs between them is the training set, that is, the amplitude of the SED
parameter variations used to generate GP.

Run it from the parent directory that contains Pat/, YP/ and d11/, the same
place as S4L_compare.py. The checkpoints are expected in YP/Results/.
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
TEST_FM = 'RP'  # 'd11s6' o 'RP'
CHECKPOINTS = [
    'L3_d1s1.pth',
    'L3_d1s1_W3.pth',
    'L3_d1s1_W6.pth',
    'L3_d1s1_W8.pth',
    'L3_d1s1_W8_multi.pth',
]
CHECKPOINT_DIR = os.path.join('YP', 'Results')

FM_TO_FOLDER = {'RP': 'Pat', 'GP': 'YP', 'd11s6': 'd11'}
COLORS = plt.cm.tab10.colors  # un color por checkpoint, no por FM

test_folder = FM_TO_FOLDER[TEST_FM]

# simulation.py/spherical.py/model_*.py son los mismos en las 3 carpetas.
sys.path.insert(0, test_folder)
from simulation import block_upgrade
from spherical import blockPlane2sphere_mult
from model_LV3net import CMBFSCNN_lv3_2o

'''Lee los parametros del test set
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
'''
with open(os.path.join(test_folder, 'sim_params.pkl'), 'rb') as fh:
    sim_params = pickle.load(fh)
nside = sim_params['nside']
freqs = sim_params['freqs']
nlb = sim_params['nlb']
rad_max = sim_params['rad_max']
num_test = sim_params.get('num_test', 300)
lmax = 3 * nside - 1
lmin = np.pi / np.radians(rad_max)

mask = np.load(os.path.join(test_folder, 'Results', 'mask.npy'))
tools = np.load(os.path.join(test_folder, 'Results', 'tools.npy'))

'''NaMaster with a cached workspace (see S4L_compare.py for the rationale)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
'''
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


'''Build one network per checkpoint. The architecture (L3, n_feats=128) is the
same for all of them; only the training dataset differs.
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
'''
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(device)

FILTS = 128

nets = {}
labels = []
for ckpt in CHECKPOINTS:
    path = os.path.join(CHECKPOINT_DIR, ckpt)
    if not os.path.exists(path):
        raise FileNotFoundError(f"No encuentro {path}")
    state_dict = torch.load(path, map_location=device)
    net = CMBFSCNN_lv3_2o(in_channels=2 * len(freqs), out_channels=2, n_feats=FILTS).to(device)
    net.load_state_dict(state_dict)
    net.eval()
    label = ckpt.removesuffix('.pth')
    nets[label] = net
    labels.append(label)
    print(f'cargado: {ckpt}')

'''Single loop over the test set: every realization is passed through all networks
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
'''
results = {lbl: {'ll': None, 'e_r': [], 'e_t': [], 'b_r': [], 'b_t': [],
                  'ratio_EE': [], 'ratio_BB': [],
                  'Q_mean': [], 'Q_max': [], 'U_mean': [], 'U_max': []}
           for lbl in labels}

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

    for lbl in labels:
        with torch.no_grad():
            pred = nets[lbl](inp).squeeze()
        rec = pred.cpu().numpy() * fact
        res = rec - tar

        resq, resu = res[0], res[1]
        histq = resq[resq != 0]
        histu = resu[resu != 0]
        results[lbl]['Q_mean'].append(np.mean(np.abs(histq)))
        results[lbl]['Q_max'].append(np.max(np.abs(histq)))
        results[lbl]['U_mean'].append(np.mean(np.abs(histu)))
        results[lbl]['U_max'].append(np.max(np.abs(histu)))

        cmb_block_rec = block_upgrade(rec, tools, nside)
        sp_rec_q = blockPlane2sphere_mult(cmb_block_rec[0], nside=nside, block_n='block_11')
        sp_rec_u = blockPlane2sphere_mult(cmb_block_rec[1], nside=nside, block_n='block_11')
        mp_qu_rec = [sp_rec_q, sp_rec_u]

        ll, clsn_rec = nah_master_fast(mp_qu_rec)
        clee_rec = clsn_rec[0]
        clbb_rec = clsn_rec[3]

        results[lbl]['ll'] = ll
        results[lbl]['e_r'].append(clee_rec)
        results[lbl]['e_t'].append(clee_tar)
        results[lbl]['b_r'].append(clbb_rec)
        results[lbl]['b_t'].append(clbb_tar)
        results[lbl]['ratio_EE'].append(clee_rec / clee_tar)
        results[lbl]['ratio_BB'].append(clbb_rec / clbb_tar)

'''Save one .npz per checkpoint, with the usual fields
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
'''
for lbl in labels:
    res = results[lbl]
    np.savez(
        f'Cls_rt_width_{lbl}_test{TEST_FM}.npz',
        ll=res['ll'],
        e_r=np.array(res['e_r']),
        e_t=np.array(res['e_t']),
        b_r=np.array(res['b_r']),
        b_t=np.array(res['b_t']),
    )
    print(f'--- {lbl} ---')
    print('Mean/Max Q residual:', np.mean(res['Q_mean']), np.mean(res['Q_max']))
    print('Mean/Max U residual:', np.mean(res['U_mean']), np.mean(res['U_max']))

'''Comparison figure: C_ell^Rec / C_ell^True for EE and BB, all configurations together
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
'''
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharex=True)

for k, lbl in enumerate(labels):
    ll = results[lbl]['ll']
    ratio_EE = np.array(results[lbl]['ratio_EE'])
    ratio_BB = np.array(results[lbl]['ratio_BB'])

    ee_mean = np.mean(ratio_EE, axis=0)
    ee_err = np.std(ratio_EE, axis=0) / np.sqrt(num_test)
    bb_mean = np.mean(ratio_BB, axis=0)
    bb_err = np.std(ratio_BB, axis=0) / np.sqrt(num_test)

    color = COLORS[k % len(COLORS)]
    axes[0].errorbar(ll, ee_mean, yerr=ee_err, fmt='o', markersize=3, capsize=3,
                      color=color, label=lbl)
    axes[1].errorbar(ll, bb_mean, yerr=bb_err, fmt='o', markersize=3, capsize=3,
                      color=color, label=lbl)

axes[0].axhline(1, color='k', linestyle='--', linewidth=0.8)
axes[1].axhline(1, color='k', linestyle='--', linewidth=0.8)
axes[0].set_title('EE')
axes[1].set_title('BB')
for ax in axes:
    ax.set_xlabel(r'$\ell$')
    ax.set_xlim(lmin, lmax)
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.legend(fontsize=8)
axes[0].set_ylabel(r'$\langle C_\ell^{\rm Rec}/C_\ell^{\rm True} \rangle$')
fig.suptitle(f'Anchos L3-GP -- Test set: {TEST_FM}')

plt.tight_layout()
plt.savefig(f'Cls_ratio_comparison_widths_test{TEST_FM}.png', dpi=150)
plt.close()
print(f'Figure saved: Cls_ratio_comparison_widths_test{TEST_FM}.png')
