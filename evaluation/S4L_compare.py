#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
S4L_compare.py

Evaluates the networks trained on the three foreground models against a
single test set, in order to measure cross-model generalization.

Run it from the parent directory that contains Pat/, YP/ and d11/ as
siblings. The trained checkpoints do not need to be moved: 02.py leaves them
in the Results/ folder of each directory.

Expected layout, relative to the working directory:

    {Pat,YP,d11}/Results/<checkpoint>.pth
    {Pat,YP,d11}/Results/Test_set/{j}te.npz   for j in range(num_test)

Only the test set of TEST_FM is used; the other two directories contribute
their trained checkpoint alone.

For every realization of the test set, the reconstructed and target maps are
projected back onto the sphere and their pseudo-C_ell are computed with
NaMaster. The output is one .npz per training model, with the same fields as
the standard S4L.py output (ll, e_r, e_t, b_r, b_t), plus a comparison
figure of C_ell^Rec / C_ell^True.
"""
import os
import sys
import pickle
import numpy as np
import torch
import matplotlib.pyplot as plt
import pymaster as nmt
from tqdm import tqdm

'''Configuration: architecture, test foreground model, and FM -> folder mapping
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
'''
ARCH = 'L3'  # 'UN', 'UNBN' or 'L3'; sets the architecture for the three networks
TEST_FM = 'd4s2'  # which foreground model provides the test set. To cover
                # las otras "filas" de la matriz de generalizacion, correr de
                # every case, rerun with TEST_FM='RP'/'GP'/'d11s6'/'d4s2'.

FMS = ['RP', 'GP', 'd11s6']  # the three networks under test. d12s7 and d4s2
                              # have no network of their own; they are used
                              # only as extra unseen test sets
FM_TO_FOLDER = {'RP': 'Pat', 'GP': 'YP', 'd11s6': 'd11',
                'd12s7': 'd12s7', 'd4s2': 'd4s2'}  # d12s7/d4s2: folders built
                                                    # arma S3_extra_FM.py
FM_LABELS = {'RP': 'd1s2', 'GP': 'd1s1', 'd11s6': 'd11s6'}  # per-FM filename suffix
FM_COLORS = {'RP': 'tab:blue', 'GP': 'tab:orange', 'd11s6': 'tab:green'}

test_folder = FM_TO_FOLDER[TEST_FM]

MODEL_PATHS = {
    fm: os.path.join(FM_TO_FOLDER[fm], 'Results', f'{ARCH}_{FM_LABELS[fm]}.pth')
    for fm in FMS
}

# simulation.py/spherical.py/model_*.py son los mismos en las 3 carpetas --
# se importan desde la de TEST_FM.
sys.path.insert(0, test_folder)
from simulation import block_upgrade
from spherical import blockPlane2sphere_mult

'''Read the test-set parameters (a single set, shared by the three networks)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
'''
with open(os.path.join(test_folder, 'sim_params.pkl'), 'rb') as fh:
    sim_params = pickle.load(fh)
nside = sim_params['nside']
freqs = sim_params['freqs']
nlb = sim_params['nlb']
r = sim_params['r']
rad_max = sim_params['rad_max']
num_test = sim_params.get('num_test', 300)
lmax = 3 * nside - 1
lmin = np.pi / np.radians(rad_max)
depth = 5
filts = 128

mask = np.load(os.path.join(test_folder, 'Results', 'mask.npy'))
tools = np.load(os.path.join(test_folder, 'Results', 'tools.npy'))

'''NaMaster: the mode-coupling matrix (NmtWorkspace) depends only on the
mask, beam and purification, not on the map itself. It is computed ONCE with
a dummy field and reused for all 300*3 evaluations, instead of being rebuilt
on every call, which is what nmt.compute_full_master does.
nah_master.py). El resto (nah_master_fast) es equivalente a nah_master().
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

'''Build the three networks: same architecture, one checkpoint per foreground model
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
'''
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(device)


def build_net():
    if ARCH == 'UN':
        from model_UNet import UNetL
        return UNetL(num_classes=2, in_channels=2 * len(freqs), depth=depth,
                     start_filts=filts, up_mode='transpose', merge_mode='concat')
    if ARCH == 'UNBN':
        from model_UNetBN import UNetLBN
        return UNetLBN(num_classes=2, in_channels=2 * len(freqs), depth=depth,
                       start_filts=filts, merge_mode='concat')
    if ARCH == 'L3':
        from model_LV3net import CMBFSCNN_lv3_2o
        return CMBFSCNN_lv3_2o(in_channels=2 * len(freqs), out_channels=2, n_feats=filts)
    raise ValueError(f"ARCH desconocido: {ARCH}")


nets = {}
for fm in FMS:
    model_path = MODEL_PATHS[fm]
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"No encuentro el checkpoint de {ARCH}-{fm} en {model_path}. "
            f"Adjust MODEL_PATHS at the top of the script."
        )
    net = build_net().to(device)
    net.load_state_dict(torch.load(model_path, map_location=device))
    net.eval()
    nets[fm] = net

'''Single loop over the test set: each realization is passed through the three networks
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
'''
results = {fm: {'ll': None, 'e_r': [], 'e_t': [], 'b_r': [], 'b_t': [],
                'ratio_EE': [], 'ratio_BB': [],
                'Q_mean': [], 'Q_max': [], 'U_mean': [], 'U_max': []}
           for fm in FMS}

for j in tqdm(range(num_test)):
    data = np.load(os.path.join(test_folder, 'Results', 'Test_set', f'{j}te.npz'))
    box_cont = data['box_cont']
    box_cmb = data['box_cmb']
    fact = data['fact']
    ll = data['ll']
    clee_tar = data['clee_tar']
    clbb_tar = data['clbb_tar']

    inp_q = torch.tensor(box_cont[:, 0])
    inp_u = torch.tensor(box_cont[:, 1])
    inp = torch.cat((inp_q, inp_u), dim=0).unsqueeze(0).to(torch.float32).to(device)

    tar_q = box_cmb[0] * fact
    tar_u = box_cmb[1] * fact
    tar = np.array([tar_q, tar_u])

    for fm in FMS:
        with torch.no_grad():
            pred = nets[fm](inp).squeeze()
        rec = pred.cpu().numpy() * fact
        res = rec - tar

        resq, resu = res[0], res[1]
        histq = resq[resq != 0]
        histu = resu[resu != 0]
        results[fm]['Q_mean'].append(np.mean(np.abs(histq)))
        results[fm]['Q_max'].append(np.max(np.abs(histq)))
        results[fm]['U_mean'].append(np.mean(np.abs(histu)))
        results[fm]['U_max'].append(np.max(np.abs(histu)))

        cmb_block_rec = block_upgrade(rec, tools, nside)
        sp_rec_q = blockPlane2sphere_mult(cmb_block_rec[0], nside=nside, block_n='block_11')
        sp_rec_u = blockPlane2sphere_mult(cmb_block_rec[1], nside=nside, block_n='block_11')
        mp_qu_rec = [sp_rec_q, sp_rec_u]

        ll, clsn_rec = nah_master_fast(mp_qu_rec)
        clee_rec = clsn_rec[0]
        clbb_rec = clsn_rec[3]

        results[fm]['ll'] = ll
        results[fm]['e_r'].append(clee_rec)
        results[fm]['e_t'].append(clee_tar)
        results[fm]['b_r'].append(clbb_rec)
        results[fm]['b_t'].append(clbb_tar)
        results[fm]['ratio_EE'].append(clee_rec / clee_tar)
        results[fm]['ratio_BB'].append(clbb_rec / clbb_tar)

'''Save one .npz per foreground model, with the same fields as S4L.py (Cls_rt.npz)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
'''
for fm in FMS:
    res = results[fm]
    np.savez(
        f'Cls_rt_{ARCH}_{fm}_test{TEST_FM}.npz',
        ll=res['ll'],
        e_r=np.array(res['e_r']),
        e_t=np.array(res['e_t']),
        b_r=np.array(res['b_r']),
        b_t=np.array(res['b_t']),
    )
    print(f'--- {ARCH}-{fm} ---')
    print('Mean/Max Q residual:', np.mean(res['Q_mean']), np.mean(res['Q_max']))
    print('Mean/Max U residual:', np.mean(res['U_mean']), np.mean(res['U_max']))

'''Comparison figure: C_ell^Rec / C_ell^True for EE and BB, the three networks together
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
'''
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharex=True)

for fm in FMS:
    ll = results[fm]['ll']
    ratio_EE = np.array(results[fm]['ratio_EE'])
    ratio_BB = np.array(results[fm]['ratio_BB'])

    ee_mean = np.mean(ratio_EE, axis=0)
    ee_err = np.std(ratio_EE, axis=0) / np.sqrt(num_test)
    bb_mean = np.mean(ratio_BB, axis=0)
    bb_err = np.std(ratio_BB, axis=0) / np.sqrt(num_test)

    axes[0].errorbar(ll, ee_mean, yerr=ee_err, fmt='o', markersize=3, capsize=3,
                      color=FM_COLORS[fm], label=f'{ARCH}-{fm}')
    axes[1].errorbar(ll, bb_mean, yerr=bb_err, fmt='o', markersize=3, capsize=3,
                      color=FM_COLORS[fm], label=f'{ARCH}-{fm}')

axes[0].axhline(1, color='k', linestyle='--', linewidth=0.8)
axes[1].axhline(1, color='k', linestyle='--', linewidth=0.8)
axes[0].set_title('EE')
axes[1].set_title('BB')
for ax in axes:
    ax.set_xlabel(r'$\ell$')
    ax.set_xlim(lmin, lmax)
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.legend(fontsize=9)
axes[0].set_ylabel(r'$\langle C_\ell^{\rm Rec}/C_\ell^{\rm True} \rangle$')
fig.suptitle(f'Test set: {TEST_FM}')

plt.tight_layout()
plt.savefig(f'Cls_ratio_comparison_{ARCH}_test{TEST_FM}.png', dpi=150)
plt.close()
print(f'Figure saved: Cls_ratio_comparison_{ARCH}_test{TEST_FM}.png')
