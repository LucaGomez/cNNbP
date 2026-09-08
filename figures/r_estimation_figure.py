#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
r_estimation_figure.py

Builds Fig. 11 of the paper: log10 of the r-equivalent projection of the
reconstruction residual, |r_hat|, and of its realization-to-realization
scatter sigma[r_hat], for the L3 networks tested on d4s2 and d12s7.

r_hat is the maximum-likelihood solution of

    C_ell^BB(r) = r C_ell^BB,Tens(r=1) + C_ell^BB,Lens

under a Gaussian likelihood with diagonal covariance. Since the simulations
have r = 0, the lensing term is taken to be the target spectrum of the same
realization, so r_hat reduces to the amplitude of the tensor template that
best fits the difference between the reconstructed and the target spectra.
sigma_ell is estimated from the dispersion of the target spectra across the
realizations of the test set.

The plotted quantities are the mean and the standard deviation over
realizations.
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import camb

DATA_DIR = '/home/lgomez/CNN_correction'

# Same ordering as the paper figure: d4s2 (GP, GPW8, d11s6, RP), separator,
# then d12s7 (GP, GPW8, d11s6, RP), with GPW8 next to GP in each group.
# width_L3_d1s1_W8_test{testfm}.npz, de S4L_W8_extra_FMs.py -- naming distinto
# Its filename does not follow the standard convention; see FILE_OVERRIDE below.
ENTRIES = [
    ('GP', 'd4s2'),
    ('GPW8', 'd4s2'),
    ('d11s6', 'd4s2'),
    ('RP', 'd4s2'),
    ('GP', 'd12s7'),
    ('GPW8', 'd12s7'),
    ('d11s6', 'd12s7'),
    ('RP', 'd12s7'),
]
N_LEFT_GROUP = 4  # number of entries before the separating line

# models whose file does not follow the standard Cls_rt_L3_{fm}_test{testfm}.npz convention
FILE_OVERRIDE = {
    'GPW8': lambda testfm: f'Cls_rt_width_L3_d1s1_W8_test{testfm}.npz',
}

'''Cosmologia y template tensorial (r=1) -- identico a r_estimation.py
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
'''
H0_m = 67.4
ombh2_m = 0.0224
omch2_m = 0.120
mnu_m = 0.095
omk_m = 0
tau_m = 0.054
ln10As_m = 3.044
As_m = np.exp(ln10As_m) * 1e-10
ns_m = 0.965
params_m = H0_m, ombh2_m, omch2_m, mnu_m, omk_m, tau_m, As_m, ns_m


def Cls_gen(par, r, lmax):
    pars = camb.CAMBparams()
    pars.set_cosmology(H0=par[0], ombh2=par[1], omch2=par[2], mnu=par[3], omk=par[4], tau=par[5])
    pars.InitPower.set_params(As=par[6], ns=par[7], r=r)
    pars.WantTensors = True
    pars.DoLensing = True
    pars.set_for_lmax(lmax, lens_potential_accuracy=1)
    pars.max_l_tensor = lmax
    results = camb.get_results(pars)
    powers = results.get_cmb_power_spectra(pars, raw_cl=True, lmax=lmax, CMB_unit='muK')
    Cls_cmb = powers['unlensed_total']
    ell = np.arange(Cls_cmb.shape[0])
    return {'tt': Cls_cmb[:, 0], 'ee': Cls_cmb[:, 1], 'bb': Cls_cmb[:, 2], 'te': Cls_cmb[:, 3]}, ell


def bin_cls(cl, nlb=12, lmin=2, nbins=None):
    ell = np.arange(len(cl))
    cl_use = cl[lmin:]
    ell_use = ell[lmin:]
    n_complete = len(cl_use) // nlb
    cl_use = cl_use[:n_complete * nlb]
    ell_use = ell_use[:n_complete * nlb]
    cl_binned = cl_use.reshape(n_complete, nlb).mean(axis=1)
    ell_eff = ell_use.reshape(n_complete, nlb).mean(axis=1)
    if nbins is not None:
        cl_binned = cl_binned[:nbins]
        ell_eff = ell_eff[:nbins]
    return cl_binned, ell_eff


nside = 256
lmax = 3 * nside - 1
Cls_tt, ell = Cls_gen(params_m, r=1, lmax=lmax)
cl_tensor_binned, ell_eff = bin_cls(Cls_tt['bb'], nlb=12, lmin=2, nbins=63)

'''Estimador de r -- identico a la version final de r_estimation.py
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
'''


def compute_sigma_bb(Br, ddof=1):
    return np.std(np.asarray(Br), axis=0, ddof=ddof)


def estimate_r(cl_rec, cl_lens, cl_tensor, sigma):
    w = 1.0 / sigma**2
    num = np.sum((cl_rec - cl_lens) * cl_tensor * w)
    den = np.sum(cl_tensor**2 * w)
    return num / den


def estimate_r_ensemble(Br, Bt, cl_tensor_binned, sigma_bb):
    Br = np.asarray(Br)
    Bt = np.asarray(Bt)
    nreal = Br.shape[0]
    r_hat = np.zeros(nreal)
    for i in range(nreal):
        cl_true = Bt[i] if Bt.ndim == 2 else Bt
        r_hat[i] = estimate_r(Br[i], cl_true, cl_tensor_binned, sigma_bb)
    return r_hat


'''Load the .npz files and compute r_hat for each realization
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
'''
labels = []
logbias = []
logsigma = []

for fm, testfm in ENTRIES:
    fname = FILE_OVERRIDE[fm](testfm) if fm in FILE_OVERRIDE else f'Cls_rt_L3_{fm}_test{testfm}.npz'
    d = np.load(f'{DATA_DIR}/{fname}')
    Br, Bt = d['b_r'], d['b_t']

    sigma_bb = compute_sigma_bb(Bt)  # from the dispersion of the target spectra
    r_hat = estimate_r_ensemble(Br, Bt, cl_tensor_binned, sigma_bb)

    bias = np.mean(r_hat)
    sigma = np.std(r_hat, ddof=1)

    labels.append(f'L3-{fm}-{testfm}')
    logbias.append(np.log10(np.abs(bias)))
    logsigma.append(np.log10(sigma))
    print(f'{fm:8s} {testfm:8s}  bias={bias: .3e}  sigma={sigma: .3e}')

'''Figure, with the same style, ordering and labels as in the paper
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
'''
x = np.arange(len(labels))

plt.figure(figsize=(6, 4))
plt.scatter(x, logbias, label=r'log$\left(\left|\hat{r}\right|\right)$')
plt.scatter(x, logsigma, label=r'log$\left(\sigma[\hat{r}]\right)$')
plt.axvline(N_LEFT_GROUP - 0.5, linestyle='--', color='gray', linewidth=1)
plt.xticks(x, labels, rotation=45, ha='right')
plt.ylabel(r'$\log_{10}$')
plt.legend()
plt.tight_layout()
plt.savefig('/home/lgomez/CNN_correction/bias_and_sigma_TheoVar.pdf')
print('\nguardado: /home/lgomez/CNN_correction/bias_and_sigma_TheoVar.pdf')
