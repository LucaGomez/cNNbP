#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Sep 25 17:46:30 2025

@author: lgomez
"""

import numpy as np
import numpy as np
import matplotlib.pyplot as plt
import os 
import pickle

from nah_master import nah_master


with open('sim_params.pkl', 'rb') as fh:
    sim_params = pickle.load(fh)
nside =      sim_params['nside']
freqs =      sim_params['freqs']
out_freq_i = sim_params['out_freq_i']
beams =      sim_params['beams']
dust_model = sim_params['dust']
sync_model = sim_params['sync']
nlb =        sim_params['nlb']
num_train =  sim_params['num_train']
num_valid =  sim_params['num_valid']
Unt =        sim_params['Unt']
Lv3 =        sim_params['Lv3']
r =          sim_params['r']
depth =      sim_params['depth']
filts =      sim_params['filts']
num_test =   300 #sim_params['num_test']
#num_test = 50
rad_max =    sim_params['rad_max']

lmax = 3*nside-1
lmin = np.pi/np.radians(rad_max)
folder_name = dust_model+sync_model

def calc_weight_maps(q, u):
    """
    Compute the ILC weights for the Q and U maps.
    
    Parameters:
        q: array de forma (nmap, npix) con los mapas Q
        u: array de forma (nmap, npix) con los mapas U
        
    Retorna:
        wr, wi: arrays con los pesos reales e imaginarios
    """
    n, npix = q.shape  # number of maps and number of pixels

    # Covarianzas
    cplus  = (q @ q.T + u @ u.T) / npix
    cminus = (q @ u.T - u @ q.T) / npix

    # Matriz de covarianza combinada
    C = np.block([[cplus, -cminus],
                  [cminus, cplus]])

    # Inversa
    invC = np.linalg.inv(C)

    # Sums used for the normalisation
    splus  = np.sum(invC[:n, :n])
    sminus = np.sum(invC[:n, n:])

    lambdaR = 2 * splus / (splus**2 + sminus**2)
    lambdaI = 2 * sminus / (splus**2 + sminus**2)

    # Pesos
    wr = np.sum(invC[:n, :n], axis=0) * lambdaR / 2 + np.sum(invC[:n, n:], axis=0) * lambdaI / 2
    wi = np.sum(invC[n:, :n], axis=0) * lambdaR / 2 + np.sum(invC[n:, n:], axis=0) * lambdaI / 2

    return wr, wi

def ilc2map(wr, wi, q, u):
    xplus = q, u
    cleanedXplus = (wr+1j*wi)@xplus
    cleanedQ = np.real(cleanedXplus)
    cleanedU = np.imag(cleanedXplus)
    return np.vstack((cleanedQ, cleanedU))


os.chdir('Results')
mask = np.load('mask.npy')
os.chdir('Test_set')

Cls_EE_rec = []
Cls_BB_rec = []
Cls_EE_tru = []
Cls_BB_tru = []

for j in range(num_test):
    data = np.load(str(j) + 'te.npz')
    ilcmaps = data['ilcmaps']
    
    ell = data['ell']
    ll = data['ll'] 
    clee_tar = data['clee_tar'] 
    clbb_tar = data['clbb_tar']
    
    wr, wi = calc_weight_maps(ilcmaps[:,0,:], ilcmaps[:,1,:])
    q_c, u_c, _,_= ilc2map(wr, wi, ilcmaps[:,0,:], ilcmaps[:,1,:])
    
    rec_cmb = [q_c,u_c]

    ll, clsn_rec = nah_master(rec_cmb, mask, bl=None, nside=nside, nlb=nlb)
    clee_rec = clsn_rec[0]
    clbb_rec = clsn_rec[3]
    
    Cls_EE_rec.append(clee_rec)
    Cls_EE_tru.append(clee_tar)
    Cls_BB_rec.append(clbb_rec)
    Cls_BB_tru.append(clbb_tar)
    
os.chdir('..')

np.savez('Clsilc_rt.npz',ll=ll,e_r=Cls_EE_rec,e_t=Cls_EE_tru,b_r=Cls_BB_rec,b_t=Cls_BB_tru)

os.chdir('..')
