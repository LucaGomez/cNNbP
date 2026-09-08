#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Sep 23 14:51:50 2025

@author: lgomez
"""

import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import os
import random
import pickle

from fgbuster import get_instrument, get_sky, get_observation  # Predefined instrumental and sky-creation configurations
from fgbuster.visualization import corner_norm

# Imports needed for component separation
from fgbuster import (CMB, Dust, Synchrotron,  # sky-fitting model
                      basic_comp_sep)  # separation routine

os.chdir('/home/lgomez/cNNbP_rep')
from nah_master import nah_master
os.chdir('LR')

#%%
import pandas as pd

my_instrLR = pd.DataFrame({
    'frequency': [30, 40,  85,  95, 145, 155, 220, 270],    # tus bandas [GHz]
    'depth_p':   [3.74, 4.73, 0.93, 0.82, 1.25, 1.34, 3.48, 8.08],    # polarization noise [uK-arcmin]
    'depth_i':   list(np.array([3.74, 4.73, 0.93, 0.82, 1.25, 1.34, 3.48, 8.08])*np.sqrt(2)),    # ruido en intensidad [µK-arcmin]
    'fwhm':      list(np.array([1.21333333, 1.21333333,0.425,0.37833333, 0.425,0.37833333, 0.21666667, 0.21666667])*60)    # FWHM [arcmin]
})

my_instrHR = pd.DataFrame({
    'frequency': [30, 95, 145, 220, 270],    # tus bandas [GHz]
    'depth_p':   [6.50, 0.63, 0.59, 1.83, 4.34],    # polarization noise [uK-arcmin]
    'depth_i':   list(np.array([6.50, 0.63, 0.59, 1.83, 4.34])*np.sqrt(2)),    # ruido en intensidad [µK-arcmin]
    'fwhm':      [7.3,2.3,1.5,1.0,0.8]    # FWHM [arcmin]
})

instrument = my_instrLR
components = [CMB(), Dust(270.), Synchrotron(30.)]
#%%
'''Read the parameters of the simulation from the pickle file generated in S1.
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
'''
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
num_test =   sim_params['num_test']
rad_max =    sim_params['rad_max']

lmax = 3*nside-1
lmin = np.pi/np.radians(rad_max)
folder_name = dust_model+sync_model
random.seed(7)
'''%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
'''
'''Defines the network architecture.
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
'''
os.chdir('Results')
mask = np.load('mask.npy')
tools = np.load('tools.npy')

#%%
EE_dif_spec = []
BB_dif_spec = []

Cls_EE_rec = []
Cls_BB_rec = []
Cls_EE_tru = []
Cls_BB_tru = []

for j in tqdm(range(num_test)):
    os.chdir('Test_set')
    data = np.load(str(j) + 'te.npz')
    fgmaps = data['fgmaps']
    ell = data['ell']
    ll = data['ll'] 
    clee_tar = data['clee_tar'] 
    clbb_tar = data['clbb_tar']
    
    os.chdir('..')
    
    result = basic_comp_sep(components, instrument, fgmaps)
    
    rec_Q = result.s[0,0]
    rec_U = result.s[0,1]
    
    mp_qu_rec = [rec_Q,rec_U]
    
    os.chdir('Cls_est')

    ll, clsn_rec = nah_master(mp_qu_rec, mask, bl=None, nside=nside, nlb=nlb)
    
    clee_rec = clsn_rec[0]
    clbb_rec = clsn_rec[3]
    
    Cls_EE_rec.append(clee_rec)
    Cls_EE_tru.append(clee_tar)
    Cls_BB_rec.append(clbb_rec)
    Cls_BB_tru.append(clbb_tar)
    
    dif_E = 100*np.abs(clee_rec-clee_tar)/np.abs(clee_tar)
    dif_B = 100*np.abs(clbb_rec-clbb_tar)/np.abs(clbb_tar)
    
    ratio_EE = clee_rec/clee_tar
    ratio_BB = clbb_rec/clbb_tar

    EE_dif_spec.append(dif_E)
    BB_dif_spec.append(dif_B)

    # Figure with one row and two columns
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    # First panel
    #axes[0].plot(ell,ClEE, label = 'EE camb')
    axes[0].scatter(ll, clee_tar, marker = '.', color = 'g', label = 'EE tar')
    axes[0].scatter(ll, clee_rec, marker = '.', color = 'r', label = 'EE rec')
    axes[0].set_title("cls -- r = "+str(r))
    axes[0].set_xlabel(r'$\ell$')
    axes[0].set_ylabel(r'$C_\ell^{EE}(\mu K^2)$')
    axes[0].set_yscale('log')
    axes[0].set_xscale('log')
    axes[0].set_xlim(lmin,lmax)
    axes[0].legend()
    axes[0].grid(True)

    # Second panel
    axes[1].scatter(ll,dif_E, marker = '.')
    axes[1].set_title(r"% diff: $C_\ell^{\rm EE-tar}--C_\ell^{\rm EE-rec}$")
    axes[1].set_xlabel(r'$\ell$')
    axes[1].set_ylabel(r'err%($C_\ell^{\rm EE})$')
    axes[1].set_yscale('log')
    axes[1].set_xscale('log')
    axes[1].set_xlim(lmin,lmax)
    axes[1].grid(True)

    plt.tight_layout()
    plt.savefig('Cls_fgE_'+str(j)+'.png')
    plt.show()
    plt.close()
    
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    # First panel
   #axes[0].plot(ell,ClBB, label = 'BB camb')
    axes[0].scatter(ll, clbb_tar, marker = '.', color = 'g', label = 'BB tar')
    axes[0].scatter(ll, clbb_rec, marker = '.', color = 'r', label = 'BB rec')
    axes[0].set_title("cls -- r = "+str(r))
    axes[0].set_xlabel(r'$\ell$')
    axes[0].set_ylabel(r'$C_\ell^{BB}(\mu K^2)$')
    axes[0].set_yscale('log')
    axes[0].set_xscale('log')
    axes[0].set_xlim(lmin,lmax)
    axes[0].legend()
    axes[0].grid(True)

    # Second panel
    axes[1].scatter(ll,dif_B, marker = '.')
    axes[1].set_title(r"% diff: $C_\ell^{\rm BB-tar}--C_\ell^{\rm BB-rec}$")
    axes[1].set_xlabel(r'$\ell$')
    axes[1].set_ylabel(r'err%($C_\ell^{BB})$')
    axes[1].set_yscale('log')
    axes[1].set_xscale('log')
    axes[1].set_xlim(lmin,lmax)
    axes[1].grid(True)

    plt.tight_layout()
    plt.savefig('Cls_fgB_'+str(j)+'.png')
    plt.show()
    plt.close()
    
    os.chdir('..')

EE_dif_spec = np.array(EE_dif_spec) 
BB_dif_spec = np.array(BB_dif_spec)

EE_dif_mean = np.mean(EE_dif_spec, axis=0)
EE_dif_err = np.std(EE_dif_spec, axis=0) / np.sqrt(num_test)
BB_dif_mean = np.mean(BB_dif_spec, axis=0)
BB_dif_err = np.std(BB_dif_spec, axis=0) / np.sqrt(num_test)

Cls_EE_rec = np.array(Cls_EE_rec) 
Cls_EE_tru = np.array(Cls_EE_tru)
Cls_BB_rec = np.array(Cls_BB_rec)  
Cls_BB_tru = np.array(Cls_BB_tru)

plt.errorbar(
    ll, EE_dif_mean, 
    yerr=EE_dif_err,  # Barras de error
    fmt='o',               # marker format (circle)
    markersize=.5,          # marker size
    capsize=5,             # error bar cap size
    capthick=1.5,          # Grosor de las tapas de error
    ecolor='red',          # Color de las barras de error
    markerfacecolor='blue', # marker face colour
    markeredgecolor='black', # marker edge colour
    linestyle='None'       # no connecting lines
)
plt.title('EE')
plt.xlabel(r'$\ell$', fontsize=12)
plt.ylabel('<%diff>', fontsize=12)
plt.yscale('log')
plt.xlim(lmin,lmax)

# Grid style
plt.grid(True, linestyle='--', alpha=0.7)
plt.savefig('EE_fgavg.png')

# Show the figure
plt.show()
plt.close()

plt.errorbar(
    ll, BB_dif_mean, 
    yerr=BB_dif_err,  # Barras de error
    fmt='o',               # marker format (circle)
    markersize=.5,          # marker size
    capsize=5,             # error bar cap size
    capthick=1.5,          # Grosor de las tapas de error
    ecolor='red',          # Color de las barras de error
    markerfacecolor='blue', # marker face colour
    markeredgecolor='black', # marker edge colour
    linestyle='None'       # no connecting lines
)
plt.title('BB')
plt.xlabel(r'$\ell$', fontsize=12)
plt.ylabel('<%diff>', fontsize=12)
plt.yscale('log')
plt.xlim(lmin,lmax)

# Grid style
plt.grid(True, linestyle='--', alpha=0.7)
plt.savefig('BB_fgavg.png')
# Show the figure
plt.show()
plt.close()


data = np.column_stack((ll,EE_dif_mean,EE_dif_err,BB_dif_mean,BB_dif_err))
np.savetxt("EB_fgres.txt", data, header="ll EE_mean EE_err BB_mean BB_err", fmt="%.6f", 
           comments='')

np.savez('Cls_fgrt.npz',ll=ll,e_r=Cls_EE_rec,e_t=Cls_EE_tru,b_r=Cls_BB_rec,b_t=Cls_BB_tru)

'''Edit the dictionary to save the training parameters
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
'''
with open('sim_params.pkl', 'wb') as f:
    pickle.dump(sim_params, f)
'''%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
'''
os.chdir('..')