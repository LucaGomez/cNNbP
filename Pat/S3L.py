#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Apr 17 15:02:55 2025

@author: lgomez
"""

import numpy as np
import healpy as hp
import pymaster as nmt
import os
import pickle
import random
from tqdm import tqdm


from nah_master import nah_master
from spherical import blockPlane2sphere_mult
from simulation import Cls_gen,params,coverage_map,reduct_tools_from_coverage,frequency_blocks_test,block_upgrade,frequency_blocks_test_YP
'''Read the parameters of the simulation from the pickle file generated in S1.
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
'''
with open('sim_params.pkl', 'rb') as fh:
    sim_params = pickle.load(fh)
nside =      sim_params['nside']
freqs =      sim_params['freqs']
out_freq_i = sim_params['out_freq_i']
beams =      sim_params['beams']
sens =       sim_params['sens']
lks =        sim_params['lks']
aks =        sim_params['aks']
dust_model = 'd1' #sim_params['dust']
sync_model = 's2' #sim_params['sync']
print(dust_model)
print(sync_model)
custom =     False #sim_params['custom_foreg']
manual =     True
num_train =  sim_params['num_train']
num_valid =  sim_params['num_valid']
r =          sim_params['r']
nlb =        sim_params['nlb']
ap =         sim_params['ap']
cent_vec =   sim_params['cent_vec']
rad_std =    sim_params['rad_std']
rad_max =    sim_params['rad_max']
rad_num =    sim_params['rad_num']
max_hit =    sim_params['max_hit']
lmax =       sim_params['lmax']
lmin =       sim_params['lmin']
YP =         False #sim_params['YP']
data_dir =   '/n/holylabs/LABS/protopapas_lab/Users/lgomez/rep/LR/256/FYP/noiseless/' #sim_params['data_dir']
num_test = 300
if YP:
    folder_name = 'ForegYP'
if not YP:
    folder_name = dust_model+sync_model
random.seed(7)
'''%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
'''
'''Defines the mask with the apodization
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
'''
pars = params()
Cls, ell = Cls_gen(pars, r, lmax)
coverage = coverage_map(nside,cent_vec,rad_std,rad_max,rad_num,max_hit)
coverage[coverage!=hp.UNSEEN]=1
tools = reduct_tools_from_coverage(coverage)
mask = np.ones(hp.nside2npix(nside))
mask[coverage==hp.UNSEEN] = 0
print(np.mean(mask)*100)
mask = nmt.mask_apodization(mask, aposize=ap, apotype="Smooth")
os.chdir('Results')
np.save('mask.npy',mask)
np.save('tools.npy',tools)
'''%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
'''
#%%
'''Generates the folder to work during the Testing Stage.
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
'''
if not os.path.exists('Test_set'):
    os.makedirs('Test_set')
os.chdir('Test_set')
for j in tqdm(range(num_test)):
    real = []
    
    if not YP:
        box_cont, box_cmb, fact, fgmaps, ilcmaps = frequency_blocks_test(nside,freqs,out_freq_i,
                                                                         beams,sens,lks,aks,
                                                                         coverage,tools,dust_model,
                                                                         sync_model,lmax,lmin,Cls,
                                                                         custom_foreg=custom,
                                                                         manual = manual)
    if YP:
        box_cont, box_cmb, fact, fgmaps, ilcmaps = frequency_blocks_test_YP(nside,freqs,out_freq_i,beams,sens,
                                                                            lks,aks,coverage,tools,lmax,lmin,
                                                                            Cls,data_dir,j)
    
    ell = np.arange(lmax+1)
    
    tar_q = box_cmb[0]*fact
    tar_u = box_cmb[1]*fact
    tar = np.array([tar_q,tar_u])
    
    cmb_block = block_upgrade(box_cmb*fact, tools, nside)
    
    sp_tar_q = blockPlane2sphere_mult(cmb_block[0], nside=nside, block_n='block_11')
    sp_tar_u = blockPlane2sphere_mult(cmb_block[1], nside=nside, block_n='block_11')
    
    mp_qu_tar = [sp_tar_q,sp_tar_u]

    ll, clsn_tar = nah_master(mp_qu_tar, mask, bl=None, nside=nside, nlb=nlb)

    clee_tar = clsn_tar[0]
    clbb_tar = clsn_tar[3]
    
    np.savez(str(j) +'te.npz', box_cont=box_cont, box_cmb=box_cmb, fact=fact, ell=ell,
             ll=ll, clee_tar=clee_tar, clbb_tar=clbb_tar, fgmaps=fgmaps, ilcmaps=ilcmaps)
    
os.chdir('../..')
'''Edit the dictionary to save the training parameters
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
'''
sim_params['num_test'] = num_test
with open('sim_params.pkl', 'wb') as f:
    pickle.dump(sim_params, f)
'''%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
'''
