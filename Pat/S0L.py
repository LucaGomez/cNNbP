#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Oct 12 17:00:52 2025

@author: lgomez
"""

import numpy as np
from cmbfscnn.utils import *
from cmbfscnn.CMBFS import CMBFSCNN
import matplotlib.pyplot as plt
import os

num_maps = 300

data_config_random_one_05 = {'syn_spectralindex_random':(0.05, 'one'), 'syn_amplitude_random':(0.1, 'one'),
                           'dust_spectralindex_random':(0.05, 'one'), 'dust_amplitude_random':(0.1, 'one'),
                           'dust_temp_random':(0.05, 'multi'),
                               'ame_amplitude_random':(0, 'one'), 'Random_types_of_cosmological_parameters':'Uniform'}

# the performance of CMB-S4 experiment
freqs_CMB_S4 = np.array([30,40,85,95,145,155,220,270]) # frequencies
Beams_CMB_S4 = np.zeros_like(freqs_CMB_S4) #np.array([72.8,72.8,25.5,22.7,25.5,22.7,13.0,13.0]) # FWHM
Sens_CMB_S4 = np.zeros_like(freqs_CMB_S4) #np.array([3.53,4.46,0.88,0.78,1.23,1.34,3.48,5.97]) # white noise level
output_beam_CMB_S4 = 13.0
output_freq_CMB_S4 =  220

nside = 256
save_data_dir = '/n/holylabs/LABS/protopapas_lab/Users/lgomez/cNNbP_rep/YP/FYPt/' 
save_result_dir = 'DATA_results/' # Directory for saving calculation results

N_sky_maps = [num_maps, 1, 1] # The sample sizes of sky map for the training set, validation set，and test set are 3, 2, and 2, respectively.
N_noise_maps = [1, 1, 1] # The sample sizes of noise map for the training set, validation set，and test set are 2, 2, and 2, respectively.
is_half_split_map = True  # Do you use 'half-split maps' for testing? Our paper uses the 'half-split maps'.
is_fullsky = False # Do you use a full-sky map for testing？As a tutorial, we use partial-sky ('block_0') for testing
# Training with a full-sky map requires a significant amount of GPU memory (>24GB), and it is recommended to use multiple GPUs for training.
padding = False # When processing a full-sky map with CNN, padding needs to be added at the edges of the flat sky map

is_polarization_data = True # Is polarization data used for testing? If false, the simulated data includes temperature and polarization.
block_n = 'block_11' # The sky is divided into 12 blocks, and block 0 is selected for testing. Only valid for parameter is_fullsky = True
dataset_type = ['traing_set', 'validation_set', 'testing_set'] # The dataset includes training, validation, and testing sets

using_ilc_cmbmap = False # Is ILC noise used as the expected noise output.
if is_fullsky:   # The calculation of ILC requires a mask, which you can also provide yourself.
    ilc_mask = np.ones(12*nside**2)
else:
    ilc_mask = get_mask_for_block(block_n,nside)

Data_parameters = {
    'data_config_random':data_config_random_one_05,
    'freqs':freqs_CMB_S4,
    "output_freq":output_freq_CMB_S4,
    "beams":Beams_CMB_S4,
    "output_beam":output_beam_CMB_S4,
    "sens":Sens_CMB_S4,
    "nside":nside,
    "save_data_dir":save_data_dir,
    "save_result_dir":save_result_dir,
    "is_half_split_map":is_half_split_map,
    "is_polarization_data":is_polarization_data,
    'is_fullsky':is_fullsky,
    "block_n":block_n,
    'padding':padding,
    "dataset_type":dataset_type,
    "N_sky_maps":N_sky_maps,
    "N_noise_maps":N_noise_maps,
    "N_threads_preprocessing":1,
    "component":'QU'
}

ILC_parameters = {
    "using_ilc_cmbmap":using_ilc_cmbmap,
    "ilc_mask":ilc_mask,
    "ILC_N_threads":1
}

Training_CNN_parameters = {
    "iteration":3e1,  # a demo
    "batch_size":1,   # a demo
    "learning_rate":0.01,
    "device_ids":[0],
    "CNN_model":'CMBFSCNN_level3'
}

conf_paras = {**Data_parameters, **ILC_parameters, **Training_CNN_parameters}

cmbfcnn = CMBFSCNN(conf_paras)

cmbfcnn.data_simulation()
#%%
# Generate the foreground maps to be loaded later by S1L.py
os.chdir(save_data_dir)
os.chdir('noiseless')
for i in range(num_maps):
    cmb = np.load(f'cmb/cmb{i}.npy')
    total = np.load(f'total/total{i}.npy')
    foreg = total - cmb
    np.save(f'foregYP{i}.npy', foreg)
    
