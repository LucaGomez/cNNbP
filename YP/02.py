#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jan 21 19:36:31 2025

@author: lgomez

Foreground model (FM) for this folder: GP (Gaussian SED parameters).
"""

import numpy as np
import matplotlib.pyplot as plt
import torch
from tqdm import tqdm
import os
import random
import pickle

from training_tools import custom_loss
from diag_train_tools import grad_norm
'''Training parameters
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
'''
# --- architecture: the same in the three folders by default (changed by hand
#     to train the other architectures on the same FM). L3 (Lv3) does not
#     work at nside=128 (64x64 blocks): its 5-level encoder plus the dilated
#     partido en parches colapsa a resolucion espacial 1x1 e InstanceNorm
#     convolutions overflow the block. UNetBN is used to validate the pipeline;
#     for the production runs on the cluster at nside=256 (128x128 blocks) one
#     a poner Lv3=True. ---
Unt = False
UntBN = False
Lv3 = True
batch_size = 32
iteration_n = 20000
repeat_n = 3
lr = 1e-3
l_def = 1
l_fft = 1
amount_lr = 4
depth = 5
filts = 128
'''Read the parameters of the simulation from the pickle file generated in S1.
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
'''
with open('sim_params.pkl', 'rb') as fh:
    sim_params = pickle.load(fh)
nside =      sim_params['nside']
freqs =      sim_params['freqs']
dust_model = sim_params['dust']
sync_model = sim_params['sync']
num_train =  sim_params['num_train']
num_valid =  sim_params['num_valid']
r =          sim_params['r']
YP =         sim_params['YP']
lmax = 3*nside-1
if YP:
    folder_name = 'ForegYP'
if not YP:
    folder_name = dust_model+sync_model
SEED = 42
random.seed(SEED)
np.random.seed(SEED)  # random.seed() is not enough: np.random.choice (train/valid batches) uses the numpy RNG
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
# NOTE: cudnn.deterministic=True is deliberately NOT set. It forces deterministic
# convolution kernels, which are much slower for the dilated convolutions of L3
# (~2.5x slower, 8h -> 20h). The seeds above already fix which batches the
# network sees and the weight initialisation, which is what matters for
# reproducibility of the training; bit-for-bit cuDNN determinism is not
# required for that.
'''%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
'''

'''Defines the network architecture.
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
'''
if Unt:
    from model_UNet import UNetL
    net = UNetL(num_classes=2,in_channels=2*len(freqs),depth=depth,start_filts=filts,
          up_mode='transpose',merge_mode='concat')
    arch_name = 'UN'
if UntBN:
    from model_UNetBN import UNetLBN
    net = UNetLBN(num_classes=2,in_channels=2*len(freqs),depth=depth,start_filts=filts,
          merge_mode='concat')
    arch_name = 'UNBN'
if Lv3:
    from model_LV3net import CMBFSCNN_lv3_2o
    net = CMBFSCNN_lv3_2o(in_channels = 2*len(freqs), out_channels = 2, n_feats = filts)
    arch_name = 'L3'

device = torch.device("cuda:{}".format(0) if torch.cuda.is_available() else "cpu")
net = net.to(device)
print(device)
n_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
print(f"Trainable parameters: {n_params}")
'''%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
'''

#%%
'''Define some variables for the training.
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
'''
loss_func = torch.nn.L1Loss()
optimizer = torch.optim.Adam(net.parameters(), lr = lr)

loss_train = []
loss_t_def = []
loss_t_fft = []
loss_valid = []
loss_v_def = []
loss_v_fft = []
norm = []
it_pts = np.linspace(0,iteration_n,amount_lr+1,dtype=int)
ch_pts = it_pts[1:-1]
'''Execute the training.
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
'''
if not os.path.exists('Results'):
    os.makedirs('Results')

best_loss = float('inf')
best_model_path = arch_name+"_"+str(dust_model)+str(sync_model)+"_W8_multi.pth"
last_model_path = arch_name+"_"+str(dust_model)+str(sync_model)+"_W8_multi_last.pth"
os.chdir(folder_name)

for iteration in tqdm(range(1, iteration_n+1)):
    for t in range(repeat_n):
        map_nums = np.random.choice(num_train, batch_size, replace=False)
        input_maps = []
        target_maps = []
        facts = []
        for i in range(batch_size):
            tar = []
            data = np.load(str(map_nums[i]) + 'tr.npz')
            box_cont = data['freq_cont_conv_block_qu']
            box_cmb = data['block_cmb_conv_qu']
            fact = data['fact']
            facts.append(fact)
            inp_q = torch.tensor(box_cont[:,0])
            inp_u = torch.tensor(box_cont[:,1])
            inp = torch.cat((inp_q,inp_u), dim=0)
            tar_q = torch.tensor(box_cmb[0])
            tar_u = torch.tensor(box_cmb[1])
            tar = torch.stack((tar_q,tar_u), dim=0)
            input_maps.append(inp)
            target_maps.append(tar)
        input_maps = torch.stack(input_maps, dim=0)
        input_maps = input_maps.to(torch.float32)
        target_maps = torch.stack(target_maps, dim=0)
        input_maps  = input_maps.to(device, dtype=torch.float32)
        target_maps = target_maps.to(device, dtype=torch.float32)


        pred = net(input_maps).squeeze()
        loss_def,loss_fft, = custom_loss(pred, target_maps,l_def, l_fft)

        loss = loss_def+loss_fft

        loss_train.append(loss.item())

        loss_t_def.append(loss_def.item())
        loss_t_fft.append(loss_fft.item())

        optimizer.zero_grad()
        loss.backward()
        gn = grad_norm(net)
        norm.append(gn)
        optimizer.step()

    map_nums = np.random.choice(num_valid, batch_size, replace=False)
    input_maps = []
    target_maps = []
    facts = []
    for i in range(batch_size):
        data = np.load(str(map_nums[i]) + 'vl.npz')
        box_cont = data['freq_cont_conv_block_qu']
        box_cmb = data['block_cmb_conv_qu']
        fact = data['fact']
        facts.append(fact)
        inp_q = torch.tensor(box_cont[:,0])
        inp_u = torch.tensor(box_cont[:,1])
        inp = torch.cat((inp_q,inp_u), dim=0)
        tar_q = torch.tensor(box_cmb[0])
        tar_u = torch.tensor(box_cmb[1])
        tar = torch.stack((tar_q,tar_u), dim=0)
        input_maps.append(inp)
        target_maps.append(tar)
    input_maps = torch.stack(input_maps, dim=0)
    input_maps = input_maps.to(torch.float32)
    target_maps = torch.stack(target_maps, dim=0)
    input_maps,target_maps = input_maps.to(device), target_maps.to(device)

    net.eval()
    with torch.no_grad():
        pred = net(input_maps).squeeze()
        loss_def,loss_fft = custom_loss(pred, target_maps,l_def, l_fft)
        loss_val = loss_def+loss_fft
    net.train()

    if loss_val.item() < best_loss:
        best_loss = loss_val.item()
        os.chdir('../Results')
        torch.save(net.state_dict(), best_model_path)
        os.chdir('..')
        os.chdir(folder_name)
    for i in range(repeat_n):
        loss_valid.append(loss_val.item())

        loss_v_def.append(loss_def.item())
        loss_v_fft.append(loss_fft.item())

last_loss_train = loss_train[-1]
last_loss_valid = loss_valid[-1]
os.chdir('../Results')
torch.save(net.state_dict(), last_model_path)  # checkpoint at the LAST iteration, in addition to the best one
net.load_state_dict(torch.load(best_model_path, map_location=device))
net.eval()
os.chdir('..')

# Note: the Hessian eigenvalue computation (max/min_hessian_eigenvalue) that
# S2L.py performed here has been removed. It required a double backward pass over
# every network parameter, is very expensive on CPU, and is not used in any result.

print('First loss')
print(loss_train[0])
print('Last loss (train / valid)')
print(last_loss_train, last_loss_valid)
print('Best loss (valid)')
print(best_loss)
os.chdir('Results')
plt.figure()
plt.plot(loss_train, label = 'Train')
plt.plot(loss_valid, label = 'Valid')
plt.plot(norm, label = 'Grad Norm')
plt.yscale('log')
plt.legend()
plt.savefig('loss_'+arch_name+'_'+str(dust_model)+str(sync_model)+'.png')
plt.close()

plt.figure()
plt.plot(loss_t_def, label = 'Train def')
plt.plot(loss_v_def, label = 'Valid def')
plt.plot(loss_t_fft, label = 'Train fft')
plt.plot(loss_v_fft, label = 'Valid fft')
plt.yscale('log')
plt.title('Def wgt = '+str(l_def)+' -- FFT wgt = '+str(l_fft))
plt.legend(fontsize=8)
plt.savefig('component_loss_'+arch_name+'_'+str(dust_model)+str(sync_model)+'.png')
plt.close()

np.savez(
    'training_diagnostics_'+arch_name+'_'+str(dust_model)+str(sync_model)+'.npz',
    loss_train=np.array(loss_train),
    loss_valid=np.array(loss_valid),
    grad_norms=np.array(norm),
    n_params=n_params,
    best_loss=best_loss,
    last_loss_train=last_loss_train,
    last_loss_valid=last_loss_valid
)

os.chdir('..')
'''Edit the dictionary to save the training parameters
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
'''
sim_params['Unt'] =          Unt
sim_params['UntBN'] =        UntBN
sim_params['Lv3'] =          Lv3
sim_params['arch_name'] =    arch_name
sim_params['batch_size'] =   batch_size
sim_params['interation_n'] = iteration_n
sim_params['repeat_n'] =     repeat_n
sim_params['lr'] =           lr
sim_params['l_def'] =        l_def
sim_params['l_fft'] =        l_fft
sim_params['amount_lr'] =    amount_lr
sim_params['depth'] =        depth
sim_params['filts'] =        filts
sim_params['seed'] =         SEED
sim_params['best_loss'] =        best_loss
sim_params['last_loss_train'] =  last_loss_train
sim_params['last_loss_valid'] =  last_loss_valid
sim_params['best_model_path'] =  best_model_path
sim_params['last_model_path'] =  last_model_path
with open('sim_params.pkl', 'wb') as f:
    pickle.dump(sim_params, f)
'''%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
'''
