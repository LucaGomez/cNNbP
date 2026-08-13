#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jan 21 19:36:31 2025

@author: lgomez
"""

import numpy as np
import matplotlib.pyplot as plt
import torch
from tqdm import tqdm
import os
import random
import pickle

from training_tools import custom_loss
from diag_train_tools import grad_norm, hessian_vector_product, max_hessian_eigenvalue, min_hessian_eigenvalue
'''Training parameters
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
'''
Unt = False
UntBN = True
Lv3 = False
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
with open('sim_params.pkl', 'rb') as archivo:
    sim_params = pickle.load(archivo)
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
random.seed(7)
'''%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
'''

'''Defines the network architecture.
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
'''
if Unt:
    from model_UNet import UNetL
    net = UNetL(num_classes=2,in_channels=2*len(freqs),depth=depth,start_filts=filts,
          up_mode='transpose',merge_mode='concat')
if UntBN:
    from model_UNetBN import UNetLBN
    net = UNetLBN(num_classes=2,in_channels=2*len(freqs),depth=depth,start_filts=filts,
          merge_mode='concat')
if Lv3:
    from model_LV3net import CMBFSCNN_lv3_2o
    net = CMBFSCNN_lv3_2o(in_channels = 2*len(freqs), out_channels = 2, n_feats = filts)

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
#scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', 
#                                                       factor=0.1, patience=50)
#scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr, total_steps=None, epochs=None, steps_per_epoch=None, pct_start=0.3, anneal_strategy='cos', cycle_momentum=True, base_momentum=0.85, max_momentum=0.95, div_factor=25.0, final_div_factor=10000.0, three_phase=False, last_epoch=-1)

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
    
best_loss = float('inf')  # <<<
best_model_path = "unet_model_"+str(dust_model)+str(sync_model)+".pth"  # <<<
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
        #input_maps, target_maps = input_maps.to(device), target_maps.to(device)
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

    #scheduler.step(loss)
    #if iteration in ch_pts:
    #    lr = lr * 1e-1
    #    optimizer.param_groups[0]['lr'] = lr
    #    print('New learning rate = '+str(optimizer.param_groups[0]['lr']))
        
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
os.chdir('../Results')
net.load_state_dict(torch.load(best_model_path, map_location=device))
net.eval()

map_nums = np.random.choice(num_valid, batch_size, replace=False)
input_maps = []
target_maps = []
os.chdir('..')
os.chdir(folder_name)
for i in range(batch_size):
    data = np.load(str(map_nums[i]) + 'vl.npz')
    box_cont = data['freq_cont_conv_block_qu']
    box_cmb = data['block_cmb_conv_qu']
    inp = torch.cat((torch.tensor(box_cont[:,0]),
                     torch.tensor(box_cont[:,1])), dim=0)
    tar = torch.stack((torch.tensor(box_cmb[0]),
                       torch.tensor(box_cmb[1])), dim=0)
    input_maps.append(inp)
    target_maps.append(tar)
os.chdir('..')
input_maps = torch.stack(input_maps).to(device, dtype=torch.float32)
target_maps = torch.stack(target_maps).to(device, dtype=torch.float32)

pred = net(input_maps).squeeze()
loss_def, loss_fft = custom_loss(pred, target_maps, l_def, l_fft)
loss_hess = loss_def + loss_fft

lambda_max = max_hessian_eigenvalue(net, loss_hess)
lambda_min = min_hessian_eigenvalue(net, loss_hess)


print('First loss')
print(loss_train[0])
print('Last loss')
print(loss_train[-1])    
print('Best loss')
print(best_loss)
os.chdir('Results')
plt.figure()
plt.plot(loss_train, label = 'Train')
plt.plot(loss_valid, label = 'Valid')
plt.plot(norm, label = 'Grad Norm')
'''
for k in ch_pts:
    plt.axvline(repeat_n*k, linestyle = 'dotted', color = 'g')
'''
plt.yscale('log')
plt.legend()
plt.savefig('loss_'+str(dust_model)+str(sync_model)+'.png')
plt.show()

plt.figure()
plt.plot(loss_t_def, label = 'Train def')
plt.plot(loss_v_def, label = 'Valid def')
plt.plot(loss_t_fft, label = 'Train fft')
plt.plot(loss_v_fft, label = 'Valid fft')
'''
for k in ch_pts:
    plt.axvline(repeat_n*k, linestyle = 'dotted', color = 'g')
'''
plt.yscale('log')
plt.title('Def wgt = '+str(l_def)+' -- FFT wgt = '+str(l_fft))
plt.legend(fontsize=8)
plt.savefig('component_loss_'+str(dust_model)+str(sync_model)+'.png')
plt.show()

np.savez(
    'training_diagnostics_'+str(dust_model)+str(sync_model)+'.npz',
    loss_train=np.array(loss_train),
    loss_valid=np.array(loss_valid),
    grad_norms=np.array(norm),
    lambda_max=lambda_max,
    lambda_min=lambda_min,
    n_params=n_params
)

os.chdir('..')
'''Edit the dictionary to save the training parameters
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
'''
sim_params['Unt'] =          Unt
sim_params['Lv3'] =          Lv3
sim_params['batch_size'] =   batch_size
sim_params['interation_n'] = iteration_n
sim_params['repeat_n'] =     repeat_n
sim_params['lr'] =           lr
sim_params['l_def'] =        l_def
sim_params['l_fft'] =        l_fft
sim_params['amount_lr'] =    amount_lr
sim_params['depth'] =        depth
sim_params['filts'] =        filts
with open('sim_params.pkl', 'wb') as f:
    pickle.dump(sim_params, f)
'''%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
'''
