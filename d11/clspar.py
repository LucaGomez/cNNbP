import numpy as np
import os
from nah_master import nah_master
import pickle

nside = 512
nlb = 12
num_test = 50

Cls_EE_rec = []
Cls_BB_rec = []
Cls_EE_tru = []
Cls_BB_tru = []
os.chdir('Results')
mask = np.load('mask.npy')
data = np.load('maps.npz')
maps = data['rec_maps']
for i in range(num_test):    
    map = maps[i]
    ll, clsn_rec = nah_master(map, mask, bl=None, nside=nside, nlb=nlb)
    clee_rec = clsn_rec[0]
    clbb_rec = clsn_rec[3]
    os.chdir('Test_set')
    data2 = np.load(str(i) + 'te.npz')
    os.chdir('..')
    ll = data2['ll'] 
    clee_tar = data2['clee_tar'] 
    clbb_tar = data2['clbb_tar']    
    Cls_EE_rec.append(clee_rec)
    Cls_EE_tru.append(clee_tar)
    Cls_BB_rec.append(clbb_rec)
    Cls_BB_tru.append(clbb_tar)

os.chdir('..')

np.savez('Clspar_rt.npz',ll=ll,e_r=Cls_EE_rec,e_t=Cls_EE_tru,b_r=Cls_BB_rec,b_t=Cls_BB_tru)

os.chdir('..')
