#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon May  5 14:58:02 2025

@author: lgomez
"""
import numpy as np
import pysm3
import pysm3.units as u
import os
from tqdm import tqdm
import camb
import healpy as hp
from lenspyx import synfast
import toml

from spherical import sphere2piecePlane, piecePlane2blocks

H0_m = 67.4
H0_e = 0.5

ombh2_m = 0.0224
ombh2_e = 0.0001

omch2_m = 0.120
omch2_e = 0.001

mnu_m = 0.095
mnu_e = 0.025

omk_m = 0
omk_e = 0

tau_m = 0.054
tau_e = 0.007

ln10As_m = 3.044
ln10As_e = 0.014
As_m = np.exp(ln10As_m)*1e-10
As_e = np.exp(ln10As_e)*1e-10

ns_m = 0.965
ns_e = 0.004

params_m = H0_m,ombh2_m,omch2_m,mnu_m,omk_m,tau_m,As_m,ns_m
params_e = H0_e,ombh2_e,omch2_e,mnu_e,omk_e,tau_e,As_e,ns_e

def params():
    return params_m

def Cls_gen(par, r, lmax):

    pars = camb.CAMBparams()
    pars.set_cosmology(H0=par[0], ombh2=par[1], omch2=par[2], mnu=par[3], omk=par[4],   
                              tau=par[5])
    pars.InitPower.set_params(As=par[6], ns=par[7], r=r)
    pars.WantTensors = True  # Incluir modos tensoriales
    pars.DoLensing = True  # Incluir o no el efecto de lensing
    pars.set_for_lmax(lmax, lens_potential_accuracy=1)
    pars.max_l_tensor = lmax
    results = camb.get_results(pars)
    powers = results.get_cmb_power_spectra(pars, raw_cl=True, lmax=lmax, CMB_unit='muK')
    Cls_len = results.get_lens_potential_cls(raw_cl=True, lmax=lmax, CMB_unit='muK')
    
    Cls_cmb = powers['unlensed_total']
    ell = np.arange(Cls_cmb.shape[0])
    
    Cls = {
    'tt': Cls_cmb[:,0],
    'ee': Cls_cmb[:,1],
    'bb': Cls_cmb[:,2],
    'te': Cls_cmb[:,3],
    'pp': Cls_len[:,0],
    'tp': Cls_len[:,1],
    'ep': Cls_len[:,2]}
    
    return Cls, ell

def lensed_cmb_from_spectra(Cls,nside):
    lmax = 3*nside-1
    geom_info = ('healpix', {'nside':nside}) # Geometry parametrized as above, this is the default
    maps = synfast(Cls, lmax=lmax, verbose=0, geometry=geom_info)
    return [maps['T'],maps['QU'][0],maps['QU'][1]]

def pysm_sky(nside,model):
    file_name = model + ".cfg"
    os.chdir('..')
    data = toml.load(file_name)
    os.chdir(model)
    #Only for d11s6
    if model == 'd11s6':
        seed_d = [np.random.randint(1, 100001), np.random.randint(1, 100001), np.random.randint(1, 100001)]
        seed_s = [np.random.randint(1, 100001), np.random.randint(1, 100001)]
        data['d11']['seeds'] = seed_d
        data['s6']['seeds'] = seed_s
        sky = pysm3.Sky(nside=nside, component_config=data)
    else:
        print('This model is not available yet.')
    return sky

def pysm_sky_test(nside,model):
    file_name = model + ".cfg"
    os.chdir('../..')
    data = toml.load(file_name)
    os.chdir('Results/Test_set')
    #Only for d11s6
    if model == 'd11s6':
        seed_d = [np.random.randint(1, 100001), np.random.randint(1, 100001), np.random.randint(1, 100001)]
        seed_s = [np.random.randint(1, 100001), np.random.randint(1, 100001)]
        data['d11']['seeds'] = seed_d
        data['s6']['seeds'] = seed_s
        sky = pysm3.Sky(nside=nside, component_config=data)
    else:
        print('This model is not available yet.')
    return sky

def map_rotator(orig_map,lon,lat):
    rot = hp.Rotator(deg=True, rot=[lon, lat, 0])
    return rot.rotate_map_pixel(orig_map)
    
def freq_foreg_maps(nside,freqs,dust_model,sync_model,custom,manual):
    
    foreg_maps = []
    if not custom:
        if sync_model == 0:
            sky = pysm3.Sky(nside=nside, preset_strings=[dust_model])
        else:
            sky = pysm3.Sky(nside=nside, preset_strings=[dust_model,sync_model])
    if custom:
        model = dust_model + sync_model
        sky = pysm_sky(nside,model)
    #
    if manual:
        map_test = sky.get_emission(220 * u.GHz)
        map_test = map_test.to(u.uK_CMB, equivalencies=u.cmb_equivalencies(220*u.GHz))
        map_test_q = map_test.value[1]
        test_number = 0
        while test_number == 0:
            lon = np.random.uniform(0, 360)
            lat = np.random.uniform(-90, 90)
            rot_map_q = map_rotator(map_test_q,lon,lat)
            plane_cont_conv_q = sphere2piecePlane(rot_map_q, nside=nside)
            blocks_cont_conv_q = piecePlane2blocks(plane_cont_conv_q, nside=nside)
            block_q = blocks_cont_conv_q['block_11']
            if np.max(block_q)<40: 
                test_number += 1
        
    for i in range(len(freqs)):
        map_sky = sky.get_emission(freqs[i] * u.GHz)
        map_sky = map_sky.to(u.uK_CMB, equivalencies=u.cmb_equivalencies(freqs[i]*u.GHz))
        map_foreg_q = map_sky.value[1]
        map_foreg_u = map_sky.value[2]
        if manual:
            map_foreg_q = map_rotator(map_foreg_q,lon,lat)
            map_foreg_u = map_rotator(map_foreg_u,lon,lat)
        foreg_maps.append([map_foreg_q,map_foreg_u])
        
    return np.array(foreg_maps)

def freq_foreg_maps_test(nside,freqs,dust_model,sync_model,custom,manual):
    
    foreg_maps = []
    if not custom:
        if sync_model == 0:
            sky = pysm3.Sky(nside=nside, preset_strings=[dust_model])
        else:
            sky = pysm3.Sky(nside=nside, preset_strings=[dust_model,sync_model])
    if custom:
        model = dust_model + sync_model
        sky = pysm_sky_test(nside,model)
    
    if manual!=0:
        map_test = sky.get_emission(220 * u.GHz)
        map_test = map_test.to(u.uK_CMB, equivalencies=u.cmb_equivalencies(220*u.GHz))
        map_test_q = map_test.value[1]
        test_number = 0
        while test_number == 0:
            lon = np.random.uniform(0, 360)
            lat = np.random.uniform(-90, 90)
            rot_map_q = map_rotator(map_test_q,lon,lat)
            plane_cont_conv_q = sphere2piecePlane(rot_map_q, nside=nside)
            blocks_cont_conv_q = piecePlane2blocks(plane_cont_conv_q, nside=nside)
            block_q = blocks_cont_conv_q['block_11']
            if np.max(block_q)<40:  # same threshold as freq_foreg_maps (train). It previously compared
                                     # contra 'manual' (True==1), umbral casi inalcanzable -> loop infinito
                test_number += 1
        
    for i in range(len(freqs)):
        map_sky = sky.get_emission(freqs[i] * u.GHz)
        map_sky = map_sky.to(u.uK_CMB, equivalencies=u.cmb_equivalencies(freqs[i]*u.GHz))
        map_foreg_q = map_sky.value[1]
        map_foreg_u = map_sky.value[2]
        if manual:  # BUG FIX: the rotation was not being applied here. freq_foreg_maps (train) did
                    # apply it, while freq_foreg_maps_test (test) computed the rotation for the
                    # acceptance test but never used it for the final map. As a result every test
                    # realization used the same unrotated patch.
            map_foreg_q = map_rotator(map_foreg_q,lon,lat)
            map_foreg_u = map_rotator(map_foreg_u,lon,lat)
        foreg_maps.append([map_foreg_q,map_foreg_u])

    return np.array(foreg_maps)

def conv_with_beam(map_TQU, fwhm_grad, lmax):
    conv_maps = hp.smoothing(map_TQU, fwhm=np.radians(fwhm_grad), lmax=lmax, pol=True)
    return conv_maps

def gaussian(x, sigma):
    return (1.0 / (np.sqrt(2 * np.pi) * sigma)) * np.exp(-x**2 / (2 * sigma**2))

def noise_raw_map_pix(nside,sen):
    npix = hp.nside2npix(nside)
    Om_pix_amin = (4*np.pi/npix) * (180*60/np.pi) ** 2
    sigma_pix = np.sqrt(sen**2/Om_pix_amin)
    noise = np.random.randn(npix)
    noise *= sigma_pix
    return noise

def noise_raw_map_spe(nside,sen,lk,ak,lmin):
    C = (np.pi/(180*60))**2 * sen**2 / (4*np.pi)
    lmax = 3*nside-1
    Cls = np.zeros(lmax)
    ells = np.arange(lmin-1,lmax-1)
    Cls[ells] = C * (1 + (ells/lk) ** ak)
    return hp.synfast([np.zeros_like(Cls),Cls,Cls,np.zeros_like(Cls)],nside)

def coverage_map(nside,center,rad_std,rad_max,rad_num,max_hit):
    rad = np.linspace(0,rad_max,rad_num)
    rad = np.flip(rad)
    vals = gaussian(rad,rad_std)
    vals = vals/np.max(vals)
    hit_dist = max_hit * vals
    hits = np.ones(hp.nside2npix(nside))*hp.UNSEEN
    for i in range(rad_num):
        ipix_disc = hp.query_disc(nside=nside, vec=center, radius=np.radians(rad[i]))
        hits[ipix_disc] = int(hit_dist[i])
    return hits

def add_noise2maps(coverage,noise_raw,cont):
    mask_ones = coverage != hp.UNSEEN
    map_out = np.full_like(coverage, hp.UNSEEN)
    map_out[mask_ones] = cont[mask_ones] + noise_raw[mask_ones] / np.sqrt(coverage[mask_ones])
    mask = np.zeros_like(coverage)
    mask[mask_ones] = 1
    map_out[mask==0] = 0
    return map_out
    
def freq_cont_noise_conv_maps(nside,freqs,beams,coverage,sens,lks,aks,out_freq_i,lmax,lmin,Cls,
                              dust_model,sync_model,custom,manual):
    
    cmb_maps = lensed_cmb_from_spectra(Cls,nside)
    foreg_maps = freq_foreg_maps(nside,freqs,dust_model,sync_model,custom,manual)
    
    freq_cont_conv_maps_qu = []
    
    noise_maps_o = noise_raw_map_spe(nside,sens[out_freq_i],lks[out_freq_i],aks[out_freq_i],lmin)
    noise_q_o, noise_u_o = noise_maps_o[1],noise_maps_o[2]
    for i in range(len(freqs)):
        
        if i != out_freq_i:
            noise_maps = noise_raw_map_spe(nside,sens[i],lks[i],aks[i],lmin)
            
            map_foreg_q = foreg_maps[i][0]
            noise_q = noise_maps[1]
            mp_cont_q = map_foreg_q+cmb_maps[1]
            mp_n_cont_q = add_noise2maps(coverage,noise_q,mp_cont_q)
            
            map_foreg_u = foreg_maps[i][1]
            noise_u = noise_maps[2]
            mp_cont_u = map_foreg_u+cmb_maps[2]
            mp_n_cont_u = add_noise2maps(coverage,noise_u,mp_cont_u)
            
            maps_cont = np.array([np.zeros_like(cmb_maps[0]),mp_n_cont_q,mp_n_cont_u])
            maps_cont_conv = conv_with_beam(maps_cont, beams[i], lmax)
            maps_cont_conv_qu = np.array([maps_cont_conv[1],maps_cont_conv[2]])
            freq_cont_conv_maps_qu.append(maps_cont_conv_qu)
        
        if i == out_freq_i:
            map_foreg_q = foreg_maps[i][0]
            mp_cont_q = map_foreg_q+cmb_maps[1]
            mp_n_cont_q = add_noise2maps(coverage,noise_q_o,mp_cont_q)
            
            map_foreg_u = foreg_maps[i][1]
            mp_cont_u = map_foreg_u+cmb_maps[2]
            mp_n_cont_u = add_noise2maps(coverage,noise_u_o,mp_cont_u)
            
            maps_cont = np.array([np.zeros_like(cmb_maps[0]),mp_n_cont_q,mp_n_cont_u])
            maps_cont_conv = conv_with_beam(maps_cont, beams[i], lmax)
            maps_cont_conv_qu = np.array([maps_cont_conv[1],maps_cont_conv[2]])
            freq_cont_conv_maps_qu.append(maps_cont_conv_qu)
        
        
    freq_cont_conv_maps_qu = np.array(freq_cont_conv_maps_qu)
    
    mp_n_cmb_q = add_noise2maps(coverage,noise_q_o,cmb_maps[1])
    mp_n_cmb_u = add_noise2maps(coverage,noise_u_o,cmb_maps[2])
    
    maps_cmb = np.array([np.zeros_like(cmb_maps[0]),mp_n_cmb_q,mp_n_cmb_u])
    maps_cmb_conv = conv_with_beam(maps_cmb, beams[out_freq_i], lmax)
    maps_cmb_conv_qu = np.array([maps_cmb_conv[1],maps_cmb_conv[2]])
    
    return freq_cont_conv_maps_qu, maps_cmb_conv_qu

def freq_cont_noise_conv_maps_YP(nside,freqs,beams,coverage,sens,lks,aks,out_freq_i,
                                 index,data_dir,lmax,lmin,Cls):
    
    cmb_maps = lensed_cmb_from_spectra(Cls,nside)
    foreg_maps = np.load(data_dir+f'foregYP{index}.npy')
    
    freq_cont_conv_maps_qu = []
    
    noise_maps_o = noise_raw_map_spe(nside,sens[out_freq_i],lks[out_freq_i],aks[out_freq_i],lmin)
    noise_q_o, noise_u_o = noise_maps_o[1],noise_maps_o[2]
    for i in range(len(freqs)):
        
        if i != out_freq_i:
            noise_maps = noise_raw_map_spe(nside,sens[i],lks[i],aks[i],lmin)
            
            map_foreg_q = foreg_maps[i][0]
            noise_q = noise_maps[1]
            mp_cont_q = map_foreg_q+cmb_maps[1]
            mp_n_cont_q = add_noise2maps(coverage,noise_q,mp_cont_q)
            
            map_foreg_u = foreg_maps[i][1]
            noise_u = noise_maps[2]
            mp_cont_u = map_foreg_u+cmb_maps[2]
            mp_n_cont_u = add_noise2maps(coverage,noise_u,mp_cont_u)
            
            maps_cont = np.array([np.zeros_like(cmb_maps[0]),mp_n_cont_q,mp_n_cont_u])
            maps_cont_conv = conv_with_beam(maps_cont, beams[i], lmax)
            maps_cont_conv_qu = np.array([maps_cont_conv[1],maps_cont_conv[2]])
            freq_cont_conv_maps_qu.append(maps_cont_conv_qu)
        
        if i == out_freq_i:
            map_foreg_q = foreg_maps[i][0]
            mp_cont_q = map_foreg_q+cmb_maps[1]
            mp_n_cont_q = add_noise2maps(coverage,noise_q_o,mp_cont_q)
            
            map_foreg_u = foreg_maps[i][1]
            mp_cont_u = map_foreg_u+cmb_maps[2]
            mp_n_cont_u = add_noise2maps(coverage,noise_u_o,mp_cont_u)
            
            maps_cont = np.array([np.zeros_like(cmb_maps[0]),mp_n_cont_q,mp_n_cont_u])
            maps_cont_conv = conv_with_beam(maps_cont, beams[i], lmax)
            maps_cont_conv_qu = np.array([maps_cont_conv[1],maps_cont_conv[2]])
            freq_cont_conv_maps_qu.append(maps_cont_conv_qu)
        
        
    freq_cont_conv_maps_qu = np.array(freq_cont_conv_maps_qu)
    
    mp_n_cmb_q = add_noise2maps(coverage,noise_q_o,cmb_maps[1])
    mp_n_cmb_u = add_noise2maps(coverage,noise_u_o,cmb_maps[2])
    
    maps_cmb = np.array([np.zeros_like(cmb_maps[0]),mp_n_cmb_q,mp_n_cmb_u])
    maps_cmb_conv = conv_with_beam(maps_cmb, beams[out_freq_i], lmax)
    maps_cmb_conv_qu = np.array([maps_cmb_conv[1],maps_cmb_conv[2]])
    
    return freq_cont_conv_maps_qu, maps_cmb_conv_qu

def freq_cont_noise_conv_maps_test(nside,freqs,beams,coverage,sens,lks,aks,out_freq_i,lmax,lmin,Cls,
                              dust_model,sync_model,custom,manual):
    
    cmb_maps = lensed_cmb_from_spectra(Cls,nside)
    foreg_maps = freq_foreg_maps_test(nside,freqs,dust_model,sync_model,custom,manual)
    
    freq_cont_conv_maps_qu = []
    
    noise_maps_o = noise_raw_map_spe(nside,sens[out_freq_i],lks[out_freq_i],aks[out_freq_i],lmin)
    noise_q_o, noise_u_o = noise_maps_o[1],noise_maps_o[2]
    for i in range(len(freqs)):
        
        if i != out_freq_i:
            noise_maps = noise_raw_map_spe(nside,sens[i],lks[i],aks[i],lmin)
            
            map_foreg_q = foreg_maps[i][0]
            noise_q = noise_maps[1]
            mp_cont_q = map_foreg_q+cmb_maps[1]
            mp_n_cont_q = add_noise2maps(coverage,noise_q,mp_cont_q)
            
            map_foreg_u = foreg_maps[i][1]
            noise_u = noise_maps[2]
            mp_cont_u = map_foreg_u+cmb_maps[2]
            mp_n_cont_u = add_noise2maps(coverage,noise_u,mp_cont_u)
            
            maps_cont = np.array([np.zeros_like(cmb_maps[0]),mp_n_cont_q,mp_n_cont_u])
            maps_cont_conv = conv_with_beam(maps_cont, beams[i], lmax)
            maps_cont_conv_qu = np.array([maps_cont_conv[1],maps_cont_conv[2]])
            freq_cont_conv_maps_qu.append(maps_cont_conv_qu)
        
        if i == out_freq_i:
            map_foreg_q = foreg_maps[i][0]
            mp_cont_q = map_foreg_q+cmb_maps[1]
            mp_n_cont_q = add_noise2maps(coverage,noise_q_o,mp_cont_q)
            
            map_foreg_u = foreg_maps[i][1]
            mp_cont_u = map_foreg_u+cmb_maps[2]
            mp_n_cont_u = add_noise2maps(coverage,noise_u_o,mp_cont_u)
            
            maps_cont = np.array([np.zeros_like(cmb_maps[0]),mp_n_cont_q,mp_n_cont_u])
            maps_cont_conv = conv_with_beam(maps_cont, beams[i], lmax)
            maps_cont_conv_qu = np.array([maps_cont_conv[1],maps_cont_conv[2]])
            freq_cont_conv_maps_qu.append(maps_cont_conv_qu)
        
        
    freq_cont_conv_maps_qu = np.array(freq_cont_conv_maps_qu)
    
    mp_n_cmb_q = add_noise2maps(coverage,noise_q_o,cmb_maps[1])
    mp_n_cmb_u = add_noise2maps(coverage,noise_u_o,cmb_maps[2])
    
    maps_cmb = np.array([np.zeros_like(cmb_maps[0]),mp_n_cmb_q,mp_n_cmb_u])
    maps_cmb_conv = conv_with_beam(maps_cmb, beams[out_freq_i], lmax)
    maps_cmb_conv_qu = np.array([maps_cmb_conv[1],maps_cmb_conv[2]])
    
    return freq_cont_conv_maps_qu, maps_cmb_conv_qu

def freq_cont_noise_conv_maps_YP_test(nside,freqs,beams,coverage,sens,lks,aks,out_freq_i,
                                      index,data_dir,lmax,lmin,Cls):
    
    cmb_maps = lensed_cmb_from_spectra(Cls,nside)
    foreg_maps = np.load(data_dir+f'foregYP{index}.npy')
    
    freq_cont_conv_maps_qu = []
    
    noise_maps_o = noise_raw_map_spe(nside,sens[out_freq_i],lks[out_freq_i],aks[out_freq_i],lmin)
    noise_q_o, noise_u_o = noise_maps_o[1],noise_maps_o[2]
    for i in range(len(freqs)):
        
        if i != out_freq_i:
            noise_maps = noise_raw_map_spe(nside,sens[i],lks[i],aks[i],lmin)
            
            map_foreg_q = foreg_maps[i][0]
            noise_q = noise_maps[1]
            mp_cont_q = map_foreg_q+cmb_maps[1]
            mp_n_cont_q = add_noise2maps(coverage,noise_q,mp_cont_q)
            
            map_foreg_u = foreg_maps[i][1]
            noise_u = noise_maps[2]
            mp_cont_u = map_foreg_u+cmb_maps[2]
            mp_n_cont_u = add_noise2maps(coverage,noise_u,mp_cont_u)
            
            maps_cont = np.array([np.zeros_like(cmb_maps[0]),mp_n_cont_q,mp_n_cont_u])
            maps_cont_conv = conv_with_beam(maps_cont, beams[i], lmax)
            maps_cont_conv_qu = np.array([maps_cont_conv[1],maps_cont_conv[2]])
            freq_cont_conv_maps_qu.append(maps_cont_conv_qu)
        
        if i == out_freq_i:
            map_foreg_q = foreg_maps[i][0]
            mp_cont_q = map_foreg_q+cmb_maps[1]
            mp_n_cont_q = add_noise2maps(coverage,noise_q_o,mp_cont_q)
            
            map_foreg_u = foreg_maps[i][1]
            mp_cont_u = map_foreg_u+cmb_maps[2]
            mp_n_cont_u = add_noise2maps(coverage,noise_u_o,mp_cont_u)
            
            maps_cont = np.array([np.zeros_like(cmb_maps[0]),mp_n_cont_q,mp_n_cont_u])
            maps_cont_conv = conv_with_beam(maps_cont, beams[i], lmax)
            maps_cont_conv_qu = np.array([maps_cont_conv[1],maps_cont_conv[2]])
            freq_cont_conv_maps_qu.append(maps_cont_conv_qu)
        
        
    freq_cont_conv_maps_qu = np.array(freq_cont_conv_maps_qu)
    
    mp_n_cmb_q = add_noise2maps(coverage,noise_q_o,cmb_maps[1])
    mp_n_cmb_u = add_noise2maps(coverage,noise_u_o,cmb_maps[2])
    
    maps_cmb = np.array([np.zeros_like(cmb_maps[0]),mp_n_cmb_q,mp_n_cmb_u])
    maps_cmb_conv = conv_with_beam(maps_cmb, beams[out_freq_i], lmax)
    maps_cmb_conv_qu = np.array([maps_cmb_conv[1],maps_cmb_conv[2]])
    
    return freq_cont_conv_maps_qu, maps_cmb_conv_qu

def maps2blocks(maps,nside,freqs):
    
    freq_cont_conv_maps_qu, maps_cmb_conv_qu = maps
    
    maps_cmb_conv_q = maps_cmb_conv_qu[0]
    plane_cmb_conv_q = sphere2piecePlane(maps_cmb_conv_q, nside=nside)
    blocks_cmb_conv_q = piecePlane2blocks(plane_cmb_conv_q, nside=nside)
    block_cmb_conv_q = blocks_cmb_conv_q['block_11']
    
    maps_cmb_conv_u = maps_cmb_conv_qu[1]
    plane_cmb_conv_u = sphere2piecePlane(maps_cmb_conv_u, nside=nside)
    blocks_cmb_conv_u = piecePlane2blocks(plane_cmb_conv_u, nside=nside)
    block_cmb_conv_u = blocks_cmb_conv_u['block_11']
    
    block_cmb_conv_qu = np.array([block_cmb_conv_q,block_cmb_conv_u])
    
    block_cont_conv_qu = []
    for i in range(len(freqs)):
        maps_cont_conv_q = freq_cont_conv_maps_qu[i][0]
        plane_cont_conv_q = sphere2piecePlane(maps_cont_conv_q, nside=nside)
        blocks_cont_conv_q = piecePlane2blocks(plane_cont_conv_q, nside=nside)
        block_cont_conv_q = blocks_cont_conv_q['block_11']
        
        maps_cont_conv_u = freq_cont_conv_maps_qu[i][1]
        plane_cont_conv_u = sphere2piecePlane(maps_cont_conv_u, nside=nside)
        blocks_cont_conv_u = piecePlane2blocks(plane_cont_conv_u, nside=nside)
        block_cont_conv_u = blocks_cont_conv_u['block_11']
        
        block_cont_conv_qu.append([block_cont_conv_q,block_cont_conv_u])
    
    block_cont_conv_qu = np.array(block_cont_conv_qu)
    
    return block_cont_conv_qu, block_cmb_conv_qu

def reduct_tools_from_coverage(coverage):
    nside = hp.npix2nside(len(coverage))
    mask = np.ones(hp.nside2npix(nside))
    mask[coverage==hp.UNSEEN] = 0
    plane_mask = sphere2piecePlane(mask, nside=nside)
    blocks_mask = piecePlane2blocks(plane_mask, nside=nside)
    block_mask = blocks_mask['block_11']
    filas, columnas = np.where(block_mask != 0)
    fila_min, fila_max = filas.min(), filas.max()
    col_min, col_max = columnas.min(), columnas.max()
    max_size = max(fila_max-fila_min,col_max-col_min)
    k=0
    while 2**k <= max_size:
        k+=1
    return fila_min,fila_max,col_min,col_max,2**k

def block_reduction(block,tools,CMB):
    fila_min,fila_max,col_min,col_max,targ_size = tools

    if not CMB:
        smaller_block = block[:,:,fila_min:fila_max,col_min:col_max]
        target_shape = (targ_size, targ_size)
        pad_rows = target_shape[0] - smaller_block.shape[2]
        pad_cols = target_shape[1] - smaller_block.shape[3]
        pad_width = (
        (0, 0),
        (0, 0),  # no se rellena en dim 0
        (0, pad_rows),   # pad only at the bottom along axis 1
        (0, pad_cols)    # pad only on the right along axis 2
        )
        #print(block.shape)
        block_filled = np.pad(smaller_block, pad_width, mode='constant', constant_values=0)
    if CMB:
        smaller_block = block[:,fila_min:fila_max,col_min:col_max]
        target_shape = (targ_size, targ_size)
        pad_rows = target_shape[0] - smaller_block.shape[1]
        pad_cols = target_shape[1] - smaller_block.shape[2]
        pad_width = (
        (0, 0),  # no se rellena en dim 0
        (0, pad_rows),   # pad only at the bottom along axis 1
        (0, pad_cols)    # pad only on the right along axis 2
        )
        #print(block.shape)
        block_filled = np.pad(smaller_block, pad_width, mode='constant', constant_values=0)
    #print(block_filled.shape)
    return block_filled

def block_upgrade(block,tools,nside):
    fila_min,fila_max,col_min,col_max,targ_size = tools
    h, w = fila_max-fila_min, col_max-col_min
    small_block = block[:, :h, :w]
    orig_block = np.zeros((block.shape[0],nside,nside))
    orig_block[:,fila_min:fila_max,col_min:col_max] = small_block
    return orig_block

def sets_generator(num_train,num_valid,nside,freqs,out_freq_i,beams,sens,lks,aks,coverage,tools,
                   dust_model,sync_model,Cls,lmax,lmin,Train,Valid,custom_foreg,manual):
    folder_name = dust_model + sync_model
    if not os.path.exists(folder_name):
        os.makedirs(folder_name)
    if Train:
        os.chdir(folder_name)
        for i in tqdm(range(num_train)):
            cont_maps = freq_cont_noise_conv_maps(nside,freqs,beams,coverage,sens,lks,aks,out_freq_i,
                                                  lmax,lmin,Cls,dust_model,sync_model,custom_foreg,manual)
            freq_cont_conv_block_qu, block_cmb_conv_qu = maps2blocks(cont_maps,nside,freqs)
            
            freq_cont_conv_block_qu = block_reduction(freq_cont_conv_block_qu,tools,CMB=False)
            block_cmb_conv_qu = block_reduction(block_cmb_conv_qu,tools,CMB=True)

            fact = np.max(np.abs(freq_cont_conv_block_qu))
            
            freq_cont_conv_block_qu = freq_cont_conv_block_qu/fact
            block_cmb_conv_qu = block_cmb_conv_qu/fact
            
            np.savez(str(i) +'tr.npz', freq_cont_conv_block_qu=freq_cont_conv_block_qu, 
                     block_cmb_conv_qu=block_cmb_conv_qu, fact=fact)
        os.chdir('..')
            
    if Valid:
        os.chdir(folder_name)
        for i in tqdm(range(num_valid)):
            cont_maps = freq_cont_noise_conv_maps(nside,freqs,beams,coverage,sens,lks,aks,out_freq_i,
                                                  lmax,lmin,Cls,dust_model,sync_model,custom_foreg,manual)
            freq_cont_conv_block_qu, block_cmb_conv_qu = maps2blocks(cont_maps,nside,freqs)
            
            freq_cont_conv_block_qu = block_reduction(freq_cont_conv_block_qu,tools,CMB=False)
            block_cmb_conv_qu = block_reduction(block_cmb_conv_qu,tools,CMB=True)
            
            fact = np.max(np.abs(freq_cont_conv_block_qu))
            
            freq_cont_conv_block_qu = freq_cont_conv_block_qu/fact
            block_cmb_conv_qu = block_cmb_conv_qu/fact
            
            np.savez(str(i) +'vl.npz', freq_cont_conv_block_qu=freq_cont_conv_block_qu, 
                     block_cmb_conv_qu=block_cmb_conv_qu, fact=fact)
        os.chdir('..')
        
def sets_generator_YP(num_train,num_valid,nside,freqs,out_freq_i,beams,sens,lks,aks,coverage,tools,
                   data_dir,Cls,lmax,lmin,Train,Valid):
    folder_name = 'ForegYP'
    if not os.path.exists(folder_name):
        os.makedirs(folder_name)
    if Train:
        os.chdir(folder_name)
        for i in tqdm(range(num_train)):
            cont_maps = freq_cont_noise_conv_maps_YP(nside,freqs,beams,coverage,sens,lks,aks,out_freq_i,
                                                  i,data_dir,lmax,lmin,Cls)
            freq_cont_conv_block_qu, block_cmb_conv_qu = maps2blocks(cont_maps,nside,freqs)
            
            freq_cont_conv_block_qu = block_reduction(freq_cont_conv_block_qu,tools,CMB=False)
            block_cmb_conv_qu = block_reduction(block_cmb_conv_qu,tools,CMB=True)

            fact = np.max(np.abs(freq_cont_conv_block_qu))
            
            freq_cont_conv_block_qu = freq_cont_conv_block_qu/fact
            block_cmb_conv_qu = block_cmb_conv_qu/fact
            
            np.savez(str(i) +'tr.npz', freq_cont_conv_block_qu=freq_cont_conv_block_qu, 
                     block_cmb_conv_qu=block_cmb_conv_qu, fact=fact)
        os.chdir('..')
            
    if Valid:
        os.chdir(folder_name)
        for i in tqdm(range(num_valid)):
            cont_maps = freq_cont_noise_conv_maps_YP(nside,freqs,beams,coverage,sens,lks,aks,out_freq_i,
                                                  i+num_train,data_dir,lmax,lmin,Cls)
            freq_cont_conv_block_qu, block_cmb_conv_qu = maps2blocks(cont_maps,nside,freqs)
            
            freq_cont_conv_block_qu = block_reduction(freq_cont_conv_block_qu,tools,CMB=False)
            block_cmb_conv_qu = block_reduction(block_cmb_conv_qu,tools,CMB=True)
            
            fact = np.max(np.abs(freq_cont_conv_block_qu))
            
            freq_cont_conv_block_qu = freq_cont_conv_block_qu/fact
            block_cmb_conv_qu = block_cmb_conv_qu/fact
            
            np.savez(str(i) +'vl.npz', freq_cont_conv_block_qu=freq_cont_conv_block_qu, 
                     block_cmb_conv_qu=block_cmb_conv_qu, fact=fact)
        os.chdir('..')


def frequency_blocks_test(nside,freqs,out_freq_i,beams,sens,lks,aks,coverage,tools,dust_model,
                          sync_model,lmax,lmin,Cls,custom_foreg,manual):
    cont_maps = freq_cont_noise_conv_maps_test(nside,freqs,beams,coverage,sens,lks,aks,out_freq_i,
                                          lmax,lmin,Cls,dust_model,sync_model,custom_foreg,manual)
    # beams_I: the same common 25.5' beam (excluding 30/40 GHz) used by GP and d11s6,
    # so that the ILC maps are comparable across the three models.
    beams_I = beams[2]*np.ones(6)
    freqs_I = freqs[2:]
    sens_I = sens[2:]
    lks_I = lks[2:]
    aks_I = aks[2:]
    cont_maps_I = freq_cont_noise_conv_maps_test(nside,freqs_I,beams_I,coverage,sens_I,lks_I,aks_I,out_freq_i-2,
                                          lmax,lmin,Cls,dust_model,sync_model,custom_foreg,manual)
    freq_cont_conv_block_qu, block_cmb_conv_qu = maps2blocks(cont_maps,nside,freqs)
    
    freq_cont_conv_block_qu = block_reduction(freq_cont_conv_block_qu,tools,CMB=False)
    block_cmb_conv_qu = block_reduction(block_cmb_conv_qu,tools,CMB=True)

    fact = np.max(np.abs(freq_cont_conv_block_qu))
    
    freq_cont_conv_block_qu = freq_cont_conv_block_qu/fact
    block_cmb_conv_qu = block_cmb_conv_qu/fact

    return freq_cont_conv_block_qu, block_cmb_conv_qu, fact, cont_maps[0], cont_maps_I[0]

def frequency_blocks_test_YP(nside,freqs,out_freq_i,beams,sens,lks,aks,coverage,tools,lmax,lmin,Cls,data_dir,index):
    cont_maps = freq_cont_noise_conv_maps_YP_test(nside,freqs,beams,coverage,sens,lks,aks,out_freq_i,
                                          index,data_dir,lmax,lmin,Cls)
    beams_I = beams[0]*np.ones_like(beams)
    cont_maps_I = freq_cont_noise_conv_maps_YP_test(nside,freqs,beams_I,coverage,sens,lks,aks,out_freq_i,
                                          index,data_dir,lmax,lmin,Cls)
    freq_cont_conv_block_qu, block_cmb_conv_qu = maps2blocks(cont_maps,nside,freqs)
    
    freq_cont_conv_block_qu = block_reduction(freq_cont_conv_block_qu,tools,CMB=False)
    block_cmb_conv_qu = block_reduction(block_cmb_conv_qu,tools,CMB=True)

    fact = np.max(np.abs(freq_cont_conv_block_qu))
    
    freq_cont_conv_block_qu = freq_cont_conv_block_qu/fact
    block_cmb_conv_qu = block_cmb_conv_qu/fact

    return freq_cont_conv_block_qu, block_cmb_conv_qu, fact, cont_maps[0], cont_maps_I[0]


def maps2blocks_foreg(maps,nside,freqs):
    
    freq_cont_conv_maps_qu = maps
    
    block_cont_conv_qu = []
    for i in range(len(freqs)):
        maps_cont_conv_q = freq_cont_conv_maps_qu[i][0]
        plane_cont_conv_q = sphere2piecePlane(maps_cont_conv_q, nside=nside)
        blocks_cont_conv_q = piecePlane2blocks(plane_cont_conv_q, nside=nside)
        block_cont_conv_q = blocks_cont_conv_q['block_11']
        
        maps_cont_conv_u = freq_cont_conv_maps_qu[i][1]
        plane_cont_conv_u = sphere2piecePlane(maps_cont_conv_u, nside=nside)
        blocks_cont_conv_u = piecePlane2blocks(plane_cont_conv_u, nside=nside)
        block_cont_conv_u = blocks_cont_conv_u['block_11']
        
        block_cont_conv_qu.append([block_cont_conv_q,block_cont_conv_u])
    
    block_cont_conv_qu = np.array(block_cont_conv_qu)
    
    return block_cont_conv_qu

def foreg_generator(num_train,nside,freqs,dust_model,sync_model,custom_foreg):
    if sync_model is not 0:
        folder_name = dust_model + sync_model
    else:
        folder_name = dust_model
    if not os.path.exists(folder_name):
        os.makedirs(folder_name)
    if True:
        os.chdir(folder_name)
        for i in tqdm(range(num_train)):
            foreg_maps = freq_foreg_maps(nside,freqs,dust_model,sync_model,custom_foreg)
            freq_foreg_conv_block_qu= maps2blocks_foreg(foreg_maps,nside,freqs)
            
            np.savez(str(i) +'fg.npz', foreg_block_qu=freq_foreg_conv_block_qu)
        os.chdir('..')