#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Dec 18 11:45:45 2025

@author: lgomez
"""
import torch 

def grad_norm(model):
    total_norm = 0.0
    for p in model.parameters():
        if p.grad is not None:
            param_norm = p.grad.data.norm(2)
            total_norm += param_norm.item() ** 2
    return total_norm ** 0.5

def hessian_vector_product(loss, model, v):
    grads = torch.autograd.grad(loss, model.parameters(), create_graph=True)
    grad_vec = torch.cat([g.view(-1) for g in grads])
    Hv = torch.autograd.grad(grad_vec @ v, model.parameters(), retain_graph=True)
    Hv_vec = torch.cat([h.contiguous().view(-1) for h in Hv])
    return Hv_vec

def max_hessian_eigenvalue(model, loss, n_iter=20):
    params = [p for p in model.parameters() if p.requires_grad]
    n_params = sum(p.numel() for p in params)

    v = torch.randn(n_params, device=loss.device)
    v = v / v.norm()

    for _ in range(n_iter):
        Hv = hessian_vector_product(loss, model, v)
        v = Hv / Hv.norm()

    lambda_max = torch.dot(v, hessian_vector_product(loss, model, v))
    return lambda_max.item()

def min_hessian_eigenvalue(model, loss, n_iter=20):
    params = [p for p in model.parameters() if p.requires_grad]
    n_params = sum(p.numel() for p in params)

    v = torch.randn(n_params, device=loss.device)
    v = v / v.norm()

    for _ in range(n_iter):
        Hv = hessian_vector_product(loss, model, v)
        v = -Hv / Hv.norm()

    lambda_min = torch.dot(v, hessian_vector_product(loss, model, v))
    return lambda_min.item()
