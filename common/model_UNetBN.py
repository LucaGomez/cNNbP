#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Dec 17 13:50:09 2025

@author: lgomez
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# -----------------------
# Basic blocks
# -----------------------

def conv3x3(in_channels, out_channels, stride=1, padding=1, bias=True):
    return nn.Conv2d(
        in_channels, out_channels,
        kernel_size=3, stride=stride,
        padding=padding, bias=bias
    )


def conv1x1(in_channels, out_channels):
    return nn.Conv2d(
        in_channels, out_channels,
        kernel_size=1, stride=1
    )


def upconv2x2(in_channels, out_channels):
    return nn.ConvTranspose2d(
        in_channels, out_channels,
        kernel_size=2, stride=2
    )


# -----------------------
# Encoder block
# -----------------------

class DownConv(nn.Module):
    def __init__(self, in_channels, out_channels, pooling=True):
        super().__init__()

        self.conv1 = conv3x3(in_channels, out_channels)
        self.bn1   = nn.BatchNorm2d(out_channels)

        self.conv2 = conv3x3(out_channels, out_channels)
        self.bn2   = nn.BatchNorm2d(out_channels)

        self.pooling = pooling
        if pooling:
            self.pool = nn.MaxPool2d(2, 2)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        before_pool = x
        if self.pooling:
            x = self.pool(x)
        return x, before_pool


# -----------------------
# Decoder block
# -----------------------

class UpConv(nn.Module):
    def __init__(self, in_channels, out_channels,
                 merge_mode='concat'):
        super().__init__()

        self.merge_mode = merge_mode

        self.upconv = upconv2x2(in_channels, out_channels)

        in_conv = 2 * out_channels if merge_mode == 'concat' else out_channels

        self.conv1 = conv3x3(in_conv, out_channels)
        self.bn1   = nn.BatchNorm2d(out_channels)

        self.conv2 = conv3x3(out_channels, out_channels)
        self.bn2   = nn.BatchNorm2d(out_channels)

    def forward(self, from_down, from_up):
        from_up = self.upconv(from_up)

        if self.merge_mode == 'concat':
            x = torch.cat((from_up, from_down), dim=1)
        else:
            x = from_up + from_down

        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        return x


# -----------------------
# UNet principal
# -----------------------

class UNetLBN(nn.Module):
    def __init__(self,
                 num_classes,
                 in_channels=3,
                 depth=5,
                 start_filts=64,
                 merge_mode='concat'):
        super().__init__()

        self.num_classes = num_classes
        self.in_channels = in_channels
        self.depth = depth
        self.start_filts = start_filts
        self.merge_mode = merge_mode

        self.down_convs = nn.ModuleList()
        self.up_convs   = nn.ModuleList()

        # Encoder
        outs = None
        for i in range(depth):
            ins = self.in_channels if i == 0 else outs
            outs = self.start_filts * (2 ** i)
            pooling = i < depth - 1
            self.down_convs.append(
                DownConv(ins, outs, pooling=pooling)
            )

        # Decoder (depth - 1 blocks)
        for i in range(depth - 1):
            ins = outs
            outs = ins // 2
            self.up_convs.append(
                UpConv(ins, outs, merge_mode=self.merge_mode)
            )

        self.conv_final = conv1x1(outs, self.num_classes)

        self._reset_params()

    # -----------------------
    # Initialisation
    # -----------------------

    def _reset_params(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    # -----------------------
    # Forward
    # -----------------------

    def forward(self, x):
        encoder_outs = []

        for module in self.down_convs:
            x, before_pool = module(x)
            encoder_outs.append(before_pool)

        for i, module in enumerate(self.up_convs):
            skip = encoder_outs[-(i + 2)]
            x = module(skip, x)

        x = self.conv_final(x)
        return x
