#!/usr/bin/env python
# coding=utf-8
"""
@author: xiaxu
@license: MIT
@file: test.py
@date: 2025/10/25 10:10
@desc: 
"""
import random

import torch

output = torch.randn(4,3,2) # [batch_size,seq_len,hidden_size]
print(output)
print(output[3,2]) #取出
