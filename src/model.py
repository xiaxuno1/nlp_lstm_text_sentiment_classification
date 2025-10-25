#!/usr/bin/env python
# coding=utf-8
"""
@author: xiaxu
@license: MIT
@file: model.py
@date: 2025/10/24 15:25
@desc: 
"""
import torch
from torch import nn

from src import config


class TextSentimentClassifier(nn.Module):
    def __init__(self,vocab_size,padding_index):
        super().__init__()
        #把每个词，映射称为vocab_size长，DIM维的稠密向量，包括了pad；i:[batch_size,seq_len],o:[batch_size,seq_len,dim]
        self.embedding = nn.Embedding(vocab_size,config.EMBEDDING_DIM, padding_idx = padding_index)
        # input_size为每个时间步的输入维度，
        # outputs(output,h,c):o:[batch_size,seq_len,hidden_size],h:[1,bach_size,hidden_size]
        self.lstm = nn.LSTM(input_size = config.EMBEDDING_DIM,
                            hidden_size = config.HIDDEN_SIZE,
                            batch_first = True)
        # 把最后的隐藏状态hidden_size映射为一个标量（1表示输出维度为1），
        self.linear = nn.Linear(config.HIDDEN_SIZE,1)


    def forward(self,x):
        # x:[batch_size,seq_len]
        embed = self.embedding(x)
        # embed:[batch_size,seq_len,embedding_dim]
        output, (hidden, cell) = self.lstm(embed)
        # o:[batch_size,seq_len,hidden_size],h:[1,batch_size,hidden_size] c:[1,batch_size,hidden_size]
        #获取每个样本真实的最后一个token的有效隐藏状态
        batch_indexes = torch.arange(0,output.shape[0]) #生成[0,1,2...batch_size-1]
        # x:[batch_size,seq_len] 去除padding，对seq_len求和，降维
        lengths = (x != self.embedding.padding_idx).sum(dim=1) #计算真实有效token实际长度，排除padding
        #batch_indexes是一个list：[0,1,2...batch_size-1]因此实现了按照每个样本对应的最后一个有效输入的隐状态，
        # 这个包含了前面时间步的所有信息
        last_hidden = output[batch_indexes, lengths-1]

        output = self.linear(last_hidden).squeeze(-1) #通过线性层最终[batch_size,1],squeeze后[batch_size]，即情感得分
        return output