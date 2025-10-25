#!/usr/bin/env python
# coding=utf-8
"""
@author: xiaxu
@license: MIT
@file: evaluate.py
@date: 2025/10/23 19:37
@desc:模型的评估，使用test_dataset评估
"""
import torch

from src import config
from src.dataset import get_dataloader
from src.model import TextSentimentClassifier
from src.predict import predict_batch
from src.tokenizer import JiebaTokenizer


def evaluate(model, test_dataloader,device):
    """
    在测试集上计算top1 和top5准确率
    :param model:
    :param test_dataset:
    :param device:
    :return:
    """
    model.eval()
    acc_count = 0
    total = 0
    for data, targets in test_dataloader:
        inputs = data.to(device) #[batch_size,seq_len]
        targets = targets.tolist() #[batch_size,]->[batch_size]
        batch_result = predict_batch(model, inputs) #list:[bathc_size]
        for target,result in zip(targets,batch_result): #zip实现了打包成对迭代[(target[0],top5_indexes_list[0]),()]
            total +=1
            result = 1 if result > 0.5 else 0
            if result == target: acc_count += 1
    return acc_count/total

def run_evaluation():
    # 设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 词表
    tokenizer = JiebaTokenizer.from_vocab(config.MODELS_DIR / 'vocab_list.txt')

    # model
    model = TextSentimentClassifier(vocab_size=tokenizer.vocab_size,padding_index=tokenizer.pad_index).to(device)
    model.load_state_dict(torch.load(config.MODELS_DIR / 'best.pth')) #加载训练完成模型参数
    print("模型加载完成，开始评估")
    # 数据集
    test_dataloader = get_dataloader(train=False)

    #评估
    acc = evaluate(model, test_dataloader, device)
    print('评估精度:', acc) # 0.916

if __name__ == '__main__':
    run_evaluation()