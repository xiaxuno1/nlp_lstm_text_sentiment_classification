#!/usr/bin/env python
# coding=utf-8
"""
@author: xiaxu
@license: MIT
@file: predict.py
@date: 2025/10/24 09:52
@desc: 
"""
import torch

from src import config
from src.model import TextSentimentClassifier
from src.tokenizer import JiebaTokenizer


def predict_batch(model, inputs):
    model.eval()
    with torch.no_grad():
        outputs = model(inputs) #inputs:[batch_size,seq_len] output:[batch_size,1 logits
    batch_result = torch.sigmoid(outputs) #将输出经过sigmoid 最终映射到[0,1]之间

    return batch_result.tolist() #[[0.1],[0.5]]

#预测流程
def predict(text,model,tokenizer, device):
    # 处理输入
    indexes = tokenizer.encode(text,config.SEQ_LEN) # 编码 word2index
    input_tensor = torch.tensor([indexes], dtype=torch.long, device=device) # tensor，因为model接收[batch_size,seq_len],因此[indexes]

    # 预测
    batch_result = predict_batch(model, input_tensor)
    return batch_result[0] #输出为[batch_size],因此[0]

def run_predict():
    # 准备资源
    # 1. 确定设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 2.词表
    tokenizer = JiebaTokenizer.from_vocab(config.MODELS_DIR / 'vocab_list.txt')
    print("词表加载成功")

    # 3. 模型
    model = TextSentimentClassifier(vocab_size=tokenizer.vocab_size,padding_index=tokenizer.pad_index).to(device)
    model.load_state_dict(torch.load(config.MODELS_DIR / 'best.pth'))
    print("模型加载成功")

    print("欢迎使用情感分析模型(输入q或者quit退出)")
    while True:
        user_input = input("> ")
        if user_input in ['q', 'quit']:
            print("欢迎下次再来")
            break
        if user_input.strip() == '':
            print("请输入内容")
            continue
        result = predict(user_input, model, tokenizer, device)
        print(f'预测结果:',result)
        if result >0.5:
            print(f'正向（置信度:{result})')
        else:
            print(f'负向（置信度:{1-result})')

if __name__ == '__main__':
    run_predict()