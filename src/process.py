#!/usr/bin/env python
# coding=utf-8
"""
@author: xiaxu
@license: MIT
@file: process.py
@date: 2025/10/23 15:20
@desc: 处理原始的jsonl数据
"""
from tqdm import tqdm
import pandas as pd
from src import config
from sklearn.model_selection import train_test_split

from src.tokenizer import JiebaTokenizer


def process():
    """

    :return:
    """
    # 读取文件，随机抽取其中1%的样本；文件是一个json line格式每一行都是一个独立的json对象，lines和orient作用类似；最终生成的dataframe格式
    df = pd.read_csv(config.RAW_DATA_DIR / 'online_shopping_10_cats.csv',usecols=['label','review'],
                     encoding='utf-8').dropna() #读取，选择指定列，删除na

    #划分数据集和测试集
    train_df, test_df = train_test_split(df, test_size = 0.2,stratify=df['label']) #测试占0.2，这里按照lebel列进行分层抽样，保证了测试集和训练集中，正向负向与原始数据比例一致
    print(len(train_df),len(test_df))

    # tokenizer
    JiebaTokenizer.build_vocab(train_df['review'],config.MODELS_DIR / "vocab_list.txt") #构建 vocab_list
    tokenize = JiebaTokenizer.from_vocab(config.MODELS_DIR / "vocab_list.txt") #读取词表，返回的是cls，因此可以直接调用encode

    # build_dataset
    train_df['review'] = train_df['review'].apply(lambda x: tokenize.encode(x,config.SEQ_LEN))
    test_df['review'] = test_df['review'].apply(lambda x: tokenize.encode(x,config.SEQ_LEN))
    print(len(train_df),len(test_df))
    print(train_df.shape,test_df.shape)
    print(train_df.head(1))

    #保存
    pd.DataFrame(train_df).to_json(config.PROCESSED_DATA_DIR / 'train_dataset.jsonl',lines=True,orient="records")
    pd.DataFrame(test_df).to_json(config.PROCESSED_DATA_DIR / "test_dataset.jsonl",lines=True,orient="records")

if __name__ == '__main__':
    process()