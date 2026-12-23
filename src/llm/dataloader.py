# Listing 2.5 A dataset for batched inputs and targets
import torch
from torch.utils.data import Dataset, DataLoader

class GPTDatasetV1(Dataset):
    def __init__(self, txt: str, tokenizer, max_length: int, stride:int):
        self.input_ids = []
        self.target_ids = []

        token_ids = tokenizer.encode(txt)                                #A

        for i in range(0, len(token_ids) - max_length, stride):          #B
            input_chunk = token_ids[i:i + max_length]
            target_chunk = token_ids[i + 1: i + max_length + 1]
            self.input_ids.append(torch.tensor(input_chunk))
            self.target_ids.append(torch.tensor(target_chunk))

    def __len__(self):                                                     #C
            return len(self.input_ids)

    def __getitem__(self, idx):                                            #D
            return self.input_ids[idx], self.target_ids[idx]

    @classmethod
    # Listing 2.6 A data loader to generate batches with input-with pairs
    def create_dataloader_v1(cls, 
                        txt: str, 
                        batch_size: int=4, 
                        max_length: int=256,
                        stride: int=128, 
                        shuffle=True, 
                        drop_last=True, 
                        num_workers=0):
        from .tokenizer import BPETokennizer
        tokenizer = BPETokennizer.get_tokenizer("gpt2")                       #A
        dataset = cls(txt, tokenizer, max_length, stride)      #B
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            drop_last=drop_last,                                        #C
            num_workers=num_workers                                               #D
        )

        return dataloader

#A 初始化分词器
#B 创建GPTDatasetV1类
#C drop_last=True会在最后一批次小于指定的batch_size时丢弃该批次，以防止训练期间的损失峰值
#D 用于预处理的CPU进程数量
#A 将整个文本进行分词
#B 使用滑动窗口将书籍分块为最大长度的重叠序列。
#C 返回数据集的总行数
#D 从数据集中返回指定行
