import torch
import torch.nn as nn
import torch.nn.functional as F
class Softmax(nn.Module):
    def __init__(self,v: torch.Tensor,d: int) -> None:
        super().__init__()
        self.v=v
        self.dimension=d
        

    def forward(self):
        exp=torch.exp(self.v-torch.max(self.v,dim=self.dimension,keepdim=True).values) 
        #torch.exp()计算矩阵里所有元素的指数，torch.max()返回最大值，keepdim=True保持维度不变
        #减去最大值这样所有的指数都小于1，避免溢出
        softmax =exp/torch.sum(exp,dim=self.dimension,keepdim=True)
        #torch.sum()计算矩阵里所有元素的和，keepdim=True保持维度不变，沿着运算那一维补 1（广播）
        #不指定dim就是全部求和，指定dim就是沿着指定维度求和
        return softmax
    