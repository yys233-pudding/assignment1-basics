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
        #减去最大值这样所有的指数都小于1，避免溢出
        softmax =exp/torch.sum(exp,dim=self.dimension,keepdim=True)
        return softmax
    