import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class Linear(nn.Module):
    def __init__(self, in_features, out_features, device=None, dtype=None) -> None:
        super().__init__()
        W=torch.empty(out_features,in_features,device=device,dtype=dtype)
        self.weight=torch.nn.parameter.Parameter(data=W, requires_grad=True)
        #需要保存为实例属性（加self.,不然局部变量forward无法访问）
        truncated=math.sqrt(2/(in_features+out_features))
        nn.init.trunc_normal_(self.weight,0,truncated,-3*truncated,3*truncated)
        #在_init_里初始化不然在forward里每次前向计算都重新初始化一次

    def forward(self, input): # forward构造前向计算的layer structure  
       return input@self.weight.transpose(0,1) #参数要传入交换的两个维度