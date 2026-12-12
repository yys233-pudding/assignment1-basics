import torch
import torch.nn as nn
import torch.nn.functional as F

class RoPE(nn.Module):
    def __init__(self,theta: float, d_k: int, max_seq_len: int, device=None)-> None:
        super().__init__()
        self.theta = theta
        self.d_k = d_k
        self.max_seq_len = max_seq_len
        self.device = device
        positions=torch.arange(max_seq_len, device=device).unsqueeze(1) #unsqueeze表示在参数对应索引位置插入 1 维
        frequencies=torch.arange(d_k//2, device=device).unsqueeze(0) #unsqueeze表示在参数对应索引位置插入 1 维
        theta_ik=positions/(theta**(2*frequencies/d_k)) 
        nn.Module.register_buffer(self, "cos_cached", torch.cos(theta_ik))
        nn.Module.register_buffer(self, "sin_cached", torch.sin(theta_ik))
    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        for i in range(self.d_k//2): #不需要显式构造矩阵，直接写出线性变换后的结果，对 x 每两维进行一次位置变换
            x_temp1=x[..., 2*i].clone()  # 保存原始的 x[..., 2*i] 值
            x_temp2=x[..., 2*i+1].clone()  # 保存原始的 x[..., 2*i+1] 值
            x[..., 2*i] = x_temp1*self.cos_cached[token_positions, i] - x_temp2*self.sin_cached[token_positions, i]
            x[..., 2*i+1] = x_temp1*self.sin_cached[token_positions, i] + x_temp2*self.cos_cached[token_positions, i]
        return x    
        
        