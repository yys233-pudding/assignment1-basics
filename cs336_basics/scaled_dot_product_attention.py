import torch.nn as nn
import torch.nn.functional as F



class Scale_dot_product_attention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        
    def forward(self, x):
       
        return F.relu(self.conv2(x))