import torch
import torch.nn as nn
import torch.nn.functional as F


class Embedding(nn.Module):
    def __init__(self,num_embeddings,embedding_dim,device=None,dtype=None) -> None:
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.device = device
        self.dtype = dtype
        Embedding_matrix=torch.empty(num_embeddings,embedding_dim,device=device,dtype=dtype)
        self.weight=torch.nn.parameter.Parameter(data=Embedding_matrix,requires_grad=True)
        nn.init.trunc_normal_(self.weight,0,1,-3,3)

    def forward(self,token_ids: torch.Tensor)-> torch.Tensor:
        return self.weight[token_ids] # 返回的是对应的embedding vector