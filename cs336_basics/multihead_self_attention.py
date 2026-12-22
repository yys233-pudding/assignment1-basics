import torch
import torch.nn as nn
from cs336_basics.rope import RoPE
from cs336_basics.scaled_dot_product_attention import scaled_dot_product_attention
from cs336_basics.Linear import Linear
from jaxtyping import Bool, Float, Int
#可选：RoPE
class Multihead_self_attention(nn.Module):
    def __init__(self,d_model: int,num_heads: int,max_seq_len: int| None = None,theta:float| None = None) -> None:
        super().__init__()
        assert d_model % num_heads == 0
        d_head=d_model // num_heads
        self.q_proj = Linear(d_model,d_model)
        self.k_proj = Linear(d_model,d_model)
        self.v_proj = Linear(d_model,d_model)
        self.output_proj = Linear(d_model,d_model)
        self.num_heads=num_heads
        self.dimension=d_model
        self.d_head=d_head
        self.rope_module=RoPE(theta=theta,d_k=self.d_head,max_seq_len=max_seq_len) if max_seq_len is not None and theta is not None else None
    def split_heads(self,x):
        '''
        对输入进行 Q 投影，然后通过 reshape 将最后一个特征维度拆分为头数和每个头的特征维度。
        reshape 保持元素的逻辑排列顺序不变，因此拆出的两个维度相邻。
        形状变化：(B, T, D) → (B, T, H, Dh)
        '''
        x_re=torch.reshape(x,(x.shape[0],x.shape[1],self.num_heads,self.d_head))
        '''
        交换 sequence length 和 num_heads 两个维度，使每个头独立拥有所有 token 的特征。
        将头维度视为额外的批次维度，方便后续并行计算各个头的注意力。
        形状变化：(B, T, H, Dh) → (B, H, T, Dh)
        '''
        x_transpose=torch.transpose(x_re,1,2)
        return x_transpose
       
    def forward(self, x,token_positions: Int[torch.Tensor, " ... sequence_length"] | None = None):
       
        Q_split=self.split_heads(self.q_proj(x))
        Q_split=self.rope_module(Q_split,token_positions) if self.rope_module is not None and token_positions is not None else Q_split
        K_split=self.split_heads(self.k_proj(x))
        K_split=self.rope_module(K_split,token_positions) if self.rope_module is not None and token_positions is not None else K_split
        V_split=self.split_heads(self.v_proj(x))
        # 计算多头注意力
        #unsqueeze作用：指定位置插入一个维度，方便后续的广播操作
        #mask要在计算attention_scores之前创建，确保在计算注意力分数时应用掩码
        causal_mask=torch.tril(torch.ones((x.shape[1],x.shape[1]),dtype=torch.bool,device=x.device)).unsqueeze(0).unsqueeze(0)
        attention_scores=scaled_dot_product_attention(Q_split,K_split,V_split,mask=causal_mask)
        # 将多头注意力的输出重新组合成一个张量
        attention_scores=torch.reshape(torch.transpose(attention_scores,1,2),(attention_scores.shape[0],attention_scores.shape[2],self.dimension))
        # 通过输出投影层
        output=self.output_proj(attention_scores)
        return output