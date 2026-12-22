import torch.nn as nn

from cs336_basics.rmsnorm import RMSNorm as rmsnorm
from cs336_basics.multihead_self_attention import Multihead_self_attention as multihead_self_attention
from cs336_basics.positionwise_feedforward import SwiGLU as positionwise_feedforward

class transformer_block(nn.Module):
    def __init__(self,d_model: int,num_heads: int,d_ff: int,max_seq_len: int,
        theta: float,) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_ff = d_ff
        self.max_seq_len = max_seq_len
        self.theta = theta
        self.ln1=rmsnorm(d_model)
        self.attn=multihead_self_attention(d_model,num_heads,max_seq_len,theta)
        self.ln2=rmsnorm(d_model)
        self.ffn=positionwise_feedforward(d_model,d_ff)
    def forward(self, x,token_positions):
        ln1_out=self.ln1(x)
        attn_out=self.attn(ln1_out,token_positions)
        add1=attn_out+x
        ln2_out=self.ln2(add1)
        ffn_out=self.ffn(ln2_out)
        return ffn_out+add1#第一次 Add 的结果：Attention 的计算结果与原始输入相加。