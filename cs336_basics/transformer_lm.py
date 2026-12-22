from torch import Tensor
import torch
import torch.nn as nn
from jaxtyping import Bool, Float, Int
from cs336_basics.Linear import Linear
from cs336_basics.embedding import Embedding as embedding

from cs336_basics.rmsnorm import RMSNorm as rmsnorm
from cs336_basics.multihead_self_attention import Multihead_self_attention as multihead_self_attention
from cs336_basics.positionwise_feedforward import SwiGLU as positionwise_feedforward
from cs336_basics.transformer_block import transformer_block

class transformer_lm(nn.Module):
    def __init__(self, vocab_size: int,
        context_length: int,d_model: int, num_layers: int,num_heads: int,d_ff: int,max_seq_len: int,
        theta: float) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.token_embeddings = embedding(vocab_size, d_model)
        self.d_model = d_model
        self.lm_head = Linear(d_model, vocab_size)
        self.context_length = context_length
        self.ln_final = rmsnorm(d_model)
        self.layers = nn.ModuleList([transformer_block(d_model,num_heads,d_ff,max_seq_len,theta) for _ in range(num_layers)])
    def forward(self,  in_indices: Int[Tensor, " batch_size sequence_length"],):
        # Convert token indices to embeddings
        embeddings = self.token_embeddings(in_indices)
        # Pass through the transformer blocks
        for block in self.layers:
            embeddings = block(embeddings, token_positions=torch.arange(in_indices.shape[1], device=in_indices.device))
        embeddings=self.ln_final(embeddings)
        # Project to vocabulary size for language modeling
        logits = self.lm_head(embeddings)
        return logits