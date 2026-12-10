import torch
import torch.nn as nn
from cs336_basics import Linear

class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.w1 = Linear.Linear(d_model, d_ff)
        self.w2 = Linear.Linear(d_ff, d_model)
        self.w3 = Linear.Linear(d_model, d_ff)

    def forward(self, x):
        Gate = self.w1(x)
        x = Gate*torch.sigmoid(Gate) * self.w3(x)
        return self.w2(x)