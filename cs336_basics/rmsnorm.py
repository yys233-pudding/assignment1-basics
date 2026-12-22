import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5, device=None, dtype=None) -> None:
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        self.device = device
        self.dtype = dtype
        self.weight = nn.Parameter(torch.empty(d_model, device=device, dtype=dtype))
        nn.init.ones_(self.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute the RMS of the input tensor
        dtype=x.dtype  # store the original dtype of x
        x= x.to(torch.float32)  # Ensure x is in float32 for numerical stability
        rms = torch.sqrt(torch.mean(x ** 2, dim=-1, keepdim=True)+ self.eps)
        # Normalize the input tensor
        x = x / rms 
        # Scale the normalized tensor
        x = x * self.weight
        return x.to(dtype)  # Convert back to the original dtype