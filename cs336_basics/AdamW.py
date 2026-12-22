from collections.abc import Callable, Iterable
from typing import Optional
import torch
import math
#训练多少轮终止，是由训练循环（Training Loop）控制的，优化器只负责更新参数。
class AdamW(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3,betas=(0.9,0.999),eps=1e-8,weight_decay=0):
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        defaults = {"lr": lr,"betas": betas,"eps": eps,"weight_decay": weight_decay}#左边是 key，右边是 value，字典形式，lr 表示 learning rate
        super().__init__(params, defaults)
    def step(self, closure: Optional[Callable] = None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr = group["lr"] # Get the learning rate.
            betas = group["betas"] # Get the beta coefficients for the moving averages.
            eps = group["eps"] # Get the epsilon value for numerical stability.
            weight_decay = group["weight_decay"] # Get the weight decay coefficient.
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p] # Get state associated with p.
                t = state.get("t"
                    , 0) # Get iteration number from the state, or 0.
                m = state.get("m", torch.zeros_like(p.data)) # Get first moment from the state, or initialize to zeros.
                v = state.get("v", torch.zeros_like(p.data)) # Get second moment from
                grad = p.grad.data # Get the gradient of loss with respect to p.
                lr_t = lr*(math.sqrt(1-betas[1]**(t+1))/(1-betas[0]**(t+1))) # Compute the learning rate for this step.
                p.data -= lr*weight_decay*p.data # Apply weight decay.
                m = betas[0]*m + (1-betas[0])*grad # Update the first moment.
                v = betas[1]*v + (1-betas[1])*grad**2 # Update the second moment.
                p.data-= lr_t*m/(torch.sqrt(v)+eps) # Update the parameter.
                state["t"] = t + 1 # Increment iteration number.
                state["m"] = m # Save the first moment to the state.
                state["v"] = v # Save the second moment to the state.
        return loss