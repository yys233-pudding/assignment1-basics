import torch


def gradient_clipping(parameters, max_l2_norm):
    l2_norm = torch.sqrt(sum(torch.sum(p.grad ** 2) for p in parameters if p.grad is not None))
    if l2_norm > max_l2_norm:
        clip_coef = max_l2_norm / (l2_norm + 1e-6)
        for p in parameters:
            if p.grad is not None:
                p.grad.data.mul_(clip_coef)
    return l2_norm