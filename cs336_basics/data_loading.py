import numpy as np
import torch


def data_loading(x, batch_size, context_length, device):
    indices = np.random.randint(0, x.shape[0] - context_length, size=(batch_size,), dtype=np.int64)
    samples = np.expand_dims(indices, axis=1) + np.arange(context_length)
    #samples是采样的下标
    return torch.tensor(x[samples], dtype=torch.int64, device=device), torch.tensor(x[samples+1], dtype=torch.int64, device=device)