import torch


def cross_entropy(inputs,targets):
    max_value=torch.max(inputs,dim=-1,keepdim=True).values
    inputs=inputs-max_value #为了数值稳定性，减去最大值
    target_value=torch.gather(inputs,dim=-1,index=targets.unsqueeze(-1)).squeeze(-1)
    L=-torch.mean(target_value-torch.log(torch.sum(torch.exp(inputs),dim=-1)))
    return L