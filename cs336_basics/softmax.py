import torch
def softmax(v: torch.Tensor, d: int) -> torch.Tensor:
    exp=torch.exp(v-torch.max(v,dim=d,keepdim=True).values) 
        #torch.exp()计算矩阵里所有元素的指数，torch.max()返回最大值，keepdim=True保持维度不变
        #减去最大值这样所有的指数都小于1，避免溢出
    return exp/torch.sum(exp,dim=d,keepdim=True)
        #torch.sum()计算矩阵里所有元素的和，keepdim=True保持维度不变，沿着运算那一维补 1（广播）
        #不指定dim就是全部求和，指定dim就是沿着指定维度求和
        
    