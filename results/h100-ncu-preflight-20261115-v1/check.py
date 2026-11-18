import torch
x=torch.ones((64,64),device='cuda',dtype=torch.bfloat16)
y=x@x
torch.cuda.synchronize()
assert y[0,0].item()==64
print('BF16 GPU result:',y[0,0].item())
