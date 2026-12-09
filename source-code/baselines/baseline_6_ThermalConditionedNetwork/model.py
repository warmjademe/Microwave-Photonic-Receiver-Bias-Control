"""Nakai et al., Fig. 5. Both networks, activations, dropout and temperature-sweep epoch count."""
import numpy as np
import torch
from torch import nn
from common import RESULT

class Controller(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.temp=nn.Sequential(nn.Linear(1,128),nn.BatchNorm1d(128),nn.SiLU(),
                                nn.Linear(128,640),nn.BatchNorm1d(640),nn.Tanh())
        # The scalar observation channels replace the camera pixels.
        self.input_adapter=nn.Linear(n,640)
        layers=[]
        prev=640
        for i,w in enumerate([4096,4096,2048,1024,512,256,128]):
            layers += [nn.Linear(prev,w),nn.BatchNorm1d(w),nn.SiLU()]
            if i<4: layers.append(nn.Dropout(0.5))
            prev=w
        self.controller=nn.Sequential(*layers,nn.Linear(128,1),nn.Sigmoid())
    def forward(self,v):
        z=self.input_adapter(v[:,1:])+self.temp(v[:,:1])
        return self.controller(z).squeeze(1)

def fit(x,costs):
    torch.manual_seed(20261208)
    torch.set_float32_matmul_precision('high')
    lo=x.min(0); span=np.maximum(x.max(0)-lo,1e-12)
    def features(x):
        temp=(x[:,1:2]-20.)/30.
        z=np.delete((x-lo)/span,1,axis=1)
        return torch.as_tensor(np.column_stack([temp,z]),device='cuda',dtype=torch.float32)
    data=features(x)
    targets=torch.tensor(costs.argmin(1)/15.,device='cuda',dtype=torch.float32)
    network=Controller(data.shape[1]-1).cuda()
    # Fixed implementation settings for an unspecified optimizer/batch size.
    optimizer=torch.optim.Adam(network.parameters(),lr=.001,fused=True)
    for epoch in range(1,1501):
        for ix in torch.randperm(len(x),device='cuda').split(512):
            optimizer.zero_grad(set_to_none=True)
            loss=nn.functional.mse_loss(network(data[ix]),targets[ix])
            loss.backward()
            optimizer.step()
        if epoch==1 or epoch%100==0:
            print('Nakai epoch',epoch,'of 1500, last training loss',float(loss),flush=True)
    network.eval()
    model_dir=RESULT/'models';model_dir.mkdir(exist_ok=True,parents=True)
    torch.save(dict(weights=network.state_dict(),lo=lo,span=span),model_dir/'nakai.pt')
    @torch.no_grad()
    def predict(v): return np.rint(network(features(v)).cpu().numpy()*15).astype(int)+25
    return predict
