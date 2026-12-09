"""Hernandez et al. Two stacked 128-wide LSTMs with linear readout and published Adam settings."""
import numpy as np
import torch
from torch import nn
from common import RESULT

class Surrogate(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.encoder=nn.Linear(n,128)
        self.lstm=nn.LSTM(128,128,num_layers=2,batch_first=True)
        self.readout=nn.Linear(128,1)
    def forward(self,x):
        y,_=self.lstm(self.encoder(x))
        return self.readout(y[:,-1]).squeeze(-1)

def fit(x,costs):
    torch.manual_seed(20261208)
    torch.set_float32_matmul_precision('high')
    mean=x.mean(0); std=np.maximum(x.std(0),1e-6)
    def features(v):
        now=(v-mean)/std
        previous=np.zeros_like(now);previous[:,1]=(v[:,1]-v[:,2]-mean[1])/std[1]
        # A mask distinguishes the single actual historical measurement from missing channels.
        present=np.zeros_like(previous);present[:,1]=1
        tokens=np.stack([np.c_[previous,present],np.c_[now,np.ones_like(now)]],axis=1)
        z=np.broadcast_to(tokens[:,None],(len(v),16,2,tokens.shape[-1]))
        a=np.broadcast_to(np.arange(16)[None,:,None,None]/15,(len(v),16,2,1)).copy()
        a[:,:,0,0]=0
        return torch.as_tensor(np.concatenate((z,a),axis=-1),device='cuda',dtype=torch.float32).flatten(0,1)
    data=features(x)
    y=torch.as_tensor(costs.reshape(-1),device='cuda',dtype=torch.float32)
    net=Surrogate(data.shape[-1]).cuda()
    optimizer=torch.optim.Adam(net.parameters(),lr=1e-4,betas=(.999,.99),fused=True)
    for epoch in range(1,61):
        for ix in torch.randperm(len(y),device='cuda').split(1024):
            optimizer.zero_grad(set_to_none=True)
            loss=nn.functional.mse_loss(net(data[ix]),y[ix]);loss.backward();optimizer.step()
        if epoch==1 or epoch%10==0: print('DML epoch',epoch,'of 60',float(loss),flush=True)
    net.eval()
    path=RESULT/'models';path.mkdir(exist_ok=True,parents=True)
    torch.save(dict(weights=net.state_dict(),mean=mean,std=std),path/'dml.pt')
    @torch.no_grad()
    def predict(v):return torch.cat([net(i) for i in features(v).split(2048)]).reshape(-1,16).argmin(1).cpu().numpy()+25
    return predict
