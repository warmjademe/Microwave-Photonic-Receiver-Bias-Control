"""Jointly learn 16 risk differences with feature self-attention or a residual MLP."""
import numpy as np
import torch
from torch import nn
from control_data import centered,features,Local,Table

class ResidualMLP(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.input=nn.Linear(d,96)
        self.blocks=nn.ModuleList([nn.Sequential(nn.LayerNorm(96),nn.Linear(96,192),nn.SiLU(),nn.Linear(192,96)) for _ in range(3)])
        self.output=nn.Linear(96,16)
    def forward(self,x):
        z=self.input(x)
        for block in self.blocks:z=z+block(z)
        return self.output(z)

class FeatureAttention(nn.Module):
    def __init__(self,d):
        super().__init__()
        width=48
        self.w=nn.Parameter(torch.randn(d,width)*.15)
        self.b=nn.Parameter(torch.randn(d,width)*.1)
        self.cls=nn.Parameter(torch.randn(1,1,width)*.1)
        layer=nn.TransformerEncoderLayer(width,4,dim_feedforward=96,dropout=.05,
            activation='gelu',batch_first=True,norm_first=True)
        self.enc=nn.TransformerEncoder(layer,2,enable_nested_tensor=False)
        self.output=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,16))
    def forward(self,x):
        tokens=x[:,:,None]*self.w[None]+self.b[None]
        seq=torch.cat((self.cls.expand(len(x),-1,-1),tokens),dim=1)
        return self.output(self.enc(seq)[:,0])
class LearnedCurve:
    def __init__(self,x,y,arch,seed,full=False):
        torch.manual_seed(seed);torch.set_float32_matmul_precision('high')
        self.full=full;z=features(x,full)
        self.lo=z.mean(0);self.scale=np.maximum(z.std(0),.05)
        self.net=(FeatureAttention if arch=='transformer' else ResidualMLP)(z.shape[1]).cuda()
        opt=torch.optim.AdamW(self.net.parameters(),lr=.001 if arch=='mlp' else .0007,weight_decay=.001)
        X=self.preprocess(x)
        target=torch.as_tensor(centered(y),dtype=torch.float32,device='cuda')
        # Weight noisy high-amplitude windows less than raw squared error would.
        weight=(1+target.abs().mean(1,keepdim=True)).rsqrt()
        for epoch in range(90):
            if epoch in (60,80):
                for group in opt.param_groups:group['lr']*=.35
            for batch in torch.randperm(len(x),device='cuda').split(384):
                if len(batch)<2:continue
                raw=self.net(X[batch]);pred=raw-raw[:,11:12]
                error=pred-target[batch]
                curv=pred[:,2:]-2*pred[:,1:-1]+pred[:,:-2]
                loss=((error.square().mean(1,keepdim=True)+.02*curv.square().mean(1,keepdim=True))*weight[batch]).mean()
                opt.zero_grad(set_to_none=True);loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(),5);opt.step()
        self.net.eval()
    def preprocess(self,x):
        return torch.as_tensor((features(x,self.full)-self.lo)/self.scale,device='cuda',dtype=torch.float32)
    @torch.no_grad()
    def __call__(self,x):
        return centered(torch.cat([self.net(chunk) for chunk in self.preprocess(x).split(512)]).cpu().numpy())
def fit_a(name,x,y,seed):
    if name=='base':return Table(x,y,False)
    if name=='local':return Local(x,centered(y))
    return LearnedCurve(x,y,name,seed)
