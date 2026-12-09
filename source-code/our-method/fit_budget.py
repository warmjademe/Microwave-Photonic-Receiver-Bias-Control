import numpy as np
import torch
from torch import nn
from protocol import BITS
DEVICE="cpu"
def expected_cost(curves, max_remaining):
    """Finite-horizon expected minimum, given the empirical training distribution."""
    action_count = curves.shape[1]
    delta = np.arange(action_count)
    prior = np.zeros(1)
    steps = [prior]
    for n in range(1, max_remaining + 1):
        remaining = np.arange((action_count - 1) * n + 1)
        next_budget = remaining[:, None] - delta
        feasible = (next_budget >= 0) & (next_budget < len(prior))
        continuation = np.where(feasible, prior[next_budget.clip(0, len(prior)-1)], np.inf)
        costs = np.zeros(len(remaining))
        # Cap the temporary training-curve tensor independently of dataset size.
        for start in range(0, len(curves), 128):
            value = curves[start:start+128, None, :] + continuation[None, :, :]
            costs += value.min(axis=2).sum(axis=0)
        prior = costs / len(curves)
        assert np.isfinite(prior).all()
        steps.append(prior)
    return steps


def tables(train,cost):
    centered=cost-cost.min(axis=1,keepdims=True)
    return {key:expected_cost(centered[ix],17) for key,ix in train.groupby(['width_GHz','horizon_s']).indices.items()}


def t(a,dt=torch.float32):return torch.as_tensor(a,dtype=dt,device=DEVICE)


def make_table(f,y):
    table=tables(f,y*100./BITS)
    all_tables=[]
    for n in range(18):
        all_tables.append(t(np.stack([table[w,h][n] for w in (0,50,75,100) for h in (60,120,300,600)])))
    return all_tables


def context(f,p):
    return np.column_stack([(f.rf_GHz-12)/4,(f.board_read_C-25)/6,(f.current_mA-34)/6,
        np.log(f.horizon_s/120),np.log(f.scatter/.18),(f.rss_ref_dBm+90),
        (10*np.log10(1000*f.combined_W)+17)/16,
        *(f.width_GHz==w for w in (0,50,75,100)),
        *[np.arcsinh(p[:,j]) for j in [0,5,10,15]],
        np.log1p(np.ptp(p,axis=1)),np.argmin(p,axis=1)/8-1]).clip(-8,8)


def bands(f):
    return np.array([int(np.where(np.array([0,50,75,100])==w)[0][0])*4+
                     int(np.where(np.array([60,120,300,600])==h)[0][0]) for w,h in zip(f.width_GHz,f.horizon_s)])


def episodes(f,rng):
    groups=[]
    for _,ids in f.groupby(['device_id','horizon_s']).indices.items():
        shuffled=rng.permutation(ids)
        groups.extend(shuffled[j:j+18] for j in range(0,len(ids),18))
    return groups


def terms(z,pressure,left,quadratic):
    # Rows are expanded only when a choice actually depends on the remaining budget.
    shape=(z.shape[0],pressure.shape[1],1)
    z=torch.clamp(z/2,-2.,2.).unsqueeze(1).expand(-1,shape[1],-1)
    u=pressure.expand(shape);l=torch.full_like(u,left/17.)
    xs=[torch.ones_like(u),z,u,l]
    if quadratic:
        xs.extend([u*z,l*z[:,:, [0,1,4,11,14,15]],u*u, l*u,
                   z[:,:,0:1]*z[:,:,4:5],z[:,:,0:1]*z[:,:,15:16],
                   z[:,:,1:2]*z[:,:,8:9],z[:,:,4:5]*z[:,:,15:16]])
    return torch.cat(xs,dim=-1)


class Regression(nn.Module):
    def __init__(self,quadratic):
        super().__init__();self.quadratic=quadratic
        n=terms(torch.zeros(1,17),torch.zeros(1,1,1),1,quadratic).shape[-1]
        self.coef=nn.Parameter(torch.zeros(n,3))
    def score(self,current,z,left,table,band):
        n=left+1;r=torch.arange(15*n+1);a=torch.arange(16);after=r[:,None]-a
        legal=(after>=0)&(after<=15*left);idx=after.clamp(0,15*left)
        v=table[left][band][:,idx];v=v-v[:,:,7:8]
        feats=terms(z,((r/n-11)/7)[None,:,None],left,self.quadratic)
        adj=(feats@self.coef).clamp(-1.5,1.5)
        q=current[:,None,:]+(1+.55*adj[:,:,0:1])*v+.16*adj[:,:,1:2]*(a-11)+.03*adj[:,:,2:3]*(a-11)**2
        return q.masked_fill(~legal[None],1.e5),idx,adj


def fit(f,p,y,table,quad):
    rng=np.random.default_rng(38412);m=Regression(quad)
    opt=torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=.08)
    tt=lambda a:torch.tensor(a,dtype=torch.float32)
    cur=tt(p);ctx=tt(context(f,p));band=torch.tensor(bands(f),dtype=torch.long)
    cost=tt(100.*(y-y.min(1,keepdims=True))/BITS)
    for epoch in range(22):
        groups=episodes(f,rng);rng.shuffle(groups)
        for k in range(0,len(groups),48):
            batch=groups[k:k+48];n=max(map(len,batch));size=len(batch)
            ids=np.zeros((n,size),int);length=np.array([len(g) for g in batch])
            for j,g in enumerate(batch):ids[:len(g),j]=g[::-1]
            value=torch.zeros((size,1));objective=torch.zeros(size);reg=0.
            for left in range(n):
                idx=ids[left];score,ix,adj=m.score(cur[idx],ctx[idx],left,table,band[idx])
                prob=torch.softmax(-score/(.16 if epoch<10 else .085),-1)
                value=(prob*(cost[idx,None,:]+value[:,ix])).sum(-1)
                objective+=torch.where(torch.from_numpy(length==left+1),value[:,11*(left+1)],0.)
                reg+=adj.square().mean()
            loss=(objective/torch.from_numpy(length)).mean()+.028*reg/n+.006*m.coef.square().sum()
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
    return m
