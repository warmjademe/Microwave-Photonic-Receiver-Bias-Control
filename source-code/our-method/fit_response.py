import numpy as np
from scipy.special import ndtr
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
from numba import njit
from kernels import design
from protocol import BITS

@njit(cache=True)
def batch(rows,grid,floor):
    m=np.empty((len(rows),16,29),np.float32);p=np.empty((len(rows),16))
    for i,row in enumerate(rows):m[i],p[i]=design(row,grid,floor)
    return m,p


def train(z,y,prior,mode,leaves):
    true=y*(100./BITS)
    if mode==0:target=np.log1p(4*true)
    elif mode==1:target=np.log1p(4*true)-np.log1p(400*prior)
    else:target=true-true[:,11:12]
    model=HistGradientBoostingRegressor(max_iter=240,max_leaf_nodes=leaves,min_samples_leaf=55,learning_rate=.09,
          l2_regularization=2.5,early_stopping=False,random_state=23365).fit(z.reshape(-1,z.shape[-1]),target.ravel())
    roots=[];child=[];feat=[];th=[];values=[];off=0
    for group in model._predictors:
        n=group[0].nodes;roots.append(off)
        child.append(np.column_stack((n['left'],n['right'])).astype(np.int32)+off);off+=len(n)
        feat.append(np.where(n['is_leaf'],-1,n['feature_idx']).astype(np.int32));th.append(n['num_threshold']);values.append(n['value'])
    assets=dict(roots=np.array(roots),children=np.concatenate(child),split=np.concatenate(feat),threshold=np.concatenate(th),
        values=np.concatenate(values),base=float(model._baseline_prediction.ravel()[0]),mode=mode)
    return model,assets


def anchor_model(f,raw,start,query):
    prior=start[:,22]
    oof=np.empty((len(f),2));future=[]
    for k in (0,1):
        y=raw[:,k]-prior
        def learn(ix):
            return HGB(max_iter=160,max_leaf_nodes=15,learning_rate=.07,min_samples_leaf=30,
                       l2_regularization=1.4,early_stopping=False,random_state=4205).fit(start[ix],y[ix])
        for tr,te in GroupKFold(4).split(f,groups=f.device_id):oof[te,k]=learn(tr).predict(start[te])+prior[te]
        m=learn(np.arange(len(f)));future.append(m)
    out=np.stack([m.predict(query)+query[:,22] for m in future],-1)
    return oof,out,future


def augment(z,start,anchor):
    rel=z[:,:,22]-start[:,22,None]
    shift=rel+anchor[:,0:1];effect=rel+anchor[:,1:2]
    sl=z[:,:,24]*.5
    def fer(t):
        return ndtr(-np.sqrt(np.exp(t.clip(-15,10))))
    prior=(fer(effect-sl)+fer(effect)+fer(effect+sl))/3.
    features=np.stack((shift,effect,rel,shift-sl,shift+sl,np.log1p(400*prior)),axis=-1)
    return np.concatenate((z,features),-1),prior


def hist_arrays(model):
    root=[];child=[];split=[];th=[];value=[];offset=0
    for stage in model._predictors:
        n=stage[0].nodes;root.append(offset)
        child.append(np.column_stack([n['left'],n['right']]).astype(np.int32)+offset)
        split.append(np.where(n['is_leaf'],-1,n['feature_idx']).astype(np.int32))
        th.append(n['num_threshold']);value.append(n['value']);offset+=len(n)
    return (np.array(root),np.concatenate(child),np.concatenate(split),np.concatenate(th),np.concatenate(value),float(model._baseline_prediction.ravel()[0]))


def curve_target(f,z,p,y,mode,teacher=None):
    target=100*y/BITS
    if teacher is not None:
        mix={'mixed':.5,'teacher':.9}[mode]
        target=(1-mix)*target+mix*teacher
    model=HGB(max_iter=240,max_leaf_nodes=31,min_samples_leaf=55,learning_rate=.09,
              l2_regularization=2.5,early_stopping=False,random_state=23365)
    # Charge extra attention to lawful actions near the best cost at multiple current prices.
    weights=None
    if mode=='decision':
        prices=np.array([-.08,0,.04,.15,.5])
        a=np.arange(16)-11
        q=target[:,:,None]+a[None,:,None]*prices
        weights=.5+np.exp(-(q-q.min(1,keepdims=True))/.6).mean(-1)
        weights=(weights/weights.mean()).ravel()
    label=np.log1p(4*target)-np.log1p(400*p)
    model.fit(z.reshape(-1,z.shape[-1]),label.ravel(),sample_weight=weights)
    return model
