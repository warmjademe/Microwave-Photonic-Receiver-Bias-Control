"""Device-grouped folds, feature transforms and local estimates for bias control."""
import numpy as np
from scipy.spatial import cKDTree
def folds(x,ids,n,seed):
    out=np.full(len(x),-1)
    rng=np.random.default_rng(seed)
    for width in np.unique(x[:,7]):
        devices=rng.permutation(np.unique(ids[x[:,7]==width]))
        for i,sub in enumerate(np.array_split(devices,n)):
            out[np.isin(ids,sub)]=i
    assert (out>=0).all()
    return out
def centered(y):return y-y[:,11:12]
def features(x,full):
    rf,temp,trend,current,rss,power,scatter,width,hold=x.T
    v=[(rf-10)/6,(temp-28)/3,(current-32.5)/7.5,np.log(hold/120.)/np.log(5.)]
    v.extend([(width==w).astype(float) for w in (0,50,75,100)])
    if full:v.extend([trend,(rss+91)/3,(power+50)/18,scatter])
    return np.asarray(v).T.copy()
def table_keys(r,detailed):
    rf,temp,trend,current,rss,power,scatter,width,hold=r
    base=(rf,width,hold);t=int(np.floor(temp+.5))
    keys=[(),(rf,),base,(*base,t)]
    if detailed:
        keys.extend([(*base,t,int(np.floor(power/2))),(*base,t,int(np.floor(power/2)),int(np.floor(rss)),int(np.sign(trend)),int(current//3))])
    return keys
class Table:
    def __init__(self,x,y,detailed):
        self.stats={};self.detailed=detailed
        for r,c in zip(x,y):
            for k in table_keys(r,detailed):
                if k not in self.stats:self.stats[k]=[np.zeros(16),0]
                self.stats[k][0]+=c;self.stats[k][1]+=1
    def __call__(self,x):
        out=[]
        for r in x:
            curve=self.stats[()][0]/self.stats[()][1]
            for k in table_keys(r,self.detailed)[1:]:
                if k in self.stats:
                    total,n=self.stats[k];curve=(total+4*curve)/(n+4)
            out.append(curve)
        return centered(np.asarray(out))
class Local:
    """Local constant regression within device bandwidth and hold time; RF separation is continuous."""
    def __init__(self,x,y,full=False,neighbors=24):
        self.groups={};self.full=full;self.neighbors=neighbors
        for w,h in np.unique(x[:,[7,8]],axis=0):
            mask=(x[:,7]==w)&(x[:,8]==h);v=self.encode(x[mask])
            self.groups[w,h]=(cKDTree(v),y[mask])
    def encode(self,x):
        cols=[x[:,0]/1.1,(x[:,1]-28)/.65,(x[:,3]-36)/10]
        if self.full:
            cols += [x[:,2]/.16,(x[:,4]+91)/3,(x[:,5]+60)/4,x[:,6]/.09]
        return np.stack(cols,axis=1)
    def __call__(self,x):
        out=np.zeros((len(x),16))
        for (w,h),(tree,y) in self.groups.items():
            m=(x[:,7]==w)&(x[:,8]==h)
            if not m.any():continue
            d,i=tree.query(self.encode(x[m]),k=min(self.neighbors,len(y)))
            bandwidth=np.maximum(d[:,-1:]/2,.12)
            weights=np.exp(-.5*(d/bandwidth)**2)
            out[m]=np.einsum('nk,nka->na',weights,y[i])/weights.sum(1,keepdims=True)
        return centered(out)
