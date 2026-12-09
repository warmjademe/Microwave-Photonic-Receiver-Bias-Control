"""Active-learning EDFA GP: min-max data, additive ARD RBF and isotropic Laplacian.
Initialize at one random sample and include maximum and minimum predictive variance up to 100.
Fit by Adam with 0.1 learning rate for 2000 epochs at each acquisition stage.
"""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from common import ACTIONS, RESULT

def kernel(d2,r,theta):
    inv=np.exp(-2*np.clip(theta[:-2],-40,40))
    rb=np.exp(2*np.clip(theta[-2],-40,30)-.5*(d2@inv))
    rad=r*np.exp(-np.clip(theta[-1],-40,40))
    lap=np.exp(-rad)
    return rb+lap,rb,lap,inv,rad

def distances(x,z):
    d2=np.square(x[:,None,:]-z[None,:,:])
    return d2,np.sqrt(d2.sum(-1))

def fit(x,costs):
    lo=x.min(0); span=np.maximum(x.max(0)-lo,1e-10); z=(x-lo)/span
    rng=np.random.default_rng(20261208)
    chosen=[int(rng.integers(len(x)))]; theta=np.zeros(x.shape[1]+2)
    while True:
        ix=np.array(chosen); data=z[ix]; y=costs[ix]
        ymin=y.min(axis=0); yrange=np.maximum(y.max(axis=0)-ymin,1e-8)
        y=(y-ymin)/yrange
        mean=y.mean(0); y=y-mean
        d2,r=distances(data,data)
        mom=np.zeros_like(theta);var=np.zeros_like(theta)
        eye=np.eye(len(ix))
        for step in range(1,2001):
            cov,rb,lap,inv,rad=kernel(d2,r,theta)
            chol=cho_factor(cov+1e-5*eye,lower=True,check_finite=False)
            alpha=cho_solve(chol,y,check_finite=False)
            sensitivity=.5*(cho_solve(chol,eye,check_finite=False)-alpha@alpha.T/y.shape[1])
            grad=np.r_[np.einsum('ij,ijk->k',sensitivity*rb,d2)*inv,
                       2*np.sum(sensitivity*rb),np.sum(sensitivity*lap*rad)]
            mom=.9*mom+.1*grad;var=.999*var+.001*grad**2
            theta-=.1*(mom/(1-.9**step))/(np.sqrt(var/(1-.999**step))+1e-8)
            theta=np.clip(theta,-25,15)
        cov=kernel(d2,r,theta)[0]
        chol=cho_factor(cov+1e-5*eye,lower=True)
        weights=cho_solve(chol,y)
        if len(ix)==100: break
        remaining=np.setdiff1d(np.arange(len(z)),ix,assume_unique=True)
        variance=[]
        for pool in np.array_split(remaining,max(1,len(remaining)//512)):
            cross=kernel(*distances(z[pool],data),theta)[0]
            variance.extend(np.maximum(0,np.exp(2*theta[-2])+1-
                    np.sum(cross*cho_solve(chol,cross.T).T,axis=1)))
        order=np.argsort(variance,kind='stable')
        additions=[int(remaining[order[-1]]),int(remaining[order[0]])]
        chosen.extend(additions[:min(2,100-len(chosen))])
        if len(chosen)%10==1:print('GPR selected',len(chosen),flush=True)
    target=RESULT/'models';target.mkdir(exist_ok=True,parents=True)
    np.savez(target/'optical_gpr.npz',selected=ix,x=data,theta=theta,weights=weights,
             mean=mean,ymin=ymin,range=yrange,lo=lo,span=span)
    def predict(v):
        cross=kernel(*distances((v-lo)/span,data),theta)[0]
        return ACTIONS[((cross@weights+mean)*yrange+ymin).argmin(1)]
    return predict
