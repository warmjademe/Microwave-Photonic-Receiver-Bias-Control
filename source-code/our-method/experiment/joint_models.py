"""Fit error curves on train only; select regularization/combination on the designated joint set."""
import sys
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy.special import ndtri
from sklearn.ensemble import ExtraTreesRegressor,HistGradientBoostingRegressor as HGB
from numba import njit
from edge_train import ROOT, FIELDS, obs, errors, BITS
from edge_boost_terminal import pred
from edge_linear_terminal import allocate
from r4_native import Candidate,anchor_curve
from r4_allocation_setup import OUT as R4
from study import blocks
from replay_joint import OUT

ART=OUT/'models'
ART.mkdir(exist_ok=True)
REF=2185370

def public_features(x):
    f,t,slope,c,rx,p,scatter,w,h=x.T
    power=10*np.log10(1000*p)
    field=np.column_stack([x[:,:5], power, np.log(scatter),w, h, -np.expm1(-h/120),
        power-rx, 20*np.log10(f), (t-25)/np.maximum(0.5,w/50),
        power-rx-20*np.log10(c-12), -np.log(scatter),np.log(h)])
    return field

def train_labels(f):
    z=[np.load(path) for path in sorted((R4/'training_business').glob('*.npz'))]
    try:
        idx=pd.Index(np.concatenate([a['ids'] for a in z]))
        assert idx.is_unique and set(idx)==set(f.window_id)
        fresh=np.concatenate([a['counts'] for a in z])[idx.get_indexer(f.window_id)]
    finally:
        for a in z:a.close()
    return (errors('train',f.window_id).astype(float)+fresh.sum(axis=1))/3

def old_curves(x,m):
    b=np.stack([pred(row,m.grid,m.floor,*m.model) for row in x])
    a=np.stack([anchor_curve(row,m.grid,m.floor/m.amplifier,*m.anchor) for row in x])
    return .5*(a+b)

def fit_curves():
    tf=obs('train'); df=obs('test')
    tr=tf[list(FIELDS)].to_numpy(float); q=df[list(FIELDS)].to_numpy(float)
    y=train_labels(tf)*100/BITS
    p1=public_features(tr); p2=public_features(q)
    m=Candidate(ROOT,'anchor')
    old=old_curves(q,m)
    costs={'bolt':old}
    for regularization in [4,16,40]:
        model=ExtraTreesRegressor(n_estimators=150,min_samples_leaf=regularization,max_features=1.,n_jobs=5,random_state=192)
        model.fit(p1,y-y[:,11:12]);costs['extra'+str(regularization)]=model.predict(p2)
        joblib.dump(model,ART/f'extra{regularization}.joblib',compress=2)
    # Represent the current curve by smooth orthogonal coefficients, with one training row per window.
    axis=np.linspace(-1,1,16)
    V=np.polynomial.legendre.legvander(axis,6)
    targets=(y-y[:,11:12])@np.linalg.pinv(V).T
    for mode in ['all','gain']:
        predictors=[]
        for k in range(1,V.shape[1]):
            model=HGB(max_iter=175,max_leaf_nodes=24,min_samples_leaf=25,learning_rate=.07,early_stopping=False,
                      l2_regularization=2,random_state=88)
            if mode=='gain': weights=1/np.maximum(.25,np.ptp(y,axis=1))**.45
            else:weights=None
            model.fit(p1,targets[:,k],sample_weight=weights)
            predictors.append(model)
        coef=np.stack([p.predict(p2) for p in predictors],axis=1)
        curve=coef@V[:,1:].T
        costs[mode]=curve-curve[:,11:12]
        joblib.dump(predictors,ART/f'poly_{mode}.joblib',compress=2)
    np.savez_compressed(OUT/'curves.npz',ids=df.window_id.to_numpy(str),**costs)
    print('fit complete',list(costs),flush=True)

@njit(cache=True)
def actions_for(rows,curve,order,offsets,table,coef):
    choices=np.zeros(len(rows),np.int64)
    for g in range(len(offsets)-1):
        start,end=offsets[g:g+2]; rem=36*(end-start)
        for pos in range(start,end):
            i=order[pos]
            a=allocate(rows[i],curve[i],end-pos-1,rem,table,coef,False)
            rem-=a;choices[i]=a
        assert rem==0
    return choices

def ordered(f):
    groups=list(blocks(f))
    return np.concatenate(groups),np.cumsum([0]+list(map(len,groups)))

def screen():
    from replay_joint import full_cube
    f=obs('test');x=f[list(FIELDS)].to_numpy(float);bank=full_cube(f)
    model=Candidate(ROOT,'anchor'); T=model.table;coef=model.coef
    with np.load(OUT/'curves.npz') as data:
        np.testing.assert_array_equal(data['ids'],f.window_id)
        curves={k:data[k] for k in data.files if k!='ids'}
    order,offsets=ordered(f);ii=np.arange(len(f))
    report=[]
    for name,cost in curves.items():
        for mix in ([1] if name=='bolt' else [.35,.7,1.]):
            q=mix*cost+(1-mix)*curves['bolt']
            for scale in [.55,.8,1.,1.25,1.65]:
                for correction in [0.,.5,1.]:
                    a=actions_for(x,q,order,offsets,T*scale,coef*correction)
                    err=bank[ii,:,a-25].sum(0)
                    report.append(dict(curve=name,mix=mix,scale=scale,correction=correction,
                        e1=int(err[0]),e2=int(err[1]),e3=int(err[2]),total=int(err.sum()),gain=100*(1-err.sum()/REF)))
    table=pd.DataFrame(report).sort_values('total')
    old=table.query("curve=='bolt' and scale==1 and correction==1").iloc[0]
    assert old.total==2170997
    table.to_csv(OUT/'candidates.csv',index=False)
    print(table.head(5).to_string(index=False),flush=True)

if __name__=='__main__':
    if sys.argv[1]=='fit':fit_curves()
    elif sys.argv[1]=='screen':screen()
