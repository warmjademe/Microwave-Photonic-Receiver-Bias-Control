"""Describe the response of the frozen selector to locally substituted observations.
Run with reproduce.sh to use the released controller and model files.
"""
from concurrent.futures import ProcessPoolExecutor
import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import rankdata
from joint_models import ROOT as MODELS, pred, anchor_curve, allocate, public_features
from paths import WORK as HERE, TEST_RESULTS
from deployed_joint import BiasController
from protocol import FIELDS, obs, blocks
from threadpoolctl import threadpool_limits


GROUPS = {**{name:(i,) for i,name in enumerate(FIELDS[:7])},
          "waveform_pair":(5,6), "thermal_pair":(1,2)}
DRAWS=20
SEED=12102026
F=obs("test")
X=F[list(FIELDS)].to_numpy(float)
BLOCKS=list(blocks(F))
MASK=(X[:,7]==0)&(X[:,8]>120)
REG=2*(X[:,7].astype(int)+1)+(X[:,8]>120)
KEYS=[str(i) for i in REG]
PARAMS=json.loads((MODELS/"historical/joint_freeze.json").read_text())["settings"]["bandwidth_and_duration"]
MODEL=BiasController(PARAMS,MODELS/"extra16.joblib")
assert set(key for key,v in PARAMS.items() if v['curve']=='blend')=={'3'} and np.array_equal(MASK,REG==3)
ACTION=np.arange(25,41)

def make_curves(x):
    m=MODEL.bolt
    first=np.stack([pred(row,m.grid,m.floor,*m.model) for row in x])
    anchored=np.stack([anchor_curve(row,m.grid,m.floor/m.amplifier,*m.anchor) for row in x])
    q=0.5*(first+anchored)
    if MASK.any():
        q[MASK]=0.75*q[MASK]+0.25*MODEL.forest.predict(public_features(x[MASK]))
    return q

def choose(x,q, fixed=None):
    out=np.zeros(len(x),int)
    balances=np.zeros(len(x),int)
    next_count=np.zeros(len(x),int)
    for block in BLOCKS:
        remaining=len(block)*36
        for j,i in enumerate(block):
            left=len(block)-j-1
            balance=remaining if fixed is None else fixed[i]
            balances[i]=balance;next_count[i]=left
            table,coef=MODEL.budget[KEYS[i]]
            out[i]=allocate(x[i],q[i],left,balance,table,coef,False)
            remaining-=out[i]
        if fixed is None: assert remaining==0 and out[block].sum()==36*len(block)
    return out,balances,next_count

def neighbors(columns, scheme):
    # Neighbors agree on hardware passband and requested duration. They are selected
    # by the six (or five) remaining observable inputs, never by targets or decisions.
    factors=['device_id','horizon_s'] if scheme=='within_device' else ['width_GHz','horizon_s']
    pool=np.empty((len(F),5),int)
    for pos in F.groupby(factors).indices.values():
        left=[j for j in range(7) if j not in columns]
        # Empirical percentiles give each conditioning dimension the same scale.
        ranks=rankdata(X[pos][:,left],axis=0)/len(pos)
        dist=cdist(ranks,ranks,'sqeuclidean')
        # Exclude other holds of the same initial state as well as the window itself.
        ids=F.state_id.to_numpy()[pos]
        dist[ids[:,None]==ids[None,:]]=np.inf
        order=np.argsort(dist,axis=1,kind='stable')[:,:5]
        assert np.isfinite(np.take_along_axis(dist,order,axis=1)).all()
        pool[pos]=pos[order]
    return pool

def run_factor(task):
    scheme,name=task; cols=list(GROUPS[name]); pool=neighbors(cols,scheme)
    rows=[]; trajectories=[]
    for rep in range(DRAWS):
        rng=np.random.default_rng([SEED,rep,list(GROUPS).index(name), int(scheme=='within_device')])
        donor=pool[np.arange(len(F)),rng.integers(0,5,len(F))]
        trial=X.copy();trial[:,cols]=X[donor][:,cols]
        q=make_curves(trial)
        local=choose(trial,q,BALANCES)[0]
        selected=choose(trial,q)[0]
        trajectories.append(selected.astype(np.int8))
        rows.append(dict(scheme=scheme,feature=name,draw=rep,
                         different_input_pct=100*np.any(X[:,cols]!=trial[:,cols],axis=1).mean(),
                         curve_diff_pp=np.abs(q-Q).mean(),
                         same_budget_change_pct=100*(local!=BASE).mean(),
                         same_budget_mean_abs_mA=np.abs(local-BASE).mean(),
                         trajectory_change_pct=100*(selected!=BASE).mean(),
                         trajectory_mean_abs_mA=np.abs(selected-BASE).mean()))
    np.savez_compressed(HERE/'decisions'/f'{scheme}_{name}.npz', ids=F.window_id.to_numpy(str), currents=np.stack(trajectories))
    return rows

def main():
    global Q,BASE,BALANCES
    (HERE/'decisions').mkdir(exist_ok=True)
    Q=make_curves(X); BASE,BALANCES,left=choose(X,Q)
    source=TEST_RESULTS
    metadata=json.loads((source/'protocol.json').read_text())
    import deployed_joint
    for path in [Path(deployed_joint.__file__),MODELS/'extra16.joblib',MODELS/'historical/joint_freeze.json']:
        assert hashlib.sha256(path.read_bytes()).hexdigest()==metadata['files'][path.name]
    archived=pd.read_csv(source/'actions.csv.gz').set_index('window_id').loc[F.window_id,'BOLT'].to_numpy()
    np.testing.assert_array_equal(archived,BASE)
    native=np.array([MODEL.select(row,b,n) for row,b,n in zip(X,BALANCES,left)])
    np.testing.assert_array_equal(native,BASE)
    assert (np.abs(Q[:,11])<1.e-7).all()
    low=np.maximum(25,BALANCES-40*left); high=np.minimum(40,BALANCES-25*left)
    feasible=(low[:,None]<=ACTION)&(ACTION<=high[:,None])
    bestfeas=ACTION[np.argmin(np.where(feasible,Q,np.inf),axis=1)]
    indices=np.arange(len(F));cost_gap=Q[indices,BASE-25]-Q[indices,bestfeas-25]
    frame=F.copy()
    for name,vals in dict(selected_mA=BASE,balance=BALANCES,following=left,feasible_low=low,
                          feasible_high=high,curve_min_mA=25+np.argmin(Q,axis=1),
                          feasible_curve_min_mA=bestfeas, estimated_local_tradeoff_pp=cost_gap,
                          predicted_40_minus_32_pp=Q[:,15]-Q[:,7]).items():frame[name]=vals
    frame.to_csv(HERE/'windows.csv.gz',index=False)
    np.savez_compressed(HERE/'curves.npz',ids=F.window_id.to_numpy(str),relative_error_pp=Q)
    tasks=[(scheme,name) for scheme in ('within_device','within_passband') for name in GROUPS]
    fact=[]
    # Linux fork shares the frozen read-only model and the verified factual trajectory.
    import multiprocessing as mp
    with ProcessPoolExecutor(4,mp_context=mp.get_context('fork')) as executor:
        for work in executor.map(run_factor,tasks):
            fact+=work
            print('completed',work[0]['scheme'],work[0]['feature'],flush=True)
    pd.DataFrame(fact).to_csv(HERE/'sensitivity_draws.csv',index=False)
    print('Verified frozen choices and equal budget in every replay.',flush=True)

if __name__=='__main__':
    with threadpool_limits(1):
        main()
