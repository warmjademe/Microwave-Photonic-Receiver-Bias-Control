"""Fixed choices, fresh traffic. Only the scorer reads the transmitted symbols."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace
import json, os, time
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from study import DEST, PREVIOUS_OUT, FIELDS, obs, blocks, sha, state_info, state_objects, mids, g
from replay import measure
from joint_models import ART, ROOT, OUT, Candidate, ordered, actions_for
from edge_terminal import Terminal, forest_curve
from deployed_joint import BiasController

TARGET = PREVIOUS_OUT / 'final_three_runs'
SEEDS = (318126901,318126902,318126903)
CONFIG = 'bandwidth_and_duration'
BITS = 47760
def write_protocol():
    files = [OUT/'joint_freeze.json', OUT/'final_actions.csv.gz', ART/'extra16.joblib',
             Path(__file__).with_name('deployed_joint.py'), Path(__file__).resolve()]
    files += sorted((PREVIOUS_OUT/'baselines_first/test').glob('*.csv.gz'))
    p = dict(namespaces=SEEDS, files={p.name:sha(p) for p in files}, holds='same 20 test devices and pre-action observations used to select BOLT settings; fresh payload and noise for scoring', baseline='13 frozen decisions', budget_mA=36)
    path=TARGET/'protocol.json'
    val=json.dumps(p,indent=2)
    if path.exists(): assert path.read_text()==val
    else:path.write_text(val)
def decisions(f):
    x=f[list(FIELDS)].to_numpy(float); order,off=ordered(f); params=json.loads((OUT/'joint_freeze.json').read_text())['settings'][CONFIG]
    old=Candidate(ROOT,'anchor'); forest=Terminal(ROOT/'extra.npz',ROOT/'table.npz')
    base=np.stack([forest_curve(row,*forest.trees) for row in x])
    with np.load(OUT/'curves.npz') as data:
        np.testing.assert_array_equal(data['ids'],f.window_id)
        q={'bolt':data['bolt'],'blend':.75*data['bolt']+.25*data['extra16']}
    group=(f.width_GHz.to_numpy(int)+1)*2+(f.horizon_s.to_numpy(int)>120)
    bs=pd.concat([pd.read_csv(p,usecols=['window_id','method','matched_mA']) for p in sorted((PREVIOUS_OUT/'baselines_first/test').glob('*.csv.gz'))])
    aset=bs.pivot(index='window_id',columns='method',values='matched_mA').loc[f.window_id].astype(int)
    assert aset.shape==(1250,13)
    for est in ('direct','response'):
        for alloc in ('basic','conditioned'):
            a=np.zeros(len(x),int)
            for key,v in params.items():
                mask=group==int(key)
                c=base if est=='direct' else q[v['curve']]
                scale=v['continuation'] if alloc=='conditioned' else 1.
                correction=v['correction'] if alloc=='conditioned' else 0.
                a[mask]=actions_for(x,c,order,off,old.table*scale,old.coef*correction)[mask]
            aset[est+'_'+alloc]=a
    aset.rename(columns={'response_conditioned':'BOLT'},inplace=True)
    np.testing.assert_array_equal(aset.BOLT,pd.read_csv(OUT/'final_actions.csv.gz').set_index('window_id').loc[f.window_id,CONFIG])
    cpu=os.sched_getaffinity(0)
    ctl=BiasController(params,ART/'extra16.joblib')
    times=np.empty((len(f),3),dtype=np.int64)
    try:
        os.sched_setaffinity(0,{min(cpu)})
        with threadpool_limits(1):
            for k in np.unique(group):ctl.select(x[np.flatnonzero(group==k)[0]],360,9)
            for rep in range(3):
                for b in blocks(f):
                    rem=len(b)*36
                    for pos,i in enumerate(b):
                        tic=time.perf_counter_ns(); ma=ctl.select(x[i],rem,len(b)-pos-1);times[i,rep]=time.perf_counter_ns()-tic
                        assert ma==aset.BOLT.iat[i];rem-=ma
                    assert rem==0
    finally:os.sched_setaffinity(0,cpu)
    for b in blocks(f): assert (aset.iloc[b].sum()==len(b)*36).all()
    assert (aset.min()>=25).all() and (aset.max()<=40).all()
    pd.DataFrame(times,index=aset.index,columns=['run1_ns','run2_ns','run3_ns']).to_csv(TARGET/'time.csv.gz')
    aset.to_csv(TARGET/'actions.csv.gz')
    return aset
def replay(task):
    d,rows=task;cache={}; files=TARGET/'windows';p=files/f'{d}.npz'
    if p.exists():return
    out_e=np.full((len(rows),3,16),-1,np.int32);out_s=np.full(out_e.shape,np.nan)
    ids=[]
    for i,(row,design,act) in enumerate(rows):
        ids.append(row.window_id);cond,seed=state_info(row,design);dev,chain=state_objects(d,int(row.rf_GHz),cache)
        tt,_=g.prepare(dev,cond[2],cond[1],cond[3],cond[4]); es=np.zeros((3,len(act)),int); ss=np.zeros(es.shape); total=np.zeros((3,2),int)
        for sec in mids(int(row.horizon_s)):
            snap,_,_=g.state_after(chain,cond[1],tt,act,sec)
            for j,ns in enumerate(SEEDS):
                for b in range(g.BATCHES):
                    bank=g.pilot.make_bank(chain.plant,[*seed,ns,sec,b],10)
                    bits=bank[0][0]; pairs=bits.reshape(len(bits),-1,2);inc=np.array([0,1,3,2])[2*pairs[:,:,0]+pairs[:,:,1]]
                    ref=g.R.QPSK_POINTS[np.column_stack([np.zeros(len(bits),int),inc.cumsum(1)])%4]
                    waves=snap.waveform(cond[5],bank)
                    for k,w in enumerate(waves):
                        ss1,e=measure(chain.plant.sc,w,bits,ref);es[j,k]+=e;ss[j,k]+=ss1
                    total[j]+=(bits.size,ref.size)
        assert (total[:,0]==BITS).all() and (total[:,1]==24000).all() and (es>=0).all() and (es<=BITS).all() and np.isfinite(ss).all()
        out_e[i][:,act-25]=es;out_s[i][:,act-25]=ss
    tmp=p.with_suffix('.tmp.npz');np.savez_compressed(tmp,ids=ids,errors=out_e,sse=out_s);tmp.replace(p)
def main():
    TARGET.mkdir(exist_ok=True);(TARGET/'windows').mkdir(exist_ok=True);write_protocol()
    f=obs('test');a=decisions(f); design=pd.read_csv(DEST/'test/sampling_index.csv.gz',float_precision='round_trip').set_index('window_id')
    tasks=[(d,[(SimpleNamespace(**r._asdict()),design.loc[r.window_id],np.unique(a.loc[r.window_id].to_numpy(int))) for r in sub.itertuples(index=False)]) for d,sub in f.groupby('device_id')]
    assert len(tasks)==20; print('Frozen decisions and timer verified. Replaying three paired payloads.',flush=True)
    with ProcessPoolExecutor(14) as pool:
        for i,w in enumerate(as_completed([pool.submit(replay,t) for t in tasks]),1):
            w.result();print('devices',i,'/ 20',flush=True)
    print('all shards complete',flush=True)
if __name__=='__main__':main()
