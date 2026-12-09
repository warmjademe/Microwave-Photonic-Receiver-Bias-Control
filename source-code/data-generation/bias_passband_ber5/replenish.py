"""Resimulate only missing receiver/frequency slots; an accepted input receives fresh, paired payloads."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import argparse,json,sys,os
import numpy as np
import pandas as pd
from envelope import ROOT,RAW,WORK,SPLITS,SEED,classify,label,digest
GEN=ROOT/'source-code/data-generation/bias_passband_dataset'
sys.path.insert(0,str(GEN.resolve()))
import generate_fast as fast
g=fast.generator
fast.edge.source_responses=fast.source_full
LOCK=WORK/'rules.json';CACHE=WORK/'再采样记录'
def observe(chain,d,condition,seed):
    rf,target,start,previous,current,dbm,_=condition
    temps,board=g.prepare(d,start,target,previous,current)
    sensor=d['sensors']['laser_plate']
    board=np.array(board)+sensor['bias_k']+np.random.default_rng([*seed,1]).normal(0,sensor['noise_sd_k'],2)
    last,now=sensor['lsb_k']*np.rint(board/sensor['lsb_k'])
    pre,_,_=g.state_after(chain,target,temps,np.array([current]),0)
    reads=[]
    for b in range(4):
        bank=g.pilot.make_bank(chain.plant,[*seed,2,b],5)
        _,coeff,ant,_=bank[0]
        ref=np.sqrt(.001*10**(dbm/10))*chain.plant.channel[0]*coeff+np.sqrt(chain.plant.noise_power)*ant[:,0,:]
        rss=10*np.log10(np.sum(abs(ref)**2,axis=-1).mean()/.001)
        wave=pre.waveform(dbm,bank)[0]
        reads.append(g.R.raw_observation(chain.plant.sc,wave,rss,rf,now,now-last,current))
    x=np.mean(reads,axis=0);assert np.isfinite(x).all()
    return x,temps
def outcomes(chain,condition,temps,seed):
    target,dbm=condition[1],condition[5]
    counts=np.zeros((len(g.TIMES),g.BATCHES,16),np.uint16)
    for s,sec in enumerate(g.TIMES):
        state,_,_=g.state_after(chain,target,temps,g.ACTIONS,sec)
        for b in range(g.BATCHES):
            bank=g.pilot.make_bank(chain.plant,[*seed,3,sec,b],10)
            wave=state.waveform(dbm,bank)
            assert np.isfinite(wave).all()
            err=g.pilot.demo.errors(chain.plant.sc,wave,bank[0][0])
            assert ((err>=0)&(err<=g.BITS)).all()
            counts[s,b]=err
    return counts
def proposal(dev,slot,rf,trial):
    seed=[SEED,dev,slot,trial]
    rng=np.random.default_rng([*seed,0])
    target=rng.uniform(24,32)
    start=target+rng.choice([-1,1])*rng.uniform(1,3)
    return (rf,target,start,int(rng.integers(25,41)),int(rng.integers(25,41)),rng.uniform(-95,-89),0),seed
def tasks():
    devs={d:(s,w,off) for d,s,w,off in g.design()}
    rule=json.loads(LOCK.read_text())
    for split in SPLITS:
        src=pd.read_csv(RAW/split/'observations.csv')
        status=label(src,rule);src['status']=status
        for d,sub in src.groupby('device_id'):
            s,w,off=devs[d];assert s==split and np.unique(sub.width_GHz).tolist()==[w]
            slots=[(int(k.split('-')[1]),int(f)) for k,f in sub.loc[~sub.status.isin(['routine','transition']),['state_id','rf_GHz']].itertuples(index=False,name=None)]
            if slots:yield int(d),s,w,off,slots
def run(task):
    d,s,w,off,slots=task
    out=CACHE/s/f'{d}.npz';out.parent.mkdir(exist_ok=True,parents=True)
    stamp='-'.join(digest(p) for p in (LOCK,Path(__file__),Path(__file__).with_name('envelope.py'),GEN/'generate.py',GEN/'production_kernel.py'))
    if out.exists():
        with np.load(out) as z:
            assert str(z['stamp'])==stamp and z['slots'].tolist()==[i for i,_ in slots]
        return d
    spec,device,_=g.config(d)
    rule=json.loads(LOCK.read_text());xs=[];design=[];cs=[];tries=[];discard=[];chain=None;last=None
    for slot,f in slots:
        if last!=f:
            chain=g.Chain(device,spec,f,w,np.full(64,off));last=f
        # One seed per attempt and separate exogenous streams for sensing and scoring.
        # Only pre-action observables can trigger another proposal.
        for attempt in range(500):
            c,seed=proposal(d,slot,f,attempt)
            x,temps=observe(chain,device,c,seed)
            status=classify(rule,f,w,x[1],x[4],x[6])
            if status in ('routine','transition'):
                cs.append(outcomes(chain,c,temps,seed))
                xs.append(x);design.append(c);tries.append(attempt);break
            discard.append((slot,attempt,f,x[1],x[4],x[6],{'temperature':1,'scatter':2,'temperature+scatter':3}[status]))
        else:raise RuntimeError(f'No admissible proposal for device {d}, RF {f}, slot {slot}.')
    tmp=out.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,stamp=stamp,slots=np.asarray(slots)[:,0],obs=xs,design=design,counts=cs,
        attempt=tries,rejections=np.asarray(discard,dtype=float).reshape(-1,7))
    tmp.replace(out)
    return d
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=14);args=ap.parse_args()
    work=list(tasks());print('devices',len(work),'new states',sum(len(j[-1]) for j in work),flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        jobs=[pool.submit(run,t) for t in work]
        for i,j in enumerate(as_completed(jobs),1):
            d=j.result()
            if i==1 or i%10==0 or i==len(jobs):print('completed',i,'/',len(jobs),d,flush=True)

