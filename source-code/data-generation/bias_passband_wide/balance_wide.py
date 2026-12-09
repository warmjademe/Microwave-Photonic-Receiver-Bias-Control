"""Count feasible grid windows and generate the remaining pre-specified development/evaluation quotas."""
import argparse,json,math
from collections import Counter
import numpy as np
import pandas as pd
from simulate_wide import *
def read_grid():
    for d,(s,w,_) in DEVICE.items():
        file=WORK/'grid'/s/f'{d}.npz'
        with np.load(file) as z:
            assert str(z['stamp'])==stamp() and int(z['device'])==d
            t=z['times'].tolist()
            yield d,s,w,z['ids'],z['conditions'],z['obs'],z['counts'],t
def allocate():
    seen=Counter();possible=Counter()
    for d,s,w,ids,des,obs,cubes,times in read_grid():
        for c,raw in zip(des,cubes,strict=True):
            for h in H:
                k=(s,w,int(c[0]),h);possible[k]+=1
                e=halves(raw,times,h).sum(0)
                if np.min(e)*20<=BITS:seen[k]+=1
    rows=[];work=[]
    for h in H:
        cells=[(w,f) for w in WIDTHS for f in FREQ]
        minimum=np.array([max(math.ceil(seen['train',w,f,h]/8),seen['validation',w,f,h],seen['test',w,f,h]) for w,f in cells])
        # Minimum counts keep every grid window that qualified, even if they exceed a design weight.
        desired=np.array([(36 if f<=10 else 102)*{50:.5,75:.2,100:.2,0:.1}[w] for w,f in cells])
        assert np.isclose(sum(desired),900)
        room=max(900-int(minimum.sum()),0)
        gap=np.maximum(desired-minimum,0.)
        if room:
            alloc=room*gap/gap.sum();extra=np.floor(alloc).astype(int)
            for j in np.argsort(-(alloc-extra),kind='stable')[:room-int(extra.sum())]:extra[j]+=1
        else:extra=np.zeros_like(minimum)
        quota=minimum+extra
        for (w,f),n in zip(cells,quota,strict=True):
            for s in SPLITS:
                m=8 if s=='train' else 1;cnt=seen[s,w,f,h]
                missing=m*int(n)-cnt
                rows.append(dict(split=s,width=w,rf=f,h=h,grid_windows=possible[s,w,f,h],grid_pass=cnt,target=m*int(n),new_windows=missing))
                for lo in range(0,missing,32):
                    work.append((s,w,f,h,lo,min(missing-lo,32)))
    df=pd.DataFrame(rows);df.to_csv(WORK/'allocation.csv',index=False)
    p=WORK/'supplement_jobs.json';text=json.dumps(work)
    if p.exists():assert p.read_text()==text
    else:p.write_text(text)
    print(df.groupby('split')[['grid_windows','grid_pass','target','new_windows']].sum().to_string(),flush=True)
    return work
def proposal(s,w,f,h,slot,trial):
    # Use the same prospective distribution across all splits. Each initial condition and payload is fresh.
    stream=[SEED,2,SPLITS.index(s),w,f,h,slot,trial]
    rng=np.random.default_rng([*stream,42]);devices=cohort(s,w)
    # Regularly rotate devices; an unattainable device condition cannot restart the same seed.
    d=devices[(slot+trial+rng.integers(len(devices)))%len(devices)]
    offered=temperature_grid(f)
    if w and rng.random()<.6:
        offered=offered[(offered>=48)&(offered<=64)]
    t=int(rng.choice(offered));p=int(rng.choice(power_grid(f)));seed=[*stream,d]
    return d,condition(f,t,p,seed),seed
def refill(job):
    s,w,f,h,lo,n=job
    path=WORK/'supplement'/s/f'w{w}-f{f}-h{h}-n{lo}.npz';path.parent.mkdir(parents=True,exist_ok=True)
    mark=stamp()+':'+digest(Path(__file__))+':'+digest(WORK/'allocation.csv')
    if frozen(path,mark):return
    cache={};rows=[]
    for slot in range(lo,lo+n):
        for trial in range(300):
            d,c,seed=proposal(s,w,f,h,slot,trial)
            dev,chain=state_objects(d,f,cache)
            x,thermal=observe(chain,dev,c,seed)
            raw=counts(chain,c,thermal,seed,list(mids(h)))
            good=int(np.min(raw.sum((0,1),dtype=np.int64)))*20<=BITS
            rows.append((d,slot,trial,c,x,raw,good))
            if good:break
        else:raise RuntimeError(('300 independent attempts without a qualifying condition',job,slot))
    d,slots,trials,des,obs,cubes,yes=zip(*rows,strict=True)
    save(path,stamp=mark,job=np.array([w,f,h,lo,n]),devices=d,slot=slots,trial=trials,conditions=des,obs=obs,counts=cubes,accepted=yes)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=20);args=p.parse_args()
    jobs=allocate();parallel(refill,jobs,args.workers)

