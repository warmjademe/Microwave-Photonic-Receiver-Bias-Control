"""Fixed wide-temperature design and duration-specific, paired receive-chain simulation on Kemei."""
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor,as_completed
import argparse,hashlib,inspect,json,sys
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE.parent/'bias_passband_ber5'))
from replenish import g,GEN,observe,fast
from envelope import digest
WORK=ROOT/'偏置控制实验结果/宽温无导频偏置_四时长'
DEST=ROOT/'dataset/bias_passband_200_wide16_50_v1'
SPLITS=('train','validation','test')
WIDTHS=(50,75,100,0)
H=(60,120,300,600)
ACTION=np.arange(25,41)
BITS=12*g.BITS
SEED=19452311
DEVICE={d:(s,w,off) for d,s,w,off in g.design()}
FREQ=tuple(range(3,17))
TAU_MEDIAN=120.69444985
def mids(h):return (h//6,h//2,5*h//6)
def temperature_grid(f):return np.arange(32,101,1 if f>=11 else 2,dtype=int) # twice Celsius
def power_grid(f):return np.arange(-190,-177,1 if f>=11 else 4,dtype=int) # twice dBm
def cohort(s,w):return sorted(d for d,(ss,ww,_) in DEVICE.items() if (ss,ww)==(s,w))
def condition(f,t2,p2,key):
    rng=np.random.default_rng([*key,0]);t=t2/2
    signs=[v for v in (-1,1) if 16<=t+v<=50];direction=rng.choice(signs)
    span=min(3,(50-t) if direction==1 else t-16)
    start=t+direction*rng.uniform(1,span)
    prev,cur=rng.integers(25,41,2)
    return (int(f),t,start,int(prev),int(cur),p2/2,0)
def grid(d):
    s,w,_=DEVICE[d];rank=cohort(s,w).index(d)
    for high in (False,True):
        fl=np.arange(11,17) if high else np.arange(3,11)
        tg=temperature_grid(int(fl[0]));pg=power_grid(int(fl[0]))
        for k,t in enumerate(tg):
            if k%2!=rank%2:continue
            # Each block of devices alternates temperature levels. Rotate RF and power across levels.
            j=rank//2
            f=int(fl[(j+3*(k//2)+(k//6)+WIDTHS.index(w))%len(fl)])
            rng=np.random.default_rng([SEED,17,d,k,int(high)])
            p=int(rng.choice(pg));i=int(high)*100+k
            yield i,f,int(t),p
def counts(chain,c,temp,seed,times):
    cubes=[]
    for sec in times:
        snap,jt,_=g.state_after(chain,c[1],temp,ACTION,sec)
        assert np.isfinite(jt).all()
        bank_errors=[]
        for b in range(g.BATCHES):
            bank=g.pilot.make_bank(chain.plant,[*seed,3,sec,b],10)
            y=snap.waveform(c[5],bank)
            assert np.isfinite(y).all()
            e=g.pilot.demo.errors(chain.plant.sc,y,bank[0][0])
            assert np.issubdtype(e.dtype,np.integer) and e.shape==(16,) and ((0<=e)&(e<=g.BITS)).all()
            bank_errors.append(e)
        cubes.append(bank_errors)
    return np.asarray(cubes,np.uint16)
def halves(raw,times,h):
    i=[times.index(t) for t in mids(h)]
    return raw[i].sum(axis=0,dtype=np.int64).reshape(2,2,16).sum(axis=1)
def stamp():
    return ':'.join(digest(p) for p in (Path(__file__),GEN/'generate.py',GEN/'production_kernel.py',HERE.parent/'bias_passband_ber5/replenish.py'))
def frozen(target,mark):
    if not target.exists():return False
    with np.load(target) as z:assert str(z['stamp'])==mark
    return True
def save(path,**values):
    tmp=path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,**values);tmp.replace(path)
def state_objects(d,f,cache):
    if (d,f) not in cache:
        _,w,off=DEVICE[d];spec,dev,_=g.config(d)
        cache[d,f]=(dev,g.Chain(dev,spec,f,w,np.full(64,off)))
    return cache[d,f]
def one(d):
    s,w,off=DEVICE[d];path=WORK/'grid'/s/f'{d}.npz'
    path.parent.mkdir(parents=True,exist_ok=True);mark=stamp()
    if frozen(path,mark):return d
    samples=list(grid(d));times=sorted({t for h in H for t in mids(h)})
    ids=[];obs=[];configs=[];full=[];cache={}
    for i,f,t,p in samples:
        seed=[SEED,1,d,i];c=condition(f,t,p,seed)
        dev,chain=state_objects(d,f,cache);x,temp=observe(chain,dev,c,seed)
        y=counts(chain,c,temp,seed,times)
        ids.append(i);obs.append(x);configs.append(c);full.append(y)
    save(path,stamp=mark,device=d,ids=ids,conditions=configs,obs=obs,counts=full,times=times)
    return d
def smoke():
    d=next(d for d,(s,w,_) in DEVICE.items() if s=='train' and w==50)
    dev,chain=state_objects(d,16,{})
    from replenish import outcomes
    for n,t in enumerate((16,27.5,50)):
        seed=[SEED,99,d,n];c=condition(16,int(2*t),-182,seed)
        x,temp=observe(chain,dev,c,seed)
        times=sorted({v for h in H for v in mids(h)})
        y=counts(chain,c,temp,seed,times)
        legacy=outcomes(chain,c,temp,seed)
        np.testing.assert_array_equal(legacy,y[[times.index(tt) for tt in g.TIMES]])
        for h in H:
            vv=halves(y,times,h);assert vv.shape==(2,16) and (vv.sum(0)<=BITS).all()
    print('Existing sampled times match at 16, 27.5 and 50 C, full 16-current counts.',flush=True)
def parallel(fn,items,workers):
    with ProcessPoolExecutor(workers) as ex:
        fut=[ex.submit(fn,item) for item in items]
        for i,job in enumerate(as_completed(fut),1):
            job.result()
            if i==1 or i%20==0 or i==len(fut):print(f'completed {i}/{len(fut)}',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=19);p.add_argument('--smoke',action='store_true');args=p.parse_args()
    WORK.mkdir(parents=True,exist_ok=True)
    if args.smoke:smoke()
    else:parallel(one,sorted(DEVICE),args.workers)

