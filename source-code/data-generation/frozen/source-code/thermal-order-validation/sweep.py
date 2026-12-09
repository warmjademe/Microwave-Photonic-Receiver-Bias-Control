from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import hashlib
import json
import os
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'data-generation/continuous_bias_v1'))
from model import Chain,SLOPE,pilot

FREQ=[6,12,16]
POWER=[-95,-91,-85]
OPTICS=['flat','40_center','50_center','60_center','50_mixed']
WIDTH=[0,40,50,60,50]
TEMP=[23,24,25,26,27]
PRE=[25,40]
SEC=[0,60,180,600]
MA=[25,28,32,36,40]
BITS=3980
IDS=range(3000,3048)

def config(dev):
    spec=pilot.demo.specification()
    device=pilot.demo.make_device(dev,202612081,spec)
    rng=np.random.default_rng(np.random.SeedSequence([202612081,dev,19]))
    offset=.04*rng.permutation(np.repeat([-1,1],32))+rng.uniform(-.01,.01,64)
    return spec,device,offset

def heat(t,tau,prev,sec,actions):
    initial=SLOPE*(prev-25)*(-np.expm1(-180/tau))
    return t+initial*np.exp(-sec/tau)+SLOPE*(np.asarray(actions)[:,None]-25)*(-np.expm1(-sec/tau))

def inputs(chain,dev,f,p,j):
    b,amp,light=pilot.make_bank(chain.plant,[dev,743,f,p+95,j],10)
    _,coeff,antenna,_=amp
    drive=(np.sqrt(.001*10**(p/10))*chain.plant.channel[None]*coeff[:,None,:]
           +np.sqrt(chain.plant.noise_power)*antenna)
    return b[0],drive,b[3],light

def score(chain,dev,f,banks,params):
    k,s,r=params
    out=[]
    for bits,drive,apd,light in banks:
        w=500*np.einsum('ark,frk->afk',k,drive,optimize=False)+s[:,None,None]*apd
        w+=np.einsum('ark,frk->afk',r,light,optimize=False)
        out.append(pilot.demo.errors(chain.plant.sc,w,bits))
    return out

def run(dev,directory):
    spec,device,offset=config(dev)
    raw=np.zeros((3,3,5,5,2,4,5,2),np.int16)
    target=np.zeros((5,3,20),np.int16)
    for fi,f in enumerate(FREQ):
        reference=Chain(device,spec,f,0,np.zeros(64))
        banks=[inputs(reference,dev,f,p,j) for p in POWER for j in range(2)]
        for opt,width in enumerate(WIDTH):
            chain=Chain(device,spec,f,width,offset if opt==4 else np.zeros(64))
            for ti,t in enumerate(TEMP):
                for hi,prev in enumerate(PRE):
                    for oi,sec in enumerate(SEC):
                        junc=heat(t,device['tau_laser_s'],prev,sec,MA)
                        params=chain.kernels(junc,t,MA)
                        counts=np.array(score(chain,dev,f,banks,params)).reshape(3,2,5)
                        raw[fi,:,opt,ti,hi,oi]=counts.transpose(0,2,1)
                        if (f,opt,prev,sec)==(16,2,40,600):
                            few=tuple(v[[0,2,4]] for v in params)
                            for repeat in range(20):
                                bank=inputs(chain,dev,f,-95,repeat+10)
                                target[ti,:,repeat]=score(chain,dev,f,[bank],few)[0]
    assert raw.max()<=BITS and target.max()<=BITS
    # With 25 mA before and after, plate and junction are constant. Paired inputs must give identical counts.
    flat=raw[:,:,:,:,0,:,0,:]
    assert np.all(flat==flat[:,:,:,:,:1,:])
    path=directory/f'd{dev}.npz'
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as fh:
        np.savez_compressed(fh,dev=dev,errors=raw,target=target)
    os.replace(tmp,path)
    return path.name,hashlib.sha256(path.read_bytes()).hexdigest()

if __name__=='__main__':
    if len(sys.argv)>1:
        print(run(int(sys.argv[1]),Path(sys.argv[2])))
    else:
        out=HERE/'records'
        out.mkdir(exist_ok=False)
        hashes={}
        with ProcessPoolExecutor(max_workers=16) as pool:
            for job in as_completed([pool.submit(run,dev,out) for dev in IDS]):
                path,h=job.result()
                hashes[path]=h
                print(len(hashes),path,flush=True)
        (out/'manifest.json').write_text(json.dumps(hashes,indent=2))
