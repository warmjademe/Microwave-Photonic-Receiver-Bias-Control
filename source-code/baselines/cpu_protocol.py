"""Fit direct policies and evaluate online search through the published scalar meter interface."""
import sys,time,hashlib,cloudpickle,torch,importlib
import numpy as np
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/"source-code/our-method"),str(ROOT/"tools")]
from protocol import *
from simulator import state_info, state_objects, g
from online_measurements import PowerMeter
from catalog import NUMBERED
from common import RESULT as BASE
from baseline_5_DMLSurrogate.model import Surrogate
from baseline_6_ThermalConditionedNetwork.model import Controller as ThermalNet
from baseline_8_OpticalPowerAPC.model import select as optical_apc
from baseline_9_SweepNelderMead.model import select as simplex
from baseline_10_DONE.model import select as done
from baseline_13_PhotonicBayesOpt.model import select as bayes
from time import perf_counter_ns
class Meter:
    def __init__(self,fn):
        self.fn=fn
        self.count=0
        self.elapsed=0
    def __call__(self,ma):
        t=perf_counter_ns()
        result=self.fn(ma)
        self.elapsed+=perf_counter_ns()-t
        self.count+=1
        return result


def instruments(row,design,cache):
    dev=int(row.device_id)
    c,_=state_info(row,design)
    obj,chain=state_objects(dev,int(c[0]),cache)
    temps,_=g.prepare(obj,c[2],c[1],c[3],c[4])
    snap=g.state_after(chain,c[1],temps,ACTION,0)[0]
    if (dev,-int(c[0])) not in cache:
        spec,d,_=g.config(dev)
        cache[dev,-int(c[0])]=g.Chain(d,spec,int(c[0]),0,np.zeros(64))
    flat=cache[dev,-int(c[0])]
    mono=g.state_after(flat,c[1],temps,ACTION,0)[0].incident_W
    seed=int.from_bytes(hashlib.sha256(row.state_id.encode()).digest()[:8],'little')
    pm=PowerMeter(chain.plant,snap,c[5],np.random.default_rng([80917,seed]))
    return mono,pm,seed


def direct(name,n,*,return_costs=False,numeric_path=None):
    if return_costs and n!=5:
        raise ValueError("Only the DML surrogate exposes a per-current error prediction here.")
    if n not in (5,6):
        with (BASE/'models'/(name+'.pkl')).open('rb') as f: return cloudpickle.load(f)
    # The published closures hard-code CUDA. Use exactly the frozen layer weights,
    # feature encoding and rounding, changing tensor placement to CPU.
    numeric=Path(numeric_path) if numeric_path is not None else ROOT/'work/baseline-neural-weights.npz'
    if numeric.exists():
        tag='dml' if n==5 else 'nakai'
        with np.load(numeric,allow_pickle=False) as bank:
            spec={k.split('__',1)[1]:bank[k] for k in bank if k.startswith(tag+'__') and '__w__' not in k}
            spec['weights']={k.split('__w__',1)[1]:torch.from_numpy(bank[k]) for k in bank if k.startswith(tag+'__w__')}
    else:
        spec=torch.load(BASE/'models'/('dml.pt' if n==5 else 'nakai.pt'),map_location='cpu',weights_only=False)
    if n==5:
        mean,std=spec['mean'],spec['std'];net=Surrogate(spec['weights']['encoder.weight'].shape[1])
        def infer(v):
            now=(v-mean)/std;prev=np.zeros_like(now);prev[:,1]=(v[:,1]-v[:,2]-mean[1])/std[1]
            present=np.zeros_like(prev);present[:,1]=1
            tokens=np.stack([np.c_[prev,present],np.c_[now,np.ones_like(now)]],axis=1)
            z=np.broadcast_to(tokens[:,None],(len(v),16,2,tokens.shape[-1]))
            a=np.broadcast_to(np.arange(16)[None,:,None,None]/15.,(len(v),16,2,1)).copy();a[:,:,0,0]=0
            x=torch.as_tensor(np.concatenate((z,a),axis=-1),dtype=torch.float32).flatten(0,1)
            costs=net(x).reshape(-1,16)
            return costs.numpy() if return_costs else costs.argmin(1).numpy()+25
    else:
        lo,span=spec['lo'],spec['span'];net=ThermalNet(spec['weights']['input_adapter.weight'].shape[1])
        def infer(v):
            z=np.delete((v-lo)/span,1,axis=1)
            x=torch.as_tensor(np.column_stack([(v[:,1:2]-20.)/30.,z]),dtype=torch.float32)
            return np.rint(net(x).numpy()*15).astype(int)+25
    net.load_state_dict(spec['weights']);net.eval()
    return torch.inference_mode()(infer)


def bench(k,raw,frame,inst,means,rem,left,policies,ref):
    meter=None; n=(NUMBERED.index(k)+1 if k in NUMBERED else 0)
    if n in (8,9,10,13):
        mono,pm,seed=inst
        if n!=8: read,_=pm.meter()
        if n==8: fn=lambda a:float(mono[a-25])
        elif n==13: fn=lambda a:10**(-read(a)/10)
        else: fn=read
        meter=Meter(fn)
    start=time.perf_counter_ns()
    if n:
        if n==8: a=optical_apc(int(raw[3]),meter,*ref)
        elif n==9:a=simplex(int(raw[3]),meter)
        elif n==10:a=done(int(raw[3]),meter,np.random.default_rng([80918,inst[2]]))
        elif n==13:a=bayes(meter)[0]
        else:a=int(policies[k](model_input(raw[None,:]))[0])
        raw_current=int(a)
        a=budget_step(a,means[k][str(int(raw[8]))],rem,left+1)
    else:
        a=policies[k].select(frame if k=='published_hybrid' else raw,left,rem)
        raw_current=int(a)
    elapsed=time.perf_counter_ns()-start
    return int(a),raw_current,elapsed,meter.elapsed if meter else 0,meter.count if meter else 0


def save(name,obj):
    path=BASE/'models'/(name+'.pkl')
    tmp=path.with_suffix('.part')
    with tmp.open('wb') as f:cloudpickle.dump(obj,f)
    tmp.replace(path)



def fit(number):
    name=NUMBERED[number-1]
    if number in (8,9,10,13):
        raise ValueError("Feedback methods have no supervised fit.")
    data=obs("train")
    x=model_input(data[list(FIELDS)])
    y=errors("train",data.window_id)
    (BASE/"models").mkdir(parents=True,exist_ok=True)
    module=importlib.import_module(name+".model")
    save(name,module.predict if number==12 else module.fit(x,y/BITS))
if __name__=="__main__":
    fit(int(sys.argv[1]))
