"""Laboratory control for network capacity and scalar versus per-current supervision."""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"source-code/our-method"))
from protocol import BITS,FIELDS,blocks,budget_step,errors,model_input,obs
SEED=20261208
EPOCHS=200
BATCH=512
MODES=("single_current","cost_curve")
RELEASE=ROOT/"results/validation_protocol"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


class CompactTemperature(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.temperature=nn.Sequential(nn.Linear(1,16),nn.SiLU(),nn.Linear(16,32))
        self.other=nn.Linear(8,32)
        self.readout=nn.Sequential(nn.Linear(32,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,width))

    def forward(self,x):
        return self.readout(self.temperature(x[:,:1])+self.other(x[:,1:]))


def features(raw,lo,span):
    x=model_input(raw)
    temp=(x[:,1:2]-20.)/30.
    other=np.delete((x-lo)/span,1,axis=1)
    return torch.from_numpy(np.column_stack((temp,other)).astype(np.float32))


def train(out):
    torch.set_num_threads(1)
    f=obs("train")
    raw=f[list(FIELDS)].to_numpy(float)
    x=model_input(raw)
    lo=x.min(0);span=np.maximum(x.max(0)-lo,1e-12)
    data=features(raw,lo,span)
    counts=errors("train",f.window_id)
    percent=100*(counts.astype(float)-counts[:,11:12])/BITS
    scale=float(np.sqrt(np.mean(percent**2)))
    np.savez(out/"normalization.npz",lo=lo,span=span,curve_scale=scale)
    manifest=dict(training_windows=len(f),weights={},epochs=EPOCHS,seed=SEED,batch=BATCH,optimizer="Adam",lr=.001,
                  ties=int(((counts==counts.min(1,keepdims=True)).sum(1)>1).sum()),
                  source=sha(Path(__file__).resolve()),normalization=sha(out/"normalization.npz"))
    for mode in MODES:
        torch.manual_seed(SEED)
        net=CompactTemperature(1 if mode=="single_current" else 16)
        y=counts.argmin(1)[:,None]/15. if mode=="single_current" else percent/scale
        target=torch.from_numpy(y.astype(np.float32))
        optim=torch.optim.Adam(net.parameters(),lr=.001)
        orders=torch.Generator().manual_seed(SEED)
        for epoch in range(EPOCHS):
            for ix in torch.randperm(len(data),generator=orders).split(BATCH):
                pred=net(data[ix])
                if mode=="single_current":
                    pred=torch.sigmoid(pred)
                loss=nn.functional.mse_loss(pred,target[ix])
                optim.zero_grad(set_to_none=True);loss.backward();optim.step()
        path=out/(mode+".npz")
        np.savez_compressed(path,**{k:v.detach().numpy() for k,v in net.state_dict().items()})
        manifest["weights"][mode]=dict(parameters=sum(p.numel() for p in net.parameters()),sha256=sha(path))
        print(mode,"parameters",manifest["weights"][mode]["parameters"],flush=True)
    (out/"training.json").write_text(json.dumps(manifest,indent=2))


def predictions(out,mode,meta):
    state=out/(mode+".npz")
    assert meta["weights"][mode]["sha256"]==sha(state)
    net=CompactTemperature(1 if mode=="single_current" else 16)
    with np.load(state) as z:
        net.load_state_dict({k:torch.from_numpy(z[k]) for k in z.files})
    net.eval()
    with np.load(out/"normalization.npz") as z:
        lo,span,scale=z["lo"],z["span"],float(z["curve_scale"])
    def request(row):
        outcome=net(features(row[None,:],lo,span))
        if mode=="single_current":
            return 25+int(np.rint(15*torch.sigmoid(outcome).item()))
        curve=outcome.numpy()[0]*scale
        return int(curve.argmin())+25
    return torch.inference_mode()(request)


def calibrate(out):
    torch.set_num_threads(1)
    meta=json.loads((out/"training.json").read_text())
    assert meta["source"]==sha(Path(__file__).resolve()) and meta["normalization"]==sha(out/"normalization.npz")
    v=obs("validation")
    x=v[list(FIELDS)].to_numpy(float)
    means={}
    for mode in MODES:
        fn=predictions(out,mode,meta)
        a=np.array([fn(row) for row in x])
        means[mode]={str(int(h)):float(a[idx].mean()) for h,idx in v.groupby("horizon_s").indices.items()}
    (out/"freeze.json").write_text(json.dumps(dict(means=means,train=sha(out/"training.json"),
        validation_devices=sorted(map(int,v.device_id.unique())),windows=len(v)),indent=2))


def decide(out):
    torch.set_num_threads(1)
    meta=json.loads((out/"training.json").read_text())
    conf=json.loads((out/"freeze.json").read_text())
    assert conf["train"]==sha(out/"training.json")
    f=obs("test")
    assert set(f.device_id).isdisjoint(conf["validation_devices"])
    x=f[list(FIELDS)].to_numpy(float); seq=list(blocks(f)); holds=f.horizon_s.to_numpy(int)
    table=pd.DataFrame({"window_id":f.window_id}); times=pd.DataFrame({"window_id":f.window_id})
    assert len(seq)==90
    cpu_set=os.sched_getaffinity(0);os.sched_setaffinity(0,{min(cpu_set)})
    try:
        for mode in MODES:
            fn=predictions(out,mode,meta)
            means={int(k):v for k,v in conf["means"][mode].items()}
            for row in x[:20]:
                fn(row)
            for rep in range(3):
                a=np.zeros(len(f),int); raw=a.copy(); ns=a.copy()
                for ix in seq:
                    rem=36*len(ix)
                    for pos,i in enumerate(ix):
                        row=x[i];n=len(ix)-pos;h=holds[i]
                        t=time.perf_counter_ns()
                        req=fn(row)
                        act=budget_step(req,means[h],rem,n)
                        ns[i]=time.perf_counter_ns()-t
                        a[i]=act;raw[i]=req;rem-=act
                    assert rem==0
                if rep==0:
                    table[mode]=a;table[mode+"_raw"]=raw
                else:
                    np.testing.assert_array_equal(table[mode],a)
                times[mode+str(rep+1)]=ns
    finally:
        os.sched_setaffinity(0,cpu_set)
    table.to_csv(out/"actions.csv",index=False)
    times.to_csv(out/"times.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    (out/"receipt.json").write_text(json.dumps(dict(actions=sha(out/"actions.csv"),freeze=sha(out/"freeze.json"),
                                                   times=sha(out/"times.csv.gz"),cpu=min(cpu_set)),indent=2))


def score(out):
    receipt=json.loads((out/"receipt.json").read_text())
    assert receipt["actions"]==sha(out/"actions.csv") and receipt["freeze"]==sha(out/"freeze.json")
    fields=["window_id","method","repeat","mA","errors","sse","bits","energy"]
    a=pd.read_csv(out/"actions.csv").set_index("window_id");parts=[]
    for path in sorted((ROOT/"results/rq5/counterfactual/windows").glob("*.npz")):
        with np.load(path) as z:
            ids=z["ids"];i=np.arange(len(ids))
            for mode in MODES:
                currents=a.loc[ids,mode].to_numpy()
                for j in range(3):
                    e=z["errors"][i,j,currents-25];s=z["sse"][i,j,currents-25]
                    parts.append(pd.DataFrame(dict(window_id=ids,method=mode,repeat=j+1,mA=currents,errors=e,
                                                  sse=s,bits=BITS,energy=24000)))
    base="baseline_6_ThermalConditionedNetwork"
    ref=pd.read_csv(RELEASE/"quality_window.csv.gz")
    raw=pd.concat([*parts,ref.loc[ref.method.isin([base,"BOLT"]),fields]],ignore_index=True)
    assert len(raw)==len(a)*3*4 and not raw.duplicated(["window_id","method","repeat"]).any()
    f=obs("test").set_index("window_id");raw["device_id"]=raw.window_id.map(f.device_id)
    raw.to_csv(out/"paired.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    def metrics(g):
        e=int(g.errors.sum());n=int(g.bits.sum());v=float(g.sse.sum()/g.energy.sum())
        return dict(errors=e,bits=n,ber_pct=100*e/n,evm_pct=100*v**.5,snr_db=-10*np.log10(v))
    result={m:dict(pooled=metrics(g),batches=[metrics(h) for _,h in g.groupby("repeat")])
            for m,g in raw.groupby("method")}
    dev=raw.groupby(["device_id","method"]).errors.sum().unstack();w=f.groupby("device_id").width_GHz.first().loc[dev.index].to_numpy()
    rng=np.random.default_rng(1279813)
    draws=np.concatenate([rng.choice(np.flatnonzero(w==k),(10000,int((w==k).sum()))) for k in sorted(set(w))],axis=1)
    pairs=[]
    for before,after in [(MODES[0],MODES[1]),(base,MODES[0]),(base,MODES[1]),(MODES[0],"BOLT"),(MODES[1],"BOLT")]:
        e=dev[after].to_numpy();b=dev[before].to_numpy()
        pairs.append(dict(before=before,after=after,relative_fewer_pct=100*(1-e.sum()/b.sum()),fewer_bits=int(b.sum()-e.sum()),
            ci95=np.percentile(100*(1-e[draws].sum(1)/b[draws].sum(1)),[2.5,97.5]).tolist(),devices_fewer=int((e<b).sum())))
    timefile=pd.read_csv(out/"times.csv.gz").set_index("window_id")
    timing={}
    for mode in MODES:
        z=timefile.filter(like=mode).to_numpy()/1.e6
        timing[mode]=dict(mean_ms=float(z.mean()),p50_ms=float(np.median(z)),p95_ms=float(np.percentile(z,95)),
                          run_means_ms=z.mean(0).tolist())
    (out/"summary.json").write_text(json.dumps(dict(methods=result,pairs=pairs,timing=timing),indent=2))
    print({m:v["pooled"] for m,v in result.items()},timing,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["train","calibrate","decide","score"])
    parser.add_argument("--out",type=Path,default=ROOT/"work/compact_temperature")
    args=parser.parse_args();args.out.mkdir(exist_ok=True,parents=True)
    {"train":train,"calibrate":calibrate,"decide":decide,"score":score}[args.stage](args.out)
