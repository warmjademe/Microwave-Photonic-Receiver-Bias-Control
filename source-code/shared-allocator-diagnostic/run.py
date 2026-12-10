"""A fixed-allocator sensitivity analysis for baselines that estimate 16 BERs."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/"source-code/our-method"), str(ROOT/"source-code/baselines"), str(ROOT/"tools")]
from protocol import FIELDS, BITS, blocks, errors, obs, model_input
from joint_models import Candidate
from allocate_blocks import allocate_blocks
from baseline_7_OpticalGPR.model import kernel, distances
from lookup import fit_lookup

METHODS = {11:"baseline_11_MultivariableLUT", 5:"baseline_5_DMLSurrogate", 7:"baseline_7_OpticalGPR"}
RELEASE = ROOT/"results/validation_protocol"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def decide(out):
    import torch
    from cpu_protocol import direct
    torch.set_num_threads(1)
    tr, f = obs("train"), obs("test")
    x, r = f[list(FIELDS)].to_numpy(float), model_input(tr[list(FIELDS)])
    q = model_input(x)
    training = errors("train", tr.window_id).astype(float) / BITS
    from baseline_11_MultivariableLUT.model import fit as fit_direct_lut
    lut = fit_lookup(r,training,True,return_costs=True)
    lut_original = fit_direct_lut(r,training)
    weights = ROOT/"models/dml_cost_weights.npz"
    dml = direct(METHODS[5],5,return_costs=True,numeric_path=weights)
    dml_original = direct(METHODS[5],5,numeric_path=weights)
    with np.load(ROOT/"models/optical_gpr.npz") as g:
        c = kernel(*distances((q-g["lo"])/g["span"],g["x"]),g["theta"])[0]
        gp = (c@g["weights"] + g["mean"]) * g["range"] + g["ymin"]
    raw = {11:lut(q),5:np.stack([dml(row[None,:])[0] for row in q]),7:gp}
    for key, original in [(11,lut_original(q)),(5,np.array([dml_original(row[None,:])[0] for row in q]))]:
        np.testing.assert_array_equal(raw[key].argmin(1)+25,original)
    freeze = json.loads((RELEASE/"frozen.json").read_text())
    assert freeze["group"] == "bandwidth_by_duration"
    m=Candidate(ROOT/"models","anchor")
    seq=list(blocks(f))
    assert len(seq)==90
    order=np.concatenate(seq)
    offsets=np.cumsum([0]+[len(ix) for ix in seq])
    keys=2*(f.width_GHz.to_numpy(int)+1)+(f.horizon_s.to_numpy()>120)
    frame=pd.DataFrame({"window_id":f.window_id})
    curves={}
    for key, values in raw.items():
        assert values.shape==(len(f),16) and np.isfinite(values).all()
        curve=100.*(values.astype(float)-values[:,11:12].astype(float))
        assert np.all(curve[:,11]==0)
        curves[METHODS[key]]=curve
        frame[METHODS[key]+"_raw"]=values.argmin(1)+25
        chosen=np.zeros(len(f),int)
        for group in sorted(set(keys)):
            mask=keys==group
            spec=freeze["settings"][str(int(group))]
            a=allocate_blocks(x,curve,order,offsets,m.table*spec["continuation"],m.coef*spec["correction"])
            chosen[mask]=a[mask]
        for ix in seq:
            assert np.ptp(keys[ix])==0 and chosen[ix].sum()==36*len(ix)
        frame[METHODS[key]]=chosen
    frame.to_csv(out/"decisions.csv",index=False)
    np.savez_compressed(out/"curves.npz",ids=f.window_id.to_numpy(str),mA=np.arange(25,41),**curves)
    receipt=dict(decisions=sha(out/"decisions.csv"),curves=sha(out/"curves.npz"),
                 protocol=sha(RELEASE/"frozen.json"),dml=sha(weights),gpr=sha(ROOT/"models/optical_gpr.npz"),
                 formula="100 * (predicted BER at each current - predicted BER at 36 mA)",
                 blocks=len(seq),windows=len(f),train_windows=len(tr))
    (out/"decision_receipt.json").write_text(json.dumps(receipt,indent=2))


def score(out):
    receipt=json.loads((out/"decision_receipt.json").read_text())
    assert receipt["protocol"]==sha(RELEASE/"frozen.json") and receipt["decisions"]==sha(out/"decisions.csv")
    f=obs("test").set_index("window_id")
    actions=pd.read_csv(out/"decisions.csv").set_index("window_id").loc[f.index]
    original=pd.concat(pd.read_csv(p) for p in sorted((ROOT/"results/test/baselines").glob("*.csv.gz")))
    timing=pd.concat(pd.read_csv(p) for p in sorted((ROOT/"results/timing/run_1").glob("*.csv.gz")))
    clean=original.pivot(index="window_id",columns="method",values="raw_mA").loc[f.index]
    cpu=timing.pivot(index="window_id",columns="method",values="raw_mA").loc[f.index]
    trace={}
    for name in METHODS.values():
        a=actions[name+"_raw"]
        trace[name]=dict(cpu_requests_differ=int((a!=cpu[name]).sum()),scoring_requests_differ=int((a!=clean[name]).sum()),
                         scoring_max_delta_mA=int((a-clean[name]).abs().max()))
        assert (a==cpu[name]).all(), (name,trace[name])
    data=[]
    for file in sorted((ROOT/"results/rq5/counterfactual/windows").glob("*.npz")):
        with np.load(file) as z:
            ids=z["ids"]; idx=np.arange(len(ids))
            for name in METHODS.values():
                a=actions.loc[ids,name].to_numpy(int)
                for j in range(3):
                    data.append(pd.DataFrame(dict(window_id=ids,method=name+"_shared",repeat=j+1,mA=a,
                              errors=z["errors"][idx,j,a-25],sse=z["sse"][idx,j,a-25],bits=BITS,energy=24000)))
    paired=pd.concat(data,ignore_index=True)
    assert len(paired)==3*3*1250 and not paired.duplicated(["window_id","method","repeat"]).any()
    ref=pd.read_csv(RELEASE/"quality_window.csv.gz")
    subset=["BOLT",*METHODS.values(),"baseline_6_ThermalConditionedNetwork"]
    paired=pd.concat([paired,ref.loc[ref.method.isin(subset),paired.columns]],ignore_index=True)
    paired["device_id"]=paired.window_id.map(f.device_id)
    paired.to_csv(out/"paired.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    def metrics(g):
        e=int(g.errors.sum()); n=int(g.bits.sum()); v=float(g.sse.sum()/g.energy.sum())
        return dict(errors=e,bits=n,ber_pct=100*e/n,evm_pct=100*v**.5,snr_db=-10*np.log10(v))
    detail={m:dict(total=metrics(g),runs=[metrics(h) for _,h in g.groupby("repeat")]) for m,g in paired.groupby("method")}
    dev=paired.groupby(["device_id","method"]).errors.sum().unstack()
    w=f.groupby("device_id").width_GHz.first().loc[dev.index].to_numpy()
    rng=np.random.default_rng(1279813)
    draws=np.concatenate([rng.choice(np.flatnonzero(w==k),(10000,int((w==k).sum()))) for k in sorted(set(w))],axis=1)
    def contrast(base,alt):
        b=dev[base].to_numpy();e=dev[alt].to_numpy()
        return dict(relative_fewer_pct=100*(1-e.sum()/b.sum()), fewer_errors=int(b.sum()-e.sum()),
                    ci95=np.percentile(100*(1-e[draws].sum(1)/b[draws].sum(1)),[2.5,97.5]).tolist(),
                    devices_fewer=int((e<b).sum()))
    contrasts={m:dict(BOLT_against_shared=contrast(m+"_shared","BOLT"),
                      shared_against_original=contrast(m,m+"_shared")) for m in METHODS.values()}
    result=dict(metrics=detail,paired=contrasts,original_requests=trace)
    (out/"summary.json").write_text(json.dumps(result,indent=2))
    for m in METHODS.values():
        print(m,detail[m+"_shared"]["total"],contrasts[m],trace[m],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["decide","score"])
    parser.add_argument("--out",type=Path,default=ROOT/"work/shared_allocator")
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    {"decide":decide,"score":score}[args.stage](args.out)
