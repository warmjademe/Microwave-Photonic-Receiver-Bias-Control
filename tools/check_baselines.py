"""Verify actual baseline selections and scalar measurement budgets against the frozen CPU logs."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"source-code/baselines"))
import cpu_protocol as cpu
import numpy as np
import pandas as pd
import torch
from baseline_7_OpticalGPR.model import distances,kernel

def fitted_policies(train):
    inp=cpu.model_input(train[list(cpu.FIELDS)])
    costs=cpu.errors("train",train.window_id)/cpu.BITS
    policies={}
    for n,name in enumerate(cpu.NUMBERED,1):
        if n in (8,9,10,13):continue
        module=cpu.importlib.import_module(name+".model")
        if n in (5,6):
            policies[name]=cpu.direct(name,n)
        elif n==7:
            with np.load(ROOT/"models/optical_gpr.npz") as z:
                data,theta,weights,mean,yrange,ymin,lo,span=[z[k] for k in ("x","theta","weights","mean","range","ymin","lo","span")]
            def gp(v):
                cross=kernel(*distances((v-lo)/span,data),theta)[0]
                return np.argmin((cross@weights+mean)*yrange+ymin,axis=1)+25
            policies[name]=gp
        else:
            policies[name]=module.predict if n==12 else module.fit(inp,costs)
    return policies

def main(all_windows):
    torch.set_num_threads(1)
    f=cpu.obs("test")
    design=pd.read_csv(cpu.DEST/"test/sampling_index.csv.gz",float_precision="round_trip").set_index("window_id")
    p=fitted_policies(cpu.obs("train"))
    settings=json.loads((ROOT/"results/validation/validation_calibration.json").read_text())
    calibration=json.loads((ROOT/"results/validation/feedback_reference.json").read_text())
    refs=pd.concat(pd.read_csv(f) for f in (ROOT/"results/timing/run_1").glob("*.csv.gz")).set_index(["window_id","method"])
    cache={}
    for group in cpu.blocks(f):
        rem=dict.fromkeys(cpu.NUMBERED,36*len(group))
        for j,k in enumerate(group):
            row=f.iloc[k]
            raw=row[list(cpu.FIELDS)].to_numpy(float)
            inst=cpu.instruments(row,design.loc[row.window_id],cache)
            for name in cpu.NUMBERED:
                a,r,_,_,n=cpu.bench(name,raw,None,inst,settings["means"],rem[name],len(group)-1-j,p,calibration["apc_reference"])
                expected=refs.loc[row.window_id,name]
                assert (a,r,n)==(expected.mA,expected.raw_mA,expected.reads),(row.window_id,name,a,r,n,expected)
                rem[name]-=a
            if not all_windows:
                print("Matched all 13 requests, executed currents and meter counts:",row.window_id)
                return
        assert set(rem.values())=={0}
    print("Matched all baseline requests and executed currents on 1,250 test windows.")

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--all",action="store_true")
    main(parser.parse_args().all)
