"""Regenerate one observed window and all 16 current outcomes from physics, seeds and design."""
from pathlib import Path
import argparse,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"source-code/our-method"))
import numpy as np
import pandas as pd
from protocol import ROOT,DEST,FIELDS,obs
from simulator import state_info,state_objects,observe,counts,mids,halves
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--split",choices=["train","validation","test"],default="train")
    parser.add_argument("--index",type=int,default=0)
    args=parser.parse_args()
    row=next(obs(args.split).iloc[[args.index]].itertuples(index=False))
    design=pd.read_csv(DEST/args.split/"sampling_index.csv.gz",float_precision="round_trip").set_index("window_id").loc[row.window_id]
    condition,seed=state_info(row,design)
    dev,chain=state_objects(int(row.device_id),int(row.rf_GHz),{})
    x,temp=observe(chain,dev,condition,seed)
    np.testing.assert_allclose(x,[getattr(row,key) for key in FIELDS[:7]],rtol=1e-10,atol=1e-12)
    times=list(mids(row.horizon_s))
    values=halves(counts(chain,condition,temp,seed,times),times,row.horizon_s)
    expected=pd.read_csv(DEST/args.split/"actions.csv.gz").query("window_id==@row.window_id").sort_values("candidate_mA")
    np.testing.assert_array_equal(values,expected[["err_half1","err_half2"]].to_numpy().T)
    print("Matched observations and both half-window error counts at all 16 currents:",row.window_id)
