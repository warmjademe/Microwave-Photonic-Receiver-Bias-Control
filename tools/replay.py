"""Recompute operating currents without reading test outcomes."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"source-code/our-method"))
import numpy as np
import pandas as pd
from controller import Controller
from protocol import ROOT, FIELDS, obs, blocks

def replay(split,names,model):
    data=obs(split)
    x=data[list(FIELDS)].to_numpy(float)
    out=pd.DataFrame(index=pd.Index(data.window_id))
    for name,physical,corrected in names:
        currents=np.empty(len(x),int)
        for indices in blocks(data):
            remaining=36*len(indices)
            for j,k in enumerate(indices):
                a=model.select(x[k], len(indices)-j-1,remaining,physical,corrected)
                assert 25<=a<=40
                currents[k]=a
                remaining-=a
            assert remaining==0
        out[name]=currents
    return out

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--models",type=Path,default=ROOT/"models")
    model=Controller(parser.parse_args().models)
    validation=replay("validation",[("mA",True,True)],model)
    ref=pd.read_csv(ROOT/"results/validation/anchor_validation_actions.csv.gz").set_index("window_id")
    np.testing.assert_array_equal(validation.mA,ref.loc[validation.index,"mA"])
    names=[("direct_basic",False,False),("direct_calibrated",False,True),("physical_basic",True,False),("final",True,True)]
    test=replay("test",names,model)
    for i in (1,2,3):
        ref=pd.read_csv(ROOT/f"results/test/decisions_{i}.csv.gz").set_index("window_id")
        np.testing.assert_array_equal(test,ref.loc[test.index,test.columns])
    print("Matched all 1,250 validation decisions and all four controllers on 1,250 test windows in each of three runs.")
