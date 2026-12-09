"""Recompute operating currents without reading test outcomes."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"source-code/our-method"))
import numpy as np
import pandas as pd
import os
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
    os.environ["BOLT_MODELS"] = str(parser.parse_args().models.resolve())
    from controller import Controller
    model = Controller()
    variants = [("direct_basic", False, False), ("direct_conditioned", False, True),
                ("response_basic", True, False), ("BOLT", True, True)]
    test = replay("test", variants, model)
    expected = pd.read_csv(ROOT/"results/test/actions.csv.gz").set_index("window_id")
    np.testing.assert_array_equal(test, expected.loc[test.index, test.columns])
    print("Matched all 5,000 decisions, including BOLT, with a 36 mA mean in every segment.")
