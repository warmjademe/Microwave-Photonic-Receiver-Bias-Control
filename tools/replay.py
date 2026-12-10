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
    parser.add_argument("--output",type=Path,default=ROOT/"work/validation_protocol")
    parser.add_argument("--historical",action="store_true")
    args=parser.parse_args()
    if not args.historical:
        import subprocess
        subprocess.run([sys.executable,str(Path(__file__).with_name("validation_protocol.py")),
                        "decide","--output",str(args.output),"--models",str(args.models)],check=True)
        sys.exit(0)
    os.environ["BOLT_MODELS"] = str(args.models.resolve())
    from controller import Controller
    model = Controller(historical=True)
    variants = [("direct_basic", False, False), ("direct_conditioned", False, True),
                ("response_basic", True, False), ("BOLT", True, True)]
    test = replay("test", variants, model)
    expected = pd.read_csv(ROOT/"results/test/actions.csv.gz").set_index("window_id")
    np.testing.assert_array_equal(test, expected.loc[test.index, test.columns])
    print("Matched all 5,000 decisions, including BOLT, with a 36 mA mean in every segment.")
