"""Verify the motivation figure, eligibility example and temperature-driven reversals."""
from pathlib import Path
import sys,re,argparse
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]

def main(paper):
    two=ROOT/"data/two_holds"
    observations=pd.concat(pd.read_csv(p) for p in two.glob("*/observations.csv")).set_index("state_id")
    actions=pd.concat(pd.read_csv(p) for p in two.glob("*/actions.csv.gz"))
    assert len(actions)==224000 and (actions.errors==actions.err_half1+actions.err_half2).all()
    assert np.allclose(actions.ber,actions.errors/47760,rtol=1e-10,atol=1e-14)
    candidates=actions.query("horizon_s==120 and candidate_mA==40 and errors==7563")
    actions=actions.set_index(["state_id","horizon_s","candidate_mA"]).sort_index()
    state=next(s for s in candidates.state_id if actions.loc[(s,600,40),"errors"]==8508 and actions.loc[(s,600,35),"errors"]==7981)
    one=observations.loc[state]
    assert (one.rf_GHz,one.width_GHz,one.current_mA)==(16,50,36)
    np.testing.assert_allclose([one.board_read_C,one.board_change_60s_K],[27.977,.016],atol=.00051)
    assert np.allclose([one.rss_ref_dBm,one.combined_W*1e6,one.scatter],[-91.42,4.19,.307],atol=[.005,.005,.0005],rtol=0)
    if paper:
        tex=Path(paper).read_text()
        fig=next(block for block in tex.split(r"\begin{figure}") if r"\label{fig:bias}" in block.split(r"\end{figure}",1)[0])
        plotted=fig.split(r"\end{figure}",1)[0]
        if "xbar" in plotted:
            coordinates=re.findall(r"coordinates\s*\{([^}]+)\};",plotted)
            points=[(float(y),int(x)) for grid in coordinates for x,y in re.findall(r"\((-?\d+),([\d.]+)\)",grid)]
            expected=[]
            for y,hold,current in [(0,600,35),(1,600,40),(2.5,120,35),(3.5,120,40)]:
                error=actions.loc[(state,hold),"errors"]
                expected.append((y,error.loc[current]-error.loc[36]))
            assert sorted(points)==expected
        else:
            curve_data=re.findall(r"\\addplot\[.*?\] coordinates \{([^\n]+?)\};",plotted)
            assert len(curve_data)==2
            for duration,line in zip((120,600),curve_data):
                xy=np.array(re.findall(r"\((\d+),([\d.]+)\)",line),float)
                ref=actions.loc[(state,duration)]
                np.testing.assert_array_equal(xy[:,0],ref.index)
                np.testing.assert_allclose(xy[:,1],100*ref.errors/47760,rtol=0,atol=.00000051)
    train=pd.read_csv(two/"train/observations.csv")
    by={}
    for (dev,width),device in train.groupby(["device_id","width_GHz"]):
        for rf in (14,15,16):
            # The first two scenarios for each high carrier are 25 and 29 C, with matched prior current.
            cold,hot=device[device.rf_GHz==rf].sort_values("state_id").state_id.iloc[:2]
            for hold in (120,600):
                def direction(key):
                    a=actions.loc[(key,hold)]
                    delta=a.loc[40,["err_half1","err_half2"]]-a.loc[32,["err_half1","err_half2"]]
                    return 32 if delta.min()>0 and delta.sum()>=47.76 else 40 if delta.max()<0 and -delta.sum()>=47.76 else 0
                key=(width!=0,hold)
                by.setdefault(key,[]).append(direction(cold)==40 and direction(hot)==32)
    assert [(len(by[k]),sum(by[k])) for k in [(True,600),(False,600),(True,120)]]==[(432,207),(48,0),(432,0)]
    found=[]
    for path in (ROOT/"data/fixed_grid/train").glob("*.npz"):
        with np.load(path) as z:
            for i,(_,c) in enumerate(zip(z["ids"],z["conditions"])):
                if (c[0],c[1],c[4],c[5])!=(12,29,36,-92.5):continue
                def outcome(h):
                    times=z["times"].tolist()
                    return z["counts"][i,[times.index(j) for j in (h//6,h//2,5*h//6)]].sum((0,1))
                short,long=outcome(60),outcome(120)
                if (short.min(),long[0],long[-1])==(4128,4864,1489):
                    np.testing.assert_array_equal(np.flatnonzero(long<=2388)+25,np.arange(33,41))
                    found.append((path.stem,int(z["ids"][i])))
    assert len(found)==1
    print("Verified the motivating example, two-hold reversal counts, and the 60/120 s eligibility example.",state,found)
if __name__=="__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("--paper")
    main(arg.parse_args().paper)
