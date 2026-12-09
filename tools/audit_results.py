"""Recalculate the study tables from window-level evidence; optionally check the manuscript's LaTeX cells."""
from pathlib import Path
import sys,re,json,argparse
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"source-code/our-method"))
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare
from protocol import ROOT,DEST,BITS,blocks,obs,errors
from audit_grid import audit as audit_grid
from intervals import device_interval

def records(path):
    files=sorted(path.glob("*.csv.gz"))
    assert len(files)==20
    return pd.concat((pd.read_csv(f) for f in files),ignore_index=True)

def evaluate(paper=None):
    audit_grid()
    devices=set()
    data_rows=[]
    metrics=json.loads((ROOT/"results/test/metrics.json").read_text())
    for split in ("train","validation","test"):
        f=obs(split)
        y=errors(split,f.window_id)
        assert devices.isdisjoint(f.device_id)
        devices.update(f.device_id)
        assert ((20*y.min(1)<=BITS)&(y.max(1)>0)).all()
        assert (20*y.max(1)>BITS).sum()==metrics["scope"][split]["partial"]
        summary=pd.read_csv(DEST/"summary.csv").set_index("split").loc[split]
        data_rows.append([summary.devices,summary.parent_windows,summary.eligible,len(y),y.size])
    assert len(devices)==200
    test=ROOT/"results/test"
    baseline=records(test/"baselines")
    ours=records(test/"business")
    keys=["window_id","repeat"]
    best="baseline_6_ThermalConditionedNetwork"
    cols=["mA","errors","bits","sse","reference_energy"]
    np.testing.assert_allclose(ours.query("method=='baseline6_check'").set_index(keys).sort_index()[cols],
                               baseline[baseline.method==best].set_index(keys).sort_index()[cols],rtol=1e-12)
    raw=pd.concat([baseline,ours.query("method!='baseline6_check'")],ignore_index=True)
    assert len(raw)==17*3*1250 and not raw.duplicated(keys+["method"]).any() and (raw.bits==BITS).all()
    expected=raw[raw.repeat==1].merge(pd.read_csv(DEST/"test/actions.csv.gz"),left_on=["window_id","mA"],
                                      right_on=["window_id","candidate_mA"],validate="many_to_one")
    assert len(expected)==17*1250 and (expected.errors_x==expected.errors_y).all()
    f=obs("test")
    currents=raw.pivot(index="window_id",columns=["method","repeat"],values="mA").loc[f.window_id]
    for ix in blocks(f):
        assert (currents.iloc[ix].sum()==36*len(ix)).all()
    common=raw.groupby(["method","repeat"])[cols[1:]].sum().reset_index()
    total=raw.groupby("method")[cols[1:]].sum().reset_index().assign(repeat=0)
    q=pd.concat([common,total]).set_index(["method","repeat"]).sort_index()
    q["ber_pct"]=100*q.errors/q.bits
    q["evm_pct"]=100*np.sqrt(q.sse/q.reference_energy)
    q["snr_db"]=-20*np.log10(q.evm_pct/100)
    ref=pd.read_csv(test/"quality.csv").set_index(["method","repeat"]).sort_index()
    assert q.index.equals(ref.index)
    np.testing.assert_allclose(q[ref.columns],ref,rtol=1e-12)
    names=sorted(baseline.method.unique(),key=lambda k:int(k.split("_")[1]))
    assert len(names)==13 and q.loc[(best,0),"errors"]==min(q.loc[(k,0),"errors"] for k in names)
    assert q.loc[("final",0),"errors"]==2170997 and q.loc[(best,0),"errors"]==2185370
    groups=raw.groupby(["window_id","method"]).errors.sum().unstack().loc[f.window_id]
    for method,expected in metrics["comparisons"]["0"].items():
        measured=device_interval(f,groups.final.to_numpy(),groups[method].to_numpy())
        for k in measured:
            np.testing.assert_allclose(measured[k],expected[k],rtol=1e-12)
    timing=[]
    for i in (1,2,3):
        data=records(ROOT/f"results/timing/run_{i}").assign(repeat=i)
        proposals=pd.read_csv(test/f"decisions_{i}.csv.gz")
        pd.testing.assert_index_equal(pd.Index(sorted(proposals.window_id)),pd.Index(sorted(f.window_id)))
        for k in ("final","direct_basic","direct_calibrated","physical_basic"):
            np.testing.assert_array_equal(proposals.set_index("window_id").loc[f.window_id,k],currents[k,i])
        actual=data.pivot(index="window_id",columns="method",values="mA").loc[f.window_id,names]
        np.testing.assert_array_equal(actual,currents.xs(i,axis=1,level="repeat")[names])
        timing.append(pd.concat([data,proposals.assign(method="final",reads=0,meter_ns=0)]))
    timing=pd.concat(timing)
    timing["ms"]=timing.total_ns/1e6
    table=[]
    ref=pd.read_csv(ROOT/"results/timing/rq4_cpu_baselines_three_runs.csv").set_index("method")
    for name in names+["final"]:
        d=timing[timing.method==name]
        by=d.groupby("repeat").ms.mean()
        row=[by.mean(),by.std(),d.ms.median(),d.ms.quantile(.95)]
        if name!="final": np.testing.assert_allclose(row,ref.loc[name,["mean_ms","run_sd_ms","median_ms","p95_ms"]],rtol=1e-12)
        else: np.testing.assert_allclose(row,[metrics["timing"][k] for k in ("mean","sd","median","p95")])
        table.append(row+[f"{d.reads.min()}--{d.reads.max()}" if d.reads.max()!=d.reads.min() else str(d.reads.min())])
    dt=timing.groupby(["device","method"]).ms.mean().unstack()
    chi,p=friedmanchisquare(*dt.to_numpy().T)
    np.testing.assert_allclose([chi,p,chi/(20*13)],[metrics["timing"][k] for k in ("chi","p","W")],rtol=1e-10,atol=0)
    val=pd.read_csv(ROOT/"results/validation/validation.csv").set_index("name")
    a,b=val.loc["11"],val.loc[best]
    validation=(1-a[["errors","extra_errors"]].to_numpy()/b[["errors","extra_errors"]].to_numpy())*100
    np.testing.assert_allclose(validation,[6.998158379373853,4.836603257173033])
    scope=pd.read_csv(ROOT/"results/per_device_counts.csv").query("rf==16 & width==50 & dbm==-95 & seconds==600")
    low,high=[scope[scope.temp==v] for v in (25,29)]
    assert len(low)==len(high)==15 and (low.errors40<low.errors32).all() and (high.errors40>high.errors32).all()
    reversal=[(100*d[["errors32","errors36","errors40"]].sum()/d.bits.sum()).tolist() for d in (low,high)]
    qrows=[q.loc[(k,0),["ber_pct","evm_pct","snr_db"]].tolist() for k in names+["final"]]
    ablation=[[q.loc[(k,i),"ber_pct"] for i in (1,2,3,0)] for k in ("direct_basic","physical_basic","direct_calibrated","final")]
    repeated=[]
    for i in (1,2,3):
        a,b=q.loc[("final",i)],q.loc[(best,i)]
        repeated.append([b.errors,a.errors,b.ber_pct,a.ber_pct,100*(1-a.errors/b.errors)])
    if paper:
        tex=Path(paper).read_text()
        check_cells(tex,"tab:control-data",data_rows)
        check_cells(tex,"tab:baselines",qrows)
        check_cells(tex,"tab:repeats",repeated)
        check_cells(tex,"tab:ablation",ablation)
        check_cells(tex,"tab:reversal",reversal)
        check_cells(tex,"tab:rq4-cpu-latency",table)
        print("Manuscript table cells match at the printed precision.")
    print("Verified 13 baselines, four controller configurations, three payloads, and 52,500 individual timing records.")
    print("Minimum baseline BER, proposed BER (%):",q.loc[(best,0),"ber_pct"],q.loc[("final",0),"ber_pct"])

def check_cells(tex,label,reference):
    block=tex.split("\\label{"+label+"}",1)[1].split("\\end{tabular",1)[0]
    rows=[line.split("&") for line in block.splitlines() if "&" in line and line.rstrip().endswith("\\\\")]
    rows=rows[-len(reference):]
    assert len(rows)==len(reference)
    for cells,values in zip(rows,reference,strict=True):
        for cell,value in zip(cells[-len(values):],values,strict=True):
            cell=cell.strip().rstrip("\\").strip().replace("\\,","")
            if isinstance(value,str):
                assert cell==value,(label,cell,value)
            else:
                decimals=len(cell.split(".")[1]) if "." in cell else 0
                assert abs(float(cell)-value)<=.500001*10**(-decimals),(label,cell,value)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--paper",type=Path)
    evaluate(parser.parse_args().paper)
