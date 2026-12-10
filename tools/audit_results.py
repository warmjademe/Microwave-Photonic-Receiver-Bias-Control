"""Recalculate paper results from paired error counts, symbol energies and individual CPU calls."""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"source-code/our-method"))
from protocol import ROOT, DEST, BITS, blocks, errors, obs

TEST = ROOT/"results/test"
TIMING = ROOT/"results/timing"

def metrics(frame):
    errors, bits, squared, energy = frame[["errors", "bits", "sse", "energy"]].sum()
    return [int(errors), int(bits), 100*errors/bits, 100*np.sqrt(squared/energy), -10*np.log10(squared/energy)]

def close(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-11)

def check_cells(tex, label, reference):
    body = tex.split(r"\label{tab:"+label+"}", 1)[1].split(r"\bottomrule", 1)[0].split(r"\midrule",1)[1]
    rows = [line.split("&") for line in body.splitlines() if "&" in line and line.rstrip().endswith(r"\\")]
    assert len(rows) == len(reference), (label, len(rows), len(reference))
    for row, values in zip(rows, reference, strict=True):
        for cell, expected in zip(row[-len(values):], values, strict=True):
            field = cell.strip().rstrip("\\").strip().replace(r"\,", "").strip("$")
            if isinstance(expected,str):
                assert field == expected,(label, field, expected)
            else:
                digits = len(field.partition(".")[2])
                assert abs(float(field)-expected) <= 0.500001*10**-digits, (label,field,expected)

def run(papers):
    protocol = json.loads((TEST/"protocol.json").read_text())
    paths = [ROOT/"models"/n for n in ("extra16.joblib", "historical/joint_freeze.json")]
    paths += [ROOT/"source-code/our-method/deployed_joint.py", ROOT/"source-code/our-method/experiment/final_three.py",
              ROOT/"results/selection/final_actions.csv.gz", *sorted((TEST/"baselines").glob("*.csv.gz"))]
    assert {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths} == protocol["files"]
    regimes = json.loads(paths[1].read_text())["settings"]["bandwidth_and_duration"]
    expected_pairs = [(regimes[str(k)]["continuation"], regimes[str(k)]["correction"])
                      for k in (2,102,152,202,3,103,153,203)]
    assert [k for k,v in regimes.items() if v["curve"]=="blend"] == ["3"]
    import joblib
    forest = joblib.load(paths[0])
    assert (forest.n_estimators,forest.min_samples_leaf,forest.random_state)==(150,16,192)
    score = json.loads((TEST/"summary.json").read_text())
    raw = pd.read_csv(TEST/"quality_window.csv.gz")
    f = obs("test").set_index("window_id")
    actions = pd.read_csv(TEST/"actions.csv.gz").set_index("window_id").loc[f.index]
    assert len(f)==1250 and f.device_id.nunique()==20 and actions.shape==(1250,17)
    assert len(raw)==63750 and not raw.duplicated(["method","window_id","repeat"]).any()
    assert (raw.bits==BITS).all() and (raw.energy==24000).all()
    assert ((raw.errors>=0)&(raw.errors<=raw.bits)&(raw.sse>0)).all()
    measured_rows = raw.set_index(["window_id","repeat","method"]).sort_index()
    verified_ids = []
    for path in sorted((TEST/"windows").glob("*.npz")):
        with np.load(path) as shard:
            ids = shard["ids"]
            verified_ids.extend(ids)
            cols = actions.loc[ids].to_numpy(dtype=int) - 25
            times = range(1,4)
            keys = pd.MultiIndex.from_product([ids,times,actions.columns])
            scored = measured_rows.loc[keys]
            for field in ("errors","sse"):
                lookup = np.broadcast_to(cols[:,None,:], (len(ids),3,len(actions.columns)))
                observed = np.take_along_axis(shard[field],lookup,axis=2).ravel()
                close(observed,scored[field])
    assert sorted(verified_ids) == sorted(f.index)
    for batch in (1,2,3):
        a=raw[raw.repeat==batch].pivot(index="window_id",columns="method",values="mA")
        np.testing.assert_array_equal(a.loc[f.index,actions.columns],actions)
    for block in blocks(f.reset_index()):
        assert (actions.iloc[block].sum()==36*len(block)).all()

    quality={}
    for name, part in raw.groupby("method"):
        quality[name]=[metrics(part)]+[metrics(g) for _,g in part.groupby("repeat")]
        released=score["methods"][name]
        for vals, check in zip(quality[name],[released["all"],*released["runs"]],strict=True):
            close(vals, [check[k] for k in ("errors","bits","ber","evm","snr")])
    names=sorted([n for n in quality if n.startswith("baseline_")],key=lambda n:int(n.split("_")[1]))
    best=min(names,key=lambda n:quality[n][0][0])
    assert len(names)==13 and best==score["ref"]
    b=quality[best]; m=quality["BOLT"]
    gains=[100*(1-y[0]/x[0]) for x,y in zip(b,m)]
    assert all(m[i][0]<min(quality[k][i][0] for k in names) for i in range(4))
    keys=["direct_basic","response_basic","direct_conditioned","BOLT"]
    tables={"baselines":[quality[n][0][2:] for n in names+["BOLT"]],
            "repeats":[[b[j][0],m[j][0],b[j][2],m[j][2],gains[j]] for j in (1,2,3)],
            "ablation":[[quality[n][j][2] for j in (1,2,3,0)] for n in keys]}

    group_masks=[f.rf_GHz<=10, f.rf_GHz>=11, f.board_read_C<25, f.board_read_C.between(25,35,inclusive="left"), f.board_read_C>=35]
    group_masks.extend(f.width_GHz==w for w in (0,50,75,100))
    group_masks.extend(f.horizon_s==h for h in (60,120,300,600))
    tables["rq2-conditions"]=[]
    for mask in group_masks:
        g=raw[raw.window_id.isin(f.index[mask])]
        bp,mp=(metrics(g[g.method==k]) for k in (best,"BOLT"))
        tables["rq2-conditions"].append([int(mask.sum()),bp[2],mp[2],mp[3]-bp[3],mp[4]-bp[4]])
    err=raw.pivot(index=["window_id","repeat"],columns="method",values="errors")
    dev_err=err.groupby(level=0).sum().join(f.device_id).groupby("device_id").sum()
    by_window = (err[best] - err.BOLT).groupby(level=0).sum().loc[f.index]
    delta = actions.BOLT - actions[best]
    for label,mask in (("up",delta>0),("down",delta<0),("equal",delta==0)):
        assert [int(mask.sum()),int(by_window[mask].sum())] == score["alloc"][label]
    width=f.groupby("device_id").width_GHz.first().loc[dev_err.index]
    rng=np.random.default_rng(1279813)
    indices=np.column_stack([rng.choice(np.flatnonzero(width==w),(10000,(width==w).sum())) for w in sorted(set(width))])
    tables["ablation-contrasts"]=[]
    for j,(a,c) in enumerate([(keys[0],keys[1]),(keys[2],keys[3]),(keys[0],keys[2]),
                               (keys[1],keys[3]),(keys[0],keys[3]),(best,"BOLT")]):
        bef=dev_err[a].to_numpy(); aft=dev_err[c].to_numpy()
        reduction=100*(1-aft.sum()/bef.sum())
        interval=np.percentile(100*(1-aft[indices].sum(1)/bef[indices].sum(1)),[2.5,97.5])
        wins=int((aft<bef).sum())
        record=score["pairs"][j]
        close([reduction,*interval,wins,bef.sum()-aft.sum()],[record["gain"],*record["interval"],record["wins"],record["diff"]])
        if j<5:tables["ablation-contrasts"].append([reduction,f"[{interval[0]:.2f},{interval[1]:.2f}]",f"{wins}/20"])
    fail, other=err.BOLT>BITS*0.05,err[best]>BITS*0.05
    assert [int(x.sum()) for x in [fail,other,other&~fail,fail&~other]]==score["threshold"]

    t=pd.read_csv(TEST/"time.csv.gz").set_index("window_id").loc[f.index]/1e6
    assert t.shape==(1250,3) and (t>0).all().all()
    measured=t.to_numpy()
    stats=[measured.mean(),t.mean().std(),np.median(measured),np.percentile(measured,95)]
    close(stats,[score["timing"][k] for k in ["mean","sd","p50","p95"]])
    close(t.mean(),score["timing"]["runs"])
    assert (measured<=1).sum()==score["timing"]["within"]
    rows=[]
    score_inputs = pd.concat(pd.read_csv(path) for path in sorted((TEST/"baselines").glob("*.csv.gz")))
    canonical = score_inputs.pivot(index="window_id",columns="method",values="matched_mA").loc[f.index,names]
    np.testing.assert_array_equal(canonical,actions[names])
    for i in (1,2,3):
        files=sorted((TIMING/f"run_{i}").glob("*.csv.gz"))
        assert len(files)==20
        g=pd.concat(pd.read_csv(path) for path in files)
        assert len(g)==16250 and not g.duplicated(["method","window_id"]).any()
        compared=g.pivot(index="window_id",columns="method",values="mA").loc[f.index,names]
        assert np.abs(compared-canonical).to_numpy().max() <= 1
        differences = compared.ne(canonical).sum()
        assert differences[differences>0].to_dict() == {"baseline_5_DMLSurrogate":6}
        if differences.any():
            print("Timing pass",i,"currents differing from the frozen payload-scoring choices:",
                  differences[differences>0].to_dict())
        rows.append(g.assign(repeat=i,ms=g.total_ns/1e6))
    base_time=pd.concat(rows)
    tables["rq4-cpu-latency"]=[]
    for name in names:
        v=base_time[base_time.method==name]
        avg=v.groupby("repeat").ms.mean()
        data=[avg.mean(),avg.std(),v.ms.median(),v.ms.quantile(.95)]
        check=score["bench_time"][name]
        close(data,[check[k] for k in ["mean_ms","run_sd_ms","median_ms","p95_ms"]])
        low,high=int(v.reads.min()),int(v.reads.max())
        tables["rq4-cpu-latency"].append(data+[str(low) if low==high else f"{low}--{high}"])
    tables["rq4-cpu-latency"].append(stats+["0"])
    dt=base_time.groupby(["device","method"]).ms.mean().unstack()
    dt["BOLT"]=t.mean(axis=1).groupby(f.device_id).mean()
    chi,p=friedmanchisquare(*dt.to_numpy().T)
    np.testing.assert_allclose([chi,p,chi/(20*13)],[score["timing"][k] for k in ["chi2","p","W"]],atol=0,rtol=1e-10)
    scope=pd.read_csv(ROOT/"results/per_device_counts.csv").query("rf==16 & width==50 & dbm==-95 & seconds==600")
    tables["reversal"]=[(100*g[["errors32","errors36","errors40"]].sum()/g.bits.sum()).tolist() for _,g in scope.groupby("temp") if g.temp.iloc[0] in (25,29)]
    summary=pd.read_csv(DEST/"summary.csv").set_index("split")
    tables["control-data"]=[]
    devices=set()
    for split in ("train","validation","test"):
        sample=obs(split)
        assert devices.isdisjoint(sample.device_id)
        devices.update(sample.device_id)
        costs=errors(split,sample.window_id)
        assert ((20*costs.min(1)<=BITS)&(costs.max(1)>0)).all()
        item=summary.loc[split]
        tables["control-data"].append([sample.device_id.nunique(),item.parent_windows,item.eligible,len(sample),(20*costs.max(1)>BITS).sum(),costs.size])
    assert len(devices)==200
    for path in papers:
        tex=path.read_text()
        for label,values in tables.items(): check_cells(tex,label,values)
        configuration = next(line for line in tex.splitlines() if "1.55,1" in line and "0.80,0.5" in line)
        pairs = [(float(x),float(y)) for x,y in re.findall(r"\$\(([\d.]+),([\d.]+)\)\$",configuration)]
        assert pairs==expected_pairs and all(k in configuration for k in ("120~s","0.25","150","16","192"))
        for val in [f"{gains[0]:.2f}"+r"\%",f"{stats[0]:.3f}~ms",f"{m[0][2]:.4f}"+r"\%"]:
            assert val in tex,(path,val)
        print(path.name,"matched",len(tables),"tables at printed precision")
    print("BOLT and the leading baseline (errors, bits, BER %, EVM %, equivalent SNR dB):",m[0],b[0])
    print("Pooled and per-batch relative BER reductions (%):",gains)
    print("BOLT time (ms, mean / between-pass SD / median / P95):",stats)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper", type=Path, action="append", default=[])
    parser.add_argument("--historical",action="store_true",help="Check the earlier same-receiver regime-selection experiment")
    args=parser.parse_args()
    if args.historical:
        run(args.paper)
    else:
        from verify_validation import verify
        verify(args.paper)
