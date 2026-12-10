"""Paired receiver sensitivity to thermal and optical parameter assumptions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Setting:
    fast_share: float = 0.0
    heat_scale: float = 1.0
    laser_nm_K: float = 0.100
    awg_nm_K: float = 0.0082
    threshold_law: str = "published"


CASES = {
    "reference": Setting(),
    "fast25_slow75": Setting(fast_share=0.25),
    "fast50_slow50": Setting(fast_share=0.50),
    "heat_minus25pct": Setting(heat_scale=0.75),
    "heat_plus25pct": Setting(heat_scale=1.25),
    "awg_11pm_K": Setting(awg_nm_K=0.0110),
    "laser_90pm_K": Setting(laser_nm_K=0.090),
    "threshold_Fig4_piecewise": Setting(threshold_law="Fig4_piecewise"),
}
FAST_TIME_S = 0.001
T0_K = 62.80347204522347
# Li et al. Fig. 4 readings archived in parameters/digitized/digitized_curves.json.
ITH_FIG4 = np.array([13.904762879021682,18.522869770000476,20.826727665983352])
TIMES = (100,300,500)
CURRENTS = np.array([32,40])
BATCH_IDS = (8101,8102,8103)


def release_modules(release):
    sys.path[:0] = [str(release/"tools"), str(release/"source-code/our-method")]
    from protocol import obs
    from simulator import g
    return g, obs


def snapshot_for_setting(g, chain, target, seconds, initial, setting):
    # The preconditioning history has a constant bias of 36 mA. Decompose the
    # reference junction temperature into its board-driven and bias-driven parts.
    initial_junction, initial_fiber, initial_awg = initial
    device = chain.device
    slow_tau = device["tau_laser_s"]
    initial_heat = (36-25)*g.SLOPE
    board_at_step = initial_junction-initial_heat
    board = g.advance(board_at_step,target,0,0,seconds,slow_tau)
    final_heat = (CURRENTS[:,None]-25)*g.SLOPE
    slow_heat = g.advance(initial_heat,0,0,final_heat,seconds,slow_tau)
    fast_heat = g.advance(initial_heat,0,0,final_heat,seconds,FAST_TIME_S)
    heat = (1-setting.fast_share)*slow_heat+setting.fast_share*fast_heat
    junction = board+setting.heat_scale*heat
    fiber = g.advance(initial_fiber,target,0,0,seconds,device["tau_fiber_s"])
    awg = g.advance(initial_awg,target,0,0,seconds,120)
    reference = chain.plant.rx.t_ref
    # The filter's temperature enters only through its linear wavelength shift.
    awg_equivalent = reference+(awg-reference)*setting.awg_nm_K/0.0082
    case_chain = copy(chain)
    case_chain.device = dict(device,dlambda_nm_per_k=setting.laser_nm_K)
    if setting.threshold_law == "Fig4_piecewise":
        delta = junction-reference
        lo,hi = np.diff(np.log(ITH_FIG4))/10.
        # Log-linear interpolation of the two measured ratios, normalized at
        # 25 C. Retain each original branch's calibrated slope multiplier.
        log_ratio = (lo*np.minimum(delta,10.)+hi*np.maximum(delta-10.,0.))*T0_K/device["t0_k"]
        effective = np.broadcast_to(device["t0_k"],delta.shape).copy()
        np.divide(delta,log_ratio,out=effective,where=log_ratio!=0)
        case_chain.device["t0_k"] = effective
    response = g.state_after.__globals__["source_responses"]
    snap = response(case_chain,junction,fiber,awg_equivalent,CURRENTS)["source_full"]
    return snap, junction


def simulate_device(job):
    receiver, release = job
    g,_ = release_modules(release)
    spec,device,_ = g.config(receiver)
    offset = next(row[3] for row in g.design() if row[0]==receiver)
    chain = g.Chain(device,spec,16,50,np.full(64,offset))
    records = []
    for target in (25,28):
        initial,_ = g.prepare(device,target-2,target,36,36)
        for name,setting in CASES.items():
            errors = np.zeros((3,2),dtype=np.int64)
            low,high = np.inf,-np.inf
            for seconds in TIMES:
                snap,junction = snapshot_for_setting(g,chain,target,seconds,initial,setting)
                if name == "reference":
                    expected,original_junction,_ = g.state_after(chain,target,initial,CURRENTS,seconds)
                    np.testing.assert_allclose(junction,original_junction,atol=1e-12,rtol=0)
                    np.testing.assert_allclose(snap.incident_W,expected.incident_W,rtol=1e-10)
                low = min(low,junction.min())
                high = max(high,junction.max())
                for batch,namespace in enumerate(BATCH_IDS):
                    for bank_id in range(g.BATCHES):
                        bank = g.pilot.make_bank(chain.plant,[12102026,receiver,16,namespace,seconds,bank_id],10)
                        bits = bank[0][0]
                        assert bits.size == 3980
                        errors[batch] += g.pilot.demo.errors(chain.plant.sc,snap.waveform(-89.,bank),bits)
            for index,pair in enumerate(errors):
                records.append(dict(device=receiver,target_C=target,setting=name,batch=index+1,
                                    bits=len(TIMES)*g.BATCHES*3980,errors32=pair[0],errors40=pair[1],
                                    min_junction_C=low,max_junction_C=high))
    return records


def summarize(records):
    records = records.assign(b32=100*records.errors32/records.bits,b40=100*records.errors40/records.bits)
    details=[]
    for (setting,dev),group in records.groupby(["setting","device"]):
        cold,warm=[group[group.target_C==t] for t in (25,28)]
        c32,c40=cold[["b32","b40"]].mean()
        w32,w40=warm[["b32","b40"]].mean()
        qualified=max(c32,c40,w32,w40)<=5
        flips=c32>c40 and w32<w40
        strict=(cold.b32>cold.b40).all() and (warm.b40>warm.b32).all() and c32-c40>=.1 and w40-w32>=.1
        details.append((setting,dev,c32,c40,w32,w40,qualified,qualified and flips,qualified and strict))
    columns=["setting","device","25C_BER32","25C_BER40","28C_BER32","28C_BER40","qualified","flips","strict"]
    details=pd.DataFrame(details,columns=columns)
    means=details.groupby("setting")[columns[2:6]].mean()
    means["28C_gap_pp"]=means["28C_BER40"]-means["28C_BER32"]
    counts=details.groupby("setting")[columns[6:]].sum()
    return details,means.join(counts)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--release",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--workers",type=int,default=4)
    args=p.parse_args()
    root=args.release.resolve()
    g,obs=release_modules(root)
    devices=sorted(map(int,obs("test").query("width_GHz==50").device_id.unique()))
    assert len(devices)==10
    data=[]
    with ProcessPoolExecutor(args.workers) as pool:
        for rows in pool.map(simulate_device,[(dev,root) for dev in devices]):
            data.extend(rows)
    data=pd.DataFrame(data)
    assert len(data)==len(CASES)*len(devices)*2*len(BATCH_IDS)
    archive=root/"results/rq5/passband_control_all.csv.gz"
    ref=pd.read_csv(archive).query("width_GHz==50 and input_dBm==-89").set_index(["device_id","target_C","bias_mA"])
    checked=0
    for r in data.query("setting=='reference'").itertuples():
        for ma in CURRENTS:
            assert getattr(r,"errors"+str(ma))==ref.at[(r.device,r.target_C,ma),"e"+str(r.batch)]
            checked+=1
    assert checked==120
    details,summary=summarize(data)
    args.out.mkdir(exist_ok=True,parents=True)
    data.to_csv(args.out/"counts.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    details.to_csv(args.out/"by_device.csv",index=False)
    summary.to_csv(args.out/"summary.csv")
    dye=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    protocol=dict(devices=devices,current_mA=CURRENTS.tolist(),plate_C=[25,28],rf_GHz=16,input_dBm=-89,
                  filter_GHz=50,hold_s=600,hold_midpoints_s=TIMES,batch_namespaces=BATCH_IDS,
                  fast_tau_s=FAST_TIME_S,nominal_heat_K_per_mA=g.SLOPE,threshold_Fig4_mA=ITH_FIG4.tolist(),
                  settings={k:asdict(v) for k,v in CASES.items()},archive_counts_matched=checked,
                  archive_sha256=dye(archive),code_sha256=dye(__file__))
    (args.out/"protocol.json").write_text(json.dumps(protocol,indent=2))
    print(summary.to_string(),flush=True)


if __name__=="__main__":
    main()
