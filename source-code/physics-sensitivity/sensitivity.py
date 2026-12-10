"""Small paired sensitivity study of the receiver simulator; no policy fitting."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import hashlib
import json
import os
import sys
import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri

ACTIONS = np.array([32, 40])
HOLD = 600
BITS_PER_SUBBATCH = 3980
NAMESPACES = (8101, 8102, 8103)
OFFSET = .04
CASES = {
    "shared": (1., 3, "shared"),
    "independent_replacement": (1., 3, "independent"),
    "mixed_matched_marginal": (1., 3, "mixed"),
    "shared_plus_half_range_independent": (1., 3, "additive"),
    "tau_half": (.5, 3, "shared"),
    "tau_double": (2., 3, "shared"),
    "nine_midpoints": (1., 9, "shared"),
}

def load_simulator(release):
    if release:
        sys.path[:0] = [str(release/"tools"), str(release/"source-code/our-method")]
        from protocol import obs
        from simulator import g, state_objects
    else:
        from study import obs, g, state_objects
    return obs, g, state_objects

def branch_offsets(common, device, draw, mode):
    if mode == "shared":
        return np.full(64, common)
    # Preserve the original independent realization for draw 0.
    seed = [12102026,355,device] + ([draw] if draw else [])
    u = np.random.default_rng(seed).uniform(0.,1.,64)
    if mode == "independent":
        return OFFSET*(2*u-1)
    if mode == "additive":
        return common + .5*OFFSET*(2*u-1)
    # Gaussian copula with latent intradevice correlation 1/2. Uniform margins.
    common_z = ndtri((common/OFFSET+1)/2)
    return OFFSET*(2*ndtr((common_z+ndtri(u))/np.sqrt(2))-1)

def simulate(task):
    device, release = task
    _, g, state_objects = load_simulator(release)
    spec, d, _ = g.config(device)
    d_base, base = state_objects(device,16,{})
    np.testing.assert_array_equal(d["tau_laser_s"],d_base["tau_laser_s"])
    common = next(row[3] for row in g.design() if row[0]==device)
    rows = []
    for case,(scale,points,mode) in CASES.items():
        d_case = dict(d,tau_laser_s=d["tau_laser_s"]*scale)
        for draw in range(1 if mode=="shared" else 3):
            offsets = branch_offsets(common,device,draw,mode)
            chain = g.Chain(d_case,spec,16,50,offsets)
            for temp in [25,28]:
                temps,_ = g.prepare(d_case,temp-2,temp,36,36)
                errors = np.zeros((3,2),np.int64)
                for k in range(points):
                    sec = HOLD*(k+.5)/points
                    # Use the same business/noise draw within each original third.
                    # Thus the refinement changes only thermal-state sampling.
                    bank_sec = [100,300,500][k*3//points]
                    snap,_,_=g.state_after(chain,temp,temps,ACTIONS,sec)
                    for j,ns in enumerate(NAMESPACES):
                        for b in range(g.BATCHES):
                            bank=g.pilot.make_bank(chain.plant,[12102026,device,16,ns,bank_sec,b],10)
                            assert bank[0][0].size==BITS_PER_SUBBATCH
                            errors[j] += g.pilot.demo.errors(chain.plant.sc,snap.waveform(-89.,bank),bank[0][0])
                for j,(a,b) in enumerate(errors):
                    rows.append(dict(device=device,scenario=case,draw=draw,temperature=temp,
                        batch=j+1,bits=points*4*BITS_PER_SUBBATCH,errors32=a,errors40=b,
                        common_offset_nm=common,branch_min_nm=offsets.min(),branch_max_nm=offsets.max(),
                        branch_sd_nm=offsets.std(),tau_factor=scale,points=points))
    return rows

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--release",type=Path,help="Root of public release; omit in the original Kemei environment.")
    p.add_argument("--reference",type=Path,required=True,help="Archived passband_control_all.csv.gz")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--workers",type=int,default=4)
    args=p.parse_args()
    release=args.release.resolve() if args.release else None
    obs,_,_=load_simulator(release)
    devices=sorted(map(int,obs("test").query("width_GHz==50").device_id.unique()))
    assert len(devices)==10
    out=args.out;out.mkdir(exist_ok=True,parents=True)
    filehash=lambda s:hashlib.sha256(Path(s).read_bytes()).hexdigest()
    settings=dict(devices=devices,rf_GHz=16,passband_GHz=50,power_dBm=-89,targets_C=[25,28],
                  hold_s=HOLD,case_parameters=CASES,current_mA=ACTIONS.tolist(),business_batches=NAMESPACES,
                  code_sha256=filehash(__file__),reference_sha256=filehash(args.reference))
    (out/"protocol.json").write_text(json.dumps(settings,indent=2))
    records=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,rows in enumerate(pool.map(simulate,[(d,release) for d in devices])):
            records.extend(rows)
            print(f"{i+1}/{len(devices)} devices",flush=True)
    df=pd.DataFrame(records)
    ref=pd.read_csv(args.reference)
    assert len(df)==780 and not df.duplicated(["device","scenario","draw","temperature","batch"]).any()
    checked=0
    for r in df.query("scenario=='shared'").itertuples():
        src=ref[(ref.device_id==r.device)&(ref.target_C==r.temperature)&(ref.input_dBm==-89.)&(ref.width_GHz==50)].set_index("bias_mA")
        np.testing.assert_array_equal([r.errors32,r.errors40],src.loc[ACTIONS,"e"+str(r.batch)])
        checked += 2
    assert checked==120
    df.to_csv(out/"counts.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    summaries=[];details=[]
    for (name,draw),f in df.groupby(["scenario","draw"]):
        x=f.assign(ber32=100*f.errors32/f.bits,ber40=100*f.errors40/f.bits)
        tab=x.groupby(["device","temperature"])[["ber32","ber40"]].mean()
        gap=x.assign(gap=x.ber40-x.ber32).groupby(["device","temperature"]).gap
        high=(gap.max()<0)&(gap.mean()<=-.1)
        low=(gap.min()>0)&(gap.mean()>=.1)
        cold=tab.xs(25,level="temperature");warm=tab.xs(28,level="temperature")
        good=(cold.max(axis=1)<=5)&(warm.max(axis=1)<=5)
        flip=(cold.ber32>cold.ber40)&(warm.ber32<warm.ber40)
        strict=high.xs(25,level="temperature")&low.xs(28,level="temperature")
        for d in devices:
            details.append((name,draw,d,*cold.loc[d],*warm.loc[d],good[d],flip[d],strict[d]))
        summaries.append((name,draw,*cold.mean(),*warm.mean(),good.sum(),(good&flip).sum(),(good&strict).sum()))
    columns=["scenario","draw","25C_BER32","25C_BER40","28C_BER32","28C_BER40"]
    dframe=pd.DataFrame(details,columns=["scenario","draw","device",*columns[2:],"meets5","reversal","strict"])
    dframe.to_csv(out/"by_device.csv",index=False)
    summary=pd.DataFrame(summaries,columns=columns+["both_settings_both_temperatures_le_5",
        "pooled_reversal_and_le_5","strict_reversal_and_le_5"])
    summary.to_csv(out/"summary.csv",index=False)
    print(f"Reproduced {checked} archived counts exactly.")
    print(summary.to_string(index=False))
if __name__=="__main__":
    main()
