"""华硕无导频温漂偏置数据集。运行方法见 README.md。"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

from thermal_rx.blind_bias import Plant, bank, error_count, raw_observation, recover
from thermal_rx.frontend import hybrid
from thermal_rx.legacy import rng_for, sha256, legacy_hashes
from thermal_rx.thermal import make_device, history
from thermal_rx.util import SOURCE, DATASET, now, load_spec, require_host, write_json

ROOT = Path(os.environ.get('THERMAL_BIAS_OUTPUT', DATASET/'no_pilot_thermal_bias')).resolve()
SEED = 20261207
CURRENTS = np.arange(25,41)
MHZ = list(range(3000,16001,1000))
FEATURES = ['carrier_ghz','plate_c','plate_change_c_per_min','current_ma',
            'front_rssi_dbm','combined_power_index','blind_constellation_spread']
LABEL_FRAMES = 20
WINDOW = 5
ORDER = np.random.default_rng(SEED).permutation(100).tolist()


def partition(device):
    pos = ORDER.index(device)
    if pos < 80:
        return 'train',pos
    if pos < 90:
        return 'validation',pos-80
    return 'test',pos-90


def specification():
    spec = load_spec()
    # 同一器件沿原热方程做完整的升温/降温历程，初末和高温平台覆盖板温16至50。
    spec['sample_interval_s'] = 10.
    spec['device_sampling'].update(start_c=[16.,16.],end_c=[16.,16.],peak_c=[50.,50.],
                                   soak_s=[3600.,4800.],hold_end_s=4200.)
    return spec


def design(device,mhz):
    _,rank = partition(device)
    frequency_index = MHZ.index(mhz)
    high = mhz >= 11000
    temperatures = range(16,51) if high else [*range(16,49,4),50]
    powers = range(-95,-74,1 if high else 5)
    observed_currents = CURRENTS if high else (25,30,35,40)
    for ti,temperature in enumerate(temperatures):
        for pi,power in enumerate(powers):
            ci = (rank+3*ti+frequency_index+5*pi) % len(observed_currents)
            current = int(observed_currents[ci])
            yield temperature,power,current


def manifest():
    files = [Path(__file__),*sorted((SOURCE/'thermal_rx').glob('*.py')),
             SOURCE/'thermal_rx/cma_kernel.cpp',*sorted((SOURCE/'parameters').glob('*.json'))]
    split_rows = {s:0 for s in ['train','validation','test']}
    for device in ORDER:
        split_rows[partition(device)[0]] += sum(1 for f in MHZ for _ in design(device,f))
    return dict(version='no-pilot-thermal-bias-integer-ghz-100',seed=SEED,created_by='no_pilot_bias_dataset.py',
                software={p.name:sha256(p) for p in files},legacy=legacy_hashes(),split_order=ORDER,
                split_devices={s:[d for d in ORDER if partition(d)[0]==s] for s in ['train','validation','test']},
                mhz=MHZ,currents_ma=CURRENTS.tolist(),features=FEATURES,rows=sum(split_rows.values()),
                label_frames=LABEL_FRAMES,observer_frames=WINDOW,bits_per_action=LABEL_FRAMES*398,
                split_rows=split_rows,spec=specification(),
                control='single plane wave; static geometrical delay; zero variable attenuation; common bias',
                physics='previous DFB temperature model, steady-state small-signal RF kernel, common APD',
                thermal_control='short settled-electrical snapshot; no bias-induced change of junction temperature',
                front_power='first array element, in-band signal plus noise before amplification',
                scaling='raw pre-normalization power W; P0 median of training observations only',
                frozen_reference_c=25.,independent_score_splits=['validation','test'])


def signature(m):
    return hashlib.sha256(json.dumps(m,sort_keys=True).encode()).hexdigest()


def timeline(device):
    spec=specification()
    dev=make_device(device,SEED,spec)
    hist=history(dev,spec)
    return dev,hist


def select_time(hist,temperature,device,mhz):
    _,rank=partition(device)
    # 升降方向在载频、温度和各划分内轮换，端点从高低温平台采样。
    phase = 1 if (rank+temperature+MHZ.index(mhz)) % 2 == 0 else 3
    if temperature==16:
        phase = 0 if phase==1 else 4
    if temperature==50:
        phase = 2
    ix=np.flatnonzero((hist['phase']==phase)&(hist['time_s']>=60))
    # 安装板有热滞后，升降段的开始或结束可能对应相邻平台。
    if not len(ix) or np.min(abs(hist['sensor_c'][ix,0]-temperature))>.5:
        adjacent={1:2,3:4}.get(phase,phase)
        ix=np.flatnonzero(np.isin(hist['phase'],[phase,adjacent]) & (hist['time_s']>=60))
    idx=int(ix[np.argmin(abs(hist['sensor_c'][ix,0]-temperature))])
    if abs(hist['sensor_c'][idx,0]-temperature)>.5:
        raise ValueError(f'板温覆盖失败 {temperature} {phase}')
    return idx


def errors(sc,waves,bits):
    return np.array([sum(error_count(recover(sc,w[start:start+WINDOW]),bits[start:start+WINDOW])
                         for start in range(0,len(bits),WINDOW)) for w in waves],dtype=np.int32)


def generate_shard(device,mhz,stamp):
    split,_=partition(device)
    path=ROOT/'raw'/split/f'd{device:02d}_f{mhz:05d}.npz'
    if path.exists():
        with np.load(path) as old:
            if old['signature'].item()!=stamp:
                raise ValueError(f'已有文件规格不一致 {path}')
        return
    dev,hist=timeline(device)
    plant=Plant(dev,specification(),mhz/1000)
    frozen=plant.response(np.full(64,25.),np.full(64,25.),25)[:2]
    meta=[]; features=[]; labels=[]; scores=[]
    groups=list(design(device,mhz))
    for temp in sorted({t for t,_,_ in groups}):
        i=select_time(hist,temp,device,mhz)
        plate=hist['sensor_c'][i,0]
        change=plate-hist['sensor_c'][i-6,0]
        responses=[plant.response(hist['laser_junction_c'][i],hist['fiber_c'][i],ma)[:2] for ma in CURRENTS]
        kernels=np.stack([r[0] for r in [*responses,frozen]])
        sigma=np.array([r[1] for r in [*responses,frozen]])
        for _,p,current in (row for row in groups if row[0]==temp):
            def signal_inputs(stream,n):
                return bank(plant.sc,rng_for(SEED,stream,device,mhz,temp,p+95),n)
            obs=signal_inputs(101,WINDOW)
            action=current-25
            wave,rss=plant.waveforms(kernels[action:action+1],sigma[action:action+1],p,obs)
            features.append(raw_observation(plant.sc,wave[0],rss,mhz/1000,plate,change,current))
            meta.append([temp,p,int(hist['time_s'][i]),int(hist['phase'][i])])
            for stream,target in [(102,labels)]+([(103,scores)] if split!='train' else []):
                future=signal_inputs(stream,LABEL_FRAMES)
                waves,_=plant.waveforms(kernels,sigma,p,future)
                target.append(errors(plant.sc,waves,future[0]))
    x=np.asarray(features)
    if not np.isfinite(x).all() or np.any(x[:,5]<=0) or np.any((x[:,6]<0)|(x[:,6]>1)):
        raise ValueError('无效观测')
    path.parent.mkdir(parents=True,exist_ok=True)
    content=dict(x_raw=x,metadata=np.array(meta),errors=np.array(labels)[:,:16],
                 frozen_25_errors=np.array(labels)[:,16],bits_per_action=LABEL_FRAMES*398,
                 signature=stamp,device=device,mhz=mhz)
    if scores:
        content.update(score_errors=np.array(scores)[:,:16],score_frozen_25_errors=np.array(scores)[:,16])
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f,**content)
    tmp.replace(path)


def anchors():
    """相同波形对照旧逐路混合模型（含瞬态和必要时的RK4），并核对盲DSP算法。"""
    dev,h=timeline(ORDER[0]); records=[]
    for mhz in [3000,4000,11000,14000,16000]:
        plant=Plant(dev,specification(),mhz/1000); sc=plant.sc
        for temp,ma,p in [(16,25,-75),(50,25,-95),(50,40,-75),(25,35,-89)]:
            i=select_time(h,temp,ORDER[0],mhz)
            a,s,detail=plant.response(h['laser_junction_c'][i],h['fiber_c'][i],ma)
            routes,models,weight,factor,dc=detail
            b=bank(sc,rng_for(SEED,110,mhz,temp,ma),WINDOW)
            est,_=plant.waveforms(a[None],np.array([s]),p,b)
            drive=500*(np.sqrt(.001*10**(p/10))*plant.channel*b[1][0]+np.sqrt(plant.noise_power)*b[2][0])
            band,branch_dc,info=hybrid(drive,mhz*1e6,sc.cfg,routes,models,'cpu')
            exact=factor*np.sum(weight*band,axis=0)
            linear=np.sum(a*drive,axis=0)
            dc_ref=10**(-5./10)*branch_dc.sum()
            rel=np.linalg.norm(linear-exact)/np.linalg.norm(exact)
            dst=recover(sc,est[0])
            # 对照原始64格定时搜索、Python CMA与相位搜索的逐项实现。
            tau=sc.timing(est[0]); xs=[sc.sample(v,tau) for v in est[0]]
            gain=np.sqrt(np.mean(np.abs(xs)**2)); xs=[v/gain for v in xs]; w=sc.cma(xs)
            z=np.concatenate([sc.windows(x)@w for x in xs]); z*=np.exp(-1j*sc.bps(z))
            dsp=np.linalg.norm(dst.ravel()-z)/np.linalg.norm(z)
            records.append(dict(mhz=mhz,temp=temp,ma=ma,power_dbm=p,relative_rf=float(rel),
                                relative_dc=float(abs(dc/dc_ref-1)),relative_dsp=float(dsp),
                                nonlinear_routes=info['nonlinear_routes']))
            print('anchor',records[-1],flush=True)
    good=all(r['relative_rf']<.03 and r['relative_dc']<.02 and r['relative_dsp']<1e-8 for r in records)
    write_json(ROOT/'anchor.json',dict(signature=signature(manifest()),passed=good,rows=records))
    if not good:
        raise RuntimeError('计算路径对照超限，请查看 anchor.json')


def finish(m,stamp):
    train=sorted((ROOT/'raw/train').glob('*.npz'))
    powers=[]
    for path in train:
        with np.load(path) as f:
            powers.extend(f['x_raw'][:,5])
    p0=float(np.median(powers))
    if not np.isfinite(p0) or p0<=0:
        raise ValueError('训练功率标定失败')
    counts={}; hashes={}; stats={}
    for split,expected in m['split_rows'].items():
        total=0; group={}
        for path in sorted((ROOT/'raw'/split).glob('*.npz')):
            with np.load(path) as f:
                fields={k:f[k] for k in f.files}
            if fields['signature'].item()!=stamp or partition(int(fields['device']))[0]!=split:
                raise ValueError(f'划分或版本错误 {path}')
            x=fields.pop('x_raw'); power=x[:,5].copy(); x[:,5]=power/(power+p0)
            n=len(x); bits=int(fields['bits_per_action']); err=fields['errors']
            if err.shape!=(n,16) or np.any((err<0)|(err>bits)):
                raise ValueError(f'标签损坏 {path}')
            for key in ['score_errors'] if split!='train' else []:
                if fields[key].shape!=(n,16) or np.any((fields[key]<0)|(fields[key]>bits)):
                    raise ValueError(f'评测标签损坏 {path}')
            total+=n
            band='low' if int(fields['mhz'])<=10000 else 'high'
            agg=group.setdefault(band,[0,0,0])
            agg[0]+=int(err[:,0].sum()); agg[1]+=int(fields['frozen_25_errors'].sum()); agg[2]+=n*bits
            out=ROOT/split/path.name; out.parent.mkdir(exist_ok=True)
            with out.with_suffix('.tmp').open('wb') as f:
                np.savez_compressed(f,x=x,pre_agc_power_w=power,**fields)
            out.with_suffix('.tmp').replace(out)
            hashes[str(out.relative_to(ROOT))]=sha256(out)
        if total!=expected:
            raise ValueError(f'{split}: {total} != {expected}')
        counts[split]=total; stats[split]=group
    write_json(ROOT/'complete.json',dict(signature=stamp,finished=now(),rows=counts,p0_w=p0,
               columns=FEATURES,actions_ma=CURRENTS,sha256=hashes,
               thermal_counts_25ma_hot_frozen_bits=stats))


def main():
    args=argparse.ArgumentParser()
    args.add_argument('stage',choices=['anchors','smoke','generate'])
    args.add_argument('--workers',type=int,default=10)
    opts=args.parse_args(); require_host(); ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (ROOT/'complete.json').exists():
            raise SystemExit('目录已有成品。运行 bash run_no_pilot_bias.sh 校验，或指定新目录重新生成。')
        m=manifest(); stamp=signature(m)
        if opts.stage=='anchors':
            anchors(); return
        gate=json.loads((ROOT/'anchor.json').read_text())
        if not gate['passed'] or gate['signature']!=stamp:
            raise RuntimeError('现版本未完成物理及DSP对照')
        path=ROOT/'protocol.json'
        if path.exists() and signature(json.loads(path.read_text()))!=stamp:
            raise ValueError('目录已有不同版本的数据')
        write_json(path,m)
        if opts.stage=='smoke':
            for f in (3000,16000):
                generate_shard(ORDER[0],f,stamp)
            return
        jobs=[(d,f) for f in MHZ for d in ORDER]
        # 交错生成频段和设备，即使中断也可逐文件恢复。
        np.random.default_rng(SEED+1).shuffle(jobs)
        start=time.monotonic()
        with ProcessPoolExecutor(opts.workers) as pool:
            futures={pool.submit(generate_shard,d,f,stamp):(d,f) for d,f in jobs}
            for n,task in enumerate(as_completed(futures),1):
                task.result()
                d,f=futures[task]
                write_json(ROOT/'progress.json',dict(shards=n,total=len(jobs),device=d,mhz=f,time=now(),
                           run_seconds=time.monotonic()-start))
                print('shard',n,len(jobs),d,f,flush=True)
        finish(m,stamp)


if __name__=='__main__':
    main()
