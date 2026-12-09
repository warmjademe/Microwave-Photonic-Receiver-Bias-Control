"""Unpiloted receiver data with continuous laser/filter alignment and paired bias actions."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import gzip
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'temperature_edge_pilot'))
from edge import BITS, Chain, R, SLOPE, advance, config, pilot, state_after

ACTIONS=np.arange(25,41)
TIMES=(20,60,100,300,500)
BATCHES=4
N_STATES=35
FEATURES=('rf_GHz','board_read_C','board_change_60s_K','current_mA','rss_ref_dBm','combined_W','scatter')
CONDITIONS=('rf_GHz','target_C','start_C','previous_mA','current_mA','input_dBm','scenario')


def design():
    rng=np.random.default_rng(661244)
    shuffled=rng.permutation(np.arange(81200,81400))
    devices=[]
    for split,ids,mult in [('train',shuffled[:160],8),('validation',shuffled[160:180],1),('test',shuffled[180:],1)]:
        widths=rng.permutation(np.repeat([50,75,100,0],np.array([10,4,4,2])*mult))
        for dev,width in zip(ids,widths):
            offset=np.random.default_rng([661245,int(dev)]).uniform(-.04,.04)
            devices.append((int(dev),split,int(width),float(offset)))
    return devices


def scenarios(dev):
    for rf in range(3,17):
        n=1 if rf<=10 else 2 if rf<=13 else 7
        for k in range(n):
            rng=np.random.default_rng([661246,dev,rf,k])
            if rf>=14 and k<5:
                # The three 28 C conditions differ in the previous bias only.
                target=(25.,29.,28.,28.,28.)[k]
                previous=(36,36,25,40,36)[k]
                yield (rf,target,25.,previous,36,-95.,k+1)
            else:
                if rf>=14 and k==5:
                    target=rng.uniform(27.5,28.75)
                    dbm=rng.uniform(-95,-92)
                else:
                    target=rng.uniform(24,32)
                    dbm=rng.uniform(-95,-89)
                start=target+rng.choice([-1,1])*rng.uniform(1,3)
                yield (rf,target,start,int(rng.integers(25,41)),int(rng.integers(25,41)),dbm,0)


def prepare(device,start,target,previous,current):
    def ramp(tau,heat=0.):
        return advance(start+heat,start,(target-start)/300,heat,300,tau)
    tau=device['tau_laser_s']
    prior=SLOPE*(previous-25)
    junction=advance(ramp(tau,prior),target,0,prior,100,tau)
    junction=advance(junction,target,0,SLOPE*(current-25),20,tau)
    def at(tau,seconds):
        return advance(ramp(tau),target,0,0,seconds,tau)
    sensor=device['sensors']['laser_plate']
    return (junction,at(device['tau_fiber_s'],120),at(120,120)),[at(sensor['lag_s'],s) for s in (60,120)]


def one_device(args):
    dev,split,width,offset,out=args
    spec,device,_=config(dev)
    inputs=[]
    params=[]
    all_counts=[]
    chain=None
    last_rf=None
    for ix,param in enumerate(scenarios(dev)):
        rf,target,start,previous,current,dbm,_=param
        if rf!=last_rf:
            chain=Chain(device,spec,rf,width,np.full(64,offset))
            last_rf=rf
        temps,board=prepare(device,start,target,previous,current)
        stream=ix-max(0,int(param[-1])-3)
        sensor=device['sensors']['laser_plate']
        board=np.array(board)+sensor['bias_k']+np.random.default_rng([661247,dev,stream]).normal(0,sensor['noise_sd_k'],2)
        last,now=sensor['lsb_k']*np.rint(board/sensor['lsb_k'])
        pre,_,_=state_after(chain,target,temps,np.array([current]),0)
        # Matched histories at 28 C share exogenous bits, noises, and the observation bank.
        observations=[]
        for b in range(4):
            bank=pilot.make_bank(chain.plant,[661248,dev,stream,b],5)
            _,coeff,ant,_=bank[0]
            ref=np.sqrt(.001*10**(dbm/10))*chain.plant.channel[0]*coeff + np.sqrt(chain.plant.noise_power)*ant[:,0,:]
            rss=10*np.log10(np.sum(abs(ref)**2,axis=-1).mean()/.001)
            wave=pre.waveform(dbm,bank)[0]
            observations.append(R.raw_observation(chain.plant.sc,wave,rss,rf,now,now-last,current))
        inputs.append(np.mean(observations,axis=0))
        params.append(param)
        counts=np.empty((5,BATCHES,len(ACTIONS)),np.uint16)
        for si,sec in enumerate(TIMES):
            state,_,_=state_after(chain,target,temps,ACTIONS,sec)
            for b in range(BATCHES):
                bank=pilot.make_bank(chain.plant,[661249,dev,stream,sec,b],10)
                errs=pilot.demo.errors(chain.plant.sc,state.waveform(dbm,bank),bank[0][0])
                assert np.all((errs>=0)&(errs<=BITS))
                counts[si,b]=errs
        all_counts.append(counts)
    assert len(inputs)==N_STATES and np.isfinite(inputs).all()
    target=out/split/'per_device'/f'{dev}.npz'
    tmp=target.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,dev=dev,width=width,offset_nm=offset,observations=inputs,conditions=params,counts=all_counts)
    tmp.replace(target)
    return dev


def write_tables(out):
    devices=design()
    sizes={}
    for split in ('train','validation','test'):
        root=out/split
        subset=[d for d in devices if d[1]==split]
        with (root/'observations.csv').open('x') as a,gzip.open(root/'actions.csv.gz','xt') as b,(root/'simulation_only.csv').open('x') as c:
            x,y,h=csv.writer(a),csv.writer(b),csv.writer(c)
            x.writerow(['state_id','device_id','width_GHz',*FEATURES])
            y.writerow(['state_id','horizon_s','candidate_mA','err_half1','err_half2','errors','bits','ber'])
            h.writerow(['state_id','device_id','offset_nm',*CONDITIONS])
            for dev,_,width,offset in subset:
                with np.load(root/'per_device'/f'{dev}.npz') as rec:
                    assert rec['counts'].shape==(N_STATES,5,BATCHES,16) and np.isfinite(rec['observations']).all()
                    assert int(rec['dev'])==dev and int(rec['width'])==width and float(rec['offset_nm'])==offset
                    counts=rec['counts'].astype(np.int32)
                    assert counts.max()<=BITS
                    for i,(obs,params) in enumerate(zip(rec['observations'],rec['conditions'])):
                        key=f'{dev}-{i:02d}'
                        x.writerow([key,dev,width,*obs])
                        h.writerow([key,dev,offset,*params])
                        for horizon,ind in ((120,[0,1,2]),(600,[2,3,4])):
                            batch=counts[i,ind].sum(axis=0)
                            first,last=np.array_split(batch,2)
                            for ma,e1,e2 in zip(ACTIONS,first.sum(axis=0),last.sum(axis=0)):
                                total=int(e1+e2)
                                bits=BITS*BATCHES*3
                                y.writerow([key,horizon,ma,e1,e2,total,bits,f'{total/bits:.12g}'])
        sizes[split]=dict(devices=len(subset),states=len(subset)*N_STATES,action_rows=len(subset)*N_STATES*32)
    (out/'summary.json').write_text(json.dumps(sizes,indent=2))
    return sizes


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--workers',type=int,default=16)
    args=p.parse_args()
    units=design()
    for split in ('train','validation','test'):
        (args.out/split/'per_device').mkdir(parents=True,exist_ok=True)
    tasks=[(*u,args.out) for u in units if not (args.out/u[1]/'per_device'/f'{u[0]}.npz').exists()]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(one_device,t) for t in tasks]
        for i,j in enumerate(as_completed(futures),1):
            print(i,len(tasks),j.result(),flush=True)
    print(write_tables(args.out),flush=True)
