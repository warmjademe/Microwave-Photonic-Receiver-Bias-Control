"""Generate trajectories with independent, paired counterfactual action labels."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import tempfile
import time
import numpy as np
from model import Chain,advance,ACTIONS,SEED,SLOPE,pilot,SRC,HERE

ROOT=SRC.parent/'dataset/continuous_bias_200_v1'
ROWS=26
FRAMES=10
BITS=FRAMES*398
FEATURES=['carrier_GHz','plate_sensor_C','last_minute_change_C','previous_bias_mA',
          'front_RSSI_dBm','combined_power_W','blind_constellation_spread']

def seeded(stream,*args):
    return np.random.default_rng(np.random.SeedSequence([SEED,stream,*map(int,args)]))

def layout():
    devices=seeded(10).permutation(np.arange(1000,1200)).reshape(20,10)
    table={}
    for block,group in enumerate(devices):
        width=(40,50,50,60,0)[block//4]
        align=('centered','long','short','mixed')[block%4] if width else 'flat'
        for j,dev in enumerate(group):
            table[int(dev)]=dict(split='train' if j<8 else ('validation' if j==8 else 'test'),
                width_GHz=width,alignment=align,temperature_range='broad' if not width and block%2 else 'near')
    return table
DESIGN=layout()

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def station(dev):
    spec=pilot.demo.specification()
    device=pilot.demo.make_device(dev,SEED,spec)
    a=DESIGN[dev]['alignment']
    noise=seeded(11,dev).uniform(-.01,.01,64)
    if a=='mixed':
        off=.04*seeded(12,dev).permutation(np.repeat([-1.,1.],32))+noise
    elif a in ('long','short'):
        off=(.04 if a=='long' else -.04)+noise
    else:
        off=np.zeros(64)
    return spec,device,off

def itinerary(dev,episode):
    rg=seeded(13,dev,episode)
    f=rg.permutation([*range(3,11),*list(range(11,17))*3])
    holds=rg.permutation([60]*8+[180]*9+[600]*9)
    ends=np.r_[0,holds.cumsum()]
    broad=DESIGN[dev]['temperature_range']=='broad'
    mid,amp,period=(33.,17.,rg.uniform(11000,14500)) if broad else (25.5,1.5,rg.uniform(2300,4200))
    board=mid+amp*np.sin(ends*2*np.pi/period+rg.uniform(0,2*np.pi))
    powers=np.empty(ROWS)
    for i,freq in enumerate(f):
        if freq>=11:
            val=rg.uniform(-95,-90) if rg.random()<.65 else rg.uniform(-90,-75)
            powers[i]=round(val*2)/2
        else:
            powers[i]=rg.choice([-95.,-90.,-85.,-80.,-75.])
    actions=rg.integers(25,41,ROWS)
    for i in range(1,ROWS):
        if rg.random()<.30:
            actions[i]=actions[i-1]
    initial=int(rg.choice([25,32,40]))
    return f,powers,holds,ends,board,actions,initial

class Trajectory:
    """Seven pre-action readings. Policy observes only elapsed time, schedule and past readings/actions."""
    def __init__(self,dev,episode):
        self.dev,self.ep=dev,episode
        self.spec,self.device,self.off=station(dev)
        self.f,self.p,self.dt,self.clock,self.plate,self.behavior,self.prev=itinerary(dev,episode)
        self.width=DESIGN[dev]['width_GHz']
        self.tau=self.device['tau_laser_s']
        self.junction=np.full(64,self.plate[0])+SLOPE*(self.prev-25)*(-np.expm1(-180/self.tau))
        self.fiber=float(self.plate[0])
        self.sensor=float(self.plate[0])
        self.prior_read=self.read(self.sensor,-60)
        self.chains={}

    def read(self,true,t):
        s=self.device['sensors']['laser_plate']
        return s['lsb_k']*np.rint((true+s['bias_k']+seeded(15,self.dev,self.ep,t+60).normal(0,s['noise_sd_k']))/s['lsb_k'])

    def chain(self,index):
        f=int(self.f[index])
        if f not in self.chains:
            self.chains[f]=Chain(self.device,self.spec,f,self.width,self.off)
        return self.chains[f]

    def bank(self,index,stage,frames):
        return pilot.make_bank(self.chain(index).plant,[self.dev,self.ep,index,stage],frames)

    def state(self,index,sec,acts):
        p=self.plate[index]
        slope=(self.plate[index+1]-p)/self.dt[index]
        junction=advance(self.junction,p,slope,SLOPE*(np.asarray(acts)[:,None]-25),sec,self.tau)
        fiber=advance(self.fiber,p,slope,0.,sec,self.device['tau_fiber_s'])
        sensor=advance(self.sensor,p,slope,0.,sec,self.device['sensors']['laser_plate']['lag_s'])
        return junction,fiber,sensor

    def observe(self,index):
        c=self.chain(index)
        b=self.bank(index,0,5)
        w=c.measured(self.junction[None,:],self.fiber,[self.prev],self.p[index],b)
        _,coeff,antenna,_=b[0]
        drive=np.sqrt(.001*10**(self.p[index]/10))*c.plant.channel[0]*coeff+np.sqrt(c.plant.noise_power)*antenna[:,0,:]
        rss=10*np.log10(np.sum(np.abs(drive)**2,axis=-1).mean()/.001)
        read=self.read(self.sensor,self.clock[index])
        return pilot.R.raw_observation(c.plant.sc,w[0],rss,self.f[index],read,read-self.prior_read,self.prev)

    def score(self,index,acts):
        # Each third has one independent uniformly sampled time and one independent business window.
        times=(np.arange(3)+seeded(16,self.dev,self.ep,index).random(3))*self.dt[index]/3
        c=self.chain(index)
        counts=[]
        for j,t in enumerate(times):
            junction,fiber,_=self.state(index,t,acts)
            bank=self.bank(index,j+1,FRAMES)
            wave=c.measured(junction,fiber,acts,self.p[index],bank)
            counts.append(pilot.demo.errors(c.plant.sc,wave,bank[0][0]))
        return times,np.array(counts,dtype=np.int16)

    def commit(self,index,action):
        # Only the executed action determines the next pre-action state.
        _,_,earlier=self.state(index,self.dt[index]-60,[action])
        self.prior_read=self.read(earlier,self.clock[index+1]-60)
        j,self.fiber,self.sensor=self.state(index,self.dt[index],[action])
        self.junction=j[0]
        self.prev=action

def simulate(dev,episodes=2,steps=ROWS):
    obs,clock,context,history,labels,samples,truth=[],[],[],[],[],[],[]
    for ep in range(episodes):
        env=Trajectory(dev,ep)
        for i in range(steps):
            obs.append(env.observe(i))
            t,err=env.score(i,ACTIONS)
            labels.append(err)
            samples.append(t)
            clock.append(env.clock[i])
            context.append([ep,i,env.dt[i]])
            action=int(env.behavior[i])
            history.append(action)
            truth.append([env.plate[i],env.plate[i+1],env.p[i],env.junction.mean(),env.fiber])
            env.commit(i,action)
    return dict(x=np.asarray(obs),clock_s=np.asarray(clock),schedule=np.asarray(context,dtype=np.int16),
                executed_mA=np.asarray(history,dtype=np.int8),error_count=np.stack(labels),
                sample_time_s=np.stack(samples),physics_audit=np.array(truth))

def check(data,dev):
    x,e=data['x'],data['error_count']
    assert x.shape==(2*ROWS,7) and e.shape==(2*ROWS,3,16)
    assert np.isfinite(x).all() and np.all(x[:,5]>0) and np.all((e>=0)&(e<=BITS))
    for i,series in enumerate(x.reshape(2,ROWS,7)):
        ix=data['schedule'][:,0]==i
        assert np.array_equal(series[1:,3],data['executed_mA'][ix][:-1])
        assert np.array_equal(np.diff(data['clock_s'][ix]),data['schedule'][ix,2][:-1])
        assert np.array_equal(np.bincount(series[:,0].astype(int))[3:],np.r_[np.ones(8),np.full(6,3)])
        bins=data['sample_time_s'][ix]/data['schedule'][ix,2,None]*3
        assert np.all(np.floor(bins)==np.arange(3))

def write_npz(path,items):
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        np.savez_compressed(f,**items)
    os.replace(f.name,path)

def write_device(dev):
    t=time.monotonic()
    split=ROOT/DESIGN[dev]['split']
    done=split/'receipts'/f'{dev}.json'
    if done.is_file():
        saved=json.loads(done.read_text())
        for group,h in saved['files'].items():
            assert sha(split/group/f'{dev}.npz')==h
        return dev,0.
    data=simulate(dev)
    check(data,dev)
    fields={'inputs':['x','clock_s','schedule','executed_mA'],'labels':['error_count','sample_time_s'],
            'simulation_only':['physics_audit']}
    hashes={}
    for group,names in fields.items():
        path=split/group/f'{dev}.npz'
        write_npz(path,{k:data[k] for k in names})
        hashes[group]=sha(path)
    duration=time.monotonic()-t
    tmp=done.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(device=dev,files=hashes,seconds=duration,
        peak_rss_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)))
    tmp.replace(done)
    return dev,duration

def main(workers):
    ROOT.mkdir(exist_ok=True)
    with (ROOT/'generation.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        src_files=[HERE/n for n in ['model.py','dataset.py','protocol.md']]
        source={p.name:sha(p) for p in src_files}
        from thermal_rx import blind_bias,legacy,thermal,single_carrier
        refs=[Path(mod.__file__) for mod in (pilot,pilot.demo,blind_bias,legacy,thermal,single_carrier)]
        refs += [SRC/'data-generation/_build/blind_bias_cma.so',*sorted((SRC/'data-generation/parameters').glob('*.json'))]
        refs += [Path(m.__file__).resolve() for m in sys.modules.values() if getattr(m,'__file__',None)
                         and Path(m.__file__).resolve().is_relative_to(legacy.LEGACY_ROOT)]
        source.update({str(p.relative_to(SRC)):sha(p) for p in refs})
        manifest=dict(design=DESIGN,seed=SEED,actions=ACTIONS.tolist(),features=FEATURES,
            duration_s=[60,180,600],episodes_per_device=2,steps_per_episode=ROWS,windows=3,
            bits_per_window=BITS,sources=source)
        config=ROOT/'manifest.json'
        payload=json.dumps(manifest,sort_keys=True,indent=2)
        if config.exists():
            assert config.read_text()==payload,'Source or design changed during resume.'
        else:
            config.write_text(payload)
        for split in ['train','validation','test']:
            for group in ['inputs','labels','simulation_only','receipts']:
                (ROOT/split/group).mkdir(exist_ok=True,parents=True)
        order=seeded(17).permutation(list(DESIGN))
        with ProcessPoolExecutor(max_workers=workers) as pool:
            jobs=[pool.submit(write_device,int(d)) for d in order]
            for n,f in enumerate(as_completed(jobs),1):
                d,sec=f.result()
                print(f'{n}/200 device={d} seconds={sec:.2f}',flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,required=True)
    main(parser.parse_args().workers)
