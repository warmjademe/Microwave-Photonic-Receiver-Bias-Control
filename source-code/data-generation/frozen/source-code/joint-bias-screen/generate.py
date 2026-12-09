from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import hashlib
import json
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'thermal-passband-demo'))
import demo
from thermal_rx.legacy import cn, rng_for

R = demo.receiver
CASES = ['centered', 'long', 'short', 'mixed', 'mixed_native_noise',
         'mixed_rin', 'mixed_amp', 'flat_both']
OPTICS = [0, 1, 2, 3, 3, 3, 3, 4]
RIN = [True, True, True, True, False, True, False, True]
AMP = [True, True, True, True, False, False, True, True]
RECORDS = HERE / 'records'
NF = 2.
RIN_PSD = 10.**(-144/10)
BIT_COUNT = 7960

def rng(stream, *args):
    return rng_for(demo.SEED, stream, *args)

def current_response(plant, junction_rise, temperature, current, centers):
    plate = np.full(64, float(temperature))
    kernel, sigma, details = plant.response(plate+junction_rise, plate, current)
    routes, models, weight, gain, _ = details
    nu = np.array([r['optical_frequency_hz'] for r in routes])
    assert np.diff(np.sort(nu)).min() > 3.1 * max(abs(plant.freq))
    dc = np.array([model['equilibrium']['optical_dc_w'] for model in models])
    rin = gain * dc[:, None] * weight * np.sqrt(RIN_PSD * plant.rx.cfg.df_hz)
    result = []
    for optical_center in centers:
        if optical_center is None:
            result.append((kernel, sigma, rin))
            continue
        offset = nu - optical_center
        k, s, _ = demo.filter_response(plant, kernel, details, offset, demo.BANDWIDTH)
        d = offset[:, None]
        transfer = demo.field(d, demo.BANDWIDTH) * (
            demo.field(d+plant.freq, demo.BANDWIDTH)+demo.field(d-plant.freq, demo.BANDWIDTH))/2
        np.testing.assert_allclose(k, kernel*transfer, rtol=1e-13, atol=0)
        result.append((k, s, rin*transfer))
    return result

def arrays(responses):
    return [(np.stack(ks), np.array(ss), np.stack(rs)) for ks,ss,rs in
            (zip(*item) for item in zip(*responses))]

def make_bank(plant, key, frames):
    bank = R.bank(plant.sc, rng(48101,*key), frames)
    extra = cn(rng(48102,*key), bank[2].shape)
    scale = np.sqrt(290/plant.rx.cfg.temperature_k*(10.**(NF/10)-1))
    amp = (*bank[:2], bank[2]+scale*extra, bank[3])
    rin = cn(rng(48103,*key), bank[2].shape)
    return bank, amp, rin

def spectra(plant, responses, bank, power):
    native, amplified, light_noise = bank
    cache = {}
    for c, optic in enumerate(OPTICS):
        k,s,r = responses[optic]
        key = (optic, AMP[c])
        if key not in cache:
            cache[key] = plant.waveforms(k,s,power,amplified if AMP[c] else native)[0]
        if RIN[c]:
            if optic not in cache:
                cache[optic] = np.einsum('ark,frk->afk',r,light_noise,optimize=False)
            yield cache[key]+cache[optic]
        else:
            yield cache[key]

def work(dev, destination=RECORDS):
    spec = demo.specification()
    device = demo.make_device(dev,demo.SEED,spec)
    sensor = device['sensors']['laser_plate']
    port = rng(48104,dev).uniform(-.01,.01,64)
    signs = rng(48105,dev).permutation(np.repeat([-1.,1.],32))
    tol = np.array([np.zeros(64), .04+port, -.04+port, signs*.04+port])
    assert np.max(abs(tol)) <= .05
    tau = device['tau_laser_s']
    slope = demo.THERMAL_RESISTANCE*demo.HEAT_PER_AMP/1000
    x_rows, meta, y_rows = [],[],[]
    for freq in [6,12,16]:
        plant = R.Plant(device,spec,freq)
        center = np.array([r['optical_frequency_hz'] for r in plant.base])
        wavelength = 299792458./center
        centers = [299792458./(wavelength+d*1e-9) for d in tol]+[None]
        for t in [24,25,26,27]:
            for prev in [25,40]:
                rise0 = slope*(prev-25)*(-np.expm1(-180/tau))
                initial = arrays([current_response(plant,rise0,t,prev,centers)])
                responses = []
                for action in range(25,41):
                    rise = rise0*np.exp(-60/tau)+slope*(action-25)*(-np.expm1(-60/tau))
                    responses.append(current_response(plant,rise,t,action,centers))
                after = arrays(responses)
                for power in [-95,-91,-85]:
                    seed = [dev,freq,t,prev,power+95]
                    obs = make_bank(plant,seed+[0],5)
                    _,rss = plant.waveforms(initial[4][0],initial[4][1],power,obs[0])
                    lsb = sensor['lsb_k']
                    read = lsb*np.rint((t+sensor['bias_k']+rng(48106,*seed).normal(0,sensor['noise_sd_k'],2))/lsb)
                    xs = [R.raw_observation(plant.sc,w[0],rss,freq,read[1],read[1]-read[0],prev)
                          for w in spectra(plant,initial,obs,power)]
                    counts = []
                    for batch in range(1,4):
                        b = make_bank(plant,seed+[batch],20)
                        assert b[0][0].size==BIT_COUNT
                        counts.append([demo.errors(plant.sc,w,b[0][0]) for w in spectra(plant,after,b,power)])
                    x_rows.extend(xs)
                    y_rows.extend(np.moveaxis(np.asarray(counts),0,1))
                    meta.extend([[freq,t,prev,power,c] for c in range(len(CASES))])
    x,y,m = np.array(x_rows),np.asarray(y_rows,dtype=np.int16),np.asarray(meta,dtype=np.int16)
    assert x.shape==(576,7) and y.shape==(576,3,16) and np.isfinite(x).all()
    assert np.all((y>=0)&(y<=BIT_COUNT)) and len(np.unique(m,axis=0))==len(m)
    assert np.all(x.reshape(-1,8,7)[:,:,:5]==x.reshape(-1,8,7)[:,:1,:5])
    path = destination / f'd{dev}.npz'
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f,x=x,errors=y,metadata=m,device=dev,offset_nm=tol)
    tmp.replace(path)
    return path.name,hashlib.sha256(path.read_bytes()).hexdigest()

if __name__=='__main__':
    demo.verify_optical_beating()
    if len(sys.argv)>1:
        print(work(int(sys.argv[1]),Path(sys.argv[2])))
    else:
        RECORDS.mkdir(exist_ok=False)
        with ProcessPoolExecutor(max_workers=14) as pool:
            jobs = [pool.submit(work,d) for d in range(300,328)]
            manifest = {}
            for j in as_completed(jobs):
                f,h = j.result()
                manifest[f]=h
                print(len(manifest),f,flush=True)
        (RECORDS/'manifest.json').write_text(json.dumps(manifest,indent=2))
