"""Small paired receiver screen. Run on Kemei beside receiver_impairments_v1."""
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'receiver_impairments_v1'))
from audit import BASE, BITS, Chain, R, config, pilot, snapshot
from model import SLOPE, advance

C = 299792458.
MODES = {'native': (0., 0.), 'chirp': (2.8, 0.), 'delay': (0., 12.),
         'both': (2.8, 12.), 'opposite': (2.8, -12.)}
ACTIONS = np.array([[32, 32], [36, 36], [40, 40], [32, 40], [40, 32]])
OPTICS = .0082
WINDOW = 13.5e9


def phase_filter(offset, width, curvature, wavelength):
    # tau=-d phase/(2*pi*d nu), d tau/d lambda in ps/nm.
    # Constant curvature inside the reference range, linear phase extension outside it.
    x = np.minimum(abs(offset), WINDOW)
    area = x * (abs(offset) - .5*x)
    phase = 2*np.pi*(curvature*1e-3)*wavelength**2/C*area
    return pilot.demo.field(offset, width) * np.exp(1j*phase)


def sidebands(offset, frequency, width, wavelength, dc_w, alpha, curvature):
    h0 = phase_filter(offset, width, curvature, wavelength)
    up = phase_filter(offset+frequency, width, curvature, wavelength)*h0.conj()
    down = h0*phase_filter(offset-frequency, width, curvature, wavelength).conj()
    pure_intensity = (up+down)/2
    # E=exp(+i*2*pi*nu*t); positive delta-nu raises instantaneous frequency.
    # q is twice the phase phasor divided by the intensity modulation index.
    q = alpha*(1+11.4e12*dc_w/(2j*np.pi*frequency))
    return pure_intensity+.5j*q*(up-down), pure_intensity


def responses(chain, junction, fiber, wdm, ma, flat=False):
    # Use inherited detector noise and DC at exactly the same optical attenuation.
    from dataclasses import replace
    s = snapshot(chain, junction, fiber, wdm, ma, replace(BASE, wdm_nm_per_K=OPTICS))
    p = chain.plant
    nu = chain.nu0 - chain.nu0**2/C * chain.device['dlambda_nm_per_k']*1e-9*(junction-p.rx.t_ref)
    centers = C/(C/chain.centers+OPTICS*1e-9*(wdm-p.rx.t_ref))
    off = (nu-centers)[..., None]
    freq = p.freq
    width = None if flat else chain.width
    a0 = pilot.demo.field(off, width)
    base = a0*(pilot.demo.field(off+freq, width)+pilot.demo.field(off-freq, width))/2
    gain = R.DEMODULATOR_GAIN*R.APD_GAIN*R.RESPONSIVITY_A_PER_W*10**(-R.FIXED_LOSS_DB/10)
    dc = np.abs(s.rin[:, :, :1])/base[:, :, :1]/(gain*np.sqrt(pilot.RIN_PSD*p.rx.cfg.df_hz))
    predicted = np.sum(dc[..., 0]*a0[..., 0]**2,axis=1)*10**(-R.FIXED_LOSS_DB/10)
    np.testing.assert_allclose(predicted, s.incident_W, rtol=1e-10)
    result = {'native': s}
    for mode, (alpha, curvature) in list(MODES.items())[1:]:
        if flat:
            curvature = 0.
        k, r = sidebands(off, freq, width, (C/centers)[:, None], dc, alpha, curvature)
        result[mode] = replace(s, k=s.k*(k/base), rin=s.rin*(r/base))
    return result


def optical_check():
    # Independently synthesize E(t), apply the optical filter to its FFT,
    # square-law detect and recover its complex RF phasor in the time domain.
    t = 2*np.pi*np.arange(256)/256
    freq, p0, m = 16e9, .004, 1e-4
    bins = np.fft.fftfreq(len(t))*len(t)
    worst = 0.
    for offset in [-15e9, 0., 15e9]:
        for alpha, dispersion in MODES.values():
            phi = .5*alpha*(np.log1p(m*np.cos(t))+11.4e12*p0/(2*np.pi*freq)*m*np.sin(t))
            field = np.sqrt(1+m*np.cos(t))*np.exp(1j*phi)
            optical = np.fft.ifft(np.fft.fft(field)*phase_filter(offset+bins*freq, 50e9, dispersion, 1.55e-6))
            measured = 2*np.mean(abs(optical)**2*np.exp(-1j*t))/m
            analytic = sidebands(offset, freq, 50e9, 1.55e-6, p0, alpha, dispersion)[0]
            worst = max(worst, abs(analytic-measured))
            np.testing.assert_allclose(measured, analytic, atol=3e-7, rtol=0)
    return float(worst)


def run(dev):
    spec, device, _ = config(dev)
    offset = np.full(64, .04 if dev%2 else -.04)
    tau = device['tau_laser_s']
    sensor = device['sensors']['laser_plate']
    rows, features = [], []
    for rf in (6, 16):
        c = Chain(device, spec, rf, 50, offset)
        for temp in (25, 27):
            for sign in (-1, 1):
                start, rate, prev = temp-sign*3, sign*3/180, 32
                def history(sec, tau_s, rise=0.):
                    return advance(start+rise, start, rate, rise, sec, tau_s)
                j0 = history(180, tau, SLOPE*(prev-25))
                w0 = history(180, 120)
                f0 = history(180, device['tau_fiber_s'])
                key = [dev, 81009, rf, temp, sign+1]
                rng = np.random.default_rng(np.random.SeedSequence(key+[99]))
                def sensor_read(sec):
                    return sensor['lsb_k']*np.rint((history(sec, sensor['lag_s'])+sensor['bias_k']+
                                         rng.normal(scale=sensor['noise_sd_k']))/sensor['lsb_k'])
                last, now = sensor_read(120), sensor_read(180)
                b = pilot.make_bank(c.plant, key+[0], 5)
                _, coeff, ant, _ = b[0]
                drive = np.sqrt(.001*10**(-95/10))*c.plant.channel[0]*coeff+np.sqrt(c.plant.noise_power)*ant[:,0,:]
                rss = 10*np.log10(np.sum(abs(drive)**2,axis=-1).mean()/.001)
                pre = responses(c, j0[None,:], f0, w0, [prev])
                for mode, state in pre.items():
                    wave = state.waveform(-95, b)[0]
                    obs = R.raw_observation(c.plant.sc, wave, rss, rf, now, now-last, prev)
                    features.append(dict(dev=dev, rf=rf, temp=temp, trend=sign, mode=mode,
                                         temp_read=obs[1], change=obs[2], prior_mA=prev, rss=obs[4],
                                         watts=obs[5], scatter=obs[6]))
                j_start = np.broadcast_to(j0, (len(ACTIONS),64))
                for step in (0, 1):
                    ma = ACTIONS[:,step]
                    for elapsed in (50, 150, 250):
                        absolute = 300*step+elapsed
                        j = advance(j_start,temp,0,SLOPE*(ma[:,None]-25),elapsed,tau)
                        f = advance(f0,temp,0,0,absolute,device['tau_fiber_s'])
                        w = advance(w0,temp,0,0,absolute,120)
                        states = responses(c,j,f,w,ma)
                        for batch in (0, 1):
                            bank = pilot.make_bank(c.plant,key+[absolute,batch],10)
                            for mode, state in states.items():
                                wave = state.waveform(-95, bank)
                                errs = pilot.demo.errors(c.plant.sc, wave, bank[0][0])
                                assert np.all((errs>=0)&(errs<=BITS))
                                if step==0:
                                    np.testing.assert_array_equal(errs[[0,2]],errs[[3,4]])
                                for (first,second),err in zip(ACTIONS,errs):
                                    rows.append(dict(dev=dev,rf=rf,temp=temp,trend=sign,mode=mode,
                                               first=first,second=second,t=absolute,batch=batch,
                                               errors=int(err),bits=BITS))
                    j_start = advance(j_start,temp,0,SLOPE*(ma[:,None]-25),300,tau)
    return rows, features


def write_csv(path, rows):
    with path.open('x') as fp:
        wr = csv.DictWriter(fp,fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


if __name__=='__main__':
    out = Path(sys.argv[1])
    out.mkdir(exist_ok=False)
    print('complex field FFT check', optical_check(), flush=True)
    spec, dev, _ = config(6100)
    c = Chain(dev,spec,16,0,np.zeros(64))
    j = np.full((1,64),25.)
    flat = responses(c,j,25.,25.,[32],flat=True)
    bank = pilot.make_bank(c.plant,[81009,9000],5)
    for s in flat.values():
        np.testing.assert_allclose(s.waveform(-95,bank),c.measured(j,25.,[32],-95,bank),rtol=1e-12,atol=1e-15)
    with ProcessPoolExecutor(max_workers=4) as pool:
        parts=list(pool.map(run,range(6100,6112)))
    rows = [r for p,_ in parts for r in p]
    features = [r for _,p in parts for r in p]
    assert len(rows)==28800 and len(features)==480
    write_csv(out/'counts.csv',rows)
    write_csv(out/'observations.csv',features)
    print(len(rows),'paired count rows;',len(features),'pre-action observations')
