import ctypes
import json
from functools import lru_cache

import numpy as np

from .legacy import NativeConfig, KB, cn, channel_at_offsets
from .receiver import VirtualReceiver
from .single_carrier import SingleCarrier, QPSK_POINTS, SYMBOLS
from .util import SOURCE
from baseline_common.controls import direction
from native_sim.control_engine import (APD_GAIN, DEMODULATOR_GAIN, RESPONSIVITY_A_PER_W,
    FIXED_LOSS_DB, IONIZATION_RATIO, DARK_CURRENT_A, ELECTRON_CHARGE_C, THERMAL_PSD_A2_HZ)


@lru_cache(maxsize=1)
def cma_library():
    lib = ctypes.CDLL(str(SOURCE/'_build'/'blind_bias_cma.so'))
    buf = np.ctypeslib.ndpointer(np.complex128, flags='C_CONTIGUOUS')
    lib.blind_cma.argtypes = [buf, ctypes.c_int, ctypes.c_int, buf]
    lib.blind_cma.restype = None
    return lib


def recover(sc, spectra):
    matched = spectra*sc.p
    cross = np.sum(matched[:, SYMBOLS:]*matched[:, :-SYMBOLS].conj())
    grid = np.arange(64)/64
    tau = grid[np.argmax(np.real(cross*np.exp(2j*np.pi*grid)))]
    spectrum = np.zeros((len(spectra), 2*SYMBOLS), complex)
    spectrum[:, sc.k % (2*SYMBOLS)] = matched*np.exp(2j*np.pi*sc.f*tau/sc.rs)
    sampled = np.fft.ifft(spectrum)*2*SYMBOLS
    rms = np.sqrt(np.mean(abs(sampled)**2))
    if not rms > 0:
        raise ValueError('合路波形为零')
    equalized = np.empty(len(spectra)*SYMBOLS, complex)
    cma_library().blind_cma(np.ascontiguousarray(sampled/rms), len(spectra), SYMBOLS, equalized)
    phases = (np.arange(32)/32-.5)*np.pi/2
    rotated = equalized.reshape(-1,40,1)*np.exp(-1j*phases)
    score = (abs(rotated.real)+abs(rotated.imag)).sum(axis=1)
    angle = np.unwrap(4*phases[score.argmax(1)])/4
    return (equalized.reshape(-1,40)*np.exp(-1j*angle[:,None])).reshape(spectra.shape[0],SYMBOLS)


def decisions(symbols):
    return ((np.floor(np.angle(symbols)/(np.pi/2)).astype(int)) % 4)


def error_count(symbols, bits):
    step = np.diff(decisions(symbols),axis=-1) % 4
    pairs = np.array([0,1,3,2])[step]
    decoded = np.stack((pairs//2,pairs % 2),axis=-1).reshape(bits.shape)
    return np.count_nonzero(decoded != bits)


def bank(sc, rng, frames):
    bits = rng.integers(0,2,(frames,2*(SYMBOLS-1)),dtype=np.int8)
    coeff = np.stack([sc.coefficients(sc.bits_to_symbols(b)) for b in bits])
    return bits, coeff, cn(rng,(frames,64,len(sc.k))), cn(rng,(frames,len(sc.k)))


class Plant:
    def __init__(self, device, spec, fc):
        env = json.loads((SOURCE/'parameters/environment.json').read_text())
        az, el = env['mean_az_deg'], env['mean_el_deg']
        env.update(angles_deg=[[az,el]],delays_s=[0.],pdp=[1.],alpha={'real':[1.],'imag':[0.]})
        cfg = NativeConfig()
        self.rx = VirtualReceiver(spec,env,[],fc*1e9,device,backend='cpu')
        self.base = self.rx.base_profile
        self.sc = SingleCarrier(cfg)
        self.channel = channel_at_offsets(env,cfg,fc*1e9)
        self.freq = fc*1e9 + self.sc.f
        geo = cfg.positions@direction(az,el)/299792458.
        self.codes = np.rint((geo-geo.min())*51.2e9).astype(int)
        if self.codes.max()>76:
            raise ValueError('固定几何校准超出延时范围')
        self.noise_power = KB*cfg.temperature_k*cfg.df_hz

    def response(self, laser, fiber, ma):
        rx = self.rx
        rx.base_profile = [dict(row,bias_current_a=ma/1000.) for row in self.base]
        ld,fd = rx.temperatures(laser,fiber)
        routes, models = rx.device_state(ld)
        delay = self.codes/51.2e9*(1+rx.kappa*fd)+rx.fixed_delay_s()*rx.kappa*fd
        weight = 10**(-FIXED_LOSS_DB/10)*np.exp(-2j*np.pi*delay[:,None]*self.freq)
        optic = np.stack([m['response'][:,1]*m['power_per_scaled_photon']*r['modulation_peak_current_a']
                          for m,r in zip(models,routes)])
        factor = DEMODULATOR_GAIN*APD_GAIN*RESPONSIVITY_A_PER_W
        dc = 10**(-FIXED_LOSS_DB/10)*sum(m['equilibrium']['optical_dc_w'] for m in models)
        excess = IONIZATION_RATIO*APD_GAIN+(1-IONIZATION_RATIO)*(2-1/APD_GAIN)
        shot = 2*ELECTRON_CHARGE_C*APD_GAIN**2*excess
        var = DEMODULATOR_GAIN**2*rx.cfg.df_hz*(THERMAL_PSD_A2_HZ+shot*(RESPONSIVITY_A_PER_W*dc+DARK_CURRENT_A))
        return weight*optic*factor, np.sqrt(var), (routes,models,weight,factor,dc)

    def waveforms(self, kernels, sigma, dbm, inputs):
        _,coeff,antenna,apd = inputs
        drive = np.sqrt(.001*10**(dbm/10))*self.channel[None]*coeff[:,None,:]
        drive += np.sqrt(self.noise_power)*antenna
        rss_dbm = 10*np.log10(np.sum(abs(drive[:,0,:])**2,axis=-1).mean()/.001)
        wave = 500*np.einsum('ark,frk->afk',kernels,drive,optimize=False)
        wave += sigma[:,None,None]*apd
        return wave,rss_dbm


def raw_observation(sc, spectrum, rss, fc, temperature, change, current):
    symbols = recover(sc,spectrum)
    normalized = symbols/np.sqrt(np.mean(abs(symbols)**2))
    scatter = np.min(abs(normalized[...,None]-QPSK_POINTS),axis=-1).mean()/np.sqrt(2)
    watts = 25*np.mean(np.sum(abs(spectrum)**2,axis=-1))
    return np.array([fc,temperature,change,current,rss,watts,scatter])
