"""Optional extensions for the continuous, pilot-free receiver on Kemei."""
from copy import copy
from dataclasses import dataclass
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'continuous_bias_v1'))
from model import R, advance, pilot
from dataset import Trajectory, FRAMES, seeded


@dataclass(frozen=True)
class Settings:
    wdm_nm_per_K: float = 0.
    wdm_tau_s: float = 120.
    colored_rin_fraction: float = 0.
    extra_optical_loss_db: float = 0.
    detector: str = 'original'  # wu_loaded / wu_fixed are alternative receiver scenarios
    wu_k: float = .14          # sensitivity parameter, not measured for Wu's device A
    primary_dark_A: float = 4e-9

    def __post_init__(self):
        numbers = [self.wdm_nm_per_K, self.wdm_tau_s, self.colored_rin_fraction,
                   self.extra_optical_loss_db, self.wu_k, self.primary_dark_A]
        if not np.isfinite(numbers).all() or self.wdm_tau_s <= 0 or self.extra_optical_loss_db < 0:
            raise ValueError('Nonfinite setting, negative loss, or nonpositive thermal time constant')
        if not 0 <= self.colored_rin_fraction <= 1 or not 0 <= self.wu_k <= 1 or self.primary_dark_A < 0:
            raise ValueError('Invalid noise parameter')
        if self.detector not in ('original', 'wu_loaded', 'wu_fixed'):
            raise ValueError('Unknown detector')


def wu_response(power_W, frequency_Hz, loaded=True):
    """Wu et al., JLT 2025, Figs. 5a and 7a. Only interpolate within the measured power span."""
    power = np.asarray(power_W, dtype=float)
    freq = np.asarray(frequency_Hz, dtype=float)
    if (not np.isfinite(power).all() or not np.isfinite(freq).all()
        or np.any((power < 10e-6) | (power > 1e-3)) or np.any(abs(freq) > 40e9)):
        raise ValueError('Outside Wu reference domain: 10 uW to 1 mW, |f| up to 40 GHz')
    exponent = np.log(1.67/4.60) / np.log(100.)
    mean_R = 4.60 * (power/10e-6)**exponent if loaded else np.full_like(power, 4.60)
    bw = (16. + 9.*np.log(power/10e-6)/np.log(100.)) * 1e9 if loaded else np.full_like(power, 16e9)
    # I_DC=P R_DC. The local slope, and the normalized RF response, are distinct.
    # The fixed comparison retains the 10-uW DC responsivity and normalized bandwidth.
    local_R = (1.+exponent)*mean_R if loaded else mean_R.copy()
    pole = 1./(1.+1j*freq/bw[..., None])
    return mean_R, local_R, bw, pole


def excess(m, k):
    return k*m + (1-k)*(2-1/m)


def rin_scale(jac, freq_hz, fraction):
    """White floor plus a white carrier-drive term passed by the linearized laser rate equations."""
    det = np.linalg.det(jac)[:, None]
    damping = -np.trace(jac,axis1=1,axis2=2)[:, None]
    if np.any(det<=0) or np.any(damping<=0):
        raise ValueError('Unstable laser equilibrium')
    omega = 2*np.pi*freq_hz*1e-9  # the inherited Jacobians have units ns^-1
    transfer = det/(det-omega**2+1j*omega*damping)
    return np.sqrt((1-fraction)+fraction*np.abs(transfer)**2)


@dataclass
class Snapshot:
    chain: object
    k: np.ndarray
    sigma: np.ndarray
    rin: np.ndarray
    incident_W: np.ndarray
    dc_signal_A: np.ndarray

    def waveform(self, rf_dbm, bank):
        _, amplified, light = bank
        # Upstream RF noise and laser RIN pass through the new optical and detector responses.
        _, coeff, antenna, apd = amplified
        p = self.chain.plant
        drive = np.sqrt(.001*10**(rf_dbm/10))*p.channel[None]*coeff[:,None,:]
        drive += np.sqrt(p.noise_power)*antenna
        wave = 500*np.einsum('ark,frk->afk',self.k,drive,optimize=False)
        wave += self.sigma[:,None,:]*apd
        wave += np.einsum('ark,frk->afk',self.rin,light,optimize=False)
        return wave


def snapshot(base, junction_C, fiber_C, wdm_C, currents_mA, settings):
    currents = np.asarray(currents_mA)
    junction = np.asarray(junction_C)
    if junction.shape != (len(currents),64):
        raise ValueError('Each candidate requires its own vector of 64 junction temperatures')
    chain = copy(base)
    if settings.wdm_nm_per_K:
        wavelength = 299792458./base.centers
        shift = settings.wdm_nm_per_K*1e-9*(wdm_C-chain.plant.rx.t_ref)
        chain.centers = 299792458./(wavelength+shift)
    k, old_sigma, rin = chain.kernels(junction, fiber_C, currents)
    # The original noise kernel contains the exact filtered, combined DC optical power.
    # audit.py also reconstructs it directly from all 64 laser equilibria and filter transmissions.
    df = chain.plant.rx.cfg.df_hz
    m0 = R.APD_GAIN
    shot_factor = 2*R.ELECTRON_CHARGE_C*m0**2*excess(m0,R.IONIZATION_RATIO)
    old_psd = (old_sigma/R.DEMODULATOR_GAIN)**2/df
    dc_w = ((old_psd-R.THERMAL_PSD_A2_HZ)/shot_factor-R.DARK_CURRENT_A)/R.RESPONSIVITY_A_PER_W
    if np.any(dc_w < -1e-15):
        raise ValueError('Invalid negative incident optical power')
    transmission = 10**(-settings.extra_optical_loss_db/10.)
    dc_w = np.maximum(dc_w,0)*transmission
    k *= transmission
    rin *= transmission
    freq = chain.plant.freq
    if settings.colored_rin_fraction:
        for i,ma in enumerate(currents):
            _,_,(_,models,_,_,_) = chain.plant.response(junction[i],fiber_C,float(ma))
            jac = np.asarray([m['current_jacobian'] for m in models])
            rin[i] *= rin_scale(jac,freq,settings.colored_rin_fraction)
    if settings.detector == 'original':
        dc_a = R.RESPONSIVITY_A_PER_W*m0*dc_w
        if settings.extra_optical_loss_db:
            psd = R.THERMAL_PSD_A2_HZ + shot_factor*(dc_w*R.RESPONSIVITY_A_PER_W+R.DARK_CURRENT_A)
            sigma = R.DEMODULATOR_GAIN*np.sqrt(df*psd)[:,None]
        else:
            sigma = old_sigma[:,None]
    else:
        mean_R, small_R, _, pole = wu_response(dc_w,freq,settings.detector=='wu_loaded')
        dc_a = mean_R*dc_w
        relative_rf = small_R[:,None]*pole/(m0*R.RESPONSIVITY_A_PER_W)
        k *= relative_rf[:,None,:]
        rin = rin*relative_rf[:,None,:]
        primary_R = .33  # A/W, device A at punch-through, Wu Fig. 3(a)
        m = mean_R/primary_R
        shot = 2*R.ELECTRON_CHARGE_C*m**2*excess(m,settings.wu_k)*(primary_R*dc_w+settings.primary_dark_A)
        # Explicit noise approximation: avalanche noise shares the RF pole; post-detection thermal noise does not.
        psd = R.THERMAL_PSD_A2_HZ + shot[:,None]*np.abs(pole)**2
        sigma = R.DEMODULATOR_GAIN*np.sqrt(df*psd)
    return Snapshot(chain,k,sigma,rin,dc_w,dc_a)


class ImpairedTrajectory(Trajectory):
    """Seven existing pre-action features; the WDM has a separate thermal state."""
    def __init__(self, dev, episode, settings):
        super().__init__(dev,episode)
        self.settings = settings
        self.wdm_C = float(self.plate[0])

    def filter_temperature(self,index,sec):
        slope = (self.plate[index+1]-self.plate[index])/self.dt[index]
        return float(advance(self.wdm_C,self.plate[index],slope,0.,sec,self.settings.wdm_tau_s))

    def measure(self,index,sec,current,bank):
        junction,fiber,_ = self.state(index,sec,current)
        response = snapshot(self.chain(index),junction,fiber,self.filter_temperature(index,sec),current,self.settings)
        return response.waveform(self.p[index],bank)

    def observe(self,index):
        c = self.chain(index)
        bank = self.bank(index,0,5)
        wave = self.measure(index,0.,[self.prev],bank)
        _,coeff,antenna,_ = bank[0]
        drive = np.sqrt(.001*10**(self.p[index]/10))*c.plant.channel[0]*coeff+np.sqrt(c.plant.noise_power)*antenna[:,0,:]
        rss = 10*np.log10(np.sum(np.abs(drive)**2,axis=-1).mean()/.001)
        read = self.read(self.sensor,self.clock[index])
        return R.raw_observation(c.plant.sc,wave[0],rss,self.f[index],read,read-self.prior_read,self.prev)

    def score(self,index,acts):
        times = (np.arange(3)+seeded(16,self.dev,self.ep,index).random(3))*self.dt[index]/3
        counts = []
        for j,t in enumerate(times):
            bank = self.bank(index,j+1,FRAMES)
            wave = self.measure(index,t,acts,bank)
            counts.append(pilot.demo.errors(self.chain(index).plant.sc,wave,bank[0][0]))
        return times,np.array(counts,dtype=np.int16)

    def commit(self,index,action):
        self.wdm_C = self.filter_temperature(index,self.dt[index])
        super().commit(index,action)
