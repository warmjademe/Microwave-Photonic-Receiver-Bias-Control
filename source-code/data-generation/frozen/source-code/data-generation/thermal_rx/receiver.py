"""虚拟接收机：给定某一时刻的器件温度，生成带噪测量帧和无噪真值响应。"""
import numpy as np
from .legacy import NativeConfig, load_profile
from .laser_thermal import profile_at
from .frontend import transfers, hybrid, noisy_drive, clean_drive, antenna_noise_band_variance
from .engine import ThermalEngine

C0 = 299792458.0


class VirtualReceiver:
    def __init__(self, spec, environment, pilots, carrier_hz, device=None, backend=None):
        self.cfg = NativeConfig(); self.spec = spec
        self.backend = spec.get('fft_backend', 'cpu') if backend is None else backend
        self.environment = environment; self.pilots = np.asarray(pilots)
        self.carrier_hz = float(carrier_hz); self.device = device
        self.base_profile = load_profile()
        self.kappa = spec['fiber']['tcd_ps_per_km_k']/(spec['fiber']['group_index']/C0*1e3*1e12)
        self.t_ref = spec['reference_temperature_c']

    def temperatures(self, laser_c=None, fiber_c=None, laser_drift=True, delay_drift=True):
        """返回相对 T_ref 的温差；关闭某项温漂时该项温差置零。"""
        laser = np.zeros(64) if (laser_c is None or not laser_drift) else np.asarray(laser_c)-self.t_ref
        fiber = np.zeros(64) if (fiber_c is None or not delay_drift) else np.asarray(fiber_c)-self.t_ref
        return laser, fiber

    def device_state(self, laser_delta):
        d = self.device
        if d is None or not np.any(laser_delta):
            profile = self.base_profile
        else:
            profile = profile_at(self.base_profile, laser_delta, d['t0_k'], d['t1_k'], d['dlambda_nm_per_k'])
        return profile, transfers(profile, self.carrier_hz, 2)

    def fixed_delay_s(self):
        if self.device is None: return np.zeros(64)
        return np.asarray(self.device['fiber_length_m'])*self.spec['fiber']['group_index']/C0

    def engine(self, drive, profile, models, fiber_delta):
        band, dc, details = hybrid(drive, self.carrier_hz, self.cfg, profile, models, self.backend)
        engine = ThermalEngine(self.cfg, band, dc, self.carrier_hz, self.pilots,
                               self.fixed_delay_s(), fiber_delta, self.kappa)
        engine.simulation_details = details
        return engine

    def noisy_engine(self, payload, rng, profile, models, fiber_delta):
        drive = noisy_drive(self.environment, self.carrier_hz, self.pilots, payload, rng, self.cfg)
        return self.engine(drive, profile, models, fiber_delta)

    def clean_engine(self, payload, profile, models, fiber_delta):
        drive = clean_drive(self.environment, self.carrier_hz, self.pilots, payload, self.cfg)
        return self.engine(drive, profile, models, fiber_delta)

    def antenna_variance(self, profile, models):
        return antenna_noise_band_variance(profile, models, self.cfg)
