import numpy as np
from .legacy import NativeControlEngine

OPTICAL_SAMPLE_RATE_HZ = 51.2e9


class ThermalEngine(NativeControlEngine):
    def __init__(self, cfg, branch_band_w, branch_dc_w, carrier_hz, pilots,
                 fixed_delay_s=None, fiber_delta_k=None, kappa_per_k=0.):
        super().__init__(cfg, branch_band_w, branch_dc_w, carrier_hz, pilots)
        delta = np.zeros(64) if fiber_delta_k is None else np.asarray(fiber_delta_k, float)
        fixed = np.zeros(64) if fixed_delay_s is None else np.asarray(fixed_delay_s, float)
        if delta.shape != (64,) or fixed.shape != (64,):
            raise ValueError('光纤温差和固定时延需要64路。')
        self.delay_drift = bool(kappa_per_k != 0 and np.any(delta != 0))
        self.extra_fixed_delay_s = fixed*kappa_per_k*delta
        self.code_delay_scale = 1+kappa_per_k*delta
        if not self.delay_drift:
            self.branch_phase = None
            return
        delays = (np.arange(77)[None, :]/OPTICAL_SAMPLE_RATE_HZ*self.code_delay_scale[:, None]
                  + self.extra_fixed_delay_s[:, None])
        self.branch_phase = np.exp(-2j*np.pi*delays[:, :, None]*self.rf_frequency_hz[None, None, :])
        phased = self.branch_band_w[:, None, :]*self.branch_phase
        self.symbol_table = (phased.reshape(-1, 255) @ self.extract.reshape(93, 255).T
                             ).reshape(64, 77, 3, 31)*self.current_factor
        for a in (self.branch_phase, self.symbol_table):
            a.setflags(write=False)

    def branch_delay_s(self, codes):
        c = np.asarray(codes)[:64]
        return c/OPTICAL_SAMPLE_RATE_HZ*self.code_delay_scale+self.extra_fixed_delay_s

    def _coefficients(self, state):
        if self.branch_phase is None:
            return super()._coefficients(state)
        c = state['codes']
        return self.current_factor*np.sum(self.branch_band_w*self.branch_phase[np.arange(64), c[:64]]
                                          * state['transmission'][:, None], axis=0)
