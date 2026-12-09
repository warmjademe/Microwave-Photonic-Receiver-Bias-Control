"""在旧 NativeControlEngine 上加入逐路光纤延时温漂；合路与 APD 噪声不变。

每路光路由固定光纤（尾纤、跳线等，群时延 τ_fix,n）和所选离散延时段（code·Δ）组成。
光纤温度相对 T_ref 变化 ΔT_f,n 时，群时延按热延时系数 κ（1/K）变化：
    τ_n = (τ_fix,n + code·Δ)·(1 + κ·ΔT_f,n)
旧模型中 τ_fix 对所有支路相同、只产生公共时延，因此不出现；温漂只保留相对参考
温度的增量 τ_fix,n·κ·ΔT_f,n 和码相关项 code·Δ·κ·ΔT_f,n。
所有支路 ΔT_f 为 0 时不做任何改写，直接是旧引擎。
"""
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
        """当前码下每路实际时延（不含所有支路共有的固定时延）。"""
        c = np.asarray(codes)[:64]
        return c/OPTICAL_SAMPLE_RATE_HZ*self.code_delay_scale+self.extra_fixed_delay_s

    def _coefficients(self, state):
        if self.branch_phase is None:
            return super()._coefficients(state)
        c = state['codes']
        return self.current_factor*np.sum(self.branch_band_w*self.branch_phase[np.arange(64), c[:64]]
                                          * state['transmission'][:, None], axis=0)
