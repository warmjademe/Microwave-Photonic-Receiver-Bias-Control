"""64 路前端：固定期望输入 → 逐路直调激光器（可带温度）→ 每路光强度 RF 系数。

计算方法与旧 hybrid_centered.hybrid_from_coefficients 完全相同（小信号核含有限帧
初态瞬变；预测状态偏移过大的支路回退到 RK4），只是把激光器参数表 profile 作为
显式输入，使每路可处于不同温度。代码逐行沿用旧实现，ΔT=0 时结果逐位一致。
"""
from pathlib import Path
import os
import numpy as np
from .legacy import (NativeConfig, route_transfer, bias_equilibrium, transmit_coefficients,
    channel_at_offsets, cn, KB, PHOTON_RELATIVE_BOUND, CARRIER_RELATIVE_BOUND,
    load_staged_clock, stage_samples)

_SOLVER = None
BUILD_ROOT = Path(os.environ.get('THERMAL_RX_BUILD', Path(__file__).resolve().parents[1]/'_build'))


def nonlinear_solver():
    """在本项目目录编译旧 RK4 核（精确子时刻版本）；不在旧目录写文件。"""
    global _SOLVER
    if _SOLVER is None:
        path = BUILD_ROOT/str(os.getpid())
        path.mkdir(parents=True, exist_ok=True)
        _SOLVER = load_staged_clock(path)
    return _SOLVER


def transfers(profile, carrier_hz, factor=2):
    cfg = NativeConfig()
    frequency = carrier_hz+cfg.band_offsets*cfg.df_hz
    return [route_transfer(r, frequency, cfg.sample_rate_hz*factor) for r in profile]


def from_positive_coefficients(coefficients, carrier_hz, cfg, profile, models, factor=2,
                               include_transient=True):
    """旧 linear_centered.from_positive_coefficients，profile/models 显式传入。"""
    coefficients = np.asarray(coefficients, complex)
    if coefficients.shape != (64, 255) or not np.all(np.isfinite(coefficients)):
        raise ValueError('需64×255有限正频系数。')
    count = cfg.sample_count*factor
    band = np.empty_like(coefficients); dc = np.empty(64)
    for k, (route, model) in enumerate(zip(profile, models)):
        current = route['modulation_peak_current_a']*coefficients[k]
        particular = model['response']*current[:, None]
        state_band = particular.copy()
        state_mean = model['state_bias'].copy()
        if include_transient:
            initial_current = route['bias_current_a']+2*current.real.sum()
            if initial_current <= 0: raise ValueError('初态电流非正。')
            initial = bias_equilibrium({**route, 'bias_current_a': initial_current})
            initial_state = np.array([initial['carriers_cm3']/1e18, initial['photons_cm3']/1e15])
            mismatch = initial_state-model['state_bias']-2*particular.real.sum(axis=0)
            beta = model['inverse_eigenvectors']@mismatch
            eigen = model['eigenvalues']; z = model['z']
            ratio = eigen[None, :]/z[:, None]
            amplitude = (eigen[None, :]/(count*(z[:, None]-eigen[None, :]))
                         *(1-ratio**count))*beta[None, :]
            state_band += amplitude@model['eigenvectors'].T
            mean_coeff = (eigen*(1-eigen**count)/(count*(1-eigen)))*beta
            state_mean += np.real(model['eigenvectors']@mean_coeff)
        band[k] = state_band[:, 1]*model['power_per_scaled_photon']
        dc[k] = state_mean[1]*model['power_per_scaled_photon']
    return band, dc


def stage_samples_cuda(values, carrier_hz, cfg, factor):
    """与 staged_clock.stage_samples 相同的带限输入采样，仅 FFT 放在 GPU（双精度）。"""
    import torch
    n = cfg.sample_count*factor*2
    bins = int(round(carrier_hz/cfg.df_hz))+cfg.band_offsets
    spectrum = torch.zeros(values.shape[:-1]+(n//2+1,), device='cuda', dtype=torch.complex128)
    spectrum[..., torch.as_tensor(bins, device='cuda')] = torch.as_tensor(values, device='cuda', dtype=torch.complex128)
    samples = (torch.fft.irfft(spectrum, n=n, dim=-1)*n).cpu().numpy()
    return np.concatenate([samples, samples[..., :1]], axis=-1)


def intensity_spectrum_cuda(intensity):
    import torch
    x = torch.as_tensor(intensity, device='cuda', dtype=torch.float64)
    return (torch.fft.rfft(x, dim=-1)/intensity.shape[-1]).cpu().numpy()


def hybrid(coefficients, carrier_hz, cfg, profile, models=None, backend='cpu'):
    """旧 hybrid_from_coefficients，profile 显式传入；返回 band, dc, details。

    backend='cpu' 与旧程序逐位一致；'cuda' 只把 RK4 支路的两次大 FFT 放到 GPU
    （与旧 gpu_fft_hybrid 同做法），RK4 积分仍在 CPU，差异为双精度舍入量级。
    """
    coefficients = np.asarray(coefficients, complex)
    models = transfers(profile, float(carrier_hz), 2) if models is None else models
    band, dc = from_positive_coefficients(coefficients, carrier_hz, cfg, profile, models,
                                          include_transient=True)
    bounds = np.asarray([2*np.sum(abs(m['response']*(p['modulation_peak_current_a']*c)[:, None]), axis=0)
                         / m['state_bias'] for m, p, c in zip(models, profile, coefficients)])
    selected = np.flatnonzero((bounds[:, 0] > CARRIER_RELATIVE_BOUND)
                              | (bounds[:, 1] > PHOTON_RELATIVE_BOUND))
    factor = 2; fs = cfg.sample_rate_hz*factor
    bins = int(round(carrier_hz/cfg.df_hz))+cfg.band_offsets
    align = np.exp(-2j*np.pi*(carrier_hz+cfg.band_offsets*cfg.df_hz)/fs)
    if len(selected):
        solver = nonlinear_solver()
        for start in range(0, len(selected), 8):
            indices = selected[start:start+8]
            if backend == 'cuda':
                stage = stage_samples_cuda(coefficients[indices], carrier_hz, cfg, factor)
            else:
                stage = stage_samples(coefficients[indices], carrier_hz, cfg, factor)
            field, _ = solver(stage, fs, [profile[i] for i in indices])
            intensity = abs(field)**2
            if backend == 'cuda':
                spectrum = intensity_spectrum_cuda(intensity)
            else:
                spectrum = np.fft.rfft(intensity, axis=-1)/intensity.shape[-1]
            band[indices] = spectrum[:, bins]*align[None, :]
            dc[indices] = spectrum[:, 0].real
    return band, dc, dict(nonlinear_routes=int(len(selected)), selected_routes=selected.tolist(),
        state_bound_max=bounds.max(0).tolist(), fft_backend=backend)


def signal_terms(environment, carrier_hz, pilots, payload, cfg):
    coeff = transmit_coefficients(pilots, payload, cfg)
    channel = channel_at_offsets(environment, cfg, carrier_hz)
    power = 1e-3*10**(float(environment['power_dbm'])/10)
    return coeff, channel, power


def noisy_drive(environment, carrier_hz, pilots, payload, rng, cfg):
    """与旧 approximate_cache 相同的表达式和随机数消耗顺序（290 K 天线热噪声）。"""
    coeff, channel, power = signal_terms(environment, carrier_hz, pilots, payload, cfg)
    clean = np.sqrt(power)*channel*coeff[None, :]
    noise = np.sqrt(KB*cfg.temperature_k*cfg.df_hz)*cn(rng, clean.shape)
    return 500*(clean+noise)


def clean_drive(environment, carrier_hz, pilots, payload, cfg):
    """与旧 clean_frame_engine 相同的表达式：无天线噪声的反事实输入。"""
    coeff, channel, power = signal_terms(environment, carrier_hz, pilots, payload, cfg)
    return 500*np.sqrt(power)*channel*coeff[None, :]


def antenna_noise_band_variance(profile, models, cfg):
    """线性小信号近似下，天线热噪声在每路光强度 RF 系数上的方差 [64,255]。"""
    per_bin = 500**2*KB*cfg.temperature_k*cfg.df_hz
    return np.stack([abs(m['response'][:, 1]*m['power_per_scaled_photon']*r['modulation_peak_current_a'])**2*per_bin
                     for r, m in zip(profile, models)])
