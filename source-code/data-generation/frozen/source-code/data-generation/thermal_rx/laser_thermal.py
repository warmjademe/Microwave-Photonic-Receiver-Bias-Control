"""直调 DFB 激光器的温度依赖：把厂家/文献式的 Ith(T)、斜率效率(T) 映射到旧速率方程。

旧模型的 64 路参数（OSD 导出）视为参考温度 T_ref 下的器件。温度只改变：
  1) 载流子寿命 τ_n（代表随温度增强的俄歇等非辐射复合）：阈值载流子密度 N_th 由
     增益=损耗钳定、与 τ_n 无关，故 I_th = qV·N_th/τ_n，取 τ_n(T)=τ_n(T_ref)·exp(-(T-T_ref)/T0)
     即得 I_th(T) = I_th(T_ref)·exp((T-T_ref)/T0)。（改 N_tr 无法实现降温方向：该组参数中
     N_tr 只占 N_th 的约 8%。）
  2) 外量子效率 η：使斜率效率满足 SE(T) = SE(T_ref)·exp(-(T-T_ref)/T1)；
  3) 光载频：ν(T) = ν_ref - (c/λ²)·(dλ/dT)·(T-T_ref)，只用于光子能量和光载波间隔核查。
偏置电流保持旧值 25 mA（恒流驱动，不模拟自动功率控制）。直流功率、弛豫振荡频率、
小信号幅相响应和啁啾都由速率方程自然得到；不另外乘一个"温度功率系数"。
ΔT = 0 时返回原 route 对象本身，保证关闭温漂时与旧程序逐位一致。
"""
import copy
import numpy as np
from .legacy import bias_equilibrium

Q = 1.602176634e-19
C0 = 299792458.0


def threshold_terms(route):
    p = route['physical']
    gain = p['group_velocity_cm_s']*p['differential_gain_cm2']
    clamp = 1/(p['mode_confinement_factor']*gain*p['photon_lifetime_s'])
    nth = p['transparency_density_cm_neg3']+clamp
    ith = Q*p['active_volume_cm3']*nth/p['carrier_lifetime_s']
    return dict(threshold_density_cm3=nth, loss_clamp_cm3=clamp, threshold_current_a=ith)


def route_at(route, delta_k, t0_k, t1_k, dlambda_nm_per_k):
    """返回温差 delta_k 时的 route 副本；delta_k 为结温减 T_ref（K）。"""
    if delta_k == 0:
        return route
    if not (np.isfinite(delta_k) and t0_k > 0 and t1_k > 0):
        raise ValueError('温度或特征温度无效。')
    out = copy.deepcopy(route)
    p = out['physical']
    p['carrier_lifetime_s'] = route['physical']['carrier_lifetime_s']*np.exp(-delta_k/t0_k)
    p['quantum_efficiency'] = route['physical']['quantum_efficiency']*np.exp(-delta_k/t1_k)
    wavelength = C0/route['optical_frequency_hz']
    out['optical_frequency_hz'] = route['optical_frequency_hz']-C0/wavelength**2*dlambda_nm_per_k*1e-9*delta_k
    if threshold_terms(out)['threshold_current_a'] >= out['bias_current_a']:
        raise ValueError('该温度下偏置电流已低于阈值，超出本模型工作区。')
    return out


def profile_at(profile, delta_k, t0_k, t1_k, dlambda_nm_per_k):
    delta_k = np.asarray(delta_k, float)
    return [route_at(r, float(d), float(a), float(b), float(dlambda_nm_per_k))
            for r, d, a, b in zip(profile, delta_k, np.broadcast_to(t0_k, delta_k.shape),
                                  np.broadcast_to(t1_k, delta_k.shape))]


def pi_curve(route, currents_a):
    """速率方程稳态的 P–I 曲线（W），用于从模型中重新提取 Ith 和 SE 作自检。"""
    return np.array([bias_equilibrium({**route, 'bias_current_a': float(i)})['optical_dc_w']
                     for i in currents_a])


def extract_ith_se(route, low_a=None, high_a=None):
    """在阈上线性段拟合 P=SE·(I-Ith)。默认取模型阈值的 1.6–2.4 倍。"""
    ith = threshold_terms(route)['threshold_current_a']
    low_a = 1.6*ith if low_a is None else low_a
    high_a = 2.4*ith if high_a is None else high_a
    currents = np.linspace(low_a, high_a, 9)
    slope, intercept = np.polyfit(currents, pi_curve(route, currents), 1)
    return float(-intercept/slope), float(slope)
