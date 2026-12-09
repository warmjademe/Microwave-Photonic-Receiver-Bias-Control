"""虚拟设备与温度历程：升温、保温、降温；区分仿真器内部温度与可读传感器。

热链路：环境温度程序 → 激光器安装板（一阶滞后 τ_plate）→ 每个激光器管壳/结
（一阶滞后 τ_n，加随温升成比例的板上空间梯度）；光纤延时模块另有滞后 τ_fiber。
可读温度只有两个板载数字传感器（激光器板、延时模块），带滞后、固定偏差、噪声和量化。
结温、逐路光纤温度和器件系数都属于仿真器内部真值。
"""
import numpy as np
from .legacy import NativeConfig, rng_for

STREAM_DEVICE = 11
STREAM_SENSOR = 12


def lag(signal, dt, tau, initial):
    out = np.empty_like(signal, dtype=float)
    a = 1-np.exp(-dt/np.asarray(tau, float))
    y = np.asarray(initial, float).copy()
    for i, x in enumerate(signal):
        y = y+a*(x-y)
        out[i] = y
    return out


def program(device, t):
    """分段线性环境温度：起始保持、升温、保温、降温、结束保持（°C）。"""
    p = device['program']
    knots_t = np.cumsum([0, p['hold_start_s'], p['ramp_up_s'], p['soak_s'], p['ramp_down_s'], p['hold_end_s']])
    knots_y = [p['start_c'], p['start_c'], p['peak_c'], p['peak_c'], p['end_c'], p['end_c']]
    return np.interp(t, knots_t, knots_y)


def make_device(index, master_seed, spec):
    """按主种子和设备序号生成一台虚拟接收机的全部内部参数。"""
    rng = rng_for(master_seed, STREAM_DEVICE, index)
    s = spec['device_sampling']; lz = spec['laser']
    start = rng.uniform(*s['start_c']); peak = rng.uniform(*s['peak_c'])
    end = rng.uniform(*s['end_c'])
    up = rng.uniform(*s['ramp_up_k_per_min']); down = rng.uniform(*s['ramp_down_k_per_min'])
    prog = dict(start_c=start, peak_c=peak, end_c=end, hold_start_s=s['hold_start_s'],
                ramp_up_s=(peak-start)/up*60, soak_s=rng.uniform(*s['soak_s']),
                ramp_down_s=(peak-end)/down*60, hold_end_s=s['hold_end_s'],
                ramp_up_k_per_min=up, ramp_down_k_per_min=down)
    cfg = NativeConfig(); pos = cfg.positions[:, :2]/np.max(abs(cfg.positions[:, :2]))
    gradient = (rng.normal(0, s['gradient_slope_sd'], 2)@pos.T
                + rng.normal(0, s['gradient_random_sd'], 64))
    t0 = lz['t0_k']*np.exp(s['t0_log_sd']*rng.standard_normal(64))
    t1 = lz['t1_k']*np.exp(s['t1_log_sd']*rng.standard_normal(64))
    fiber_len = s['fiber_length_m']+rng.uniform(-1, 1, 64)*s['fiber_length_tolerance_m']
    fiber_spread = rng.normal(0, s['fiber_gradient_sd'], 64)
    sensors = {name: dict(lag_s=v['lag_s'], bias_k=float(rng.normal(0, v['bias_sd_k'])),
                          noise_sd_k=v['noise_sd_k'], lsb_k=v['lsb_k'])
               for name, v in spec['sensors'].items()}
    return dict(index=int(index), master_seed=int(master_seed), program=prog,
        tau_plate_s=float(rng.uniform(*s['tau_plate_s'])),
        tau_laser_s=rng.uniform(*s['tau_laser_s'], 64), gradient=gradient,
        tau_fiber_s=float(rng.uniform(*s['tau_fiber_s'])), fiber_gradient=fiber_spread,
        t0_k=t0, t1_k=t1, dlambda_nm_per_k=lz['dlambda_nm_per_k'],
        fiber_length_m=fiber_len, sensors=sensors,
        duration_s=float(sum(prog[k] for k in ['hold_start_s', 'ramp_up_s', 'soak_s', 'ramp_down_s', 'hold_end_s'])))


def history(device, spec, dt=1.0):
    """1 s 内部步长积分热链路，在采样时刻取出；返回真值与可读传感器。"""
    step = spec['sample_interval_s']
    t = np.arange(0, device['duration_s']+dt/2, dt)
    ambient = program(device, t); start = device['program']['start_c']
    plate = lag(ambient, dt, device['tau_plate_s'], start)
    case = lag(np.repeat(plate[:, None], 64, 1), dt, device['tau_laser_s'], np.full(64, start))
    laser = case+device['gradient'][None, :]*(case-start)
    module = lag(plate, dt, device['tau_fiber_s'], start)
    fiber = module[:, None]+device['fiber_gradient'][None, :]*(module[:, None]-start)
    sample_t = np.arange(0, device['duration_s']+1e-9, step)
    index = np.rint(sample_t/dt).astype(int)
    readings = {}
    rng = rng_for(device['master_seed'], STREAM_SENSOR, device['index'])
    for name, source in [('laser_plate', plate), ('delay_module', module)]:
        sp = device['sensors'][name]
        seen = lag(source, dt, sp['lag_s'], start)[index]
        raw = seen+sp['bias_k']+rng.normal(0, sp['noise_sd_k'], len(index))
        readings[name] = np.round(raw/sp['lsb_k'])*sp['lsb_k']
    phase = np.select([sample_t < device['program']['hold_start_s'],
                       sample_t < device['program']['hold_start_s']+device['program']['ramp_up_s'],
                       sample_t < device['program']['hold_start_s']+device['program']['ramp_up_s']+device['program']['soak_s'],
                       sample_t < device['duration_s']-device['program']['hold_end_s']],
                      [0, 1, 2, 3], 4)
    return dict(time_s=sample_t, ambient_c=ambient[index], plate_c=plate[index],
                laser_junction_c=laser[index], fiber_c=fiber[index], module_c=module[index],
                sensor_c=np.stack([readings['laser_plate'], readings['delay_module']], -1),
                phase=phase.astype(np.int8))


PHASE_NAMES = ['hold_start', 'ramp_up', 'soak', 'ramp_down', 'hold_end']
