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
    return np.array([bias_equilibrium({**route, 'bias_current_a': float(i)})['optical_dc_w']
                     for i in currents_a])


def extract_ith_se(route, low_a=None, high_a=None):
    ith = threshold_terms(route)['threshold_current_a']
    low_a = 1.6*ith if low_a is None else low_a
    high_a = 2.4*ith if high_a is None else high_a
    currents = np.linspace(low_a, high_a, 9)
    slope, intercept = np.polyfit(currents, pi_curve(route, currents), 1)
    return float(-intercept/slope), float(slope)
