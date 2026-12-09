"""Thermal history and WDM detuning feasibility test for the existing no-pilot receiver."""
import json
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE.parent
sys.path.insert(0, str(SRC / 'data-generation'))
os.environ['MWP_LEGACY_ROOT'] = str(SRC / 'self-heating-pilot/legacy')
from no_pilot_bias_dataset import ORDER, SEED, errors, specification
from thermal_rx import blind_bias as receiver
from thermal_rx.legacy import rng_for
from thermal_rx.thermal import make_device

THERMAL_RESISTANCE = 75.9  # K/W; sensitivity scenario from the earlier pilot
HEAT_PER_AMP = 1.25        # incremental heating relative to 25 mA, in W/A
TAU = 120.                 # illustrative effective time constant in seconds
BUSINESS_WINDOWS = 12
BANDWIDTH = 50e9           # illustrative optical POWER FWHM; no target measurement


def heat_after(rise, ma, seconds):
    equilibrium = THERMAL_RESISTANCE * HEAT_PER_AMP * (ma - 25) / 1000
    return rise + (equilibrium - rise) * -np.expm1(-seconds / TAU)


def field(offset, bandwidth):
    if bandwidth is None:
        return np.ones_like(offset, dtype=float)
    return np.exp(-2 * np.log(2) * (offset / bandwidth)**2)


def verify_optical_beating():
    # Independent time-domain check of the carrier/sideband weighting.
    phase = 2*np.pi*np.arange(256)/256
    tone = np.exp(1j*phase)
    rf, delta, modulation = 16e9, -10e9, .01
    center, upper, lower = field(np.array([delta, delta+rf, delta-rf]), BANDWIDTH)
    optical = center + modulation/4*(upper*tone+lower*tone.conj())
    detected_amplitude = 2*abs(np.mean(np.abs(optical)**2*tone.conj()))
    np.testing.assert_allclose(detected_amplitude/modulation, center*(upper+lower)/2, atol=1e-13)


def filter_response(plant, base_kernel, details, detune, bandwidth):
    # Symmetric weak intensity modulation, no chirp, zero-phase optical filter.
    # Electrical response is the sum of the two carrier-sideband beat products.
    offset = detune[:, None]
    carrier = field(offset, bandwidth)
    upper = field(offset + plant.freq[None, :], bandwidth)
    lower = field(offset - plant.freq[None, :], bandwidth)
    rf_factor = carrier * (upper + lower) / 2
    transfer = base_kernel * rf_factor
    branch_dc = np.array([m['equilibrium']['optical_dc_w'] for m in details[1]])
    dc = 10**(-receiver.FIXED_LOSS_DB/10) * np.dot(branch_dc, carrier[:, 0]**2)
    m = receiver.APD_GAIN
    k = receiver.IONIZATION_RATIO
    excess = k*m + (1-k)*(2-1/m)
    shot = 2*receiver.ELECTRON_CHARGE_C*m*m*excess
    noise = receiver.DEMODULATOR_GAIN**2*plant.rx.cfg.df_hz * (
        receiver.THERMAL_PSD_A2_HZ + shot*(receiver.RESPONSIVITY_A_PER_W*dc+receiver.DARK_CURRENT_A))
    return transfer, np.sqrt(noise), carrier[:, 0]**2


def main():
    verify_optical_beating()
    device_id = int(ORDER[0])
    spec = specification()
    device = make_device(device_id, SEED, spec)
    plant = receiver.Plant(device, spec, 16)
    centers = np.array([r['optical_frequency_hz'] for r in plant.base])
    # Every branch starts on its own illustrative channel center at 25 C.
    temps = np.full(64, 25.)
    windows = [receiver.bank(plant.sc, rng_for(SEED, 37101, device_id, j), 20)
               for j in range(BUSINESS_WINDOWS)]
    bits = sum(w[0].size for w in windows)
    assert np.isclose(field(np.array([BANDWIDTH / 2]), BANDWIDTH)[0]**2, .5)
    assert bits == BUSINESS_WINDOWS * 7960
    rows = []
    rise = 0.
    history = [(0, 25), (0, 40), (60, 40), (120, 40), (300, 40),
               (300, 25), (360, 25), (600, 25)]
    last_time, last_current = history[0]
    for t, ma in history:
        rise = heat_after(rise, last_current, t - last_time)
        analytical = (heat_after(0, 40, t) if t <= 300 else
                      heat_after(heat_after(0, 40, 300), 25, t-300))
        assert abs(rise-analytical) < 1e-12
        last_time, last_current = t, ma
        kernel, original_noise, details = plant.response(temps+rise, temps, ma)
        nu = np.array([r['optical_frequency_hz'] for r in details[0]])
        delta = nu-centers
        # Adjacent optical carriers stay far enough apart in this common-temperature example.
        assert np.diff(np.sort(nu)).min() > 3.1*max(abs(plant.freq))
        cases = [('flat', delta, None), ('gaussian_centered', np.zeros(64), BANDWIDTH),
                 ('gaussian_detuned', delta, BANDWIDTH)]
        kernels, sigmas, dc_ratios = [], [], []
        for name, offset, bw in cases:
            wave, sigma, dc_trans = filter_response(plant, kernel, details, offset, bw)
            kernels.append(wave); sigmas.append(sigma); dc_ratios.append(float(np.median(dc_trans)))
        np.testing.assert_array_equal(kernels[0], kernel)
        np.testing.assert_allclose(sigmas[0], original_noise, rtol=2e-15, atol=0)
        if t == 0:
            np.testing.assert_array_equal(kernels[1], kernels[2])
            assert sigmas[1] == sigmas[2]
        counts = np.zeros(3, dtype='int64')
        for window in windows:
            spectra, _ = plant.waveforms(np.stack(kernels), np.array(sigmas), -95, window)
            counts += errors(plant.sc, spectra, window[0])
        rows.append(dict(time_s=t, ma=ma, rise_c=rise, median_detune_ghz=float(np.median(delta)/1e9),
                         median_carrier_power_transmission=dc_ratios[2], bits=bits,
                         errors={c[0]:int(v) for c,v in zip(cases, counts)}))
    result = dict(virtual_device=device_id, rf_ghz=16, power_dbm_per_element=-95,
                  nominal_plate_and_fiber_c=25, thermal_resistance_K_W=THERMAL_RESISTANCE,
                  heating_W_A=HEAT_PER_AMP, effective_tau_s=TAU,
                  wavelength_nm_per_K=device['dlambda_nm_per_k'], synthetic_power_fwhm_ghz=BANDWIDTH/1e9,
                  test='one training device; paired replay of identical bits and noise at each snapshot',
                  seed=SEED, stream=37101, windows=BUSINESS_WINDOWS, rows=rows)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
