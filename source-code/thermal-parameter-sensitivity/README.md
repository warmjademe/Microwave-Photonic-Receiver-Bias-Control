# Paired sensitivity of the thermal and optical model

Run the following command from the release root after installing the numerical dependencies and compiling the equalizer as described in the main README:

```sh
python source-code/thermal-parameter-sensitivity/thermal_parameters.py \
  --release . --out work/thermal_parameters --workers 4
```

The study uses the same ten simulated devices, fixed branch offsets, 16 GHz carrier, −89 dBm input, 50 GHz optical passband, 25 and 28 °C target plate temperatures, 32 and 40 mA actions, and three paired payload/noise batches as the spatial sensitivity analysis. It retains the 600 s hold and its 100, 300 and 500 s sample times. Each served batch contains 47,760 scored bits. Baseline code reproduces the archived 120 per-device, per-temperature, per-action, per-batch error counts before exporting the results.

- The nominal incremental steady-state thermal gain is 0.094875 K/mA relative to 25 mA. Two scenarios split the bias-induced temperature increment between a 1 ms fast branch and each laser's original 60–180 s slow branch, with 25%/75% and 50%/50% shares. The board-driven temperature uses the original slow response. Both thermal branches start at their 36 mA pre-step steady state. At constant plate temperature and current, each split converges to the same junction temperature as the reference. This is an assumed two-pole step response for effective self-heating. The payload observations sample the slow transient after the fast branch has settled.
- Two other scenarios retain the single pole and apply 0.75 or 1.25 times the nominal current-to-temperature gain throughout preconditioning and the hold. The laser coefficient scenario changes 100 to 90 pm/K, and the arrayed-waveguide grating scenario changes 8.2 to 11 pm/K. Only one factor changes in each comparison.
- A threshold-law scenario replaces the reference exponential temperature coefficient with a piecewise log-linear interpolation of three digitized threshold-current values from Fig. 4 of Li et al., stored under `source-code/data-generation/frozen/source-code/data-generation/parameters/digitized/digitized_curves.json`. The currents are 13.9048, 18.5229 and 20.8267 mA at 25, 35 and 45 °C. The alternative preserves each receiver laser's nominal threshold at 25 °C and the relative variation of its log-slope. The efficiency model remains unchanged. At the nominal slope the threshold ratio at 35 vs. 25 °C changes from 1.173 to 1.332. This checks model-form sensitivity using a comparable laser.
- `results/physics/thermal_parameters/counts.csv.gz` contains integer errors, denominator and the simulated junction-temperature range. `by_device.csv` contains the paired four BERs in percent. `summary.csv` reports means across all ten devices and the number with four three-batch BERs at or below 5%. A reversal requires lower BER at 40 mA at 25 °C and at 32 mA at 28 °C. A strict reversal also requires that direction in every batch and a mean gap of at least 0.1 percentage points at each temperature. Reversal counts include only devices meeting all four BER limits.

The device constants, fast shares, thermal perturbations and alternative filter slope characterize explicit model assumptions. These targeted comparisons do not estimate a particular package's thermal poles or transfer coefficients.
