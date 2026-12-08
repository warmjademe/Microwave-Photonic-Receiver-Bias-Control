# Microwave photonic receiver bias control

This repository contains simulated data, a two-component controller, and offline scoring code for a 64-channel microwave photonic receiver operating without pilots. All directly modulated lasers share one bias setting. The scientific question is whether observations made **before** a current change identify a bias that reduces bit errors during the next holding interval. The reference receive architecture is described by [Wang et al., Acta Photonica Sinica](https://doi.org/10.3788/gzxb20265503.0355110).

## Data

- `data/fixed_grid/{train,validation,test}` contains the original counts from the four-duration temperature grid, **including windows where all 16 currents fail**. The 200 device files cover 10,400 starting conditions and 41,600 condition–duration windows. Use this grid as the denominator for coverage.
- `data/four_holds/{train,validation,test}` contains the filtered and replenished control dataset across 16–50 °C. There are 28,800, 3,600 and 3,600 windows from 160, 20 and 20 devices, respectively. Every window has all 16 candidate outcomes. A window qualifies when at least one current yields at most 2,388 errors in 47,760 scored bits. The action files contain 460,800 training, 57,600 validation and 57,600 test rows. A single row is a current candidate, not an independent receiver. `coverage.csv` separates the original grid and supplementary sampling.
- `data/two_holds/{train,validation,test}` contains the earlier paired 120 s / 600 s comparison cohort. It includes windows above the 5% threshold. The matched-current validation comparison in the introduction uses this cohort. The two cohorts use the same device partition and serve different analyses.
- `results/per_device_counts.csv` gives the independent temperature–current mechanism study. `matched_validation_choices.csv` records one selected bias per method per validation window. `validation_wave_metrics.csv` and `validation_paired_differences.csv` contain the corresponding summary metrics. The full selected model is `v5_full`, the multivariable lookup comparator is `cost_table`, and the matched operating point is `matched_lut36`.

The seven pre-decision fields are RF carrier (GHz), board temperature (°C), 60 s temperature change (K), current setting (mA), estimated reference-channel RF input (dBm), combined traffic power (W), and blind constellation scatter. Optical passband width (GHz; 0 encodes an ideal all-pass response) and requested hold time (s) are known settings. Action labels use the stored transmit bits **offline**. At each window, columns `candidate_mA`, `errors` and `bits` describe the outcome if that bias were applied. The current set is 25 through 40 mA inclusive. Ordinary traffic is used for reception and observation. Split by device when fitting or selecting a model. Send only the observation columns and known settings to a deployed policy.

For fixed-grid NPZ files, `device` and `ids` identify the receiver and starting state. `conditions` contains RF carrier, target and initial board temperature, previous and current bias, injected RF power and a reserved zero field. `obs` contains the seven pre-decision fields in the order above. `counts[state,time,batch,current]` stores bit errors for each 3,980-bit batch. For a hold of length h, take the four batches at each of h/6, h/2 and 5h/6 (integer seconds). All candidates in a window share the transmit bits and underlying noise draws. `sampling_index.csv.gz` in the four-hold release records the sampling history, including latent simulation settings, for auditing. It is stored separately from controller inputs.

## Reproduce reported numbers

From the repository root:

```sh
python3 tools/replay.py
python3 -m pip install numpy
python3 tools/audit_grid.py
```

The first script uses the Python standard library. It joins the validation choices to the bit-error records, checks the number of scored windows, and counts the devices exhibiting the reported reversal. The second reproduces the 18,935 feasible windows and 3,855 windows where only some currents pass. File integrity can be checked with `sha256sum -c SHA256SUMS` on Linux or `shasum -a 256 -c SHA256SUMS` on macOS.

## Train and select bias

```sh
python3 -m pip install -r requirements.txt
python3 src/controller.py data/four_holds --split validation
```

This entry point uses the training split only to fit the two components. A feature Transformer predicts the relative error cost of 16 current settings. A local correction uses pre-decision traffic measurements and out-of-fold residuals from training devices. The example chooses the minimum predicted cost without an average-current constraint. To reproduce the historical **matched-current** comparison use the frozen selections in `tools/replay.py`. A CUDA-enabled PyTorch installation is required to refit the released model. The experimental environment used PyTorch 2.7.0, NumPy 1.26.0 and SciPy 1.15.3.

## License

The original analysis and control code is released under the [MIT License](LICENSE). The simulated data and results in `data/` and `results/` are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Attribute the repository and identify the dataset directory and Git commit when reusing the data.
