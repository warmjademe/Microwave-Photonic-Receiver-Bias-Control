# Matched-allocation comparison of per-current BER predictors

Three released baseline estimators return a predicted BER for every bias before selecting a current. The diagnostic supplies each vector to BOLT's frozen conditional budget allocator, using the same 90 receiver/hold blocks, order of observations, nine input fields, eight operating strata and 36 mA average in each block. For an original predicted BER fraction `p`, the cost passed to the allocator is `100 * (p[current] - p[36 mA])`, in percentage points. The original scale, weights and output shape are retained throughout. The allocator computes its ordinary curve-dependent correction and remaining budget for each method.

The detailed lookup table is fitted from the original 10,000 training windows. The DML surrogate uses the original two-layer LSTM and the released CPU input encoding. Its numerical weights and standardization constants are packaged in `models/dml_cost_weights.npz` (SHA-256 `6cc35ac56623f8e98008c29963609a10971c685cd9c5e2eca6e69842b652017e`), exported from the original `dml.pt` checkpoint (SHA-256 `a7d566e36c3a34272f7f3120553bc8ff8c07220459e612a6b715007d7616eb3c`). The GP uses its saved kernel, training support vectors and per-current scaling from `models/optical_gpr.npz`. All three estimators were originally trained on BER fractions. No test-based scaling, clipping or allocator refitting is applied. Direct current predictors such as the temperature-conditioned network provide one current per observation and have no native per-current BER curve.

Run with the release's Python fitting environment and CPU PyTorch:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
python source-code/shared-allocator-diagnostic/run.py decide
python source-code/shared-allocator-diagnostic/run.py score
```

The first process reads training costs and pre-decision test observations, writes the three cost vectors and the selected currents, and hashes the decisions. The second process verifies the hashes, checks the original requests, then looks up each frozen choice on the three shared test payloads. The work directory defaults to `work/shared_allocator`. Outputs distributed under `results/shared_allocator/` include a window-level table of all paired decisions, errors, squared error energies and denominators. Confidence intervals are paired device bootstrap percentiles, stratified by passband, using 10,000 resamples with seed 1279813. Each interval is an individual comparison.

| Per-current estimator | Original controller BER | Shared allocator BER | Shared allocator EVM | Equivalent SNR | BOLT relative error reduction vs. shared allocator (95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Multivariable LUT | 1.4917% | 1.4520% | 34.148% | 9.333 dB | 15.45% [12.09%, 18.84%] |
| DML surrogate | 1.4969% | 1.2891% | 33.377% | 9.531 dB | 4.77% [2.15%, 8.31%] |
| Optical GPR | 1.4329% | 1.4102% | 34.261% | 9.304 dB | 12.94% [9.15%, 16.89%] |

All 3,750 unconstrained requests matched their recorded CPU requests. Three DML requests differed by 1 mA from their original scoring-time requests. The matched-allocation comparisons use the CPU predictor for each window. The 13-baseline primary comparison uses the originally scored actions. BOLT's BER is 1.2277%; the frozen allocator parameters were selected using BOLT candidate curves on validation receivers. The comparison tests substitution of three existing curves into this particular allocator.
