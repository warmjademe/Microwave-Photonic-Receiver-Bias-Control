# Compact thermal-network sensitivity analysis

This experiment studies the effect of network size and training supervision under the original thermal baseline's current-budget mapping. It uses the same nine observation/configuration fields and temperature preprocessing as the released network. Board temperature passes through widths 16 and 32. The other eight channels map to 32 features. The sum passes through widths 64 and 32 and then a linear head. Both networks use the same train/validation/test devices, training traffic, 200 fixed epochs, Adam at 0.001, minibatches of 512, fixed batch ordering and seed 20261208. Training inputs determine min–max scaling of the eight channels. CPU inference uses one window at a time.

* **Single current.** A sigmoid output learns the lowest-index minimum-error current, normalized to [0, 1], by mean squared error. The requested current is the rounded prediction.
* **Per-current cost.** Sixteen linear outputs learn the BER differences to 36 mA, divided during training by a common training-set RMS. The lowest predicted cost supplies the request. The original baseline's validation-average translation and feasible-current clipping are applied to both variants. The two variants have 5,089 and 5,584 trainable parameters, respectively; the original thermal network has 30,699,265.

The validation process computes four mean current requests, one per hold period, from pre-decision observations. The test decision process uses these frozen means and the same block order and exact 36 mA budget as the original controller. The last process scores the locked currents against the same three traffic batches, using all 20 test receivers and 179,100,000 bits. The three timing passes repeat the same choices after warm-up on one pinned CPU core. The timer covers feature calculation, model inference, the rounded or minimum-cost request and the budget mapping. The archive contains per-window times and stdout-independent model, calibration and action hashes.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
for stage in train calibrate decide score; do
    python source-code/compact-temperature-diagnostic/run.py "$stage"
done
```

Outputs go to `work/compact_temperature`. Frozen weights, timings, paired measurements and table values from the study are in `results/compact_temperature/`.

| Variant | Pooled BER | EVM | Equivalent SNR | Mean CPU decision time |
| --- | ---: | ---: | ---: | ---: |
| Compact, single current | 1.2904% | 33.412% | 9.522 dB | 0.0789 ms |
| Compact, per-current costs | 1.4183% | 34.011% | 9.368 dB | 0.0393 ms |
| Original temperature-conditioned network | 1.2903% | 33.373% | 9.532 dB | 8.844 ms |
| BOLT | 1.2277% | 33.104% | 9.602 dB | 0.425 ms |

The compact single-current model made 254 more errors than the original thermal network. Its three per-pass mean times were 0.1219, 0.0785 and 0.0362 ms. BOLT made 112,316 fewer errors than this compact control, a 4.86% reduction (paired device-bootstrap 95% interval 2.10–8.10%). The sixteen-output variant used its curve to request the minimum, so the subsequent budget mapping received one current. The [shared-allocator experiment](../shared-allocator-diagnostic/README.md) separately evaluates the use of an entire curve during budget allocation.

The training set has 5,151 windows with several equal minimum-error currents. Of these, 249 include 25 mA among the minima. In 3,677 windows several currents produce zero errors, with 25 mA among them in 233 cases. The scalar target selects the lowest current among the actual tied minima in each window. All model choices in this diagnostic were fixed before scoring its test actions. A second complete training, validation and decision pass under the same seed reproduced all 2,500 compact-network decisions.
