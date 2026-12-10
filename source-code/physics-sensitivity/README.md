# Receiver sensitivity to wavelength offsets and thermal dynamics

This paired numerical study uses the ten simulated test receivers with a 50 GHz optical passband. Each receives the same 16 GHz, −89 dBm input waveform at 32 and 40 mA. Before each step, the preconditioning routine raises the plate temperature by 2 °C and uses 36 mA. The target plate temperatures are 25 and 28 °C. Payload and noise realizations are shared across currents, temperature targets and model variants within each receiver. Three payload batches are scored separately over a 600 s hold.

Run from the root of the public release after installing its numerical dependencies and compiling the blind equalizer as described in the top-level README:

```sh
python source-code/physics-sensitivity/sensitivity.py --release . \
  --reference results/rq5/passband_control_all.csv.gz \
  --out work/physics_sensitivity --workers 4
```

The published records are in `results/physics/sensitivity/`. The script checks the 120 reference bit-error counts (10 devices × 2 temperatures × 2 currents × 3 batches) before writing the output CSVs.

- `protocol.json` identifies devices, settings, seeds and hashes. Under the original spatial model, all 64 optical branches in a device share its sampled static offset. For the independent replacement, each branch draws its own offset uniformly over ±0.04 nm. The mixed replacement preserves the same uniform marginal distribution with a latent Gaussian correlation of 0.5 between branches. The additive variant retains the original device offset and adds independent branch offsets uniformly over ±0.02 nm. Its total offset range can reach ±0.06 nm. Three seeded draws per spatial variant assess sensitivity to the offsets of these same ten devices.
- `counts.csv.gz` gives the number of erroneous and evaluated bits per device, batch, and temperature. The default time grid uses the midpoints of three equal intervals over the hold. The nine-point variant uses the midpoints of nine intervals and reuses the same bits and noise within each of the three original intervals. The resulting threefold number of bit evaluations represents finer temporal integration with the same payload draws. The two thermal variants change only the 64 laser thermal time constants, by factors of 0.5 and 2, throughout preconditioning and the hold.
- `by_device.csv` reports BER in percent, averaged over the three batches per temperature and current. `meets5` requires all four BER values to be at most 5%. A reversal requires lower BER at 40 mA at 25 °C and lower BER at 32 mA at 28 °C. A strict reversal requires the stated direction in each batch and an absolute mean difference of at least 0.1 percentage points at each temperature.
- `summary.csv` reports the device-average BER (percent), and the numbers of devices meeting the four BER limits, meeting those limits and exhibiting a reversal, and meeting those limits and exhibiting a strict reversal. Each count has a denominator of ten devices. The three offset draws are repeated observations on these devices.

With the original shared offsets, six devices exhibited a reversal within the 5% range and one met the strict criterion. Replacing the offsets with independent draws yielded 4, 7 and 5 reversals, with no strict reversal. Adding smaller independent offsets yielded 7, 6 and 7 reversals, with one strict reversal in each draw. Halving the time constants yielded nine reversals, and doubling them yielded one. These comparisons describe sensitivity of this simulated operating point to its device-model assumptions.
