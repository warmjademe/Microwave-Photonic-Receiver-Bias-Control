# Bias control on continuous operating trajectories

This diagnostic asks whether the ranking of two frozen controllers changes when their own actions affect their next observations through residual heat. It uses the same receiver equations, BOLT configuration, temperature-conditioned network and budget rules as the paired-window study. All trajectory and bitstream identifiers are new.

## Conditions and pairing

- The device generator draws 20 new receivers with IDs 920400–920419. The original 200 receivers have IDs 81200–81399. Optical bandwidths follow the original proportions with ten 50 GHz, four 75 GHz, four 100 GHz and two all-pass receivers. Within each bandwidth group, equal numbers of receivers operate at 8 and 16 GHz. Frequencies stay fixed within a device. Initial relative laser–filter offset is uniform on [−0.04, 0.04] nm.
- Each device follows two eight-window trajectories. Windows within a trajectory last either 120 or 600 seconds. The two trajectories start independently from the same thermal equilibrium under 36 mA. Their prescribed plate temperatures have equal window-boundary values, with a device-specific random-phase sinusoid between 24 and 30 °C and linear ramps inside each window. Applied RF power is constant within a window and follows a second randomly phased sinusoid with bounded jitter (−94.75 to −89.25 dBm). Device seed, domains, trajectory lengths and controller configurations are specified directly in the script. All windows enter the comparison, including windows exceeding the 5% BER target.
- The continuous run carries each policy's 64 laser-junction temperatures, 64 delay-path temperatures, and filter temperature forward. Each trial shares its plate and input-power trajectories, device parameters, applied noise draws and transmitted bits across the three policies. At each decision the receiver produces new waveform features using the current and temperature state reached by that policy. The controller sees the same pre-action feature definitions as in the main study. Each policy spends exactly 288 mA summed over eight equal-duration windows, equivalent to an average of 36 mA for that entire trajectory.
- A matched intervention computes a reference thermal trajectory under constant 36 mA. At each window start all policies are assigned those reference temperatures. The optical response and waveform still use the policy's last applied current as the pre-decision electrical bias. After selection, the receiver evolves under the chosen current during that window. Resetting temperature is a numerical intervention that isolates cross-window thermal history.
- Within each window, scoring samples the receiver at one-sixth, one-half and five-sixths of the hold. At each sample the four ten-frame banks supply a total of 15,920 payload bits, for 47,760 bits per window. The pre-decision waveform has its own independent bank. The data cover 320 paired windows, 40 trajectories and 15,283,200 bits per policy per thermal-history condition. Each reported interval resamples 20 paired devices with replacement 20,000 times.

## Reproduce

Install the project's CPU dependencies and obtain the numerical weights linked from the root README. From the repository root run

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
python source-code/closed-loop/closed_loop.py --weights work/baseline-neural-weights.npz --out work/continuous_loop --history policy
python source-code/closed-loop/closed_loop.py --weights work/baseline-neural-weights.npz --out work/continuous_loop/common36 --history common36
python source-code/closed-loop/compare_histories.py work/continuous_loop
```

The experiment runner also accepts the original trusted network checkpoint at a path ending in `models/nakai.pt`. The diagnostic used that checkpoint. Its requests for all 1,250 archived test windows matched the raw requests in `results/timing/run_1`. Inference uses CPU with frozen network weights. Parallel workers process different devices. The two history arms use identical seed namespaces.

## Outcomes

| Thermal history at decision | BOLT BER | Temperature-conditioned network BER | Fixed 36 mA BER | Errors avoided by BOLT versus network |
|---|---:|---:|---:|---:|
| Carry each policy's heat | 3.2561% | 3.2395% | 3.1335% | −2,542 |
| Reset to common 36 mA heat | 3.1403% | 3.2771% | 3.1335% | +20,906 |

With heat carryover BOLT incurred 15,384 more errors than the network on the 120-second trajectories and avoided 12,842 errors on the 600-second trajectories. The net relative error reduction was −0.51% (paired device bootstrap 95% interval −8.79% to 8.48%). With common initial temperatures at every decision the net relative reduction was 4.17% (−2.20% to 10.10%). Switching from the common reset to each policy's own heat decreased BOLT's BER advantage over the network by 0.1534 percentage points (95% interval for the paired change −0.3696 to 0.0340 percentage points). The direction varied over the simulated trajectories.

## Files and checks

`results/continuous_loop/windows.csv.gz` stores pre-action measurements, previous and selected current, budget and per-time-point error counts. The array `states` in `thermal_state.npz` follows the identical row order: axis 1 contains the start and end states and axis 2 contains 64 laser, 64 delay-path and one filter temperature in °C. `common36/` repeats this layout for the matched intervention. The script asserts exact continuity for the continuous arm and identical policy inputs at each trajectory's first decision. `compare_histories.py` checks all paired exogenous inputs, exact per-trajectory budgets and identical temperatures, measurements, actions and errors for fixed 36 mA in both arms. It writes `paired_errors.csv.gz` and `comparison.json`.
